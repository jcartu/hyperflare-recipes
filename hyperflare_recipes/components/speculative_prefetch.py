# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Acceptance-gated speculative draft hidden-state tap for MoE offload prefetch.

During speculative decoding (MTP, DSpark, or DFlash2), the drafter executes a
post-attention pass over live KV cache before target verification begins. This
module provides tensor-only building blocks that tap those draft hidden states,
gate speculative draft positions by a live EMA acceptance rate and cumulative
per-position survival weight, and dispatch prefetches through
``TieredMoeRuntime.embed_prefetch(embedding, num_valid_tokens, spec_width=...)``
before target Layer 0 starts.

Hot-path tensor operations avoid ``.item()`` and host-device transfers. For
``torch.cuda.CUDAGraph`` capture and replay, callers must keep input tensor
addresses, ``draft_width``, and the recorded set of draft steps fixed across
replays; only ``AcceptanceRateGate.ema_acceptance`` is updated in-place.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch

MAX_PREFETCH_TOKENS = 8


@dataclass(frozen=True)
class SpeculativePrefetchConfig:
    """Configuration for acceptance-gated speculative MoE offload prefetch.

    ``hidden_blend_alpha`` defaults to ``0.0`` (pure token embeddings) so
    existing embedding-trained ``Embed-Reshaper`` checkpoints see no input
    distribution shift unless hidden-state blending is explicitly enabled.
    """

    enabled: bool = True
    max_tokens: int = MAX_PREFETCH_TOKENS
    min_acceptance_rate: float = 0.25
    ema_alpha: float = 0.15
    initial_acceptance_rate: float = 1.0
    survival_threshold: float = 0.20
    confidence_power: float = 1.0
    hidden_blend_alpha: float = 0.0
    num_streams: int = 1
    eps: float = 1e-6

    def __post_init__(self) -> None:
        for field_name in (
            "min_acceptance_rate",
            "ema_alpha",
            "initial_acceptance_rate",
            "survival_threshold",
            "confidence_power",
            "hidden_blend_alpha",
            "eps",
        ):
            if not math.isfinite(getattr(self, field_name)):
                raise ValueError(f"{field_name} must be finite, got {getattr(self, field_name)}")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or not 1 <= self.max_tokens <= MAX_PREFETCH_TOKENS:
            raise ValueError(
                f"max_tokens must be in [1, {MAX_PREFETCH_TOKENS}], got {self.max_tokens}"
            )
        if not 0.0 <= self.min_acceptance_rate <= 1.0:
            raise ValueError(
                f"min_acceptance_rate must be in [0.0, 1.0], got {self.min_acceptance_rate}"
            )
        if not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0.0, 1.0], got {self.ema_alpha}")
        if not 0.0 <= self.initial_acceptance_rate <= 1.0:
            raise ValueError(
                f"initial_acceptance_rate must be in [0.0, 1.0], got {self.initial_acceptance_rate}"
            )
        if not 0.0 <= self.survival_threshold <= 1.0:
            raise ValueError(
                f"survival_threshold must be in [0.0, 1.0], got {self.survival_threshold}"
            )
        if self.confidence_power <= 0.0:
            raise ValueError(f"confidence_power must be positive, got {self.confidence_power}")
        if not 0.0 <= self.hidden_blend_alpha <= 1.0:
            raise ValueError(
                f"hidden_blend_alpha must be in [0.0, 1.0], got {self.hidden_blend_alpha}"
            )
        if isinstance(self.num_streams, bool) or not isinstance(self.num_streams, int) or self.num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {self.num_streams}")
        if self.eps <= 0.0:
            raise ValueError(f"eps must be positive, got {self.eps}")


class AcceptanceRateGate:
    """In-place EMA acceptance tracker and speculative prefetch position gate.

    Tracks the fraction of proposed draft tokens accepted per active round in a
    persistent ``float32[1]`` tensor. When ``ema_acceptance < min_acceptance_rate``,
    all speculative draft positions (``k >= 1``) receive zero survival weight so
    only guaranteed slot-0 tokens are prefetched.
    """

    def __init__(
        self,
        config: SpeculativePrefetchConfig | None = None,
        *,
        device: torch.device | str,
    ) -> None:
        self.config = config or SpeculativePrefetchConfig()
        self.device = torch.device(device)
        self.ema_acceptance = torch.full(
            (1,),
            self.config.initial_acceptance_rate,
            dtype=torch.float32,
            device=self.device,
        )

    def _check_device(self, tensor: torch.Tensor, name: str) -> None:
        if tensor.device != self.ema_acceptance.device:
            raise ValueError(
                f"{name} is on device {tensor.device}, expected {self.ema_acceptance.device}"
            )

    def update(
        self,
        emitted_count: torch.Tensor,
        active: torch.Tensor,
        draft_width: int,
    ) -> torch.Tensor:
        """Update ``ema_acceptance`` in-place from committed round token counts.

        ``emitted_count`` holds ``1 + accepted_drafts`` per batch row (``[B]``).
        Rows with ``active == False`` are masked out; an all-inactive round or
        ``draft_width < 2`` leaves ``ema_acceptance`` unchanged.
        """
        if emitted_count.ndim != 1 or active.ndim != 1 or emitted_count.shape != active.shape:
            raise ValueError(
                f"emitted_count and active must be 1D with matching shapes, got "
                f"{tuple(emitted_count.shape)} and {tuple(active.shape)}"
            )
        self._check_device(emitted_count, "emitted_count")
        self._check_device(active, "active")
        if draft_width < 2:
            return self.ema_acceptance
        proposed = float(draft_width - 1)
        active_f = active.to(dtype=torch.float32)
        accepted = (emitted_count.to(dtype=torch.float32) - 1.0).clamp(0.0, proposed)
        active_count = active_f.sum().unsqueeze(0)
        has_active = active_count > 0.0
        batch_rate = (accepted * active_f).sum().unsqueeze(0) / (
            active_count.clamp(min=1.0) * proposed
        )
        alpha = self.config.ema_alpha
        updated = self.ema_acceptance * (1.0 - alpha) + batch_rate * alpha
        self.ema_acceptance.copy_(torch.where(has_active, updated, self.ema_acceptance))
        return self.ema_acceptance

    def is_open(self) -> torch.Tensor:
        """Return a ``bool[1]`` tensor indicating whether draft prefetching is open."""
        return self.ema_acceptance >= self.config.min_acceptance_rate

    def position_survival_weights(
        self,
        *,
        active: torch.Tensor,
        draft_width: int,
        draft_confidence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``float32[B, W]`` survival weights for slot-0 and draft positions.

        Slot 0 carries weight ``1.0`` for every active row. Speculative positions
        ``k >= 1`` carry ``ema_acceptance * prod_{j < k} clamp(conf_j, 0, 1)^power``
        when ``ema_acceptance >= min_acceptance_rate``, and ``0.0`` when gated off
        or inactive. Because ``survival_threshold`` is applied to this combined
        weight in :meth:`pack_surviving_rows`, lower EMA acceptance smoothly
        prunes deeper draft positions before the hard ``min_acceptance_rate``
        cutoff closes all drafts.
        """
        if draft_width < 1:
            raise ValueError(f"draft_width must be >= 1, got {draft_width}")
        if active.ndim != 1:
            raise ValueError(f"active must be 1D, got shape {tuple(active.shape)}")
        self._check_device(active, "active")
        batch = int(active.shape[0])
        active_f = active.to(dtype=torch.float32).unsqueeze(1)
        if draft_width == 1:
            return active_f

        if draft_confidence is None:
            step_conf = torch.ones((batch, draft_width - 1), dtype=torch.float32, device=self.device)
        else:
            if draft_confidence.shape != (batch, draft_width - 1):
                raise ValueError(
                    f"draft_confidence must have shape ({batch}, {draft_width - 1}), "
                    f"got {tuple(draft_confidence.shape)}"
                )
            self._check_device(draft_confidence, "draft_confidence")
            step_conf = draft_confidence.to(dtype=torch.float32).clamp(0.0, 1.0)

        if self.config.confidence_power != 1.0:
            step_conf = step_conf.pow(self.config.confidence_power)
        cum_surv = torch.cumprod(step_conf, dim=1)
        gate_scale = torch.where(
            self.is_open(),
            self.ema_acceptance.clamp(0.0, 1.0),
            torch.zeros_like(self.ema_acceptance),
        )
        draft_weights = cum_surv * active_f * gate_scale.unsqueeze(1)
        return torch.cat((active_f, draft_weights), dim=1)

    def pack_surviving_rows(
        self,
        features: torch.Tensor,
        survival_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compact active slot-0 and surviving draft rows into ``[T_cap, H]``.

        Active slot-0 rows always outrank speculative draft rows via descending
        stable ``argsort`` (slot-0 priority ``3.0``, eligible draft priority in
        ``(0.0, 1.0]``, ineligible rows ``-1.0``). When ``B <= T_cap``, every
        active slot-0 row is preserved and remaining slots hold the highest-
        survival drafts with strictly positive weight ``>= survival_threshold``.
        When ``B > T_cap``, only the first ``T_cap`` active slot-0 rows fit in
        batch order.

        Returns ``(packed_features[T_cap, H], packed_weights[T_cap], num_valid[1] int32)``.
        """
        if features.ndim != 3:
            raise ValueError(f"features must have shape [B, W, H], got {tuple(features.shape)}")
        batch, width, hidden = int(features.shape[0]), int(features.shape[1]), int(features.shape[2])
        if survival_weights.shape != (batch, width):
            raise ValueError(
                f"survival_weights shape {tuple(survival_weights.shape)} does not match "
                f"features prefix ({batch}, {width})"
            )
        self._check_device(features, "features")
        self._check_device(survival_weights, "survival_weights")
        t_cap = self.config.max_tokens

        is_slot0 = (torch.arange(width, device=self.device) == 0).unsqueeze(0).expand(batch, width)
        # Strictly positive weight is always required so closed-gate, inactive, or
        # missing positions cannot leak through when survival_threshold == 0.0.
        eligible = (survival_weights > 0.0) & (
            is_slot0 | (survival_weights >= self.config.survival_threshold)
        )
        priority = torch.where(
            eligible,
            survival_weights + is_slot0.to(dtype=torch.float32) * 2.0,
            -1.0,
        )
        flat_feat = features.reshape(batch * width, hidden)
        flat_weights = torch.where(eligible, survival_weights, 0.0).reshape(batch * width)
        flat_eligible = eligible.reshape(batch * width)
        flat_priority = priority.reshape(batch * width)

        total_rows = batch * width
        take = min(t_cap, total_rows)
        order = torch.argsort(flat_priority, descending=True, stable=True)[:take]
        selected_eligible = flat_eligible.index_select(0, order)
        selected_feat = torch.where(
            selected_eligible.unsqueeze(1),
            flat_feat.index_select(0, order),
            0.0,
        )
        selected_weights = flat_weights.index_select(0, order)

        if take < t_cap:
            pad_feat = torch.zeros((t_cap - take, hidden), dtype=features.dtype, device=self.device)
            pad_w = torch.zeros((t_cap - take,), dtype=torch.float32, device=self.device)
            packed_feat = torch.cat((selected_feat, pad_feat), dim=0)
            packed_weights = torch.cat((selected_weights, pad_w), dim=0)
        else:
            packed_feat = selected_feat
            packed_weights = selected_weights

        num_valid = selected_eligible.sum(dtype=torch.int32).unsqueeze(0)
        return packed_feat, packed_weights, num_valid


class HiddenStateTap:
    """Collapses explicit-stream hidden states and RMS-matches them to embeddings."""

    def __init__(self, config: SpeculativePrefetchConfig | None = None) -> None:
        self.config = config or SpeculativePrefetchConfig()

    @staticmethod
    def collapse_hidden(
        hidden: torch.Tensor,
        hidden_size: int,
        *,
        num_streams: int = 1,
    ) -> torch.Tensor:
        """Collapse ``[..., H]`` (``num_streams=1``) or ``[..., S, H]`` / ``[..., S*H]`` to ``[..., H]``."""
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {num_streams}")
        last = int(hidden.shape[-1])
        if num_streams == 1:
            if last != hidden_size:
                raise ValueError(
                    f"hidden tensor last dim {last} does not match hidden_size={hidden_size}"
                )
            return hidden
        if last == num_streams * hidden_size:
            reshaped = hidden.reshape(*hidden.shape[:-1], num_streams, hidden_size)
            return reshaped.float().mean(dim=-2).to(dtype=hidden.dtype)
        if hidden.ndim >= 2 and last == hidden_size and int(hidden.shape[-2]) == num_streams:
            return hidden.float().mean(dim=-2).to(dtype=hidden.dtype)
        raise ValueError(
            f"hidden tensor shape {tuple(hidden.shape)} is incompatible with "
            f"num_streams={num_streams}, hidden_size={hidden_size}"
        )

    def _rms_scale(
        self,
        reference: torch.Tensor,
        tapped_hidden: torch.Tensor,
        *,
        num_streams: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_size = int(reference.shape[-1])
        collapsed = self.collapse_hidden(tapped_hidden, hidden_size, num_streams=num_streams)
        if collapsed.shape != reference.shape:
            raise ValueError(
                f"collapsed hidden shape {tuple(collapsed.shape)} does not match "
                f"reference shape {tuple(reference.shape)}"
            )
        ref_f = reference.float()
        tap_f = collapsed.float()
        ref_rms = torch.sqrt(ref_f.square().mean(dim=-1, keepdim=True) + self.config.eps)
        tap_rms_sq = tap_f.square().mean(dim=-1, keepdim=True)
        tap_nonzero = tap_rms_sq > self.config.eps
        tap_rms = torch.sqrt(tap_rms_sq.clamp(min=self.config.eps))
        return ref_f, tap_f * (ref_rms / tap_rms), tap_nonzero

    def rms_match_to_reference(
        self,
        reference: torch.Tensor,
        tapped_hidden: torch.Tensor,
        *,
        num_streams: int | None = None,
    ) -> torch.Tensor:
        """Scale ``tapped_hidden`` to match per-row RMS of ``reference``.

        Zero-norm tapped rows return zeros (no NaN or Inf).
        """
        streams = self.config.num_streams if num_streams is None else num_streams
        _, scaled_tap, tap_nonzero = self._rms_scale(reference, tapped_hidden, num_streams=streams)
        return torch.where(tap_nonzero, scaled_tap, 0.0).to(dtype=reference.dtype)

    def blend_with_embedding(
        self,
        embedding: torch.Tensor,
        tapped_hidden: torch.Tensor,
        *,
        alpha: float | None = None,
        num_streams: int | None = None,
    ) -> torch.Tensor:
        """RMS-scale-match ``tapped_hidden`` to ``embedding`` and blend linearly.

        Zero-norm tapped rows fall back to ``embedding`` without NaN or Inf.
        """
        blend = self.config.hidden_blend_alpha if alpha is None else alpha
        if not 0.0 <= blend <= 1.0:
            raise ValueError(f"alpha must be in [0.0, 1.0], got {blend}")
        streams = self.config.num_streams if num_streams is None else num_streams
        hidden_size = int(embedding.shape[-1])
        if blend == 0.0:
            # Validate shape compatibility from metadata without allocating a mean reduction.
            expected_flat = (*embedding.shape[:-1], streams * hidden_size)
            expected_split = (*embedding.shape[:-1], streams, hidden_size)
            if streams == 1:
                if tuple(tapped_hidden.shape) != tuple(embedding.shape):
                    raise ValueError(
                        f"tapped_hidden shape {tuple(tapped_hidden.shape)} does not match "
                        f"embedding shape {tuple(embedding.shape)}"
                    )
            elif tuple(tapped_hidden.shape) not in (expected_flat, expected_split):
                raise ValueError(
                    f"tapped_hidden shape {tuple(tapped_hidden.shape)} is incompatible with "
                    f"num_streams={streams} and embedding shape {tuple(embedding.shape)}"
                )
            return embedding
        emb_f, scaled_tap, tap_nonzero = self._rms_scale(embedding, tapped_hidden, num_streams=streams)
        blended = torch.where(tap_nonzero, (1.0 - blend) * emb_f + blend * scaled_tap, emb_f)
        return blended.to(dtype=embedding.dtype)


class SpeculativePrefetchHook:
    """Speculative-window offload prefetch coordinator for ``TieredMoeRuntime``.

    Alignment contract:
    - Verification position ``0`` is the guaranteed pending token represented by
      ``position0_embedding`` (and optional ``position0_hidden``).
    - Verification position ``step + 1`` (for ``step in 0..draft_width - 2``)
      uses the hidden state and confidence recorded via
      :meth:`on_draft_step(step, ...)` paired with ``draft_embeddings[:, step]``.
      Callers are responsible for passing hidden states aligned to the token
      entering Layer 0 at that verification position. Tensors passed to
      :meth:`on_draft_step` are held by reference without cloning and must remain
      unmodified until :meth:`dispatch_prefetch` returns.
    - :meth:`dispatch_prefetch` packs up to ``config.max_tokens`` surviving rows
      and invokes ``runtime.embed_prefetch(packed_features, num_valid, spec_width=...)``
      before clearing per-round step references. It returns ``False`` without
      dispatching when ``batch > config.max_tokens`` so no active slot-0 request
      is silently dropped if the target decoder skips its post-embedding prefetch.
    """

    def __init__(
        self,
        runtime: Any | None,
        *,
        config: SpeculativePrefetchConfig | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.runtime = runtime
        self.config = config or SpeculativePrefetchConfig()
        rt_device = getattr(runtime, "device", None)
        if device is None:
            if rt_device is None:
                raise ValueError(
                    "device must be provided when runtime is None or has no .device attribute"
                )
            device = rt_device
        self.device = torch.device(device)

        self.gate = AcceptanceRateGate(self.config, device=self.device)
        if rt_device is not None:
            rt_norm = torch.empty(0, device=rt_device).device
            if rt_norm != self.gate.ema_acceptance.device:
                raise ValueError(
                    f"hook device {self.gate.ema_acceptance.device} does not match "
                    f"runtime.device {rt_norm}"
                )
        self.tap = HiddenStateTap(self.config)
        self._draft_hiddens: dict[int, torch.Tensor] = {}
        self._draft_confidences: dict[int, torch.Tensor] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled and self.runtime is not None)

    def begin_round(self) -> None:
        """Clear per-round Python references to draft step tensors."""
        self._draft_hiddens.clear()
        self._draft_confidences.clear()

    @staticmethod
    def extract_step_confidence(
        probabilities: torch.Tensor,
        sampled: torch.Tensor,
    ) -> torch.Tensor:
        """Gather per-row sampled draft probability ``float32[B]`` without host sync.

        Out-of-range or sentinel padding token IDs (e.g. ``-1`` on inactive rows)
        are clamped into ``[0, V - 1]`` so ``gather`` stays valid; inactive rows
        are masked to zero downstream by :meth:`AcceptanceRateGate.position_survival_weights`.
        """
        if probabilities.ndim == 3 and int(probabilities.shape[1]) == 1:
            probs = probabilities[:, 0, :]
        elif probabilities.ndim == 2:
            probs = probabilities
        else:
            raise ValueError(
                f"probabilities must have shape [B, V] or [B, 1, V], got {tuple(probabilities.shape)}"
            )
        vocab = int(probs.shape[-1])
        if vocab <= 0:
            raise ValueError(f"probabilities vocabulary dimension must be positive, got {vocab}")
        if sampled.ndim != 1 or int(sampled.shape[0]) != int(probs.shape[0]):
            raise ValueError(
                f"sampled must have shape ({int(probs.shape[0])},), got {tuple(sampled.shape)}"
            )
        idx = sampled.to(dtype=torch.int64).clamp(0, vocab - 1).unsqueeze(1)
        return probs.gather(1, idx).squeeze(1).to(dtype=torch.float32).clamp(0.0, 1.0)

    def on_draft_step(
        self,
        step_index: int,
        *,
        draft_hidden: torch.Tensor,
        draft_confidence: torch.Tensor | None = None,
    ) -> None:
        """Record the hidden state and optional confidence aligned to slot ``step_index + 1``."""
        if step_index < 0:
            raise ValueError(f"step_index must be non-negative, got {step_index}")
        self._draft_hiddens[step_index] = draft_hidden
        if draft_confidence is not None:
            self._draft_confidences[step_index] = draft_confidence
        else:
            self._draft_confidences.pop(step_index, None)

    def build_prefetch_inputs(
        self,
        *,
        position0_embedding: torch.Tensor,
        active: torch.Tensor,
        draft_width: int,
        draft_embeddings: torch.Tensor | None = None,
        position0_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build packed ``(features[T_cap, H], weights[T_cap], num_valid[1])`` for prefetch."""
        if position0_embedding.ndim != 2:
            raise ValueError(
                f"position0_embedding must have shape [B, H], got {tuple(position0_embedding.shape)}"
            )
        batch, hidden_size = int(position0_embedding.shape[0]), int(position0_embedding.shape[1])
        if draft_width < 1:
            raise ValueError(f"draft_width must be >= 1, got {draft_width}")
        if draft_embeddings is not None:
            if (
                draft_embeddings.ndim != 3
                or int(draft_embeddings.shape[0]) != batch
                or int(draft_embeddings.shape[1]) < draft_width - 1
                or int(draft_embeddings.shape[2]) != hidden_size
            ):
                raise ValueError(
                    f"draft_embeddings must have shape ({batch}, >={draft_width - 1}, {hidden_size}), "
                    f"got {tuple(draft_embeddings.shape)}"
                )

        slot0_feat = (
            self.tap.blend_with_embedding(position0_embedding, position0_hidden)
            if position0_hidden is not None
            else position0_embedding
        )
        per_pos: list[torch.Tensor] = [slot0_feat]
        present_mask: list[bool] = [True]
        conf_cols: list[torch.Tensor] = []
        has_any_conf = bool(self._draft_confidences)

        for step in range(draft_width - 1):
            tapped = self._draft_hiddens.get(step)
            step_emb = None if draft_embeddings is None else draft_embeddings[:, step]
            if tapped is not None and step_emb is not None:
                pos_feat = self.tap.blend_with_embedding(step_emb, tapped).to(
                    dtype=position0_embedding.dtype
                )
                present_mask.append(True)
            elif tapped is not None and self.config.hidden_blend_alpha > 0.0:
                # Match tapped hidden RMS to position0_embedding so raw drafter
                # magnitudes cannot saturate embedding-trained predictors.
                pos_feat = self.tap.rms_match_to_reference(position0_embedding, tapped)
                present_mask.append(True)
            elif step_emb is not None:
                pos_feat = step_emb.to(dtype=position0_embedding.dtype)
                present_mask.append(True)
            else:
                pos_feat = torch.zeros_like(position0_embedding)
                present_mask.append(False)
            per_pos.append(pos_feat)

            if has_any_conf:
                step_conf = self._draft_confidences.get(step)
                if step_conf is None:
                    step_conf = torch.ones((batch,), dtype=torch.float32, device=self.device)
                elif step_conf.ndim == 2 and int(step_conf.shape[0]) == batch and int(step_conf.shape[1]) == 1:
                    step_conf = step_conf[:, 0]
                elif step_conf.ndim != 1 or int(step_conf.shape[0]) != batch:
                    raise ValueError(
                        f"draft_confidence for step {step} must have shape ({batch},) or ({batch}, 1), "
                        f"got {tuple(step_conf.shape)}"
                    )
                conf_cols.append(step_conf.to(dtype=torch.float32))

        features = torch.stack(per_pos, dim=1)
        draft_confidence = torch.stack(conf_cols, dim=1) if (has_any_conf and draft_width > 1) else None
        survival_weights = self.gate.position_survival_weights(
            active=active,
            draft_width=draft_width,
            draft_confidence=draft_confidence,
        )
        if not all(present_mask):
            present = torch.cat(
                [
                    (torch.ones if ok else torch.zeros)(
                        (1, 1), dtype=torch.float32, device=self.device
                    )
                    for ok in present_mask
                ],
                dim=1,
            )
            survival_weights = survival_weights * present
        return self.gate.pack_surviving_rows(features, survival_weights)

    def dispatch_prefetch(
        self,
        *,
        position0_embedding: torch.Tensor,
        active: torch.Tensor,
        draft_width: int,
        draft_embeddings: torch.Tensor | None = None,
        position0_hidden: torch.Tensor | None = None,
    ) -> bool:
        """Issue prefetch through ``runtime.embed_prefetch`` before Layer 0 begins.

        Passes static ``spec_width=min(batch * draft_width, config.max_tokens)``
        (matching ``TieredMoeRuntime.embed_prefetch`` row-count sizing for
        ``m_dma``/``m_nvme``) alongside dynamic ``num_valid`` (``int32[1]``):
        when the gate closes on device, rejected draft rows are excluded from
        ``num_valid``, while the static fetch budget stays sized for
        ``spec_width``. Returns ``True`` when dispatched and all batch rows fit
        within ``config.max_tokens``; returns ``False`` when disabled,
        ``runtime is None``, or ``batch > config.max_tokens`` (so callers do not
        skip target prefetch when active slot-0 rows would be truncated). Clears
        per-round step references on completion so stale steps cannot leak.
        """
        try:
            if not self.enabled:
                return False
            if int(position0_embedding.shape[0]) > self.config.max_tokens:
                return False
            embed_prefetch = getattr(self.runtime, "embed_prefetch", None)
            if not callable(embed_prefetch):
                raise TypeError(
                    f"runtime {type(self.runtime).__name__!r} does not expose a callable embed_prefetch"
                )
            packed_features, _, num_valid = self.build_prefetch_inputs(
                position0_embedding=position0_embedding,
                active=active,
                draft_width=draft_width,
                draft_embeddings=draft_embeddings,
                position0_hidden=position0_hidden,
            )
            embed_prefetch(
                packed_features,
                num_valid,
                spec_width=min(int(position0_embedding.shape[0]) * draft_width, self.config.max_tokens),
            )
            return True
        finally:
            self.begin_round()

    def on_verification_commit(
        self,
        emitted_count: torch.Tensor,
        active: torch.Tensor,
        draft_width: int,
    ) -> torch.Tensor:
        """Update the acceptance gate from verified ``emitted_count``."""
        return self.gate.update(emitted_count, active, draft_width)
