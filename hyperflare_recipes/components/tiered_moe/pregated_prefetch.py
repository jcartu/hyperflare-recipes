# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Estimate future expert scores from the residual stream and observed routes.

This is a training-free pre-gating heuristic, not a learned gate. It produces
scores in the direct predictor's ``[2, 8, E]`` layout into a private workspace
buffer. It neither issues transfers nor replaces the direct fork, which
computes its own scores.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.tiered_moe.packer import (
    MAX_SUPPORTED_EXPERTS,
    ROUTER_SCORE_MODES,
    horizons_for_layer,
    quantize_rowwise_int8_packed,
)
from ignition.preparation.persistent import persistent_empty, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor


@dataclass(frozen=True)
class PreGatedWorkspace:
    """One fixed decode capacity with private scratch buffers."""

    logits: torch.Tensor
    hidden: torch.Tensor
    hidden_bf16: torch.Tensor
    scores_bf16: torch.Tensor
    squares: torch.Tensor
    scale: torch.Tensor
    inactive: torch.Tensor
    safe_ids: torch.Tensor
    invalid: torch.Tensor
    weights: torch.Tensor
    weight_sum: torch.Tensor
    has_valid_weight: torch.Tensor
    scaled_weights: torch.Tensor
    score_mean: torch.Tensor
    score_sq: torch.Tensor
    score_std: torch.Tensor
    dequant_proj: torch.Tensor | None
    destinations: torch.Tensor
    contributions: torch.Tensor


def _activate(scores: torch.Tensor, mode: str, bias: torch.Tensor | None) -> None:
    # Direct prefetch ranks raw logits for softmax routers.
    if mode == "softmax":
        return
    if mode == "sigmoid":
        scores.sigmoid_()
    else:
        torch.ops.aten.softplus.out(scores, out=scores)
        scores.sqrt_()
    if bias is not None:
        scores.add_(bias)


def _unpack_router_float(router: torch.Tensor, width: int) -> torch.Tensor:
    """Return FP32 ``[E, H]`` router rows from unpacked BF16/FP32 or packed INT8 ``[E, H + 16]``."""
    if router.dtype == torch.int8:
        return router[:, :width].float() * router[:, width : width + 4].view(torch.float32)
    return router.float()


class PreGatedRoutingPredictor:
    """Prepare two sparse conditional distributions over future experts.

    Supply router rows in routed-layer order (either unpacked BF16/FP32
    ``[E, H]`` or rowwise packed INT8 ``[E, H + 16]``, as bound on Kimi
    K3/K3.1) together with RMSNorm channel gains ``[H]``. Each horizon stores
    ``[L, E, top_m]`` destinations and probabilities. The prior is a softmax
    over the largest cosine affinities between gain-folded router rows
    (``router_weights[l] * norm_weights[l]``). Optional aligned calibration
    traces are either global expert IDs ``[L, N, K]`` or pre-norm hidden states
    ``[L, N, H]``. Each observed source route contributes one count split among
    its ``K`` future routes. The prior counts as one sample; retain and
    renormalize the largest ``top_m`` posterior masses.

    Target RMSNorm gains are folded into persistent predictor projections
    without mutating model weights, streamed across a bounded sliding window of
    at most ``max(k_dma, k_nvme) + 1`` layers during construction to keep
    preparation transient memory bounded. When ``H >= 16`` and ``H % 16 == 0``
    (all shipped MoE geometries), projections are stored in the same rowwise
    packed INT8 format as ``TieredMoeRuntime.pred_router_weights`` (4x smaller
    than FP32 and format-compatible with ``score_horizons_dual_kernel<int8_t>``);
    narrower widths fall back to BF16 (2x smaller than FP32). In Python
    scoring, packed INT8 rows are copied into a BF16 ``[E, H]`` scratch matrix
    (exact for all ``int8`` values in ``[-127, 127]``) with per-row scales
    applied after ``torch.mm``; on GPU serving paths, packed INT8 projections
    are intended to run directly through ``score_horizons_dual_kernel<int8_t>``.
    All persistent tensors are registered with ``record_numeric_tensor``. Keep
    the predictor, borrowed biases, and workspace alive through replay. Use
    separate workspaces for concurrent predictions.
    """

    @torch.no_grad()
    def __init__(
        self,
        router_weights: Sequence[torch.Tensor],
        norm_weights: Sequence[torch.Tensor],
        *,
        top_k: int,
        top_m: int,
        k_dma: int,
        k_nvme: int,
        alpha: float,
        eps: float = 1e-6,
        router_score_mode: str = "softmax",
        router_biases: Sequence[torch.Tensor | None] | None = None,
        calibration_ids: torch.Tensor | None = None,
        calibration_hidden: torch.Tensor | None = None,
    ) -> None:
        layers = len(router_weights)
        if layers < 2 or len(norm_weights) != layers or router_weights[0].ndim != 2 or norm_weights[0].ndim != 1:
            raise ValueError("expected router matrices and 1D RMSNorm gains for at least two layers")
        experts = int(router_weights[0].shape[0])
        width = int(norm_weights[0].shape[0])
        device = router_weights[0].device
        if not 1 <= experts <= MAX_SUPPORTED_EXPERTS or width < 1:
            raise ValueError("invalid router expert count or hidden width")
        if any(type(x) is not int or not 1 <= x <= experts for x in (top_k, top_m)):
            raise ValueError("top_k and top_m must be integers in [1, num_experts]")
        if type(k_dma) is not int or k_dma < 1 or type(k_nvme) is not int or k_nvme < 2:
            raise ValueError("lookahead requires integer k_dma >= 1 and k_nvme >= 2")
        if not math.isfinite(alpha) or alpha < 0 or not math.isfinite(eps) or eps <= 0:
            raise ValueError("expected finite alpha >= 0 and eps > 0")
        if router_score_mode not in ROUTER_SCORE_MODES:
            raise ValueError(f"unsupported router score mode {router_score_mode!r}")
        self.biases = (None,) * layers if router_biases is None else tuple(router_biases)
        if len(self.biases) != layers:
            raise ValueError("expected one optional bias per layer")
        int8_width_ok = width >= 16 and (width % 16) == 0
        for router, gain, bias in zip(router_weights, norm_weights, self.biases, strict=True):
            if gain.shape != (width,) or gain.device != device or gain.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError("expected colocated BF16 or FP32 gains [H]")
            is_unpacked = router.shape == (experts, width) and router.dtype in (torch.bfloat16, torch.float32)
            is_packed_int8 = int8_width_ok and router.shape == (experts, width + 16) and router.dtype == torch.int8
            if router.device != device or not (is_unpacked or is_packed_int8):
                raise ValueError(
                    "expected colocated BF16/FP32 routers [E, H] or packed INT8 routers [E, H + 16] (H % 16 == 0)"
                )
            if bias is not None and (bias.shape != (experts,) or bias.device != device or bias.dtype != torch.float32):
                raise ValueError("expected colocated FP32 router biases [E]")

        if calibration_hidden is not None:
            if calibration_ids is not None:
                raise ValueError("supply either calibration_hidden or calibration_ids, not both")
            h = calibration_hidden
            if (
                h.ndim != 3
                or h.shape[0] != layers
                or h.shape[1] == 0
                or h.shape[2] != width
                or h.device != device
                or h.dtype not in (torch.float32, torch.bfloat16)
            ):
                raise ValueError("expected colocated non-empty BF16 or FP32 calibration_hidden [L, N, H]")
            calibration_ids = torch.empty((layers, h.shape[1], top_k), dtype=torch.long, device=device)
            for i in range(layers):
                x = F.rms_norm(h[i].float(), (width,), norm_weights[i].float(), eps)
                scores = x @ _unpack_router_float(router_weights[i], width).T
                _activate(scores, router_score_mode, self.biases[i])
                calibration_ids[i].copy_(scores.topk(top_k).indices)
        if calibration_ids is not None:
            ids = calibration_ids
            if (
                ids.ndim != 3
                or ids.shape[0] != layers
                or ids.shape[1] == 0
                or ids.shape[2] != top_k
                or ids.device != device
                or ids.dtype not in (torch.int32, torch.int64)
                or ids.min() < 0
                or ids.max() >= experts
            ):
                raise ValueError("expected colocated calibration_ids [L, N, K] in [0, num_experts)")
            calibration_ids = ids.long()

        self.top_k, self.top_m = top_k, top_m
        self.mode = router_score_mode
        self._num_experts = experts
        self._hidden_width = width
        self.targets = tuple(horizons_for_layer(i, layers, k_dma, k_nvme) for i in range(layers))

        self._int8_projections = int8_width_ok
        if self._int8_projections:
            self.projections = persistent_empty((layers - 1, experts, width + 16), torch.int8, device)
        else:
            self.projections = persistent_empty((layers - 1, experts, width), torch.bfloat16, device)
        shape = (2, layers, experts, top_m)
        self.transition_ids = persistent_zeros(shape, torch.long, device)
        self.transition_probs = persistent_zeros(shape, torch.float32, device)

        # Stream layer folding/normalization in a sliding window bounded by
        # max(k_dma, k_nvme) + 1 live normalized matrices so preparation never
        # materializes all L layers in FP32 simultaneously.
        norm_window: dict[int, torch.Tensor] = {}
        packed_layers = [False] * (layers - 1)
        max_window = 0

        def _ensure_normalized(idx: int) -> torch.Tensor:
            nonlocal max_window
            cached = norm_window.get(idx)
            if cached is not None:
                return cached
            folded_l = _unpack_router_float(router_weights[idx], width) * norm_weights[idx].float()
            if idx >= 1 and not packed_layers[idx - 1]:
                if self._int8_projections:
                    self.projections[idx - 1].copy_(quantize_rowwise_int8_packed(folded_l))
                else:
                    self.projections[idx - 1].copy_(folded_l.to(torch.bfloat16))
                packed_layers[idx - 1] = True
            normalized = F.normalize(folded_l, dim=1)
            del folded_l
            norm_window[idx] = normalized
            if len(norm_window) > max_window:
                max_window = len(norm_window)
            return normalized

        for i in range(layers - 1):
            source = _ensure_normalized(i)
            for plane, target in enumerate(self.targets[i]):
                if target < 0:
                    continue
                affinity = source @ _ensure_normalized(target).T
                values, indices = affinity.topk(top_m)
                probs = values.softmax(dim=1)
                if calibration_ids is not None:
                    pairs = calibration_ids[i, :, :, None] * experts + calibration_ids[target, :, None, :]
                    counts = torch.bincount(pairs.flatten(), minlength=experts * experts)
                    mass = counts.view(experts, experts).float().div_(top_k)
                    mass.scatter_add_(1, indices, probs)
                    probs, indices = mass.topk(top_m)
                    probs.div_(probs.sum(dim=1, keepdim=True))
                self.transition_ids[plane, i].copy_(indices)
                self.transition_probs[plane, i].copy_(probs)
            norm_window.pop(i, None)
            if not packed_layers[i]:
                _ensure_normalized(i + 1)
        norm_window.clear()
        self._max_prep_window_layers = max_window

        # Tensor constants avoid scalar dtype conversions during scoring.
        self.inv_width = persistent_empty((1,), torch.float32, device).fill_(1 / width)
        self.inv_experts = persistent_empty((1,), torch.float32, device).fill_(1 / experts)
        self.eps = persistent_empty((1,), torch.float32, device).fill_(eps)
        self.alpha = persistent_empty((1,), torch.float32, device).fill_(alpha)
        self.zero = persistent_empty((1,), torch.float32, device).fill_(0.0)
        self.one = persistent_empty((1,), torch.float32, device).fill_(1.0)
        self.var_floor = persistent_empty((1,), torch.float32, device).fill_(1e-4)
        self.rows = persistent_empty((8,), torch.int32, device)
        torch.arange(8, out=self.rows)

        for tensor in self._persistent_tensors():
            record_numeric_tensor(tensor)

    def _persistent_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.projections,
            self.transition_ids,
            self.transition_probs,
            self.inv_width,
            self.inv_experts,
            self.eps,
            self.alpha,
            self.zero,
            self.one,
            self.var_floor,
            self.rows,
        )

    @property
    def persistent_nbytes(self) -> int:
        """Total persistent tensor bytes held by this predictor."""
        return sum(tensor.numel() * tensor.element_size() for tensor in self._persistent_tensors())

    def workspace(self, tokens: int) -> PreGatedWorkspace:
        """Allocate private disposable scratch for ``tokens`` in ``1..8``."""
        if type(tokens) is not int or not 1 <= tokens <= 8:
            raise ValueError("direct prediction requires 1 to 8 token slots")
        experts = self._num_experts
        width = self._hidden_width
        device = self.projections.device
        routes = (tokens, self.top_k)
        edges = (tokens * self.top_k, self.top_m)
        dequant_proj = (
            torch.empty((experts, width), dtype=torch.bfloat16, device=device) if self._int8_projections else None
        )
        return PreGatedWorkspace(
            logits=torch.empty((2, 8, experts), dtype=torch.float32, device=device),
            hidden=torch.empty((tokens, width), dtype=torch.float32, device=device),
            hidden_bf16=torch.empty((tokens, width), dtype=torch.bfloat16, device=device),
            scores_bf16=torch.empty((tokens, experts), dtype=torch.bfloat16, device=device),
            squares=torch.empty((tokens, width), dtype=torch.float32, device=device),
            scale=torch.empty((tokens, 1), dtype=torch.float32, device=device),
            inactive=torch.empty(tokens, dtype=torch.bool, device=device),
            safe_ids=torch.empty(routes, dtype=torch.int32, device=device),
            invalid=torch.empty(routes, dtype=torch.bool, device=device),
            weights=torch.empty(routes, dtype=torch.float32, device=device),
            weight_sum=torch.empty((tokens, 1), dtype=torch.float32, device=device),
            has_valid_weight=torch.empty((tokens, 1), dtype=torch.bool, device=device),
            scaled_weights=torch.empty(routes, dtype=torch.float32, device=device),
            score_mean=torch.empty((tokens, 1), dtype=torch.float32, device=device),
            score_sq=torch.empty((tokens, experts), dtype=torch.float32, device=device),
            score_std=torch.empty((tokens, 1), dtype=torch.float32, device=device),
            dequant_proj=dequant_proj,
            destinations=torch.empty(edges, dtype=torch.long, device=device),
            contributions=torch.empty(edges, dtype=torch.float32, device=device),
        )

    @torch.no_grad()
    def __call__(
        self,
        layer: int,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        workspace: PreGatedWorkspace,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Write [DMA, NVMe] scores [2, 8, E], with -inf for inactive rows and absent targets.

        Feed pre-norm hidden states and global routes, not remapped slot IDs.
        Valid route weights are row-normalized per token before scaling by
        ``alpha`` and the per-row residual score standard deviation (matching
        ``issue_prefetch_kernel``'s z-score variance floor ``1e-4``), decoupling
        ``alpha`` from ``routed_scaling_factor`` and router activation scale.
        Invalid route IDs contribute no mass. Use a static layer per capture.

        Note: on CUDA, ``scores.scatter_add_`` is non-deterministic when
        duplicate destination experts collide across a token's ``top_k`` routes
        and raises under ``torch.use_deterministic_algorithms(True)``.
        """
        w = workspace
        tokens = w.hidden.shape[0]
        experts = self._num_experts
        width = self._hidden_width
        device = self.projections.device
        if type(layer) is not int or not 0 <= layer < len(self.targets):
            raise ValueError("layer outside the routed stack")
        expected_dequant = (experts, width) if self._int8_projections else None
        actual_dequant = None if w.dequant_proj is None else tuple(w.dequant_proj.shape)
        if (
            w.hidden.shape[1] != width
            or w.hidden_bf16.shape != (tokens, width)
            or w.scores_bf16.shape != (tokens, experts)
            or w.logits.shape[2] != experts
            or w.logits.device != device
            or w.safe_ids.shape[1] != self.top_k
            or w.destinations.shape[1] != self.top_m
            or actual_dequant != expected_dequant
        ):
            raise ValueError("workspace does not match predictor geometry")
        if hidden.shape != w.hidden.shape or hidden.dtype not in (torch.bfloat16, torch.float32) or hidden.device != device:
            raise ValueError("expected colocated BF16 or FP32 hidden [T, H]")
        if (
            ids.shape != w.safe_ids.shape
            or weights.shape != ids.shape
            or ids.dtype != torch.int32
            or weights.dtype != torch.float32
            or ids.device != device
            or weights.device != device
        ):
            raise ValueError("expected colocated int32 route IDs and FP32 weights [T, K]")
        if num_valid_tokens is not None:
            if num_valid_tokens.numel() != 1 or num_valid_tokens.dtype != torch.int32 or num_valid_tokens.device != device:
                raise ValueError("num_valid_tokens must be a colocated int32 scalar")
            torch.ge(self.rows[:tokens], num_valid_tokens.view(1), out=w.inactive)

        if self.targets[layer] == (-1, -1):
            return w.logits.fill_(-torch.inf)
        w.hidden.copy_(hidden)
        torch.mul(w.hidden, w.hidden, out=w.squares)
        torch.sum(w.squares, dim=1, keepdim=True, out=w.scale)
        w.scale.mul_(self.inv_width).add_(self.eps).rsqrt_()
        w.hidden.mul_(w.scale)
        w.hidden_bf16.copy_(w.hidden)
        torch.clamp(ids, 0, experts - 1, out=w.safe_ids)
        torch.ne(ids, w.safe_ids, out=w.invalid)
        # Row-normalize valid route weights so alpha is invariant to routed_scaling_factor.
        w.weights.copy_(weights).masked_fill_(w.invalid, 0)
        torch.sum(w.weights, dim=1, keepdim=True, out=w.weight_sum)
        torch.gt(w.weight_sum, self.zero, out=w.has_valid_weight)
        torch.where(w.has_valid_weight, w.weight_sum, self.one, out=w.weight_sum)
        w.weights.div_(w.weight_sum).mul_(self.alpha)
        flat_ids = w.safe_ids.view(-1)
        for plane, target in enumerate(self.targets[layer]):
            if target < 0:
                w.logits[plane].fill_(-torch.inf)
                continue
            w.logits[plane, tokens:].fill_(-torch.inf)
            scores = w.logits[plane, :tokens]
            if self._int8_projections:
                assert w.dequant_proj is not None
                packed = self.projections[target - 1]
                # Every int8 value in [-127, 127] is exact in BF16; apply row scales after GEMM.
                w.dequant_proj.copy_(packed[:, :width])
                torch.mm(w.hidden_bf16, w.dequant_proj.T, out=w.scores_bf16)
                scores.copy_(w.scores_bf16)
                scores.mul_(packed[:, width : width + 4].view(torch.float32).T)
            else:
                torch.mm(w.hidden_bf16, self.projections[target - 1].T, out=w.scores_bf16)
                scores.copy_(w.scores_bf16)
            _activate(scores, self.mode, self.biases[target])
            # Match issue_prefetch_kernel's z-score variance floor (1e-4) so alpha is
            # measured in residual-score standard deviations across all score modes.
            torch.sum(scores, dim=1, keepdim=True, out=w.score_mean)
            w.score_mean.mul_(self.inv_experts)
            torch.mul(scores, scores, out=w.score_sq)
            torch.sum(w.score_sq, dim=1, keepdim=True, out=w.score_std)
            w.score_std.mul_(self.inv_experts)
            torch.mul(w.score_mean, w.score_mean, out=w.score_mean)
            w.score_std.sub_(w.score_mean)
            torch.maximum(w.score_std, self.var_floor, out=w.score_std)
            w.score_std.sqrt_()
            torch.mul(w.weights, w.score_std, out=w.scaled_weights)
            torch.index_select(self.transition_ids[plane, layer], 0, flat_ids, out=w.destinations)
            torch.index_select(self.transition_probs[plane, layer], 0, flat_ids, out=w.contributions)
            w.contributions.mul_(w.scaled_weights.view(-1, 1))
            scores.scatter_add_(1, w.destinations.view(tokens, -1), w.contributions.view(tokens, -1))
            if num_valid_tokens is not None:
                scores.masked_fill_(w.inactive[:, None], -torch.inf)
        return w.logits
