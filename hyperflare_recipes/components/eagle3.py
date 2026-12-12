# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""EAGLE-3 single-layer autoregressive proposals from three target residuals (arXiv:2503.01840)."""

from dataclasses import dataclass
from math import isfinite

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.dflash2 import PreparedContextCapture, _inverse, _norm, _rotary
from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from ignition.preparation.rebuild_manifest import weight_container


@dataclass(frozen=True)
class Eagle3Config:
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    vocab_size: int
    draft_vocab_size: int
    capacity: int
    theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self):
        for name in ("hidden_size", "intermediate_size", "num_heads", "num_kv_heads",
                     "vocab_size", "draft_vocab_size", "capacity"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_size % (2 * self.num_heads) or self.num_heads % self.num_kv_heads:
            raise ValueError("attention requires even head width and whole query groups per KV head")
        if self.draft_vocab_size > self.vocab_size:
            raise ValueError("draft vocabulary exceeds target vocabulary")
        if not all(isfinite(x) and x > 0 for x in (self.theta, self.rms_norm_eps)):
            raise ValueError("theta and rms_norm_eps must be finite and positive")

    @property
    def rotary_dim(self):
        return self.hidden_size // self.num_heads


@weight_container(("fc", "embedding", "input_norm", "hidden_norm", "qkv", "output",
                   "post_attention_norm", "gate_up", "down", "norm", "lm_head", "d2t"))
@dataclass(frozen=True)
class Eagle3Weights:
    """Packed Q/K/V and gate/up rows. d2t holds absolute target IDs, not offsets."""

    fc: torch.Tensor
    embedding: torch.Tensor
    input_norm: torch.Tensor
    hidden_norm: torch.Tensor
    qkv: torch.Tensor
    output: torch.Tensor
    post_attention_norm: torch.Tensor
    gate_up: torch.Tensor
    down: torch.Tensor
    norm: torch.Tensor
    lm_head: torch.Tensor
    d2t: torch.Tensor | None = None


@dataclass(frozen=True)
class Eagle3State:
    """Private proposal history. Only target features may seed a fresh round."""

    hidden: torch.Tensor
    kv: torch.Tensor
    lengths: torch.Tensor


class PreparedEagle3Draft:
    """One row per sequence. Each step consumes a target ID and returns compact logits.

    Positions count feedback pairs within the private cache. The residual bypasses
    hidden_norm; the attention input normalizes both projected and recursive features.
    Recursive KV and hidden vectors must not be committed as target history.
    """

    def __init__(self, config: Eagle3Config, weights: Eagle3Weights, metadata):
        self.config, self.weights = c, w = config, weights
        self.device = metadata.positions.device
        self.batch = b = metadata.positions.numel()
        if not b or metadata.positions.shape != (b,) or metadata.starts.shape != (b,):
            raise ValueError("EAGLE-3 requires one target feature row per sequence")
        h, m, k = c.hidden_size, c.intermediate_size, c.num_kv_heads * c.rotary_dim
        self.dtype = w.fc.dtype
        if self.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("EAGLE-3 requires BF16 or FP32 weights")
        shapes = dict(fc=(h, 3 * h), embedding=(c.vocab_size, h), input_norm=(h,), hidden_norm=(h,),
                      qkv=(h + 2 * k, 2 * h), output=(h, h), post_attention_norm=(h,),
                      gate_up=(2 * m, h), down=(h, m), norm=(h,), lm_head=(c.draft_vocab_size, h))
        for name, shape in shapes.items():
            self._check(name, getattr(w, name), shape, self.dtype)
        if w.d2t is None:
            if c.draft_vocab_size != c.vocab_size:
                raise ValueError("a compact head requires d2t")
        else:
            self._check("d2t", w.d2t, (c.draft_vocab_size,), torch.int64)
            # Validate immutable checkpoint IDs once, before capture and any indexed writes.
            ids = w.d2t.sort().values
            if (ids[0] < 0) | (ids[-1] >= c.vocab_size) | (ids[1:] == ids[:-1]).any():
                raise ValueError("d2t must contain distinct in-range target IDs")

        self.capture = PreparedContextCapture(metadata, 3 * h, c.capacity)
        self.kv_shape = (b, c.capacity, 2, c.num_kv_heads, c.rotary_dim)
        self.inverse = _inverse(c, self.device)
        self.input_norm = _norm(w.input_norm, c.rms_norm_eps)
        self.hidden_norm = _norm(w.hidden_norm, c.rms_norm_eps)
        self.post_attention_norm = _norm(w.post_attention_norm, c.rms_norm_eps)
        self.norm = _norm(w.norm, c.rms_norm_eps)

    def _check(self, name, tensor, shape, dtype):
        if tensor.shape != shape or tensor.dtype != dtype or tensor.device != self.device:
            raise ValueError(f"{name} requires {dtype} {shape} on {self.device}")

    def begin(self, low, mid, high) -> Eagle3State:
        """Fuse BF16 target layers in depth order and start with empty proposal KV."""
        h = self.config.hidden_size
        captured = self.capture.begin()
        for index, feature in enumerate((low, mid, high)):
            self._check("target feature", feature, (self.batch, h), torch.bfloat16)
            self.capture(captured, feature, index * h)
        hidden = F.linear(captured[0].to(self.dtype), self.weights.fc)
        return Eagle3State(hidden, hidden.new_zeros(self.kv_shape),
                           torch.zeros(self.batch, device=self.device, dtype=torch.int64))

    def _attention(self, state, source, live):
        c, w = self.config, self.weights
        heads, kv_heads, dim = c.num_heads, c.num_kv_heads, c.rotary_dim
        projected = F.linear(source, w.qkv).view(self.batch, heads + 2 * kv_heads, dim)
        qk, value = projected.split((heads + kv_heads, kv_heads), dim=1)
        position = state.lengths.clamp(0, c.capacity - 1)
        query, key = _rotary(qk, position, self.inverse).split((heads, kv_heads), dim=1)

        # Keep the write extent fixed even when only part of the batch can advance.
        pair = torch.stack((key, value), dim=1).unsqueeze(1)
        slot = position[:, None, None, None, None].expand_as(pair)
        update = torch.where(live[:, None, None, None, None], pair, state.kv.gather(1, slot))
        state.kv.scatter_(1, slot, update)
        keys, values = state.kv.unbind(2)
        visible = torch.arange(c.capacity, device=self.device)[None, :] <= position[:, None]
        attended = F.scaled_dot_product_attention(
            query.unsqueeze(2), keys.transpose(1, 2), values.transpose(1, 2),
            attn_mask=visible[:, None, None, :], enable_gqa=heads != kv_heads,
        )
        return F.linear(attended.flatten(1), w.output)

    def step(self, state: Eagle3State, tokens, active):
        """Advance in place. Inactive, invalid and exhausted rows retain state and have no support."""
        c, w, b = self.config, self.weights, self.batch
        self._check("tokens", tokens, (b,), torch.int64)
        self._check("active", active, (b,), torch.bool)
        self._check("hidden", state.hidden, (b, c.hidden_size), self.dtype)
        self._check("kv", state.kv, self.kv_shape, self.dtype)
        self._check("lengths", state.lengths, (b,), torch.int64)
        live = active & (tokens >= 0) & (tokens < c.vocab_size)
        live = live & (state.lengths >= 0) & (state.lengths < c.capacity)
        embedded = F.embedding(tokens.clamp(0, c.vocab_size - 1), w.embedding)
        source = torch.cat((self.input_norm(embedded), self.hidden_norm(state.hidden)), dim=-1)
        residual = state.hidden + self._attention(state, source, live)
        gate, up = F.linear(self.post_attention_norm(residual), w.gate_up).chunk(2, dim=-1)
        hidden = residual + F.linear(F.silu(gate) * up, w.down)
        state.hidden.copy_(torch.where(live[:, None], hidden, state.hidden))
        state.lengths.add_(live)
        logits = F.linear(self.norm(hidden), w.lm_head).float()
        return logits.masked_fill_(~live[:, None], -torch.inf)

    def target_ids(self, draft_ids):
        """Translate one draft ID per row, preserving invalid selections as -1."""
        self._check("draft_ids", draft_ids, (self.batch,), torch.int64)
        size, mapping = self.config.draft_vocab_size, self.weights.d2t
        valid = (draft_ids >= 0) & (draft_ids < size)
        ids = draft_ids if mapping is None else mapping[draft_ids.clamp(0, size - 1)]
        return torch.where(valid, ids, -1)

    def greedy(self, logits):
        """Select the lowest draft index on ties and return target IDs for feedback."""
        self._check("logits", logits, (self.batch, self.config.draft_vocab_size), torch.float32)
        scores, ids = logits.max(dim=-1)
        return self.target_ids(torch.where(torch.isfinite(scores), ids, -1))

    def target_logits(self, logits):
        """Expand only at the distribution boundary, before target-ID penalties and filtering."""
        c, mapping = self.config, self.weights.d2t
        self._check("logits", logits, (self.batch, c.draft_vocab_size), torch.float32)
        if mapping is None:
            return logits.unsqueeze(1)
        dense = logits.new_full((self.batch, 1, c.vocab_size), -torch.inf)
        dense[:, 0].index_copy_(1, mapping, logits)
        return dense

    def distribution(self, logits, requests, slots, generations, live_rows, candidate_prefix_ids, **kwargs):
        """Declare one proposal. Pass target_logits(step(...)) to its functional run at capture."""
        return PreparedDraftDistribution(self.target_logits(logits), requests, slots, generations,
                                         live_rows, candidate_prefix_ids, **kwargs)
