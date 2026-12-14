# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-address LoRA factors for local projections before tensor-parallel reduction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib import import_module

from ignition.preparation import contract as c
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
import torch
import triton
import triton.language as tl

from .parallel import TensorParallelShard
from .steering import (
    bind_submission_parameters, check_projection_storage, gather_token_selection, gather_token_steering_scale,
)

# Launch bounds from b12x.gemm.lora_sgmv._preparation, not exported by the public module.
_SGMV_MAX_TOKENS = 1 << 30
_SGMV_MAX_SLOT_STRIDE_BYTES = 1 << 62
_SGMV_MAX_IN_FEATURES = 1 << 24
_SGMV_MAX_OUT_FEATURES = 65535 * 32


@dataclass(frozen=True)
class LoraSlotPoolConfig:
    num_slots: int
    max_rank: int
    max_tokens: int
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self):
        if type(self.num_slots) is not int or not 1 <= self.num_slots <= 64:
            raise ValueError("LoRA requires 1 to 64 slots")
        if type(self.max_rank) is not int or not 1 <= self.max_rank <= 128:
            raise ValueError("LoRA rank capacity must be in [1, 128]")
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("LoRA token capacity must be positive")
        if self.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError("LoRA factors must be BF16 or FP16")

    def check_slot(self, slot_idx: int) -> None:
        if type(slot_idx) is not int or not 0 <= slot_idx < self.num_slots:
            raise ValueError("LoRA slot index outside the pool")


@dataclass(frozen=True)
class LoraSlotSubmissionInputs:
    """Helios carries FP32 parameters. Only the gathered token IDs are int32."""

    lora_slots: torch.Tensor
    lora_scales: torch.Tensor

    @classmethod
    def allocate(cls, capacity: int, device: torch.device) -> LoraSlotSubmissionInputs:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("LoRA requires positive submission capacity")
        slots = torch.full((capacity,), -1.0, dtype=torch.float32, device=device)
        return cls(slots, torch.zeros_like(slots))

    def buffers(self) -> dict[str, torch.Tensor]:
        return {"lora_slots": self.lora_slots, "lora_scales": self.lora_scales}

    def bind(self, inputs: dict[str, dict[str, dict]]) -> tuple[dict, ...]:
        return bind_submission_parameters(inputs, {
            "lora_slots": c.core_parameter("lora_slot", -1.0),
            "lora_scales": c.core_parameter("lora_scale", 1.0),
        })

    def gather_token_metadata(self, request_rows: torch.Tensor, valid_mask: torch.Tensor | None = None,
                              *, num_slots: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
        return gather_token_selection(self.lora_slots, self.lora_scales, request_rows, num_slots, valid_mask)


@weight_container(("projections",))
class LoraSlotPool:
    """Own one serialized forward's metadata, scratch and named local projections.

    Gather every forward before the first projection. Concurrent streams need
    separate metadata and scratch. Slot replacement requires drained readers,
    retired prefix history and publication across all ranks before admission.
    """

    def __init__(self, config: LoraSlotPoolConfig, *, capacity: int, device: torch.device):
        self.config = config
        self.inputs = LoraSlotSubmissionInputs.allocate(capacity, device)
        self.slot_indices = torch.full((config.max_tokens,), -1, dtype=torch.int32, device=device)
        self.lora_scales = torch.zeros(config.max_tokens, dtype=torch.float32, device=device)
        self.intermediate = None
        self.projections: dict[str, LoraSlotProjectionPool] = {}

    def add_projection(self, name: str, in_features: int, out_features: int) -> LoraSlotProjectionPool:
        """Return the in-place hook for a local K by N projection."""
        if not name or name in self.projections:
            raise ValueError("LoRA projections require distinct nonempty names")
        projection = LoraSlotProjectionPool(self, in_features, out_features)
        self.projections[name] = projection
        return projection

    def gather_token_metadata(self, request_rows: torch.Tensor, valid_mask: torch.Tensor | None = None
                              ) -> tuple[torch.Tensor, torch.Tensor]:
        m = request_rows.numel()
        if m > self.config.max_tokens:
            raise ValueError("token count exceeds LoRA pool capacity")
        ids, scales = self.inputs.gather_token_metadata(request_rows, valid_mask, num_slots=self.config.num_slots)
        self.slot_indices[:m].copy_(ids)
        self.lora_scales[:m].copy_(scales)
        return self._token_views(m)

    def gather_from_steering_scale(
        self, steering_scales: torch.Tensor, request_rows: torch.Tensor, valid_mask: torch.Tensor | None = None,
        *, slot_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select one adapter for nonzero submission scales without adding a slot parameter."""
        self.config.check_slot(slot_idx)
        device = self.slot_indices.device
        if steering_scales.device != device:
            raise ValueError("steering_scales must be on the LoRA pool device")
        if (request_rows.device != device or request_rows.ndim != 1
                or request_rows.dtype not in (torch.int32, torch.int64)):
            raise ValueError("request_rows must be an int32 or int64 vector on the LoRA pool device")
        m = request_rows.numel()
        if m > self.config.max_tokens:
            raise ValueError("token count exceeds LoRA pool capacity")
        if valid_mask is not None and (valid_mask.shape != (m,) or valid_mask.dtype != torch.bool
                                       or valid_mask.device != device):
            raise ValueError("valid_mask must be a boolean vector matching request_rows on the LoRA pool device")
        scales = gather_token_steering_scale(steering_scales, request_rows, valid_mask)[:, 0]
        disabled = ~(torch.isfinite(scales) & (scales != 0.0))
        self.slot_indices[:m].fill_(slot_idx).masked_fill_(disabled, -1)
        self.lora_scales[:m].copy_(scales.masked_fill_(disabled, 0.0))
        return self._token_views(m)

    def _token_views(self, m: int) -> tuple[torch.Tensor, torch.Tensor]:
        self.slot_indices[m:].fill_(-1)
        self.lora_scales[m:].zero_()
        return self.slot_indices[:m], self.lora_scales[:m]

    def load_slot(self, slot_idx: int, factors: Mapping[str, tuple[torch.Tensor, torch.Tensor]], *,
                  b_layout: str = "rn") -> None:
        """Replace a full adapter, clearing previously targeted projections omitted by the replacement."""
        self.config.check_slot(slot_idx)
        if not factors or factors.keys() - self.projections.keys():
            raise ValueError("expected LoRA factors for registered projections")
        # Even omitted projections are destinations: clearing one can destroy a pending source.
        destinations = tuple(t for p in self.projections.values() for t in (p.lora_a, p.lora_b, p.loaded))
        local = {name: self.projections[name]._local_parts((pair,), b_layout, None, None, destinations=destinations)
                 for name, pair in factors.items()}
        for name, projection in self.projections.items():
            if name in local:
                projection._install(slot_idx, local[name])
            else:
                projection.clear_slot(slot_idx)

    def clear_slot(self, slot_idx: int) -> None:
        self.config.check_slot(slot_idx)
        for projection in self.projections.values():
            projection.clear_slot(slot_idx)


@weight_container(("lora_a", "lora_b", "loaded"))
class LoraSlotProjectionPool:
    """Retain contiguous [S,R,K_local] and [S,R,N_local] matrices for both kernels."""

    def __init__(self, pool: LoraSlotPool, in_features: int, out_features: int):
        if any(type(n) is not int or n < 1 for n in (in_features, out_features)):
            raise ValueError("LoRA projection widths must be positive integers")
        self.config = config = pool.config
        self.slot_indices, self.lora_scales = pool.slot_indices, pool.lora_scales
        device = self.slot_indices.device
        slots, rank = config.num_slots, config.max_rank
        self.lora_a = persistent_zeros((slots, rank, in_features), config.dtype, device)
        self.lora_b = persistent_zeros((slots, rank, out_features), config.dtype, device)
        self.loaded = persistent_zeros((slots,), torch.bool, device)
        for tensor in (self.lora_a, self.lora_b, self.loaded):
            record_numeric_tensor(tensor)
        self._prepare_dispatch(pool, device, in_features, out_features)

    def _local_parts(self, factors, b_layout, shard, parallel, *, destinations=None):
        if destinations is None:
            destinations = (self.lora_a, self.lora_b, self.loaded)
        if b_layout not in ("rn", "nr"):
            raise ValueError("LoRA B layout must be 'rn' or PEFT 'nr'")
        if (shard is None and parallel is not None) or (shard is not None and parallel not in ("column", "row")):
            raise ValueError("a TP shard requires 'column' or 'row' partitioning")
        parts = []
        rank = width = 0
        for a, b in factors:
            if a.ndim != 2 or b.ndim != 2 or a.dtype != self.config.dtype or b.dtype != self.config.dtype:
                raise ValueError("LoRA factors must be matrices matching the pool dtype")
            if b_layout == "nr":
                b = b.t()
            if parallel == "row":
                start, end = shard.partition(a.shape[1])
                a = a[:, start:end]
            elif parallel == "column":
                start, end = shard.partition(b.shape[1])
                b = b[:, start:end]
            if (a.shape[1] != self.lora_a.shape[2] or a.shape[0] != b.shape[0]
                    or not a.shape[0] or not b.shape[1]):
                raise ValueError("expected local LoRA A [rank,K] and B [rank,N]")
            if any(torch._C._overlaps(src, dst) for src in (a, b) for dst in destinations):
                raise ValueError("LoRA load sources must not alias the destination pool")
            rank += a.shape[0]
            width += b.shape[1]
            parts.append((a, b))
        if rank > self.config.max_rank or width != self.lora_b.shape[2]:
            raise ValueError("packed LoRA rank exceeds capacity or output width does not match")
        return parts

    @torch.no_grad()
    def _install(self, slot_idx, parts):
        a, b = self.lora_a[slot_idx], self.lora_b[slot_idx]
        if len(parts) > 1:
            b.zero_()
        rank = width = 0
        for left, right in parts:
            next_rank, next_width = rank + left.shape[0], width + right.shape[1]
            a[rank:next_rank].copy_(left)
            b[rank:next_rank, width:next_width].copy_(right)
            rank, width = next_rank, next_width
        a[rank:].zero_()
        if len(parts) == 1:
            b[rank:].zero_()
        self.loaded[slot_idx] = True

    def load_slot(self, slot_idx: int, lora_a: torch.Tensor, lora_b: torch.Tensor, *,
                  b_layout: str = "rn", shard: TensorParallelShard | None = None, parallel: str | None = None) -> None:
        """Accept local factors or partition a full pair along K (row) or N (column)."""
        self.config.check_slot(slot_idx)
        self._install(slot_idx, self._local_parts(((lora_a, lora_b),), b_layout, shard, parallel))

    def load_packed_slot(self, slot_idx: int, factors: Sequence[tuple[torch.Tensor, torch.Tensor]], *,
                         b_layout: str = "rn", shard: TensorParallelShard | None = None) -> None:
        """Pack independent Q/K/V or gate/up ranks with block-diagonal local B slices."""
        self.config.check_slot(slot_idx)
        parts = self._local_parts(factors, b_layout, shard, "column" if shard is not None else None)
        self._install(slot_idx, parts)

    def clear_slot(self, slot_idx: int) -> None:
        self.config.check_slot(slot_idx)
        self.loaded[slot_idx] = False
        self.lora_a[slot_idx].zero_()
        self.lora_b[slot_idx].zero_()

    def _prepare_dispatch(self, pool, device, k, n):
        rank = self.config.max_rank
        self.fused = False
        self.intermediate = None
        if rank in (4, 8, 16) and max(k, n) <= 65536:
            fused = _try_import_fi426_slot_epilogue()
            self.fused = fused is not None and fused.is_supported(device)
        if ((rank >= 32 or self.config.max_tokens > 64) and self.config.dtype == torch.bfloat16
                and k <= _SGMV_MAX_IN_FEATURES and n <= _SGMV_MAX_OUT_FEATURES
                and k % 8 == n % 8 == rank % 8 == 0):
            sgmv = _try_import_fi274_lora_sgmv()
            if sgmv is not None and sgmv.is_supported(device):
                if pool.intermediate is None:
                    pool.intermediate = torch.empty((self.config.max_tokens, rank), dtype=torch.float32, device=device)
                self.intermediate = pool.intermediate

    def __call__(self, x: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
        """Fold a local delta into the GEMM result before its caller can reduce it."""
        if x.ndim != 2 or base_out.ndim != 2:
            raise ValueError("LoRA requires input and output matrices")
        m = x.shape[0]
        if (m > self.config.max_tokens or x.shape != (m, self.lora_a.shape[2])
                or base_out.shape != (m, self.lora_b.shape[2])
                or any(t.device != self.lora_a.device or t.dtype not in (self.config.dtype, torch.float32)
                       for t in (x, base_out))):
            raise ValueError("LoRA inputs must match the local projection geometry, dtype and device")
        if not m:
            return base_out
        if (base_out.stride(1) != 1 or (m > 1 and base_out.stride(0) < base_out.shape[1])):
            raise ValueError("LoRA requires non-overlapping output rows")
        protected = (x, self.lora_a, self.lora_b, self.loaded, self.slot_indices, self.lora_scales)
        if self.intermediate is not None:
            protected += (self.intermediate,)
        check_projection_storage(base_out, protected, "LoRA output must not overlap read-only inputs")
        ids = self.slot_indices[:m]
        scales = self.lora_scales[:m]
        # Cleared slots must bypass the update even for non-finite input rows.
        loaded = self.loaded.index_select(0, ids.clamp(0, self.config.num_slots - 1))
        ids = torch.where(loaded & (ids < self.config.num_slots), ids, -1)
        decode = m <= 64 and self.config.max_rank < 32
        native = (x.dtype == base_out.dtype == self.config.dtype and x.is_contiguous() and base_out.is_contiguous())
        if native and decode and self.fused:
            _fused_add(base_out, x, self.lora_a, self.lora_b, ids, scales)
        elif (native and not decode and self.intermediate is not None and m <= _SGMV_MAX_TOKENS
              and _sgmv_strides_supported(self.lora_a, self.lora_b)):
            _sgmv_add(x, self.lora_a, self.lora_b, base_out, ids, scales, self.intermediate)
        else:
            _reference_add(x, self.lora_a, self.lora_b, base_out, ids, scales,
                           round_shrink=not decode and self.config.dtype == torch.bfloat16)
        return base_out


def _sgmv_strides_supported(a, b):
    for weights in (a, b):
        step = weights.stride(0) * weights.element_size()
        if step % 4 or step > _SGMV_MAX_SLOT_STRIDE_BYTES:
            return False
    return True


@cache
def _try_import_fi426_slot_epilogue():
    for name in ("b12x.gemm.fused_lora_slot_epilogue", "b12x.gemm._fused_lora_slot_epilogue"):
        try:
            return import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name not in ("b12x", "b12x.gemm", name):
                raise
    return None


@cache
def _try_import_fi274_lora_sgmv():
    try:
        return import_module("b12x.gemm.lora_sgmv")
    except ModuleNotFoundError as exc:
        if exc.name not in ("b12x", "b12x.gemm", "b12x.gemm.lora_sgmv"):
            raise
        return None


# Keep the pointer-based launchers opaque to whole-forward tracing. Complete
# forward warmup populates their program caches before capture.
@torch.library.custom_op("flare::lora_slot_fused_add", mutates_args=("base_out",))
def _fused_add(base_out: torch.Tensor, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
               ids: torch.Tensor, scales: torch.Tensor) -> None:
    _try_import_fi426_slot_epilogue().fused_lora_slot_epilogue(
        base_out=base_out, x=x, lora_a=a, lora_b=b, slot_indices=ids, lora_scales=scales, out=base_out,
    )


@_fused_add.register_fake
def _fake_fused_add(base_out, x, a, b, ids, scales):
    pass


@torch.library.custom_op("flare::lora_slot_sgmv_add", mutates_args=("y", "intermediate"))
def _sgmv_add(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, y: torch.Tensor,
              ids: torch.Tensor, scales: torch.Tensor, intermediate: torch.Tensor) -> None:
    if any(t.data_ptr() % 4 for t in (x, y, a, b, ids, scales, intermediate)):
        _reference_add(x, a, b, y, ids, scales, round_shrink=True)
        return
    _try_import_fi274_lora_sgmv().lora_sgmv_add(
        x=x, a_weights=a, b_weights=b, y=y, slot_ids=ids, scales=scales,
        intermediate=intermediate, b_layout="rn",
    )


@_sgmv_add.register_fake
def _fake_sgmv_add(x, a, b, y, ids, scales, intermediate):
    pass


def _reference_add(x, a, b, y, ids, scales, *, round_shrink):
    """FP32 shrink and expand; SGMV rounds the intermediate to BF16 before expansion."""
    if x.is_cuda:
        # Dynamic nonzero() output sizes cannot be captured. Use the same row
        # formula with device-side masking and bounded register tiles instead.
        block_r = triton.next_power_of_2(a.shape[1])
        torch.library.wrap_triton(_reference_add_kernel)[(len(x),)](
            x, a, b, y, ids, scales, x.stride(0), x.stride(1), y.stride(0),
            K=x.shape[1], N=y.shape[1], R=a.shape[1], ROUND_SHRINK=round_shrink,
            BLOCK_R=block_r, BLOCK_D=min(256, 8192 // block_r),
        )
        return
    active = (ids >= 0) & (scales != 0.0)
    if torch.compiler.is_compiling() or isinstance(x, torch._subclasses.FakeTensor):
        # Trace the CPU reference without variable-length slot groups.
        slots = ids.clamp_min(0)
        h = torch.bmm(a.index_select(0, slots).float(), x.float().unsqueeze(2)).transpose(1, 2)
        if round_shrink:
            h = h.bfloat16().float()
        else:
            h = h * scales[:, None, None]
        delta = torch.bmm(h, b.index_select(0, slots).float()).squeeze(1)
        if round_shrink:
            delta = delta * scales[:, None]
        torch.where(active[:, None], (y.float() + delta).to(y.dtype), y, out=y)
        return
    for slot in ids[active].unique().tolist():
        rows = (active & (ids == slot)).nonzero(as_tuple=True)[0]
        h = x.index_select(0, rows).float() @ a[slot].float().t()
        scale = scales.index_select(0, rows)[:, None]
        if round_shrink:
            delta = (h.bfloat16().float() @ b[slot].float()) * scale
        else:
            delta = (h * scale) @ b[slot].float()
        y.index_copy_(0, rows, (y.index_select(0, rows).float() + delta).to(y.dtype))


@triton.jit
def _reference_add_kernel(
    X, A, B, Y, Slots, Scales, stride_x, stride_k, stride_y,
    K: tl.constexpr, N: tl.constexpr, R: tl.constexpr, ROUND_SHRINK: tl.constexpr,
    BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row).to(tl.int64)
    scale = tl.load(Scales + row)
    if (slot < 0) | (scale == 0.0):
        return
    ranks = tl.arange(0, BLOCK_R)
    weight_rows = slot * R + ranks[:, None]
    h = tl.full((BLOCK_R,), 0.0, tl.float32)
    for start in range(0, K, BLOCK_D):
        k = start + tl.arange(0, BLOCK_D)
        x = tl.load(X + row * stride_x + k * stride_k, k < K, other=0.0).to(tl.float32)
        a = tl.load(A + weight_rows * K + k[None, :], (ranks[:, None] < R) & (k[None, :] < K), other=0.0)
        h += tl.sum(a.to(tl.float32) * x[None, :], 1)
    if ROUND_SHRINK:
        h = h.to(tl.bfloat16).to(tl.float32)
    else:
        h *= scale
    for start in range(0, N, BLOCK_D):
        n = start + tl.arange(0, BLOCK_D)
        b = tl.load(B + weight_rows * N + n[None, :], (ranks[:, None] < R) & (n[None, :] < N), other=0.0)
        delta = tl.sum(b.to(tl.float32) * h[:, None], 0)
        if ROUND_SHRINK:
            delta *= scale
        dest = Y + row * stride_y + n
        y = tl.load(dest, n < N, other=0.0).to(tl.float32)
        tl.store(dest, y + delta, n < N)
