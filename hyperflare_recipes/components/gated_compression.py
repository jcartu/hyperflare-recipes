# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gated pooling with read-only history and explicit accepted-prefix commit."""

import contextlib
import math

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import is_fake
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.tuning import register_finalizer


@triton.jit(do_not_specialize=["NUM_TOKENS", "NUM_REQUESTS", "STATE_SLOTS"])
def _pool(
    Values,
    Scores,
    Ape,
    StateValues,
    StateScores,
    Requests,
    Positions,
    Starts,
    Begins,
    StateRows,
    Output,
    NUM_TOKENS: tl.int64,
    NUM_REQUESTS: tl.int64,
    STATE_SLOTS: tl.int64,
    SV_SLOT_STRIDE: tl.constexpr,
    SV_ROW_STRIDE: tl.constexpr,
    SS_SLOT_STRIDE: tl.constexpr,
    SS_ROW_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    S_STRIDE: tl.constexpr,
    APE_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    HEAD: tl.constexpr,
    RATIO: tl.constexpr,
    OVERLAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    dim = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    request = tl.load(Requests + token).to(tl.int64)
    position = tl.load(Positions + token).to(tl.int64)
    valid_req = (request >= 0) & (request < NUM_REQUESTS)
    start = tl.load(Starts + request, mask=valid_req, other=0).to(tl.int64)
    begin = tl.load(Begins + request, mask=valid_req, other=0).to(tl.int64)
    state = tl.load(StateRows + request, mask=valid_req, other=0).to(tl.int64)
    valid_state = (state > 0) & (state < STATE_SLOTS)
    emitted = valid_req & valid_state & (position >= 0) & ((position % RATIO) == (RATIO - 1))
    pooled = tl.zeros((BLOCK,), tl.float32)
    if emitted:
        extent: tl.constexpr = RATIO * (2 if OVERLAP else 1)
        offsets = tl.arange(0, extent).to(tl.int64)
        absolute = position - (extent - 1) + offsets
        channel = dim[None, :] + (tl.where(offsets[:, None] < RATIO, 0, HEAD) if OVERLAP else 0)
        valid = (absolute[:, None] >= 0) & (dim[None, :] < HEAD)
        local = absolute[:, None] >= start
        delta = absolute[:, None] - start
        src_token = begin + delta
        local_in_bounds = local & (begin >= 0) & (delta >= 0) & (src_token >= 0) & (src_token < NUM_TOKENS)
        source_valid = (absolute[:, None] >= 0) & (~local | local_in_bounds)
        safe_abs = tl.where(absolute[:, None] >= 0, absolute[:, None], 0)
        ring_row = safe_abs % extent
        ape_row = safe_abs % RATIO
        history_v = state * tl.cast(SV_SLOT_STRIDE, tl.int64) + ring_row * tl.cast(SV_ROW_STRIDE, tl.int64)
        history_s = state * tl.cast(SS_SLOT_STRIDE, tl.int64) + ring_row * tl.cast(SS_ROW_STRIDE, tl.int64)
        # An invalid local token is not a history lookup.
        values = tl.load(Values + src_token * tl.cast(V_STRIDE, tl.int64) + channel,
                         valid & local_in_bounds, other=0.0).to(tl.float32)
        values += tl.load(StateValues + history_v + channel, valid & ~local, other=0.0).to(tl.float32)
        scores = tl.load(Scores + src_token * tl.cast(S_STRIDE, tl.int64) + channel,
                         valid & local_in_bounds, other=0.0).to(tl.float32)
        scores += tl.load(StateScores + history_s + channel, valid & ~local, other=0.0).to(tl.float32)
        scores += tl.load(Ape + ape_row * tl.cast(APE_STRIDE, tl.int64) + channel,
                          valid & source_valid, other=0.0).to(tl.float32)
        scores = tl.where(source_valid, scores, -float("inf"))
        # Only empty windows are zero. Non-finite scores on real rows still propagate.
        has_valid = tl.sum(source_valid.to(tl.int32), 0) > 0
        maximum = tl.max(scores, 0)
        safe_max = tl.where(has_valid, maximum, 0.0)
        probabilities = tl.where(source_valid, tl.exp(scores - safe_max[None, :]), 0.0)
        denom = tl.sum(probabilities, 0)
        pooled = tl.where(has_valid, tl.sum(values * probabilities, 0) / tl.where(has_valid, denom, 1.0), 0.0)
    tl.store(Output + token * tl.cast(OUT_STRIDE, tl.int64) + dim, pooled, dim < HEAD)


@triton.jit(do_not_specialize=["NUM_TOKENS", "NUM_REQUESTS", "STATE_SLOTS"])
def _commit(
    Values,
    Scores,
    StateValues,
    StateScores,
    Starts,
    Begins,
    Counts,
    StateRows,
    NUM_TOKENS: tl.int64,
    NUM_REQUESTS: tl.int64,
    STATE_SLOTS: tl.int64,
    SV_SLOT_STRIDE: tl.constexpr,
    SV_ROW_STRIDE: tl.constexpr,
    SS_SLOT_STRIDE: tl.constexpr,
    SS_ROW_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    S_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0).to(tl.int64)
    distance = tl.program_id(1).to(tl.int64)
    dim = tl.program_id(2).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    valid_req = (request >= 0) & (request < NUM_REQUESTS)
    start = tl.load(Starts + request, mask=valid_req, other=0).to(tl.int64)
    begin = tl.load(Begins + request, mask=valid_req, other=0).to(tl.int64)
    count = tl.load(Counts + request, mask=valid_req, other=0).to(tl.int64)
    state = tl.load(StateRows + request, mask=valid_req, other=0).to(tl.int64)
    rel = count - 1 - distance
    src_token = begin + rel
    absolute = start + rel
    valid = (valid_req & (state > 0) & (state < STATE_SLOTS) & (count > 0) & (count <= NUM_TOKENS)
             & (distance < count) & (begin >= 0) & (absolute >= start) & (absolute >= 0)
             & (src_token >= 0) & (src_token < NUM_TOKENS)
             & (dim < WIDTH))
    safe_abs = tl.where(absolute >= 0, absolute, 0)
    ring_row = safe_abs % EXTENT
    dest_v = state * tl.cast(SV_SLOT_STRIDE, tl.int64) + ring_row * tl.cast(SV_ROW_STRIDE, tl.int64) + dim
    dest_s = state * tl.cast(SS_SLOT_STRIDE, tl.int64) + ring_row * tl.cast(SS_ROW_STRIDE, tl.int64) + dim
    values = tl.load(Values + src_token * tl.cast(V_STRIDE, tl.int64) + dim,
                     valid, other=0.0, eviction_policy="evict_first")
    scores = tl.load(Scores + src_token * tl.cast(S_STRIDE, tl.int64) + dim,
                     valid, other=0.0, eviction_policy="evict_first")
    tl.store(StateValues + dest_v, values, valid, eviction_policy="evict_first")
    tl.store(StateScores + dest_s, scores, valid, eviction_policy="evict_first")


def _launch_device_context(device, *tensors):
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    if device.type != "cuda" or detect_fake_mode(tensors) is not None or not torch.cuda.is_available():
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def _byte_span(tensor):
    if tensor.numel() == 0:
        return None
    item = tensor.element_size()
    if isinstance(tensor, FunctionalTensor):
        tensor = tensor.elem
    if torch._is_functional_tensor(tensor):
        torch._sync(tensor)
        tensor = torch._from_functional_tensor(tensor)
    if is_fake(tensor) or tensor.is_meta:
        space = tensor.untyped_storage()._cdata
        start = tensor.storage_offset() * item
    else:
        space = tensor.device
        start = tensor.data_ptr()
    stride = tensor.stride(0) * item
    row_bytes = item * (1 + sum((n - 1) * s for n, s in zip(tensor.shape[1:], tensor.stride()[1:])))
    return space, start, start + (tensor.shape[0] - 1) * stride + row_bytes, stride, row_bytes


def _check_disjoint(destination, *others):
    span = _byte_span(destination)
    if span is None:
        return
    space, start, end, stride, size = span
    for other in others:
        span = _byte_span(other)
        if span is None:
            continue
        other_space, left, right, pitch, width = span
        if space != other_space or end <= left or right <= start:
            continue
        # Continuation fields share a backing allocation but occupy separate bytes in every slot.
        if stride == pitch and stride > 0:
            offset = (left - start) % stride
            if size <= offset and offset + width <= stride:
                continue
        raise ValueError("gated compression destination storage must not overlap another operand")


def _check_storage(anchor: torch.Tensor, other_destinations: list[torch.Tensor], inputs: list[torch.Tensor]) -> None:
    destinations = (anchor, *other_destinations)
    for index, destination in enumerate(destinations):
        _check_disjoint(destination, *destinations[:index], *inputs)


# The guard only reads addresses. Declaring a single tensor anchor mutated orders it before the
# Triton write while keeping caller pointers intact for views sharing one backing allocation.
_guard_storage = torch.library.custom_op(
    "flare::gated_compression_guard_storage", _check_storage, mutates_args=("anchor",)
)
_guard_storage.register_fake(_check_storage)


def _validate_storage(destinations, inputs):
    anchor, *rest = destinations
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        _guard_storage(anchor, rest, inputs)
    else:
        _check_storage(anchor, rest, inputs)


_POOL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_COMMIT_DTYPES = (*_POOL_DTYPES, torch.float8_e4m3fn)
_INDEX_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.uint16, torch.uint32)


def _check_tensor(name, tensor, device, dtypes):
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.device != device:
        raise ValueError(f"{name} must be a strided tensor on {device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{name} has unsupported dtype {tensor.dtype}")


def _check_matrix(name, tensor, device, dtypes):
    _check_tensor(name, tensor, device, dtypes)
    if tensor.ndim != 2 or tensor.stride(1) != 1 or tensor.stride(0) < 0:
        raise ValueError(f"{name} must be a matrix with unit inner stride and non-negative row stride")


def _check_index(name, tensor, device):
    _check_tensor(name, tensor, device, _INDEX_DTYPES)
    if tensor.ndim != 1 or (tensor.numel() > 1 and tensor.stride(0) != 1):
        raise ValueError(f"{name} must be a unit-stride integer vector")


def _check_inputs(values, scores, state_values, state_scores, metadata, *, writable):
    if not isinstance(values, torch.Tensor) or values.device.type != "cuda":
        raise ValueError("gated compression requires CUDA tensors")
    device = values.device
    dtypes = _COMMIT_DTYPES if writable else _POOL_DTYPES
    _check_matrix("values", values, device, dtypes)
    _check_matrix("scores", scores, device, dtypes)
    tokens, width = values.shape
    if scores.shape != values.shape or width == 0:
        raise ValueError("values and scores must have the same shape [tokens, width] with positive width")
    for name, state in (("state_values", state_values), ("state_scores", state_scores)):
        _check_tensor(name, state, device, dtypes)
        if state.ndim < 3 or state.shape[0] < 1 or state.shape[1] < 1 or math.prod(state.shape[2:]) != width:
            raise ValueError(f"{name} must have positive slots and extent and a trailing width of {width}")
        slots, extent = state.shape[:2]
        slot_stride, row_stride = state.stride()[:2]
        if state.stride(-1) != 1 or slot_stride < 0 or row_stride < 0:
            raise ValueError(f"{name} must have unit inner stride and non-negative slot and row strides")
        packed = state.shape[-1]
        for axis in range(state.ndim - 2, 1, -1):
            if state.shape[axis] > 1 and state.stride(axis) != packed:
                raise ValueError(f"{name} must have packed trailing dimensions")
            packed *= state.shape[axis]
        if writable and ((extent > 1 and row_stride < width)
                         or (slots > 1 and slot_stride < (extent - 1) * row_stride + width)):
            raise ValueError(f"{name} must have non-overlapping rows and slots")
    if state_values.shape[:2] != state_scores.shape[:2]:
        raise ValueError("state_values and state_scores must have matching slots and extent")
    for name in ("starts", "query_start_loc", "state_rows"):
        _check_index(name, getattr(metadata, name, None), device)
    if metadata.starts.shape != metadata.state_rows.shape or metadata.query_start_loc.numel() < metadata.starts.numel():
        raise ValueError("starts and state_rows must match and query_start_loc must cover every request")
    return tokens, width, slots, extent


def pool_gated(values, scores, ape, state_values, state_scores, metadata, output, *, ratio):
    """Emit each complete group without changing committed compressor history."""
    if type(ratio) is not int or ratio <= 0 or ratio & (ratio - 1):
        raise ValueError("ratio must be a positive power of two")
    tokens, width, slots, extent = _check_inputs(values, scores, state_values, state_scores, metadata, writable=False)
    device = values.device
    factor = 2 if ratio == 4 else 1
    if extent != ratio * factor:
        raise ValueError("state extent must match the compression window")
    _check_matrix("output", output, device, _POOL_DTYPES)
    head = output.shape[1]
    if output.shape[0] != tokens or head == 0 or width != head * factor:
        raise ValueError("output must have one head per token with width matching the compression ratio")
    if tokens > 1 and output.stride(0) < head:
        raise ValueError("output must have non-overlapping rows")
    _check_matrix("ape", ape, device, _POOL_DTYPES)
    if ape.shape != (ratio, width):
        raise ValueError("ape must have shape [ratio, width]")
    for name in ("requests", "positions"):
        tensor = getattr(metadata, name, None)
        _check_index(name, tensor, device)
        if tensor.numel() != tokens:
            raise ValueError(f"{name} must have one entry per token")
    inputs = [values, scores, ape, state_values, state_scores, metadata.requests, metadata.positions,
              metadata.starts, metadata.query_start_loc, metadata.state_rows]
    _validate_storage([output], inputs)
    if tokens == 0:
        return
    with _launch_device_context(device, *inputs, output):
        torch.library.wrap_triton(_pool)[(tokens, triton.cdiv(head, 32))](
            *inputs, output, tokens, metadata.starts.numel(), slots,
            state_values.stride(0), state_values.stride(1), state_scores.stride(0), state_scores.stride(1),
            values.stride(0), scores.stride(0), ape.stride(0), output.stride(0),
            head, ratio, ratio == 4, 32, enable_fp_fusion=False,
        )


def commit_gated(values, scores, state_values, state_scores, metadata, counts):
    """Commit accepted rows in place, allowing BF16 sources for FP8 E4M3FN caches."""
    tokens, width, slots, extent = _check_inputs(values, scores, state_values, state_scores, metadata, writable=True)
    device = values.device
    for source, state in ((values, state_values), (scores, state_scores)):
        if source.dtype != state.dtype and not (
            source.dtype == torch.bfloat16 and state.dtype == torch.float8_e4m3fn
        ):
            raise ValueError("each state dtype must match its source dtype except for BF16 to FP8 E4M3FN")
    _check_index("counts", counts, device)
    requests = counts.numel()
    if requests > metadata.starts.numel():
        raise ValueError("counts cannot exceed the number of requests")
    indices = [metadata.starts, metadata.query_start_loc, counts, metadata.state_rows]
    _validate_storage([state_values, state_scores], [values, scores, *indices])
    if tokens == 0 or requests == 0:
        return
    with _launch_device_context(device, values, scores, state_values, state_scores, *indices):
        torch.library.wrap_triton(_commit)[(requests, min(extent, tokens), triton.cdiv(width, 256))](
            values, scores, state_values, state_scores, *indices, tokens, requests, slots,
            state_values.stride(0), state_values.stride(1), state_scores.stride(0), state_scores.stride(1),
            values.stride(0), scores.stride(0), width, extent, 256,
        )


class PreparedGatedCompressor:
    """Gate and pool C4/C128 compression windows with explicit runtime intermediates."""

    def __init__(self, spec, weights, source, metadata, pool, slots, *, session, name, deferred=False,
                 buffers=None, emitted=None, emitted_slots=None, projected=None, examples=None, example_role=None):
        if (type(spec.ratio) is not int or spec.ratio not in (4, 128)
                or type(spec.head_dim) is not int or spec.head_dim not in (128, 512)):
            raise ValueError("gated compression requires C4/C128 and a 128/512-dimensional head")
        self.spec, self.metadata, self.deferred = spec, metadata, deferred
        self.state_values = pool.reserved_region(f"{spec.prefix}.values")
        self.state_scores = pool.reserved_region(f"{spec.prefix}.scores")
        self.ape = weights["ape"]
        tokens, device = source.shape[0], source.device

        if examples is not None and (not isinstance(example_role, str) or not example_role):
            raise ValueError("shared compressor declarations require an explicit operand role")

        def zeros(role, shape, dtype):
            if examples is not None:
                return declaration_tensor(examples, example_role + "." + role, shape, dtype, device)
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)

        # A caller projecting several compressors' values and gates in one GEMM passes their outputs.
        self.projected = projected is not None
        if self.projected:
            self.values, self.scores = projected
            if any(t.shape != (tokens, spec.state_shape[1]) or t.dtype != torch.float32
                   or t.device != source.device or t.stride(1) != 1 for t in projected):
                raise ValueError("projected compressor values and scores require FP32 rows on the input device")
        else:
            self.values = zeros("values", (tokens, spec.state_shape[1]), torch.float32)
            self.scores = zeros("scores", (tokens, spec.state_shape[1]), torch.float32)
        self.pooled = zeros("pooled", (tokens, spec.head_dim), torch.bfloat16)
        self.output = zeros("output", (tokens, spec.head_dim), torch.bfloat16)
        # A caller computing emission flags and slots once for several compressors passes them in.
        self.shared_slots = emitted is not None
        if self.shared_slots:
            if emitted_slots is None or emitted.shape != (tokens,) or emitted_slots.shape != slots.shape:
                raise ValueError("shared emission flags and slots must cover every source row")
            self.emitted, self.slots = emitted, emitted_slots
        else:
            self.emitted = zeros("emitted", (tokens,), torch.bool)
            self.slots = (zeros("slots", slots.shape, slots.dtype).fill_(-1) if examples is not None
                          else torch.full_like(slots, -1) if buffers is None
                          else buffers.full(slots.shape, -1, slots.dtype))
        self.destinations = slots
        self.project_values = self.project_scores = None
        if not self.projected:
            self.project_values = UnquantizedProjection(
                source, weights["values"], self.values, session=session, name=name + ".values"
            )
            self.project_scores = UnquantizedProjection(
                source, weights["gates"], self.scores, session=session, name=name + ".gates"
            )
        self.normalize = PreparedRMSNorm(
            self.pooled,
            weights["norm"],
            self.output,
            eps=pool.config.text["rms_norm_eps"],
            session=session,
            name=name + ".norm",
        )

    def functional(self, *, session):
        self.output_shape = tuple(self.output.shape)
        if not self.projected:
            self.project_values.functional(session=session)
            self.project_scores.functional(session=session)
        self.normalize = self.normalize.functional()
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.metadata = self.values = self.scores = self.pooled = self.output = None
        self.emitted = self.slots = self.destinations = None

    def __call__(self, source, metadata=None, slots=None, *, projected=None, emitted=None, emitted_slots=None):
        if self.metadata is None:
            if metadata is None or (emitted is None and slots is None):
                raise ValueError("functional gated compression requires metadata and slots unless emissions are supplied")
            if emitted is not None and emitted_slots is None:
                raise ValueError("shared emission flags require emitted slots")
            if self.projected and projected is None:
                raise ValueError("projected compressor call requires projected values and scores")
            values, scores = (projected if self.projected else
                              (self.project_values(source), self.project_scores(source)))
            pooled = torch.zeros(self.output_shape, dtype=torch.bfloat16, device=source.device)
            pool_gated(values, scores, self.ape, self.state_values, self.state_scores,
                       metadata, pooled, ratio=self.spec.ratio)
            output = self.normalize(pooled)
            if emitted is None:
                positions = metadata.positions
                emitted = (positions >= 0) & (positions % self.spec.ratio == self.spec.ratio - 1)
                emitted_slots = torch.where(emitted, slots, -1)
            if not self.deferred:
                self.commit(metadata.lengths, (values, scores), metadata)
            return output, values, scores, emitted, emitted_slots
        if not self.projected:
            self.project_values(source)
            self.project_scores(source)
        pool_gated(
            self.values,
            self.scores,
            self.ape,
            self.state_values,
            self.state_scores,
            self.metadata,
            self.pooled,
            ratio=self.spec.ratio,
        )
        self.normalize(self.pooled)
        if not self.shared_slots:
            positions = self.metadata.positions
            self.emitted.copy_((positions >= 0) & (positions % self.spec.ratio == self.spec.ratio - 1))
            self.slots.copy_(torch.where(self.emitted, self.destinations, -1))
        if not self.deferred:
            self.commit(self.metadata.lengths)
        return self.output

    def commit(self, counts, records=None, metadata=None):
        values, scores = (self.values, self.scores) if records is None else records
        commit_gated(values, scores, self.state_values, self.state_scores,
                     self.metadata if metadata is None else metadata, counts)
