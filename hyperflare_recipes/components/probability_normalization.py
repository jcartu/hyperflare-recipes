# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Parallel min-p normalization with per-row validity."""

import contextlib

import torch
from torch._C._functorch import get_unwrapped, is_functorch_wrapped_tensor
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl

_BLOCK = 4096
_MAX_ROWS = (1 << 31) - 1
_MAX_BLOCKS = 65535
_MIN_PARAM_COLUMNS = 3


@triton.jit
def _maxima(Probabilities, Params, Maxima, V: tl.constexpr, WIDTH: tl.constexpr,
            PARAM_STRIDE: tl.constexpr, BLOCKS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)
    token = block * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    minimum = tl.load(Params + ((row // WIDTH) * PARAM_STRIDE + 2))
    maximum = tl.full((), 0., tl.float32)
    if minimum != 0.:
        value = tl.load(Probabilities + row * V + token, token < V, other=-float("inf"))
        maximum = tl.max(value, 0)
    tl.store(Maxima + row * BLOCKS + block, maximum)


@triton.jit
def _filter(Probabilities, Params, Maxima, Masses, Output,
            V: tl.constexpr, WIDTH: tl.constexpr, PARAM_STRIDE: tl.constexpr,
            BLOCKS: tl.constexpr, REDUCE: tl.constexpr, BLOCK: tl.constexpr,
            IN_PLACE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)
    part = tl.arange(0, REDUCE).to(tl.int64)
    minimum = tl.load(Params + ((row // WIDTH) * PARAM_STRIDE + 2))
    token = block * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    row_offset = row * V + token
    value = tl.load(Probabilities + row_offset, token < V, other=0.)
    if minimum == 0.:
        filtered = tl.where(value > 0, value, 0.)
        # The positive predicate excludes NaNs and nonpositive values before reduction.
        mass = tl.sum(filtered, 0)
        if IN_PLACE:
            tl.store(Output + row_offset, filtered, (token < V) & ~(value > 0))
        else:
            tl.store(Output + row_offset, filtered, token < V)
    else:
        largest = tl.max(tl.load(Maxima + row * BLOCKS + part,
                                part < BLOCKS, other=-float("inf")), 0)
        filtered = tl.where((value > 0) & (value >= largest * minimum), value, 0.)
        tl.store(Output + row_offset, filtered, token < V)
        mass = tl.sum(filtered, 0)
    tl.store(Masses + row * BLOCKS + block, mass)


@triton.jit
def _totals(Masses, Totals, Valid, BLOCKS: tl.constexpr, REDUCE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    part = tl.arange(0, REDUCE).to(tl.int64)
    mass = tl.sum(tl.load(Masses + row * BLOCKS + part, part < BLOCKS, other=0.), 0)
    valid = (tl.load(Valid + row) != 0) & (mass > 0) & (mass == mass) & (mass < float("inf"))
    tl.store(Valid + row, valid)
    tl.store(Totals + row, tl.maximum(mass, 1.1754943508222875e-38))


@triton.jit
def _apply(Output, Valid, Totals, V: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)
    token = block * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    valid = tl.load(Valid + row) != 0
    row_offset = row * V + token
    value = tl.load(Output + row_offset, token < V, other=0.)
    value = tl.math.div_rn(value, tl.load(Totals + row))
    value = tl.where(valid, value, (token == 0).to(tl.float32))
    tl.store(Output + row_offset, value, token < V)


def _unwrap_tensor(value):
    inner = value
    wrapped = False
    while True:
        if isinstance(inner, FunctionalTensor):
            wrapped = True
            inner = inner.elem
        elif torch._is_functional_tensor(inner):
            wrapped = True
            torch._sync(inner)
            inner = torch._from_functional_tensor(inner)
        elif is_functorch_wrapped_tensor(inner):
            wrapped = True
            inner = get_unwrapped(inner)
        else:
            return inner, wrapped


def _same_fake_mode(*values):
    modes = {_unwrap_tensor(value)[0].fake_mode if isinstance(_unwrap_tensor(value)[0], FakeTensor) else None
             for value in values}
    return len(modes) == 1


def _check_tensor_types(*values):
    if any(not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.is_nested
           for value in values):
        raise ValueError("probability normalization requires strided non-nested tensors")
    if not torch.compiler.is_compiling():
        unwrapped = tuple(_unwrap_tensor(value)[0] for value in values)
        if any(inner.is_neg() for inner in unwrapped):
            raise ValueError("probability normalization does not support lazy-negated tensor views")
        if get_proxy_mode() is None:
            modes = {inner.fake_mode if isinstance(inner, FakeTensor) else None for inner in unwrapped}
            if len(modes) != 1:
                raise ValueError("probability normalization operands must share one real or fake tensor mode")


def _check_dimensions(batch, width, vocabulary):
    if batch <= 0 or width <= 0 or vocabulary <= 0:
        raise ValueError("probability normalization requires positive batch, width, and vocabulary")
    rows = batch * width
    if rows > _MAX_ROWS:
        raise ValueError("probability normalization row count exceeds CUDA gridDim.x limit")
    blocks = triton.cdiv(vocabulary, _BLOCK)
    if blocks > _MAX_BLOCKS:
        raise ValueError("probability normalization vocabulary exceeds CUDA gridDim.y block limit")
    return rows, blocks


def _tensor_byte_span(value, *, allow_data_ptr=True, leading_rows=None):
    inner, _ = _unwrap_tensor(value)
    shape = inner.shape
    if leading_rows is not None:
        shape = (leading_rows, *shape[1:])
    strides = inner.stride()
    if any(stride < 0 for stride in strides):
        raise ValueError("probability normalization requires non-negative tensor strides")
    elem_size = inner.element_size()
    periodic = None
    if any(size == 0 for size in shape):
        span_bytes = 0
    else:
        max_elem_offset = sum((size - 1) * stride for size, stride in zip(shape, strides) if size > 1)
        span_bytes = (max_elem_offset + 1) * elem_size
        if len(shape) == 2 and shape[0] > 1 and strides[1] == 1 and strides[0] > shape[1]:
            periodic = (shape[0], shape[1] * elem_size, strides[0] * elem_size)
        elif (
            len(shape) == 3
            and shape[0] > 1
            and strides[2] == 1
            and strides[1] == shape[2]
            and strides[0] > shape[1] * shape[2]
        ):
            periodic = (shape[0], shape[1] * shape[2] * elem_size, strides[0] * elem_size)
    offset = inner.storage_offset() * elem_size
    storage_span = (inner.untyped_storage()._cdata, offset, offset + span_bytes)
    addr_span = None
    if allow_data_ptr and not inner.is_meta and not isinstance(inner, FakeTensor):
        start = inner.data_ptr()
        if start % elem_size:
            raise ValueError("probability normalization requires naturally aligned tensor storage")
        addr_span = (start, start + span_bytes)
    return storage_span, addr_span, periodic


def _interval_overlaps_periodic(lo, hi, base, periodic):
    if lo >= hi:
        return False
    count, block, step = periodic
    if hi <= base or lo >= base + (count - 1) * step + block:
        return False
    first = max(0, (lo - base - block) // step + 1)
    return first < count and base + first * step < hi


def _intervals_overlap(lo0, hi0, p0, lo1, hi1, p1):
    if not (lo0 < hi1 and lo1 < hi0):
        return False
    if p0 is None and p1 is None:
        return True
    if p0 is not None and p1 is None:
        return _interval_overlaps_periodic(lo1, hi1, lo0, p0)
    if p1 is not None and p0 is None:
        return _interval_overlaps_periodic(lo0, hi0, lo1, p1)
    return True


def _spans_overlap(first, second):
    (s0, lo0, hi0), a0, p0 = first
    (s1, lo1, hi1), a1, p1 = second
    if s0 == s1 and _intervals_overlap(lo0, hi0, p0, lo1, hi1, p1):
        return True
    if a0 is not None and a1 is not None and _intervals_overlap(a0[0], a0[1], p0, a1[0], a1[1], p1):
        return True
    return False


def _spans_equal(first, second):
    (s0, lo0, hi0), a0, p0 = first
    (s1, lo1, hi1), a1, p1 = second
    if p0 != p1:
        return False
    if a0 is not None and a1 is not None:
        return a0 == a1
    return s0 == s1 and lo0 == lo1 and hi0 == hi1


def _check_identity(values, *, allow_first_two_identical=False):
    for index, value in enumerate(values):
        for other_index, other in enumerate(values[:index]):
            if allow_first_two_identical and other_index == 0 and index == 1:
                continue
            if value is other:
                raise ValueError("probability normalization operands must not overlap")


def _check_disjoint(spans):
    for index, span in enumerate(spans):
        for other in spans[:index]:
            if _spans_overlap(span, other):
                raise ValueError("probability normalization operands must not overlap")


def _check_storage_contracts(probabilities, params, output, valid, scratch, *, batch, allow_data_ptr):
    all_values = (probabilities, params, output, valid, *scratch)
    unwrapped = tuple(_unwrap_tensor(value)[0] for value in all_values)
    if any(inner.is_neg() for inner in unwrapped):
        raise ValueError("probability normalization does not support lazy-negated tensor views")
    p_span = _tensor_byte_span(probabilities, allow_data_ptr=allow_data_ptr)
    o_span = _tensor_byte_span(output, allow_data_ptr=allow_data_ptr)
    v_span = _tensor_byte_span(valid, allow_data_ptr=allow_data_ptr)
    param_span = _tensor_byte_span(params, allow_data_ptr=allow_data_ptr, leading_rows=batch)
    scratch_spans = tuple(_tensor_byte_span(buf, allow_data_ptr=allow_data_ptr) for buf in scratch)
    in_place = False
    if _spans_overlap(p_span, o_span):
        if not _spans_equal(p_span, o_span):
            raise ValueError("probability normalization probabilities and output must be disjoint or identical views")
        in_place = True
    _check_disjoint((o_span, v_span, param_span, *scratch_spans))
    if not in_place:
        _check_disjoint((p_span, v_span, param_span, *scratch_spans))
    return in_place


@torch.library.custom_op(
    "flare::probability_normalization_guard_storage",
    mutates_args=("anchor",),
)
def _guard_storage(
    anchor: torch.Tensor,
    other_writes: list[torch.Tensor],
    reads: list[torch.Tensor],
    batch: int,
    param_stride: int,
) -> None:
    probabilities, params = reads[0], reads[1]
    output, valid, scratch = anchor, other_writes[0], tuple(other_writes[1:])
    if (
        not probabilities.is_contiguous()
        or not output.is_contiguous()
        or not valid.is_contiguous()
        or any(not buf.is_contiguous() for buf in scratch)
    ):
        raise ValueError("probability normalization requires contiguous probabilities, output, valid, and scratch")
    if params.stride(1) != 1 or params.stride(0) < 0:
        raise ValueError("probability normalization requires 2D float32 params with >= 3 contiguous columns")
    if param_stride >= 0 and params.stride(0) != param_stride:
        raise ValueError("probability normalization params row stride does not match traced stride")
    _check_storage_contracts(probabilities, params, output, valid, scratch, batch=batch, allow_data_ptr=True)


@_guard_storage.register_fake
def _guard_storage_fake(
    anchor: torch.Tensor,
    other_writes: list[torch.Tensor],
    reads: list[torch.Tensor],
    batch: int,
    param_stride: int,
) -> None:
    return None


def _launch_device_context(*values):
    if not values[0].is_cuda:
        return contextlib.nullcontext()
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(values[0].device)
    unwrapped = tuple(_unwrap_tensor(value)[0] for value in values)
    if detect_fake_mode(unwrapped) is None and not any(isinstance(value, FakeTensor) for value in unwrapped):
        return torch.cuda.device(values[0].device)
    return contextlib.nullcontext()


def _validate_operands(probabilities, params, output, valid, *, vocabulary=None, emit_compiled_guard=True):
    _check_tensor_types(probabilities, params, output, valid)
    device = probabilities.device
    if any(value.device != device for value in (params, output, valid)):
        raise ValueError("probability normalization operands must reside on one device")
    if probabilities.ndim != 3 or probabilities.dtype != torch.float32 or not probabilities.is_contiguous():
        raise ValueError("probability normalization requires contiguous 3D float32 probabilities")
    batch, width, vocab = probabilities.shape
    _check_dimensions(batch, width, vocab)
    if vocabulary is not None and vocab != vocabulary:
        raise ValueError("probability normalization vocabulary does not match prepared vocabulary")
    if output.shape != probabilities.shape or output.dtype != torch.float32 or not output.is_contiguous():
        raise ValueError("probability normalization requires contiguous float32 output matching probabilities")
    if valid.shape != (batch, width) or valid.dtype != torch.bool or not valid.is_contiguous():
        raise ValueError("probability normalization requires contiguous [batch, width] bool valid mask")
    if (params.ndim != 2 or params.dtype != torch.float32
            or params.shape[0] < batch or params.shape[1] < _MIN_PARAM_COLUMNS
            or params.stride(1) != 1 or params.stride(0) < 0):
        raise ValueError("probability normalization requires 2D float32 params with >= 3 contiguous columns")
    _check_identity((probabilities, output, valid, params), allow_first_two_identical=True)
    if torch.compiler.is_compiling():
        if emit_compiled_guard:
            _guard_storage(output, [valid], [probabilities, params], batch, -1)
        return probabilities is output
    proxy = get_proxy_mode() is not None
    in_place = _check_storage_contracts(
        probabilities, params, output, valid, (), batch=batch, allow_data_ptr=not proxy
    )
    if proxy:
        if emit_compiled_guard:
            _guard_storage(output, [valid], [probabilities, params], batch, -1)
        return probabilities is output
    return in_place


def validate_probability_normalization(probabilities, params, output, valid, *, vocabulary=None):
    """Validate normalization operands for eager, proxy-traced, and compiled execution."""
    _validate_operands(probabilities, params, output, valid, vocabulary=vocabulary, emit_compiled_guard=True)


class PreparedProbabilityNormalization:
    """Apply min-p and normalize without assigning an entire vocabulary to one CTA."""

    def __init__(self, output, valid):
        _check_tensor_types(output, valid)
        if output.device != valid.device:
            raise ValueError("probability normalization output and valid must reside on one device")
        if output.ndim != 3 or output.dtype != torch.float32:
            raise ValueError("probability normalization requires 3D float32 output")
        batch, self.width, self.vocabulary = output.shape
        self.rows, self.blocks = _check_dimensions(batch, self.width, self.vocabulary)
        if valid.shape != (batch, self.width) or valid.dtype != torch.bool:
            raise ValueError("probability normalization requires [batch, width] bool valid mask")
        _check_identity((output, valid))
        if not torch.compiler.is_compiling():
            allow_data_ptr = get_proxy_mode() is None
            _check_disjoint((
                _tensor_byte_span(output, allow_data_ptr=allow_data_ptr),
                _tensor_byte_span(valid, allow_data_ptr=allow_data_ptr),
            ))
        self.output, self.valid = output, valid
        self.maxima = output.new_empty((self.rows, self.blocks), dtype=torch.float32)
        self.masses = output.new_empty((self.rows, self.blocks), dtype=torch.float32)
        self.totals = output.new_empty((self.rows,), dtype=torch.float32)

    def functional(self):
        self.output = self.valid = None
        self.maxima = self.masses = self.totals = None
        return self

    def __call__(self, probabilities, params):
        if self.output is None or self.valid is None:
            raise ValueError("bound probability normalization output and valid are unavailable; use run()")
        return self.run(probabilities, params, self.output, self.valid)

    def run(self, probabilities, params, output, valid):
        in_place = _validate_operands(
            probabilities, params, output, valid, vocabulary=self.vocabulary, emit_compiled_guard=False
        )
        if not probabilities.is_cuda:
            raise ValueError("probability normalization requires CUDA tensors")
        batch_cur, width_cur, _ = probabilities.shape
        rows_cur = batch_cur * width_cur
        maxima, masses, totals = self.maxima, self.masses, self.totals
        reuse_scratch = (
            maxima is not None and masses is not None and totals is not None
            and rows_cur == self.rows
            and maxima.device == probabilities.device
            and masses.device == probabilities.device
            and totals.device == probabilities.device
            and maxima.shape == (rows_cur, self.blocks)
            and masses.shape == (rows_cur, self.blocks)
            and totals.shape == (rows_cur,)
            and maxima.dtype == torch.float32
            and masses.dtype == torch.float32
            and totals.dtype == torch.float32
            and maxima.is_contiguous()
            and masses.is_contiguous()
            and totals.is_contiguous()
            and (torch.compiler.is_compiling() or _same_fake_mode(probabilities, maxima, masses, totals))
        )
        if reuse_scratch:
            _check_tensor_types(probabilities, maxima, masses, totals)
            _check_identity((output, valid, params, maxima, masses, totals))
            if not in_place:
                _check_identity((probabilities, maxima, masses, totals))
            if not torch.compiler.is_compiling():
                allow_data_ptr = get_proxy_mode() is None
                _check_storage_contracts(
                    probabilities, params, output, valid, (maxima, masses, totals),
                    batch=batch_cur, allow_data_ptr=allow_data_ptr,
                )
        else:
            maxima = probabilities.new_empty((rows_cur, self.blocks), dtype=torch.float32)
            masses = probabilities.new_empty((rows_cur, self.blocks), dtype=torch.float32)
            totals = probabilities.new_empty((rows_cur,), dtype=torch.float32)
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            _guard_storage(
                output, [valid, maxima, masses, totals], [probabilities, params], batch_cur, params.stride(0)
            )
        grid = (rows_cur, self.blocks)
        reduce = triton.next_power_of_2(self.blocks)
        with _launch_device_context(probabilities, params, output, valid, maxima, masses, totals):
            torch.library.wrap_triton(_maxima)[grid](
                probabilities, params, maxima, self.vocabulary, width_cur,
                params.stride(0), self.blocks, _BLOCK)
            torch.library.wrap_triton(_filter)[grid](
                probabilities, params, maxima, masses, output,
                self.vocabulary, width_cur, params.stride(0), self.blocks, reduce, _BLOCK,
                in_place,
                enable_fp_fusion=False)
            torch.library.wrap_triton(_totals)[(rows_cur,)](
                masses, totals, valid, self.blocks, reduce)
            torch.library.wrap_triton(_apply)[grid](
                output, valid, totals, self.vocabulary, _BLOCK)
        return output
