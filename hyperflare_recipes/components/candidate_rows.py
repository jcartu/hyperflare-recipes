# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unpack candidate pairs, compacting only ordinary rows that fit the selection budget."""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor, is_fake
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode


_BLOCK = 512
_MAX_TILES = 65535


@triton.jit
def _count(Packed, Active, Counts, Exceptional,
           WIDTH: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    width = tl.cast(WIDTH, tl.int64)
    tiles = tl.cast(TILES, tl.int64)
    column = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    present = (column < width) & (tl.load(Active + row) != 0)
    offset = row * width * 2 + column * 2
    index = tl.load(Packed.to(tl.pointer_type(tl.int32)) + offset + 1, mask=present, other=-1)
    value = tl.load(Packed + offset, mask=present, other=-float("inf"))
    valid = present & (index >= 0)
    nonfinite = (value != value) | (tl.abs(value) == float("inf"))
    malformed_padding = present & (index < 0) & ((index != -1) | (value != -float("inf")))
    tl.store(Counts + row * tiles + tile, tl.sum(valid.to(tl.int32), 0))
    tl.store(Exceptional + row * tiles + tile,
             tl.sum(((valid & nonfinite) | malformed_padding).to(tl.int32), 0))


@triton.jit
def _unpack(Packed, Active, Counts, Exceptional, Values, Indices, Lengths,
            WIDTH: tl.constexpr, TILES: tl.constexpr, TOPK: tl.constexpr,
            BLOCK: tl.constexpr, COUNT_BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    width = tl.cast(WIDTH, tl.int64)
    tiles = tl.cast(TILES, tl.int64)
    column = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = tl.load(Active + row) != 0
    count_column = tl.arange(0, COUNT_BLOCK).to(tl.int64)
    counts = tl.load(Counts + row * tiles + count_column, mask=count_column < tiles, other=0)
    exceptional = tl.load(Exceptional + row * tiles + count_column,
                          mask=count_column < tiles, other=0)
    total = tl.sum(counts, 0)
    compact = (total <= TOPK) & (tl.sum(exceptional, 0) == 0)
    present = (column < width) & active
    offset = row * width * 2 + column * 2
    value = tl.load(Packed + offset, mask=present, other=-float("inf"), eviction_policy="evict_first")
    index = tl.load(Packed.to(tl.pointer_type(tl.int32)) + offset + 1, mask=present, other=-1, eviction_policy="evict_first")
    if active & compact:
        valid = present & (index >= 0)
        prefix = tl.sum(tl.where(count_column < tile, counts, 0), 0)
        destination = (prefix + tl.cumsum(valid.to(tl.int32), 0) - 1).to(tl.int64)
        tl.store(Values + row * width + destination, value, mask=valid)
        tl.store(Indices + row * width + destination, index, mask=valid)
        # Compacted stores end before total; tail initialization cannot race them.
        tl.store(Values + row * width + column, -float("inf"), mask=(column < width) & (column >= total))
        tl.store(Indices + row * width + column, -1, mask=(column < width) & (column >= total))
    else:
        tl.store(Values + row * width + column, value, mask=column < width)
        tl.store(Indices + row * width + column, index, mask=column < width)
    if tile == 0:
        tl.store(Lengths + row, tl.where(active, tl.where(compact, total, WIDTH), 0))


def _unwrap_tensor(value):
    wrapped = False
    while True:
        if isinstance(value, FunctionalTensor):
            wrapped = True
            value = value.elem
        elif torch._is_functional_tensor(value):
            wrapped = True
            torch._sync(value)
            value = torch._from_functional_tensor(value)
        elif torch._C._functorch.is_functorch_wrapped_tensor(value):
            wrapped = True
            value = torch._C._functorch.get_unwrapped(value)
        else:
            return value, wrapped


def _check_tensor_types(operands):
    if any(not isinstance(value, torch.Tensor) for value in operands):
        raise TypeError("candidate operands must be tensors")
    if any(value.layout != torch.strided or value.is_nested for value in operands):
        raise ValueError("candidate operands must be strided non-nested tensors")
    if not torch.compiler.is_compiling() and get_proxy_mode() is None:
        if any(value.is_neg() for value in operands):
            raise ValueError("candidate operands must not be lazy negated views")
        modes = set()
        for value in operands:
            inner, _ = _unwrap_tensor(value)
            modes.add(inner.fake_mode if isinstance(inner, FakeTensor) else None)
        if len(modes) != 1:
            raise ValueError("candidate operands must share one FakeTensorMode")


def _check_dimensions(packed, topk):
    if packed.ndim != 3 or packed.shape[2] != 2:
        raise ValueError("candidate input must contain rows of FP32 score and int32 ID pairs")
    rows, width, _ = packed.shape
    tiles = triton.cdiv(width, _BLOCK)
    if (min(rows, width) <= 0 or rows * width * 2 >= 2**31 or tiles > _MAX_TILES
            or type(topk) is not int or not 0 < topk <= width):
        raise ValueError("candidate dimensions and selection budget must fit positive int32 extents")
    return rows, width, tiles


def _check_operand_layouts(device, expected):
    for name, tensor, shape, dtype in expected:
        if tuple(tensor.shape) != shape or tensor.device != device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous with shape {shape} on {device}")
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must have dtype {dtype}")


def _byte_span(value):
    inner, wrapped = _unwrap_tensor(value)
    required = inner.element_size()
    start = inner.storage_offset() * required
    storage_span = (inner.untyped_storage()._cdata, start, start + inner.nbytes)
    if not wrapped and not inner.is_meta and not is_fake(inner):
        ptr = inner.data_ptr()
        if ptr % required:
            raise ValueError("candidate operands require naturally aligned storage addresses")
        addr_span = (ptr, ptr + inner.nbytes)
    else:
        addr_span = None
    return storage_span, addr_span


def _check_disjoint(reads, writes):
    seen = [tensor for _, tensor, *_ in reads]
    for name, tensor, *_ in writes:
        if any(tensor is other for other in seen):
            raise ValueError(f"candidate output or scratch {name} overlaps another operand")
        seen.append(tensor)
    if torch.compiler.is_compiling():
        return
    # Compare both storage offsets (covering wrapped, fake, meta, and proxy views)
    # and concrete data_ptr spans (covering independent foreign-storage wrappers).
    spans = [_byte_span(tensor) for _, tensor, *_ in reads]
    for name, tensor, *_ in writes:
        (storage, begin, stop), addr = _byte_span(tensor)
        for (other_storage, left, right), other_addr in spans:
            storage_overlap = storage == other_storage and begin < right and left < stop
            addr_overlap = (
                addr is not None and other_addr is not None
                and addr[0] < other_addr[1] and other_addr[0] < addr[1]
            )
            if storage_overlap or addr_overlap:
                raise ValueError(f"candidate output or scratch {name} overlaps another operand")
        spans.append(((storage, begin, stop), addr))


def _launch_device_context(device, *args):
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    if detect_fake_mode(args) is not None:
        return nullcontext()
    return torch.cuda.device(device)


def _validate_caller_operands(packed, active, values, indices, lengths, *, topk):
    _check_tensor_types((packed, active, values, indices, lengths))
    rows, width, tiles = _check_dimensions(packed, topk)
    expected = (("packed", packed, (rows, width, 2), torch.float32),
                ("active", active, (rows,), torch.bool),
                ("values", values, (rows, width), torch.float32),
                ("indices", indices, (rows, width), torch.int32),
                ("lengths", lengths, (rows,), torch.int32))
    _check_operand_layouts(packed.device, expected)
    _check_disjoint(expected[:2], expected[2:])
    return rows, width, tiles


def validate_candidate_rows(packed, active, values, indices, lengths, counts, exceptional, *, topk):
    """Validate caller-owned data and metadata without reading their contents."""
    _check_tensor_types((packed, active, values, indices, lengths, counts, exceptional))
    rows, width, tiles = _check_dimensions(packed, topk)
    expected = (("packed", packed, (rows, width, 2), torch.float32),
                ("active", active, (rows,), torch.bool),
                ("values", values, (rows, width), torch.float32),
                ("indices", indices, (rows, width), torch.int32),
                ("lengths", lengths, (rows,), torch.int32),
                ("counts", counts, (rows, tiles), torch.int32),
                ("exceptional", exceptional, (rows, tiles), torch.int32))
    _check_operand_layouts(packed.device, expected)
    _check_disjoint(expected[:2], expected[2:])


class PreparedCandidateRows:
    """Retain the selector input for overfull or exceptional rows.

    Valid IDs are nonnegative; ordinary padding is the pair (-inf, -1). A row
    with at most topk valid, finite scores is compacted in input order. Other
    active rows are copied bit-for-bit at their original width, including ties
    and nonfinite scores. Inactive rows have zero length and padding outputs.
    Compaction preserves the selected set, not the selector's atomic emission
    order. Attention reductions and blockwise probability encodings can depend
    on that order and require numerical qualification.
    """

    def __init__(self, packed, active, values, indices, lengths, *, topk, buffers):
        rows, width, tiles = _validate_caller_operands(
            packed, active, values, indices, lengths, topk=topk)
        counts = buffers.zeros((rows, tiles), torch.int32)
        exceptional = buffers.zeros((rows, tiles), torch.int32)
        validate_candidate_rows(packed, active, values, indices, lengths,
                                counts, exceptional, topk=topk)
        self.counts, self.exceptional = counts, exceptional
        self.packed, self.active = packed, active
        self.values, self.indices, self.lengths = values, indices, lengths
        self.rows, self.width, self.tiles, self.topk = rows, width, tiles, topk
        self._functional = False

    def functional(self):
        self._functional = True
        self.packed = self.active = self.values = self.indices = self.lengths = None
        self.counts = self.exceptional = None
        return self

    def __call__(self, packed=None, active=None):
        if not self._functional:
            if packed is not None or active is not None:
                raise ValueError("fixed candidate preprocessing uses the prepared packed and active tensors")
            packed, active = self.packed, self.active
            values, indices, lengths = self.values, self.indices, self.lengths
            counts, exceptional = self.counts, self.exceptional
            if not packed.is_cuda:
                raise ValueError("candidate row preprocessing requires CUDA tensors for launch")
        else:
            if packed is None or active is None:
                raise ValueError("functional candidate preprocessing requires both packed and active tensors")
            _check_tensor_types((packed, active))
            _check_operand_layouts(packed.device, (
                ("packed", packed, (self.rows, self.width, 2), torch.float32),
                ("active", active, (self.rows,), torch.bool),
            ))
            if not torch.compiler.is_compiling() and get_proxy_mode() is None:
                _byte_span(packed)
                _byte_span(active)
            if not packed.is_cuda:
                raise ValueError("candidate row preprocessing requires CUDA tensors for launch")
            values = packed.new_empty((self.rows, self.width), dtype=torch.float32)
            indices = packed.new_empty((self.rows, self.width), dtype=torch.int32)
            lengths = packed.new_empty((self.rows,), dtype=torch.int32)
            counts = packed.new_empty((self.rows, self.tiles), dtype=torch.int32)
            exceptional = packed.new_empty((self.rows, self.tiles), dtype=torch.int32)
        grid = (self.rows, self.tiles)
        with _launch_device_context(packed.device, packed, active, values, indices, lengths, counts, exceptional):
            torch.library.wrap_triton(_count)[grid](
                packed, active, counts, exceptional,
                WIDTH=self.width, TILES=self.tiles, BLOCK=_BLOCK, num_warps=4,
            )
            torch.library.wrap_triton(_unpack)[grid](
                packed, active, counts, exceptional, values, indices, lengths,
                WIDTH=self.width, TILES=self.tiles, TOPK=self.topk,
                BLOCK=_BLOCK, COUNT_BLOCK=triton.next_power_of_2(self.tiles), num_warps=4,
            )
        return values, indices, lengths
