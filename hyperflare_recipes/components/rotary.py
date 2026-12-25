# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rotary embeddings with explicit output storage and prepared CUDA kernels."""

from contextlib import nullcontext
import math

import torch
from torch._subclasses.fake_tensor import FakeTensor, is_fake
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.fx.experimental.symbolic_shapes import (
    guard_or_false,
    guard_or_true,
    statically_known_true,
)
import triton
import triton.language as tl

_MAX_GRID_X = (1 << 31) - 1
_MAX_GRID_Y = 65535
_MAX_INT32 = (1 << 31) - 1
_ROTARY_DIM = 64
_ROTARY_PAIRS = 32
_ROTATE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_CACHED_ROTARY_DTYPES = (torch.float16, torch.bfloat16)
_POSITION_DTYPES = (torch.int32, torch.int64)


def _unwrap_tensor(tensor):
    inner = tensor
    for _ in range(16):
        if isinstance(inner, torch.Tensor):
            if hasattr(torch._subclasses.functional_tensor, "FunctionalTensor") and isinstance(
                inner, torch._subclasses.functional_tensor.FunctionalTensor
            ):
                inner = inner.elem
                continue
            if torch._is_functional_tensor(inner):
                inner = torch._from_functional_tensor(inner)
                continue
            if torch._C._functorch.is_functorch_wrapped_tensor(inner):
                inner = torch._C._functorch.get_unwrapped(inner)
                continue
        break
    return inner


def _tensor_fake_mode(tensor):
    inner = _unwrap_tensor(tensor)
    if is_fake(inner):
        return getattr(inner, "fake_mode", None)
    return None


def _fake_mode_context(tensor):
    mode = _tensor_fake_mode(tensor)
    if mode is None or torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return nullcontext()
    return mode


def _alloc_empty(template, shape, dtype):
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return torch.empty(shape, dtype=dtype, device=template.device)
    with _fake_mode_context(template):
        return template.new_empty(shape, dtype=dtype)


def _alloc_zeros(template, shape, dtype):
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return torch.zeros(shape, dtype=dtype, device=template.device)
    with _fake_mode_context(template):
        return template.new_zeros(shape, dtype=dtype)


def _cuda_is_available():
    return torch.cuda.is_available()


@torch.compiler.assume_constant_result
def _has_cuda_device(device_index):
    if not _cuda_is_available():
        return False
    count = torch.cuda.device_count()
    if device_index is None:
        return count > 0
    return 0 <= device_index < count


def _launch_device_context(tensor):
    device = tensor.device
    if device.type != "cuda" or not _has_cuda_device(device.index):
        return nullcontext()
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    inner = _unwrap_tensor(tensor)
    if is_fake(inner) or isinstance(inner, FakeTensor) or inner.device.type != "cuda":
        return nullcontext()
    return torch.cuda.device(inner.device)


def _is_concrete_int(value):
    return not torch.compiler.is_dynamo_compiling() and type(value) is int


def _guard_false(cond):
    return guard_or_false(cond)


def _guard_true(cond):
    return guard_or_true(cond)


def _known_true(cond):
    return statically_known_true(cond)


def _check_positive_finite(value, name, *, strictly_greater_than=0.0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    val = float(value)
    if not math.isfinite(val) or not (val > strictly_greater_than):
        raise ValueError(f"{name} must be finite and greater than {strictly_greater_than:g}")
    return val


def _check_tensor_types(*tensors):
    fake_mode = None
    has_real = False
    is_dynamo = torch.compiler.is_dynamo_compiling()
    in_trace = is_dynamo or torch.compiler.is_compiling() or get_proxy_mode() is not None
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("rotary operands must be torch.Tensor instances")
        if tensor.layout != torch.strided:
            raise ValueError("rotary operands must use strided layout")
        if is_dynamo:
            continue
        if tensor.is_nested:
            raise ValueError("rotary operands cannot be nested tensors")
        if tensor.is_neg():
            raise ValueError("rotary operands cannot be lazy-negated views")
        if tensor.is_conj():
            raise ValueError("rotary operands cannot be conjugate views")
        mode = _tensor_fake_mode(tensor)
        if mode is not None:
            if has_real and not in_trace:
                raise ValueError("rotary operands cannot mix real and FakeTensor inputs")
            if fake_mode is None:
                fake_mode = mode
            elif fake_mode is not mode:
                raise ValueError("rotary operands cannot mix distinct FakeTensorMode instances")
        else:
            if fake_mode is not None and not in_trace:
                raise ValueError("rotary operands cannot mix real and FakeTensor inputs")
            has_real = True


def _is_contiguous_dense(tensor):
    return bool(tensor.is_contiguous())


def _can_inspect_data_ptr(tensor, *, allow_data_ptr):
    if not allow_data_ptr:
        return False
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return False
    inner = _unwrap_tensor(tensor)
    if is_fake(inner) or isinstance(inner, FakeTensor) or inner.device.type == "meta":
        return False
    return True


def _storage_identity(tensor):
    inner = _unwrap_tensor(tensor)
    try:
        return inner.untyped_storage()._cdata
    except Exception:
        return None


def _check_alignment_and_bounds(tensor, *, offset_elems, span_elems, allow_data_ptr, name):
    if torch.compiler.is_dynamo_compiling():
        return
    elem = tensor.element_size()
    if _can_inspect_data_ptr(tensor, allow_data_ptr=allow_data_ptr):
        base_ptr = int(tensor.data_ptr()) + offset_elems * elem
        if base_ptr % elem != 0:
            raise ValueError(f"{name} must be naturally aligned to {elem} bytes")
    inner = _unwrap_tensor(tensor)
    so = inner.storage_offset()
    if _is_concrete_int(so) and _is_concrete_int(offset_elems) and _is_concrete_int(span_elems):
        if so < 0:
            raise ValueError(f"{name} storage offset must be non-negative")
        try:
            nbytes = int(inner.untyped_storage().nbytes())
        except Exception:
            nbytes = None
        if nbytes is not None and span_elems > 0:
            if (so + offset_elems + span_elems) * elem > nbytes:
                raise ValueError(f"{name} exceeds backing storage bounds")


def _tails_self_overlap_2d_grid(rows, heads, s0, s1, slice_width):
    """Conservative, sound non-overlap check for (rows, heads) slices of width slice_width."""
    if rows <= 1 and heads <= 1:
        return False
    if rows <= 1:
        return s1 < slice_width
    if heads <= 1:
        return s0 < slice_width
    if s0 < slice_width or s1 < slice_width:
        return True
    if s0 >= (heads - 1) * s1 + slice_width or s1 >= (rows - 1) * s0 + slice_width:
        return False
    return True


def _validate_rotary_tensor(tensor, *, dtypes, min_width, allow_data_ptr, name="tensor"):
    if tensor.ndim not in (2, 3):
        raise ValueError(f"{name} must be 2D or 3D")
    if tensor.dtype not in dtypes:
        allowed = ", ".join(str(d) for d in dtypes)
        raise ValueError(f"{name} dtype {tensor.dtype} must be one of ({allowed})")
    width = tensor.shape[-1]
    if _guard_false(width < min_width):
        raise ValueError(f"{name} last dimension must be at least {min_width}")
    last_stride = tensor.stride(-1)
    if _guard_false(last_stride != 1):
        raise ValueError(f"{name} must have unit last-dimension stride")

    rows = tensor.shape[0]
    heads = tensor.shape[1] if tensor.ndim == 3 else 1
    if _guard_false(rows < 0) or _guard_false(heads < 0):
        raise ValueError(f"{name} dimensions must be non-negative")

    s0 = tensor.stride(0)
    s1 = tensor.stride(1) if tensor.ndim == 3 else 0
    if _guard_false(rows > 1) and _guard_false(s0 <= 0):
        raise ValueError(f"{name} row stride must be strictly positive when rows > 1")
    if tensor.ndim == 3 and _guard_false(heads > 1) and _guard_false(s1 <= 0):
        raise ValueError(f"{name} head stride must be strictly positive when heads > 1")

    if (
        _is_concrete_int(rows)
        and _is_concrete_int(heads)
        and _is_concrete_int(s0)
        and _is_concrete_int(s1)
        and _is_concrete_int(width)
    ):
        if rows > 0 and heads > 0:
            # Check full row/head width so rotating a tail cannot clobber another row/head's nonrotary prefix.
            if _tails_self_overlap_2d_grid(rows, heads, s0, s1, width):
                raise ValueError(f"{name} slices overlap in memory")
            full_span = (rows - 1) * s0 + ((heads - 1) * s1 if tensor.ndim == 3 else 0) + width
            _check_alignment_and_bounds(
                tensor,
                offset_elems=0,
                span_elems=full_span,
                allow_data_ptr=allow_data_ptr,
                name=name,
            )


def _concrete_byte_base(tensor, *, allow_data_ptr):
    if torch.compiler.is_dynamo_compiling():
        return None
    if _can_inspect_data_ptr(tensor, allow_data_ptr=allow_data_ptr):
        return ("ptr", tensor.device, int(tensor.data_ptr()))
    cid = _storage_identity(tensor)
    inner = _unwrap_tensor(tensor)
    so = inner.storage_offset()
    if cid is not None and _is_concrete_int(so):
        return ("cdata", tensor.device, cid, so * inner.element_size())
    return None


def _same_address_space(base_a, base_b):
    if base_a is None or base_b is None:
        return False
    if base_a[0] != base_b[0] or base_a[1] != base_b[1]:
        return False
    if base_a[0] == "ptr":
        return True
    return base_a[2] == base_b[2]


def _addr_value(base):
    return base[2] if base[0] == "ptr" else base[3]


def _coalesce_byte_layout(dims, block_bytes):
    """Normalize [(count, step_bytes), ...] and block_bytes by removing size-1/zero-stride axes and merging contiguous dims."""
    if block_bytes <= 0:
        return (), 0
    active = []
    for count, step in dims:
        if count <= 0:
            return (), 0
        if count == 1 or step == 0:
            continue
        active.append((count, step))
    active.sort(key=lambda item: item[1])
    merged_block = block_bytes
    remaining = []
    for count, step in active:
        if not remaining and step == merged_block:
            merged_block *= count
        elif remaining and step == remaining[-1][0] * remaining[-1][1]:
            prev_count, prev_step = remaining[-1]
            remaining[-1] = (prev_count * count, prev_step)
        else:
            remaining.append((count, step))
    return tuple(remaining), merged_block


def _circular_intervals_overlap(start_a, len_a, start_b, len_b, mod):
    if len_a >= mod or len_b >= mod:
        return True
    delta = (start_b - start_a) % mod
    return delta < len_a or (mod - delta) < len_b


def _byte_layouts_overlap(base_a, dims_a, block_a, base_b, dims_b, block_b):
    """Conservative, sound byte-overlap check for bounding boxes and shared-stride interleaved views."""
    dims_a, block_a = _coalesce_byte_layout(dims_a, block_a)
    dims_b, block_b = _coalesce_byte_layout(dims_b, block_b)
    if block_a <= 0 or block_b <= 0:
        return False
    span_a = sum((c - 1) * s for c, s in dims_a) + block_a
    span_b = sum((c - 1) * s for c, s in dims_b) + block_b
    if base_a + span_a <= base_b or base_b + span_b <= base_a:
        return False

    # Check shared-stride modular separation (e.g., qkv.unbind(1), (N, H, 3, D).transpose(1, 2).unbind(1),
    # and interleaved slices sharing an outer period G whose inner spans are disjoint modulo G).
    all_strides = sorted({s for _, s in dims_a} | {s for _, s in dims_b})
    for stride in all_strides:
        outer = [s for s in all_strides if s >= stride]
        period = math.gcd(*outer)
        if period <= max(block_a, block_b):
            continue
        inner_a = sum((c - 1) * s for c, s in dims_a if s % period != 0) + block_a
        inner_b = sum((c - 1) * s for c, s in dims_b if s % period != 0) + block_b
        if not _circular_intervals_overlap(base_a, inner_a, base_b, inner_b, period):
            return False
    return True


def _tensor_byte_layout(tensor, *, tail_offset=0, tail_width=None, allow_data_ptr=True):
    """Return (base_token, addr, dims, block_bytes) for tensor (or its trailing slice), or None if symbolic."""
    if not all(_is_concrete_int(d) for d in tensor.shape):
        return None
    if not all(_is_concrete_int(s) for s in tensor.stride()):
        return None
    base = _concrete_byte_base(tensor, allow_data_ptr=allow_data_ptr)
    if base is None:
        return None
    elem = tensor.element_size()
    if tail_width is None:
        if tensor.numel() == 0:
            return (base, _addr_value(base), (), 0)
        if _is_contiguous_dense(tensor):
            return (base, _addr_value(base), (), int(tensor.numel()) * elem)
        dims = tuple((int(c), int(s) * elem) for c, s in zip(tensor.shape[:-1], tensor.stride()[:-1], strict=True))
        return (base, _addr_value(base), dims, int(tensor.shape[-1]) * elem)

    if not (_is_concrete_int(tail_offset) and _is_concrete_int(tail_width)):
        return None
    if tensor.numel() == 0 or tail_width == 0:
        return (base, _addr_value(base), (), 0)
    dims = tuple((int(c), int(s) * elem) for c, s in zip(tensor.shape[:-1], tensor.stride()[:-1], strict=True))
    return (base, _addr_value(base) + int(tail_offset) * elem, dims, int(tail_width) * elem)


def _layouts_overlap_tensors(
    a,
    b,
    *,
    a_tail_offset=0,
    a_tail_width=None,
    b_tail_offset=0,
    b_tail_width=None,
    allow_data_ptr=True,
):
    if a.device != b.device:
        return False
    la = _tensor_byte_layout(
        a, tail_offset=a_tail_offset, tail_width=a_tail_width, allow_data_ptr=allow_data_ptr
    )
    lb = _tensor_byte_layout(
        b, tail_offset=b_tail_offset, tail_width=b_tail_width, allow_data_ptr=allow_data_ptr
    )
    if la is None or lb is None:
        return False
    base_a, addr_a, dims_a, block_a = la
    base_b, addr_b, dims_b, block_b = lb
    if not _same_address_space(base_a, base_b):
        return False
    return _byte_layouts_overlap(addr_a, dims_a, block_a, addr_b, dims_b, block_b)


def _exact_same_layout_and_address(a, b, *, allow_data_ptr):
    if a.device != b.device or a.dtype != b.dtype or a.ndim != b.ndim:
        return False
    if not all(_known_true(x == y) for x, y in zip(a.shape, b.shape, strict=True)):
        return False
    if not all(_known_true(x == y) for x, y in zip(a.stride(), b.stride(), strict=True)):
        return False
    base_a = _concrete_byte_base(a, allow_data_ptr=allow_data_ptr)
    base_b = _concrete_byte_base(b, allow_data_ptr=allow_data_ptr)
    if not _same_address_space(base_a, base_b):
        return False
    return _addr_value(base_a) == _addr_value(base_b)


def _validate_positions(positions, *, expected_device, name="positions"):
    _check_tensor_types(positions)
    if positions.ndim < 1:
        raise ValueError(f"{name} must have at least one dimension")
    if positions.dtype not in _POSITION_DTYPES:
        raise ValueError(f"{name} dtype {positions.dtype} must be int32 or int64")
    if not _is_contiguous_dense(positions):
        raise ValueError(f"{name} must be contiguous")
    if expected_device is not None and positions.device != expected_device:
        raise ValueError(f"{name} device {positions.device} does not match {expected_device}")
    rows = positions.numel()
    if _guard_false(rows > _MAX_GRID_X):
        raise ValueError(f"{name} row count exceeds CUDA gridDim.x limit ({_MAX_GRID_X})")
    return rows


def _validate_frequencies(frequencies, *, expected_device, name="frequencies"):
    _check_tensor_types(frequencies)
    if frequencies.ndim != 1 or _guard_false(frequencies.shape[0] != _ROTARY_PAIRS):
        raise ValueError(f"{name} must have shape ({_ROTARY_PAIRS},)")
    if frequencies.dtype != torch.float32:
        raise ValueError(f"{name} must have dtype torch.float32")
    if not _is_contiguous_dense(frequencies):
        raise ValueError(f"{name} must be contiguous")
    if expected_device is not None and frequencies.device != expected_device:
        raise ValueError(f"{name} device {frequencies.device} does not match {expected_device}")


def _validate_angles_buffer(values, *, rows, split, expected_device, name="values"):
    _check_tensor_types(values)
    expected_shape = (rows, _ROTARY_DIM) if split else (rows, _ROTARY_PAIRS, 2)
    if values.ndim != len(expected_shape) or any(
        _guard_false(a != b) for a, b in zip(values.shape, expected_shape, strict=True)
    ):
        raise ValueError(f"{name} must have shape {expected_shape}")
    if values.dtype != torch.float32:
        raise ValueError(f"{name} must have dtype torch.float32")
    if not _is_contiguous_dense(values):
        raise ValueError(f"{name} must be contiguous")
    if expected_device is not None and values.device != expected_device:
        raise ValueError(f"{name} device {values.device} does not match {expected_device}")


@torch.library.custom_op("flare::rotary_guard_storage", mutates_args=("anchor",))
def _rotary_guard_storage(
    anchor: torch.Tensor,
    others: list[torch.Tensor],
    tail_offset: int,
    tail_width: int,
    split: bool,
    heads_per_cta: int,
    expected_rows: int = -1,
    expected_heads: int = -1,
    expected_row_stride: int = -1,
    expected_head_stride: int = -1,
) -> None:
    _check_tensor_types(anchor, *others)
    if tail_width == 0:
        if len(others) != 2:
            raise ValueError("rotary angle storage guard expects positions and frequencies")
        positions, frequencies = others
        rows = _validate_positions(positions, expected_device=anchor.device)
        if expected_rows >= 0 and rows != expected_rows:
            raise ValueError("rotary position count changed after tracing")
        _validate_frequencies(frequencies, expected_device=anchor.device)
        _validate_angles_buffer(anchor, rows=rows, split=split, expected_device=anchor.device)
        _check_alignment_and_bounds(
            anchor, offset_elems=0, span_elems=anchor.numel(), allow_data_ptr=True, name="values"
        )
        _check_alignment_and_bounds(
            positions, offset_elems=0, span_elems=rows, allow_data_ptr=True, name="positions"
        )
        _check_alignment_and_bounds(
            frequencies,
            offset_elems=0,
            span_elems=_ROTARY_PAIRS,
            allow_data_ptr=True,
            name="frequencies",
        )
        if _layouts_overlap_tensors(anchor, positions, allow_data_ptr=True):
            raise ValueError("rotary angles output must not alias positions")
        if _layouts_overlap_tensors(anchor, frequencies, allow_data_ptr=True):
            raise ValueError("rotary angles output must not alias frequencies")
        return

    _validate_rotary_tensor(
        anchor,
        dtypes=_ROTATE_DTYPES,
        min_width=tail_width,
        allow_data_ptr=True,
        name="tensor",
    )
    if anchor.shape[-1] - tail_width != tail_offset:
        raise ValueError("rotary target width changed after tracing")
    rows = anchor.shape[0]
    heads = anchor.shape[1] if anchor.ndim == 3 else 1
    row_stride = anchor.stride(0)
    head_stride = anchor.stride(1) if anchor.ndim == 3 else 0
    if expected_rows >= 0 and rows != expected_rows:
        raise ValueError("rotary target row count changed after tracing")
    if expected_heads >= 0 and heads != expected_heads:
        raise ValueError("rotary target head count changed after tracing")
    if expected_row_stride >= 0 and row_stride != expected_row_stride:
        raise ValueError("rotary target row stride changed after tracing")
    if expected_head_stride >= 0 and head_stride != expected_head_stride:
        raise ValueError("rotary target head stride changed after tracing")
    if rows > _MAX_GRID_X:
        raise ValueError(f"rotary row count exceeds CUDA gridDim.x limit ({_MAX_GRID_X})")
    cta_heads = heads_per_cta if heads_per_cta > 0 else 1
    grid_y = triton.cdiv(heads, cta_heads)
    if grid_y > _MAX_GRID_Y:
        raise ValueError(f"rotary head grid exceeds CUDA gridDim.y limit ({_MAX_GRID_Y})")
    if len(others) == 1:
        (values,) = others
        _validate_angles_buffer(values, rows=rows, split=split, expected_device=anchor.device)
        _check_alignment_and_bounds(
            values, offset_elems=0, span_elems=values.numel(), allow_data_ptr=True, name="values"
        )
        if _layouts_overlap_tensors(
            anchor, values, a_tail_offset=tail_offset, a_tail_width=tail_width, allow_data_ptr=True
        ):
            raise ValueError("rotary target tensor must not alias shared angles")
    elif len(others) == 2:
        positions, frequencies = others
        pos_rows = _validate_positions(positions, expected_device=anchor.device)
        if pos_rows != rows:
            raise ValueError("positions count must match tensor.shape[0]")
        _validate_frequencies(frequencies, expected_device=anchor.device)
        _check_alignment_and_bounds(
            positions, offset_elems=0, span_elems=pos_rows, allow_data_ptr=True, name="positions"
        )
        _check_alignment_and_bounds(
            frequencies,
            offset_elems=0,
            span_elems=_ROTARY_PAIRS,
            allow_data_ptr=True,
            name="frequencies",
        )
        if _layouts_overlap_tensors(
            anchor,
            positions,
            a_tail_offset=tail_offset,
            a_tail_width=tail_width,
            allow_data_ptr=True,
        ):
            raise ValueError("rotary target tensor must not alias positions")
        if _layouts_overlap_tensors(
            anchor,
            frequencies,
            a_tail_offset=tail_offset,
            a_tail_width=tail_width,
            allow_data_ptr=True,
        ):
            raise ValueError("rotary target tensor must not alias frequencies")
    else:
        raise ValueError("unexpected rotary guard operand count")


@_rotary_guard_storage.register_fake
def _rotary_guard_storage_fake(
    anchor: torch.Tensor,
    others: list[torch.Tensor],
    tail_offset: int,
    tail_width: int,
    split: bool,
    heads_per_cta: int,
    expected_rows: int = -1,
    expected_heads: int = -1,
    expected_row_stride: int = -1,
    expected_head_stride: int = -1,
) -> None:
    pass


def _emit_storage_guard(
    anchor,
    others,
    *,
    tail_offset,
    tail_width,
    split=False,
    heads_per_cta=1,
    expected_rows=-1,
    expected_heads=-1,
    expected_row_stride=-1,
    expected_head_stride=-1,
):
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        _rotary_guard_storage(
            anchor,
            list(others),
            tail_offset,
            tail_width,
            bool(split),
            int(heads_per_cta),
            expected_rows if _is_concrete_int(expected_rows) else -1,
            expected_heads if _is_concrete_int(expected_heads) else -1,
            expected_row_stride if _is_concrete_int(expected_row_stride) else -1,
            expected_head_stride if _is_concrete_int(expected_head_stride) else -1,
        )


@triton.jit
def _angles(Positions, Frequencies, Angles, SPLIT: tl.constexpr = False):
    row = tl.program_id(0).to(tl.int64)
    pair = tl.arange(0, 32).to(tl.int64)
    position = tl.maximum(tl.load(Positions + row), 0).to(tl.float32)
    angle = position * tl.load(Frequencies + pair)
    cos = tl.cos(angle)
    sin = tl.sin(angle)
    base = row * 64
    if SPLIT:
        tl.store(Angles + (base + pair), cos)
        tl.store(Angles + (base + 32 + pair), sin)
    else:
        tl.store(Angles + (base + 2 * pair), cos)
        tl.store(Angles + (base + 2 * pair + 1), sin)


@triton.jit
def _rotate(Values, Positions, Frequencies, ROW_STRIDE, HEAD_STRIDE, OFFSET, SIGN: tl.constexpr,
            Angles=None, SHARED_ANGLES: tl.constexpr = False, SPLIT_ANGLES: tl.constexpr = False):
    """Rotate one row's head in place: its last 64 values hold 32 interleaved pairs."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    pair = tl.arange(0, 32).to(tl.int64)
    if SHARED_ANGLES:
        angle_base = row * 64
        if SPLIT_ANGLES:
            cos = tl.load(Angles + (angle_base + pair))
            sin = tl.load(Angles + (angle_base + 32 + pair)) * SIGN
        else:
            cos = tl.load(Angles + (angle_base + 2 * pair))
            sin = tl.load(Angles + (angle_base + 2 * pair + 1)) * SIGN
    else:
        angle = tl.load(Positions + row).to(tl.float32) * tl.load(Frequencies + pair)
        cos, sin = tl.cos(angle), tl.sin(angle) * SIGN
    offset_a = row * ROW_STRIDE + head * HEAD_STRIDE + OFFSET + 2 * pair
    offset_b = offset_a + 1
    a = tl.load(Values + offset_a).to(tl.float32)
    b = tl.load(Values + offset_b).to(tl.float32)
    tl.store(Values + offset_a, (a * cos - b * sin).to(Values.dtype.element_ty))
    tl.store(Values + offset_b, (a * sin + b * cos).to(Values.dtype.element_ty))


@triton.jit
def _rotate_grouped(Values, Angles, ROW_STRIDE, HEAD_STRIDE, OFFSET, HEADS,
                    SIGN: tl.constexpr, SPLIT_ANGLES: tl.constexpr, HEADS_PER_CTA: tl.constexpr):
    """Rotate HEADS_PER_CTA heads per CTA, reusing shared FP32 (cos, sin) in registers."""
    row = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)
    pair = tl.arange(0, 32).to(tl.int64)
    angle_base = row * 64
    if SPLIT_ANGLES:
        cos = tl.load(Angles + (angle_base + pair))
        sin = tl.load(Angles + (angle_base + 32 + pair)) * SIGN
    else:
        cos = tl.load(Angles + (angle_base + 2 * pair))
        sin = tl.load(Angles + (angle_base + 2 * pair + 1)) * SIGN
    row_offset = row * ROW_STRIDE + OFFSET + 2 * pair
    h0 = h_block * HEADS_PER_CTA
    for hi in tl.static_range(HEADS_PER_CTA):
        h = h0 + hi
        if h < HEADS:
            offset_a = row_offset + h * HEAD_STRIDE
            offset_b = offset_a + 1
            a = tl.load(Values + offset_a).to(tl.float32)
            b = tl.load(Values + offset_b).to(tl.float32)
            tl.store(Values + offset_a, (a * cos - b * sin).to(Values.dtype.element_ty))
            tl.store(Values + offset_b, (a * sin + b * cos).to(Values.dtype.element_ty))


class PreparedRotaryAngles:
    """Compute FP32 sine/cosine pairs once for consumers sharing token positions and frequencies."""

    def __init__(self, positions, frequencies, *, buffers=None, split=False):
        if not isinstance(split, bool):
            raise TypeError("split must be a bool")
        _check_tensor_types(positions, frequencies)
        rows = _validate_positions(positions, expected_device=None)
        _validate_frequencies(frequencies, expected_device=positions.device)
        allow_ptr = not torch.compiler.is_compiling() and get_proxy_mode() is None
        _check_alignment_and_bounds(
            positions, offset_elems=0, span_elems=rows, allow_data_ptr=allow_ptr, name="positions"
        )
        _check_alignment_and_bounds(
            frequencies,
            offset_elems=0,
            span_elems=_ROTARY_PAIRS,
            allow_data_ptr=allow_ptr,
            name="frequencies",
        )
        shape = (rows, _ROTARY_DIM) if split else (rows, _ROTARY_PAIRS, 2)
        if buffers is None:
            values = _alloc_zeros(positions, shape, torch.float32)
        else:
            values = buffers.zeros(shape, torch.float32)
            _check_tensor_types(positions, frequencies, values)
            _validate_angles_buffer(
                values, rows=rows, split=split, expected_device=positions.device, name="values"
            )
            _check_alignment_and_bounds(
                values,
                offset_elems=0,
                span_elems=values.numel(),
                allow_data_ptr=allow_ptr,
                name="values",
            )
            if _layouts_overlap_tensors(values, positions, allow_data_ptr=allow_ptr):
                raise ValueError("allocated rotary angles buffer must not alias positions")
            if _layouts_overlap_tensors(values, frequencies, allow_data_ptr=allow_ptr):
                raise ValueError("allocated rotary angles buffer must not alias frequencies")

        self.positions = positions
        self.frequencies = frequencies
        self.split = split
        self.rows = rows
        self.device = positions.device
        self.values = values
        self._functional = False
        self._computed = False

    def functional(self):
        if not self._functional:
            if self.positions is not None:
                self.rows = self.positions.numel()
            self.positions = self.values = None
            self._functional = True
        return self

    def __call__(self, positions=None):
        allow_ptr = not torch.compiler.is_compiling() and get_proxy_mode() is None
        is_functional = self._functional or self.values is None
        if is_functional:
            if positions is None:
                raise ValueError("functional PreparedRotaryAngles requires explicit positions")
            _check_tensor_types(positions, self.frequencies)
            rows = _validate_positions(positions, expected_device=self.frequencies.device)
            _validate_frequencies(self.frequencies, expected_device=positions.device)
            shape = (rows, _ROTARY_DIM) if self.split else (rows, _ROTARY_PAIRS, 2)
            values = _alloc_empty(positions, shape, torch.float32)
        else:
            positions = self.positions if positions is None else positions
            values = self.values
            _check_tensor_types(positions, self.frequencies, values)
            rows = _validate_positions(positions, expected_device=self.frequencies.device)
            _validate_frequencies(self.frequencies, expected_device=positions.device)
            _validate_angles_buffer(
                values, rows=rows, split=self.split, expected_device=positions.device
            )

        _check_alignment_and_bounds(
            positions, offset_elems=0, span_elems=rows, allow_data_ptr=allow_ptr, name="positions"
        )
        _check_alignment_and_bounds(
            self.frequencies,
            offset_elems=0,
            span_elems=_ROTARY_PAIRS,
            allow_data_ptr=allow_ptr,
            name="frequencies",
        )
        _check_alignment_and_bounds(
            values,
            offset_elems=0,
            span_elems=values.numel(),
            allow_data_ptr=allow_ptr,
            name="values",
        )
        if _layouts_overlap_tensors(values, positions, allow_data_ptr=allow_ptr):
            raise ValueError("rotary angles output must not alias positions")
        if _layouts_overlap_tensors(values, self.frequencies, allow_data_ptr=allow_ptr):
            raise ValueError("rotary angles output must not alias frequencies")

        _emit_storage_guard(
            values,
            (positions, self.frequencies),
            tail_offset=0,
            tail_width=0,
            split=self.split,
            heads_per_cta=0,
            expected_rows=rows,
        )
        if _known_true(rows == 0):
            if not is_functional:
                self._computed = True
            return values
        with _launch_device_context(positions):
            torch.library.wrap_triton(_angles)[(rows,)](
                positions, self.frequencies, values, self.split
            )
        if not is_functional:
            self._computed = True
        return values

    def apply(self, tensor, values=None, *, inverse=False):
        if not isinstance(inverse, bool):
            raise TypeError("inverse must be a bool")
        if values is None:
            if self.values is None:
                raise ValueError("functional PreparedRotaryAngles.apply requires explicit values")
            if not self._computed:
                raise RuntimeError(
                    "PreparedRotaryAngles must be invoked before apply() with bound values"
                )
            values = self.values
        _check_tensor_types(tensor, values, self.frequencies)
        allow_ptr = not torch.compiler.is_compiling() and get_proxy_mode() is None
        _validate_rotary_tensor(
            tensor,
            dtypes=_ROTATE_DTYPES,
            min_width=_ROTARY_DIM,
            allow_data_ptr=allow_ptr,
            name="tensor",
        )
        rows = tensor.shape[0]
        _validate_angles_buffer(
            values, rows=rows, split=self.split, expected_device=tensor.device
        )
        _validate_frequencies(self.frequencies, expected_device=tensor.device)
        _check_alignment_and_bounds(
            values,
            offset_elems=0,
            span_elems=values.numel(),
            allow_data_ptr=allow_ptr,
            name="values",
        )
        offset = tensor.shape[-1] - _ROTARY_DIM
        if _layouts_overlap_tensors(
            tensor, values, a_tail_offset=offset, a_tail_width=_ROTARY_DIM, allow_data_ptr=allow_ptr
        ):
            raise ValueError("rotary target tensor must not alias shared angles")

        heads = tensor.shape[1] if tensor.ndim == 3 else 1
        if _guard_false(rows > _MAX_GRID_X):
            raise ValueError(f"rotary row count exceeds CUDA gridDim.x limit ({_MAX_GRID_X})")
        if _guard_false(heads >= 4):
            per_cta = 8 if _known_true(heads % 8 == 0) else 4
            grid_y = triton.cdiv(heads, per_cta)
        else:
            per_cta = None
            grid_y = heads
        if _guard_false(grid_y > _MAX_GRID_Y):
            raise ValueError(f"rotary head grid exceeds CUDA gridDim.y limit ({_MAX_GRID_Y})")

        row_stride = tensor.stride(0)
        head_stride = tensor.stride(1) if tensor.ndim == 3 else 0
        _emit_storage_guard(
            tensor,
            (values,),
            tail_offset=offset,
            tail_width=_ROTARY_DIM,
            split=self.split,
            heads_per_cta=per_cta if per_cta is not None else 1,
            expected_rows=rows,
            expected_heads=heads,
            expected_row_stride=row_stride,
            expected_head_stride=head_stride,
        )
        if _known_true(rows == 0) or _known_true(heads == 0):
            return
        with _launch_device_context(tensor):
            if per_cta is not None:
                torch.library.wrap_triton(_rotate_grouped)[(rows, grid_y)](
                    tensor, values, tensor.stride(0), tensor.stride(1), offset, heads,
                    -1 if inverse else 1, self.split, per_cta, num_warps=1,
                )
            else:
                torch.library.wrap_triton(_rotate)[(rows, heads)](
                    tensor, values, self.frequencies, tensor.stride(0),
                    tensor.stride(1) if tensor.ndim == 3 else 0, offset,
                    -1 if inverse else 1, values, True, self.split,
                )


def _validate_cached_rotary(q, k, cache, positions, q_out, k_out, interleave, *, allow_data_ptr):
    if not isinstance(interleave, bool):
        raise TypeError("interleave must be a bool")
    _check_tensor_types(q, k, cache, positions, q_out, k_out)
    device = q.device
    if allow_data_ptr:
        if device.type != "cuda":
            raise ValueError("apply_cached_rotary requires CUDA tensors")
    elif device.type not in ("cuda", "meta"):
        raise ValueError("apply_cached_rotary requires CUDA or meta tensors")

    for tensor, name in (
        (k, "k"),
        (cache, "cache"),
        (positions, "positions"),
        (q_out, "q_out"),
        (k_out, "k_out"),
    ):
        if tensor.device != device:
            raise ValueError(f"{name} device {tensor.device} does not match q device {device}")

    if q.ndim != 3 or k.ndim != 3 or q_out.ndim != 3 or k_out.ndim != 3:
        raise ValueError("q, k, q_out, and k_out must be 3D tensors (nnz, heads, head_dim)")
    if q.dtype not in _CACHED_ROTARY_DTYPES:
        raise ValueError(f"q dtype {q.dtype} must be float16 or bfloat16")
    for tensor, name in ((k, "k"), (q_out, "q_out"), (k_out, "k_out")):
        if tensor.dtype != q.dtype:
            raise ValueError(f"{name} dtype {tensor.dtype} must match q dtype {q.dtype}")

    nnz, _, head_dim = q.shape
    if _guard_false(k.shape[0] != nnz) or _guard_false(k.shape[2] != head_dim):
        raise ValueError("k must match q on token and head_dim dimensions")
    if any(_guard_false(a != b) for a, b in zip(q_out.shape, q.shape, strict=True)):
        raise ValueError("q_out shape must match q shape")
    if any(_guard_false(a != b) for a, b in zip(k_out.shape, k.shape, strict=True)):
        raise ValueError("k_out shape must match k shape")

    if cache.ndim != 2 or cache.dtype != torch.float32 or not _is_contiguous_dense(cache):
        raise ValueError("cache must be a contiguous 2D float32 tensor")
    rotary_dim = cache.shape[1]
    if _guard_false(rotary_dim <= 0) or _guard_false(rotary_dim > head_dim):
        raise ValueError("cache rotary_dim must satisfy 0 < rotary_dim <= head_dim")
    if _is_concrete_int(rotary_dim) and rotary_dim % 2 != 0:
        raise ValueError("cache rotary_dim must be even")
    if _is_concrete_int(head_dim) and _is_concrete_int(rotary_dim) and head_dim in (64, 128, 256, 512):
        # FlashInfer's vectorized RoPE kernel issues 16-byte loads on both the FP32 cos/sin cache
        # (at offset 0 and rotary_dim // 2) and, for non-interleaved mode, the FP16/BF16 second half
        # (at offset rotary_dim // 2).
        rotary_align = 8 if interleave else 16
        if rotary_dim % rotary_align != 0:
            raise ValueError(
                f"cache rotary_dim ({rotary_dim}) must be a multiple of {rotary_align} "
                f"for head_dim={head_dim} and interleave={interleave}"
            )
    if _guard_false(cache.shape[0] <= 0) and _guard_false(nnz > 0):
        raise ValueError("cache must be non-empty when nnz > 0")

    if positions.ndim != 1 or positions.dtype not in _POSITION_DTYPES or not _is_contiguous_dense(positions):
        raise ValueError("positions must be a contiguous 1D int32 or int64 tensor")
    if _guard_false(positions.shape[0] != nnz):
        raise ValueError("positions length must match q.shape[0]")
    if _guard_false(positions.shape[0] > _MAX_GRID_X):
        raise ValueError(f"positions row count exceeds CUDA gridDim.x limit ({_MAX_GRID_X})")

    for tensor, name in ((q, "q"), (k, "k")):
        if _guard_false(tensor.stride(-1) != 1):
            raise ValueError(f"{name} must have unit last-dimension stride")
        if _guard_false(tensor.shape[0] > 1) and _guard_false(tensor.stride(0) < 0):
            raise ValueError(f"{name} row stride must be non-negative")
        if _guard_false(tensor.shape[1] > 1) and _guard_false(tensor.stride(1) < 0):
            raise ValueError(f"{name} head stride must be non-negative")
        if _is_concrete_int(tensor.shape[0]) and _is_concrete_int(tensor.shape[1]) and _is_concrete_int(head_dim):
            if tensor.shape[0] > 0 and tensor.shape[1] > 0 and head_dim > 0:
                span = (tensor.shape[0] - 1) * tensor.stride(0) + (tensor.shape[1] - 1) * tensor.stride(1) + head_dim
                _check_alignment_and_bounds(
                    tensor, offset_elems=0, span_elems=span, allow_data_ptr=allow_data_ptr, name=name
                )

    _validate_rotary_tensor(
        q_out,
        dtypes=_CACHED_ROTARY_DTYPES,
        min_width=1,
        allow_data_ptr=allow_data_ptr,
        name="q_out",
    )
    _validate_rotary_tensor(
        k_out,
        dtypes=_CACHED_ROTARY_DTYPES,
        min_width=1,
        allow_data_ptr=allow_data_ptr,
        name="k_out",
    )
    # FlashInfer's BatchQKApplyRotaryPosIdsCosSinCache issues 16-byte vectorized loads/stores per
    # (row, head) slice and 16-byte float4 loads from cos_sin_cache.
    for tensor, name in ((q, "q"), (k, "k"), (q_out, "q_out"), (k_out, "k_out")):
        if _is_concrete_int(tensor.shape[0]) and _is_concrete_int(tensor.shape[1]) and _is_concrete_int(head_dim):
            if tensor.shape[0] == 0 or tensor.shape[1] == 0:
                continue
            elem = tensor.element_size()
            if _can_inspect_data_ptr(tensor, allow_data_ptr=allow_data_ptr):
                if int(tensor.data_ptr()) % 16 != 0:
                    raise ValueError(f"{name} base address must be 16-byte aligned for cached rotary")
            else:
                so = tensor.storage_offset()
                if _is_concrete_int(so) and (so * elem) % 16 != 0:
                    raise ValueError(f"{name} storage offset must be 16-byte aligned for cached rotary")
            s0 = tensor.stride(0)
            if tensor.shape[0] > 1 and _is_concrete_int(s0) and (s0 * elem) % 16 != 0:
                raise ValueError(f"{name} row stride must be 16-byte aligned for cached rotary")
            s1 = tensor.stride(1)
            if tensor.shape[1] > 1 and _is_concrete_int(s1) and (s1 * elem) % 16 != 0:
                raise ValueError(f"{name} head stride must be 16-byte aligned for cached rotary")

    if _is_concrete_int(cache.shape[0]) and _is_concrete_int(nnz) and cache.shape[0] > 0 and nnz > 0:
        if _can_inspect_data_ptr(cache, allow_data_ptr=allow_data_ptr):
            if int(cache.data_ptr()) % 16 != 0:
                raise ValueError("cache base address must be 16-byte aligned for cached rotary")
        else:
            so = cache.storage_offset()
            if _is_concrete_int(so) and (so * cache.element_size()) % 16 != 0:
                raise ValueError("cache storage offset must be 16-byte aligned for cached rotary")
    _check_alignment_and_bounds(
        cache, offset_elems=0, span_elems=cache.numel(), allow_data_ptr=allow_data_ptr, name="cache"
    )
    _check_alignment_and_bounds(
        positions,
        offset_elems=0,
        span_elems=positions.numel(),
        allow_data_ptr=allow_data_ptr,
        name="positions",
    )

    if not _exact_same_layout_and_address(q_out, q, allow_data_ptr=allow_data_ptr):
        if _layouts_overlap_tensors(q_out, q, allow_data_ptr=allow_data_ptr):
            raise ValueError("q_out cannot partially alias q")
    if not _exact_same_layout_and_address(k_out, k, allow_data_ptr=allow_data_ptr):
        if _layouts_overlap_tensors(k_out, k, allow_data_ptr=allow_data_ptr):
            raise ValueError("k_out cannot partially alias k")

    for out_tensor, out_name, other, other_name in (
        (q_out, "q_out", k, "k"),
        (q_out, "q_out", k_out, "k_out"),
        (k_out, "k_out", q, "q"),
    ):
        if _layouts_overlap_tensors(out_tensor, other, allow_data_ptr=allow_data_ptr):
            raise ValueError(f"{out_name} must not alias {other_name}")

    for out_tensor, out_name in ((q_out, "q_out"), (k_out, "k_out")):
        for aux, aux_name in ((cache, "cache"), (positions, "positions")):
            if _layouts_overlap_tensors(out_tensor, aux, allow_data_ptr=allow_data_ptr):
                raise ValueError(f"{out_name} must not alias {aux_name}")


@torch.library.custom_op("flare::cached_rotary", mutates_args=("q_out", "k_out"))
def apply_cached_rotary(q: torch.Tensor, k: torch.Tensor, cache: torch.Tensor,
                        positions: torch.Tensor, q_out: torch.Tensor, k_out: torch.Tensor,
                        interleave: bool) -> None:
    """Apply cached RoPE with shape, alignment, aliasing, and eager position-bounds checks.

    Under CUDA stream capture, position bounds [0, cache.shape[0]) are a caller admission/preparation
    invariant so no host synchronization or steady-state validation kernel is recorded in the graph.
    """
    _validate_cached_rotary(
        q, k, cache, positions, q_out, k_out, interleave, allow_data_ptr=True
    )
    if q.shape[0] == 0 or (q.shape[1] == 0 and k.shape[1] == 0):
        return
    from flashinfer.rope import get_rope_module

    cache_len = int(cache.shape[0])
    with _launch_device_context(q):
        if not torch.cuda.is_current_stream_capturing():
            if positions.dtype == torch.int32 and cache_len > _MAX_INT32:
                out_of_range = (positions < 0).any()
            else:
                out_of_range = ((positions < 0) | (positions >= cache_len)).any()
            if bool(out_of_range.item()):
                raise ValueError(f"positions values must be in [0, {cache_len})")
        get_rope_module().apply_rope_pos_ids_cos_sin_cache(
            q, k, q_out, k_out, cache, positions, interleave
        )


@apply_cached_rotary.register_fake
def _fake_cached_rotary(q, k, cache, positions, q_out, k_out, interleave):
    _validate_cached_rotary(
        q, k, cache, positions, q_out, k_out, interleave, allow_data_ptr=False
    )


def prepare_cached_rotary(session):
    from flashinfer.rope import get_rope_module
    from ignition.preparation.tuning import register_finalizer

    register_finalizer(session, get_rope_module)


class CompressedRotary:
    def __init__(self, config, device):
        text = config.text
        scaling = text["rope_scaling"]
        rope_theta = _check_positive_finite(text["rope_theta"], "rope_theta", strictly_greater_than=1.0)
        compress_theta = _check_positive_finite(
            text["compress_rope_theta"], "compress_rope_theta", strictly_greater_than=1.0
        )
        original = _check_positive_finite(scaling["original_max_position_embeddings"], "original_max_position_embeddings")
        beta_fast = _check_positive_finite(scaling["beta_fast"], "beta_fast")
        beta_slow = _check_positive_finite(scaling["beta_slow"], "beta_slow")
        factor = _check_positive_finite(scaling["factor"], "factor")

        self.frequencies = {}
        dims = torch.arange(_ROTARY_PAIRS, device=device, dtype=torch.float32)
        for compressed in (False, True):
            base = compress_theta if compressed else rope_theta
            frequencies = 1 / base ** (dims / _ROTARY_PAIRS)
            if compressed:
                def boundary(rotations, original=original, base=base):
                    return _ROTARY_DIM * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

                low = max(math.floor(boundary(beta_fast)), 0)
                high = min(math.ceil(boundary(beta_slow)), _ROTARY_DIM - 1)
                smooth = 1 - ((dims - low) / max(high - low, 1e-3)).clamp(0, 1)
                frequencies = frequencies / factor * (1 - smooth) + frequencies * smooth
            from ignition.preparation.persistent import persistent_copy
            self.frequencies[compressed] = persistent_copy(frequencies)

    def apply(self, tensor, positions, *, compressed, inverse=False):
        """Rotate the last 64 values of each row (and head) in place, in FP32."""
        if not isinstance(compressed, bool):
            raise TypeError("compressed must be a bool")
        if not isinstance(inverse, bool):
            raise TypeError("inverse must be a bool")
        freq = self.frequencies[compressed]
        _check_tensor_types(tensor, positions, freq)
        allow_ptr = not torch.compiler.is_compiling() and get_proxy_mode() is None
        _validate_rotary_tensor(
            tensor,
            dtypes=_ROTATE_DTYPES,
            min_width=_ROTARY_DIM,
            allow_data_ptr=allow_ptr,
            name="tensor",
        )
        rows = tensor.shape[0]
        pos_rows = _validate_positions(positions, expected_device=tensor.device)
        if _guard_false(pos_rows != rows):
            raise ValueError("positions count must match tensor.shape[0]")
        _validate_frequencies(freq, expected_device=tensor.device)
        _check_alignment_and_bounds(
            positions, offset_elems=0, span_elems=pos_rows, allow_data_ptr=allow_ptr, name="positions"
        )
        _check_alignment_and_bounds(
            freq, offset_elems=0, span_elems=_ROTARY_PAIRS, allow_data_ptr=allow_ptr, name="frequencies"
        )
        offset = tensor.shape[-1] - _ROTARY_DIM
        if _layouts_overlap_tensors(
            tensor, positions, a_tail_offset=offset, a_tail_width=_ROTARY_DIM, allow_data_ptr=allow_ptr
        ):
            raise ValueError("rotary target tensor must not alias positions")
        if _layouts_overlap_tensors(
            tensor, freq, a_tail_offset=offset, a_tail_width=_ROTARY_DIM, allow_data_ptr=allow_ptr
        ):
            raise ValueError("rotary target tensor must not alias frequencies")

        heads = tensor.shape[1] if tensor.ndim == 3 else 1
        if _guard_false(rows > _MAX_GRID_X):
            raise ValueError(f"rotary row count exceeds CUDA gridDim.x limit ({_MAX_GRID_X})")
        if _guard_false(heads > _MAX_GRID_Y):
            raise ValueError(f"rotary head count exceeds CUDA gridDim.y limit ({_MAX_GRID_Y})")

        row_stride = tensor.stride(0)
        head_stride = tensor.stride(1) if tensor.ndim == 3 else 0
        _emit_storage_guard(
            tensor,
            (positions, freq),
            tail_offset=offset,
            tail_width=_ROTARY_DIM,
            split=False,
            heads_per_cta=1,
            expected_rows=rows,
            expected_heads=heads,
            expected_row_stride=row_stride,
            expected_head_stride=head_stride,
        )
        if _known_true(rows == 0) or _known_true(heads == 0):
            return
        with _launch_device_context(tensor):
            torch.library.wrap_triton(_rotate)[(rows, heads)](
                tensor, positions, freq, tensor.stride(0),
                tensor.stride(1) if tensor.ndim == 3 else 0, offset,
                -1 if inverse else 1, None, False,
            )
