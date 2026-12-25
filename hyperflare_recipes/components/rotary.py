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


def _ceil_div(num, den):
    return -((-num) // den)


def _floor_div(num, den):
    return num // den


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
    if not tensor.is_contiguous():
        return False
    if tensor.ndim == 0:
        return True
    last_stride = tensor.stride(-1)
    return _guard_true(last_stride == 1)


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
    """Return True if any distinct (r, h) in [0, rows) x [0, heads) have overlapping [0, slice_width) slices."""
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
    g = math.gcd(s0, s1)
    if g >= slice_width:
        return (s1 // g) < rows and (s0 // g) < heads
    a = s0 // g
    b = s1 // g
    inv_a = pow(a, -1, b)
    limit_k = (slice_width - 1) // g
    for c in range(-limit_k, limit_k + 1):
        dr = (c * inv_a) % b
        if dr == 0:
            dr = b
        dh = (dr * a - c) // b
        if dh <= 0:
            step_count = (-dh) // a + 1
            dr += step_count * b
            dh += step_count * a
        if dr < rows and 1 <= dh < heads:
            return True
    return False


def _validate_rotary_tensor(tensor, *, dtypes, min_width, tail_width, allow_data_ptr, name="tensor"):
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
        and _is_concrete_int(tail_width)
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


def _exists_linear_mod_in_range(n, a, lo, hi, m):
    """Return True iff exists integer 0 <= x <= n with lo <= (a * x) % m <= hi (0 <= lo <= hi < m)."""
    while True:
        if n < 0 or lo > hi:
            return False
        if lo == 0:
            return True
        a %= m
        if a == 0:
            return False
        if 2 * a > m:
            a, lo, hi = m - a, m - hi, m - lo
        # Check y = 0 (no wrap) and x = n boundary.
        k = _ceil_div(lo, a)
        if k <= n and k * a <= hi:
            return True
        if lo <= (n * a) % m <= hi:
            return True
        # No multiple of a lies in [lo, hi], so 0 < lo % a <= hi % a < a.
        # Since x = n did not hit, every valid hit has m * y + hi <= n * a.
        max_y = (n * a - hi) // m
        if max_y <= 0:
            return False
        n, a, lo, hi, m = max_y, (-m) % a, lo % a, hi % a, a


def _two_opposite_terms_hit_interval(l0, u0, s0, l1, u1, abs_s1, lo, hi):
    """Exact O(log(max(s0, abs_s1))) test for c0 * s0 - c1 * abs_s1 in [lo, hi], l0 <= c0 <= u0, l1 <= c1 <= u1."""
    if lo > hi or l0 > u0 or l1 > u1:
        return False
    # Shift to 0 <= x <= N, 0 <= y <= M: x * s0 - y * abs_s1 in [L, R].
    n_max = u0 - l0
    m_max = u1 - l1
    shift = l0 * s0 - l1 * abs_s1
    L = lo - shift
    R = hi - shift
    g = math.gcd(s0, abs_s1)
    L = _ceil_div(L, g)
    R = _floor_div(R, g)
    if L > R:
        return False
    a = s0 // g
    b = abs_s1 // g

    # Restrict x to [x_lo, x_hi] where some y in [0, m_max] can keep a*x - b*y in [L, R].
    x_lo = max(0, _ceil_div(L, a))
    x_hi = min(n_max, _floor_div(R + m_max * b, a))
    if x_lo > x_hi:
        return False
    # Shift x' = x - x_lo in [0, nx], y in [0, m_max] with a*x' - b*y in [L', R'].
    nx = x_hi - x_lo
    Lp = L - x_lo * a
    Rp = R - x_lo * a
    # If interval width >= b - 1, any x' has an integer y with a*x' - b*y in [Lp, Rp];
    # since x_lo <= x_hi, x' = 0 already has a valid y in [0, m_max]!
    if Rp - Lp >= b - 1:
        return True
    # Notice for every x' in [0, nx], Lp <= a*x' <= Rp + m_max*b, so any y with
    # a*x' - b*y in [Lp, Rp] automatically satisfies -1 < y < m_max + 1, i.e., 0 <= y <= m_max!
    # We need exists 0 <= x' <= nx such that (a * x' - Lp) % b <= Rp - Lp.
    w = Rp - Lp
    # Shift so condition is lo_m <= (a * x') % b <= hi_m (splitting wrap-around into at most 2 intervals).
    rem_lo = Lp % b
    rem_hi = Rp % b
    if rem_lo <= rem_hi:
        return _exists_linear_mod_in_range(nx, a, rem_lo, rem_hi, b)
    # Wraps around b: [rem_lo, b - 1] U [0, rem_hi]. Since 0 is in [0, rem_hi], x' = 0 hits iff rem_hi >= 0!
    return w >= 0


def _bounded_sum_hits_interval(terms, lo, hi):
    """Return True if sum(c_i * s_i for (l_i, u_i, s_i) in terms) hits [lo, hi] with l_i <= c_i <= u_i."""
    if lo > hi:
        return False
    terms = tuple(t for t in terms if t[2] != 0)
    if not terms:
        return lo <= 0 <= hi
    g = 0
    for _l, _u, s in terms:
        g = math.gcd(g, abs(s))
    if g > 0 and _ceil_div(lo, g) > _floor_div(hi, g):
        return False

    # Single-term exact interval hit.
    if len(terms) == 1:
        l0, u0, s0 = terms[0]
        if s0 > 0:
            c_lo = max(l0, _ceil_div(lo, s0))
            c_hi = min(u0, _floor_div(hi, s0))
        else:
            abs_s = -s0
            c_lo = max(l0, _ceil_div(-hi, abs_s))
            c_hi = min(u0, _floor_div(-lo, abs_s))
        return c_lo <= c_hi

    # Exact O(log(max(|s0|, |s1|))) solver for any 2 terms (zero caps, zero false positives).
    if len(terms) == 2:
        (l0, u0, s0), (l1, u1, s1) = terms
        if s0 < 0 and s1 > 0:
            (l0, u0, s0), (l1, u1, s1) = (l1, u1, s1), (l0, u0, s0)
        if s0 > 0 and s1 < 0:
            return _two_opposite_terms_hit_interval(l0, u0, s0, l1, u1, -s1, lo, hi)
        if s0 > 0 and s1 > 0:
            # c0 * s0 + c1 * s1 = c0 * s0 - (-c1) * s1 with -u1 <= -c1 <= -l1.
            return _two_opposite_terms_hit_interval(l0, u0, s0, -u1, -l1, s1, lo, hi)
        # Both negative: negate interval and coefficients.
        return _two_opposite_terms_hit_interval(l0, u0, -s0, -u1, -l1, -s1, -hi, -lo)

    # Branch-and-bound with suffix min/max pruning and memoization on (idx, rem_lo, rem_hi).
    n = len(terms)
    # Dynamic minimum-remaining-values (MRV) branch-and-bound with exact 2-term leaf solver.
    budget = [8192]
    seen = set()

    def _dfs(active_mask, rem_terms, cur_lo, cur_hi):
        m = len(rem_terms)
        if m == 0:
            return cur_lo <= 0 <= cur_hi
        if m <= 2:
            return _bounded_sum_hits_interval(rem_terms, cur_lo, cur_hi)

        total_min = 0
        total_max = 0
        g = 0
        for li, ui, si in rem_terms:
            v1, v2 = li * si, ui * si
            total_min += v1 if v1 < v2 else v2
            total_max += v2 if v1 < v2 else v1
            g = math.gcd(g, abs(si))
        if cur_lo > total_max or cur_hi < total_min:
            return False
        if g > 0 and _ceil_div(cur_lo, g) > _floor_div(cur_hi, g):
            return False

        state = (active_mask, cur_lo, cur_hi)
        if state in seen:
            return False

        best_pos = -1
        best_range = None
        best_width = None
        best_abs_s = -1
        for pos, (li, ui, si) in enumerate(rem_terms):
            v1, v2 = li * si, ui * si
            r_min = total_min - (v1 if v1 < v2 else v2)
            r_max = total_max - (v2 if v1 < v2 else v1)
            if si > 0:
                c_lo = max(li, _ceil_div(cur_lo - r_max, si))
                c_hi = min(ui, _floor_div(cur_hi - r_min, si))
            else:
                abs_s = -si
                c_lo = max(li, _ceil_div(r_min - cur_hi, abs_s))
                c_hi = min(ui, _floor_div(r_max - cur_lo, abs_s))
            if c_lo > c_hi:
                seen.add(state)
                return False
            width = c_hi - c_lo
            abs_si = abs(si)
            if best_width is None or width < best_width or (width == best_width and abs_si > best_abs_s):
                best_pos = pos
                best_range = (c_lo, c_hi)
                best_width = width
                best_abs_s = abs_si

        if best_width > budget[0]:
            # Conservative fail-closed cap for pathological high-dimensional non-nested inputs.
            return True
        c_lo, c_hi = best_range
        _, _, si = rem_terms[best_pos]
        bit = 0
        rem_idx = best_pos
        tmp = active_mask
        while tmp:
            lsb = tmp & -tmp
            if rem_idx == 0:
                bit = lsb
                break
            rem_idx -= 1
            tmp ^= lsb
        next_mask = active_mask ^ bit
        next_terms = rem_terms[:best_pos] + rem_terms[best_pos + 1 :]
        for c in range(c_lo, c_hi + 1):
            budget[0] -= 1
            if budget[0] < 0:
                return True
            val = c * si
            if _dfs(next_mask, next_terms, cur_lo - val, cur_hi - val):
                return True
        seen.add(state)
        return False

    return _dfs((1 << n) - 1, terms, lo, hi)


def _byte_layouts_overlap(base_a, dims_a, block_a, base_b, dims_b, block_b):
    """Exact byte-interval overlap check between two strided layouts."""
    dims_a, block_a = _coalesce_byte_layout(dims_a, block_a)
    dims_b, block_b = _coalesce_byte_layout(dims_b, block_b)
    if block_a <= 0 or block_b <= 0:
        return False
    end_a = base_a + sum((c - 1) * s for c, s in dims_a) + block_a
    end_b = base_b + sum((c - 1) * s for c, s in dims_b) + block_b
    if end_a <= base_b or end_b <= base_a:
        return False

    diff = base_a - base_b
    lo = 1 - block_a - diff
    hi = block_b - 1 - diff

    # Merge terms sharing the same step (e.g., identical row/head strides in QKV or GQA views).
    merged = {}
    for c, s in dims_a:
        lo_c, hi_c = merged.get(s, (0, 0))
        merged[s] = (lo_c, hi_c + c - 1)
    for c, s in dims_b:
        lo_c, hi_c = merged.get(s, (0, 0))
        merged[s] = (lo_c - (c - 1), hi_c)

    terms = []
    for s, (lo_c, hi_c) in merged.items():
        if lo_c == 0 and hi_c == 0:
            continue
        if lo_c < 0 and hi_c == 0:
            terms.append((0, -lo_c, -s))
        else:
            terms.append((lo_c, hi_c, s))
    # Order largest-stride terms first so outer dimensions prune quickly before reaching the 2-term solver.
    terms.sort(key=lambda item: (-abs(item[2]), item[1] - item[0]))
    return _bounded_sum_hits_interval(tuple(terms), lo, hi)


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
        tail_width=tail_width,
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
            tail_width=_ROTARY_DIM,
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
        tail_width=head_dim,
        allow_data_ptr=allow_data_ptr,
        name="q_out",
    )
    _validate_rotary_tensor(
        k_out,
        dtypes=_CACHED_ROTARY_DTYPES,
        min_width=1,
        tail_width=head_dim,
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


@triton.jit
def _check_cached_positions_bounds(Positions, Nnz, CacheLen, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    nnz_i64 = Nnz + tl.zeros((), dtype=tl.int64)
    cache_i64 = CacheLen + tl.zeros((), dtype=tl.int64)
    mask = offs < nnz_i64
    pos = tl.load(Positions + offs, mask=mask, other=0).to(tl.int64)
    in_bounds = (pos >= 0) & (pos < cache_i64)
    tl.device_assert(in_bounds | (~mask), "apply_cached_rotary position index out of cache bounds")


@torch.library.custom_op("flare::cached_rotary", mutates_args=("q_out", "k_out"))
def apply_cached_rotary(q: torch.Tensor, k: torch.Tensor, cache: torch.Tensor,
                        positions: torch.Tensor, q_out: torch.Tensor, k_out: torch.Tensor,
                        interleave: bool) -> None:
    _validate_cached_rotary(
        q, k, cache, positions, q_out, k_out, interleave, allow_data_ptr=True
    )
    if q.shape[0] == 0 or (q.shape[1] == 0 and k.shape[1] == 0):
        return
    from flashinfer.rope import get_rope_module

    cache_len = int(cache.shape[0])
    with _launch_device_context(q):
        if torch.cuda.is_current_stream_capturing():
            nnz = int(positions.shape[0])
            _check_cached_positions_bounds[(triton.cdiv(nnz, 256),)](
                positions, nnz, cache_len, BLOCK=256, debug=True
            )
        else:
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
            tail_width=_ROTARY_DIM,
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
