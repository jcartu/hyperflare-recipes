# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused per-head QK-RMSNorm, RoPE, and DSpark RMSNorm Triton kernels for Ergo."""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import math

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import is_fake, maybe_get_fake_mode
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.fx.experimental.symbolic_shapes import statically_known_true
from triton.language.extra.cuda import libdevice

_MAX_GRID_X = 2**31 - 1
_MAX_GRID_Y = 65535
_DSPARK_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)


def _require_int(value: object, name: str, *, min_value: int = 1) -> int:
    if type(value) is not int or value < min_value:
        raise ValueError(f"{name} must be an int >= {min_value}, got {value!r}")
    return value


def _require_power_of_two(value: object, name: str, *, min_value: int = 2) -> int:
    ival = _require_int(value, name, min_value=min_value)
    if (ival & (ival - 1)) != 0:
        raise ValueError(f"{name} must be a power of two >= {min_value}, got {value!r}")
    return ival


def _require_positive_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}") from exc
    if not (fval > 0.0) or fval == float("inf"):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}")
    return fval


def _unwrap_tensor(value: torch.Tensor) -> tuple[torch.Tensor, bool]:
    wrapped = False
    while True:
        if isinstance(value, FunctionalTensor):
            wrapped = True
            value = value.from_functional()
        elif torch._is_functional_tensor(value):
            wrapped = True
            torch._sync(value)
            value = torch._from_functional_tensor(value)
        elif torch._C._functorch.is_functorch_wrapped_tensor(value):
            wrapped = True
            value = torch._C._functorch.get_unwrapped(value)
        else:
            return value, wrapped


def _check_operand_types(operands: Sequence[torch.Tensor], fn_name: str) -> None:
    if any(not isinstance(value, torch.Tensor) for value in operands):
        raise TypeError(f"{fn_name} operands must be torch.Tensor instances")
    if any(value.layout != torch.strided or value.is_nested for value in operands):
        raise ValueError(f"{fn_name} operands must be strided non-nested tensors")
    if not torch.compiler.is_compiling() and get_proxy_mode() is None:
        modes = set()
        for value in operands:
            if value.is_neg() or value.is_conj():
                raise ValueError(f"{fn_name} operands must not be lazy negated or conjugated views")
            inner, wrapped = _unwrap_tensor(value)
            if inner.is_neg() or inner.is_conj():
                raise ValueError(f"{fn_name} operands must not be lazy negated or conjugated views")
            try:
                fake = is_fake(inner)
                fake_mode = maybe_get_fake_mode(inner)
            except AssertionError as exc:
                raise ValueError(f"{fn_name} operands must share one real or FakeTensorMode") from exc
            modes.add(fake_mode)
            if not wrapped and not inner.is_meta and not fake:
                if inner.numel() > 0 and inner.data_ptr() % inner.element_size():
                    raise ValueError(f"{fn_name} operands require naturally aligned data pointers")
        if len(modes) != 1:
            raise ValueError(f"{fn_name} operands must share one real or FakeTensorMode")


def _check_non_negative_strides(tensor: torch.Tensor, name: str) -> None:
    for s in tensor.stride():
        if statically_known_true(s < 0):
            raise ValueError(f"{name} must not have negative strides, got {tuple(tensor.stride())}")


def _check_dim_eq(actual: int | torch.SymInt, expected: int | torch.SymInt, msg: str) -> None:
    if torch.compiler.is_compiling() or isinstance(actual, torch.SymInt) or isinstance(expected, torch.SymInt):
        if statically_known_true(actual != expected):
            raise ValueError(msg)
        torch._check(actual == expected)
        return
    if actual != expected:
        raise ValueError(msg)


def _check_dim_ge(actual: int | torch.SymInt, expected: int | torch.SymInt, msg: str) -> None:
    if torch.compiler.is_compiling() or isinstance(actual, torch.SymInt) or isinstance(expected, torch.SymInt):
        if statically_known_true(actual < expected):
            raise ValueError(msg)
        torch._check(actual >= expected)
        return
    if actual < expected:
        raise ValueError(msg)


def _check_concrete_dim(dim: int | torch.SymInt, name: str) -> int:
    if isinstance(dim, torch.SymInt) or type(dim) is not int:
        raise ValueError(f"{name} must be a concrete integer dimension, got {dim!r}")
    return dim


def _exists_mod_in_range(a: int, m: int, lo: int, hi: int, n: int) -> bool:
    """Return True iff exists integer 0 <= x <= n such that lo <= (a * x) % m <= hi."""
    while True:
        if lo == 0:
            return True
        if a == 0 or n <= 0:
            return False
        lo_x = (lo + a - 1) // a
        hi_x = hi // a
        if lo_x <= hi_x:
            return lo_x <= n
        if a * n < m:
            return False
        q_max = (a * n - lo) // m
        if q_max <= 0:
            return False
        x_cand = (q_max * m + lo + a - 1) // a
        if x_cand <= n and q_max * m + lo <= a * x_cand <= q_max * m + hi:
            return True
        n = q_max - 1
        r1 = lo % a
        r2 = hi % a
        lo = a - r2
        hi = a - r1
        a, m = m % a, a


def _exists_2term_in_range(
    s0: int, lo0: int, hi0: int, s1: int, lo1: int, hi1: int, target_lo: int, target_hi: int
) -> bool:
    """Return True iff exists integers x0 in [lo0, hi0], x1 in [lo1, hi1] with s0*x0 + s1*x1 in [target_lo, target_hi]."""
    if target_lo > target_hi or lo0 > hi0 or lo1 > hi1:
        return False
    u_max = hi0 - lo0
    v_max = hi1 - lo1
    t_lo = target_lo - s0 * lo0 - s1 * lo1
    t_hi = target_hi - s0 * lo0 - s1 * lo1
    if t_hi < 0 or t_lo > s0 * u_max + s1 * v_max:
        return False
    if s0 == s1:
        return max(0, (t_lo + s0 - 1) // s0) <= min(u_max + v_max, t_hi // s0)
    g = math.gcd(s0, s1)
    t_lo = (t_lo + g - 1) // g
    t_hi = t_hi // g
    if t_lo > t_hi:
        return False
    a, b = s0 // g, s1 // g
    if a < b:
        a, b = b, a
        u_max, v_max = v_max, u_max
    u_lo = max(0, (t_lo - b * v_max + a - 1) // a)
    u_hi = min(u_max, t_hi // a)
    if u_lo > u_hi:
        return False
    if max(u_lo, (t_lo + a - 1) // a) <= min(u_hi, t_hi // a):
        return True
    if max(u_lo, (t_lo - b * v_max + a - 1) // a) <= min(u_hi, (t_hi - b * v_max) // a):
        return True
    u_int_lo = max(u_lo, (t_hi - b * v_max) // a + 1)
    u_int_hi = min(u_hi, (t_lo - 1) // a)
    if u_int_lo > u_int_hi:
        return False
    if t_hi - t_lo >= b - 1:
        return True
    rem_lo = (t_lo - a * u_int_lo) % b
    rem_hi = (t_hi - a * u_int_lo) % b
    count = u_int_hi - u_int_lo
    step = a % b
    if rem_lo <= rem_hi:
        return _exists_mod_in_range(step, b, rem_lo, rem_hi, count)
    return True


def _linear_range_feasible(terms: list[tuple[int, int, int]], target_lo: int, target_hi: int) -> bool:
    """Exact decision procedure for exists x_i in [lo_i, hi_i]: target_lo <= sum(s_i * x_i) <= target_hi."""
    if target_lo > target_hi:
        return False
    if not terms:
        return target_lo <= 0 <= target_hi

    active: list[tuple[int, int, int]] = []
    for s, lo, hi in terms:
        if lo > hi:
            return False
        if lo == hi:
            shift = s * lo
            target_lo -= shift
            target_hi -= shift
        else:
            active.append((s, lo, hi))
    if target_lo > target_hi:
        return False
    if not active:
        return target_lo <= 0 <= target_hi
    if len(active) == 1:
        s, lo, hi = active[0]
        return max(lo, (target_lo + s - 1) // s) <= min(hi, target_hi // s)

    g = math.gcd(*(s for s, _, _ in active))
    if (target_lo + g - 1) // g > target_hi // g:
        return False

    min_sum = sum(s * lo for s, lo, _ in active)
    max_sum = sum(s * hi for s, _, hi in active)
    if max_sum < target_lo or min_sum > target_hi:
        return False

    fixed_shift = 0
    tightened: list[tuple[int, int, int]] = []
    for s, lo, hi in active:
        rem_min = min_sum - s * lo
        rem_max = max_sum - s * hi
        n_lo = max(lo, (target_lo - rem_max + s - 1) // s)
        n_hi = min(hi, (target_hi - rem_min) // s)
        if n_lo > n_hi:
            return False
        if n_lo == n_hi:
            fixed_shift += s * n_lo
        else:
            tightened.append((s, n_lo, n_hi))
    target_lo -= fixed_shift
    target_hi -= fixed_shift
    if target_lo > target_hi:
        return False
    if not tightened:
        return target_lo <= 0 <= target_hi
    if len(tightened) == 1:
        s, lo, hi = tightened[0]
        return max(lo, (target_lo + s - 1) // s) <= min(hi, target_hi // s)
    if len(tightened) == 2:
        (s0, lo0, hi0), (s1, lo1, hi1) = tightened
        return _exists_2term_in_range(s0, lo0, hi0, s1, lo1, hi1, target_lo, target_hi)

    branch_idx = min(range(len(tightened)), key=lambda idx: tightened[idx][2] - tightened[idx][1])
    s_b, lo_b, hi_b = tightened[branch_idx]
    rest = tightened[:branch_idx] + tightened[branch_idx + 1 :]
    for val in range(lo_b, hi_b + 1):
        shift = s_b * val
        if _linear_range_feasible(rest, target_lo - shift, target_hi - shift):
            return True
    return False


def _collapse_strided_bytes(tensor: torch.Tensor) -> tuple[int, int, list[tuple[int, int]]]:
    elem = tensor.element_size()
    base = tensor.data_ptr()
    dims = sorted(
        ((st * elem, sz) for sz, st in zip(tensor.shape, tensor.stride(), strict=True) if sz > 1),
        key=lambda item: (item[0], item[1]),
    )
    block = elem
    outer: list[tuple[int, int]] = []
    for st_b, sz in dims:
        if st_b == 0:
            continue
        if not outer and st_b <= block:
            block += (sz - 1) * st_b
        elif outer and st_b == outer[-1][0] * outer[-1][1]:
            outer[-1] = (outer[-1][0], outer[-1][1] * sz)
        else:
            outer.append((st_b, sz))
    return base, block, outer


def _has_self_overlap_concrete(tensor: torch.Tensor, name: str) -> None:
    if tensor.numel() <= 1:
        _check_non_negative_strides(tensor, name)
        return
    active: list[tuple[int, int]] = []
    for sz, st in zip(tensor.shape, tensor.stride(), strict=True):
        if st < 0:
            raise ValueError(f"{name} must not have negative strides, got {tuple(tensor.stride())}")
        if sz > 1:
            if st == 0:
                raise ValueError(f"{name} must not have broadcast (zero-stride) output dimensions")
            active.append((st, sz))
    active.sort()
    extent = 1
    disjoint_fast = True
    for st, sz in active:
        if st < extent:
            disjoint_fast = False
            break
        extent += (sz - 1) * st
    if disjoint_fast:
        return
    block = 1
    outer: list[tuple[int, int]] = []
    for st, sz in active:
        if not outer and st == block:
            block *= sz
        elif outer and st == outer[-1][0] * outer[-1][1]:
            outer[-1] = (outer[-1][0], outer[-1][1] * sz)
        else:
            if st < block:
                raise ValueError(f"{name} has self-overlapping output storage")
            outer.append((st, sz))
    for first_nz in range(len(outer)):
        s_first, n_first = outer[first_nz]
        terms = [(s_first, 1, n_first - 1)]
        for s_rem, n_rem in outer[first_nz + 1 :]:
            terms.append((s_rem, -(n_rem - 1), n_rem - 1))
        if _linear_range_feasible(terms, -(block - 1), block - 1):
            raise ValueError(f"{name} has self-overlapping output storage")


def _check_no_self_overlap(tensor: torch.Tensor, name: str) -> None:
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        for sz, st in zip(tensor.shape, tensor.stride(), strict=True):
            if statically_known_true(st < 0):
                raise ValueError(f"{name} must not have negative strides, got {tuple(tensor.stride())}")
            if statically_known_true(sz > 1):
                if statically_known_true(st == 0):
                    raise ValueError(f"{name} must not have broadcast (zero-stride) output dimensions")
                torch._check(st > 0)
        return
    if any(isinstance(sz, torch.SymInt) for sz in tensor.shape) or any(
        isinstance(st, torch.SymInt) for st in tensor.stride()
    ):
        for sz, st in zip(tensor.shape, tensor.stride(), strict=True):
            if statically_known_true(st < 0):
                raise ValueError(f"{name} must not have negative strides, got {tuple(tensor.stride())}")
            if statically_known_true(sz > 1) and statically_known_true(st == 0):
                raise ValueError(f"{name} must not have broadcast (zero-stride) output dimensions")
        return
    _has_self_overlap_concrete(tensor, name)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return False
    a_inner, _ = _unwrap_tensor(a)
    b_inner, _ = _unwrap_tensor(b)
    if a_inner.is_meta or b_inner.is_meta or is_fake(a_inner) or is_fake(b_inner):
        return False
    if a_inner.device != b_inner.device or a_inner.numel() == 0 or b_inner.numel() == 0:
        return False

    a_base, a_block, a_outer = _collapse_strided_bytes(a_inner)
    b_base, b_block, b_outer = _collapse_strided_bytes(b_inner)
    a_hi = a_base + a_block + sum((sz - 1) * st for st, sz in a_outer)
    b_hi = b_base + b_block + sum((sz - 1) * st for st, sz in b_outer)
    if a_hi <= b_base or b_hi <= a_base:
        return False

    if not a_outer and not b_outer:
        return True

    merged: dict[int, tuple[int, int]] = {}
    for st, sz in a_outer:
        lo, hi = merged.get(st, (0, 0))
        merged[st] = (lo, hi + sz - 1)
    for st, sz in b_outer:
        lo, hi = merged.get(st, (0, 0))
        merged[st] = (lo - (sz - 1), hi)
    terms = [(st, lo, hi) for st, (lo, hi) in merged.items()]
    return _linear_range_feasible(terms, b_base - a_base - a_block + 1, b_base - a_base + b_block - 1)


def _check_mutable_output_flags(outputs: Sequence[tuple[str, torch.Tensor]]) -> None:
    for name, tensor in outputs:
        if tensor.is_neg() or tensor.is_conj():
            raise ValueError(f"output tensor {name} must not be a lazy negated or conjugated view")


def _check_no_overlap(
    outputs: Sequence[tuple[str, torch.Tensor]],
    inputs: Sequence[tuple[str, torch.Tensor]],
) -> None:
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return
    _check_mutable_output_flags(outputs)
    for i in range(len(outputs)):
        name_a, tensor_a = outputs[i]
        for j in range(i + 1, len(outputs)):
            name_b, tensor_b = outputs[j]
            if _tensors_overlap(tensor_a, tensor_b):
                raise ValueError(f"output tensors {name_a} and {name_b} must not overlap in memory")
        for name_in, tensor_in in inputs:
            if _tensors_overlap(tensor_a, tensor_in):
                raise ValueError(f"output tensor {name_a} must not overlap input tensor {name_in} in memory")


@torch.library.custom_op("flare::ergo_qk_norm_rope_guard_storage", mutates_args=("outputs",))
def _ergo_qk_norm_rope_guard_storage(
    outputs: list[torch.Tensor],
    inputs: list[torch.Tensor],
    check_outputs: bool = True,
) -> None:
    named_inputs = [(f"input[{idx}]", tensor) for idx, tensor in enumerate(inputs)]
    if not check_outputs:
        for name, tensor in named_inputs:
            inner, _ = _unwrap_tensor(tensor)
            if not inner.is_meta and not is_fake(inner):
                if inner.numel() > 0 and inner.data_ptr() % inner.element_size():
                    raise ValueError(f"{name} requires naturally aligned data pointer")
        return
    named_outputs = [(f"output[{idx}]", tensor) for idx, tensor in enumerate(outputs)]
    _check_mutable_output_flags(named_outputs)
    for name, tensor in (*named_outputs, *named_inputs):
        inner, _ = _unwrap_tensor(tensor)
        if not inner.is_meta and not is_fake(inner):
            if inner.numel() > 0 and inner.data_ptr() % inner.element_size():
                raise ValueError(f"{name} requires naturally aligned data pointer")
    for name, tensor in named_outputs:
        _has_self_overlap_concrete(tensor, name)
    for i in range(len(named_outputs)):
        name_a, tensor_a = named_outputs[i]
        for j in range(i + 1, len(named_outputs)):
            name_b, tensor_b = named_outputs[j]
            if _tensors_overlap(tensor_a, tensor_b):
                raise ValueError(f"output tensors {name_a} and {name_b} must not overlap in memory")
        for name_in, tensor_in in named_inputs:
            if _tensors_overlap(tensor_a, tensor_in):
                raise ValueError(f"output tensor {name_a} must not overlap input tensor {name_in} in memory")


@_ergo_qk_norm_rope_guard_storage.register_fake
def _ergo_qk_norm_rope_guard_storage_fake(
    outputs: list[torch.Tensor],
    inputs: list[torch.Tensor],
    check_outputs: bool = True,
) -> None:
    return None


def _emit_compiled_storage_guard(
    outputs: Sequence[torch.Tensor],
    inputs: Sequence[torch.Tensor],
    *,
    check_outputs: bool = True,
) -> None:
    if (torch.compiler.is_compiling() or get_proxy_mode() is not None) and outputs:
        _ergo_qk_norm_rope_guard_storage(list(outputs), list(inputs), check_outputs)


def _cuda_is_available() -> bool:
    return torch.cuda.is_available()


@torch.compiler.assume_constant_result
def _has_cuda_device(device_index: int | None) -> bool:
    if not _cuda_is_available():
        return False
    count = torch.cuda.device_count()
    if device_index is None:
        return count > 0
    return 0 <= device_index < count


def _launch_device_context(device: torch.device, *args: torch.Tensor):
    if device.type != "cuda" or not _has_cuda_device(device.index):
        return contextlib.nullcontext()
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    unwrapped = tuple(_unwrap_tensor(arg)[0] for arg in args)
    if detect_fake_mode(unwrapped) is not None or any(is_fake(arg) for arg in unwrapped):
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def _select_block_t(num_tokens: int | torch.SymInt) -> int:
    if statically_known_true(num_tokens >= 16):
        return 16
    if statically_known_true(num_tokens <= 1):
        return 1
    if statically_known_true(num_tokens <= 2):
        return 2
    if statically_known_true(num_tokens <= 4):
        return 4
    if statically_known_true(num_tokens <= 8):
        return 8
    return 16


def _checked_grid_x(num_tokens: int | torch.SymInt, block_t: int, fn_name: str) -> int | torch.SymInt:
    grid_x = (num_tokens + block_t - 1) // block_t
    if statically_known_true(grid_x > _MAX_GRID_X):
        raise ValueError(f"{fn_name} grid_x {grid_x} exceeds CUDA int32 limit {_MAX_GRID_X}")
    if torch.compiler.is_compiling() or isinstance(num_tokens, torch.SymInt):
        torch._check(num_tokens >= 0)
        torch._check(grid_x <= _MAX_GRID_X)
    return grid_x


def precompute_ergo_inv_freq(
    head_dim: int = 128,
    rope_theta: float = 1_000_000.0,
    *,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Precompute FP64 ``[head_dim // 2]`` inverse frequencies (512 B) for 1M-context phase-accurate RoPE."""
    if type(head_dim) is not int or head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError("head_dim must be a positive even integer")
    theta = _require_positive_finite_float(rope_theta, "rope_theta")
    exponents = torch.arange(0, head_dim, 2, device=device, dtype=torch.float64) / float(head_dim)
    return (1.0 / (theta ** exponents)).contiguous()


def precompute_ergo_cos_sin(
    max_position: int,
    head_dim: int = 128,
    rope_theta: float = 1_000_000.0,
    *,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Precompute FP32 ``[max_position, head_dim]`` ``[cos | sin]`` table using FP64 rotary angles."""
    _require_int(max_position, "max_position", min_value=0)
    inv_freq = precompute_ergo_inv_freq(head_dim, rope_theta, device=device)
    positions = torch.arange(max_position, device=device, dtype=torch.float64)
    angles = torch.outer(positions, inv_freq)
    return torch.cat((torch.cos(angles).to(torch.float32), torch.sin(angles).to(torch.float32)), dim=-1).contiguous()


@triton.jit
def _ergo_qk_norm_rope_pair(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    cos_sin_rows,
    tokens,
    tok64,
    token_mask,
    mask,
    head,
    is_q,
    out_ty: tl.constexpr,
    eps: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    USE_INV_FREQ: tl.constexpr,
):
    half: tl.constexpr = HEAD_DIM // 2
    half64 = tl.cast(half, tl.int64)
    head_dim64 = tl.cast(HEAD_DIM, tl.int64)
    head64 = tl.cast(head, tl.int64)
    qkv_stride64 = tl.cast(qkv_stride, tl.int64)
    cos_sin_stride64 = tl.cast(cos_sin_stride, tl.int64)
    cos_sin_rows64 = tl.cast(cos_sin_rows, tl.int64)
    tokens64 = tokens.to(tl.int64)
    pairs = tl.arange(0, half).to(tl.int64)[None, :]

    # Interleaved pairs (2i, 2i + 1) across each head.
    row_off = tok64 * qkv_stride64 + head64 * head_dim64 + 2 * pairs
    x0 = tl.load(qkv_ptr + row_off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x1 = tl.load(qkv_ptr + (row_off + 1), mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    w_base = tl.where(is_q, q_weight_ptr, k_weight_ptr)
    w_off = 2 * pairs
    w0 = tl.load(w_base + w_off).to(tl.float32)
    w1 = tl.load(w_base + (w_off + 1)).to(tl.float32)

    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)[:, None]
    # Round normalized Q/K to compute dtype (BF16) before RoPE to match reference semantics.
    n0 = (x0 * rstd * w0).to(out_ty)
    n1 = (x1 * rstd * w1).to(out_ty)

    if APPLY_ROPE:
        f0 = n0.to(tl.float32)
        f1 = n1.to(tl.float32)
        if USE_INV_FREQ:
            pos_f = tl.maximum(tl.load(positions_ptr + tokens64, mask=token_mask, other=0), 0).to(tl.float64)[:, None]
            inv = tl.load(cos_sin_ptr + pairs).to(tl.float64)
            angles = pos_f * inv
            cos = libdevice.cos(angles).to(tl.float32)
            sin = libdevice.sin(angles).to(tl.float32)
        else:
            raw_pos = tl.load(positions_ptr + tokens64, mask=token_mask, other=0).to(tl.int64)
            pos_in_bounds = token_mask & (raw_pos >= 0) & (raw_pos < cos_sin_rows64)
            safe_pos = tl.where(pos_in_bounds, raw_pos, tl.cast(0, tl.int64))[:, None]
            cs_mask = pos_in_bounds[:, None]
            cs_off = safe_pos * cos_sin_stride64 + pairs
            cos = tl.load(cos_sin_ptr + cs_off, mask=cs_mask, other=1.0).to(tl.float32)
            sin = tl.load(cos_sin_ptr + (cs_off + half64), mask=cs_mask, other=0.0).to(tl.float32)
        r0 = f0 * cos - f1 * sin
        r1 = f1 * cos + f0 * sin
        n0 = r0.to(out_ty)
        n1 = r1.to(out_ty)
    return n0, n1


@triton.jit
def _ergo_qk_norm_rope_kernel(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    cos_sin_rows,
    q_out_ptr,
    q_out_stride,
    k_out_ptr,
    k_out_stride,
    v_out_ptr,
    v_out_stride,
    num_tokens,
    eps: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    USE_INV_FREQ: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    tokens64 = tl.program_id(0).to(tl.int64) * tl.cast(BLOCK_T, tl.int64) + tl.arange(0, BLOCK_T).to(tl.int64)
    num_tokens64 = tl.cast(num_tokens, tl.int64)
    token_mask = tokens64 < num_tokens64
    mask = token_mask[:, None]
    tok64 = tokens64[:, None]
    cols = tl.arange(0, HEAD_DIM).to(tl.int64)[None, :]
    head_dim64 = tl.cast(HEAD_DIM, tl.int64)
    qkv_stride64 = tl.cast(qkv_stride, tl.int64)
    q_out_stride64 = tl.cast(q_out_stride, tl.int64)
    k_out_stride64 = tl.cast(k_out_stride, tl.int64)
    v_out_stride64 = tl.cast(v_out_stride, tl.int64)
    num_q64 = tl.cast(NUM_Q_HEADS, tl.int64)
    num_qk64 = tl.cast(NUM_Q_HEADS + NUM_KV_HEADS, tl.int64)

    # Copy V heads into contiguous v_out directly inside the same launch.
    if head >= num_qk64:
        v_head = head - num_qk64
        src = qkv_ptr + (tok64 * qkv_stride64 + head * head_dim64 + cols)
        dst = v_out_ptr + (tok64 * v_out_stride64 + v_head * head_dim64 + cols)
        tl.store(dst, tl.load(src, mask=mask, other=0.0, eviction_policy="evict_first"), mask=mask)
        return

    is_q = head < num_q64
    n0, n1 = _ergo_qk_norm_rope_pair(
        qkv_ptr,
        qkv_stride64,
        positions_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_sin_ptr,
        cos_sin_stride,
        cos_sin_rows,
        tokens64,
        tok64,
        token_mask,
        mask,
        head,
        is_q,
        q_out_ptr.dtype.element_ty,
        eps,
        HEAD_DIM,
        APPLY_ROPE,
        USE_INV_FREQ,
    )
    vals = tl.interleave(n0, n1)
    if is_q:
        q_out = q_out_ptr + (tok64 * q_out_stride64 + head * head_dim64 + cols)
        tl.store(q_out, vals, mask=mask)
    else:
        k_head = head - num_q64
        k_out = k_out_ptr + (tok64 * k_out_stride64 + k_head * head_dim64 + cols)
        tl.store(k_out, vals, mask=mask)


@triton.jit
def _ergo_qk_norm_rope_scatter_kernel(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    cos_sin_rows,
    q_out_ptr,
    q_out_stride,
    k_cache_ptr,
    k_cache_s0,
    k_cache_s1,
    k_cache_s2,
    v_cache_ptr,
    v_cache_s0,
    v_cache_s1,
    v_cache_s2,
    cache_slots_ptr,
    cache_capacity,
    num_tokens,
    eps: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    USE_INV_FREQ: tl.constexpr,
    CACHE_PAGE_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    tokens64 = tl.program_id(0).to(tl.int64) * tl.cast(BLOCK_T, tl.int64) + tl.arange(0, BLOCK_T).to(tl.int64)
    num_tokens64 = tl.cast(num_tokens, tl.int64)
    cache_capacity64 = tl.cast(cache_capacity, tl.int64)
    page_size64 = tl.cast(CACHE_PAGE_SIZE, tl.int64)
    token_mask = tokens64 < num_tokens64
    mask = token_mask[:, None]
    tok64 = tokens64[:, None]
    cols = tl.arange(0, HEAD_DIM).to(tl.int64)[None, :]
    head_dim64 = tl.cast(HEAD_DIM, tl.int64)
    qkv_stride64 = tl.cast(qkv_stride, tl.int64)
    q_out_stride64 = tl.cast(q_out_stride, tl.int64)
    k_s0 = tl.cast(k_cache_s0, tl.int64)
    k_s1 = tl.cast(k_cache_s1, tl.int64)
    k_s2 = tl.cast(k_cache_s2, tl.int64)
    v_s0 = tl.cast(v_cache_s0, tl.int64)
    v_s1 = tl.cast(v_cache_s1, tl.int64)
    v_s2 = tl.cast(v_cache_s2, tl.int64)
    num_q64 = tl.cast(NUM_Q_HEADS, tl.int64)
    num_qk64 = tl.cast(NUM_Q_HEADS + NUM_KV_HEADS, tl.int64)

    if head >= num_qk64:
        v_head = head - num_qk64
        slots = tl.load(cache_slots_ptr + tokens64, mask=token_mask, other=-1).to(tl.int64)
        valid_slot = token_mask & (slots >= 0) & (slots < cache_capacity64)
        if tl.sum(valid_slot.to(tl.int32), axis=0) == 0:
            return
        safe_slot = tl.where(valid_slot, slots, tl.cast(0, tl.int64))
        page = (safe_slot // page_size64)[:, None]
        offset = (safe_slot - (safe_slot // page_size64) * page_size64)[:, None]
        slot_mask = valid_slot[:, None]
        src = qkv_ptr + (tok64 * qkv_stride64 + head * head_dim64 + cols)
        v_val = tl.load(src, mask=slot_mask, other=0.0, eviction_policy="evict_first")
        v_dst = v_cache_ptr + (page * v_s0 + offset * v_s1 + v_head * v_s2 + cols)
        v_ty = v_cache_ptr.dtype.element_ty
        # Direct FP32 -> E4M3FN conversion emits saturating round-to-nearest-even matching b12x PagedKVWriteKernel.
        tl.store(v_dst, v_val.to(tl.float32).to(v_ty), mask=slot_mask)
        return

    is_q = head < num_q64
    if not is_q:
        slots = tl.load(cache_slots_ptr + tokens64, mask=token_mask, other=-1).to(tl.int64)
        valid_slot = token_mask & (slots >= 0) & (slots < cache_capacity64)
        if tl.sum(valid_slot.to(tl.int32), axis=0) == 0:
            return

    n0, n1 = _ergo_qk_norm_rope_pair(
        qkv_ptr,
        qkv_stride64,
        positions_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_sin_ptr,
        cos_sin_stride,
        cos_sin_rows,
        tokens64,
        tok64,
        token_mask,
        mask,
        head,
        is_q,
        q_out_ptr.dtype.element_ty,
        eps,
        HEAD_DIM,
        APPLY_ROPE,
        USE_INV_FREQ,
    )
    if is_q:
        q_out = q_out_ptr + (tok64 * q_out_stride64 + head * head_dim64 + cols)
        tl.store(q_out, tl.interleave(n0, n1), mask=mask)
    else:
        k_head = head - num_q64
        slots = tl.load(cache_slots_ptr + tokens64, mask=token_mask, other=-1).to(tl.int64)
        valid_slot = token_mask & (slots >= 0) & (slots < cache_capacity64)
        safe_slot = tl.where(valid_slot, slots, tl.cast(0, tl.int64))
        page = (safe_slot // page_size64)[:, None]
        offset = (safe_slot - (safe_slot // page_size64) * page_size64)[:, None]
        slot_mask = valid_slot[:, None]
        k_ty = k_cache_ptr.dtype.element_ty
        k_vals = tl.interleave(n0.to(tl.float32).to(k_ty), n1.to(tl.float32).to(k_ty))
        k_dst = k_cache_ptr + (page * k_s0 + offset * k_s1 + k_head * k_s2 + cols)
        tl.store(k_dst, k_vals, mask=slot_mask)


@triton.jit
def _ergo_qk_norm_rope_scatter_out_kernel(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    cos_sin_rows,
    q_out_ptr,
    q_out_stride,
    k_out_ptr,
    k_out_stride,
    v_out_ptr,
    v_out_stride,
    k_cache_ptr,
    k_cache_s0,
    k_cache_s1,
    k_cache_s2,
    v_cache_ptr,
    v_cache_s0,
    v_cache_s1,
    v_cache_s2,
    cache_slots_ptr,
    cache_capacity,
    num_tokens,
    eps: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    USE_INV_FREQ: tl.constexpr,
    CACHE_PAGE_SIZE: tl.constexpr,
    WRITE_K_OUT: tl.constexpr,
    WRITE_V_OUT: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    tokens64 = tl.program_id(0).to(tl.int64) * tl.cast(BLOCK_T, tl.int64) + tl.arange(0, BLOCK_T).to(tl.int64)
    num_tokens64 = tl.cast(num_tokens, tl.int64)
    cache_capacity64 = tl.cast(cache_capacity, tl.int64)
    page_size64 = tl.cast(CACHE_PAGE_SIZE, tl.int64)
    token_mask = tokens64 < num_tokens64
    mask = token_mask[:, None]
    tok64 = tokens64[:, None]
    cols = tl.arange(0, HEAD_DIM).to(tl.int64)[None, :]
    head_dim64 = tl.cast(HEAD_DIM, tl.int64)
    qkv_stride64 = tl.cast(qkv_stride, tl.int64)
    q_out_stride64 = tl.cast(q_out_stride, tl.int64)
    k_out_stride64 = tl.cast(k_out_stride, tl.int64)
    v_out_stride64 = tl.cast(v_out_stride, tl.int64)
    k_s0 = tl.cast(k_cache_s0, tl.int64)
    k_s1 = tl.cast(k_cache_s1, tl.int64)
    k_s2 = tl.cast(k_cache_s2, tl.int64)
    v_s0 = tl.cast(v_cache_s0, tl.int64)
    v_s1 = tl.cast(v_cache_s1, tl.int64)
    v_s2 = tl.cast(v_cache_s2, tl.int64)
    num_q64 = tl.cast(NUM_Q_HEADS, tl.int64)
    num_qk64 = tl.cast(NUM_Q_HEADS + NUM_KV_HEADS, tl.int64)

    if head >= num_qk64:
        v_head = head - num_qk64
        src = qkv_ptr + (tok64 * qkv_stride64 + head * head_dim64 + cols)
        v_val = tl.load(src, mask=mask, other=0.0, eviction_policy="evict_first")
        if WRITE_V_OUT:
            dst = v_out_ptr + (tok64 * v_out_stride64 + v_head * head_dim64 + cols)
            tl.store(dst, v_val, mask=mask)
        slots = tl.load(cache_slots_ptr + tokens64, mask=token_mask, other=-1).to(tl.int64)
        valid_slot = token_mask & (slots >= 0) & (slots < cache_capacity64)
        if tl.sum(valid_slot.to(tl.int32), axis=0) != 0:
            safe_slot = tl.where(valid_slot, slots, tl.cast(0, tl.int64))
            page = (safe_slot // page_size64)[:, None]
            offset = (safe_slot - (safe_slot // page_size64) * page_size64)[:, None]
            slot_mask = valid_slot[:, None]
            v_dst = v_cache_ptr + (page * v_s0 + offset * v_s1 + v_head * v_s2 + cols)
            v_ty = v_cache_ptr.dtype.element_ty
            tl.store(v_dst, v_val.to(tl.float32).to(v_ty), mask=slot_mask)
        return

    is_q = head < num_q64
    n0, n1 = _ergo_qk_norm_rope_pair(
        qkv_ptr,
        qkv_stride64,
        positions_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_sin_ptr,
        cos_sin_stride,
        cos_sin_rows,
        tokens64,
        tok64,
        token_mask,
        mask,
        head,
        is_q,
        q_out_ptr.dtype.element_ty,
        eps,
        HEAD_DIM,
        APPLY_ROPE,
        USE_INV_FREQ,
    )
    if is_q:
        q_out = q_out_ptr + (tok64 * q_out_stride64 + head * head_dim64 + cols)
        tl.store(q_out, tl.interleave(n0, n1), mask=mask)
    else:
        k_head = head - num_q64
        if WRITE_K_OUT:
            k_out = k_out_ptr + (tok64 * k_out_stride64 + k_head * head_dim64 + cols)
            tl.store(k_out, tl.interleave(n0, n1), mask=mask)
        slots = tl.load(cache_slots_ptr + tokens64, mask=token_mask, other=-1).to(tl.int64)
        valid_slot = token_mask & (slots >= 0) & (slots < cache_capacity64)
        if tl.sum(valid_slot.to(tl.int32), axis=0) != 0:
            safe_slot = tl.where(valid_slot, slots, tl.cast(0, tl.int64))
            page = (safe_slot // page_size64)[:, None]
            offset = (safe_slot - (safe_slot // page_size64) * page_size64)[:, None]
            slot_mask = valid_slot[:, None]
            k_ty = k_cache_ptr.dtype.element_ty
            k_vals = tl.interleave(n0.to(tl.float32).to(k_ty), n1.to(tl.float32).to(k_ty))
            k_dst = k_cache_ptr + (page * k_s0 + offset * k_s1 + k_head * k_s2 + cols)
            tl.store(k_dst, k_vals, mask=slot_mask)


def _validate_ergo_3d_out(
    tensor: torch.Tensor,
    *,
    name: str,
    num_tokens: int | torch.SymInt,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if tensor.ndim != 3:
        raise ValueError(f"{name} must be 3D [num_tokens, {num_heads}, {head_dim}], got {tuple(tensor.shape)}")
    _check_dim_eq(
        tensor.shape[0],
        num_tokens,
        f"{name} token dimension {tensor.shape[0]} != {num_tokens}",
    )
    if tensor.shape[1] != num_heads or tensor.shape[2] != head_dim:
        raise ValueError(f"{name} must have shape [{num_tokens}, {num_heads}, {head_dim}], got {tuple(tensor.shape)}")
    if tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on device {device}, got {tensor.device}")
    _check_non_negative_strides(tensor, name)
    if tensor.stride(2) != 1 or (num_heads > 1 and tensor.stride(1) != head_dim):
        raise ValueError(f"{name} must have contiguous [num_heads, head_dim] rows, got strides {tuple(tensor.stride())}")
    row_width = num_heads * head_dim
    if statically_known_true(num_tokens > 1):
        _check_dim_ge(
            tensor.stride(0),
            row_width,
            f"{name} token stride {tensor.stride(0)} must be >= {row_width} to avoid row self-overlap",
        )
    elif torch.compiler.is_compiling() or isinstance(num_tokens, torch.SymInt):
        if not statically_known_true(num_tokens <= 1):
            torch._check((num_tokens <= 1) | (tensor.stride(0) >= row_width))
    _check_no_self_overlap(tensor, name)


def ergo_qk_norm_rope(
    qkv: torch.Tensor,
    *,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float = 1e-12,
    positions: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    cache_slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run Ergo per-head QK-RMSNorm, optional interleaved-pair FP32 RoPE, and KV extraction or paged cache scatter.

    When ``k_cache``, ``v_cache``, and ``cache_slots`` are all None, returns contiguous
    ``(q_out, k_out, v_out)`` shaped ``([T, Hq, D], [T, Hkv, D], [T, Hkv, D])``.
    When ``k_cache``, ``v_cache``, and ``cache_slots`` are provided, scatters K and V directly
    into ``[num_pages, page_size, Hkv, D]`` FP8 or BF16 cache tensors (skipping negative or
    out-of-range slots) and writes ``k_out``/``v_out`` only when explicitly provided.
    When ``cos_sin_cache`` is None (Ergo global NoPE layers), RoPE is omitted.
    When ``cos_sin_cache`` is a 2D ``[max_position, head_dim]`` table, out-of-range positions
    (``pos < 0`` or ``pos >= max_position``) fall back to identity rotation ``(cos=1, sin=0)``.
    Caller contract for cache scatter: distinct active tokens must map to distinct in-range
    ``cache_slots`` values; duplicate live slots produce unspecified concurrent write ordering.
    """
    all_operands = [
        t
        for t in (qkv, q_weight, k_weight, positions, cos_sin_cache, q_out, k_out, v_out, k_cache, v_cache, cache_slots)
        if t is not None
    ]
    _check_operand_types(all_operands, "ergo_qk_norm_rope")
    _require_int(num_q_heads, "num_q_heads", min_value=1)
    _require_int(num_kv_heads, "num_kv_heads", min_value=1)
    eps_f = _require_positive_finite_float(eps, "eps")
    total_heads = num_q_heads + 2 * num_kv_heads
    if total_heads > _MAX_GRID_Y:
        raise ValueError(f"ergo_qk_norm_rope total heads {total_heads} exceeds CUDA gridDim.y limit {_MAX_GRID_Y}")

    if qkv.device.type != "cuda":
        raise ValueError(f"ergo_qk_norm_rope requires CUDA tensors, got {qkv.device}")
    if qkv.ndim != 2 or qkv.stride(1) != 1 or qkv.dtype != torch.bfloat16:
        raise ValueError("Ergo QK-norm/RoPE requires 2D BF16 packed QKV with unit inner stride")
    _check_non_negative_strides(qkv, "qkv")
    if q_weight.ndim != 1 or k_weight.ndim != 1:
        raise ValueError("q_weight and k_weight must be 1D tensors of shape (head_dim,)")
    head_dim = _require_power_of_two(_check_concrete_dim(q_weight.shape[0], "head_dim"), "head_dim", min_value=2)
    expected_cols = total_heads * head_dim
    if qkv.shape[1] != expected_cols:
        raise ValueError(f"packed QKV width {qkv.shape[1]} != {expected_cols}")
    if k_weight.shape != (head_dim,):
        raise ValueError("q_weight and k_weight must have shape (head_dim,)")
    if q_weight.dtype != torch.float32 or k_weight.dtype != torch.float32:
        raise ValueError("q_weight and k_weight must be FP32")
    if q_weight.device != qkv.device or k_weight.device != qkv.device:
        raise ValueError("q_weight and k_weight must be on the same device as qkv")
    if q_weight.stride(0) != 1 or k_weight.stride(0) != 1:
        raise ValueError("q_weight and k_weight must be contiguous with unit stride")

    num_tokens = qkv.shape[0]
    apply_rope = cos_sin_cache is not None
    use_inv_freq = False
    if apply_rope:
        if positions is None or positions.ndim != 1:
            raise ValueError("RoPE layers require 1D positions with length >= num_tokens")
        if positions.device != qkv.device:
            raise ValueError("positions must be on the same device as qkv")
        if positions.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"positions must be int64 or int32, got {positions.dtype}")
        if positions.stride(0) != 1:
            raise ValueError("positions must be contiguous with unit stride")
        _check_dim_ge(positions.shape[0], num_tokens, "RoPE layers require 1D positions with length >= num_tokens")

        if cos_sin_cache.device != qkv.device:
            raise ValueError("cos_sin_cache must be on the same device as qkv")
        _check_non_negative_strides(cos_sin_cache, "cos_sin_cache")
        if (
            cos_sin_cache.ndim == 1
            and cos_sin_cache.shape[0] == head_dim // 2
            and cos_sin_cache.dtype in (torch.float64, torch.float32)
        ):
            if cos_sin_cache.stride(0) != 1:
                raise ValueError("inv_freq cos_sin_cache must be contiguous with unit stride")
            use_inv_freq = True
        elif cos_sin_cache.ndim == 2 and cos_sin_cache.shape[1] == head_dim and cos_sin_cache.dtype == torch.float32:
            if cos_sin_cache.stride(1) != 1:
                raise ValueError("2D cos_sin_cache must have unit inner stride")
            if not statically_known_true(num_tokens == 0):
                _check_dim_ge(cos_sin_cache.shape[0], 1, "2D cos_sin_cache must have at least 1 row for non-empty input")
        else:
            raise ValueError("cos_sin_cache must be FP64/FP32 [head_dim//2] inv_freq or FP32 [max_position, head_dim]")

    cache_flags = (k_cache is not None, v_cache is not None, cache_slots is not None)
    if any(cache_flags) and not all(cache_flags):
        raise ValueError("k_cache, v_cache, and cache_slots must all be provided together")
    scatter_kv = k_cache is not None
    if scatter_kv:
        assert v_cache is not None and cache_slots is not None
        if (
            k_cache.ndim != 4
            or v_cache.ndim != 4
            or k_cache.stride(3) != 1
            or v_cache.stride(3) != 1
            or k_cache.shape != v_cache.shape
            or k_cache.shape[2] != num_kv_heads
            or k_cache.shape[3] != head_dim
        ):
            raise ValueError("k_cache and v_cache must have matching [pages, page_size, Hkv, D] layout with unit inner stride")
        page_size = _require_int(_check_concrete_dim(k_cache.shape[1], "page_size"), "page_size", min_value=1)
        if k_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16) or v_cache.dtype != k_cache.dtype:
            raise ValueError("k_cache and v_cache must share dtype float8_e4m3fn or bfloat16")
        if cache_slots.ndim != 1 or cache_slots.dtype not in (torch.int64, torch.int32):
            raise ValueError("cache_slots must be 1D int64/int32 with length >= num_tokens")
        if cache_slots.stride(0) != 1:
            raise ValueError("cache_slots must be contiguous with unit stride")
        _check_dim_ge(cache_slots.shape[0], num_tokens, "cache_slots must be 1D int64/int32 with length >= num_tokens")
        if k_cache.device != qkv.device or v_cache.device != qkv.device or cache_slots.device != qkv.device:
            raise ValueError("k_cache, v_cache, and cache_slots must be on the same device as qkv")
        _check_no_self_overlap(k_cache, "k_cache")
        _check_no_self_overlap(v_cache, "v_cache")

    if q_out is not None:
        _validate_ergo_3d_out(
            q_out, name="q_out", num_tokens=num_tokens, num_heads=num_q_heads,
            head_dim=head_dim, dtype=qkv.dtype, device=qkv.device,
        )
    if k_out is not None:
        _validate_ergo_3d_out(
            k_out, name="k_out", num_tokens=num_tokens, num_heads=num_kv_heads,
            head_dim=head_dim, dtype=qkv.dtype, device=qkv.device,
        )
    if v_out is not None:
        _validate_ergo_3d_out(
            v_out, name="v_out", num_tokens=num_tokens, num_heads=num_kv_heads,
            head_dim=head_dim, dtype=qkv.dtype, device=qkv.device,
        )

    named_outputs: list[tuple[str, torch.Tensor]] = []
    if q_out is not None:
        named_outputs.append(("q_out", q_out))
    if k_out is not None:
        named_outputs.append(("k_out", k_out))
    if v_out is not None:
        named_outputs.append(("v_out", v_out))
    if scatter_kv:
        assert k_cache is not None and v_cache is not None
        named_outputs.append(("k_cache", k_cache))
        named_outputs.append(("v_cache", v_cache))
    named_inputs: list[tuple[str, torch.Tensor]] = [
        ("qkv", qkv),
        ("q_weight", q_weight),
        ("k_weight", k_weight),
    ]
    if apply_rope:
        assert positions is not None and cos_sin_cache is not None
        named_inputs.append(("positions", positions))
        named_inputs.append(("cos_sin_cache", cos_sin_cache))
    if scatter_kv:
        assert cache_slots is not None
        named_inputs.append(("cache_slots", cache_slots))
    _check_no_overlap(named_outputs, named_inputs)

    block_t = _select_block_t(num_tokens)
    grid_x = _checked_grid_x(num_tokens, block_t, "ergo_qk_norm_rope")

    if q_out is None:
        q_out = qkv.new_empty((num_tokens, num_q_heads, head_dim))
    if not scatter_kv:
        if k_out is None:
            k_out = qkv.new_empty((num_tokens, num_kv_heads, head_dim))
        if v_out is None:
            v_out = qkv.new_empty((num_tokens, num_kv_heads, head_dim))
    if statically_known_true(num_tokens == 0):
        return q_out, k_out, v_out

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        guard_outputs = [q_out]
        if k_out is not None:
            guard_outputs.append(k_out)
        if v_out is not None:
            guard_outputs.append(v_out)
        if scatter_kv:
            assert k_cache is not None and v_cache is not None
            guard_outputs.extend((k_cache, v_cache))
        _emit_compiled_storage_guard(
            guard_outputs,
            [t for _, t in named_inputs],
        )
        qkv = qkv.resolve_neg()
        q_weight = q_weight.resolve_neg()
        k_weight = k_weight.resolve_neg()
        if apply_rope:
            assert positions is not None and cos_sin_cache is not None
            positions = positions.resolve_neg()
            cos_sin_cache = cos_sin_cache.resolve_neg()
        if scatter_kv:
            assert cache_slots is not None
            cache_slots = cache_slots.resolve_neg()

    cos_sin_stride = cos_sin_cache.stride(0) if (apply_rope and not use_inv_freq) else 0
    cos_sin_rows = cos_sin_cache.shape[0] if (apply_rope and not use_inv_freq) else 0
    grid = (grid_x, total_heads)
    if scatter_kv:
        assert k_cache is not None and v_cache is not None and cache_slots is not None
        cache_capacity = k_cache.shape[0] * page_size
        launch_args = [qkv, q_weight, k_weight, q_out, k_cache, v_cache, cache_slots]
        if apply_rope:
            assert positions is not None and cos_sin_cache is not None
            launch_args.extend((positions, cos_sin_cache))
        if k_out is None and v_out is None:
            with _launch_device_context(qkv.device, *launch_args):
                torch.library.wrap_triton(_ergo_qk_norm_rope_scatter_kernel)[grid](
                    qkv,
                    qkv.stride(0),
                    positions if apply_rope else qkv,
                    q_weight,
                    k_weight,
                    cos_sin_cache if apply_rope else q_weight,
                    cos_sin_stride,
                    cos_sin_rows,
                    q_out,
                    q_out.stride(0),
                    k_cache,
                    k_cache.stride(0),
                    k_cache.stride(1),
                    k_cache.stride(2),
                    v_cache,
                    v_cache.stride(0),
                    v_cache.stride(1),
                    v_cache.stride(2),
                    cache_slots,
                    cache_capacity,
                    num_tokens,
                    eps=eps_f,
                    NUM_Q_HEADS=num_q_heads,
                    NUM_KV_HEADS=num_kv_heads,
                    HEAD_DIM=head_dim,
                    APPLY_ROPE=apply_rope,
                    USE_INV_FREQ=use_inv_freq,
                    CACHE_PAGE_SIZE=page_size,
                    BLOCK_T=block_t,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            return q_out, None, None
        write_k = k_out is not None
        write_v = v_out is not None
        k_ptr = k_out if write_k else qkv
        v_ptr = v_out if write_v else qkv
        if write_k:
            assert k_out is not None
            launch_args.append(k_out)
        if write_v:
            assert v_out is not None
            launch_args.append(v_out)
        with _launch_device_context(qkv.device, *launch_args):
            torch.library.wrap_triton(_ergo_qk_norm_rope_scatter_out_kernel)[grid](
                qkv,
                qkv.stride(0),
                positions if apply_rope else qkv,
                q_weight,
                k_weight,
                cos_sin_cache if apply_rope else q_weight,
                cos_sin_stride,
                cos_sin_rows,
                q_out,
                q_out.stride(0),
                k_ptr,
                k_out.stride(0) if write_k else 0,
                v_ptr,
                v_out.stride(0) if write_v else 0,
                k_cache,
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                v_cache,
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                cache_slots,
                cache_capacity,
                num_tokens,
                eps=eps_f,
                NUM_Q_HEADS=num_q_heads,
                NUM_KV_HEADS=num_kv_heads,
                HEAD_DIM=head_dim,
                APPLY_ROPE=apply_rope,
                USE_INV_FREQ=use_inv_freq,
                CACHE_PAGE_SIZE=page_size,
                WRITE_K_OUT=write_k,
                WRITE_V_OUT=write_v,
                BLOCK_T=block_t,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return q_out, k_out, v_out

    assert k_out is not None and v_out is not None
    launch_args = [qkv, q_weight, k_weight, q_out, k_out, v_out]
    if apply_rope:
        assert positions is not None and cos_sin_cache is not None
        launch_args.extend((positions, cos_sin_cache))
    with _launch_device_context(qkv.device, *launch_args):
        torch.library.wrap_triton(_ergo_qk_norm_rope_kernel)[grid](
            qkv,
            qkv.stride(0),
            positions if apply_rope else qkv,
            q_weight,
            k_weight,
            cos_sin_cache if apply_rope else q_weight,
            cos_sin_stride,
            cos_sin_rows,
            q_out,
            q_out.stride(0),
            k_out,
            k_out.stride(0),
            v_out,
            v_out.stride(0),
            num_tokens,
            eps=eps_f,
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            APPLY_ROPE=apply_rope,
            USE_INV_FREQ=use_inv_freq,
            BLOCK_T=block_t,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q_out, k_out, v_out


@triton.jit
def _dspark_rms_norm_kernel(
    x_ptr,
    x_stride,
    w_ptr,
    out_ptr,
    out_stride,
    num_rows,
    eps: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    num_rows64 = tl.cast(num_rows, tl.int64)
    if row >= num_rows64:
        return
    x_stride64 = tl.cast(x_stride, tl.int64)
    out_stride64 = tl.cast(out_stride, tl.int64)
    hidden64 = tl.cast(HIDDEN, tl.int64)
    sum_sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in tl.static_range(0, HIDDEN, BLOCK_H):
        cols = tl.cast(start, tl.int64) + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = cols < hidden64
        xv = tl.load(x_ptr + (row * x_stride64 + cols), mask=mask, other=0.0).to(tl.float32)
        sum_sq += xv * xv
    rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / HIDDEN + eps)
    out_ty = out_ptr.dtype.element_ty
    for start in tl.static_range(0, HIDDEN, BLOCK_H):
        cols = tl.cast(start, tl.int64) + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = cols < hidden64
        xv = tl.load(x_ptr + (row * x_stride64 + cols), mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + (row * out_stride64 + cols), (xv * rstd * wv).to(out_ty), mask=mask)


def dspark_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused FP32-accumulated RMSNorm for 2-D BF16 DSpark hidden states."""
    _check_operand_types((x, weight), "dspark_rms_norm")
    eps_f = _require_positive_finite_float(eps, "eps")
    if x.device.type != "cuda":
        raise ValueError(f"dspark_rms_norm requires CUDA tensors, got {x.device}")
    if weight.device != x.device:
        raise ValueError("weight must be on the same device as x")
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.stride(1) != 1:
        raise ValueError("dspark_rms_norm requires 2D BF16 x with unit inner stride")
    _check_non_negative_strides(x, "x")
    rows = x.shape[0]
    hidden = _require_int(_check_concrete_dim(x.shape[1], "hidden"), "hidden", min_value=1)
    if weight.ndim != 1 or weight.shape != (hidden,) or weight.stride(0) != 1:
        raise ValueError(f"weight must be contiguous 1D of shape ({hidden},), got {tuple(weight.shape)}")
    if weight.dtype not in _DSPARK_WEIGHT_DTYPES:
        raise ValueError(f"weight must be BF16 or FP32, got {weight.dtype}")

    grid_x = _checked_grid_x(rows, 1, "dspark_rms_norm")
    out = x.new_empty(x.shape)
    if statically_known_true(rows == 0):
        return out
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        _emit_compiled_storage_guard([out], [x, weight], check_outputs=False)
        x = x.resolve_neg()
        weight = weight.resolve_neg()
    block_h = min(2048, triton.next_power_of_2(hidden))
    with _launch_device_context(x.device, x, weight, out):
        torch.library.wrap_triton(_dspark_rms_norm_kernel)[(grid_x,)](
            x,
            x.stride(0),
            weight,
            out,
            out.stride(0),
            rows,
            eps=eps_f,
            HIDDEN=hidden,
            BLOCK_H=block_h,
            num_warps=8,
        )
    return out


@triton.jit
def _dspark_qk_norm_neox_rope_kernel(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    inv_freq_ptr,
    q_out_ptr,
    q_out_stride,
    k_out_ptr,
    k_out_stride,
    v_out_ptr,
    v_out_stride,
    num_tokens,
    eps: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    tokens64 = tl.program_id(0).to(tl.int64) * tl.cast(BLOCK_T, tl.int64) + tl.arange(0, BLOCK_T).to(tl.int64)
    num_tokens64 = tl.cast(num_tokens, tl.int64)
    token_mask = tokens64 < num_tokens64
    mask = token_mask[:, None]
    tok64 = tokens64[:, None]
    head_dim64 = tl.cast(HEAD_DIM, tl.int64)
    qkv_stride64 = tl.cast(qkv_stride, tl.int64)
    q_out_stride64 = tl.cast(q_out_stride, tl.int64)
    k_out_stride64 = tl.cast(k_out_stride, tl.int64)
    v_out_stride64 = tl.cast(v_out_stride, tl.int64)
    num_q64 = tl.cast(NUM_Q_HEADS, tl.int64)
    num_qk64 = tl.cast(NUM_Q_HEADS + NUM_KV_HEADS, tl.int64)

    if head >= num_qk64:
        v_head = head - num_qk64
        cols = tl.arange(0, HEAD_DIM).to(tl.int64)[None, :]
        src = qkv_ptr + (tok64 * qkv_stride64 + head * head_dim64 + cols)
        dst = v_out_ptr + (tok64 * v_out_stride64 + v_head * head_dim64 + cols)
        tl.store(dst, tl.load(src, mask=mask, other=0.0, eviction_policy="evict_first"), mask=mask)
        return

    is_q = head < num_q64
    half: tl.constexpr = HEAD_DIM // 2
    half64 = tl.cast(half, tl.int64)
    offs = tl.arange(0, half).to(tl.int64)[None, :]

    base_off = tok64 * qkv_stride64 + head * head_dim64
    x0 = tl.load(qkv_ptr + (base_off + offs), mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x1 = tl.load(qkv_ptr + (base_off + half64 + offs), mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    w_ptr = tl.where(is_q, q_weight_ptr, k_weight_ptr)
    w0 = tl.load(w_ptr + offs).to(tl.float32)
    w1 = tl.load(w_ptr + (half64 + offs)).to(tl.float32)

    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)[:, None]
    out_ty = q_out_ptr.dtype.element_ty
    n0 = (x0 * rstd * w0).to(out_ty).to(tl.float32)
    n1 = (x1 * rstd * w1).to(out_ty).to(tl.float32)

    pos = tl.maximum(tl.load(positions_ptr + tokens64, mask=token_mask, other=0), 0).to(tl.float64)[:, None]
    inv = tl.load(inv_freq_ptr + offs).to(tl.float64)
    angles = pos * inv
    cos = libdevice.cos(angles).to(tl.float32)
    sin = libdevice.sin(angles).to(tl.float32)
    r0 = (n0 * cos - n1 * sin).to(out_ty)
    r1 = (n1 * cos + n0 * sin).to(out_ty)

    if is_q:
        out_off = tok64 * q_out_stride64 + head * head_dim64
        tl.store(q_out_ptr + (out_off + offs), r0, mask=mask)
        tl.store(q_out_ptr + (out_off + half64 + offs), r1, mask=mask)
    else:
        k_head = head - num_q64
        out_off = tok64 * k_out_stride64 + k_head * head_dim64
        tl.store(k_out_ptr + (out_off + offs), r0, mask=mask)
        tl.store(k_out_ptr + (out_off + half64 + offs), r1, mask=mask)


def dspark_qk_norm_neox_rope(
    qkv: torch.Tensor,
    *,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    inv_freq: torch.Tensor,
    positions: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Qwen3/NeoX half-split per-head QK-RMSNorm, RoPE, and contiguous V copy for DSpark."""
    _check_operand_types((qkv, q_weight, k_weight, inv_freq, positions), "dspark_qk_norm_neox_rope")
    _require_int(num_q_heads, "num_q_heads", min_value=1)
    _require_int(num_kv_heads, "num_kv_heads", min_value=1)
    eps_f = _require_positive_finite_float(eps, "eps")
    total_heads = num_q_heads + 2 * num_kv_heads
    if total_heads > _MAX_GRID_Y:
        raise ValueError(
            f"dspark_qk_norm_neox_rope total heads {total_heads} exceeds CUDA gridDim.y limit {_MAX_GRID_Y}"
        )

    if qkv.device.type != "cuda":
        raise ValueError(f"dspark_qk_norm_neox_rope requires CUDA tensors, got {qkv.device}")
    if qkv.ndim != 2 or qkv.stride(1) != 1 or qkv.dtype != torch.bfloat16:
        raise ValueError("dspark_qk_norm_neox_rope requires 2D BF16 packed QKV with unit inner stride")
    _check_non_negative_strides(qkv, "qkv")
    if q_weight.ndim != 1 or k_weight.ndim != 1:
        raise ValueError("q_weight and k_weight must be 1D tensors of shape (head_dim,)")
    head_dim = _require_power_of_two(_check_concrete_dim(q_weight.shape[0], "head_dim"), "head_dim", min_value=2)
    expected_cols = total_heads * head_dim
    if qkv.shape[1] != expected_cols:
        raise ValueError(f"packed QKV width {qkv.shape[1]} != {expected_cols}")
    if k_weight.shape != (head_dim,):
        raise ValueError("q_weight and k_weight must have shape (head_dim,)")
    if q_weight.dtype not in _DSPARK_WEIGHT_DTYPES or k_weight.dtype != q_weight.dtype:
        raise ValueError(
            f"q_weight and k_weight must share dtype BF16 or FP32, got {q_weight.dtype} and {k_weight.dtype}"
        )
    if (
        q_weight.device != qkv.device
        or k_weight.device != qkv.device
        or inv_freq.device != qkv.device
        or positions.device != qkv.device
    ):
        raise ValueError("q_weight, k_weight, inv_freq, and positions must be on the same device as qkv")
    if q_weight.stride(0) != 1 or k_weight.stride(0) != 1:
        raise ValueError("q_weight and k_weight must be contiguous with unit stride")
    if inv_freq.ndim != 1 or inv_freq.shape != (head_dim // 2,) or inv_freq.stride(0) != 1:
        raise ValueError(f"inv_freq must be contiguous 1D of shape ({head_dim // 2},), got {tuple(inv_freq.shape)}")
    if inv_freq.dtype not in (torch.float64, torch.float32):
        raise ValueError(f"inv_freq must be FP64 or FP32, got {inv_freq.dtype}")

    num_tokens = qkv.shape[0]
    if positions.ndim != 1 or positions.dtype not in (torch.int64, torch.int32) or positions.stride(0) != 1:
        raise ValueError("positions must be contiguous 1D int64/int32 with length >= num_tokens")
    _check_dim_ge(positions.shape[0], num_tokens, "positions must be contiguous 1D int64/int32 with length >= num_tokens")

    block_t = _select_block_t(num_tokens)
    grid_x = _checked_grid_x(num_tokens, block_t, "dspark_qk_norm_neox_rope")

    q_out = qkv.new_empty((num_tokens, num_q_heads, head_dim))
    k_out = qkv.new_empty((num_tokens, num_kv_heads, head_dim))
    v_out = qkv.new_empty((num_tokens, num_kv_heads, head_dim))
    if statically_known_true(num_tokens == 0):
        return q_out, k_out, v_out

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        _emit_compiled_storage_guard(
            [q_out, k_out, v_out],
            [qkv, q_weight, k_weight, inv_freq, positions],
            check_outputs=False,
        )
        qkv = qkv.resolve_neg()
        q_weight = q_weight.resolve_neg()
        k_weight = k_weight.resolve_neg()
        inv_freq = inv_freq.resolve_neg()
        positions = positions.resolve_neg()

    grid = (grid_x, total_heads)
    with _launch_device_context(qkv.device, qkv, q_weight, k_weight, inv_freq, positions, q_out, k_out, v_out):
        torch.library.wrap_triton(_dspark_qk_norm_neox_rope_kernel)[grid](
            qkv,
            qkv.stride(0),
            positions,
            q_weight,
            k_weight,
            inv_freq,
            q_out,
            q_out.stride(0),
            k_out,
            k_out.stride(0),
            v_out,
            v_out.stride(0),
            num_tokens,
            eps=eps_f,
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            BLOCK_T=block_t,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q_out, k_out, v_out


@triton.jit
def _dspark_context_kv_norm_rope_write_5l_kernel(
    kv_ptr,
    kv_tok_stride,
    kv_layer_stride,
    key_norms_ptr,
    key_norms_stride,
    inv_freq_ptr,
    positions_ptr,
    slots_ptr,
    k0_ptr, v0_ptr,
    k1_ptr, v1_ptr,
    k2_ptr, v2_ptr,
    k3_ptr, v3_ptr,
    k4_ptr, v4_ptr,
    cache_slot_stride,
    cache_capacity,
    num_tokens,
    eps: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_lh = tl.program_id(1).to(tl.int64)
    num_kv64 = tl.cast(NUM_KV_HEADS, tl.int64)
    two_kv64 = tl.cast(2 * NUM_KV_HEADS, tl.int64)
    layer = pid_lh // two_kv64
    rem = pid_lh % two_kv64
    is_v = rem >= num_kv64
    head = rem - num_kv64 if is_v else rem

    tokens64 = tl.program_id(0).to(tl.int64) * tl.cast(BLOCK_T, tl.int64) + tl.arange(0, BLOCK_T).to(tl.int64)
    num_tokens64 = tl.cast(num_tokens, tl.int64)
    cache_capacity64 = tl.cast(cache_capacity, tl.int64)
    token_mask = tokens64 < num_tokens64
    slots = tl.load(slots_ptr + tokens64, mask=token_mask, other=-1).to(tl.int64)
    live_mask = token_mask & (slots >= 0) & (slots < cache_capacity64)
    if tl.sum(live_mask.to(tl.int32), axis=0) == 0:
        return

    tok64 = tokens64[:, None]
    slot64 = tl.where(live_mask, slots, tl.cast(0, tl.int64))[:, None]
    mask = live_mask[:, None]
    head_dim64 = tl.cast(HEAD_DIM, tl.int64)
    kv_width64 = tl.cast(NUM_KV_HEADS * HEAD_DIM, tl.int64)
    kv_tok_stride64 = tl.cast(kv_tok_stride, tl.int64)
    kv_layer_stride64 = tl.cast(kv_layer_stride, tl.int64)
    key_norms_stride64 = tl.cast(key_norms_stride, tl.int64)
    cache_slot_stride64 = tl.cast(cache_slot_stride, tl.int64)

    if is_v:
        cols = tl.arange(0, HEAD_DIM).to(tl.int64)[None, :]
        src = kv_ptr + (tok64 * kv_tok_stride64 + layer * kv_layer_stride64 + kv_width64 + head * head_dim64 + cols)
        vals = tl.load(src, mask=mask, other=0.0, eviction_policy="evict_first")
        dst_off = slot64 * cache_slot_stride64 + head * head_dim64 + cols
        if layer == 0:
            tl.store(v0_ptr + dst_off, vals, mask=mask)
        elif layer == 1:
            tl.store(v1_ptr + dst_off, vals, mask=mask)
        elif layer == 2:
            tl.store(v2_ptr + dst_off, vals, mask=mask)
        elif layer == 3:
            tl.store(v3_ptr + dst_off, vals, mask=mask)
        else:
            tl.store(v4_ptr + dst_off, vals, mask=mask)
        return

    half: tl.constexpr = HEAD_DIM // 2
    half64 = tl.cast(half, tl.int64)
    cols = tl.arange(0, half).to(tl.int64)[None, :]
    src_off0 = tok64 * kv_tok_stride64 + layer * kv_layer_stride64 + head * head_dim64 + cols
    x0 = tl.load(kv_ptr + src_off0, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x1 = tl.load(kv_ptr + (src_off0 + half64), mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    w_off0 = layer * key_norms_stride64 + cols
    w0 = tl.load(key_norms_ptr + w_off0).to(tl.float32)
    w1 = tl.load(key_norms_ptr + (w_off0 + half64)).to(tl.float32)

    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)[:, None]
    out_ty = k0_ptr.dtype.element_ty
    n0 = (x0 * rstd * w0).to(out_ty).to(tl.float32)
    n1 = (x1 * rstd * w1).to(out_ty).to(tl.float32)

    pos_f = tl.maximum(tl.load(positions_ptr + tokens64, mask=token_mask, other=0), 0).to(tl.float64)[:, None]
    inv = tl.load(inv_freq_ptr + cols).to(tl.float64)
    angles = pos_f * inv
    cos = libdevice.cos(angles).to(tl.float32)
    sin = libdevice.sin(angles).to(tl.float32)
    r0 = (n0 * cos - n1 * sin).to(out_ty)
    r1 = (n1 * cos + n0 * sin).to(out_ty)

    dst_off0 = slot64 * cache_slot_stride64 + head * head_dim64 + cols
    dst_off1 = dst_off0 + half64
    if layer == 0:
        tl.store(k0_ptr + dst_off0, r0, mask=mask)
        tl.store(k0_ptr + dst_off1, r1, mask=mask)
    elif layer == 1:
        tl.store(k1_ptr + dst_off0, r0, mask=mask)
        tl.store(k1_ptr + dst_off1, r1, mask=mask)
    elif layer == 2:
        tl.store(k2_ptr + dst_off0, r0, mask=mask)
        tl.store(k2_ptr + dst_off1, r1, mask=mask)
    elif layer == 3:
        tl.store(k3_ptr + dst_off0, r0, mask=mask)
        tl.store(k3_ptr + dst_off1, r1, mask=mask)
    else:
        tl.store(k4_ptr + dst_off0, r0, mask=mask)
        tl.store(k4_ptr + dst_off1, r1, mask=mask)


def _validate_dspark_5l_cache(
    cache: torch.Tensor,
    *,
    name: str,
    num_kv_heads: int,
    head_dim: int,
    device: torch.device,
) -> tuple[int | torch.SymInt, int | torch.SymInt]:
    width = num_kv_heads * head_dim
    if cache.device != device:
        raise ValueError(f"{name} must be on device {device}, got {cache.device}")
    if cache.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be BF16, got {cache.dtype}")
    _check_no_self_overlap(cache, name)
    if cache.ndim == 4:
        if cache.shape[2] != num_kv_heads or cache.shape[3] != head_dim:
            raise ValueError(
                f"{name} must have shape [pages, page_size, {num_kv_heads}, {head_dim}], got {tuple(cache.shape)}"
            )
        if statically_known_true(cache.shape[1] <= 0):
            raise ValueError(f"{name} page_size must be positive, got {cache.shape[1]}")
        if cache.stride(3) != 1 or (num_kv_heads > 1 and cache.stride(2) != head_dim):
            raise ValueError(f"{name} must have contiguous [Hkv, D] slot rows, got strides {tuple(cache.stride())}")
        capacity = cache.shape[0] * cache.shape[1]
        if statically_known_true(cache.shape[1] == 1):
            slot_stride = cache.stride(0)
        elif statically_known_true(cache.shape[0] <= 1):
            slot_stride = cache.stride(1)
        else:
            if statically_known_true(cache.stride(0) != cache.shape[1] * cache.stride(1)):
                raise ValueError(
                    f"{name} pages must be contiguous across slots for linear slot indexing, got strides {tuple(cache.stride())}"
                )
            if (
                torch.compiler.is_compiling()
                or isinstance(cache.shape[0], torch.SymInt)
                or isinstance(cache.shape[1], torch.SymInt)
            ):
                torch._check(cache.shape[1] > 0)
                torch._check((cache.shape[0] <= 1) | (cache.stride(0) == cache.shape[1] * cache.stride(1)))
            slot_stride = cache.stride(1)
    elif cache.ndim == 3:
        if cache.shape[1] != num_kv_heads or cache.shape[2] != head_dim:
            raise ValueError(
                f"{name} must have shape [slots, {num_kv_heads}, {head_dim}], got {tuple(cache.shape)}"
            )
        if cache.stride(2) != 1 or (num_kv_heads > 1 and cache.stride(1) != head_dim):
            raise ValueError(f"{name} must have contiguous [Hkv, D] slot rows, got strides {tuple(cache.stride())}")
        capacity = cache.shape[0]
        slot_stride = cache.stride(0)
    elif cache.ndim == 2:
        if cache.shape[1] != width or cache.stride(1) != 1:
            raise ValueError(
                f"{name} must have shape [slots, {width}] with unit inner stride, got {tuple(cache.shape)}"
            )
        capacity = cache.shape[0]
        slot_stride = cache.stride(0)
    else:
        raise ValueError(f"{name} must be a 2D, 3D, or 4D BF16 cache tensor, got ndim={cache.ndim}")

    if statically_known_true(capacity > 1):
        _check_dim_ge(
            slot_stride,
            width,
            f"{name} slot stride {slot_stride} must be >= {width} to avoid slot self-overlap",
        )
    elif torch.compiler.is_compiling() or isinstance(capacity, torch.SymInt):
        if not statically_known_true(capacity <= 1):
            torch._check((capacity <= 1) | (slot_stride >= width))
    return capacity, slot_stride


def dspark_context_kv_norm_rope_write_5l(
    kv: torch.Tensor,
    *,
    key_norms: torch.Tensor,
    inv_freq: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    k_caches: Sequence[torch.Tensor],
    v_caches: Sequence[torch.Tensor],
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> None:
    """Fuse 5-layer DSpark context key RMSNorm, NeoX RoPE, and paged BF16 KV cache write into one kernel.

    Caller contract: distinct active tokens must map to distinct in-range ``slots`` values;
    duplicate live slots produce unspecified concurrent write ordering.
    """
    if not isinstance(k_caches, Sequence) or isinstance(k_caches, (str, bytes)):
        raise TypeError("k_caches must be a sequence of 5 tensors")
    if not isinstance(v_caches, Sequence) or isinstance(v_caches, (str, bytes)):
        raise TypeError("v_caches must be a sequence of 5 tensors")
    if len(k_caches) != 5 or len(v_caches) != 5:
        raise ValueError("5-layer fused DSpark context writer requires exactly 5 key and value caches")

    _check_operand_types(
        (kv, key_norms, inv_freq, positions, slots, *k_caches, *v_caches),
        "dspark_context_kv_norm_rope_write_5l",
    )
    _require_int(num_kv_heads, "num_kv_heads", min_value=1)
    _require_power_of_two(head_dim, "head_dim", min_value=2)
    eps_f = _require_positive_finite_float(eps, "eps")
    grid_y = 5 * 2 * num_kv_heads
    if grid_y > _MAX_GRID_Y:
        raise ValueError(
            f"dspark_context_kv_norm_rope_write_5l grid_y {grid_y} exceeds CUDA gridDim.y limit {_MAX_GRID_Y}"
        )

    if kv.device.type != "cuda":
        raise ValueError(f"dspark_context_kv_norm_rope_write_5l requires CUDA tensors, got {kv.device}")
    if kv.dtype != torch.bfloat16:
        raise ValueError(f"kv must be BF16, got {kv.dtype}")
    _check_non_negative_strides(kv, "kv")
    width = num_kv_heads * head_dim
    num_tokens = kv.shape[0]
    if kv.ndim == 2:
        if kv.shape[1] != 5 * 2 * width or kv.stride(1) != 1:
            raise ValueError(
                f"2D kv must have shape [num_tokens, {5 * 2 * width}] with unit inner stride, got {tuple(kv.shape)}"
            )
    elif kv.ndim == 3:
        if kv.shape[1] != 5 or kv.shape[2] != 2 * width or kv.stride(2) != 1:
            raise ValueError(
                f"3D kv must have shape [num_tokens, 5, {2 * width}] with unit inner stride, got {tuple(kv.shape)}"
            )
    else:
        raise ValueError(f"kv must be 2D or 3D BF16, got ndim={kv.ndim}")

    if key_norms.device != kv.device or inv_freq.device != kv.device or positions.device != kv.device or slots.device != kv.device:
        raise ValueError("key_norms, inv_freq, positions, and slots must be on the same device as kv")
    if key_norms.ndim != 2 or key_norms.shape != (5, head_dim) or key_norms.stride(1) != 1:
        raise ValueError(f"key_norms must have shape (5, {head_dim}) with unit inner stride, got {tuple(key_norms.shape)}")
    _check_non_negative_strides(key_norms, "key_norms")
    if key_norms.dtype not in _DSPARK_WEIGHT_DTYPES:
        raise ValueError(f"key_norms must be BF16 or FP32, got {key_norms.dtype}")
    if inv_freq.ndim != 1 or inv_freq.shape != (head_dim // 2,) or inv_freq.stride(0) != 1:
        raise ValueError(f"inv_freq must be contiguous 1D of shape ({head_dim // 2},), got {tuple(inv_freq.shape)}")
    if inv_freq.dtype not in (torch.float64, torch.float32):
        raise ValueError(f"inv_freq must be FP64 or FP32, got {inv_freq.dtype}")
    if positions.ndim != 1 or positions.dtype not in (torch.int64, torch.int32) or positions.stride(0) != 1:
        raise ValueError("positions must be contiguous 1D int64/int32 with length >= num_tokens")
    _check_dim_ge(positions.shape[0], num_tokens, "positions must be contiguous 1D int64/int32 with length >= num_tokens")
    if slots.ndim != 1 or slots.dtype not in (torch.int64, torch.int32) or slots.stride(0) != 1:
        raise ValueError("slots must be contiguous 1D int64/int32 with length >= num_tokens")
    _check_dim_ge(slots.shape[0], num_tokens, "slots must be contiguous 1D int64/int32 with length >= num_tokens")

    capacities: list[int | torch.SymInt] = []
    slot_strides: list[int | torch.SymInt] = []
    named_outputs: list[tuple[str, torch.Tensor]] = []
    for idx, c in enumerate(k_caches):
        cap, s_stride = _validate_dspark_5l_cache(
            c, name=f"k_caches[{idx}]", num_kv_heads=num_kv_heads, head_dim=head_dim, device=kv.device
        )
        capacities.append(cap)
        slot_strides.append(s_stride)
        named_outputs.append((f"k_caches[{idx}]", c))
    for idx, c in enumerate(v_caches):
        cap, s_stride = _validate_dspark_5l_cache(
            c, name=f"v_caches[{idx}]", num_kv_heads=num_kv_heads, head_dim=head_dim, device=kv.device
        )
        capacities.append(cap)
        slot_strides.append(s_stride)
        named_outputs.append((f"v_caches[{idx}]", c))

    cache_capacity = capacities[0]
    cache_slot_stride = slot_strides[0]
    for idx in range(1, len(capacities)):
        _check_dim_eq(
            capacities[idx],
            cache_capacity,
            f"all 10 caches must share slot capacity {cache_capacity}, got {capacities[idx]}",
        )
        if not statically_known_true(cache_capacity <= 1):
            _check_dim_eq(
                slot_strides[idx],
                cache_slot_stride,
                f"all 10 caches must share slot stride {cache_slot_stride}, got {slot_strides[idx]}",
            )

    named_inputs = (
        ("kv", kv),
        ("key_norms", key_norms),
        ("inv_freq", inv_freq),
        ("positions", positions),
        ("slots", slots),
    )
    _check_no_overlap(named_outputs, named_inputs)

    block_t = _select_block_t(num_tokens)
    grid_x = _checked_grid_x(num_tokens, block_t, "dspark_context_kv_norm_rope_write_5l")
    if statically_known_true(num_tokens == 0):
        return

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        _emit_compiled_storage_guard(
            [t for _, t in named_outputs],
            [t for _, t in named_inputs],
        )
        kv = kv.resolve_neg()
        key_norms = key_norms.resolve_neg()
        inv_freq = inv_freq.resolve_neg()
        positions = positions.resolve_neg()
        slots = slots.resolve_neg()

    # Derive strides from the final resolved tensors immediately before launch.
    kv_tok_stride = kv.stride(0)
    kv_layer_stride: int | torch.SymInt = kv.stride(1) if kv.ndim == 3 else 2 * width
    grid = (grid_x, grid_y)
    with _launch_device_context(kv.device, kv, key_norms, inv_freq, positions, slots, *k_caches, *v_caches):
        torch.library.wrap_triton(_dspark_context_kv_norm_rope_write_5l_kernel)[grid](
            kv,
            kv_tok_stride,
            kv_layer_stride,
            key_norms,
            key_norms.stride(0),
            inv_freq,
            positions,
            slots,
            k_caches[0], v_caches[0],
            k_caches[1], v_caches[1],
            k_caches[2], v_caches[2],
            k_caches[3], v_caches[3],
            k_caches[4], v_caches[4],
            cache_slot_stride,
            cache_capacity,
            num_tokens,
            eps=eps_f,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            BLOCK_T=block_t,
            num_warps=4,
            enable_fp_fusion=False,
        )
