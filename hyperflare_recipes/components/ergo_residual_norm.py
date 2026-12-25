# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused FP32 sandwich RMSNorm and gated residual boundary for Ergo."""

import contextlib
import math

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode


_F32_INFO = torch.finfo(torch.float32)


def _launch_device_context(tensor: torch.Tensor):
    device = tensor.device
    if device.type != "cuda":
        return contextlib.nullcontext()
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    if detect_fake_mode(tensor) is not None:
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def _validate_eps(eps: float) -> None:
    if not (isinstance(eps, (int, float)) and not isinstance(eps, bool) and _F32_INFO.tiny <= eps <= _F32_INFO.max):
        raise ValueError("Ergo residual norm eps must be a positive normal FP32 value")


def precompute_residual_coefficients(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 ``(branch_coef, residual_coef)`` for ``sigmoid(s) * branch + sqrt(1 - sigmoid(s)^2) * residual``.

    Uses ``sigmoid(s) * sqrt(2 * exp(-s) + exp(-2 * s))`` when ``s >= 1`` to avoid
    catastrophic cancellation in ``1 - sigmoid(s)^2``.
    """
    s = scale.float()
    sig = torch.sigmoid(s)
    residual_coef = torch.where(
        s < 1.0,
        torch.sqrt(1.0 - sig * sig),
        sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s)),
    )
    return sig.contiguous(), residual_coef.contiguous()


@triton.jit
def _ergo_residual_norm_kernel(
    branch_ptr,
    shared_ptr,
    shared_scale_ptr,
    post_weight_ptr,
    branch_coef_ptr,
    residual_coef_ptr,
    residual_ptr,
    next_weight_ptr,
    residual_out_ptr,
    next_input_ptr,
    branch_stride,
    shared_stride,
    residual_stride,
    residual_out_stride,
    next_input_stride,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK).to(tl.int64)
    mask = cols < hidden_size

    branch = tl.load(branch_ptr + row * branch_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_SHARED:
        shared = tl.load(shared_ptr + row * shared_stride + cols, mask=mask, other=0.0).to(tl.float32)
        shared_scale = tl.load(shared_scale_ptr + cols, mask=mask, other=0.0)
        shared_rstd = tl.rsqrt(tl.sum(shared * shared, axis=0) / hidden_size + eps)
        shared_normed = (shared * shared_rstd * shared_scale).to(tl.bfloat16).to(tl.float32)
        branch = (branch + shared_normed).to(tl.bfloat16).to(tl.float32)

    post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0)
    branch_rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_size + eps)
    branch_normed = branch * branch_rstd * post_weight

    residual = tl.load(residual_ptr + row * residual_stride + cols, mask=mask, other=0.0)
    branch_coef = tl.load(branch_coef_ptr + cols, mask=mask, other=0.0)
    residual_coef = tl.load(residual_coef_ptr + cols, mask=mask, other=0.0)
    residual_new = branch_coef * branch_normed + residual_coef * residual
    tl.store(residual_out_ptr + row * residual_out_stride + cols, residual_new, mask=mask)

    next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0)
    next_rstd = tl.rsqrt(tl.sum(residual_new * residual_new, axis=0) / hidden_size + eps)
    tl.store(
        next_input_ptr + row * next_input_stride + cols,
        (residual_new * next_rstd * next_weight).to(next_input_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _ergo_residual_norm_mxfp8_kernel(
    branch_ptr,
    shared_ptr,
    shared_scale_ptr,
    post_weight_ptr,
    branch_coef_ptr,
    residual_coef_ptr,
    residual_ptr,
    next_weight_ptr,
    residual_out_ptr,
    next_input_ptr,
    x_fp8_ptr,
    x_sf_ptr,
    shared_sf_ptr,
    branch_stride,
    shared_stride,
    residual_stride,
    residual_out_stride,
    next_input_stride,
    x_fp8_stride_m,
    x_sf_stride_m,
    x_sf_stride_k,
    shared_sf_stride_m,
    shared_sf_stride_k,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    WRITE_SHARED_SF: tl.constexpr,
    SHARED_BLOCK_M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK).to(tl.int64)
    mask = cols < hidden_size

    branch = tl.load(branch_ptr + row * branch_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_SHARED:
        shared = tl.load(shared_ptr + row * shared_stride + cols, mask=mask, other=0.0).to(tl.float32)
        shared_scale = tl.load(shared_scale_ptr + cols, mask=mask, other=0.0)
        shared_rstd = tl.rsqrt(tl.sum(shared * shared, axis=0) / hidden_size + eps)
        shared_normed = (shared * shared_rstd * shared_scale).to(tl.bfloat16).to(tl.float32)
        branch = (branch + shared_normed).to(tl.bfloat16).to(tl.float32)

    post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0)
    branch_rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_size + eps)
    branch_normed = branch * branch_rstd * post_weight

    residual = tl.load(residual_ptr + row * residual_stride + cols, mask=mask, other=0.0)
    branch_coef = tl.load(branch_coef_ptr + cols, mask=mask, other=0.0)
    residual_coef = tl.load(residual_coef_ptr + cols, mask=mask, other=0.0)
    residual_new = branch_coef * branch_normed + residual_coef * residual
    tl.store(residual_out_ptr + row * residual_out_stride + cols, residual_new, mask=mask)

    next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0)
    next_rstd = tl.rsqrt(tl.sum(residual_new * residual_new, axis=0) / hidden_size + eps)
    next_bf16 = (residual_new * next_rstd * next_weight).to(next_input_ptr.dtype.element_ty)
    tl.store(next_input_ptr + row * next_input_stride + cols, next_bf16, mask=mask)

    # Quantize next_bf16 in registers to MXFP8 E4M3 + packed UE8M0 scales matching MegaMoE input staging.
    num_k_blocks: tl.constexpr = BLOCK // 128
    grouped = tl.reshape(next_bf16.to(tl.float32), [num_k_blocks, 4, 32])
    amax = tl.maximum(tl.max(tl.abs(grouped), axis=2), 1.0e-4)
    scale = amax / 448.0
    scale_bits = scale.to(tl.uint32, bitcast=True)
    scale_exp = ((scale_bits >> 23) & 0xFF) + ((scale_bits & 0x7FFFFF) != 0).to(tl.uint32)
    scale_exp = tl.minimum(tl.maximum(scale_exp, 1), 254)
    quant_scale = (scale_exp << 23).to(tl.float32, bitcast=True)

    fp8 = tl.reshape(grouped * (1.0 / quant_scale)[:, :, None], [BLOCK]).to(tl.float8e4nv)
    tl.store(x_fp8_ptr + row * x_fp8_stride_m + cols, fp8, mask=mask)

    k_blocks = tl.arange(0, num_k_blocks).to(tl.int64)
    packed_sf = tl.sum(scale_exp << (tl.arange(0, 4)[None, :] * 8), axis=1).to(tl.int32)
    tl.store(x_sf_ptr + row * x_sf_stride_m + k_blocks * x_sf_stride_k, packed_sf)

    if WRITE_SHARED_SF:
        m_block_id = row // SHARED_BLOCK_M
        m_in_block = row % SHARED_BLOCK_M
        aligned_block_m: tl.constexpr = triton.cdiv(SHARED_BLOCK_M, 128) * 128
        transposed_m = (m_in_block // 128) * 128 + (m_in_block % 32) * 4 + (m_in_block % 128) // 32
        shared_row = m_block_id * aligned_block_m + transposed_m
        tl.store(shared_sf_ptr + shared_row * shared_sf_stride_m + k_blocks * shared_sf_stride_k, packed_sf)


def _validate_vectors(hidden, device, post_weight, branch_coef, residual_coef, next_weight, shared_scale):
    vectors = (("post_weight", post_weight), ("branch_coef", branch_coef),
               ("residual_coef", residual_coef), ("next_weight", next_weight))
    if shared_scale is not None:
        vectors += (("shared_scale", shared_scale),)
    for name, vector in vectors:
        if (not isinstance(vector, torch.Tensor) or vector.shape != (hidden,) or vector.dtype != torch.float32
                or vector.device != device or not vector.is_contiguous()):
            raise ValueError(f"Ergo residual norm {name} must be a contiguous FP32 vector of length {hidden} on {device}")
    return vectors


def _validate_scale_strides(name: str, scales: torch.Tensor, rows: int) -> None:
    cols = scales.shape[1]
    row_stride, col_stride = scales.stride()
    if row_stride < 0 or col_stride < 0:
        raise ValueError(f"Ergo residual norm {name} requires non-negative strides")
    if (rows > 1 and row_stride == 0) or (cols > 1 and col_stride == 0):
        raise ValueError(f"Ergo residual norm {name} has overlapping strides")
    if rows > 1 and cols > 1:
        # The smallest address collision steps by col_stride/g rows and row_stride/g columns.
        g = math.gcd(row_stride, col_stride)
        if col_stride // g < rows and row_stride // g < cols:
            raise ValueError(f"Ergo residual norm {name} has overlapping strides")


def _max_shared_sf_row(rows: int, shared_block_m: int) -> int:
    """Return the highest scale row written by a nonempty batch after the 32-by-4 transpose."""
    aligned_block_m = triton.cdiv(shared_block_m, 128) * 128
    block_id, in_block = divmod(rows - 1, shared_block_m)
    group, rem = divmod(in_block, 128)
    max_transposed = group * 128 + (rem * 4 if rem < 32 else 124 + (rem - 31) // 32)
    return block_id * aligned_block_m + max_transposed


def _validate_shared_sf(shared_sf, rows, sf_cols, shared_block_m, device):
    if type(shared_block_m) is not int or not 0 < shared_block_m < 2**31:
        raise ValueError("Ergo residual norm shared_block_m must be a positive int32")
    if (shared_sf.ndim != 2 or shared_sf.shape[1] != sf_cols or shared_sf.dtype != torch.int32
            or shared_sf.device != device or (rows > 0 and shared_sf.shape[0] == 0)):
        raise ValueError(f"Ergo residual norm shared_sf must be a writable int32 matrix with {sf_cols} columns on {device}")

    # MegaMoE exposes only the logical rows of a padded scale allocation.
    max_row = _max_shared_sf_row(rows, shared_block_m) if rows else -1
    _validate_scale_strides("shared_sf", shared_sf, max_row + 1)
    if (rows and not torch.compiler.is_dynamo_compiling() and detect_fake_mode(shared_sf) is None
            and shared_sf.device.type != "meta"):
        last = shared_sf.storage_offset() + max_row * shared_sf.stride(0) + (sf_cols - 1) * shared_sf.stride(1)
        if last >= shared_sf.untyped_storage().nbytes() // shared_sf.element_size():
            raise ValueError("Ergo residual norm shared_sf storage does not cover the swizzled rows")
    return max_row


def _byte_span(tensor: torch.Tensor, max_row: int | None = None):
    itemsize = tensor.element_size()
    if detect_fake_mode(tensor) is not None:
        storage = tensor.untyped_storage()._cdata
        start = tensor.storage_offset() * itemsize
    else:
        storage = None
        start = tensor.data_ptr()
    last = (tensor.shape[0] - 1 if max_row is None else max_row) * tensor.stride(0)
    if tensor.ndim == 2:
        last += (tensor.shape[1] - 1) * tensor.stride(1)
    return storage, start, start + (last + 1) * itemsize


def _validate_aliases(inputs, outputs, max_shared_row):
    spans = [(name, tensor, *_byte_span(tensor)) for name, tensor in inputs if tensor is not None]
    for name, tensor in outputs:
        if tensor is None:
            continue
        storage, start, end = _byte_span(tensor, max_shared_row if name == "shared_sf" else None)
        for other_name, other, other_storage, lo, hi in spans:
            if storage != other_storage or start >= hi or lo >= end:
                continue
            if (name == "residual_out" and other_name == "residual" and start == lo
                    and tensor.shape == other.shape
                    and (tensor.shape[0] <= 1 or tensor.stride() == other.stride())):
                continue
            raise ValueError(f"Ergo residual norm {name} overlaps {other_name}")
        spans.append((name, tensor, storage, start, end))


def ergo_residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    *,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float = 1e-12,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    next_input: torch.Tensor | None = None,
    x_fp8: torch.Tensor | None = None,
    x_sf: torch.Tensor | None = None,
    shared_sf: torch.Tensor | None = None,
    shared_block_m: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Ergo's sublayer boundary in FP32 and produce the next sublayer's BF16 (and optional MXFP8) input.

    Supports in-place ``residual_out is residual`` because each CTA processes one full row.
    """
    device = branch.device
    if device.type != "cuda":
        raise ValueError("Ergo residual norm requires a CUDA branch")
    if branch.ndim != 2 or residual.shape != branch.shape:
        raise ValueError("Ergo residual norm requires equal-shaped 2D branch and residual tensors")
    if branch.dtype != torch.bfloat16 or residual.dtype != torch.float32 or residual.device != device:
        raise ValueError("Ergo residual norm requires BF16 branch and FP32 residual on the same device")
    rows, hidden = branch.shape
    if hidden <= 0 or rows >= 2**31:
        raise ValueError("Ergo residual norm requires positive hidden size and fewer than 2**31 rows")
    if branch.stride(1) != 1 or residual.stride(1) != 1 or branch.stride(0) < 0 or residual.stride(0) < 0:
        raise ValueError("Ergo residual norm requires unit inner stride and non-negative row strides")
    _validate_eps(eps)
    block = triton.next_power_of_2(hidden)
    if block > tl.core.TRITON_MAX_TENSOR_NUMEL:
        raise ValueError("Ergo residual norm hidden size exceeds the Triton block limit")

    has_shared = shared is not None
    if has_shared != (shared_scale is not None):
        raise ValueError("Ergo residual norm requires shared output and shared_scale together")
    if has_shared and (shared.shape != branch.shape or shared.dtype != torch.bfloat16 or shared.device != device
                       or shared.stride(1) != 1 or shared.stride(0) < 0):
        raise ValueError("Ergo residual norm shared must match the BF16 branch shape, device and stride requirements")
    vectors = _validate_vectors(hidden, device, post_weight, branch_coef, residual_coef, next_weight, shared_scale)

    if (x_fp8 is None) != (x_sf is None):
        raise ValueError("Ergo residual norm fused MXFP8 quantization requires both x_fp8 and x_sf")
    if shared_sf is not None and x_fp8 is None:
        raise ValueError("Ergo residual norm shared_sf requires x_fp8 and x_sf")
    min_row_stride = hidden if rows > 1 else 0
    for name, output, dtype in (("residual_out", residual_out, torch.float32), ("next_input", next_input, torch.bfloat16),
                                ("x_fp8", x_fp8, torch.float8_e4m3fn)):
        if output is not None and (output.shape != branch.shape or output.dtype != dtype or output.device != device
                                   or output.stride(1) != 1 or output.stride(0) < min_row_stride):
            raise ValueError(f"Ergo residual norm {name} requires disjoint {dtype} rows matching branch on {device} "
                             "with unit inner stride")

    max_shared_row = None
    if x_fp8 is not None:
        if hidden != block or hidden % 128 != 0:
            raise ValueError("Ergo residual norm fused MXFP8 quantization requires 128-aligned power-of-two hidden_size")
        sf_cols = hidden // 128
        if x_sf.shape != (rows, sf_cols) or x_sf.dtype != torch.int32 or x_sf.device != device:
            raise ValueError(f"Ergo residual norm x_sf must be [{rows}, {sf_cols}] int32 on {device}")
        _validate_scale_strides("x_sf", x_sf, rows)
        if shared_sf is not None:
            max_shared_row = _validate_shared_sf(shared_sf, rows, sf_cols, shared_block_m, device)

    if rows and not torch.compiler.is_dynamo_compiling() and (
        residual_out is not None or next_input is not None or x_fp8 is not None
    ):
        _validate_aliases(
            (("branch", branch), ("residual", residual), ("shared", shared), *vectors),
            (("residual_out", residual_out), ("next_input", next_input), ("x_fp8", x_fp8),
             ("x_sf", x_sf), ("shared_sf", shared_sf)),
            max_shared_row,
        )
    if residual_out is None:
        residual_out = torch.empty((rows, hidden), dtype=residual.dtype, device=device)
    if next_input is None:
        next_input = torch.empty((rows, hidden), dtype=branch.dtype, device=device)
    if rows == 0:
        return residual_out, next_input

    num_warps = max(min(triton.next_power_of_2(triton.cdiv(hidden, 256)), 16), 4)
    operands = (branch, shared if has_shared else branch, shared_scale if has_shared else post_weight,
                post_weight, branch_coef, residual_coef, residual, next_weight, residual_out, next_input)
    strides = (branch.stride(0), shared.stride(0) if has_shared else branch.stride(0),
               residual.stride(0), residual_out.stride(0), next_input.stride(0))
    with _launch_device_context(branch):
        if x_fp8 is not None:
            scales = shared_sf if shared_sf is not None else x_sf
            torch.library.wrap_triton(_ergo_residual_norm_mxfp8_kernel)[(rows,)](
                *operands, x_fp8, x_sf, scales, *strides,
                x_fp8.stride(0), x_sf.stride(0), x_sf.stride(1), scales.stride(0), scales.stride(1),
                hidden_size=hidden, eps=float(eps), HAS_SHARED=has_shared,
                WRITE_SHARED_SF=shared_sf is not None, SHARED_BLOCK_M=shared_block_m if shared_sf is not None else 1,
                BLOCK=block, num_warps=num_warps, enable_fp_fusion=False,
            )
        else:
            torch.library.wrap_triton(_ergo_residual_norm_kernel)[(rows,)](
                *operands, *strides, hidden_size=hidden, eps=float(eps), HAS_SHARED=has_shared,
                BLOCK=block, num_warps=num_warps, enable_fp_fusion=False,
            )
    return residual_out, next_input


class PreparedErgoResidualNorm:
    """Caller-owned Ergo sandwich-norm + gated-residual boundary."""

    def __init__(
        self,
        *,
        post_weight: torch.Tensor,
        branch_coef: torch.Tensor,
        residual_coef: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float = 1e-12,
        shared_scale: torch.Tensor | None = None,
    ):
        if not isinstance(post_weight, torch.Tensor) or post_weight.ndim != 1 or post_weight.numel() == 0:
            raise ValueError("Ergo residual norm post_weight must be a nonempty vector")
        _validate_vectors(post_weight.numel(), post_weight.device, post_weight, branch_coef, residual_coef,
                          next_weight, shared_scale)
        _validate_eps(eps)
        self.post_weight = post_weight
        self.branch_coef = branch_coef
        self.residual_coef = residual_coef
        self.next_weight = next_weight
        self.eps = float(eps)
        self.shared_scale = shared_scale

    def __call__(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        *,
        shared: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        next_input: torch.Tensor | None = None,
        x_fp8: torch.Tensor | None = None,
        x_sf: torch.Tensor | None = None,
        shared_sf: torch.Tensor | None = None,
        shared_block_m: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return ergo_residual_norm(
            branch,
            residual,
            post_weight=self.post_weight,
            branch_coef=self.branch_coef,
            residual_coef=self.residual_coef,
            next_weight=self.next_weight,
            eps=self.eps,
            shared=shared,
            shared_scale=self.shared_scale,
            residual_out=residual_out,
            next_input=next_input,
            x_fp8=x_fp8,
            x_sf=x_sf,
            shared_sf=shared_sf,
            shared_block_m=shared_block_m,
        )
