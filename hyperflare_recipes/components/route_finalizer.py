# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Route normalization and weighted expert accumulation kernels."""

import contextlib

import torch
from torch._guards import detect_fake_mode
import triton
import triton.language as tl

from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton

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


def _overlaps(first: torch.Tensor, second: torch.Tensor) -> bool:
    """Compare contiguous byte spans, including views with different element sizes."""
    if (first.device != second.device or first.device.type == "meta"
            or not first.numel() or not second.numel()):
        return False
    if detect_fake_mode(first) is None and detect_fake_mode(second) is None:
        left, right = first.data_ptr(), second.data_ptr()
        return left < right + second.nbytes and right < left + first.nbytes
    if first.untyped_storage()._cdata != second.untyped_storage()._cdata:
        return False
    left = first.storage_offset() * first.element_size()
    right = second.storage_offset() * second.element_size()
    return left < right + second.nbytes and right < left + first.nbytes


def _route_block(routes, num_experts):
    if (routes.ndim != 3 or min(routes.shape) <= 0 or routes.shape[0] >= 2**31
            or type(num_experts) is not int or not 0 < num_experts < 2**31):
        raise ValueError("route finalization requires positive [tokens, top_k, hidden] dimensions "
                         "and positive int32 token and expert counts")
    return triton.next_power_of_2(routes.shape[2])


class _PreparedFinalizer:
    """Bind the normalization tensor and specialize both launch paths to the same route layout."""

    def _prepare(self, kernel, tensors, block, num_experts, eps):
        routes, norm, weights, ids, valid_tokens, output = tensors
        self._routes_shape = tuple(routes.shape)
        self._weights_shape = self._routes_shape[:2]
        self._device = routes.device
        self.output_shape = (routes.shape[0], routes.shape[2])
        self._require_align16 = (False, False, False, False)
        self._validate_operands(routes, weights, ids, valid_tokens)
        if (output.dtype != routes.dtype or output.shape != self.output_shape
                or output.device != self._device or not output.is_contiguous()):
            raise ValueError("route finalizer output must be contiguous BF16 [tokens, hidden] on the route device")
        if norm.device != self._device or not norm.is_contiguous():
            raise ValueError("route normalization weights must be contiguous on the route device")
        if (not isinstance(eps, (int, float)) or isinstance(eps, bool)
                or not (_F32_INFO.tiny <= eps <= _F32_INFO.max)):
            raise ValueError("route finalization requires finite positive FP32 eps")
        if any(_overlaps(output, tensor) for tensor in tensors[:-1]):
            raise ValueError("route finalizer output must not overlap any input")
        if self._device.type == "cuda" and detect_fake_mode(routes) is None:
            self._require_align16 = tuple(
                tensor.data_ptr() % 16 == 0 for tensor in (routes, weights, ids, valid_tokens)
            )

        record_numeric_tensor(norm)
        self.output = output
        with _launch_device_context(routes):
            self.kernel = prepare_triton(
                kernel, (*tensors, routes.shape[2], routes.shape[1], num_experts, float(eps), block),
                (routes.shape[0], 1, 1), num_warps=8, enable_fp_fusion=False,
            )

    def _validate_operands(self, routes, weights, ids, valid_tokens, *, check_alignment=False):
        operands = (routes, weights, ids, valid_tokens)
        if any(not isinstance(t, torch.Tensor) or t.device != self._device or not t.is_contiguous()
               for t in operands):
            raise ValueError(f"route finalizer operands must be contiguous tensors on {self._device}")
        if routes.shape != self._routes_shape or routes.dtype != torch.bfloat16:
            raise ValueError(f"routes must be BF16 with shape {self._routes_shape}")
        if weights.shape != self._weights_shape or weights.dtype != torch.float32:
            raise ValueError(f"routing weights must be FP32 with shape {self._weights_shape}")
        if ids.shape != self._weights_shape or ids.dtype != torch.int32:
            raise ValueError(f"route ids must be int32 with shape {self._weights_shape}")
        if valid_tokens.dtype != torch.int32 or valid_tokens.numel() != 1:
            raise ValueError("valid_tokens must contain one int32 value")
        if (check_alignment and self._device.type == "cuda"
                and not torch.compiler.is_dynamo_compiling()
                and detect_fake_mode(routes) is None):
            if any(need16 and tensor.data_ptr() % 16 != 0
                   for tensor, need16 in zip(operands, self._require_align16)):
                raise ValueError("route finalizer runtime operands must preserve 16-byte alignment of prepared tensors")

    def functional(self):
        if self.output is not None:
            self.output = None
            args = self.kernel.args
            self.kernel.args = (None, args[1], None, None, None, None, *args[6:])
        return self

    def _run(self, routes, weights, ids, valid_tokens):
        self._validate_operands(routes, weights, ids, valid_tokens, check_alignment=True)
        output = torch.empty(self.output_shape, dtype=routes.dtype, device=self._device)
        operation = self.kernel
        args = (routes, operation.args[1], weights, ids, valid_tokens, output, *operation.args[6:])
        with _launch_device_context(routes):
            launch_triton(operation.kernel, operation.compiled, args, operation.grid, **operation.options)
        return output


@triton.jit
def _normalize_weight_sum(routes, gain, weights, ids, valid_tokens, output,
                          HIDDEN: tl.constexpr, TOP_K: tl.constexpr, EXPERTS: tl.constexpr, EPS: tl.constexpr,
                          BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK).to(tl.int64)
    slots = tl.arange(0, TOP_K).to(tl.int64)
    total = tl.full((BLOCK,), 0.0, tl.float32)
    if token < tl.load(valid_tokens).to(tl.int64):
        expert_ids = tl.load(ids + token * TOP_K + slots)
        route_valid = (expert_ids >= 0) & (expert_ids < EXPERTS)
        x = tl.load(routes + (token * TOP_K + slots[:, None]) * HIDDEN + columns[None, :],
                    mask=route_valid[:, None] & (columns[None, :] < HIDDEN), other=0.0).to(tl.float32)
        scale = tl.load(gain + columns, mask=columns < HIDDEN, other=0.0).to(tl.float32)
        # The centered gain addition and the scaled input each round to BF16.
        scale = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
        x = (x * scale[None, :]).to(tl.bfloat16).to(tl.float32)
        variance = tl.sum(x * x, axis=1) / HIDDEN
        normalized = (x * tl.rsqrt(variance[:, None] + EPS)).to(tl.bfloat16).to(tl.float32)
        weight = tl.load(weights + token * TOP_K + slots, mask=route_valid, other=0.0)
        weighted = (normalized * weight[:, None]).to(tl.bfloat16).to(tl.float32)
        remaining = tl.where(route_valid, expert_ids, 2147483647)
        # Sum duplicate slots together, rounding the running total once per expert in ID order.
        for _ in range(TOP_K):
            first = tl.min(remaining, axis=0)
            selected = (remaining == first) & (remaining < EXPERTS) & route_valid
            contribution = tl.sum(tl.where(selected[:, None], weighted, 0.0), axis=0)
            total = (total + contribution).to(tl.bfloat16).to(tl.float32)
            remaining = tl.where(selected, 2147483647, remaining)
    tl.store(output + token * HIDDEN + columns, total.to(tl.bfloat16), mask=columns < HIDDEN)


class PreparedRouteFinalizer(_PreparedFinalizer):
    """Normalize replicated raw routes before applying FP32 routing weights."""

    def __init__(self, routes, gain, weights, ids, valid_tokens, output, *, eps, num_experts):
        block = _route_block(routes, num_experts)
        top_k = routes.shape[1]
        if top_k & (top_k - 1) or top_k * block > tl.core.TRITON_MAX_TENSOR_NUMEL:
            raise ValueError("route finalization requires power-of-two top_k and a tile within Triton's element limit")
        if gain.dtype != torch.bfloat16 or gain.shape != (routes.shape[2],):
            raise ValueError("route finalization requires a BF16 gain vector of hidden width")
        self._gain = gain
        self._prepare(_normalize_weight_sum, (routes, gain, weights, ids, valid_tokens, output),
                      block, num_experts, eps)

    def run(self, routes, weights, ids, num_valid_tokens):
        return self._run(routes, weights, ids, num_valid_tokens)

    def __call__(self, routes=None, weights=None, ids=None, num_valid_tokens=None):
        operands = (routes, weights, ids, num_valid_tokens)
        if all(value is None for value in operands):
            if self.output is None:
                raise ValueError("functional route finalizer requires runtime route operands")
            with _launch_device_context(self._gain):
                self.kernel()
            return self.output
        if any(value is None for value in operands):
            raise TypeError("route finalizer requires either no arguments or all four runtime operands")
        return self.run(routes, weights, ids, num_valid_tokens)


@triton.jit
def _per_expert_norm_weight_sum(routes, scales, weights, ids, valid_tokens, output,
                                HIDDEN: tl.constexpr, TOP_K: tl.constexpr, EXPERTS: tl.constexpr,
                                EPS: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK).to(tl.int64)
    in_bounds = columns < HIDDEN
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    if token < tl.load(valid_tokens).to(tl.int64):
        for slot in tl.static_range(TOP_K):
            route_index = token * TOP_K + slot
            expert = tl.load(ids + route_index).to(tl.int64)
            if (expert >= 0) & (expert < EXPERTS):
                x = tl.load(routes + route_index * HIDDEN + columns, mask=in_bounds, other=0.0).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + EPS)
                scale = tl.load(scales + expert * HIDDEN + columns, mask=in_bounds, other=0.0).to(tl.float32)
                # Round each normalized route to BF16 before FP32 route weighting to match canonical per-expert RMSNorm.
                normed = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)
                weight = tl.load(weights + route_index)
                acc += normed * weight
    tl.store(output + token * HIDDEN + columns, acc.to(tl.bfloat16), mask=in_bounds)


class PreparedPerExpertRouteFinalizer(_PreparedFinalizer):
    """Apply per-expert FP32 RMSNorm to reduced routes and accumulate weighted outputs in FP32."""

    def __init__(self, routes, scales, weights, ids, valid_tokens, output, *, eps, num_experts=None):
        expected_experts = scales.shape[0] if (num_experts is None and scales.ndim == 2) else num_experts
        block = _route_block(routes, expected_experts)
        if block > tl.core.TRITON_MAX_TENSOR_NUMEL:
            raise ValueError("per-expert route finalization requires a hidden tile within Triton's element limit")
        if scales.dtype != torch.float32 or scales.shape != (expected_experts, routes.shape[2]):
            raise ValueError("per-expert route finalization requires FP32 scales with shape [experts, hidden]")
        self._scales = scales
        self._prepare(_per_expert_norm_weight_sum, (routes, scales, weights, ids, valid_tokens, output),
                      block, expected_experts, eps)

    def run(self, routes, weights, ids, valid_tokens):
        return self._run(routes, weights, ids, valid_tokens)

    def __call__(self, routes=None, weights=None, ids=None, valid_tokens=None):
        operands = (routes, weights, ids, valid_tokens)
        if all(value is None for value in operands):
            if self.output is None:
                raise ValueError("functional per-expert route finalizer requires runtime route operands")
            with _launch_device_context(self._scales):
                self.kernel()
            return self.output
        if any(value is None for value in operands):
            raise TypeError("per-expert route finalizer requires either no arguments or all four runtime operands")
        return self.run(routes, weights, ids, valid_tokens)
