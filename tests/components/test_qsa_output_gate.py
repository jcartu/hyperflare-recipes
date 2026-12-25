# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU, FakeTensorMode, and SM120 CUDA parity tests for fused QSA output gating."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from b12x.gemm.blockscaled import MXFP8LinearWeight
from torch._dynamo.testing import CompileCounter, CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import hyperflare_recipes.components.qsa_output_gate as qsa_gate_mod
import hyperflare_recipes.recipes.qwen38.attention as attention_mod
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.qsa_output_gate import qsa_gate_mask, qsa_gate_mask_reference
from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention

_CUDA_ENABLED = (
    os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()
)


def _make_inputs(tokens: int, q_heads: int, kv_heads: int, device: torch.device, seed: int = 7):
    gen = torch.Generator(device=device).manual_seed(seed)
    head_dim = 256
    qkv_cols = q_heads * 2 * head_dim + 2 * kv_heads * head_dim
    attended = torch.randn((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device, generator=gen)
    projected_qkv = torch.randn((tokens, qkv_cols), dtype=torch.bfloat16, device=device, generator=gen)
    request_ids = torch.arange(tokens, dtype=torch.int32, device=device)
    if tokens >= 2:
        request_ids[-1] = -1
    if tokens >= 6:
        request_ids[2] = -1
    return attended, projected_qkv, request_ids


def _legacy_unfused_gate_mask(
    attended: torch.Tensor,
    projected_qkv: torch.Tensor,
    request_ids: torch.Tensor,
    *,
    q_heads: int,
) -> torch.Tensor:
    """Literal legacy BF16 expression from qwen38/attention.py."""
    tokens = int(attended.shape[0])
    gate = projected_qkv[:, : q_heads * 512].view(tokens, q_heads, 512)[..., 256:]
    gated = attended.flatten(1) * torch.sigmoid(gate.reshape(tokens, q_heads * 256))
    return gated.masked_fill((request_ids < 0)[:, None], 0)


@pytest.mark.parametrize("tokens,q_heads,kv_heads", [(1, 16, 2), (8, 16, 2), (32, 8, 1), (64, 16, 2)])
def test_qsa_gate_mask_cpu_matches_legacy_expression_and_zero_bias_oproj(tokens, q_heads, kv_heads):
    device = torch.device("cpu")
    attended, projected_qkv, request_ids = _make_inputs(tokens, q_heads, kv_heads, device)
    hidden = 2560 if q_heads == 16 else 2048
    w_o = torch.randn((hidden, q_heads * 256), dtype=torch.bfloat16, device=device)

    fused = qsa_gate_mask(attended, projected_qkv, request_ids, q_heads=q_heads)
    legacy_gated = _legacy_unfused_gate_mask(attended, projected_qkv, request_ids, q_heads=q_heads)
    torch.testing.assert_close(fused, legacy_gated, atol=1e-2, rtol=1e-2)

    inactive = request_ids < 0
    if bool(inactive.any()):
        assert torch.all(fused[inactive] == 0)

    gate = projected_qkv[:, : q_heads * 512].view(tokens, q_heads, 512)[..., 256:]
    legacy_out = torch.nn.functional.linear(
        attended.flatten(1) * torch.sigmoid(gate.reshape(tokens, q_heads * 256)),
        w_o,
    )
    legacy_out.masked_fill_(inactive[:, None], 0)
    fused_out = torch.nn.functional.linear(fused, w_o)
    if bool(inactive.any()):
        assert torch.all(fused_out[inactive] == 0)
    torch.testing.assert_close(fused_out, legacy_out, atol=0.25, rtol=2e-2)


def test_qsa_gate_mask_cpu_preserves_fp64_and_exhaustive_bf16_ulp():
    # FP64 native precision fallback (16777217 * 0.5 == 8388608.5 exactly).
    att64 = torch.full((1, 1, 256), 16777217.0, dtype=torch.float64)
    qkv64 = torch.zeros((1, 512), dtype=torch.float64)
    req = torch.zeros((1,), dtype=torch.int32)
    out64 = qsa_gate_mask(att64, qkv64, req, q_heads=1)
    assert torch.all(out64 == 8388608.5)

    # Exhaustive check across all 65,280 finite BF16 patterns on CPU.
    bits = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16)
    all_bf16 = bits.view(torch.bfloat16)
    finite_bf16 = all_bf16[torch.isfinite(all_bf16)]
    padded = torch.zeros((256 * 256,), dtype=torch.bfloat16)
    padded[: finite_bf16.numel()] = finite_bf16
    att = torch.ones((256, 1, 256), dtype=torch.bfloat16)
    qkv = torch.zeros((256, 512), dtype=torch.bfloat16)
    qkv[:, 256:] = padded.view(256, 256)
    req_all = torch.arange(256, dtype=torch.int32)
    ref = qsa_gate_mask(att, qkv, req_all, q_heads=1)
    legacy = _legacy_unfused_gate_mask(att, qkv, req_all, q_heads=1)
    assert torch.equal(ref.view(torch.uint16), legacy.view(torch.uint16))


def test_qsa_gate_mask_cpu_isolates_nan_and_inf_in_inactive_rows():
    device = torch.device("cpu")
    attended, projected_qkv, request_ids = _make_inputs(8, 16, 2, device, seed=11)
    attended[2].fill_(float("nan"))
    projected_qkv[2].fill_(float("inf"))
    attended[7].fill_(float("-inf"))
    projected_qkv[7].fill_(float("nan"))

    fused = qsa_gate_mask(attended, projected_qkv, request_ids, q_heads=16)
    assert torch.isfinite(fused).all()
    assert torch.all(fused[2] == 0)
    assert torch.all(fused[7] == 0)


def test_prepare_qkv_runtime_gate_is_interleaved_view(monkeypatch):
    def fake_qk_norm(projected_qkv, *args, **kwargs):
        tokens = projected_qkv.shape[0]
        return (
            torch.zeros((tokens, kwargs["q_heads"], 256), dtype=projected_qkv.dtype),
            torch.zeros((tokens, kwargs["kv_heads"], 256), dtype=projected_qkv.dtype),
        )

    monkeypatch.setattr(attention_mod, "qk_head_norm_mrope", fake_qk_norm)
    stub = PreparedAttention.__new__(PreparedAttention)
    stub.tokens = 8
    stub.q_heads = 16
    stub.kv_heads = 2
    stub._qk_norm_zero_centered = True
    stub.module = SimpleNamespace(
        q_norm=SimpleNamespace(weight=torch.ones((256,), dtype=torch.bfloat16), eps=1e-6),
        k_norm=SimpleNamespace(weight=torch.ones((256,), dtype=torch.bfloat16), eps=1e-6),
    )
    stub.rotary = SimpleNamespace(
        cos=torch.ones((16, 32), dtype=torch.float32),
        sin=torch.zeros((16, 32), dtype=torch.float32),
    )
    meta = SimpleNamespace(rope_positions=torch.zeros((8, 3), dtype=torch.int64))
    qkv = torch.randn((8, 16 * 512 + 4 * 256), dtype=torch.bfloat16)

    _, gate, _, _ = stub._prepare_qkv_runtime(qkv, meta)
    expected = qkv[:, : 16 * 512].view(8, 16, 512)[..., 256:]
    assert gate.data_ptr() == expected.data_ptr()
    assert gate.stride() == expected.stride()
    assert torch.equal(gate, expected)


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_qsa_gate_mask_fake_tensor_mode_tracing(device_name):
    with FakeTensorMode():
        dev = torch.device(device_name)
        attended = torch.empty((32, 16, 256), dtype=torch.bfloat16, device=dev)
        projected_qkv = torch.empty((32, 16 * 512 + 4 * 256), dtype=torch.bfloat16, device=dev)
        request_ids = torch.empty((32,), dtype=torch.int32, device=dev)

        out = qsa_gate_mask(attended, projected_qkv, request_ids, q_heads=16)
        assert out.shape == (32, 4096) and out.dtype == torch.bfloat16 and out.device == attended.device


def test_prepared_attention_project_output_runtime_routes_typed_projections(monkeypatch):
    calls: list[tuple[int, int]] = []

    def spy_qsa_gate_mask(attended, projected_qkv, request_ids, *, q_heads):
        calls.append((int(attended.shape[0]), q_heads))
        return torch.empty((attended.shape[0], q_heads * 256), dtype=attended.dtype, device=attended.device)

    def fake_proj_call(self, x):
        return torch.empty((x.shape[0], 2560), dtype=x.dtype, device=x.device)

    monkeypatch.setattr(attention_mod, "qsa_gate_mask", spy_qsa_gate_mask)
    monkeypatch.setattr(UnquantizedProjection, "__call__", fake_proj_call)
    monkeypatch.setattr(QuantizedProjection, "__call__", fake_proj_call)

    class _OffsetSubclass(UnquantizedProjection):
        def __init__(self):
            self.bias = None

        def __call__(self, x):
            return torch.ones((x.shape[0], 2560), dtype=x.dtype, device=x.device)

    class _UnknownProj:
        def __call__(self, x):
            return torch.empty((x.shape[0], 2560), dtype=x.dtype, device=x.device)

    def make_unquant(bias=None):
        obj = object.__new__(UnquantizedProjection)
        obj.bias = bias
        return obj

    def make_quant(weight, bias=None):
        obj = object.__new__(QuantizedProjection)
        obj.weight = weight
        obj.bias = bias
        return obj

    with FakeTensorMode():
        dev = torch.device("cuda")
        attended = torch.empty((8, 16, 256), dtype=torch.bfloat16, device=dev)
        qkv = torch.empty((8, 16 * 512 + 4 * 256), dtype=torch.bfloat16, device=dev)
        req_ids = torch.empty((8,), dtype=torch.int32, device=dev)
        meta = SimpleNamespace(request_ids=req_ids)

        stub = PreparedAttention.__new__(PreparedAttention)
        stub.tokens = 8
        stub.q_heads = 16

        # 1) Exact UnquantizedProjection(bias=None) -> fused.
        stub.projections = {"o_proj": make_unquant(bias=None)}
        stub._project_output_runtime(attended, qkv, meta)
        assert calls == [(8, 16)]

        # 2) Exact QuantizedProjection(MXFP8LinearWeight, bias=None) -> fused.
        mx_weight = MXFP8LinearWeight.__new__(MXFP8LinearWeight)
        stub.projections = {"o_proj": make_quant(mx_weight, bias=None)}
        stub._project_output_runtime(attended, qkv, meta)
        assert calls == [(8, 16), (8, 16)]

        # 3) Subclass overriding __call__ -> rejected (fail-closed fallback).
        stub.projections = {"o_proj": _OffsetSubclass()}
        stub._project_output_runtime(attended, qkv, meta)
        assert len(calls) == 2

        # 4) Biased UnquantizedProjection / QuantizedProjection -> fallback.
        bias = torch.empty((2560,), dtype=torch.bfloat16, device=dev)
        stub.projections = {"o_proj": make_unquant(bias=bias)}
        stub._project_output_runtime(attended, qkv, meta)
        stub.projections = {"o_proj": make_quant(mx_weight, bias=bias)}
        stub._project_output_runtime(attended, qkv, meta)
        assert len(calls) == 2

        # 5) Non-MXFP8 QuantizedProjection & unknown projection -> fallback.
        stub.projections = {"o_proj": make_quant(object(), bias=None)}
        stub._project_output_runtime(attended, qkv, meta)
        stub.projections = {"o_proj": _UnknownProj()}
        stub._project_output_runtime(attended, qkv, meta)
        assert len(calls) == 2

        # 6) Layout / dtype / device mismatches -> clean fallback without raising.
        stub.projections = {"o_proj": make_unquant(bias=None)}
        stub._project_output_runtime(attended.flatten(1), qkv, meta)
        stub._project_output_runtime(
            torch.empty((8, 16, 256), dtype=torch.float16, device=dev),
            torch.empty((8, 16 * 512 + 4 * 256), dtype=torch.float16, device=dev),
            meta,
        )
        stub._project_output_runtime(
            torch.empty((8, 16, 256), dtype=torch.bfloat16, device=torch.device("cpu")),
            torch.empty((8, 16 * 512 + 4 * 256), dtype=torch.bfloat16, device=torch.device("cpu")),
            SimpleNamespace(request_ids=torch.empty((8,), dtype=torch.int32, device=torch.device("cpu"))),
        )
        stub._project_output_runtime(attended, qkv, SimpleNamespace(request_ids=torch.empty((8,), dtype=torch.int16, device=dev)))
        stub._project_output_runtime(attended, qkv, SimpleNamespace(request_ids=torch.empty((16,), dtype=torch.int32, device=dev)[::2]))
        assert len(calls) == 2

    # Real tensor verification that an offset subclass still gets masked to zero on inactive rows.
    stub_real = PreparedAttention.__new__(PreparedAttention)
    stub_real.tokens = 4
    stub_real.q_heads = 2
    stub_real.projections = {"o_proj": _OffsetSubclass()}
    att_r = torch.randn((4, 2, 256), dtype=torch.bfloat16)
    qkv_r = torch.randn((4, 2 * 512), dtype=torch.bfloat16)
    req_r = torch.tensor([0, -1, 1, -1], dtype=torch.int32)
    out_r = stub_real._project_output_runtime(att_r, qkv_r, SimpleNamespace(request_ids=req_r))
    assert torch.all(out_r[req_r < 0] == 0)
    assert torch.all(out_r[req_r >= 0] == 1)


def test_qsa_gate_mask_launch_device_context(monkeypatch):
    active_device_stack: list[torch.device] = []
    launches: list[tuple[str, torch.device | None]] = []

    class _RecordingCudaDevice:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            active_device_stack.append(self.d)

        def __exit__(self, exc_type, exc, tb):
            active_device_stack.pop()
            return False

    def _forbid_cuda_device(_d):
        raise AssertionError("torch.cuda.device must not be entered during FakeTensor tracing")

    def fake_wrap_triton(kernel):
        class _GridProxy:
            def __getitem__(self, _grid):
                def _launch(*_args, **_kwargs):
                    launches.append(
                        (kernel.__name__, active_device_stack[-1] if active_device_stack else None)
                    )

                return _launch

        return _GridProxy()

    monkeypatch.setattr(torch.library, "wrap_triton", fake_wrap_triton)

    # 1) Active FakeTensorMode on cuda:1 must NOT enter torch.cuda.device.
    monkeypatch.setattr(torch.cuda, "device", _forbid_cuda_device)
    dev = torch.device("cuda:1")
    with FakeTensorMode() as active_mode:
        att = torch.empty((4, 8, 256), dtype=torch.bfloat16, device=dev)
        qkv = torch.empty((4, 8 * 512 + 2 * 256), dtype=torch.bfloat16, device=dev)
        req = torch.empty((4,), dtype=torch.int32, device=dev)
        out_active = qsa_gate_mask(att, qkv, req, q_heads=8)
        assert isinstance(out_active, FakeTensor)
        assert out_active.fake_mode is active_mode
        assert out_active.device == dev
    assert launches == [("_qsa_gate_mask_bf16_kernel", None)]

    # 2) Escaped FakeTensors on cuda:1 must keep their FakeTensorMode without touching CUDA.
    launches.clear()
    escaped_mode = FakeTensorMode()
    with escaped_mode:
        att_esc = torch.empty((4, 8, 256), dtype=torch.bfloat16, device=dev)
        qkv_esc = torch.empty((4, 8 * 512 + 2 * 256), dtype=torch.bfloat16, device=dev)
        req_esc = torch.empty((4,), dtype=torch.int32, device=dev)
    out_esc = qsa_gate_mask(att_esc, qkv_esc, req_esc, q_heads=8)
    assert isinstance(out_esc, FakeTensor)
    assert out_esc.fake_mode is escaped_mode
    assert out_esc.device == dev
    assert launches == [("_qsa_gate_mask_bf16_kernel", None)]

    # 2b) Escaped FakeTensors wrapped in Python FunctionalTensor or C++ FunctionalTensorWrapper
    # must also bypass torch.cuda.device on cuda:1.
    launches.clear()
    with FunctionalTensorMode():
        att_py_func = FunctionalTensor.to_functional(att_esc)
        qkv_py_func = FunctionalTensor.to_functional(qkv_esc)
        req_py_func = FunctionalTensor.to_functional(req_esc)
        out_py_func = qsa_gate_mask(att_py_func, qkv_py_func, req_py_func, q_heads=8)
        assert out_py_func.device == dev
    assert launches == [("_qsa_gate_mask_bf16_kernel", None)]

    launches.clear()
    att_cpp_func = torch._to_functional_tensor(att_esc)
    qkv_cpp_func = torch._to_functional_tensor(qkv_esc)
    req_cpp_func = torch._to_functional_tensor(req_esc)
    out_cpp_func = qsa_gate_mask(att_cpp_func, qkv_cpp_func, req_cpp_func, q_heads=8)
    assert out_cpp_func.device == dev
    assert launches == [("_qsa_gate_mask_bf16_kernel", None)]

    # 3) Dynamo compiling respects CUDA availability and device_count() bounds, entering
    # and exiting torch.cuda.device cleanly only for in-range CUDA ordinals.
    monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", lambda: True)
    launches.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    qsa_gate_mask(att_esc, qkv_esc, req_esc, q_heads=8)
    assert launches == [("_qsa_gate_mask_bf16_kernel", None)]

    launches.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    qsa_gate_mask(att_esc, qkv_esc, req_esc, q_heads=8)
    assert launches == [("_qsa_gate_mask_bf16_kernel", None)]

    launches.clear()
    monkeypatch.setattr(torch.cuda, "device", _RecordingCudaDevice)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    qsa_gate_mask(att_esc, qkv_esc, req_esc, q_heads=8)
    assert launches == [("_qsa_gate_mask_bf16_kernel", dev)]
    assert not active_device_stack

    # 4) Non-fake launch skips non-CUDA devices and enters/exits torch.cuda.device cleanly for CUDA.
    monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", lambda: False)
    att_real = torch.empty((4, 8, 256), dtype=torch.bfloat16)
    qkv_real = torch.empty((4, 8 * 512 + 2 * 256), dtype=torch.bfloat16)
    req_real = torch.empty((4,), dtype=torch.int32)
    with qsa_gate_mod._launch_device_context(torch.device("cpu"), att_real, qkv_real, req_real):
        assert not active_device_stack
    with qsa_gate_mod._launch_device_context(dev, att_real, qkv_real, req_real):
        assert active_device_stack == [dev]
    assert not active_device_stack


def test_qsa_gate_mask_rejects_invalid_inputs():
    attended = torch.zeros((4, 8, 256), dtype=torch.bfloat16)
    projected_qkv = torch.zeros((4, 8 * 512 + 512), dtype=torch.bfloat16)
    request_ids = torch.zeros((4,), dtype=torch.int32)
    with pytest.raises(TypeError, match="torch.Tensor"):
        qsa_gate_mask(None, projected_qkv, request_ids, q_heads=8)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="torch.Tensor"):
        qsa_gate_mask(attended, "not_a_tensor", request_ids, q_heads=8)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="torch.Tensor"):
        qsa_gate_mask(attended, projected_qkv, [0, 1, 2, 3], q_heads=8)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="q_heads must be a positive int"):
        qsa_gate_mask(attended, projected_qkv, request_ids, q_heads=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="head_dim must be a positive int"):
        qsa_gate_mask(attended, projected_qkv, request_ids, q_heads=8, head_dim=0)
    with pytest.raises(ValueError, match="attended must have shape"):
        qsa_gate_mask(attended, projected_qkv, request_ids, q_heads=16)
    with pytest.raises(ValueError, match="projected_qkv must have shape"):
        qsa_gate_mask(attended, projected_qkv[:, :1024], request_ids, q_heads=8)
    with pytest.raises(ValueError, match="request_ids must have shape"):
        qsa_gate_mask(attended, projected_qkv, torch.zeros((3,), dtype=torch.int32), q_heads=8)
    with pytest.raises(ValueError, match="floating-point dtype"):
        qsa_gate_mask(
            torch.zeros((4, 8, 256), dtype=torch.int32),
            torch.zeros((4, 8 * 512), dtype=torch.int32),
            request_ids,
            q_heads=8,
        )
    with pytest.raises(ValueError, match="must match projected_qkv dtype"):
        qsa_gate_mask(
            attended,
            projected_qkv.to(torch.float32),
            request_ids,
            q_heads=8,
        )
    with pytest.raises(ValueError, match="request_ids must be int32 or int64"):
        qsa_gate_mask(attended, projected_qkv, request_ids.to(torch.int16), q_heads=8)
    with pytest.raises(ValueError, match="must be contiguous"):
        qsa_gate_mask(
            torch.zeros((4, 8, 512), dtype=torch.bfloat16)[..., ::2],
            projected_qkv,
            request_ids,
            q_heads=8,
        )
    with pytest.raises(ValueError, match="must be contiguous"):
        qsa_gate_mask(
            attended,
            torch.zeros((4, (8 * 512) * 2), dtype=torch.bfloat16)[:, ::2],
            request_ids,
            q_heads=8,
        )
    with pytest.raises(ValueError, match="must be contiguous"):
        qsa_gate_mask(attended, projected_qkv, torch.zeros((8,), dtype=torch.int32)[::2], q_heads=8)


def test_qsa_gate_mask_rejects_layout_neg_alignment_fake_mode_and_grid_overflow():
    attended = torch.zeros((4, 2, 256), dtype=torch.bfloat16)
    projected_qkv = torch.zeros((4, 2 * 512), dtype=torch.bfloat16)
    request_ids = torch.zeros((4,), dtype=torch.int32)

    # Sparse COO and nested tensors must be rejected.
    sparse_att = attended.to_sparse()
    with pytest.raises(ValueError, match="strided non-nested"):
        qsa_gate_mask(sparse_att, projected_qkv, request_ids, q_heads=2)
    nested_att = torch.nested.nested_tensor([torch.zeros((2, 256), dtype=torch.bfloat16)])
    with pytest.raises(ValueError, match="strided non-nested"):
        qsa_gate_mask(nested_att, projected_qkv, request_ids, q_heads=2)

    # Lazy-negated views must be rejected (Triton ignores the PyTorch neg view bit).
    with pytest.raises(ValueError, match="lazy negated or conjugated"):
        qsa_gate_mask(torch._neg_view(attended), projected_qkv, request_ids, q_heads=2)
    with pytest.raises(ValueError, match="lazy negated or conjugated"):
        qsa_gate_mask(attended, torch._neg_view(projected_qkv), request_ids, q_heads=2)

    # Misaligned concrete pointers must be rejected.
    raw_att = bytearray(4 * 2 * 256 * 2 + 4)
    misaligned_att = torch.frombuffer(raw_att, dtype=torch.bfloat16, count=4 * 2 * 256, offset=1).view(4, 2, 256)
    with pytest.raises(ValueError, match="naturally aligned"):
        qsa_gate_mask(misaligned_att, projected_qkv, request_ids, q_heads=2)
    raw_req = bytearray(4 * 4 + 4)
    misaligned_req = torch.frombuffer(raw_req, dtype=torch.int32, count=4, offset=2)
    with pytest.raises(ValueError, match="naturally aligned"):
        qsa_gate_mask(attended, projected_qkv, misaligned_req, q_heads=2)

    # Heterogeneous FakeTensorMode combinations must be rejected.
    fm1 = FakeTensorMode()
    fm2 = FakeTensorMode()
    with fm1:
        f1_att = torch.empty((4, 2, 256), dtype=torch.bfloat16)
        f1_qkv = torch.empty((4, 2 * 512), dtype=torch.bfloat16)
    with fm2:
        f2_req = torch.empty((4,), dtype=torch.int32)
    with pytest.raises(ValueError, match="share one real or FakeTensorMode"):
        qsa_gate_mask(f1_att, projected_qkv, request_ids, q_heads=2)
    with pytest.raises(ValueError, match="share one real or FakeTensorMode"):
        qsa_gate_mask(f1_att, f1_qkv, f2_req, q_heads=2)

    # Grid overflow tokens * q_heads > 2**31 - 1 on CUDA path must be rejected.
    with FakeTensorMode():
        big_tokens = (2**31 // 16) + 1
        big_att = torch.empty((big_tokens, 16, 256), dtype=torch.bfloat16, device="cuda")
        big_qkv = torch.empty((big_tokens, 16 * 512), dtype=torch.bfloat16, device="cuda")
        big_req = torch.empty((big_tokens,), dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match="grid size tokens \\* q_heads must fit int32"):
            qsa_gate_mask(big_att, big_qkv, big_req, q_heads=16)


def test_qsa_gate_mask_cpu_zero_tokens_strided_meta_and_autocast_isolation(monkeypatch):
    # Zero tokens on CPU (BF16/FP32/FP64) and escaped CUDA FakeTensor without touching CUDA.
    for dtype in (torch.bfloat16, torch.float32, torch.float64):
        out0 = qsa_gate_mask(
            torch.empty((0, 4, 256), dtype=dtype),
            torch.empty((0, 4 * 512), dtype=dtype),
            torch.empty((0,), dtype=torch.int32),
            q_heads=4,
        )
        assert out0.shape == (0, 1024) and out0.dtype == dtype

    def _forbid_cuda_device(_d):
        raise AssertionError("zero-token path must not enter torch.cuda.device")

    monkeypatch.setattr(torch.cuda, "device", _forbid_cuda_device)
    fm = FakeTensorMode()
    with fm:
        att0 = torch.empty((0, 8, 256), dtype=torch.bfloat16, device="cuda:1")
        qkv0 = torch.empty((0, 8 * 512), dtype=torch.bfloat16, device="cuda:1")
        req0 = torch.empty((0,), dtype=torch.int32, device="cuda:1")
    out0_fake = qsa_gate_mask(att0, qkv0, req0, q_heads=8)
    assert isinstance(out0_fake, FakeTensor)
    assert out0_fake.fake_mode is fm
    assert out0_fake.shape == (0, 2048) and out0_fake.device == torch.device("cuda:1")

    # Meta tensors pass cleanly through the reference path.
    meta_out = qsa_gate_mask(
        torch.empty((6, 4, 256), dtype=torch.bfloat16, device="meta"),
        torch.empty((6, 4 * 512 + 512), dtype=torch.bfloat16, device="meta"),
        torch.empty((6,), dtype=torch.int32, device="meta"),
        q_heads=4,
    )
    assert meta_out.is_meta and meta_out.shape == (6, 1024)

    # Padded outer strides on attended (stride(0) and stride(1)) and projected_qkv match contiguous.
    att_c, qkv_c, req_c = _make_inputs(6, 4, 1, torch.device("cpu"), seed=23)
    padded_att = torch.full((6, 6, 320), float("nan"), dtype=torch.bfloat16)
    padded_att[:, :4, :256].copy_(att_c)
    strided_att = padded_att[:, :4, :256]
    padded_qkv = torch.full((6, qkv_c.shape[1] + 96), float("nan"), dtype=torch.bfloat16)
    padded_qkv[:, : qkv_c.shape[1]].copy_(qkv_c)
    strided_qkv = padded_qkv[:, : qkv_c.shape[1]]
    assert strided_att.stride() == (6 * 320, 320, 1)
    assert torch.equal(
        qsa_gate_mask(strided_att, strided_qkv, req_c, q_heads=4),
        qsa_gate_mask(att_c, qkv_c, req_c, q_heads=4),
    )

    # Autocast isolation: FP32 inputs inside CPU BF16 autocast remain bit-exact FP32.
    att32 = att_c.float()
    qkv32 = qkv_c.float()
    eager_fp32 = qsa_gate_mask(att32, qkv32, req_c, q_heads=4)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        autocast_fp32 = qsa_gate_mask(att32, qkv32, req_c, q_heads=4)
    assert autocast_fp32.dtype == torch.float32
    assert torch.equal(autocast_fp32, eager_fp32)


def test_qsa_gate_mask_cpu_make_fx_and_compile_dynamic_single_frame():
    def _fn(a, q, r):
        return qsa_gate_mask(a, q, r, q_heads=4)

    a1, q1, r1 = _make_inputs(8, 4, 1, torch.device("cpu"), seed=51)
    a2, q2, r2 = _make_inputs(12, 4, 1, torch.device("cpu"), seed=52)

    gm_fake = make_fx(_fn, tracing_mode="fake")(a1, q1, r1)
    gm_sym = make_fx(_fn, tracing_mode="symbolic")(a1, q1, r1)
    assert torch.equal(gm_fake(a1, q1, r1), _fn(a1, q1, r1))
    assert torch.equal(gm_sym(a2, q2, r2), _fn(a2, q2, r2))

    cnt = CompileCounter()
    compiled = torch.compile(_fn, backend=cnt, fullgraph=True, dynamic=True)
    out1 = compiled(a1, q1, r1)
    out2 = compiled(a2, q2, r2)
    assert cnt.frame_count == 1
    assert torch.equal(out1, _fn(a1, q1, r1))
    assert torch.equal(out2, _fn(a2, q2, r2))

    # Unbacked SymInts (shared and independent u0/u1/u2) whose range includes 0 must trace
    # without GuardOnDataDependentSymNode on both Triton (CUDA) and reference (CPU) paths.
    for dev in ("cuda", "cpu"):
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            u0 = shape_env.create_unbacked_symint()
            u1 = shape_env.create_unbacked_symint()
            u2 = shape_env.create_unbacked_symint()
            torch._check(u0 >= 0)
            torch._check(u0 <= 1024)
            torch._check(u1 >= 0)
            torch._check(u1 <= 1024)
            torch._check(u2 >= 0)
            torch._check(u2 <= 1024)
            att_u = torch.empty((u0, 8, 256), dtype=torch.bfloat16, device=dev)
            qkv_u = torch.empty((u1, 8 * 512), dtype=torch.bfloat16, device=dev)
            req_u = torch.empty((u2,), dtype=torch.int32, device=dev)
            out_u = qsa_gate_mask(att_u, qkv_u, req_u, q_heads=8)
            assert out_u.shape == (u0, 2048) and out_u.dtype == torch.bfloat16 and out_u.device == att_u.device


def _extract_triton_num_warps(gm) -> list[int]:
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

    warps = []
    for node in gm.graph.nodes:
        if node.target is torch.ops.higher_order.triton_kernel_wrapper_mutation:
            kernel = kernel_side_table.get_kernel(node.kwargs["kernel_idx"])
            if hasattr(kernel, "configs") and kernel.configs:
                warps.append(kernel.configs[0].num_warps)
            else:
                const_args = kernel_side_table.get_constant_args(node.kwargs["constant_args_idx"])
                warps.append(const_args.get("num_warps", node.kwargs["kwargs"].get("num_warps")))
    return warps


def test_qsa_gate_mask_compiled_num_warps_grid_overflow_and_single_validation(monkeypatch):
    from hyperflare_recipes.components import qsa_output_gate as qog

    # 1. Statically known tokens >= 512 preserves num_warps == 2 while static < 512
    # and unconstrained dynamic SymInt both use num_warps == 4 without specializing.
    def _triton_fn(a, q, r):
        return qsa_gate_mask(a, q, r, q_heads=8)

    with FakeTensorMode():
        a512 = torch.empty((512, 8, 256), dtype=torch.bfloat16, device="cuda")
        q512 = torch.empty((512, 8 * 512), dtype=torch.bfloat16, device="cuda")
        r512 = torch.empty((512,), dtype=torch.int32, device="cuda")
        gm_static_512 = make_fx(_triton_fn, tracing_mode="fake")(a512, q512, r512)
        assert _extract_triton_num_warps(gm_static_512) == [2]

        a256 = torch.empty((256, 8, 256), dtype=torch.bfloat16, device="cuda")
        q256 = torch.empty((256, 8 * 512), dtype=torch.bfloat16, device="cuda")
        r256 = torch.empty((256,), dtype=torch.int32, device="cuda")
        gm_static_256 = make_fx(_triton_fn, tracing_mode="fake")(a256, q256, r256)
        assert _extract_triton_num_warps(gm_static_256) == [4]

    sym_env = ShapeEnv()
    with FakeTensorMode(shape_env=sym_env):
        u_tok = sym_env.create_unbacked_symint()
        torch._check(u_tok >= 0)
        torch._check(u_tok <= 1024)
        a_sym = torch.empty((u_tok, 8, 256), dtype=torch.bfloat16, device="cuda")
        q_sym = torch.empty((u_tok, 8 * 512), dtype=torch.bfloat16, device="cuda")
        r_sym = torch.empty((u_tok,), dtype=torch.int32, device="cuda")
        gm_dyn = make_fx(_triton_fn, tracing_mode="fake")(a_sym, q_sym, r_sym)
        assert _extract_triton_num_warps(gm_dyn) == [4]

    # 2. Statically known grid overflow under compilation raises ValueError (not RuntimeError).
    def _overflow_fn(a, q, r):
        return qsa_gate_mask(a, q, r, q_heads=4)

    with FakeTensorMode():
        a_big = torch.empty((2**30, 4, 256), dtype=torch.bfloat16, device="cuda")
        q_big = torch.empty((2**30, 4 * 512), dtype=torch.bfloat16, device="cuda")
        r_big = torch.empty((2**30,), dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match="int32"):
            make_fx(_overflow_fn, tracing_mode="fake")(a_big, q_big, r_big)
        with pytest.raises(ValueError, match="int32"):
            torch.compile(_overflow_fn, backend="eager", fullgraph=False, dynamic=False)(a_big, q_big, r_big)

    # 3. Both reference fallback and public qsa_gate_mask_reference validate inputs exactly once.
    validate_calls = 0
    orig_validate = qog._validate_inputs

    def _counted_validate(*args, **kwargs):
        nonlocal validate_calls
        validate_calls += 1
        return orig_validate(*args, **kwargs)

    a_cpu, q_cpu, r_cpu = _make_inputs(4, 4, 1, torch.device("cpu"), seed=53)
    with monkeypatch.context() as mp:
        mp.setattr(qog, "_validate_inputs", _counted_validate)
        qsa_gate_mask(a_cpu, q_cpu, r_cpu, q_heads=4)
        assert validate_calls == 1
        validate_calls = 0
        qsa_gate_mask_reference(a_cpu, q_cpu, r_cpu, q_heads=4)
        assert validate_calls == 1

    # 4. Mixed real + fake operands and conflicting FakeTensorModes (both across
    # operands and inside a traceable wrapper subclass) under an active
    # FakeTensorMode all raise ValueError (never masked or turned into AssertionError).
    class _DualLeafWrapper(torch.Tensor):
        @staticmethod
        def __new__(cls, primary: torch.Tensor, aux: torch.Tensor):
            return torch.Tensor._make_wrapper_subclass(
                cls,
                primary.shape,
                strides=primary.stride(),
                dtype=primary.dtype,
                device=primary.device,
                layout=primary.layout,
            )

        def __init__(self, primary: torch.Tensor, aux: torch.Tensor):
            self._primary = primary
            self._aux = aux

        def __tensor_flatten__(self):
            return ["_primary", "_aux"], None

        @classmethod
        def __tensor_unflatten__(cls, inner_tensors, meta, outer_size, outer_stride):
            return cls(inner_tensors["_primary"], inner_tensors["_aux"])

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            return NotImplemented

    m1, m2 = FakeTensorMode(), FakeTensorMode()
    with m1:
        a_m1 = torch.empty((4, 4, 256), dtype=torch.bfloat16, device="cpu")
    with m2:
        a_m2 = torch.empty((4, 4, 256), dtype=torch.bfloat16, device="cpu")
        q_m2 = torch.empty((4, 4 * 512), dtype=torch.bfloat16, device="cpu")
        r_m2 = torch.empty((4,), dtype=torch.int32, device="cpu")
        with pytest.raises(ValueError, match="FakeTensorMode"):
            qsa_gate_mask(a_m2, q_cpu, r_cpu, q_heads=4)
        with pytest.raises(ValueError, match="FakeTensorMode"):
            qsa_gate_mask(a_m1, q_m2, r_m2, q_heads=4)
        with pytest.raises(ValueError, match="FakeTensorMode"):
            qsa_gate_mask(_DualLeafWrapper(a_m1, a_m2), q_m2, r_m2, q_heads=4)
        with pytest.raises(ValueError, match="FakeTensorMode"):
            qsa_gate_mask(_DualLeafWrapper(a_m2, a_m1), q_m2, r_m2, q_heads=4)
        with pytest.raises(ValueError, match="FakeTensorMode"):
            qsa_gate_mask(_DualLeafWrapper(a_cpu, a_m2), q_m2, r_m2, q_heads=4)

    # 5. torch.compile(fullgraph=True) over CUDA FakeTensors succeeds without entering
    # torch.cuda.device when CUDA is unavailable (cuda:0 and cuda:1) or when the ordinal
    # exceeds torch.cuda.device_count() (cuda:1 on a 1-GPU host).
    import torch.utils._triton as _triton_utils

    def _forbid_cuda_device(dev):
        raise AssertionError(f"torch.cuda.device({dev}) must not be entered")

    compiled_warps: list[int] = []

    def _capture_warps(gm, example_inputs):
        compiled_warps.extend(_extract_triton_num_warps(gm))
        return gm

    with monkeypatch.context() as mp:
        if not _triton_utils.has_triton():
            mp.setattr(_triton_utils, "has_triton", lambda: True)
        mp.setattr(torch.cuda, "device", _forbid_cuda_device)
        mp.setattr(torch.cuda, "is_available", lambda: False)
        with FakeTensorMode():
            a512_c0 = torch.empty((512, 8, 256), dtype=torch.bfloat16, device="cuda:0")
            q512_c0 = torch.empty((512, 8 * 512), dtype=torch.bfloat16, device="cuda:0")
            r512_c0 = torch.empty((512,), dtype=torch.int32, device="cuda:0")
            torch.compile(_triton_fn, backend=_capture_warps, fullgraph=True, dynamic=False)(
                a512_c0, q512_c0, r512_c0
            )
            torch.compile(_triton_fn, backend=_capture_warps, fullgraph=True, dynamic=True)(
                a512_c0, q512_c0, r512_c0
            )
            a4_c1 = torch.empty((4, 8, 256), dtype=torch.bfloat16, device="cuda:1")
            q4_c1 = torch.empty((4, 8 * 512), dtype=torch.bfloat16, device="cuda:1")
            r4_c1 = torch.empty((4,), dtype=torch.int32, device="cuda:1")
            torch.compile(_triton_fn, backend=_capture_warps, fullgraph=True, dynamic=False)(
                a4_c1, q4_c1, r4_c1
            )
    assert compiled_warps == [2, 4, 4]

    compiled_warps.clear()
    torch._dynamo.reset()

    def _triton_fn_c1(a, q, r):
        return qsa_gate_mask(a, q, r, q_heads=8)

    with monkeypatch.context() as mp:
        if not _triton_utils.has_triton():
            mp.setattr(_triton_utils, "has_triton", lambda: True)
        mp.setattr(torch.cuda, "device", _forbid_cuda_device)
        if not torch.cuda.is_available():
            mp.setattr(qog, "_cuda_is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 1)
        with FakeTensorMode():
            a4_c1 = torch.empty((4, 8, 256), dtype=torch.bfloat16, device="cuda:1")
            q4_c1 = torch.empty((4, 8 * 512), dtype=torch.bfloat16, device="cuda:1")
            r4_c1 = torch.empty((4,), dtype=torch.int32, device="cuda:1")
            torch.compile(_triton_fn_c1, backend=_capture_warps, fullgraph=True, dynamic=False)(
                a4_c1, q4_c1, r4_c1
            )
    assert compiled_warps == [4]
    torch._dynamo.reset()


@pytest.mark.skipif(not _CUDA_ENABLED, reason="CUDA tests disabled")
@pytest.mark.parametrize(
    "tokens,q_heads,kv_heads,req_dtype",
    [
        (1, 16, 2, torch.int32),
        (8, 16, 2, torch.int64),
        (32, 16, 2, torch.int32),
        (64, 8, 1, torch.int32),
        (256, 16, 2, torch.int32),
        (512, 8, 1, torch.int32),
    ],
)
def test_qsa_gate_mask_cuda_parity_and_graph_replay(tokens, q_heads, kv_heads, req_dtype):
    device = torch.device("cuda")
    attended, projected_qkv, request_ids = _make_inputs(tokens, q_heads, kv_heads, device, seed=17)
    request_ids = request_ids.to(req_dtype)
    # Exercise non-contiguous row stride on projected_qkv as well.
    padded_qkv = torch.empty((tokens, projected_qkv.shape[1] + 64), dtype=torch.bfloat16, device=device)
    padded_qkv[:, : projected_qkv.shape[1]].copy_(projected_qkv)
    strided_qkv = padded_qkv[:, : projected_qkv.shape[1]]

    clean_att = attended.clone()
    clean_qkv = strided_qkv.clone()
    if tokens >= 6:
        attended[2].fill_(float("nan"))
        strided_qkv[2].fill_(float("inf"))

    fused = qsa_gate_mask(attended, strided_qkv, request_ids, q_heads=q_heads)
    expected = _legacy_unfused_gate_mask(clean_att, clean_qkv, request_ids, q_heads=q_heads)
    torch.testing.assert_close(fused, expected, atol=1e-2, rtol=1e-2)
    assert torch.isfinite(fused).all()
    if bool((request_ids < 0).any()):
        assert torch.all(fused[request_ids < 0] == 0)

    # Verify CUDA graph capture and replay across BOTH active-input mutation and all-inactive zeroing.
    out_buf = torch.empty_like(fused)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        out_buf.copy_(qsa_gate_mask(attended, strided_qkv, request_ids, q_heads=q_heads))
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out_buf.copy_(qsa_gate_mask(attended, strided_qkv, request_ids, q_heads=q_heads))
    torch.cuda.synchronize()

    # 1) Mutate active inputs & mark all rows active, replay, verify updated outputs.
    new_att, new_qkv, _ = _make_inputs(tokens, q_heads, kv_heads, device, seed=41)
    attended.copy_(new_att)
    strided_qkv.copy_(new_qkv)
    request_ids.copy_(torch.arange(tokens, dtype=req_dtype, device=device))
    graph.replay()
    torch.cuda.synchronize()
    expected_active = _legacy_unfused_gate_mask(new_att, new_qkv, request_ids, q_heads=q_heads)
    torch.testing.assert_close(out_buf, expected_active, atol=1e-2, rtol=1e-2)

    # 2) Mark all rows inactive and verify replay emits exact zeros.
    request_ids.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(out_buf == 0)


@pytest.mark.skipif(not _CUDA_ENABLED, reason="CUDA tests disabled")
def test_qsa_gate_mask_cuda_exhaustive_bf16_ulp():
    device = torch.device("cuda")
    bits = torch.arange(0, 65536, dtype=torch.int32, device=device).to(torch.int16)
    all_bf16 = bits.view(torch.bfloat16)
    finite = all_bf16[torch.isfinite(all_bf16)]
    padded = torch.zeros((256 * 256,), dtype=torch.bfloat16, device=device)
    padded[: finite.numel()] = finite
    att = torch.ones((256, 1, 256), dtype=torch.bfloat16, device=device)
    qkv = torch.zeros((256, 512), dtype=torch.bfloat16, device=device)
    qkv[:, 256:] = padded.view(256, 256)
    req = torch.arange(256, dtype=torch.int32, device=device)

    fused = qsa_gate_mask(att, qkv, req, q_heads=1).flatten()[: finite.numel()]
    legacy = _legacy_unfused_gate_mask(att, qkv, req, q_heads=1).flatten()[: finite.numel()]
    diff = (fused.view(torch.uint16).to(torch.int32) - legacy.view(torch.uint16).to(torch.int32)).abs()
    assert diff.max().item() <= 1


@pytest.mark.skipif(not _CUDA_ENABLED, reason="CUDA tests disabled")
@pytest.mark.parametrize("tokens,q_heads,hidden", [(8, 16, 2560), (32, 8, 2048)])
def test_prepared_attention_project_output_runtime_cuda_real_oproj(monkeypatch, tokens, q_heads, hidden):
    from b12x.gemm import blockscaled
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward

    device = torch.device("cuda:0")
    attended, projected_qkv, request_ids = _make_inputs(tokens, q_heads, 2, device, seed=29)
    clean_att = attended.clone()
    clean_qkv = projected_qkv.clone()
    attended[2].fill_(float("nan"))
    projected_qkv[2].fill_(float("inf"))
    meta = SimpleNamespace(request_ids=request_ids)
    k = q_heads * 256
    gen = torch.Generator(device=device).manual_seed(31)
    raw_w = (torch.randn((hidden, k), dtype=torch.bfloat16, device=device, generator=gen) * 0.02).contiguous()
    q_mx = quantize_mxfp8_rows_torch(raw_w)
    mx_w = blockscaled.pack_weight(
        q_mx.values.contiguous(),
        q_mx.scale_rows.view(torch.uint8).reshape(hidden, -1).contiguous(),
        recipe="mxfp8",
    )

    real_qsa_gate_mask = attention_mod.qsa_gate_mask
    fused_calls = 0

    def counting_qsa_gate_mask(*args, **kwargs):
        nonlocal fused_calls
        fused_calls += 1
        return real_qsa_gate_mask(*args, **kwargs)

    monkeypatch.setattr(attention_mod, "qsa_gate_mask", counting_qsa_gate_mask)

    for label, weight in (("bf16", raw_w), ("mxfp8", mx_w)):
        src_buf = torch.zeros((tokens, k), dtype=torch.bfloat16, device=device)
        out_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        with PreparationSession(device=device, autotune=False, compile_workers=2) as session:
            proj = (
                UnquantizedProjection(src_buf, weight, out_buf, session=session, name=f"o_proj.{label}")
                if isinstance(weight, torch.Tensor)
                else QuantizedProjection(
                    src_buf, weight, out_buf, session=session, name=f"o_proj.{label}", activation_mode="auto"
                )
            )
            proj.functional(session=session)
            stub = PreparedAttention.__new__(PreparedAttention)
            stub.tokens = tokens
            stub.q_heads = q_heads
            stub.projections = {"o_proj": proj}

            # Verify eager dispatch explicitly invokes qsa_gate_mask.
            fused_calls = 0
            eager_out = stub._project_output_runtime(attended, projected_qkv, meta).clone()
            assert fused_calls == 1, f"{label}: expected fused qsa_gate_mask dispatch in eager mode"

            # Verify compile_forward traces through qsa_gate_mask and executes cleanly.
            fused_calls = 0
            compiled = compile_forward(
                lambda: out_buf.copy_(stub._project_output_runtime(attended, projected_qkv, meta))
            )
            assert fused_calls >= 1, f"{label}: expected fused qsa_gate_mask dispatch during compile_forward"
            compiled()
            fused_out = out_buf.clone()

            # Unmasked literal legacy oracle (mask applied ONLY after proj, matching original program).
            clean_gate = clean_qkv[:, : q_heads * 512].view(tokens, q_heads, 512)[..., 256:]
            legacy_gated = clean_att.flatten(1) * torch.sigmoid(clean_gate.reshape(tokens, k))
            legacy_out = proj(legacy_gated).clone()
            legacy_out.masked_fill_((request_ids < 0)[:, None], 0)

            inactive = request_ids < 0
            assert torch.isfinite(eager_out).all()
            assert torch.isfinite(fused_out).all()
            assert torch.all(eager_out[inactive] == 0)
            assert torch.all(fused_out[inactive] == 0)
            torch.testing.assert_close(eager_out, legacy_out, atol=5e-2, rtol=2e-2)
            torch.testing.assert_close(fused_out, legacy_out, atol=5e-2, rtol=2e-2)


@pytest.mark.parametrize("stride_type", ["i32", "i64"])
@pytest.mark.parametrize("num_warps", [2, 4])
def test_qsa_gate_mask_sm120_ptx_emits_evict_first(stride_type, num_warps):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    from hyperflare_recipes.components import qsa_output_gate as qog

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    signature = {
        "ATTENDED": "*bf16",
        "PROJECTED_QKV": "*bf16",
        "REQUEST_IDS": "*i32",
        "OUT": "*bf16",
        "ATT_STRIDE_M": stride_type,
        "ATT_STRIDE_H": stride_type,
        "QKV_STRIDE_M": stride_type,
        "OUT_STRIDE_M": stride_type,
    }
    constexprs = {"Q_HEADS": 16, "HEAD_DIM": 256}
    compiled = triton_compile(
        ASTSource(fn=qog._qsa_gate_mask_bf16_kernel, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": num_warps, "ptx_options": "--warn-on-spills --warning-as-error"},
    )
    ttir_lines = compiled.asm["ttir"].splitlines()
    ttir_evict_bf16_loads = [
        line
        for line in ttir_lines
        if "tt.load" in line and "evictionPolicy = evict_first" in line and "bf16" in line
    ]
    ttir_evict_stores = [line for line in ttir_lines if "tt.store" in line and "evict_first" in line]
    assert len(ttir_evict_bf16_loads) == 2
    assert len(ttir_evict_stores) == 0

    ptx_lines = compiled.asm["ptx"].splitlines()
    evict_loads = [line for line in ptx_lines if "evict_first" in line and "ld.global" in line]
    evict_stores = [line for line in ptx_lines if "evict_first" in line and "st.global" in line]
    assert len(evict_loads) >= 2
    assert len(evict_stores) == 0
    assert len(compiled.asm["cubin"]) > 0


@pytest.mark.skipif(not _CUDA_ENABLED, reason="CUDA tests disabled")
def test_qsa_gate_mask_cuda_noncontiguous_zero_tokens_and_device_scope(monkeypatch):
    device = torch.device("cuda", 0)

    # Zero-token CUDA call returns an empty tensor cleanly without kernel launch.
    out0 = qsa_gate_mask(
        torch.empty((0, 8, 256), dtype=torch.bfloat16, device=device),
        torch.empty((0, 8 * 512), dtype=torch.bfloat16, device=device),
        torch.empty((0,), dtype=torch.int32, device=device),
        q_heads=8,
    )
    assert out0.shape == (0, 2048) and out0.dtype == torch.bfloat16 and out0.device == device

    # Non-contiguous outer strides on attended (stride(0) and stride(1)) and projected_qkv.
    att_c, qkv_c, req_c = _make_inputs(12, 8, 2, device, seed=71)
    padded_att = torch.full((12, 10, 320), float("nan"), dtype=torch.bfloat16, device=device)
    padded_att[:, :8, :256].copy_(att_c)
    strided_att = padded_att[:, :8, :256]
    padded_qkv = torch.full((12, qkv_c.shape[1] + 128), float("nan"), dtype=torch.bfloat16, device=device)
    padded_qkv[:, : qkv_c.shape[1]].copy_(qkv_c)
    strided_qkv = padded_qkv[:, : qkv_c.shape[1]]
    strided_att[2].fill_(float("nan"))
    strided_qkv[2].fill_(float("inf"))

    # Confirm real CUDA launch enters and exits torch.cuda.device in balanced pairs.
    real_cuda_device = torch.cuda.device
    events: list[tuple[str, torch.device]] = []

    class _TrackedCudaDevice:
        def __init__(self, d):
            self._inner = real_cuda_device(d)
            self._d = d

        def __enter__(self):
            events.append(("enter", self._d))
            return self._inner.__enter__()

        def __exit__(self, exc_type, exc, tb):
            events.append(("exit", self._d))
            return self._inner.__exit__(exc_type, exc, tb)

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "device", _TrackedCudaDevice)
        fused = qsa_gate_mask(strided_att, strided_qkv, req_c, q_heads=8)
    assert events == [("enter", device), ("exit", device)]
    torch.cuda.synchronize(device)

    ref = qsa_gate_mask_reference(strided_att, strided_qkv, req_c, q_heads=8)
    assert torch.isfinite(fused).all()
    assert torch.equal(fused, ref)


@pytest.mark.skipif(not _CUDA_ENABLED, reason="CUDA tests disabled")
def test_qsa_gate_mask_cuda_torch_compile_inductor_static_and_dynamic():
    device = torch.device("cuda", 0)

    def _fn(a, q, r):
        return qsa_gate_mask(a, q, r, q_heads=16)

    a8, q8, r8 = _make_inputs(8, 16, 2, device, seed=81)
    a12, q12, r12 = _make_inputs(12, 16, 2, device, seed=82)
    a8[2].fill_(float("nan"))
    q8[2].fill_(float("inf"))
    a12[2].fill_(float("nan"))
    q12[2].fill_(float("inf"))

    from torch._inductor.utils import run_and_get_code

    static_cnt = CompileCounterWithBackend("inductor")
    static_compiled = torch.compile(_fn, backend=static_cnt, fullgraph=True, dynamic=False)
    out_static, static_codes = run_and_get_code(static_compiled, a8, q8, r8)
    torch.cuda.synchronize(device)
    assert static_cnt.frame_count == 1
    assert any("_qsa_gate_mask_bf16_kernel" in code for code in static_codes)
    assert torch.equal(out_static, qsa_gate_mask_reference(a8, q8, r8, q_heads=16))

    # Static compiled prefill (tokens >= 512) preserves num_warps=2 on live SM120 Inductor.
    a512, q512, r512 = _make_inputs(512, 16, 2, device, seed=84)
    a600, q600, r600 = _make_inputs(600, 16, 2, device, seed=85)
    prefill_cnt = CompileCounterWithBackend("inductor")
    prefill_compiled = torch.compile(_fn, backend=prefill_cnt, fullgraph=True, dynamic=False)
    out_512, prefill_codes = run_and_get_code(prefill_compiled, a512, q512, r512)
    torch.cuda.synchronize(device)
    assert prefill_cnt.frame_count == 1
    assert any("_qsa_gate_mask_bf16_kernel" in code for code in prefill_codes)
    assert any("num_warps=2" in code or "'num_warps': 2" in code for code in prefill_codes)
    assert torch.equal(out_512, qsa_gate_mask_reference(a512, q512, r512, q_heads=16))

    # Dynamo graph capture confirms static tokens >= 512 uses num_warps == 2 while
    # a single dynamic=True callable handles tokens below and above 512 with num_warps == 4.
    static_warps: list[int] = []
    dyn_warps: list[int] = []

    def _capture_static(gm, example_inputs):
        static_warps.extend(_extract_triton_num_warps(gm))
        return gm

    def _capture_dyn(gm, example_inputs):
        dyn_warps.extend(_extract_triton_num_warps(gm))
        return gm

    torch.compile(_fn, backend=_capture_static, fullgraph=True, dynamic=False)(a512, q512, r512)
    dyn_capture = torch.compile(_fn, backend=_capture_dyn, fullgraph=True, dynamic=True)
    dyn_capture(a8, q8, r8)
    dyn_capture(a512, q512, r512)
    dyn_capture(a600, q600, r600)
    torch.cuda.synchronize(device)
    assert static_warps == [2]
    assert dyn_warps == [4]

    dyn_cnt = CompileCounterWithBackend("inductor")
    dyn_compiled = torch.compile(_fn, backend=dyn_cnt, fullgraph=True, dynamic=True)
    out_dyn_8, dyn_codes = run_and_get_code(dyn_compiled, a8, q8, r8)
    out_dyn_12 = dyn_compiled(a12, q12, r12)
    out_dyn_512 = dyn_compiled(a512, q512, r512)
    out_dyn_600 = dyn_compiled(a600, q600, r600)
    assert dyn_cnt.frame_count == 1
    assert any("_qsa_gate_mask_bf16_kernel" in code for code in dyn_codes)
    assert any("num_warps=4" in code or "'num_warps': 4" in code for code in dyn_codes)
    out_dyn_0 = dyn_compiled(
        torch.empty((0, 16, 256), dtype=torch.bfloat16, device=device),
        torch.empty((0, 16 * 512), dtype=torch.bfloat16, device=device),
        torch.empty((0,), dtype=torch.int32, device=device),
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_dyn_8, qsa_gate_mask_reference(a8, q8, r8, q_heads=16))
    assert torch.equal(out_dyn_12, qsa_gate_mask_reference(a12, q12, r12, q_heads=16))
    assert torch.equal(out_dyn_512, qsa_gate_mask_reference(a512, q512, r512, q_heads=16))
    assert torch.equal(out_dyn_600, qsa_gate_mask_reference(a600, q600, r600, q_heads=16))
    assert out_dyn_0.shape == (0, 4096) and out_dyn_0.dtype == torch.bfloat16

    # Data-dependent unbacked token count (including runtime 0) must compile and execute cleanly.
    def _fn_masked(a, q, r, mask):
        return qsa_gate_mask(a[mask], q[mask], r[mask], q_heads=16)

    compiled_masked = torch.compile(_fn_masked, backend="inductor", fullgraph=True)
    mask_some = torch.tensor([True, False, True, False, True, False, False, False], device=device)
    mask_empty = torch.zeros((8,), dtype=torch.bool, device=device)
    out_some = compiled_masked(a8, q8, r8, mask_some)
    out_empty = compiled_masked(a8, q8, r8, mask_empty)
    torch.cuda.synchronize(device)
    assert torch.equal(out_some, qsa_gate_mask_reference(a8[mask_some], q8[mask_some], r8[mask_some], q_heads=16))
    assert out_empty.shape == (0, 4096) and out_empty.dtype == torch.bfloat16

    # Lazy-negated views passed through compiled Inductor must materialize negation before Triton.
    a_neg, q_neg, _ = _make_inputs(8, 16, 2, device, seed=83)
    r_pos_neg = torch.tensor([1, -1, 2, -2, 3, -3, 4, -4], dtype=torch.int32, device=device)

    def _fn_neg_all(a, q, r):
        return qsa_gate_mask(torch._neg_view(a), torch._neg_view(q), torch._neg_view(r), q_heads=16)

    compiled_neg = torch.compile(_fn_neg_all, backend="inductor", fullgraph=True)
    out_neg = compiled_neg(a_neg, q_neg, r_pos_neg)
    torch.cuda.synchronize(device)
    expected_neg = qsa_gate_mask_reference(-a_neg, -q_neg, -r_pos_neg, q_heads=16)
    assert torch.equal(out_neg, expected_neg)


def test_qsa_gate_mask_evict_first_ptx_parity_and_cudagraph_cuda():
    import os
    from hyperflare_recipes.components import qsa_output_gate as qog

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device")

    device = torch.device("cuda", 0)
    torch.manual_seed(673)
    tokens, q_heads, head_dim = 64, 16, 256
    att = torch.randn((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    qkv = torch.randn((tokens, (q_heads * 2 + 4) * head_dim), dtype=torch.bfloat16, device=device)
    req_ids = torch.arange(tokens, dtype=torch.int32, device=device)
    req_ids[-4:] = -1
    out = torch.full((tokens, q_heads * head_dim), float("nan"), dtype=torch.bfloat16, device=device)

    compiled = qog._qsa_gate_mask_bf16_kernel[(tokens * q_heads,)](
        att, qkv, req_ids, out,
        att.stride(0), att.stride(1), qkv.stride(0), out.stride(0),
        Q_HEADS=q_heads, HEAD_DIM=head_dim, num_warps=4,
    )
    torch.cuda.synchronize(device)
    assert compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in compiled.asm["ptx"].splitlines())

    ref = qog.qsa_gate_mask_reference(att, qkv, req_ids, q_heads=q_heads, head_dim=head_dim)
    assert torch.equal(out, ref)

    out.fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            qog._qsa_gate_mask_bf16_kernel[(tokens * q_heads,)](
                att, qkv, req_ids, out,
                att.stride(0), att.stride(1), qkv.stride(0), out.stride(0),
                Q_HEADS=q_heads, HEAD_DIM=head_dim, num_warps=4,
            )
        out.fill_(float("nan"))
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before
        assert torch.equal(out, ref)
    finally:
        graph.reset()
