# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX, CPU contract, FakeTensor, AOT guard-sharing, and interpreter tests for PreparedProbabilityMask."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from hyperflare_recipes.components import probability_mask as pm


class _FakePreparedKernel:
    def __init__(self, kernel, args, grid, options, on_call=None):
        self.kernel = kernel
        self.compiled = None
        self.args = args
        self.grid = grid
        self.options = options
        self._on_call = on_call

    def __call__(self):
        if self._on_call is not None:
            self._on_call()


def _i32_addptr_offset_lines(ttir: str) -> tuple[int, list[str]]:
    addptr_count = 0
    bad = []
    for line in ttir.splitlines():
        if "tt.addptr" not in line or " : " not in line:
            continue
        addptr_count += 1
        types = line.rsplit(" : ", 1)[1]
        offset_type = types.rsplit(",", 1)[-1].strip()
        if "i32" in offset_type:
            bad.append(line)
    return addptr_count, bad


def _make_cpu_operands(batch: int = 2, cols: int = 3, vocab: int = 16, *, limited: bool = True):
    source = torch.rand((batch, cols, vocab), dtype=torch.float32)
    destination = torch.empty_like(source)
    valid = torch.ones((batch,), dtype=torch.bool)
    limits = torch.full((batch,), cols, dtype=torch.int32) if limited else None
    dummy = torch.zeros((vocab,), dtype=torch.float32)
    dummy[0] = 1.0
    return source, destination, valid, limits, dummy


@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("limits_type", ["*i32", "*i64"])
@pytest.mark.parametrize("vocab", [128, 131072])
def test_mask_probabilities_sm120_ptx_emits_evict_first(limited, limits_type, vocab):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    signature = {
        "Source": "*fp32",
        "Destination": "*fp32",
        "Valid": "*i1",
        "Limits": limits_type if limited else "*i1",
        "Dummy": "*fp32",
    }
    constexprs = {
        "COLUMNS": 4,
        "VOCAB": vocab,
        "LIMITED": limited,
        "LIMIT_OFFSET": 1 if limited else 0,
        "BLOCK": pm._MASK_BLOCK,
    }
    compiled = triton_compile(
        ASTSource(fn=pm._mask_probabilities, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 8, "ptx_options": "--warn-on-spills --warning-as-error"},
    )
    ttir_lines = compiled.asm["ttir"].splitlines()
    ttir_evict_loads = [
        line for line in ttir_lines if "tt.load" in line and "evictionPolicy = evict_first" in line
    ]
    ttir_evict_stores = [line for line in ttir_lines if "tt.store" in line and "evict_first" in line]
    addptr_count, ttir_i32_addptr = _i32_addptr_offset_lines(compiled.asm["ttir"])
    assert len(ttir_evict_loads) == 1
    assert len(ttir_evict_stores) == 0
    assert addptr_count > 0
    assert not ttir_i32_addptr

    ptx_lines = compiled.asm["ptx"].splitlines()
    evict_loads = [line for line in ptx_lines if "evict_first" in line and "ld.global" in line]
    evict_stores = [line for line in ptx_lines if "evict_first" in line and "st.global" in line]
    assert len(evict_loads) >= 1
    assert len(evict_stores) == 0
    assert len(compiled.asm["cubin"]) > 0

    # Also verify _mask_invalid_probabilities and _mask_probabilities_inplace emit 64-bit offsets
    # and zero spills on SM120.
    for fn, sig in (
        (
            pm._mask_invalid_probabilities,
            {"Probabilities": "*fp32", "Valid": "*i1", "Limits": limits_type if limited else "*i1", "Dummy": "*fp32"},
        ),
        (
            pm._mask_probabilities_inplace,
            {"Buffer": "*fp32", "Valid": "*i1", "Limits": limits_type if limited else "*i1"},
        ),
    ):
        aux = triton_compile(
            ASTSource(fn=fn, signature=sig, constexprs=constexprs),
            target=GPUTarget("cuda", 120, 32),
            options={"num_warps": 8, "ptx_options": "--warn-on-spills --warning-as-error"},
        )
        aux_count, aux_i32_addptr = _i32_addptr_offset_lines(aux.asm["ttir"])
        assert aux_count > 0
        assert not aux_i32_addptr
        assert len(aux.asm["cubin"]) > 0


def test_prepared_probability_mask_rejects_invalid_operands_and_contracts():
    src, dst, valid, limits, dummy = _make_cpu_operands()

    # Non-tensor, non-strided, nested, lazy-negated, misaligned, and mixed FakeTensorMode rejections.
    with pytest.raises(TypeError, match="torch.Tensor"):
        pm.PreparedProbabilityMask(None, dst, valid, limits, dummy, limit_offset=0, outputs=(dst,))
    with pytest.raises(ValueError, match="strided non-nested"):
        pm.PreparedProbabilityMask(src.to_sparse(), dst, valid, limits, dummy, limit_offset=0, outputs=(dst,))
    nested = torch.nested.nested_tensor([torch.zeros((3, 16), dtype=torch.float32)])
    with pytest.raises(ValueError, match="strided non-nested"):
        pm.PreparedProbabilityMask(nested, dst, valid, limits, dummy, limit_offset=0, outputs=(dst,))
    with pytest.raises(ValueError, match="lazy negated or conjugated"):
        pm.PreparedProbabilityMask(torch._neg_view(src), dst, valid, limits, dummy, limit_offset=0, outputs=(dst,))
    with pytest.raises(ValueError, match="lazy negated or conjugated"):
        pm.PreparedProbabilityMask(src, dst, valid, limits, torch._neg_view(dummy), limit_offset=0, outputs=(dst,))

    raw = bytearray(src.numel() * 4 + 4)
    misaligned_src = torch.frombuffer(raw, dtype=torch.float32, count=src.numel(), offset=1).view_as(src)
    with pytest.raises(ValueError, match="naturally aligned"):
        pm.PreparedProbabilityMask(misaligned_src, dst, valid, limits, dummy, limit_offset=0, outputs=(dst,))

    fm1 = FakeTensorMode()
    fm2 = FakeTensorMode()
    with fm1:
        f_src = torch.empty((2, 3, 16), dtype=torch.float32)
        f_dst = torch.empty((2, 3, 16), dtype=torch.float32)
        f_valid = torch.empty((2,), dtype=torch.bool)
    with fm2:
        f2_dummy = torch.empty((16,), dtype=torch.float32)
    with pytest.raises(ValueError, match="share one real or FakeTensorMode"):
        pm.PreparedProbabilityMask(f_src, dst, valid, limits, dummy, limit_offset=0, outputs=(dst,))
    with pytest.raises(ValueError, match="share one real or FakeTensorMode"):
        pm.PreparedProbabilityMask(f_src, f_dst, f_valid, None, f2_dummy, limit_offset=0, outputs=(f_dst,))

    # limit_offset, shape, dtype, contiguity, grid limits, and destination-vs-control overlap.
    with pytest.raises(ValueError, match="limit_offset"):
        pm.PreparedProbabilityMask(src, dst, valid, limits, dummy, limit_offset=True, outputs=(dst,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="limit_offset"):
        pm.PreparedProbabilityMask(src, dst, valid, limits, dummy, limit_offset=1 << 31, outputs=(dst,))
    with pytest.raises(ValueError, match="contiguous 3D float32"):
        pm.PreparedProbabilityMask(src.to(torch.float16), dst, valid, limits, dummy, limit_offset=0, outputs=(dst,))
    with pytest.raises(ValueError, match="contiguous 3D float32"):
        pm.PreparedProbabilityMask(src.transpose(1, 2), dst, valid, limits, dummy, limit_offset=0, outputs=(dst,))
    with pytest.raises(ValueError, match="destination must be contiguous float32"):
        pm.PreparedProbabilityMask(src, torch.empty((2, 2, 16)), valid, limits, dummy, limit_offset=0, outputs=())
    with pytest.raises(ValueError, match="valid must be contiguous bool"):
        pm.PreparedProbabilityMask(src, dst, torch.ones((2,), dtype=torch.int32), limits, dummy, limit_offset=0, outputs=())
    with pytest.raises(ValueError, match="limits must be contiguous int32/int64"):
        pm.PreparedProbabilityMask(src, dst, valid, torch.ones((2,), dtype=torch.int16), dummy, limit_offset=0, outputs=())
    with pytest.raises(ValueError, match="dummy must be contiguous float32"):
        pm.PreparedProbabilityMask(src, dst, valid, limits, torch.zeros((8,), dtype=torch.float32), limit_offset=0, outputs=())

    # Destination overlapping dummy or limits must fail closed.
    shared_dummy = dst.view(-1)[:16]
    with pytest.raises(ValueError, match="must not overlap read operands"):
        pm.PreparedProbabilityMask(src, dst, valid, limits, shared_dummy, limit_offset=0, outputs=(dst,))

    # Grid-limit overflow on meta tensors.
    meta_big_x = torch.empty((1 << 30, 4, 16), dtype=torch.float32, device="meta")
    with pytest.raises(ValueError, match="gridDim.x"):
        pm.PreparedProbabilityMask(
            meta_big_x,
            torch.empty_like(meta_big_x),
            torch.empty((1 << 30,), dtype=torch.bool, device="meta"),
            None,
            torch.empty((16,), dtype=torch.float32, device="meta"),
            limit_offset=0,
            outputs=(),
        )
    big_v = (pm._MAX_GRID_Y + 1) * pm._MASK_BLOCK
    meta_big_y = torch.empty((1, 1, big_v), dtype=torch.float32, device="meta")
    with pytest.raises(ValueError, match="gridDim.y"):
        pm.PreparedProbabilityMask(
            meta_big_y,
            torch.empty_like(meta_big_y),
            torch.empty((1,), dtype=torch.bool, device="meta"),
            None,
            torch.empty((big_v,), dtype=torch.float32, device="meta"),
            limit_offset=0,
            outputs=(),
        )


def test_prepared_probability_mask_overlap_faketensor_meta_and_device_scoping(monkeypatch):
    # 1) Strided non-contiguous output overlapping source must trigger snapshot allocation.
    pool = torch.zeros((10, 16), dtype=torch.float32)
    src = pool[4:10].view(2, 3, 16)
    strided_output = pool[::3]
    dst = torch.empty_like(src)
    valid = torch.ones((2,), dtype=torch.bool)
    dummy = torch.zeros((16,), dtype=torch.float32)
    mask_strided = pm.PreparedProbabilityMask(src, dst, valid, None, dummy, limit_offset=0, outputs=(strided_output,))
    assert mask_strided.snapshot is not None

    # 2) Separate torch.frombuffer views over the same bytearray (including wrapped in C++
    # FunctionalTensorWrapper) must trigger snapshot allocation via physical data_ptr() overlap.
    buf = bytearray(src.numel() * 4)
    src_fb = torch.frombuffer(buf, dtype=torch.float32).view(2, 3, 16)
    out_fb = torch.frombuffer(buf, dtype=torch.float32).view(2, 3, 16)
    mask_fb = pm.PreparedProbabilityMask(src_fb, dst, valid, None, dummy, limit_offset=0, outputs=(out_fb,))
    assert mask_fb.snapshot is not None
    mask_fb_wrapped = pm.PreparedProbabilityMask(
        torch._to_functional_tensor(src_fb), dst, valid, None, dummy, limit_offset=0, outputs=(out_fb,)
    )
    assert mask_fb_wrapped.snapshot is not None

    # 3) Meta tensors construct without touching data_ptr().
    m_src = torch.empty((2, 3, 16), dtype=torch.float32, device="meta")
    m_dst = torch.empty_like(m_src)
    m_valid = torch.empty((2,), dtype=torch.bool, device="meta")
    m_dummy = torch.empty((16,), dtype=torch.float32, device="meta")
    m_mask = pm.PreparedProbabilityMask(m_src, m_dst, m_valid, None, m_dummy, limit_offset=0, outputs=(m_dst,))
    assert m_mask.snapshot is None

    # 4) Active, escaped, Python FunctionalTensor, and C++ FunctionalTensorWrapper FakeTensors
    # on cuda:1 must NOT enter torch.cuda.device and must preserve FakeTensorMode on snapshot.
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    events: list[str] = []

    def _forbid_cuda_device(_d):
        raise AssertionError("torch.cuda.device must not be entered during FakeTensor or traced execution")

    def _fake_prepare_triton(kernel, args, grid, **options):
        events.append("prepare")
        return _FakePreparedKernel(kernel, args, grid, options, on_call=lambda: events.append("call"))

    def _fake_launch_triton(*_args, **_kwargs):
        events.append("run_disjoint")

    monkeypatch.setattr(pm, "prepare_triton", _fake_prepare_triton)
    monkeypatch.setattr(pm, "launch_triton", _fake_launch_triton)
    monkeypatch.setattr(torch.cuda, "device", _forbid_cuda_device)

    fm = FakeTensorMode()
    with fm:
        f0_src = torch.empty((2, 3, 16), dtype=torch.float32, device=dev0)
        f0_dst = torch.empty_like(f0_src)
        f0_valid = torch.empty((2,), dtype=torch.bool, device=dev0)
        f0_dummy = torch.empty((16,), dtype=torch.float32, device=dev0)

        f1_src = torch.empty((2, 3, 16), dtype=torch.float32, device=dev1)
        f1_dst = torch.empty_like(f1_src)
        f1_valid = torch.empty((2,), dtype=torch.bool, device=dev1)
        f1_dummy = torch.empty((16,), dtype=torch.float32, device=dev1)

        f_mask_snap = pm.PreparedProbabilityMask(f1_src, f1_src, f1_valid, None, f1_dummy, limit_offset=0, outputs=(f1_src,))
        assert isinstance(f_mask_snap.snapshot, FakeTensor) and f_mask_snap.snapshot.fake_mode is fm
        f_mask_snap.prepare()
        f_mask_active = pm.PreparedProbabilityMask(f0_src, f0_dst, f0_valid, None, f0_dummy, limit_offset=0, outputs=(f0_dst,))
        assert f_mask_active.snapshot is None
        f_mask_active.prepare()
        f_mask_active()
        # Same device type (cuda) on a different rank (cuda:1) is accepted by run_disjoint.
        f_mask_active.run_disjoint(f1_src, f1_dst, f1_valid, None, f1_dummy)
        # Mixed devices (cuda:0 + cuda:1) and wrong device type (cpu) are rejected.
        with pytest.raises(ValueError, match="share one device"):
            f_mask_active.run_disjoint(f0_src, f1_dst, f0_valid, None, f0_dummy)
        cpu_src = torch.empty((2, 3, 16), dtype=torch.float32, device="cpu")
        cpu_dst = torch.empty_like(cpu_src)
        cpu_valid = torch.empty((2,), dtype=torch.bool, device="cpu")
        cpu_dummy = torch.empty((16,), dtype=torch.float32, device="cpu")
        with pytest.raises(ValueError, match="device type cuda"):
            f_mask_active.run_disjoint(cpu_src, cpu_dst, cpu_valid, None, cpu_dummy)
    assert events == ["prepare", "prepare", "call", "run_disjoint"]

    # Escaped FakeTensor and Python/C++ FunctionalTensor wrappers on cuda:1.
    events.clear()
    f_mask_esc = pm.PreparedProbabilityMask(f1_src, f1_dst, f1_valid, None, f1_dummy, limit_offset=0, outputs=(f1_dst,))
    f_mask_esc.prepare()
    f_mask_esc()
    with FunctionalTensorMode():
        f_mask_esc.run_disjoint(
            FunctionalTensor.to_functional(f1_src),
            FunctionalTensor.to_functional(f1_dst),
            FunctionalTensor.to_functional(f1_valid),
            None,
            FunctionalTensor.to_functional(f1_dummy),
        )
    f_mask_esc.run_disjoint(
        torch._to_functional_tensor(f1_src),
        torch._to_functional_tensor(f1_dst),
        torch._to_functional_tensor(f1_valid),
        None,
        torch._to_functional_tensor(f1_dummy),
    )
    assert events == ["prepare", "call", "run_disjoint", "run_disjoint"]

    # Compiled/traced path invokes _validate_compiled_mask with device_type="cuda" (no device_index)
    # and does NOT enter torch.cuda.device so Inductor owns relocatable device guards.
    events.clear()
    validate_calls: list[tuple] = []
    monkeypatch.setattr(pm, "_validate_compiled_mask", lambda *a: validate_calls.append(a))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    f_mask_esc()
    f_mask_esc.run_disjoint(f1_src, f1_dst, f1_valid, None, f1_dummy)
    assert events == ["call", "run_disjoint"]
    assert len(validate_calls) == 2
    assert all(call[-3] == "cuda" and call[-2] == pm._VALIDATE_EXECUTE and call[-1] == 0 for call in validate_calls)


def test_prepared_probability_mask_lifecycle_zero_cols_and_run_disjoint_contracts(monkeypatch):
    # Zero columns is a valid no-op on CPU and CUDA, even when sliced inside dummy's byte span.
    src0, dst0, valid0, limits0, dummy0 = _make_cpu_operands(batch=2, cols=0, vocab=16, limited=True)
    empty_inside_dummy = dummy0[1:1].view(2, 0, 16)
    m0 = pm.PreparedProbabilityMask(src0, empty_inside_dummy, valid0, limits0, dummy0, limit_offset=1, outputs=(empty_inside_dummy,))
    assert m0.snapshot is None
    with pytest.raises(RuntimeError, match="prepare\\(\\)"):
        m0()
    with pytest.raises(RuntimeError, match="prepare\\(\\)"):
        m0.run_disjoint(src0, empty_inside_dummy, valid0, limits0, dummy0)
    m0.prepare()
    assert m0.kernel is None
    m0.stage()
    m0()
    m0.run_disjoint(src0, empty_inside_dummy, valid0, limits0, dummy0)

    # Resizing a zero-column bound operand after prepare() must fail closed in stage() and __call__().
    src0_mut = torch.empty((2, 0, 16), dtype=torch.float32)
    dst0_mut = torch.empty((2, 0, 16), dtype=torch.float32)
    m0_mut = pm.PreparedProbabilityMask(src0_mut, dst0_mut, valid0, limits0, dummy0, limit_offset=1, outputs=(dst0_mut,))
    m0_mut.prepare()
    src0_mut.resize_(2, 1, 16)
    dst0_mut.resize_(2, 1, 16)
    with pytest.raises(ValueError, match="must be contiguous float32 with shape"):
        m0_mut.stage()
    with pytest.raises(ValueError, match="must have shape"):
        m0_mut()

    # Released zero-column mask must fail closed on bound __call__() while run_disjoint() keeps working.
    m0.source = m0.destination = None
    with pytest.raises(RuntimeError, match="use run_disjoint"):
        m0()
    m0.run_disjoint(src0, empty_inside_dummy, valid0, limits0, dummy0)

    # Non-empty CPU mask rejects prepare() and MUST remain unprepared.
    src, dst, valid, limits, dummy = _make_cpu_operands(batch=2, cols=3, vocab=16, limited=True)
    m_cpu = pm.PreparedProbabilityMask(src, dst, valid, limits, dummy, limit_offset=1, outputs=(dst,))
    with pytest.raises(ValueError, match="requires CUDA"):
        m_cpu.prepare()
    assert m_cpu.prepared is False
    assert m_cpu.kernel is None
    with pytest.raises(RuntimeError, match="prepare\\(\\)"):
        m_cpu()
    with pytest.raises(RuntimeError, match="prepare\\(\\)"):
        m_cpu.run_disjoint(src, dst, valid, limits, dummy)

    # Overlapping eager __call__() requires stage() first, and snapshot storage replacement invalidates staging.
    # Also test with real CPU tensors so _is_snapshot_staged tracks real storage_cdata and data_ptr.
    ov_cpu_src = torch.arange(2 * 3 * 16, dtype=torch.float32).view(2, 3, 16)
    ov_cpu_valid = torch.ones((2,), dtype=torch.bool)
    ov_cpu_limits = torch.full((2,), 3, dtype=torch.int32)
    ov_cpu_dummy = torch.zeros((16,), dtype=torch.float32)
    ov_cpu = pm.PreparedProbabilityMask(
        ov_cpu_src, ov_cpu_src, ov_cpu_valid, ov_cpu_limits, ov_cpu_dummy, limit_offset=1, outputs=(ov_cpu_src,)
    )
    ov_cpu.kernel = _FakePreparedKernel(
        pm._mask_probabilities,
        (ov_cpu.snapshot, ov_cpu_src, ov_cpu_valid, ov_cpu_limits, ov_cpu_dummy),
        (6, 1, 1),
        {},
    )
    ov_cpu._prepared_limit_offset = 1
    ov_cpu._prepared_operands = (ov_cpu_src, ov_cpu_src, ov_cpu_valid, ov_cpu_limits, ov_cpu_dummy, ov_cpu.snapshot)
    ov_cpu.prepared = True
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_cpu()
    ov_cpu.stage()
    ov_cpu()
    other_cpu_snap = torch.empty((2, 3, 16), dtype=torch.float32)
    ov_cpu.snapshot.set_(other_cpu_snap.untyped_storage(), 0, other_cpu_snap.shape, other_cpu_snap.stride())
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_cpu()
    # Eager stage() validates malformed control operands BEFORE mutating snapshot.
    ov_cpu.snapshot.fill_(-123.0)
    ov_cpu_valid.resize_(1)
    with pytest.raises(ValueError, match="valid must be contiguous bool"):
        ov_cpu.stage()
    assert bool((ov_cpu.snapshot == -123.0).all())
    ov_cpu_valid.resize_(2)
    ov_cpu.stage()
    ov_cpu()

    # Post-release_scratch lifecycle: stage()/__call__() fail closed; run_disjoint() validates contracts.
    monkeypatch.setattr(pm, "prepare_triton", lambda k, a, g, **o: _FakePreparedKernel(k, a, g, o))
    monkeypatch.setattr(pm, "launch_triton", lambda *_a, **_kw: None)
    with FakeTensorMode():
        dev = torch.device("cuda:0")
        f_src = torch.empty((2, 3, 16), dtype=torch.float32, device=dev)
        f_dst = torch.empty_like(f_src)
        f_valid = torch.empty((2,), dtype=torch.bool, device=dev)
        f_limits = torch.empty((2,), dtype=torch.int32, device=dev)
        f_dummy = torch.empty((16,), dtype=torch.float32, device=dev)
        m = pm.PreparedProbabilityMask(f_src, f_src, f_valid, f_limits, f_dummy, limit_offset=1, outputs=(f_src,))
        m.prepare()
        m.stage()
        m()
        # Changing limit_offset after prepare() must fail closed.
        m.limit_offset = 2
        with pytest.raises(RuntimeError, match="limit_offset changed"):
            m()
        with pytest.raises(RuntimeError, match="limit_offset changed"):
            m.run_disjoint(f_src, f_dst, f_valid, f_limits, f_dummy)
        m.limit_offset = 1
        # Simulate speculation.py release_scratch()
        m.source = m.destination = None
        m.snapshot = None
        m.kernel.args = ()
        assert m._prepared_operands is None
        with pytest.raises(RuntimeError, match="source is unavailable"):
            m.stage()
        with pytest.raises(RuntimeError, match="use run_disjoint"):
            m()
        m.run_disjoint(f_src, f_dst, f_valid, f_limits, f_dummy)
        with pytest.raises(ValueError, match="must not overlap"):
            m.run_disjoint(f_src, f_src, f_valid, f_limits, f_dummy)
        with pytest.raises(ValueError, match="limits presence"):
            m.run_disjoint(f_src, f_dst, f_valid, None, f_dummy)
        with pytest.raises(ValueError, match="limits dtype"):
            m.run_disjoint(f_src, f_dst, f_valid, f_limits.to(torch.int64), f_dummy)
        with pytest.raises(ValueError, match="must have shape"):
            m.run_disjoint(
                torch.empty((2, 2, 16), dtype=torch.float32, device=dev),
                torch.empty((2, 2, 16), dtype=torch.float32, device=dev),
                f_valid,
                f_limits,
                f_dummy,
            )
        with pytest.raises(RuntimeError, match="unavailable for prepare"):
            m.prepare()
        assert m.prepared is False
        assert m.kernel is None


def test_compiled_validation_make_fx_inductor_aot_eager_and_inference_mode(monkeypatch):
    # Verify flare::probability_mask_validate runs BEFORE writes across make_fx, aot_eager,
    # inductor, and inference_mode without mutating destination on rejection.
    src, dst, valid, limits, dummy = _make_cpu_operands(batch=2, cols=3, vocab=16, limited=True)
    mask = pm.PreparedProbabilityMask(src, dst, valid, limits, dummy, limit_offset=0, outputs=(dst,))

    def _copy_launch(_kernel, _compiled, args, _grid, **_options):
        s, d, _v, _l, _dum = args
        d.copy_(s)

    monkeypatch.setattr(pm, "launch_triton", _copy_launch)
    mask.kernel = _FakePreparedKernel(pm._mask_probabilities, (src, dst, valid, limits, dummy), (6, 1, 1), {})
    mask._prepared_limit_offset = 0
    mask._prepared_operands = (src, dst, valid, limits, dummy, None)
    mask.prepared = True

    def _fn(s, d, v, lim, dum):
        mask.run_disjoint(s, d, v, lim, dum)
        return d

    pool = torch.arange(src.numel() + 16, dtype=torch.float32)
    pool_before = pool.clone()
    ov_src = pool[: src.numel()].view_as(src)
    ov_dst = pool[16 : 16 + src.numel()].view_as(src)
    sentinel_dst = torch.full_like(dst, -7.0)

    # 1) make_fx (fake tracing) rejects overlapping views, wrong shape, and lazy-negated views before writes.
    gm = make_fx(_fn, tracing_mode="fake")(src, dst, valid, limits, dummy)
    validate_nodes = [n for n in gm.graph.nodes if "probability_mask_validate" in str(n.target)]
    assert len(validate_nodes) == 1
    out_ok = gm(src, dst.clone(), valid, limits, dummy)
    assert torch.equal(out_ok, src)
    with pytest.raises(ValueError, match="must not overlap"):
        gm(ov_src, ov_dst, valid, limits, dummy)
    with pytest.raises(ValueError, match="destination must be contiguous float32 with shape"):
        gm(src, torch.empty(1, dtype=torch.float32), valid, limits, dummy)
    with pytest.raises(ValueError, match="lazy negated or conjugated"):
        gm(src, torch._neg_view(sentinel_dst), valid, limits, dummy)
    assert torch.equal(pool, pool_before)
    assert bool((sentinel_dst == -7.0).all())

    # 2) torch.compile (aot_eager and inductor) and inference_mode reject invalid operands before writes.
    for backend in ("aot_eager", "inductor"):
        torch._dynamo.reset()
        compiled = torch.compile(_fn, backend=backend, fullgraph=True)
        out = compiled(src, dst.clone(), valid, limits, dummy)
        assert torch.equal(out, src)
        with pytest.raises(ValueError, match="must not overlap"):
            compiled(ov_src, ov_dst, valid, limits, dummy)
        with pytest.raises((ValueError, torch._dynamo.exc.TorchRuntimeError), match="lazy negated or conjugated"):
            compiled(torch._neg_view(src), sentinel_dst, valid, limits, dummy)
        assert torch.equal(pool, pool_before)
        assert bool((sentinel_dst == -7.0).all())

    with torch.inference_mode():
        inf_src = torch.ones((2, 3, 16), dtype=torch.float32)
        inf_dst = torch.zeros_like(inf_src)
        inf_valid = torch.ones((2,), dtype=torch.bool)
        inf_limits = torch.full((2,), 3, dtype=torch.int32)
        inf_dummy = torch.zeros((16,), dtype=torch.float32)
        inf_pool = torch.arange(inf_src.numel() + 16, dtype=torch.float32)
        inf_pool_before = inf_pool.clone()
        inf_ov_src = inf_pool[: inf_src.numel()].view_as(inf_src)
        inf_ov_dst = inf_pool[16 : 16 + inf_src.numel()].view_as(inf_src)
        torch._dynamo.reset()
        compiled_inf = torch.compile(_fn, backend="aot_eager", fullgraph=True)
        out_inf = compiled_inf(inf_src, inf_dst, inf_valid, inf_limits, inf_dummy)
        assert torch.equal(out_inf, inf_src)
        with pytest.raises(ValueError, match="must not overlap"):
            compiled_inf(inf_ov_src, inf_ov_dst, inf_valid, inf_limits, inf_dummy)
        assert torch.equal(inf_pool, inf_pool_before)

    # 3) Compiled overlapping masks must reject missing stage(), malformed broadcastable source,
    # and post-prepare bound-operand replacement before mutating snapshot or destination.
    ov_raw = torch.arange(src.numel() + 16, dtype=torch.float32)
    ov_s = ov_raw[: src.numel()].view_as(src)
    ov_d = ov_raw[16 : 16 + src.numel()].view_as(src)
    ov_mask = pm.PreparedProbabilityMask(ov_s, ov_d, valid, limits, dummy, limit_offset=0, outputs=(ov_d,))
    assert ov_mask.snapshot is not None
    ov_mask.kernel = _FakePreparedKernel(
        pm._mask_probabilities,
        (ov_mask.snapshot, ov_d, valid, limits, dummy),
        (6, 1, 1),
        {},
        on_call=lambda: ov_d.copy_(ov_mask.snapshot),
    )
    ov_mask._prepared_limit_offset = 0
    ov_mask._prepared_operands = (ov_s, ov_d, valid, limits, dummy, ov_mask.snapshot)
    ov_mask.prepared = True
    ov_mask.snapshot.fill_(-123.0)

    # Missing stage() in make_fx and torch.compile must fail closed.
    with pytest.raises(RuntimeError, match="requires stage"):
        make_fx(lambda: (ov_mask(), ov_d)[-1], tracing_mode="fake", _allow_non_fake_inputs=True)()
    torch._dynamo.reset()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        torch.compile(lambda: (ov_mask(), ov_d)[-1], backend="aot_eager", fullgraph=True)()
    # Separate make_fx stage() must not authorize a distinct make_fx __call__().
    make_fx(lambda: (ov_mask.stage(), ov_mask.snapshot)[-1], tracing_mode="fake", _allow_non_fake_inputs=True)()
    with pytest.raises(RuntimeError, match="requires stage"):
        make_fx(lambda: (ov_mask(), ov_d)[-1], tracing_mode="fake", _allow_non_fake_inputs=True)()

    # Same-compiled stage() + __call__() succeeds across both inductor and aot_eager (in-place
    # overlap), and eager stage() followed by compiled __call__() succeeds without replacement
    # (positive controls), while replacing snapshot storage fails closed and revokes prior
    # authorization.
    ip_buf = torch.arange(src.numel(), dtype=torch.float32).view_as(src)
    ip_expected = ip_buf.clone()
    ip_mask = pm.PreparedProbabilityMask(ip_buf, ip_buf, valid, limits, dummy, limit_offset=0, outputs=(ip_buf,))
    assert ip_mask.snapshot is not None
    ip_mask.kernel = _FakePreparedKernel(
        pm._mask_probabilities,
        (ip_mask.snapshot, ip_buf, valid, limits, dummy),
        (6, 1, 1),
        {},
        on_call=lambda: ip_buf.copy_(ip_mask.snapshot),
    )
    ip_mask._prepared_limit_offset = 0
    ip_mask._prepared_operands = (ip_buf, ip_buf, valid, limits, dummy, ip_mask.snapshot)
    ip_mask.prepared = True
    for backend in ("aot_eager", "inductor"):
        torch._dynamo.reset()
        ip_buf.copy_(ip_expected)
        compiled_joint = torch.compile(
            lambda: (ip_mask.stage(), ip_buf.fill_(-99.0), ip_mask(), ip_buf)[-1],
            backend=backend,
            fullgraph=True,
        )
        assert torch.equal(compiled_joint(), ip_expected)

    torch._dynamo.reset()
    compiled_stage_only = torch.compile(lambda: (ov_mask.stage(), ov_mask.snapshot)[-1], backend="inductor", fullgraph=True)
    compiled_exec_only = torch.compile(lambda: (ov_mask(), ov_d)[-1], backend="inductor", fullgraph=True)
    ov_raw.copy_(torch.arange(src.numel() + 16, dtype=torch.float32))
    expected_shifted = ov_s.clone()
    ov_mask.stage()
    out_sep = compiled_exec_only()
    assert torch.equal(out_sep, expected_shifted)

    # Restore inputs, stage again, then swap in a fresh unstaged storage.
    # Execution must both reject AND revoke prior authorization so restoring the old
    # still-live storage after mutating it cannot resurrect stale staging.
    ov_raw.copy_(torch.arange(src.numel() + 16, dtype=torch.float32))
    ov_mask.stage()
    old_snap = ov_mask.snapshot.detach()
    _old_snap_storage_keepalive = old_snap.untyped_storage()
    replacement_snap = torch.full_like(ov_mask.snapshot, -55.0)
    ov_mask.snapshot.set_(replacement_snap)
    ov_d_before = ov_d.clone()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        compiled_exec_only()
    assert torch.equal(ov_d, ov_d_before)
    old_snap.fill_(-123.0)
    ov_mask.snapshot.set_(old_snap)
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_mask()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        compiled_exec_only()
    assert torch.equal(ov_d, ov_d_before)

    # Early execution validation failure (destination overlap before _is_snapshot_staged lookup,
    # bound-identity failure in __call__, and failed compiled execution retracing) must ALL
    # revoke prior authorization on both eager and compiled execution paths.
    for fail_compiled in (False, True):
        ov_mask.stage()
        ov_mask.snapshot.set_(ov_d)
        with pytest.raises(ValueError, match="must not overlap"):
            compiled_exec_only() if fail_compiled else ov_mask()
        old_snap.fill_(-123.0)
        ov_mask.snapshot.set_(old_snap)
        with pytest.raises(RuntimeError, match="requires stage"):
            ov_mask()
        with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
            compiled_exec_only()
        assert torch.equal(ov_d, ov_d_before)

    ov_mask.stage()
    saved_valid_exec = ov_mask.valid
    ov_mask.valid = torch.ones_like(saved_valid_exec)
    with pytest.raises(RuntimeError, match="operands changed after prepare"):
        ov_mask()
    ov_mask.valid = saved_valid_exec
    old_snap.fill_(-123.0)
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_mask()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        compiled_exec_only()

    ov_mask.stage()
    valid.resize_(1)
    with pytest.raises((ValueError, RuntimeError), match="valid must be contiguous bool"):
        compiled_exec_only()
    valid.resize_(2)
    old_snap.fill_(-123.0)
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_mask()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        compiled_exec_only()
    del _old_snap_storage_keepalive

    # Functionalized backend (aot_eager) staging followed by a runtime rejection before
    # deferred write-back must NOT pre-authorize the unchanged original snapshot.
    ov_mask.snapshot.fill_(-123.0)
    shared_buf = bytearray(src.numel() * 4)
    fb_src = torch.frombuffer(shared_buf, dtype=torch.float32).view_as(src)
    fb_dst = torch.frombuffer(shared_buf, dtype=torch.float32).view_as(src)

    def _stage_then_abort(s, d, v, lim, dum):
        ov_mask.stage()
        mask.run_disjoint(s, d, v, lim, dum)
        return d

    torch._dynamo.reset()
    compiled_stage_abort = torch.compile(_stage_then_abort, backend="aot_eager", fullgraph=True)
    with pytest.raises(ValueError, match="must not overlap"):
        compiled_stage_abort(fb_src, fb_dst, valid, limits, dummy)
    assert bool((ov_mask.snapshot == -123.0).all())
    assert not pm._is_snapshot_staged(ov_mask._stage_handle, ov_mask.snapshot)
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_mask()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        compiled_exec_only()

    # Successful functionalized staging of mask B onto mask A's authorized snapshot storage
    # must invalidate A's prior staging before deferred write-back overwrites A's storage.
    ov_mask.stage()
    assert pm._is_snapshot_staged(ov_mask._stage_handle, ov_mask.snapshot)
    b_wb_src = torch.full_like(src, 77.0)
    b_wb_mask = pm.PreparedProbabilityMask(b_wb_src, b_wb_src, valid, limits, dummy, limit_offset=0, outputs=(b_wb_src,))
    assert b_wb_mask.snapshot is not None
    b_wb_mask.kernel = _FakePreparedKernel(
        pm._mask_probabilities, (b_wb_mask.snapshot, b_wb_src, valid, limits, dummy), (6, 1, 1), {}
    )
    b_wb_mask._prepared_limit_offset = 0
    b_wb_mask._prepared_operands = (b_wb_src, b_wb_src, valid, limits, dummy, b_wb_mask.snapshot)
    b_wb_mask.prepared = True
    b_wb_mask.snapshot.set_(ov_mask.snapshot)
    torch._dynamo.reset()
    compiled_b_stage = torch.compile(lambda: (b_wb_mask.stage(), b_wb_mask.snapshot)[-1], backend="aot_eager", fullgraph=True)
    compiled_b_stage()
    assert bool((ov_mask.snapshot == 77.0).all())
    assert not pm._is_snapshot_staged(ov_mask._stage_handle, ov_mask.snapshot)
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_mask()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        compiled_exec_only()
    assert torch.equal(ov_d, ov_d_before)
    ov_mask.snapshot.set_(torch.empty_like(src))

    # Cross-instance staging leak rejection: staging mask B must not authorize mask A after A.snapshot.set_(B.snapshot).
    b_src = torch.full_like(src, 9.0)
    b_mask = pm.PreparedProbabilityMask(b_src, b_src, valid, limits, dummy, limit_offset=0, outputs=(b_src,))
    assert b_mask.snapshot is not None
    b_mask.kernel = _FakePreparedKernel(
        pm._mask_probabilities, (b_mask.snapshot, b_src, valid, limits, dummy), (6, 1, 1), {}
    )
    b_mask._prepared_limit_offset = 0
    b_mask._prepared_operands = (b_src, b_src, valid, limits, dummy, b_mask.snapshot)
    b_mask.prepared = True
    b_mask.stage()
    ov_mask.snapshot.set_(b_mask.snapshot)
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        compiled_exec_only()
    assert torch.equal(ov_d, ov_d_before)

    # Same-instance superseded storage rejection: re-staging on new storage retires older still-live staged storage.
    ov_mask.stage()
    old_live_snap = ov_mask.snapshot.detach().clone()
    ov_mask.snapshot.set_(old_live_snap)
    ov_mask.stage()
    fresh_live_snap = torch.empty_like(ov_mask.snapshot)
    ov_mask.snapshot.set_(fresh_live_snap)
    ov_mask.stage()
    ov_mask.snapshot.set_(old_live_snap)
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_mask()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        compiled_exec_only()
    assert torch.equal(ov_d, ov_d_before)

    # Same-trace snapshot storage replacement between stage() and __call__() must fail closed.
    def _rebind_mid_trace(rep):
        ov_mask.stage()
        ov_mask.snapshot.set_(rep)
        ov_mask()
        return ov_d

    gm_rebind = make_fx(_rebind_mid_trace, tracing_mode="real")
    with pytest.raises(RuntimeError, match="requires stage"):
        gm_rebind(torch.full_like(ov_mask.snapshot, -66.0))
    assert torch.equal(ov_d, ov_d_before)

    # Traced stage() validates source shape AND control operands BEFORE snapshot.copy_(source),
    # and a failed compiled restage must revoke prior staging authorization until a subsequent stage().
    ov_mask.stage()
    assert pm._is_snapshot_staged(ov_mask._stage_handle, ov_mask.snapshot)
    gm_stage = make_fx(lambda: (ov_mask.stage(), ov_mask.snapshot)[-1], tracing_mode="real")()
    ov_mask.snapshot.fill_(-123.0)
    ov_s.resize_(1, 1, 16)
    with pytest.raises(ValueError, match="source must be contiguous float32 with shape"):
        gm_stage()
    assert bool((ov_mask.snapshot == -123.0).all())
    ov_s.resize_(2, 3, 16)
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_mask()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        compiled_exec_only()
    ov_mask.stage()
    ov_mask.snapshot.fill_(-123.0)
    valid.resize_(1)
    with pytest.raises(ValueError, match="valid must be contiguous bool"):
        gm_stage()
    assert bool((ov_mask.snapshot == -123.0).all())
    valid.resize_(2)
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_mask()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        compiled_exec_only()

    # Failed torch.compile restaging (Dynamo guard miss + fake retracing) AND failed bound-identity
    # check in stage() must revoke prior authorization so restoring operands does not re-enable stale snapshot.
    ov_mask.stage()
    ov_s.resize_(1, 1, 16)
    with pytest.raises((ValueError, RuntimeError), match="source must be contiguous float32 with shape"):
        compiled_stage_only()
    ov_s.resize_(2, 3, 16)
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_mask()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        compiled_exec_only()

    ov_mask.stage()
    orig_valid = ov_mask.valid
    ov_mask.valid = torch.ones_like(orig_valid)
    with pytest.raises(RuntimeError, match="operands changed after prepare"):
        ov_mask.stage()
    ov_mask.valid = orig_valid
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_mask()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="requires stage"):
        compiled_exec_only()

    # Replacing a bound operand after prepare() must fail closed during compilation
    # and revoke prior staging authorization cleanly without graph breaks.
    ov_mask.stage()
    orig_dst = ov_mask.destination
    ov_mask.destination = torch.empty_like(orig_dst)
    torch._dynamo.reset()
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="operands changed after prepare"):
        torch.compile(lambda: (ov_mask.stage(), ov_mask(), ov_mask.destination)[-1], backend="aot_eager", fullgraph=True)()
    ov_mask.destination = orig_dst
    with pytest.raises(RuntimeError, match="requires stage"):
        ov_mask()

    # Same-trace make_fx (fake mode): a failed restaging attempt must revoke prior proxy
    # staging authorization so restoring the control operand does not re-enable stale staging.
    def _failed_restage_same_trace():
        ov_mask.stage()
        saved_valid = ov_mask.valid
        ov_mask.valid = torch.ones_like(saved_valid)
        try:
            ov_mask.stage()
        except RuntimeError:
            pass
        finally:
            ov_mask.valid = saved_valid
        ov_mask()
        return ov_d

    with pytest.raises(RuntimeError, match="requires stage"):
        make_fx(_failed_restage_same_trace, tracing_mode="fake", _allow_non_fake_inputs=True)()


class _AotDisjointHolder:
    def __init__(self, fill_value: float):
        self.source = torch.full((2, 3, 16), fill_value, dtype=torch.float32)
        self.destination = torch.empty_like(self.source)
        self.valid = torch.ones((2,), dtype=torch.bool)
        self.limits = torch.full((2,), 3, dtype=torch.int32)
        self.dummy = torch.zeros((16,), dtype=torch.float32)
        self.mask = pm.PreparedProbabilityMask(
            self.source,
            self.destination,
            self.valid,
            self.limits,
            self.dummy,
            limit_offset=1,
            outputs=(self.destination,),
        )
        self.mask.kernel = _FakePreparedKernel(
            pm._mask_probabilities,
            (self.source, self.destination, self.valid, self.limits, self.dummy),
            (6, 1, 1),
            {},
        )
        self.mask._prepared_limit_offset = 1
        self.mask._prepared_operands = (
            self.source,
            self.destination,
            self.valid,
            self.limits,
            self.dummy,
            None,
        )
        self.mask.prepared = True

    def __call__(self):
        self.mask.run_disjoint(self.source, self.destination, self.valid, self.limits, self.dummy)
        return self.destination


class _AotOverlapHolder:
    def __init__(self, base_value: float):
        numel = 2 * 3 * 16
        self._raw = torch.zeros(numel + 16, dtype=torch.float32)
        self.source = self._raw[:numel].view(2, 3, 16)
        self.source.copy_(torch.arange(numel, dtype=torch.float32).view(2, 3, 16) + base_value)
        self.expected = self.source.clone()
        self.destination = self._raw[16 : 16 + numel].view(2, 3, 16)
        self.valid = torch.ones((2,), dtype=torch.bool)
        self.limits = torch.full((2,), 3, dtype=torch.int32)
        self.dummy = torch.zeros((16,), dtype=torch.float32)
        self.mask = pm.PreparedProbabilityMask(
            self.source,
            self.destination,
            self.valid,
            self.limits,
            self.dummy,
            limit_offset=1,
            outputs=(self.destination,),
        )
        assert self.mask.snapshot is not None
        self.mask.kernel = _FakePreparedKernel(
            pm._mask_probabilities,
            (self.mask.snapshot, self.destination, self.valid, self.limits, self.dummy),
            (6, 1, 1),
            {},
            on_call=lambda: self.destination.copy_(self.mask.snapshot),
        )
        self.mask._prepared_limit_offset = 1
        self.mask._prepared_operands = (
            self.source,
            self.destination,
            self.valid,
            self.limits,
            self.dummy,
            self.mask.snapshot,
        )
        self.mask.prepared = True

    def __call__(self):
        self.mask.stage()
        self.mask()
        return self.destination


def test_aot_forward_guard_sharing_across_instances_and_staging_histories(monkeypatch):
    from ignition.preparation.aot import aot_forward

    def _copy_launch(_kernel, _compiled, args, _grid, **_options):
        s, d, _v, _l, _dum = args
        d.copy_(s)

    monkeypatch.setattr(pm, "launch_triton", _copy_launch)

    # 1) Distinct run_disjoint holders share one aot_forward artifact cleanly.
    torch._dynamo.reset()
    r0 = _AotDisjointHolder(1.5)
    r1 = _AotDisjointHolder(4.25)
    compiled_disjoint = aot_forward(r0)
    assert compiled_disjoint.guard_check(r0)
    assert compiled_disjoint.guard_check(r1)
    compiled_disjoint(r0)
    compiled_disjoint(r1)
    assert torch.equal(r0.destination, r0.source)
    assert torch.equal(r1.destination, r1.source)

    # 2) Distinct overlapping stage() + __call__() holders with DIFFERENT eager staging histories
    # share one aot_forward artifact cleanly, and shifted-overlap output proves snapshot staging ran.
    torch._dynamo.reset()
    o0 = _AotOverlapHolder(10.0)
    o1 = _AotOverlapHolder(100.0)
    o0.mask.stage()  # o0 snapshot is staged eagerly while o1 snapshot is unstaged
    assert pm._is_snapshot_staged(o0.mask._stage_handle, o0.mask.snapshot)
    assert not pm._is_snapshot_staged(o1.mask._stage_handle, o1.mask.snapshot)
    compiled_overlap = aot_forward(o0)
    assert compiled_overlap.guard_check(o0)
    assert compiled_overlap.guard_check(o1)
    compiled_overlap(o0)
    compiled_overlap(o1)
    assert torch.equal(o0.destination, o0.expected)
    assert torch.equal(o1.destination, o1.expected)
    # Each holder's OWN dynamic _stage_handle must authorize its own snapshot (no baked handle),
    # and neither holder's handle may authorize the other holder's snapshot.
    assert o0.mask._stage_handle != o1.mask._stage_handle
    assert pm._is_snapshot_staged(o0.mask._stage_handle, o0.mask.snapshot)
    assert pm._is_snapshot_staged(o1.mask._stage_handle, o1.mask.snapshot)
    assert not pm._is_snapshot_staged(o0.mask._stage_handle, o1.mask.snapshot)
    assert not pm._is_snapshot_staged(o1.mask._stage_handle, o0.mask.snapshot)

    # Failed symbolic retracing (aot_forward with unbacked _stage_handle u0) must revoke ONLY
    # the failing owner's prior staging authorization without specializing u0 and WITHOUT
    # revoking an independently staged unrelated owner (o1), across Python prechecks, bound-
    # identity mismatches, AND custom-op fake storage-overlap rejections.
    def _reset_holder(holder: _AotOverlapHolder, base: float) -> None:
        holder._raw.copy_(torch.arange(holder.source.numel() + 16, dtype=torch.float32) + base)
        holder.expected = holder.source.clone()

    _reset_holder(o0, 10.0)
    _reset_holder(o1, 100.0)
    o0.mask.stage()
    o1.mask.stage()
    assert pm._is_snapshot_staged(o0.mask._stage_handle, o0.mask.snapshot)
    assert pm._is_snapshot_staged(o1.mask._stage_handle, o1.mask.snapshot)
    o0.source.resize_(1, 1, 16)
    with pytest.raises((ValueError, RuntimeError), match="source must be contiguous float32 with shape"):
        aot_forward(o0)
    o0.source.resize_(2, 3, 16)
    assert not pm._is_snapshot_staged(o0.mask._stage_handle, o0.mask.snapshot)
    with pytest.raises(RuntimeError, match="requires stage"):
        o0.mask()
    assert pm._is_snapshot_staged(o1.mask._stage_handle, o1.mask.snapshot)
    o1.mask()
    assert torch.equal(o1.destination, o1.expected)

    _reset_holder(o0, 10.0)
    _reset_holder(o1, 100.0)
    o0.mask.stage()
    o1.mask.stage()
    saved_valid = o0.mask.valid
    o0.mask.valid = torch.ones_like(saved_valid)
    with pytest.raises((RuntimeError, torch._dynamo.exc.TorchRuntimeError), match="operands changed after prepare"):
        aot_forward(o0)
    o0.mask.valid = saved_valid
    assert not pm._is_snapshot_staged(o0.mask._stage_handle, o0.mask.snapshot)
    with pytest.raises(RuntimeError, match="requires stage"):
        o0.mask()
    assert pm._is_snapshot_staged(o1.mask._stage_handle, o1.mask.snapshot)
    o1.mask()
    assert torch.equal(o1.destination, o1.expected)

    # Custom-op fake storage-overlap failure (snapshot rebound via set_(source)) under symbolic
    # aot_forward(o0) must revoke ONLY o0 (so restoring mutated old_snap fails closed) while
    # leaving independently staged o1 authorized and executable.
    _reset_holder(o0, 10.0)
    _reset_holder(o1, 100.0)
    o0.mask.stage()
    o1.mask.stage()
    o0_old_snap = o0.mask.snapshot.detach()
    _o0_keepalive = o0_old_snap.untyped_storage()
    o0.mask.snapshot.set_(o0.source)
    with pytest.raises((ValueError, RuntimeError), match="snapshot must not overlap source"):
        aot_forward(o0)
    o0_old_snap.fill_(-123.0)
    o0.mask.snapshot.set_(o0_old_snap)
    assert not pm._is_snapshot_staged(o0.mask._stage_handle, o0.mask.snapshot)
    with pytest.raises(RuntimeError, match="requires stage"):
        o0.mask()
    assert pm._is_snapshot_staged(o1.mask._stage_handle, o1.mask.snapshot)
    o1.mask()
    assert torch.equal(o1.destination, o1.expected)
    del _o0_keepalive

    # Destination-control overlap (dummy rebound onto destination storage) under symbolic
    # aot_forward(o0) must also revoke ONLY o0 while leaving independently staged o1 executable.
    _reset_holder(o0, 10.0)
    _reset_holder(o1, 100.0)
    o0.mask.stage()
    o1.mask.stage()
    o0_old_dummy = o0.mask.dummy.detach()
    _o0_dummy_keepalive = o0_old_dummy.untyped_storage()
    o0.mask.dummy.set_(o0.destination[1, 2])
    with pytest.raises((ValueError, RuntimeError), match="destination must not overlap read operands"):
        aot_forward(o0)
    o0.mask.dummy.set_(o0_old_dummy)
    o0.mask.snapshot.fill_(-123.0)
    assert not pm._is_snapshot_staged(o0.mask._stage_handle, o0.mask.snapshot)
    with pytest.raises(RuntimeError, match="requires stage"):
        o0.mask()
    assert pm._is_snapshot_staged(o1.mask._stage_handle, o1.mask.snapshot)
    o1.mask()
    assert torch.equal(o1.destination, o1.expected)
    del _o0_dummy_keepalive
    assert compiled_overlap.guard_check(o0)
    assert compiled_overlap.guard_check(o1)
    # Collecting a cyclic mask holder while _STAGED_LOCK is already held on the same thread must not deadlock.
    import gc
    import threading

    dropped = _AotOverlapHolder(50.0)
    dropped.mask.stage()
    dropped_handle = dropped.mask._stage_handle
    del dropped
    done = threading.Event()

    def _collect_under_lock():
        with pm._STAGED_LOCK:
            gc.collect()
        done.set()

    worker = threading.Thread(target=_collect_under_lock, daemon=True)
    worker.start()
    worker.join(timeout=5.0)
    assert done.is_set() and not worker.is_alive()
    assert dropped_handle not in pm._STAGED_BY_OWNER
    # Mutating a bound operand on o1 must invalidate guard_check.
    o1.mask.destination = torch.empty_like(o1.destination)
    assert not compiled_overlap.guard_check(o1)


def _run_interpreted_extreme_limits() -> None:
    for limits_dtype, min_limit, max_limit in (
        (torch.int32, -(1 << 31), (1 << 31) - 1),
        (torch.int64, -(1 << 63), (1 << 63) - 1),
    ):
        batch, cols, vocab = 5, 3, 16
        source = torch.arange(batch * cols * vocab, dtype=torch.float32).view(batch, cols, vocab) + 1.0
        valid = torch.tensor([True, True, True, True, False], dtype=torch.bool)
        limits = torch.tensor([min_limit, 0, 2, max_limit, max_limit], dtype=limits_dtype)
        dummy = torch.full((vocab,), -9.0, dtype=torch.float32)
        dummy[0] = 1.0
        grid = (batch * cols, 1)

        # With LIMIT_OFFSET=1:
        # row 0 (INT_MIN): 0 columns admitted (must not underflow and wrap positive)
        # row 1 (0): 0 columns admitted
        # row 2 (2): col 0 admitted (0 + 1 < 2), cols 1..2 masked
        # row 3 (INT_MAX): all 3 columns admitted
        # row 4 (valid=False): 0 columns admitted
        admitted = torch.zeros((batch, cols), dtype=torch.bool)
        admitted[2, 0] = True
        admitted[3, :] = True
        expected = torch.where(admitted[:, :, None], source, dummy[None, None, :])

        dst = torch.full_like(source, float("nan"))
        pm._mask_probabilities[grid](
            source,
            dst,
            valid,
            limits,
            dummy,
            COLUMNS=cols,
            VOCAB=vocab,
            LIMITED=True,
            LIMIT_OFFSET=1,
            BLOCK=16,
        )
        assert torch.equal(dst, expected), f"_mask_probabilities failed for {limits_dtype}"

        inv_buf = source.clone()
        pm._mask_invalid_probabilities[grid](
            inv_buf,
            valid,
            limits,
            dummy,
            COLUMNS=cols,
            VOCAB=vocab,
            LIMITED=True,
            LIMIT_OFFSET=1,
            BLOCK=16,
        )
        assert torch.equal(inv_buf, expected), f"_mask_invalid_probabilities failed for {limits_dtype}"

        inp_buf = source.clone()
        pm._mask_probabilities_inplace[grid](
            inp_buf,
            valid,
            limits,
            COLUMNS=cols,
            VOCAB=vocab,
            LIMITED=True,
            LIMIT_OFFSET=1,
            BLOCK=16,
        )
        onehot = torch.zeros((vocab,), dtype=torch.float32)
        onehot[0] = 1.0
        expected_inplace = torch.where(admitted[:, :, None], source, onehot[None, None, :])
        assert torch.equal(inp_buf, expected_inplace), f"_mask_probabilities_inplace failed for {limits_dtype}"


def test_mask_kernels_interpreted_int32_min_and_int64_min_limits():
    if os.environ.get("TRITON_INTERPRET") == "1":
        _run_interpreted_extreme_limits()
        return
    repo_root = str(Path(__file__).resolve().parents[2])
    prior = os.environ.get("PYTHONPATH")
    py_path = f"{repo_root}{os.pathsep}{prior}" if prior else repo_root
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "interpreted"],
        check=True,
        timeout=120,
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            TRITON_INTERPRET="1",
            OMP_NUM_THREADS="1",
            PYTHONPATH=py_path,
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "interpreted":
        _run_interpreted_extreme_limits()
