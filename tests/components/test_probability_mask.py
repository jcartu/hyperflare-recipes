# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX, CPU contract, FakeTensor, and interpreter tests for PreparedProbabilityMask."""

from __future__ import annotations

import gc
import os
import weakref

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
    # pool[::3] has 4*16=64 elements so a naive contiguous numel span [0, 64) misses src [64, 160),
    # while true strided rows 6 and 9 overlap src.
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
    dev = torch.device("cuda:1")
    active_device_stack: list[torch.device] = []
    events: list[tuple[str, torch.device | None]] = []

    def _forbid_cuda_device(_d):
        raise AssertionError("torch.cuda.device must not be entered during FakeTensor tracing")

    class _RecordingCudaDevice:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            active_device_stack.append(self.d)

        def __exit__(self, exc_type, exc, tb):
            active_device_stack.pop()
            return False

    def _fake_prepare_triton(kernel, args, grid, **options):
        events.append(("prepare", active_device_stack[-1] if active_device_stack else None))

        def _run():
            events.append(("call", active_device_stack[-1] if active_device_stack else None))

        return _FakePreparedKernel(kernel, args, grid, options, on_call=_run)

    def _fake_launch_triton(*_args, **_kwargs):
        events.append(("run_disjoint", active_device_stack[-1] if active_device_stack else None))

    monkeypatch.setattr(pm, "prepare_triton", _fake_prepare_triton)
    monkeypatch.setattr(pm, "launch_triton", _fake_launch_triton)
    monkeypatch.setattr(torch.cuda, "device", _forbid_cuda_device)

    fm = FakeTensorMode()
    with fm:
        f_src = torch.empty((2, 3, 16), dtype=torch.float32, device=dev)
        f_dst = torch.empty_like(f_src)
        f_valid = torch.empty((2,), dtype=torch.bool, device=dev)
        f_dummy = torch.empty((16,), dtype=torch.float32, device=dev)
        f_mask_snap = pm.PreparedProbabilityMask(f_src, f_src, f_valid, None, f_dummy, limit_offset=0, outputs=(f_src,))
        assert isinstance(f_mask_snap.snapshot, FakeTensor) and f_mask_snap.snapshot.fake_mode is fm
        f_mask_snap.prepare()
        f_mask_active = pm.PreparedProbabilityMask(f_src, f_dst, f_valid, None, f_dummy, limit_offset=0, outputs=(f_dst,))
        assert f_mask_active.snapshot is None
        f_mask_active.prepare()
        f_mask_active()
        f_mask_active.run_disjoint(f_src, f_dst, f_valid, None, f_dummy)
    assert events == [("prepare", None), ("prepare", None), ("call", None), ("run_disjoint", None)]

    # Escaped FakeTensor on cuda:1
    events.clear()
    f_mask_esc_snap = pm.PreparedProbabilityMask(f_src, f_src, f_valid, None, f_dummy, limit_offset=0, outputs=(f_src,))
    assert isinstance(f_mask_esc_snap.snapshot, FakeTensor) and f_mask_esc_snap.snapshot.fake_mode is fm
    f_mask_esc = pm.PreparedProbabilityMask(f_src, f_dst, f_valid, None, f_dummy, limit_offset=0, outputs=(f_dst,))
    f_mask_esc.prepare()
    f_mask_esc()
    f_mask_esc.run_disjoint(f_src, f_dst, f_valid, None, f_dummy)
    assert events == [("prepare", None), ("call", None), ("run_disjoint", None)]

    # Python FunctionalTensor and C++ FunctionalTensorWrapper around escaped FakeTensor on cuda:1
    events.clear()
    with FunctionalTensorMode():
        pf_src = FunctionalTensor.to_functional(f_src)
        pf_dst = FunctionalTensor.to_functional(f_dst)
        pf_valid = FunctionalTensor.to_functional(f_valid)
        pf_dummy = FunctionalTensor.to_functional(f_dummy)
        f_mask_esc.run_disjoint(pf_src, pf_dst, pf_valid, None, pf_dummy)
    cf_src = torch._to_functional_tensor(f_src)
    cf_dst = torch._to_functional_tensor(f_dst)
    cf_valid = torch._to_functional_tensor(f_valid)
    cf_dummy = torch._to_functional_tensor(f_dummy)
    f_mask_esc.run_disjoint(cf_src, cf_dst, cf_valid, None, cf_dummy)
    assert events == [("run_disjoint", None), ("run_disjoint", None)]

    # Dynamo compiling DOES enter and exit torch.cuda.device cleanly and invokes _guard_storage.
    events.clear()
    guard_calls: list[tuple] = []
    monkeypatch.setattr(pm, "_guard_storage", lambda *a: guard_calls.append(a))
    monkeypatch.setattr(torch.cuda, "device", _RecordingCudaDevice)
    monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", lambda: True)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    f_mask_esc()
    f_mask_esc.run_disjoint(f_src, f_dst, f_valid, None, f_dummy)
    assert events == [("call", dev), ("run_disjoint", dev)]
    assert len(guard_calls) == 2
    assert not active_device_stack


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

    # Non-empty CPU mask rejects prepare() and MUST remain unprepared so __call__()/run_disjoint() fail closed.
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
        # Simulate speculation.py release_scratch()
        m.source = m.destination = None
        m.kernel.args = ()
        with pytest.raises(RuntimeError, match="source is unavailable"):
            m.stage()
        with pytest.raises(RuntimeError, match="use run_disjoint"):
            m()
        # run_disjoint still works on valid disjoint operands...
        m.run_disjoint(f_src, f_dst, f_valid, f_limits, f_dummy)
        # ...and rejects overlapping source/destination, wrong limits presence, wrong limits dtype, wrong shape.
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
        # Re-calling prepare() after release_scratch() must clear stale prepared/kernel state before raising.
        with pytest.raises(RuntimeError, match="unavailable for prepare"):
            m.prepare()
        assert m.prepared is False
        assert m.kernel is None
        with pytest.raises(RuntimeError, match="prepare\\(\\)"):
            m.run_disjoint(f_src, f_dst, f_valid, f_limits, f_dummy)


def test_run_disjoint_make_fx_inductor_and_bound_mutation_guards(monkeypatch):
    launched: list[int] = []
    monkeypatch.setattr(pm, "prepare_triton", lambda k, a, g, **o: _FakePreparedKernel(k, a, g, o))
    monkeypatch.setattr(pm, "launch_triton", lambda *_a, **_kw: launched.append(1))

    # 1) A cuda:0-prepared make_fx graph must reject rebinding all operands onto CPU.
    with FakeTensorMode():
        dev = torch.device("cuda:0")
        f_src = torch.empty((1, 2, 16), dtype=torch.float32, device=dev)
        f_dst = torch.empty((1, 2, 16), dtype=torch.float32, device=dev)
        f_valid = torch.empty((1,), dtype=torch.bool, device=dev)
        f_limits = torch.empty((1,), dtype=torch.int32, device=dev)
        f_dummy = torch.empty((16,), dtype=torch.float32, device=dev)
        cuda_mask = pm.PreparedProbabilityMask(f_src, f_dst, f_valid, f_limits, f_dummy, limit_offset=0, outputs=(f_dst,))
        cuda_mask.prepare()

        def _traced_cuda(s, d, v, lim, dum):
            cuda_mask.run_disjoint(s, d, v, lim, dum)
            return d

        gm_cuda = make_fx(_traced_cuda, tracing_mode="fake")(f_src, f_dst, f_valid, f_limits, f_dummy)

    guards = [n for n in gm_cuda.graph.nodes if n.target is torch.ops.flare.probability_mask_guard_storage.default]
    assert len(guards) == 1

    pool = torch.arange(48, dtype=torch.float32)
    overlap_src = pool[:32].view(1, 2, 16)
    overlap_dst = pool[16:48].view(1, 2, 16)
    disjoint_dst = torch.full((1, 2, 16), -5.0, dtype=torch.float32)
    r_valid = torch.ones((1,), dtype=torch.bool)
    r_limits = torch.tensor([2], dtype=torch.int32)
    r_dummy = torch.zeros((16,), dtype=torch.float32)
    with pytest.raises(ValueError, match="must reside on cuda:0"):
        gm_cuda(overlap_src, disjoint_dst, r_valid, r_limits, r_dummy)

    # 2) CPU-contract make_fx AND Inductor-compiled run_disjoint reject partial overlap, wrong shape,
    # wrong dtype, and lazy-negated source/destination before mutating storage, while accepting disjoint CPU inputs.
    cpu_mask = pm.PreparedProbabilityMask(overlap_src, disjoint_dst, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(disjoint_dst,))
    cpu_mask.prepared = True
    cpu_mask._prepared_limit_offset = 0
    cpu_mask.kernel = None

    def _traced_cpu(s, d, v, lim, dum):
        cpu_mask.run_disjoint(s, d, v, lim, dum)
        return d

    gm_cpu = make_fx(_traced_cpu, tracing_mode="fake")(overlap_src, disjoint_dst, r_valid, r_limits, r_dummy)
    with pytest.raises(ValueError, match="must not overlap"):
        gm_cpu(overlap_src, overlap_dst, r_valid, r_limits, r_dummy)
    with pytest.raises(ValueError, match="destination must be contiguous float32 with shape"):
        gm_cpu(overlap_src, torch.empty(1, dtype=torch.float32), r_valid, r_limits, r_dummy)
    with pytest.raises(ValueError, match="limits dtype"):
        gm_cpu(overlap_src, disjoint_dst, r_valid, torch.tensor([2], dtype=torch.int64), r_dummy)
    with pytest.raises(ValueError, match="lazy negated or conjugated"):
        gm_cpu(overlap_src, torch._neg_view(disjoint_dst), r_valid, r_limits, r_dummy)
    with pytest.raises(ValueError, match="lazy negated or conjugated"):
        gm_cpu(torch._neg_view(overlap_src), disjoint_dst, r_valid, r_limits, r_dummy)
    gm_cpu(overlap_src, disjoint_dst, r_valid, r_limits, r_dummy)

    for backend in ("aot_eager", "inductor"):
        torch._dynamo.reset()
        compiled_cpu = torch.compile(_traced_cpu, backend=backend, fullgraph=True)
        compiled_cpu(overlap_src, disjoint_dst, r_valid, r_limits, r_dummy)
        with pytest.raises(ValueError, match="must not overlap"):
            compiled_cpu(overlap_src, overlap_dst, r_valid, r_limits, r_dummy)
        with pytest.raises(ValueError, match="must not overlap"):
            compiled_cpu(overlap_src, torch.from_dlpack(overlap_src), r_valid, r_limits, r_dummy)
        with pytest.raises((ValueError, torch._dynamo.exc.TorchRuntimeError), match="lazy negated or conjugated"):
            compiled_cpu(overlap_src, torch._neg_view(disjoint_dst), r_valid, r_limits, r_dummy)
        with pytest.raises((ValueError, torch._dynamo.exc.TorchRuntimeError), match="lazy negated or conjugated"):
            compiled_cpu(torch._neg_view(overlap_src), disjoint_dst, r_valid, r_limits, r_dummy)
    assert (disjoint_dst == -5.0).all()

    # 3) Bound eager prepare(), stage(), and __call__() reject views mutated into partial overlap,
    # shrunken backing storage, mutated source shapes before snapshot staging, and newly overlapping workspace outputs.
    mut_pool = torch.zeros((2, 32), dtype=torch.float32)
    b_src = mut_pool[0].view(1, 2, 16)
    b_dst = mut_pool[1].view(1, 2, 16)
    b_mask = pm.PreparedProbabilityMask(b_src, b_dst, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(b_dst,))
    assert b_mask.snapshot is None
    b_mask.prepared = True
    b_mask._prepared_limit_offset = 0
    b_mask._prepared_operands = (b_mask.source, b_mask.destination, b_mask.valid, b_mask.limits, b_mask.dummy, b_mask.snapshot)
    b_mask.kernel = _FakePreparedKernel(pm._mask_probabilities, (b_src, b_dst, r_valid, r_limits, r_dummy), (2, 1, 1), {})
    b_dst.as_strided_(b_src.shape, b_src.stride(), storage_offset=4)
    with pytest.raises(ValueError, match="must not overlap"):
        b_mask()
    with pytest.raises(ValueError, match="must not overlap"):
        b_mask.prepare()
    assert b_mask.prepared is False
    assert b_mask.kernel is None

    # Shrunken backing storage via untyped_storage().resize_() must fail closed before staging or launch.
    shrunk_dst = torch.zeros((1, 2, 16), dtype=torch.float32)
    shrunk_dst.untyped_storage().resize_(16)
    with pytest.raises(ValueError, match="exceeds its backing storage bounds"):
        pm.PreparedProbabilityMask(overlap_src, shrunk_dst, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(shrunk_dst,))
    with pytest.raises(ValueError, match="exceeds its backing storage bounds"):
        gm_cpu(overlap_src, shrunk_dst, r_valid, r_limits, r_dummy)

    # Snapshot stage() rejects a source mutated to a broadcasting shape, shrunken source storage in prepare(),
    # and control operands aliased onto snapshot.
    snap_src = torch.ones((2, 3, 16), dtype=torch.float32)
    snap_dummy = torch.zeros((16,), dtype=torch.float32)
    snap_dummy[0] = 1.0
    snap_mask = pm.PreparedProbabilityMask(
        snap_src, snap_src, torch.ones((2,), dtype=torch.bool), None, snap_dummy, limit_offset=0, outputs=(snap_src,)
    )
    assert snap_mask.snapshot is not None
    snap_src.as_strided_((1, 3, 16), snap_src.stride())
    with pytest.raises(ValueError, match="must be contiguous float32 with shape"):
        snap_mask.stage()

    # Shrunken original source on snapshot path must fail in prepare().
    snap_src2 = torch.ones((2, 3, 16), dtype=torch.float32)
    snap_dst2 = torch.empty_like(snap_src2)
    snap_mask2 = pm.PreparedProbabilityMask(
        snap_src2, snap_dst2, torch.ones((2,), dtype=torch.bool), None, snap_dummy, limit_offset=0, outputs=(snap_src2,)
    )
    assert snap_mask2.snapshot is not None
    snap_src2.untyped_storage().resize_(16)
    with pytest.raises(ValueError, match="exceeds its backing storage bounds"):
        snap_mask2.prepare()

    # Control operand or destination mutated to alias snapshot must fail in prepare() and stage().
    ctrl_src = torch.ones((1, 1, 16), dtype=torch.float32)
    ctrl_dst = torch.empty_like(ctrl_src)
    ctrl_dummy = torch.zeros((16,), dtype=torch.float32)
    ctrl_dummy[0] = 1.0
    ctrl_mask = pm.PreparedProbabilityMask(
        ctrl_src, ctrl_dst, torch.zeros((1,), dtype=torch.bool), None, ctrl_dummy, limit_offset=0, outputs=(ctrl_src,)
    )
    assert ctrl_mask.snapshot is not None
    ctrl_dst.set_(ctrl_mask.snapshot)
    with pytest.raises(ValueError, match="snapshot must not overlap workspace outputs"):
        ctrl_mask.stage()
    ctrl_dst.set_(torch.empty_like(ctrl_src))
    ctrl_dummy.set_(ctrl_mask.snapshot.view(-1))
    with pytest.raises(ValueError, match="snapshot must not overlap control operands"):
        ctrl_mask.prepare()
    with pytest.raises(ValueError, match="snapshot must not overlap control operands"):
        ctrl_mask.stage()

    # Bound operand identity drift, snapshot storage replacement via set_(), and limit_offset mutation
    # after prepare() must fail closed; prepare() inside tracing/compilation must fail closed.
    drift_src = torch.ones((1, 2, 16), dtype=torch.float32)
    drift_dst = torch.empty_like(drift_src)
    drift_mask = pm.PreparedProbabilityMask(
        drift_src, drift_dst, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(drift_dst,)
    )
    drift_mask.prepared = True
    drift_mask._prepared_limit_offset = 0
    drift_mask._prepared_operands = (
        drift_mask.source,
        drift_mask.destination,
        drift_mask.valid,
        drift_mask.limits,
        drift_mask.dummy,
        drift_mask.snapshot,
    )
    drift_mask.kernel = _FakePreparedKernel(
        pm._mask_probabilities, (drift_src, drift_dst, r_valid, r_limits, r_dummy), (2, 1, 1), {}
    )
    drift_mask.limit_offset = 1
    with pytest.raises(RuntimeError, match="limit_offset changed after prepare"):
        drift_mask()
    with pytest.raises(RuntimeError, match="limit_offset changed after prepare"):
        drift_mask.run_disjoint(drift_src, drift_dst, r_valid, r_limits, r_dummy)
    drift_mask.limit_offset = False  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="limit_offset changed after prepare"):
        drift_mask()
    drift_mask.limit_offset = 0
    # Unlimited-mask sentinel collision: binding mask.limits = mask.valid must fail closed.
    unlim_mask = pm.PreparedProbabilityMask(
        drift_src, drift_dst, r_valid, None, r_dummy, limit_offset=0, outputs=(drift_dst,)
    )
    unlim_mask.prepared = True
    unlim_mask._prepared_limit_offset = 0
    unlim_mask._prepared_operands = (
        unlim_mask.source,
        unlim_mask.destination,
        unlim_mask.valid,
        unlim_mask.limits,
        unlim_mask.dummy,
        unlim_mask.snapshot,
    )
    unlim_mask.kernel = _FakePreparedKernel(
        pm._mask_probabilities, (drift_src, drift_dst, r_valid, r_valid, r_dummy), (2, 1, 1), {}
    )
    unlim_mask.limits = r_valid
    with pytest.raises(RuntimeError, match="changed after prepare"):
        unlim_mask()
    drift_mask.source = torch.ones_like(drift_src)
    with pytest.raises(RuntimeError, match="changed after prepare"):
        drift_mask.stage()
    with pytest.raises(RuntimeError, match="changed after prepare"):
        drift_mask()
    with monkeypatch.context() as mp:
        mp.setattr(torch.compiler, "is_compiling", lambda: True)
        with pytest.raises(RuntimeError, match="must run eagerly"):
            drift_mask.prepare()

    # Replacing snapshot backing storage via set_() after stage() (eager or traced), rebinding a
    # snapshot-backed mask's source after prepare(), or rebinding a workspace output onto snapshot
    # must fail closed before launch; traced snapshot graphs must remain runnable after the
    # PreparedProbabilityMask Python owner is garbage-collected.
    staged_src = torch.ones((1, 2, 16), dtype=torch.float32)
    staged_ws_out = torch.empty_like(staged_src)
    staged_mask = pm.PreparedProbabilityMask(
        staged_src, staged_src, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(staged_src, staged_ws_out)
    )
    assert staged_mask.snapshot is not None
    staged_mask.prepared = True
    staged_mask._prepared_limit_offset = 0
    staged_mask._prepared_operands = (
        staged_mask.source,
        staged_mask.destination,
        staged_mask.valid,
        staged_mask.limits,
        staged_mask.dummy,
        staged_mask.snapshot,
    )
    staged_mask.kernel = _FakePreparedKernel(
        pm._mask_probabilities, (staged_mask.snapshot, staged_src, r_valid, r_limits, r_dummy), (2, 1, 1), {}
    )
    with pytest.raises(RuntimeError, match="requires stage"):
        staged_mask()
    # Real compiled stage(), combined stage()+__call__(), repeated stage()+__call__()+stage()+__call__(),
    # and aborted aot_eager stage()+failing-mask() must preserve snapshot storage and epilogue commit invariants.
    def _compiled_snap_stage():
        staged_mask.stage()
        return staged_mask.snapshot

    def _compiled_snap_stage_and_call():
        staged_mask.stage()
        staged_mask()
        return staged_mask.destination

    def _compiled_snap_repeat():
        staged_mask.stage()
        staged_mask()
        staged_mask.stage()
        staged_mask()
        return staged_mask.destination

    for backend in ("aot_eager", "inductor"):
        torch._dynamo.reset()
        pm._clear_staged_span(staged_mask._stage_token)
        pm._reset_staged_marker(staged_mask._staged_marker)
        compiled_snap_stage = torch.compile(_compiled_snap_stage, backend=backend, fullgraph=True)
        compiled_snap_stage()
        staged_mask()
        torch._dynamo.reset()
        pm._clear_staged_span(staged_mask._stage_token)
        pm._reset_staged_marker(staged_mask._staged_marker)
        compiled_both = torch.compile(_compiled_snap_stage_and_call, backend=backend, fullgraph=True)
        compiled_both()
        staged_mask()
        torch._dynamo.reset()
        pm._clear_staged_span(staged_mask._stage_token)
        pm._reset_staged_marker(staged_mask._staged_marker)
        compiled_repeat = torch.compile(_compiled_snap_repeat, backend=backend, fullgraph=True)
        compiled_repeat()
        staged_mask()

    # If aot_eager raises after A.stage() before epilogue copy-back, A's untouched snapshot must remain unstaged.
    abort_src = torch.ones((1, 2, 16), dtype=torch.float32)
    abort_mask_a = pm.PreparedProbabilityMask(
        abort_src, abort_src, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(abort_src,)
    )
    abort_mask_a.snapshot.zero_()
    abort_mask_a.prepared = True
    abort_mask_a._prepared_limit_offset = 0
    abort_mask_a._prepared_operands = (
        abort_mask_a.source,
        abort_mask_a.destination,
        abort_mask_a.valid,
        abort_mask_a.limits,
        abort_mask_a.dummy,
        abort_mask_a.snapshot,
    )
    abort_mask_a.kernel = _FakePreparedKernel(
        pm._mask_probabilities, (abort_mask_a.snapshot, abort_src, r_valid, r_limits, r_dummy), (2, 1, 1), {}
    )
    abort_src_b = torch.ones((1, 2, 16), dtype=torch.float32)
    abort_mask_b = pm.PreparedProbabilityMask(
        abort_src_b, abort_src_b, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(abort_src_b,)
    )
    abort_mask_b.prepared = True
    abort_mask_b._prepared_limit_offset = 0
    abort_mask_b._prepared_operands = (
        abort_mask_b.source,
        abort_mask_b.destination,
        abort_mask_b.valid,
        abort_mask_b.limits,
        abort_mask_b.dummy,
        abort_mask_b.snapshot,
    )
    abort_mask_b.kernel = _FakePreparedKernel(
        pm._mask_probabilities, (abort_mask_b.snapshot, abort_src_b, r_valid, r_limits, r_dummy), (2, 1, 1), {}
    )
    torch._dynamo.reset()

    def _aborted_stage_then_unstaged():
        abort_mask_a.stage()
        abort_mask_b()
        return abort_mask_a.snapshot

    compiled_abort = torch.compile(_aborted_stage_then_unstaged, backend="aot_eager", fullgraph=True)
    with pytest.raises(RuntimeError, match="requires stage") as held_abort:
        compiled_abort()
    assert held_abort.value is not None
    assert bool((abort_mask_a.snapshot == 0).all())
    with pytest.raises(RuntimeError, match="requires stage"):
        abort_mask_a()
    # Retaining the aborted compiled exception traceback must not poison subsequent eager staging
    # or execution, and an aborted restage after a snapshot swap must still leave the replacement unstaged.
    abort_mask_a.stage()
    abort_mask_a()
    assert held_abort.value is not None
    abort_mask_a.snapshot.set_(torch.zeros_like(abort_mask_a.snapshot))
    with pytest.raises(RuntimeError, match="requires stage") as held_abort_second:
        compiled_abort()
    assert held_abort_second.value is not None
    assert bool((abort_mask_a.snapshot == 0).all())
    with pytest.raises(RuntimeError, match="requires stage"):
        abort_mask_a()
    abort_mask_a.stage()
    abort_mask_a()
    assert held_abort_second.value is not None
    # Snapshot-backed mask must reject rebinding mask.source after prepare() and reject external snapshot reassignment.
    saved_src = staged_mask.source
    staged_mask.source = torch.full_like(staged_src, 9.0)
    with pytest.raises(RuntimeError, match="changed after prepare"):
        staged_mask.stage()
    with pytest.raises(RuntimeError, match="changed after prepare"):
        staged_mask()
    staged_mask.source = saved_src
    staged_mask.stage()
    with pytest.raises(ValueError, match="managed internally"):
        staged_mask.snapshot = torch.empty_like(staged_src)
    # Rebinding a workspace output onto snapshot after stage() must fail closed.
    staged_ws_out.set_(staged_mask.snapshot)
    with pytest.raises(ValueError, match="snapshot must not overlap workspace outputs"):
        staged_mask()
    staged_ws_out.set_(torch.empty_like(staged_src))
    staged_mask()
    # Ordinary kernel writes (__call__() and run_disjoint()) whose destination overlaps another mask's snapshot
    # (even via distinct StorageImpl from DLPack) must invalidate that mask's staged state.
    writer_src = torch.full_like(staged_src, 7.0)
    writer_dst = torch.from_dlpack(staged_mask.snapshot)
    writer_mask = pm.PreparedProbabilityMask(
        writer_src, writer_dst, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(writer_dst,)
    )
    writer_mask.prepared = True
    writer_mask._prepared_limit_offset = 0
    writer_mask._prepared_operands = (
        writer_mask.source,
        writer_mask.destination,
        writer_mask.valid,
        writer_mask.limits,
        writer_mask.dummy,
        writer_mask.snapshot,
    )
    writer_mask.kernel = _FakePreparedKernel(
        pm._mask_probabilities, (writer_src, writer_dst, r_valid, r_limits, r_dummy), (2, 1, 1), {}
    )
    staged_mask.stage()
    writer_mask()
    with pytest.raises(RuntimeError, match="requires stage"):
        staged_mask()
    staged_mask.stage()
    writer_mask.run_disjoint(writer_src, torch.from_dlpack(staged_mask.snapshot), r_valid, r_limits, r_dummy)
    with pytest.raises(RuntimeError, match="requires stage"):
        staged_mask()
    # Two prepared masks whose snapshots share physical memory (even via distinct StorageImpl from DLPack)
    # must invalidate each other's staging token when either stages.
    other_src = torch.full_like(staged_src, 5.0)
    other_mask = pm.PreparedProbabilityMask(
        other_src, other_src, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(other_src,)
    )
    other_mask.snapshot.set_(torch.from_dlpack(staged_mask.snapshot))
    other_mask.prepared = True
    other_mask._prepared_limit_offset = 0
    other_mask._prepared_operands = (
        other_mask.source,
        other_mask.destination,
        other_mask.valid,
        other_mask.limits,
        other_mask.dummy,
        other_mask.snapshot,
    )
    other_mask.kernel = _FakePreparedKernel(
        pm._mask_probabilities, (other_mask.snapshot, other_src, r_valid, r_limits, r_dummy), (2, 1, 1), {}
    )
    other_mask.stage()
    with pytest.raises(RuntimeError, match="requires stage"):
        staged_mask()
    staged_mask.stage()
    with pytest.raises(RuntimeError, match="requires stage"):
        other_mask()
    # Storage ABA (staging A, swapping to B and staging B, then swapping back to A) must fail closed
    # both while B remains alive and after B is garbage-collected.
    aba_old = staged_mask.snapshot.detach().clone()
    staged_mask.snapshot.set_(aba_old)
    staged_mask.stage()
    aba_new = torch.empty_like(aba_old)
    staged_mask.snapshot.set_(aba_new)
    staged_mask.source.fill_(9.0)
    staged_mask.stage()
    staged_mask.snapshot.set_(aba_old)
    with pytest.raises(RuntimeError, match="snapshot storage changed after stage"):
        staged_mask()
    del aba_new
    gc.collect()
    with pytest.raises(RuntimeError, match="requires stage"):
        staged_mask()
    # Shifting snapshot offset within the same backing storage after stage() must fail closed.
    snap_pool = torch.zeros((64,), dtype=torch.float32)
    staged_mask.snapshot.set_(snap_pool.untyped_storage(), 0, (1, 2, 16), (32, 16, 1))
    staged_mask.stage()
    staged_mask.snapshot.set_(snap_pool.untyped_storage(), 16, (1, 2, 16), (32, 16, 1))
    with pytest.raises(RuntimeError, match="snapshot storage changed after stage"):
        staged_mask()
    with monkeypatch.context() as mp:
        mp.setattr(torch.compiler, "is_compiling", lambda: True)
        with pytest.raises(RuntimeError, match="snapshot storage changed after stage"):
            staged_mask()
    # Replacing snapshot storage via set_() must fail closed in both eager and compiled/traced __call__().
    staged_mask.stage()
    staged_mask.snapshot.set_(torch.zeros_like(staged_mask.snapshot))
    with pytest.raises(RuntimeError, match="snapshot storage changed after stage"):
        staged_mask()
    with monkeypatch.context() as mp:
        mp.setattr(torch.compiler, "is_compiling", lambda: True)
        with pytest.raises(RuntimeError, match="snapshot storage changed after stage"):
            staged_mask()
    # Clearing source to None permanently marks the mask released so rebinding source + prepare()/stage()/__call__()
    # cannot silently drop workspace overlap protection.
    rel_src = torch.ones((1, 2, 16), dtype=torch.float32)
    rel_dst = torch.empty_like(rel_src)
    rel_ws = torch.empty_like(rel_src)
    rel_mask = pm.PreparedProbabilityMask(rel_src, rel_dst, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(rel_ws,))
    rel_mask.source = None
    rel_mask.source = rel_ws
    with pytest.raises(RuntimeError, match="unavailable"):
        rel_mask.prepare()
    with pytest.raises(RuntimeError, match="unavailable"):
        rel_mask.stage()
    staged_mask.source = None
    staged_mask.source = torch.full_like(staged_src, 9.0)
    with pytest.raises(RuntimeError, match="unavailable"):
        staged_mask.stage()
    with pytest.raises(RuntimeError, match="unavailable"):
        staged_mask()

    # Traced snapshot graph stays runnable after the PreparedProbabilityMask owner is garbage-collected,
    # and releases staged-storage registry entries when the graph itself is collected.
    def _build_gc_graph():
        gc_src = torch.ones((1, 2, 16), dtype=torch.float32)
        gc_mask = pm.PreparedProbabilityMask(
            gc_src, gc_src, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(gc_src,)
        )
        gc_mask.prepared = True
        gc_mask._prepared_limit_offset = 0
        gc_mask._prepared_operands = (
            gc_mask.source,
            gc_mask.destination,
            gc_mask.valid,
            gc_mask.limits,
            gc_mask.dummy,
            gc_mask.snapshot,
        )
        gc_mask.kernel = _FakePreparedKernel(
            pm._mask_probabilities, (gc_mask.snapshot, gc_src, r_valid, r_limits, r_dummy), (2, 1, 1), {}
        )
        return (
            make_fx(lambda: (gc_mask.stage(), gc_mask(), gc_mask.destination)[-1], tracing_mode="real")(),
            gc_mask._stage_token,
        )

    gm_gc, gc_stage_token = _build_gc_graph()
    gm_gc()
    gc.collect()
    gm_gc()
    assert gc_stage_token in pm._STAGED_SPANS
    del gm_gc
    gc.collect()
    assert gc_stage_token not in pm._STAGED_SPANS
    assert gc_stage_token not in pm._STAGED_TRANSIENT_SPANS
    assert gc_stage_token not in pm._STAGED_FINALIZERS
    assert gc_stage_token not in pm._STAGED_TRANSIENT_FINALIZERS

    # Failed traced copy_() must not leave leaked entries in _PENDING_STAGED_SPANS once collected.
    def _build_failed_copy_graph():
        with torch.inference_mode():
            inf_src = torch.ones((1, 2, 16), dtype=torch.float32)
            inf_mask = pm.PreparedProbabilityMask(
                inf_src, inf_src, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(inf_src,)
            )
            inf_mask.prepared = True
            inf_mask._prepared_limit_offset = 0
            inf_mask._prepared_operands = (
                inf_mask.source,
                inf_mask.destination,
                inf_mask.valid,
                inf_mask.limits,
                inf_mask.dummy,
                inf_mask.snapshot,
            )
            inf_mask.kernel = _FakePreparedKernel(
                pm._mask_probabilities, (inf_mask.snapshot, inf_src, r_valid, r_limits, r_dummy), (2, 1, 1), {}
            )
            gm_fail = make_fx(lambda: (inf_mask.stage(), inf_mask.snapshot)[-1], tracing_mode="real")()
            return gm_fail, inf_mask._stage_token

    gm_fail, fail_stage_token = _build_failed_copy_graph()
    with pytest.raises(RuntimeError, match="Inference tensors cannot be saved|Inplace update to inference tensor"):
        gm_fail()
    assert fail_stage_token not in pm._STAGED_SPANS
    del gm_fail
    gc.collect()
    assert fail_stage_token not in pm._PENDING_STAGED_SPANS

    # Releasing an overlapping mask created under torch.inference_mode() outside inference mode must succeed
    # and release workspace output references cleanly.
    with torch.inference_mode():
        inf_rel_src = torch.ones((1, 2, 16), dtype=torch.float32)
        inf_rel_ws = torch.empty_like(inf_rel_src)
        inf_rel_mask = pm.PreparedProbabilityMask(
            inf_rel_src, inf_rel_src, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(inf_rel_src, inf_rel_ws)
        )
        inf_rel_mask.stage()
    inf_rel_mask.source = None
    assert inf_rel_mask._workspace_outputs == ()
    assert inf_rel_mask._released is True
    inf_rel_mask.snapshot = None
    assert inf_rel_mask.snapshot is None

    # Snapshot-only release after prepare() must release both workspace outputs and kernel.args snapshot references.
    snap_rel_src = torch.ones((1, 2, 16), dtype=torch.float32)
    snap_rel_ws = torch.empty_like(snap_rel_src)
    snap_rel_ws_ref = weakref.ref(snap_rel_ws)
    snap_rel_mask = pm.PreparedProbabilityMask(
        snap_rel_src, snap_rel_src, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(snap_rel_ws,)
    )
    snap_rel_mask.prepared = True
    snap_rel_mask._prepared_limit_offset = 0
    snap_rel_mask._prepared_operands = (
        snap_rel_mask.source,
        snap_rel_mask.destination,
        snap_rel_mask.valid,
        snap_rel_mask.limits,
        snap_rel_mask.dummy,
        snap_rel_mask.snapshot,
    )
    snap_rel_mask.kernel = _FakePreparedKernel(
        pm._mask_probabilities, (snap_rel_mask.snapshot, snap_rel_src, r_valid, r_limits, r_dummy), (2, 1, 1), {}
    )
    snap_rel_buf_ref = weakref.ref(snap_rel_mask.snapshot)
    del snap_rel_ws
    snap_rel_mask.snapshot = None
    gc.collect()
    assert snap_rel_mask._workspace_outputs == ()
    assert snap_rel_mask.kernel.args == ()
    assert snap_rel_ws_ref() is None
    assert snap_rel_buf_ref() is None

    # Source-only release (mask.source = None) must also release snapshot and kernel.args references.
    src_rel_src = torch.ones((1, 2, 16), dtype=torch.float32)
    src_rel_mask = pm.PreparedProbabilityMask(
        src_rel_src, src_rel_src, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(src_rel_src,)
    )
    src_rel_mask.prepared = True
    src_rel_mask._prepared_limit_offset = 0
    src_rel_mask._prepared_operands = (
        src_rel_mask.source,
        src_rel_mask.destination,
        src_rel_mask.valid,
        src_rel_mask.limits,
        src_rel_mask.dummy,
        src_rel_mask.snapshot,
    )
    src_rel_mask.kernel = _FakePreparedKernel(
        pm._mask_probabilities, (src_rel_mask.snapshot, src_rel_src, r_valid, r_limits, r_dummy), (2, 1, 1), {}
    )
    src_rel_buf_ref = weakref.ref(src_rel_mask.snapshot)
    src_rel_mask.source = src_rel_mask.destination = None
    gc.collect()
    assert src_rel_mask.snapshot is None
    assert src_rel_mask.kernel.args == ()
    assert src_rel_buf_ref() is None

    # Under aot_eager, mask.stage() followed by run_disjoint(dlpack_alias_of_snapshot, mask.snapshot, ...)
    # or the reverse run_disjoint(mask.snapshot, dlpack_alias_of_snapshot, ...) must still reject the overlap;
    # and restaging after an intervening write to snapshot must keep the original snapshot valid for eager __call__().
    aot_ov_src = torch.ones((1, 2, 16), dtype=torch.float32)
    aot_ov_mask = pm.PreparedProbabilityMask(
        aot_ov_src, aot_ov_src, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(aot_ov_src,)
    )
    aot_ov_mask.prepared = True
    aot_ov_mask._prepared_limit_offset = 0
    aot_ov_mask._prepared_operands = (
        aot_ov_mask.source,
        aot_ov_mask.destination,
        aot_ov_mask.valid,
        aot_ov_mask.limits,
        aot_ov_mask.dummy,
        aot_ov_mask.snapshot,
    )
    aot_ov_alias = torch.from_dlpack(aot_ov_mask.snapshot)
    torch._dynamo.reset()

    def _aot_stage_then_disjoint_overlap():
        aot_ov_mask.stage()
        aot_ov_mask.run_disjoint(aot_ov_alias, aot_ov_mask.snapshot, r_valid, r_limits, r_dummy)
        return aot_ov_mask.snapshot

    compiled_aot_ov = torch.compile(_aot_stage_then_disjoint_overlap, backend="aot_eager", fullgraph=True)
    with pytest.raises(ValueError, match="must not overlap"):
        compiled_aot_ov()

    torch._dynamo.reset()

    def _aot_stage_then_disjoint_reverse_overlap():
        aot_ov_mask.stage()
        aot_ov_mask.run_disjoint(aot_ov_mask.snapshot, aot_ov_alias, r_valid, r_limits, r_dummy)
        return aot_ov_alias

    compiled_aot_rev = torch.compile(_aot_stage_then_disjoint_reverse_overlap, backend="aot_eager", fullgraph=True)
    with pytest.raises(ValueError, match="must not overlap"):
        compiled_aot_rev()

    torch._dynamo.reset()
    aot_ov_other_src = torch.full_like(aot_ov_src, 3.0)

    def _aot_stage_write_restage():
        aot_ov_mask.stage()
        aot_ov_mask.run_disjoint(aot_ov_other_src, aot_ov_mask.snapshot, r_valid, r_limits, r_dummy)
        aot_ov_mask.stage()
        return aot_ov_mask.snapshot

    compiled_aot_restage = torch.compile(_aot_stage_write_restage, backend="aot_eager", fullgraph=True)
    compiled_aot_restage()
    aot_ov_mask()

    # Partial subview of a functionalized snapshot (e.g. mask.snapshot[0, 0] passed as dummy) must still
    # preserve original-storage provenance and reject aliasing against destination under aot_eager.
    aot_sub_mask = pm.PreparedProbabilityMask(
        aot_ov_src, aot_ov_src, r_valid, None, r_dummy, limit_offset=0, outputs=(aot_ov_src,)
    )
    aot_sub_mask.prepared = True
    aot_sub_mask._prepared_limit_offset = 0
    aot_sub_mask._prepared_operands = (
        aot_sub_mask.source,
        aot_sub_mask.destination,
        aot_sub_mask.valid,
        aot_sub_mask.limits,
        aot_sub_mask.dummy,
        aot_sub_mask.snapshot,
    )
    aot_sub_alias = torch.from_dlpack(aot_sub_mask.snapshot)
    torch._dynamo.reset()

    def _aot_partial_transient_subview():
        aot_sub_mask.stage()
        aot_sub_mask.run_disjoint(aot_ov_other_src, aot_sub_alias, r_valid, None, aot_sub_mask.snapshot[0, 0])
        return aot_sub_alias

    compiled_aot_sub = torch.compile(_aot_partial_transient_subview, backend="aot_eager", fullgraph=True)
    with pytest.raises(ValueError, match="must not overlap"):
        compiled_aot_sub()

    # Stage guards must also resolve transient provenance: A.stage(); B.stage() where B.source is A.snapshot
    # and B.snapshot aliases A.snapshot via DLPack must reject snapshot/source overlap under aot_eager.
    aot_b_mask = pm.PreparedProbabilityMask(
        aot_ov_mask.snapshot,
        aot_ov_mask.snapshot,
        r_valid,
        r_limits,
        r_dummy,
        limit_offset=0,
        outputs=(aot_ov_mask.snapshot,),
    )
    aot_b_mask.snapshot.set_(torch.from_dlpack(aot_ov_mask.snapshot))
    torch._dynamo.reset()

    def _aot_two_stage_transient_overlap():
        aot_ov_mask.stage()
        aot_b_mask.stage()
        return aot_b_mask.snapshot

    compiled_aot_b = torch.compile(_aot_two_stage_transient_overlap, backend="aot_eager", fullgraph=True)
    with pytest.raises(ValueError, match="snapshot must not overlap source"):
        compiled_aot_b()

    # Workspace guards must also resolve transient provenance under aot_eager: snapshot-free B whose source is
    # A.snapshot and whose workspace output aliases A.snapshot via DLPack must reject overlap after A.stage().
    aot_ws_dst = torch.empty_like(aot_ov_src)
    aot_ws_out = torch.empty_like(aot_ov_src)
    aot_ws_b = pm.PreparedProbabilityMask(
        aot_ov_mask.snapshot, aot_ws_dst, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(aot_ws_out,)
    )
    assert aot_ws_b.snapshot is None
    aot_ws_out.set_(torch.from_dlpack(aot_ov_mask.snapshot))
    torch._dynamo.reset()

    def _aot_workspace_transient_overlap():
        aot_ov_mask.stage()
        aot_ws_b.stage()
        return aot_ov_mask.snapshot

    compiled_aot_ws_b = torch.compile(_aot_workspace_transient_overlap, backend="aot_eager", fullgraph=True)
    with pytest.raises(ValueError, match="overlaps workspace output without snapshot"):
        compiled_aot_ws_b()

    # Under aot_eager, reading an uncommitted functionalized snapshot via a distinct DLPack StorageImpl
    # must fail closed rather than silently staging stale zeros.
    aot_stale_src = torch.ones((1, 2, 16), dtype=torch.float32)
    aot_stale_a = pm.PreparedProbabilityMask(
        aot_stale_src, aot_stale_src, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(aot_stale_src,)
    )
    aot_stale_a.snapshot.zero_()
    aot_stale_alias = torch.from_dlpack(aot_stale_a.snapshot)
    aot_stale_b = pm.PreparedProbabilityMask(
        aot_stale_alias, aot_stale_alias, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(aot_stale_alias,)
    )
    torch._dynamo.reset()

    def _aot_stale_dlpack_read():
        aot_stale_a.stage()
        aot_stale_b.stage()
        return aot_stale_b.snapshot

    compiled_stale = torch.compile(_aot_stale_dlpack_read, backend="aot_eager", fullgraph=True)
    with pytest.raises(RuntimeError, match="uncommitted functionalized"):
        compiled_stale()

    # Stale read between two functionalized DLPack-aliasing writers (A.stage(); B.stage(); C.stage())
    # must also fail closed under aot_eager so C cannot read A's obsolete temporary instead of B's write.
    w_src_a = torch.ones((1, 2, 16), dtype=torch.float32)
    w_src_b = torch.full((1, 2, 16), 2.0, dtype=torch.float32)
    w_mask_a = pm.PreparedProbabilityMask(
        w_src_a, w_src_a, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(w_src_a,)
    )
    w_mask_b = pm.PreparedProbabilityMask(
        w_src_b, w_src_b, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(w_src_b,)
    )
    w_mask_b.snapshot.set_(torch.from_dlpack(w_mask_a.snapshot))
    w_mask_c = pm.PreparedProbabilityMask(
        w_mask_a.snapshot, w_mask_a.snapshot, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(w_mask_a.snapshot,)
    )
    torch._dynamo.reset()

    def _aot_two_writers_stale_read():
        w_mask_a.stage()
        w_mask_b.stage()
        w_mask_c.stage()
        return w_mask_c.snapshot

    compiled_two_writers = torch.compile(_aot_two_writers_stale_read, backend="aot_eager", fullgraph=True)
    with pytest.raises(RuntimeError, match="uncommitted functionalized"):
        compiled_two_writers()

    # Disjoint functionalized snapshot writes whose backing frombuffer storages overlap only in an untouched
    # middle region must succeed under aot_eager in both staging orders.
    fb_buf = bytearray(192)
    fb_x = torch.frombuffer(fb_buf, dtype=torch.float32, count=32)
    fb_y = torch.frombuffer(fb_buf, dtype=torch.float32, count=32, offset=64)
    fb_src_a = torch.ones((1, 1, 16), dtype=torch.float32)
    fb_src_b = torch.full((1, 1, 16), 2.0, dtype=torch.float32)
    fb_mask_a = pm.PreparedProbabilityMask(
        fb_src_a, fb_src_a, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(fb_src_a,)
    )
    fb_mask_b = pm.PreparedProbabilityMask(
        fb_src_b, fb_src_b, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(fb_src_b,)
    )
    fb_mask_a.snapshot.set_(fb_x[:16].view(1, 1, 16))
    fb_mask_b.snapshot.set_(fb_y[16:].view(1, 1, 16))
    for order in ("ab", "ba"):
        fb_x.zero_()
        fb_y.zero_()
        torch._dynamo.reset()

        def _aot_disjoint_frombuffer_stages(stage_order=order):
            if stage_order == "ab":
                fb_mask_a.stage()
                fb_mask_b.stage()
            else:
                fb_mask_b.stage()
                fb_mask_a.stage()
            return fb_mask_a.snapshot, fb_mask_b.snapshot

        torch.compile(_aot_disjoint_frombuffer_stages, backend="aot_eager", fullgraph=True)()
        assert torch.equal(fb_x[:16], torch.ones((16,), dtype=torch.float32))
        assert torch.equal(fb_y[:16], torch.zeros((16,), dtype=torch.float32))
        assert torch.equal(fb_y[16:], torch.full((16,), 2.0, dtype=torch.float32))

    # Disjoint same-StorageImpl snapshots (pool[:16] and pool[16:]) must not bleed dirty spans into each other
    # under aot_eager so C reading A.snapshot after A.stage(); B.stage() succeeds cleanly.
    same_pool = torch.zeros((32,), dtype=torch.float32)
    same_mask_a = pm.PreparedProbabilityMask(
        fb_src_a, fb_src_a, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(fb_src_a,)
    )
    same_mask_b = pm.PreparedProbabilityMask(
        fb_src_b, fb_src_b, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(fb_src_b,)
    )
    same_mask_a.snapshot.set_(same_pool[:16].view(1, 1, 16))
    same_mask_b.snapshot.set_(same_pool[16:].view(1, 1, 16))
    same_mask_c = pm.PreparedProbabilityMask(
        same_mask_a.snapshot,
        same_mask_a.snapshot,
        r_valid,
        r_limits,
        r_dummy,
        limit_offset=0,
        outputs=(same_mask_a.snapshot,),
    )
    torch._dynamo.reset()

    def _aot_same_storage_disjoint_then_read():
        same_mask_a.stage()
        same_mask_b.stage()
        same_mask_c.stage()
        return same_mask_a.snapshot, same_mask_b.snapshot, same_mask_c.snapshot

    torch.compile(_aot_same_storage_disjoint_then_read, backend="aot_eager", fullgraph=True)()
    assert torch.equal(same_mask_c.snapshot, fb_src_a)
    assert torch.equal(same_mask_b.snapshot, fb_src_b)

    # Repeated staging from a requires_grad=True source with gradients enabled must not attach an autograd graph
    # to the internal snapshot buffer.
    with torch.enable_grad():
        grad_src = torch.ones((1, 1, 16), dtype=torch.float32, requires_grad=True)
        grad_mask = pm.PreparedProbabilityMask(
            grad_src, grad_src, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(grad_src,)
        )
        for _ in range(3):
            grad_mask.stage()
            assert grad_mask.snapshot.grad_fn is None
            assert not grad_mask.snapshot.requires_grad

    # Concurrent staging across independent masks from multiple threads must not raise dictionary-iteration errors.
    import threading

    conc_ov_masks = []
    for _ in range(32):
        s = torch.ones((1, 1, 16), dtype=torch.float32)
        conc_ov_masks.append(pm.PreparedProbabilityMask(s, s, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(s,)))
    conc_errors: list[Exception] = []

    def _stage_worker(subset):
        try:
            for _ in range(12):
                for item in subset:
                    item.stage()
        except Exception as exc:
            conc_errors.append(exc)

    threads = [threading.Thread(target=_stage_worker, args=(conc_ov_masks[i::4],)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not conc_errors

    # Interleaved eager staging on shared snapshot storage must fail closed rather than authorizing overwritten bytes.
    race_src_a = torch.ones((1, 1, 16), dtype=torch.float32)
    race_src_b = torch.full((1, 1, 16), 2.0, dtype=torch.float32)
    race_mask_a = pm.PreparedProbabilityMask(
        race_src_a, race_src_a, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(race_src_a,)
    )
    race_mask_b = pm.PreparedProbabilityMask(
        race_src_b, race_src_b, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(race_src_b,)
    )
    race_mask_b.snapshot.set_(race_mask_a.snapshot)
    for rm in (race_mask_a, race_mask_b):
        rm.prepared = True
        rm._prepared_limit_offset = 0
        rm._prepared_operands = (rm.source, rm.destination, rm.valid, rm.limits, rm.dummy, rm.snapshot)
        rm.kernel = _FakePreparedKernel(
            pm._mask_probabilities, (rm.snapshot, rm.destination, r_valid, r_limits, r_dummy), (1, 1, 1), {}
        )
    orig_cap = pm._stream_capture_id
    entered_commit = threading.Event()
    resume_commit = threading.Event()
    race_exc: list[Exception] = []

    def _delayed_capture_id(tensor):
        if tensor is race_mask_a.snapshot and not entered_commit.is_set():
            entered_commit.set()
            resume_commit.wait(timeout=5.0)
        return orig_cap(tensor)

    with monkeypatch.context() as mp:
        mp.setattr(pm, "_stream_capture_id", _delayed_capture_id)

        def _run_a():
            try:
                race_mask_a.stage()
            except Exception as exc:
                race_exc.append(exc)

        th_a = threading.Thread(target=_run_a)
        th_a.start()
        assert entered_commit.wait(timeout=5.0)
        race_mask_b.stage()
        resume_commit.set()
        th_a.join(timeout=5.0)
    assert len(race_exc) == 1 and "concurrently modified" in str(race_exc[0])
    with pytest.raises(RuntimeError, match="requires stage"):
        race_mask_a()
    with pytest.raises(RuntimeError, match="requires stage"):
        race_mask_b()

    # If a concurrent stage() completes between run_disjoint()'s pre-launch guard and kernel completion,
    # post-launch invalidation must still evict the newly staged token before returning.
    race_writer = pm.PreparedProbabilityMask(
        race_src_b, torch.empty_like(race_src_b), r_valid, r_limits, r_dummy, limit_offset=0, outputs=()
    )
    race_writer.prepared = True
    race_writer._prepared_limit_offset = 0
    race_writer._prepared_operands = (
        race_writer.source,
        race_writer.destination,
        race_writer.valid,
        race_writer.limits,
        race_writer.dummy,
        race_writer.snapshot,
    )
    race_writer.kernel = _FakePreparedKernel(
        pm._mask_probabilities, (race_src_b, race_writer.destination, r_valid, r_limits, r_dummy), (1, 1, 1), {}
    )
    with monkeypatch.context() as mp:
        mp.setattr(pm, "launch_triton", lambda *_a, **_kw: race_mask_a.stage())
        race_writer.run_disjoint(race_src_b, race_mask_a.snapshot, r_valid, r_limits, r_dummy)
    with pytest.raises(RuntimeError, match="requires stage"):
        race_mask_a()

    # A staged snapshot whose functionalized base is replaced by a newer transient pointing back to the same
    # original span must still pass _validate_runtime_storage via resolved transient provenance.
    rep_src = torch.ones((1, 1, 16), dtype=torch.float32)
    rep_mask = pm.PreparedProbabilityMask(
        rep_src, rep_src, r_valid, r_limits, r_dummy, limit_offset=0, outputs=(rep_src,)
    )
    rep_mask.stage()
    rep_orig_span = pm._tensor_byte_span(rep_mask.snapshot, allow_data_ptr=True)
    rep_transient = rep_mask.snapshot.clone()
    pm._register_transient_provenance(rep_transient, rep_mask.snapshot.untyped_storage(), rep_orig_span)
    pm._validate_runtime_storage(
        rep_transient,
        rep_src,
        r_valid,
        r_limits,
        r_dummy,
        [rep_src],
        1,
        1,
        16,
        True,
        32,
        "cpu",
        -1,
        require_staged=True,
        stage_token=rep_mask._stage_token,
        staged_marker=rep_mask._staged_marker,
    )

    # Repeated eager prepare()+__call__() must never leak entries in _PENDING_DEST_PROVENANCE.
    leak_src = torch.empty((2, 0, 16), dtype=torch.float32)
    leak_dst = torch.empty((2, 0, 16), dtype=torch.float32)
    leak_valid = torch.ones((2,), dtype=torch.bool)
    leak_mask = pm.PreparedProbabilityMask(leak_src, leak_dst, leak_valid, None, r_dummy, limit_offset=0, outputs=(leak_dst,))
    pending_before = len(pm._PENDING_DEST_PROVENANCE)
    for _ in range(5):
        leak_mask.prepare()
        leak_mask()
    assert len(pm._PENDING_DEST_PROVENANCE) == pending_before

    # Mutating source into overlap with a non-destination workspace output (even passed as a temporary view)
    # must fail closed in eager stage()/prepare() AND under torch.compile; clearing source releases _workspace_outputs
    # and makes stage() fail closed on non-snapshot masks too.
    ws_pool = torch.zeros((192,), dtype=torch.float32)
    ws_src = ws_pool[:96].view(2, 3, 16)
    ws_other_out = ws_pool[96:192].view(2, 3, 16)
    ws_dst = torch.empty((2, 3, 16), dtype=torch.float32)
    ws_mask = pm.PreparedProbabilityMask(
        ws_src,
        ws_dst,
        torch.ones((2,), dtype=torch.bool),
        None,
        r_dummy,
        limit_offset=0,
        outputs=(ws_other_out.view_as(ws_src),),
    )
    assert ws_mask.snapshot is None
    gc.collect()

    torch._dynamo.reset()

    def _compiled_ws_stage():
        ws_mask.stage()
        return ws_src

    compiled_ws = torch.compile(_compiled_ws_stage, backend="inductor", fullgraph=True)
    compiled_ws()
    ws_src.as_strided_(ws_src.shape, ws_src.stride(), storage_offset=96)
    with pytest.raises(ValueError, match="overlaps workspace output without snapshot"):
        ws_mask.stage()
    with pytest.raises(ValueError, match="overlaps workspace output without snapshot"):
        ws_mask.prepare()
    with pytest.raises(ValueError, match="overlaps workspace output without snapshot"):
        compiled_ws()
    ws_mask.source = None
    assert ws_mask._workspace_outputs == ()
    with pytest.raises(RuntimeError, match="source is unavailable"):
        ws_mask.stage()


@pytest.mark.parametrize("limits_dtype,min_limit", [(torch.int32, -(1 << 31)), (torch.int64, -(1 << 63))])
def test_mask_kernels_interpreted_int32_min_and_int64_min_limits(limits_dtype, min_limit):
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires TRITON_INTERPRET=1")

    batch, cols, vocab = 4, 3, 16
    source = torch.arange(batch * cols * vocab, dtype=torch.float32).view(batch, cols, vocab) + 1.0
    valid = torch.tensor([True, True, True, False], dtype=torch.bool)
    limits = torch.tensor([min_limit, 0, 2, 3], dtype=limits_dtype)
    dummy = torch.full((vocab,), -9.0, dtype=torch.float32)
    dummy[0] = 1.0
    grid = (batch * cols, 1)

    # Row 0 has limit=INT_MIN, row 1 has limit=0, row 2 has limit=2 (col 0 admitted since 0 + 1 < 2), row 3 invalid.
    dst = torch.full_like(source, float("nan"))
    pm._mask_probabilities[grid](
        source, dst, valid, limits, dummy,
        COLUMNS=cols, VOCAB=vocab, LIMITED=True, LIMIT_OFFSET=1, BLOCK=16,
    )
    admitted = torch.zeros((batch, cols), dtype=torch.bool)
    admitted[2, 0] = True
    expected = torch.where(admitted[:, :, None], source, dummy[None, None, :])
    assert torch.equal(dst, expected)

    inv_buf = source.clone()
    pm._mask_invalid_probabilities[grid](
        inv_buf, valid, limits, dummy,
        COLUMNS=cols, VOCAB=vocab, LIMITED=True, LIMIT_OFFSET=1, BLOCK=16,
    )
    assert torch.equal(inv_buf, expected)

    inp_buf = source.clone()
    pm._mask_probabilities_inplace[grid](
        inp_buf, valid, limits,
        COLUMNS=cols, VOCAB=vocab, LIMITED=True, LIMIT_OFFSET=1, BLOCK=16,
    )
    one_hot = torch.zeros((vocab,), dtype=torch.float32)
    one_hot[0] = 1.0
    expected_inplace = torch.where(admitted[:, :, None], source, one_hot[None, None, :])
    assert torch.equal(inp_buf, expected_inplace)
