# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact verification parity with overlapping caller scratch, extreme limits, and AOT/CUDA-graph replay."""

import os

import pytest
import torch

from hyperflare_recipes.components.speculation import PreparedStochasticVerification, SpeculativeRngState
from ignition.components.sampling import DeviceRequestState, RequestAdmission
from ignition.preparation.compilation import compile_forward
from ignition.preparation.graphs import PreparedGraphBundle

from tests.components.probability_mask_reference import FunctionalVerificationReference

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def fixture(cls, alias, limited):
    batch, width, vocab = 2, 3, 128
    device = "cuda:0"
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    for row in range(batch):
        state.admit(row, RequestAdmission(generation=7, seed=101 + row, max_new_tokens=20, eos_token_ids=()), [1, 2])
    generator = torch.Generator().manual_seed(73)
    q = torch.rand((batch, width - 1, vocab), generator=generator)
    q[..., 0] = -0.0
    q /= q.sum(-1, keepdim=True)
    p = torch.rand((batch, width, vocab), generator=generator)
    p[..., 1] = -0.0
    p /= p.sum(-1, keepdim=True)
    if limited:
        q[:, 1:] = float("nan")
        p[:, 2:] = float("inf")
    rawq = torch.zeros(batch * width * vocab + 128, device=device)
    rawp = torch.zeros_like(rawq)
    qview = rawq[: q.numel()].view_as(q)
    pview = rawp[: p.numel()].view_as(p)
    ids = torch.tensor([[4, 9], [8, 13]], device=device, dtype=torch.int64)
    slots = torch.arange(batch, device=device, dtype=torch.int32)
    epochs = torch.full((batch,), 7, device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    lengths = torch.full((batch,), 2, device=device, dtype=torch.int32) if limited else None
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(7)
    rng.target_offset.fill_(44)
    workspace = {
        name: torch.empty(shape, device=device, dtype=dtype)
        for name, (shape, dtype) in cls.scratch_layout(batch, width, vocab).items()
    }
    if alias in ("q_into_p", "cross"):
        workspace["safe_draft_probs"] = rawp[: q.numel()].view_as(q)
    if alias in ("p_into_q", "cross"):
        workspace["safe_target_probs"] = rawq[: p.numel()].view_as(p)
    if alias == "q_shift":
        workspace["safe_draft_probs"] = rawq[32 : 32 + q.numel()].view_as(q)
    if alias == "p_shift":
        workspace["safe_target_probs"] = rawp[32 : 32 + p.numel()].view_as(p)
    op = cls(qview, ids, pview, state, slots, epochs, live, rng=rng, token_limits=lengths, workspace=workspace)

    def restore():
        rawq.zero_()
        rawp.zero_()
        qview.copy_(q)
        pview.copy_(p)
        if alias == "disjoint":
            op.safe_draft_probs.fill_(float("nan"))
            op.safe_target_probs.fill_(float("nan"))
        for tensor in vars(op.output).values():
            tensor.fill_(0)

    def snapshot():
        return [
            x.cpu().clone()
            for x in (
                op.safe_draft_probs,
                op.safe_target_probs,
                op.safe_ids,
                *vars(op.output).values(),
                qview,
                pview,
                *vars(rng).values(),
                *(v for v in vars(state).values() if isinstance(v, torch.Tensor)),
            )
        ]

    restore()
    op.prepare()
    restore()
    op()
    torch.cuda.synchronize()
    eager = snapshot()

    def forward():
        op()

    call = compile_forward(forward)
    restore()
    call()
    torch.cuda.synchronize()
    restore()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    bundle = PreparedGraphBundle(
        device=0,
        graphs={"verify": graph},
        buffers={},
        resources=(op, call, state, rng, workspace, rawq, rawp),
    )
    worker = bundle.start_worker()
    results = []
    try:
        for _ in range(3):
            restore()
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            ticket = worker.submit(0)
            completion = worker.poll(timeout_ms=30000)
            assert completion is not None and completion.ticket == ticket and completion.error is None
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            results.append(snapshot())
    finally:
        worker.close()
        graph.reset()
    if cls is PreparedStochasticVerification and alias == "disjoint":
        assert all(m.snapshot is None for m in op.probability_masks)
    return eager, results


@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("alias", ["disjoint", "q_into_p", "p_into_q", "cross", "q_shift", "p_shift"])
def test_probability_writes_preserve_reference_aliases(alias, limited):
    torch._dynamo.reset()
    expected = fixture(FunctionalVerificationReference, alias, limited)
    actual = fixture(PreparedStochasticVerification, alias, limited)
    for a, b in zip([expected[0], *expected[1]], [actual[0], *actual[1]], strict=True):
        for x, y in zip(a, b, strict=True):
            assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)), (
                alias,
                limited,
                x.shape,
                x.dtype,
            )


def test_mask_probabilities_evict_first_ptx_parity_and_cudagraph():
    import triton
    from hyperflare_recipes.components import probability_mask as pm

    device = torch.device("cuda", 0)
    torch.manual_seed(668)
    batch, cols, vocab = 4, 4, 8192
    source = torch.rand((batch, cols, vocab), dtype=torch.float32, device=device)
    destination = torch.full_like(source, float("nan"))
    valid = torch.tensor([True, True, False, True], dtype=torch.bool, device=device)
    limits = torch.tensor([4, 2, 4, 1], dtype=torch.int32, device=device)
    dummy = torch.zeros((vocab,), dtype=torch.float32, device=device)
    dummy[0] = 1.0
    grid = (batch * cols, triton.cdiv(vocab, pm._MASK_BLOCK))

    compiled = pm._mask_probabilities[grid](
        source,
        destination,
        valid,
        limits,
        dummy,
        COLUMNS=cols,
        VOCAB=vocab,
        LIMITED=True,
        LIMIT_OFFSET=0,
        BLOCK=pm._MASK_BLOCK,
        num_warps=8,
    )
    torch.cuda.synchronize(device)

    ptx = compiled.asm["ptx"]
    assert compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in ptx.splitlines())

    col_idx = torch.arange(cols, dtype=torch.int32, device=device)[None, :]
    admitted = (valid[:, None] & (col_idx < limits[:, None]))[:, :, None]
    expected = torch.where(admitted, source, dummy[None, None, :])
    assert torch.equal(destination.view(torch.int32), expected.view(torch.int32))

    destination.fill_(float("nan"))
    mask_disjoint = pm.PreparedProbabilityMask(
        source,
        destination,
        valid,
        limits,
        dummy,
        limit_offset=0,
        outputs=(destination,),
    )
    assert mask_disjoint.snapshot is None
    mask_disjoint.prepare()
    mask_disjoint()
    torch.cuda.synchronize(device)
    assert torch.equal(destination.view(torch.int32), expected.view(torch.int32))

    alt_dst = torch.full_like(source, float("nan"))
    mask_disjoint.run_disjoint(source, alt_dst, valid, limits, dummy)
    torch.cuda.synchronize(device)
    assert torch.equal(alt_dst.view(torch.int32), expected.view(torch.int32))

    overlap_buf = source.clone()
    mask_overlap = pm.PreparedProbabilityMask(
        overlap_buf,
        overlap_buf,
        valid,
        limits,
        dummy,
        limit_offset=0,
        outputs=(overlap_buf,),
    )
    assert mask_overlap.snapshot is not None
    mask_overlap.prepare()
    mask_overlap.stage()
    mask_overlap()
    torch.cuda.synchronize(device)
    assert torch.equal(overlap_buf.view(torch.int32), expected.view(torch.int32))

    destination.fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            mask_disjoint()
        destination.fill_(float("nan"))
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before
        assert torch.equal(destination.view(torch.int32), expected.view(torch.int32))
    finally:
        graph.reset()


@pytest.mark.parametrize(
    "limits_dtype,min_limit,max_limit",
    [
        (torch.int32, -(1 << 31), (1 << 31) - 1),
        (torch.int64, -(1 << 63), (1 << 63) - 1),
    ],
)
def test_mask_kernels_cuda_extreme_limits_device_scope_and_compile(monkeypatch, limits_dtype, min_limit, max_limit):
    import triton
    from hyperflare_recipes.components import probability_mask as pm

    device = torch.device("cuda", 0)
    batch, cols, vocab = 4, 3, 8192
    source = torch.rand((batch, cols, vocab), dtype=torch.float32, device=device) + 0.25
    destination = torch.full_like(source, float("nan"))
    valid = torch.tensor([True, True, True, False], dtype=torch.bool, device=device)
    limits = torch.tensor([min_limit, 2, max_limit, max_limit], dtype=limits_dtype, device=device)
    dummy = torch.zeros((vocab,), dtype=torch.float32, device=device)
    dummy[0] = 1.0

    admitted = torch.zeros((batch, cols), dtype=torch.bool, device=device)
    admitted[1, 0] = True
    admitted[2, :] = True
    expected = torch.where(admitted[:, :, None], source, dummy[None, None, :])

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

    mask = pm.PreparedProbabilityMask(
        source,
        destination,
        valid,
        limits,
        dummy,
        limit_offset=1,
        outputs=(destination,),
    )
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "device", _TrackedCudaDevice)
        mask.prepare()
    assert ("enter", device) in events and events.count(("enter", device)) == events.count(("exit", device))

    events.clear()
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "device", _TrackedCudaDevice)
        mask()
    assert ("enter", device) in events and events.count(("enter", device)) == events.count(("exit", device))
    torch.cuda.synchronize(device)
    assert torch.equal(destination.view(torch.int32), expected.view(torch.int32))

    alt_dst = torch.full_like(source, float("nan"))
    events.clear()
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "device", _TrackedCudaDevice)
        mask.run_disjoint(source, alt_dst, valid, limits, dummy)
    assert ("enter", device) in events and events.count(("enter", device)) == events.count(("exit", device))
    torch.cuda.synchronize(device)
    assert torch.equal(alt_dst.view(torch.int32), expected.view(torch.int32))

    with pytest.raises(ValueError, match="must not overlap"):
        mask.run_disjoint(source, source, valid, limits, dummy)
    wrong_dtype = torch.int64 if limits_dtype == torch.int32 else torch.int32
    with pytest.raises(ValueError, match="limits dtype"):
        mask.run_disjoint(source, alt_dst, valid, torch.ones((batch,), dtype=wrong_dtype, device=device), dummy)

    # _mask_invalid_probabilities and _mask_probabilities_inplace with extreme limits.
    grid = (batch * cols, triton.cdiv(vocab, pm._MASK_BLOCK))
    inv_buf = source.clone()
    inp_buf = source.clone()
    with torch.cuda.device(device):
        pm._mask_invalid_probabilities[grid](
            inv_buf,
            valid,
            limits,
            dummy,
            COLUMNS=cols,
            VOCAB=vocab,
            LIMITED=True,
            LIMIT_OFFSET=1,
            BLOCK=pm._MASK_BLOCK,
            num_warps=8,
        )
        pm._mask_probabilities_inplace[grid](
            inp_buf,
            valid,
            limits,
            COLUMNS=cols,
            VOCAB=vocab,
            LIMITED=True,
            LIMIT_OFFSET=1,
            BLOCK=pm._MASK_BLOCK,
            num_warps=8,
        )
    torch.cuda.synchronize(device)
    assert torch.equal(inv_buf.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(inp_buf.view(torch.int32), expected.view(torch.int32))

    if limits_dtype == torch.int32:
        from torch.fx.experimental.proxy_tensor import make_fx

        def _compiled_disjoint(s, d, v, lim, dum):
            mask.run_disjoint(s, d, v, lim, dum)
            return d

        compiled_fn = torch.compile(_compiled_disjoint, backend="inductor", fullgraph=True)
        comp_dst = torch.full_like(source, float("nan"))
        out_comp = compiled_fn(source, comp_dst, valid, limits, dummy)
        torch.cuda.synchronize(device)
        assert torch.equal(out_comp.view(torch.int32), expected.view(torch.int32))

        pool = torch.arange(source.numel() + vocab, dtype=torch.float32, device=device)
        pool_before = pool.clone()
        ov_src = pool[: source.numel()].view_as(source)
        ov_dst = pool[vocab : vocab + source.numel()].view_as(source)
        sentinel_dst = torch.full_like(source, -7.0)
        with pytest.raises(ValueError, match="must not overlap"):
            compiled_fn(ov_src, ov_dst, valid, limits, dummy)
        with pytest.raises((ValueError, torch._dynamo.exc.TorchRuntimeError), match="lazy negated or conjugated"):
            compiled_fn(source, torch._neg_view(sentinel_dst), valid, limits, dummy)
        with pytest.raises((ValueError, torch._dynamo.exc.TorchRuntimeError), match="lazy negated or conjugated"):
            compiled_fn(torch._neg_view(source), sentinel_dst, valid, limits, dummy)
        torch.cuda.synchronize(device)
        assert torch.equal(pool, pool_before)
        assert bool((sentinel_dst == -7.0).all())

        gm = make_fx(_compiled_disjoint, tracing_mode="fake")(source, comp_dst, valid, limits, dummy)
        with pytest.raises(ValueError, match="must not overlap"):
            gm(ov_src, ov_dst, valid, limits, dummy)
        with pytest.raises(ValueError, match="destination must be contiguous float32 with shape"):
            gm(source, torch.empty(1, dtype=torch.float32, device=device), valid, limits, dummy)
        with pytest.raises(ValueError, match="lazy negated or conjugated"):
            gm(source, torch._neg_view(sentinel_dst), valid, limits, dummy)
        torch.cuda.synchronize(device)
        assert torch.equal(pool, pool_before)
        assert bool((sentinel_dst == -7.0).all())

        # Capturing stage() inside a CUDA graph must not authorize eager __call__() or a separate capture.
        cap_src = source.clone()
        cap_mask = pm.PreparedProbabilityMask(
            cap_src,
            cap_src,
            valid,
            limits,
            dummy,
            limit_offset=1,
            outputs=(cap_src,),
        )
        assert cap_mask.snapshot is not None
        cap_mask.prepare()
        cap_mask.snapshot.zero_()
        torch.cuda.synchronize(device)
        cap_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cap_graph):
            cap_mask.stage()
        torch.cuda.synchronize(device)
        assert bool((cap_mask.snapshot == 0).all())
        with pytest.raises(RuntimeError, match="requires stage"):
            cap_mask()
        cap_graph2 = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="requires stage"):
            with torch.cuda.graph(cap_graph2):
                cap_mask()
        cap_graph.reset()
        cap_graph2.reset()

        # Capturing stage() + __call__() in the SAME CUDA graph succeeds and replays cleanly.
        same_graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(same_graph):
                cap_mask.stage()
                cap_mask()
            cap_src.copy_(source)
            torch.cuda.synchronize(device)
            same_graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(cap_src.view(torch.int32), expected.view(torch.int32))
        finally:
            same_graph.reset()


class _CudaAotDisjointForward:
    def __init__(self, device: str, fill_value: float):
        from hyperflare_recipes.components import probability_mask as pm

        batch, cols, vocab = 2, 3, 256
        self.source = torch.full((batch, cols, vocab), fill_value, dtype=torch.float32, device=device)
        self.destination = torch.full_like(self.source, float("nan"))
        self.valid = torch.tensor([True, False], dtype=torch.bool, device=device)
        self.limits = torch.tensor([2, 3], dtype=torch.int32, device=device)
        self.dummy = torch.zeros((vocab,), dtype=torch.float32, device=device)
        self.dummy[0] = 1.0
        self.mask = pm.PreparedProbabilityMask(
            self.source,
            self.destination,
            self.valid,
            self.limits,
            self.dummy,
            limit_offset=1,
            outputs=(self.destination,),
        )
        self.mask.prepare()

    def __call__(self):
        self.mask.run_disjoint(self.source, self.destination, self.valid, self.limits, self.dummy)
        return self.destination


class _CudaAotOverlapForward:
    def __init__(self, device: str, fill_value: float):
        from hyperflare_recipes.components import probability_mask as pm

        batch, cols, vocab = 2, 3, 256
        raw = torch.zeros(batch * cols * vocab + 64, dtype=torch.float32, device=device)
        self._raw = raw
        self.source = raw[: batch * cols * vocab].view(batch, cols, vocab)
        self.source.fill_(fill_value)
        self.destination = raw[32 : 32 + batch * cols * vocab].view(batch, cols, vocab)
        self.valid = torch.tensor([True, False], dtype=torch.bool, device=device)
        self.limits = torch.tensor([2, 3], dtype=torch.int32, device=device)
        self.dummy = torch.zeros((vocab,), dtype=torch.float32, device=device)
        self.dummy[0] = 1.0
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
        self.mask.prepare()

    def __call__(self):
        self.mask.stage()
        self.mask()
        return self.destination


def _expected_aot_output(source: torch.Tensor, dummy: torch.Tensor) -> torch.Tensor:
    admitted = torch.zeros(source.shape[:2], dtype=torch.bool, device=source.device)
    admitted[0, 0] = True
    return torch.where(admitted[:, :, None], source, dummy[None, None, :])


@torch.no_grad()
def test_prepared_probability_mask_aot_forward_cache_and_bind_device_cuda(tmp_path, monkeypatch):
    import ignition.preparation.aot as aot
    from ignition.preparation.aot import ForwardCache, aot_forward
    from ignition.preparation.device_binding import bind_device, relocate_inductor
    from ignition.preparation.execution import GraphSignature

    # 1) Warm ForwardCache hit across distinct run_disjoint instances without re-tracing.
    torch._dynamo.reset()
    cache = ForwardCache(namespace={"test": "pm_disjoint"}, device="cuda:0", root=tmp_path / "disjoint_cache")
    sig = GraphSignature("speculative", 2, 3)
    h0 = _CudaAotDisjointForward("cuda:0", 2.5)
    first = cache.prepare(h0, name="verify_disjoint", signature=sig)
    assert not first.cache_hit
    torch.cuda.synchronize()
    assert torch.equal(h0.destination, _expected_aot_output(h0.source, h0.dummy))

    def forbid_trace(*_args, **_kwargs):
        raise AssertionError("warm ForwardCache restore must not re-trace")

    h1 = _CudaAotDisjointForward("cuda:0", 6.75)
    with monkeypatch.context() as mp:
        mp.setattr(aot, "aot_forward", forbid_trace)
        mp.setattr(aot, "make_fx", forbid_trace)
        restored = cache.prepare(h1, name="verify_disjoint", signature=sig)
    assert restored.cache_hit
    torch.cuda.synchronize()
    assert torch.equal(h1.destination, _expected_aot_output(h1.source, h1.dummy))

    # 2) Overlapping stage() + __call__() through aot_forward + ForwardCache + zero-alloc CUDAGraph
    # replay across distinct instances with different eager staging histories.
    torch._dynamo.reset()
    ov_cache = ForwardCache(namespace={"test": "pm_overlap"}, device="cuda:0", root=tmp_path / "overlap_cache")
    ov_sig = GraphSignature("speculative", 2, 3)
    o0 = _CudaAotOverlapForward("cuda:0", 3.5)
    o0.mask.stage()  # Distinct eager staging state from fresh o1
    first_ov = ov_cache.prepare(o0, name="verify_overlap", signature=ov_sig)
    assert not first_ov.cache_hit
    torch.cuda.synchronize()
    expected_o0 = _expected_aot_output(torch.full_like(o0.source, 3.5), o0.dummy)
    assert torch.equal(o0.destination, expected_o0)

    o1 = _CudaAotOverlapForward("cuda:0", 8.25)
    from hyperflare_recipes.components import probability_mask as pm

    assert not pm._is_snapshot_staged(o1.mask._stage_handle, o1.mask.snapshot)
    with monkeypatch.context() as mp:
        mp.setattr(aot, "aot_forward", forbid_trace)
        mp.setattr(aot, "make_fx", forbid_trace)
        restored_ov = ov_cache.prepare(o1, name="verify_overlap", signature=ov_sig)
    assert restored_ov.cache_hit
    torch.cuda.synchronize()
    expected_o1 = _expected_aot_output(torch.full_like(o1.source, 8.25), o1.dummy)
    assert torch.equal(o1.destination, expected_o1)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            restored_ov()
        for val in (1.25, 9.5):
            o1._raw.zero_()
            o1.source.fill_(val)
            torch.cuda.synchronize()
            alloc_before = torch.cuda.memory_stats("cuda:0")["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            alloc_after = torch.cuda.memory_stats("cuda:0")["allocation.all.allocated"]
            assert alloc_after == alloc_before
            assert torch.equal(o1.destination, _expected_aot_output(torch.full_like(o1.source, val), o1.dummy))
    finally:
        graph.reset()

    # 3) Verify saved aot_forward artifacts (both run_disjoint and overlapping stage() + __call__())
    # relocate cleanly under bind_device("cuda:1") with exact 14-arg validate calls (no device_index).
    import ast

    for label, forward_obj, expected_modes in (
        ("disjoint", _CudaAotDisjointForward("cuda:0", 4.0), [pm._VALIDATE_EXECUTE]),
        (
            "overlap",
            _CudaAotOverlapForward("cuda:0", 4.0),
            [pm._VALIDATE_STAGE_SNAPSHOT, pm._VALIDATE_MARK_STAGED, pm._VALIDATE_EXECUTE_STAGED],
        ),
    ):
        torch._dynamo.reset()
        compiled = aot_forward(forward_obj)
        compiled(forward_obj)
        torch.cuda.synchronize()
        backend = compiled._artifacts.compiled_fn
        entry = backend.artifact.inner_fn.compiled_fn.serialize()
        with bind_device("cuda:1"):
            relocate_inductor(entry, torch.device("cuda", 0))
        rebound_graph = entry.compiled_fw.result
        assert list(rebound_graph.device_idxs) == [1], label
        parsed = ast.parse(rebound_graph.source_code)
        seen_modes: list[int] = []
        for node in ast.walk(parsed):
            if (
                isinstance(node, ast.Call)
                and ast.unparse(node.func) == "torch.ops.flare.probability_mask_validate.default"
            ):
                assert len(node.args) == 14, (label, ast.unparse(node))
                device_type_arg = ast.literal_eval(node.args[11])
                stage_mode_arg = ast.literal_eval(node.args[12])
                assert device_type_arg == "cuda", (label, ast.unparse(node))
                if label == "disjoint":
                    assert ast.literal_eval(node.args[13]) == 0, (label, ast.unparse(node))
                seen_modes.append(stage_mode_arg)
        assert seen_modes == expected_modes, (label, seen_modes, expected_modes)


@torch.no_grad()
def test_prepared_probability_mask_bind_device_multi_gpu_cuda(tmp_path):
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.device_binding import bind_device

    if torch.cuda.device_count() < 2:
        pytest.skip("requires two assigned GPUs")

    for label, cls in (("disjoint", _CudaAotDisjointForward), ("overlap", _CudaAotOverlapForward)):
        torch._dynamo.reset()
        with torch.cuda.device(0):
            r0 = cls("cuda:0", 4.0)
            compiled = aot_forward(r0)
            compiled(r0)
            torch.cuda.synchronize(0)
            saved_path = tmp_path / f"pm_{label}.bin"
            compiled.save_compiled_function(str(saved_path))
            r0_before = r0.destination.clone()
        with torch.cuda.device(1):
            r1 = cls("cuda:1", 5.5)
            with bind_device("cuda:1"), saved_path.open("rb") as file:
                restored_r1 = torch.compiler.load_compiled_function(file)
            assert restored_r1.guard_check(r1), label
            restored_r1(r1)
            torch.cuda.synchronize(1)
            expected_r1 = _expected_aot_output(torch.full_like(r1.source, 5.5), r1.dummy)
            assert torch.equal(r1.destination, expected_r1), label
        assert torch.equal(r0.destination, r0_before), label
