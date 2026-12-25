# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact verification parity with overlapping caller scratch and poisoned tails."""
import os

import pytest
import torch

from ignition.components.sampling import DeviceRequestState, RequestAdmission
from hyperflare_recipes.components.speculation import PreparedStochasticVerification, SpeculativeRngState
from ignition.preparation.compilation import compile_forward
from ignition.preparation.graphs import PreparedGraphBundle

from tests.components.probability_mask_reference import FunctionalVerificationReference

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device")


def fixture(cls,alias,limited):
    batch,width,vocab=2,3,128
    device='cuda:0'
    state=DeviceRequestState.allocate(device,vocab_size=vocab,capacity=batch)
    for row in range(batch):state.admit(row,RequestAdmission(generation=7,seed=101+row,max_new_tokens=20,eos_token_ids=()),[1,2])
    generator=torch.Generator().manual_seed(73)
    q=torch.rand((batch,width-1,vocab),generator=generator);q[...,0]=-0.;q/=q.sum(-1,keepdim=True)
    p=torch.rand((batch,width,vocab),generator=generator);p[...,1]=-0.;p/=p.sum(-1,keepdim=True)
    if limited:
        q[:,1:]=float('nan');p[:,2:]=float('inf')
    rawq=torch.zeros(batch*width*vocab+128,device=device)
    rawp=torch.zeros_like(rawq)
    qview=rawq[:q.numel()].view_as(q);pview=rawp[:p.numel()].view_as(p)
    ids=torch.tensor([[4,9],[8,13]],device=device,dtype=torch.int64)
    slots=torch.arange(batch,device=device,dtype=torch.int32);epochs=torch.full((batch,),7,device=device,dtype=torch.int64)
    live=torch.tensor([batch],device=device,dtype=torch.int32)
    lengths=torch.full((batch,),2,device=device,dtype=torch.int32)if limited else None
    rng=SpeculativeRngState.allocate(device,capacity=batch);rng.generation.fill_(7);rng.target_offset.fill_(44)
    workspace={name:torch.empty(shape,device=device,dtype=dtype)for name,(shape,dtype)in cls.scratch_layout(batch,width,vocab).items()}
    if alias in ('q_into_p','cross'):workspace['safe_draft_probs']=rawp[:q.numel()].view_as(q)
    if alias in ('p_into_q','cross'):workspace['safe_target_probs']=rawq[:p.numel()].view_as(p)
    if alias=='q_shift':workspace['safe_draft_probs']=rawq[32:32+q.numel()].view_as(q)
    if alias=='p_shift':workspace['safe_target_probs']=rawp[32:32+p.numel()].view_as(p)
    op=cls(qview,ids,pview,state,slots,epochs,live,rng=rng,token_limits=lengths,workspace=workspace)
    def restore():
        rawq.zero_();rawp.zero_();qview.copy_(q);pview.copy_(p)
        if alias=='disjoint':
            op.safe_draft_probs.fill_(float('nan'));op.safe_target_probs.fill_(float('nan'))
        for tensor in vars(op.output).values():tensor.fill_(0)
    def snapshot():
        return [x.cpu().clone()for x in (op.safe_draft_probs,op.safe_target_probs,op.safe_ids,
            *vars(op.output).values(),qview,pview,*vars(rng).values(),
            *(v for v in vars(state).values() if isinstance(v, torch.Tensor)))]
    restore();op.prepare();restore();op();torch.cuda.synchronize();eager=snapshot()
    def forward():op()
    call=compile_forward(forward);restore();call();torch.cuda.synchronize();restore()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):call()
    bundle=PreparedGraphBundle(device=0,graphs={'verify':graph},buffers={},resources=(op,call,state,rng,workspace,rawq,rawp))
    worker=bundle.start_worker();results=[]
    try:
        for _ in range(3):
            restore();torch.cuda.synchronize();allocated=torch.cuda.memory_stats()['allocation.all.allocated']
            ticket=worker.submit(0);completion=worker.poll(timeout_ms=30000)
            assert completion is not None and completion.ticket==ticket and completion.error is None
            assert torch.cuda.memory_stats()['allocation.all.allocated']==allocated
            results.append(snapshot())
    finally:worker.close();graph.reset()
    if cls is PreparedStochasticVerification and alias=='disjoint':assert all(m.snapshot is None for m in op.probability_masks)
    return eager,results


@pytest.mark.parametrize('limited',[False,True])
@pytest.mark.parametrize('alias',['disjoint','q_into_p','p_into_q','cross','q_shift','p_shift'])
def test_probability_writes_preserve_reference_aliases(alias,limited):
    torch._dynamo.reset()
    expected=fixture(FunctionalVerificationReference,alias,limited)
    actual=fixture(PreparedStochasticVerification,alias,limited)
    for a,b in zip([expected[0],*expected[1]],[actual[0],*actual[1]],strict=True):
        for x,y in zip(a,b,strict=True):
            assert torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)), (alias,limited,x.shape,x.dtype)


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
        source, destination, valid, limits, dummy,
        COLUMNS=cols, VOCAB=vocab, LIMITED=True, LIMIT_OFFSET=0,
        BLOCK=pm._MASK_BLOCK, num_warps=8,
    )
    torch.cuda.synchronize(device)

    ptx = compiled.asm["ptx"]
    assert compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in ptx.splitlines())

    # Exact bit-level parity across valid, limit-clipped, and invalid rows.
    col_idx = torch.arange(cols, dtype=torch.int32, device=device)[None, :]
    admitted = (valid[:, None] & (col_idx < limits[:, None]))[:, :, None]
    expected = torch.where(admitted, source, dummy[None, None, :])
    assert torch.equal(destination.view(torch.int32), expected.view(torch.int32))

    # Exercise PreparedProbabilityMask through prepare(), __call__(), run_disjoint(),
    # and overlapping snapshot staging + zero-allocation CUDAGraph replay.
    destination.fill_(float("nan"))
    mask_disjoint = pm.PreparedProbabilityMask(
        source, destination, valid, limits, dummy, limit_offset=0, outputs=(destination,),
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
        overlap_buf, overlap_buf, valid, limits, dummy, limit_offset=0, outputs=(overlap_buf,),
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

    # With LIMIT_OFFSET=1:
    # row 0 (INT_MIN): no column admitted (must NOT wrap positive!)
    # row 1 (limit=2): col 0 admitted (0 + 1 < 2), cols 1..2 masked
    # row 2 (INT_MAX): all cols admitted
    # row 3 (valid=False): all cols masked
    admitted = torch.zeros((batch, cols), dtype=torch.bool, device=device)
    admitted[1, 0] = True
    admitted[2, :] = True
    expected = torch.where(admitted[:, :, None], source, dummy[None, None, :])

    # Track balanced torch.cuda.device entry/exit strictly around prepare(), __call__(), and run_disjoint().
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
        source, destination, valid, limits, dummy, limit_offset=1, outputs=(destination,),
    )
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "device", _TrackedCudaDevice)
        mask.prepare()
    assert events == [("enter", device), ("exit", device)]

    events.clear()
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "device", _TrackedCudaDevice)
        mask()
    assert events == [("enter", device), ("exit", device)]
    torch.cuda.synchronize(device)
    assert torch.equal(destination.view(torch.int32), expected.view(torch.int32))

    # run_disjoint: balanced device context, exact parity, and overlap/dtype contract rejections.
    alt_dst = torch.full_like(source, float("nan"))
    events.clear()
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "device", _TrackedCudaDevice)
        mask.run_disjoint(source, alt_dst, valid, limits, dummy)
    assert events == [("enter", device), ("exit", device)]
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
            inv_buf, valid, limits, dummy,
            COLUMNS=cols, VOCAB=vocab, LIMITED=True, LIMIT_OFFSET=1, BLOCK=pm._MASK_BLOCK, num_warps=8,
        )
        pm._mask_probabilities_inplace[grid](
            inp_buf, valid, limits,
            COLUMNS=cols, VOCAB=vocab, LIMITED=True, LIMIT_OFFSET=1, BLOCK=pm._MASK_BLOCK, num_warps=8,
        )
    torch.cuda.synchronize(device)
    assert torch.equal(inv_buf.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(inp_buf.view(torch.int32), expected.view(torch.int32))

    # Compiled fullgraph=True run_disjoint preserves runtime storage/alias/neg-view guards on CUDA
    # and matches eager bit-for-bit on disjoint buffers.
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

        # Partially overlapping views of one pool and lazy-negated operands must be rejected
        # by the Inductor-compiled function before Triton mutates storage.
        pool = torch.arange(source.numel() + vocab, dtype=torch.float32, device=device)
        pool_before = pool.clone()
        ov_src = pool[: source.numel()].view_as(source)
        ov_dst = pool[vocab : vocab + source.numel()].view_as(source)
        with pytest.raises(ValueError, match="must not overlap"):
            compiled_fn(ov_src, ov_dst, valid, limits, dummy)
        sentinel_dst = torch.full_like(source, -7.0)
        with pytest.raises((ValueError, torch._dynamo.exc.TorchRuntimeError), match="lazy negated or conjugated"):
            compiled_fn(source, torch._neg_view(sentinel_dst), valid, limits, dummy)
        with pytest.raises((ValueError, torch._dynamo.exc.TorchRuntimeError), match="lazy negated or conjugated"):
            compiled_fn(torch._neg_view(source), sentinel_dst, valid, limits, dummy)
        torch.cuda.synchronize(device)
        assert torch.equal(pool, pool_before)
        assert (sentinel_dst == -7.0).all()

        # Direct make_fx rebinding must reject overlapping views, mismatched shape/dtype,
        # and lazy-negated destination before Triton runs.
        gm = make_fx(_compiled_disjoint, tracing_mode="fake")(source, comp_dst, valid, limits, dummy)
        with pytest.raises(ValueError, match="must not overlap"):
            gm(ov_src, ov_dst, valid, limits, dummy)
        with pytest.raises(ValueError, match="destination must be contiguous float32 with shape"):
            gm(source, torch.empty(1, dtype=torch.float32, device=device), valid, limits, dummy)
        with pytest.raises(ValueError, match="lazy negated or conjugated"):
            gm(source, torch._neg_view(sentinel_dst), valid, limits, dummy)
        torch.cuda.synchronize(device)
        assert torch.equal(pool, pool_before)
        assert (sentinel_dst == -7.0).all()

        # Capturing stage() inside a CUDA graph without executing it must not authorize eager __call__().
        cap_src = source.clone()
        cap_mask = pm.PreparedProbabilityMask(
            cap_src, cap_src, valid, limits, dummy, limit_offset=1, outputs=(cap_src,),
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
        # Capturing __call__() in a separate CUDA graph must also be rejected when stage() was only captured in g1.
        cap_graph2 = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="requires stage"):
            with torch.cuda.graph(cap_graph2):
                cap_mask()
        torch.cuda.synchronize(device)
        cap_mask.stage()
        cap_mask()
        torch.cuda.synchronize(device)
        assert torch.equal(cap_src.view(torch.int32), expected.view(torch.int32))

        # Under aot_eager with a real prepared CUDA kernel, stage(); run_disjoint(..., snapshot); stage()
        # must preserve original snapshot provenance so subsequent eager __call__() succeeds.
        aot_src = source.clone()
        aot_other = torch.full_like(source, 2.0)
        aot_mask = pm.PreparedProbabilityMask(
            aot_src, aot_src, valid, limits, dummy, limit_offset=1, outputs=(aot_src,),
        )
        aot_mask.prepare()
        torch._dynamo.reset()

        def _aot_cuda_stage_write_restage():
            aot_mask.stage()
            aot_mask.run_disjoint(aot_other, aot_mask.snapshot, valid, limits, dummy)
            aot_mask.stage()
            return aot_mask.snapshot

        compiled_aot_cuda = torch.compile(_aot_cuda_stage_write_restage, backend="aot_eager", fullgraph=True)
        compiled_aot_cuda()
        aot_mask()
        torch.cuda.synchronize(device)
        assert torch.equal(aot_src.view(torch.int32), expected.view(torch.int32))

        # First-write provenance without prior stage() and bound __call__() destination provenance under aot_eager.
        aot_src2 = source.clone()
        aot_mask2 = pm.PreparedProbabilityMask(
            aot_src2, aot_src2, valid, limits, dummy, limit_offset=1, outputs=(aot_src2,),
        )
        aot_mask2.prepare()
        torch._dynamo.reset()

        def _aot_cuda_write_then_stage():
            aot_mask2.run_disjoint(aot_other, aot_mask2.snapshot, valid, limits, dummy)
            aot_mask2.stage()
            return aot_mask2.snapshot

        torch.compile(_aot_cuda_write_then_stage, backend="aot_eager", fullgraph=True)()
        aot_mask2()
        torch.cuda.synchronize(device)
        assert torch.equal(aot_src2.view(torch.int32), expected.view(torch.int32))

        aot_src3 = source.clone()
        aot_mask3 = pm.PreparedProbabilityMask(
            aot_src3, aot_src3, valid, limits, dummy, limit_offset=1, outputs=(aot_src3,),
        )
        aot_mask3.prepare()
        aot_writer_b = pm.PreparedProbabilityMask(
            aot_other, aot_mask3.snapshot, valid, limits, dummy, limit_offset=1, outputs=(aot_mask3.snapshot,),
        )
        aot_writer_b.prepare()
        torch._dynamo.reset()

        def _aot_cuda_stage_bound_write_restage():
            aot_mask3.stage()
            aot_writer_b()
            aot_mask3.stage()
            return aot_mask3.snapshot

        torch.compile(_aot_cuda_stage_bound_write_restage, backend="aot_eager", fullgraph=True)()
        aot_mask3()
        torch.cuda.synchronize(device)
        assert torch.equal(aot_src3.view(torch.int32), expected.view(torch.int32))

        # Partial functionalized write onto a contiguous column slice of B.snapshot followed by full B.stage() under aot_eager.
        aot_part_src = source[:1].clone()
        aot_part_valid = valid[:1]
        aot_part_limits = limits[:1]
        aot_part_mask = pm.PreparedProbabilityMask(
            aot_part_src, aot_part_src, aot_part_valid, aot_part_limits, dummy, limit_offset=1, outputs=(aot_part_src,),
        )
        aot_part_mask.prepare()
        aot_slice_in = torch.full((1, 1, vocab), 2.0, dtype=torch.float32, device=device)
        aot_slice_out = torch.empty_like(aot_slice_in)
        aot_slice_writer = pm.PreparedProbabilityMask(
            aot_slice_in, aot_slice_out, aot_part_valid, aot_part_limits, dummy, limit_offset=1, outputs=(aot_slice_out,),
        )
        aot_slice_writer.prepare()
        torch._dynamo.reset()

        def _aot_cuda_partial_write_then_stage():
            aot_slice_writer.run_disjoint(
                aot_slice_in, aot_part_mask.snapshot[:, :1, :], aot_part_valid, aot_part_limits, dummy
            )
            aot_part_mask.stage()
            return aot_part_mask.snapshot

        torch.compile(_aot_cuda_partial_write_then_stage, backend="aot_eager", fullgraph=True)()
        aot_part_mask()
        torch.cuda.synchronize(device)
        assert torch.equal(aot_part_src.view(torch.int32), expected[:1].view(torch.int32))

        # Sibling-slice functionalization: writing t[:, :1, :] then passing (t[:, 1:2, :], dlpack(t[:, 1:2, :]))
        # under aot_eager must still reject the physical overlap on the sibling column slice.
        sib_t = torch.zeros((1, 2, vocab), dtype=torch.float32, device=device)
        sib_alias = torch.from_dlpack(sib_t[:, 1:2, :])
        torch._dynamo.reset()

        def _aot_cuda_sibling_slice_overlap():
            aot_slice_writer.run_disjoint(aot_slice_in, sib_t[:, :1, :], aot_part_valid, aot_part_limits, dummy)
            aot_slice_writer.run_disjoint(sib_t[:, 1:2, :], sib_alias, aot_part_valid, aot_part_limits, dummy)
            return sib_alias

        compiled_sib = torch.compile(_aot_cuda_sibling_slice_overlap, backend="aot_eager", fullgraph=True)
        with pytest.raises(ValueError, match="must not overlap"):
            compiled_sib()

        # Sibling write on t[:, 1:2, :] must not conceal a stale read of t[:, :1, :] after writing dlpack(t[:, :1, :]).
        sib_t2 = torch.zeros((1, 2, vocab), dtype=torch.float32, device=device)
        sib_alias2 = torch.from_dlpack(sib_t2[:, :1, :])
        sib_out2 = torch.empty((1, 1, vocab), dtype=torch.float32, device=device)
        ones_col = torch.ones((1, 1, vocab), dtype=torch.float32, device=device)
        twos_col = torch.full((1, 1, vocab), 2.0, dtype=torch.float32, device=device)
        all_valid = torch.ones((1,), dtype=torch.bool, device=device)
        all_lim = torch.tensor([10], dtype=limits_dtype, device=device)
        torch._dynamo.reset()

        def _aot_cuda_sibling_stale_read():
            aot_slice_writer.run_disjoint(ones_col, sib_alias2, all_valid, all_lim, dummy)
            aot_slice_writer.run_disjoint(twos_col, sib_t2[:, 1:2, :], all_valid, all_lim, dummy)
            aot_slice_writer.run_disjoint(sib_t2[:, :1, :], sib_out2, all_valid, all_lim, dummy)
            return sib_out2

        compiled_sib_stale = torch.compile(_aot_cuda_sibling_stale_read, backend="aot_eager", fullgraph=True)
        with pytest.raises(RuntimeError, match="uncommitted functionalized"):
            compiled_sib_stale()

        # Disjoint sibling writes across two DLPack-aliased bases sharing physical storage must also fail closed
        # under aot_eager so whole-base epilogue copy-back cannot clobber one of the writes.
        sib_t3 = torch.zeros((1, 2, vocab), dtype=torch.float32, device=device)
        sib_u3 = torch.from_dlpack(sib_t3)
        torch._dynamo.reset()

        def _aot_cuda_disjoint_dlpack_sibling_writes():
            aot_slice_writer.run_disjoint(ones_col, sib_t3[:, :1, :], all_valid, all_lim, dummy)
            aot_slice_writer.run_disjoint(twos_col, sib_u3[:, 1:2, :], all_valid, all_lim, dummy)
            return sib_t3, sib_u3

        compiled_sib_write = torch.compile(_aot_cuda_disjoint_dlpack_sibling_writes, backend="aot_eager", fullgraph=True)
        with pytest.raises(RuntimeError, match="uncommitted functionalized"):
            compiled_sib_write()

        # Reverse order (narrow DLPack slice write first, then whole-base sibling write whose epilogue
        # copy-back spans both columns) must also fail closed before AOT epilogue clobber.
        sib_t3_rev = torch.zeros((1, 2, vocab), dtype=torch.float32, device=device)
        sib_u3_slice = torch.from_dlpack(sib_t3_rev[:, 1:2, :])
        torch._dynamo.reset()

        def _aot_cuda_disjoint_dlpack_sibling_writes_reverse():
            aot_slice_writer.run_disjoint(twos_col, sib_u3_slice, all_valid, all_lim, dummy)
            aot_slice_writer.run_disjoint(ones_col, sib_t3_rev[:, :1, :], all_valid, all_lim, dummy)
            return sib_t3_rev, sib_u3_slice

        compiled_sib_write_rev = torch.compile(
            _aot_cuda_disjoint_dlpack_sibling_writes_reverse, backend="aot_eager", fullgraph=True
        )
        with pytest.raises(RuntimeError, match="uncommitted functionalized"):
            compiled_sib_write_rev()

        # Successive writes to distinct slices of the same base must accumulate dirty spans on the surviving
        # functionalized base so a later DLPack read of the first slice still fails closed even after the first
        # transient base is reclaimed, while reads of the functionalized base or an untouched slice succeed.
        sib_t4 = torch.zeros((1, 3, vocab), dtype=torch.float32, device=device)
        sib_alias4_s0 = torch.from_dlpack(sib_t4[:, :1, :])
        sib_alias4_s2 = torch.from_dlpack(sib_t4[:, 2:3, :])
        sib_out4 = torch.empty((1, 1, vocab), dtype=torch.float32, device=device)
        torch._dynamo.reset()

        def _aot_cuda_multi_write_stale_first_slice():
            aot_slice_writer.run_disjoint(ones_col, sib_t4[:, :1, :], all_valid, all_lim, dummy)
            aot_slice_writer.run_disjoint(twos_col, sib_t4[:, 1:2, :], all_valid, all_lim, dummy)
            aot_slice_writer.run_disjoint(sib_alias4_s0, sib_out4, all_valid, all_lim, dummy)
            return sib_out4

        compiled_multi_stale = torch.compile(_aot_cuda_multi_write_stale_first_slice, backend="aot_eager", fullgraph=True)
        with pytest.raises(RuntimeError, match="uncommitted functionalized"):
            compiled_multi_stale()

        sib_t4.zero_()
        sib_t4[:, 2:3, :].fill_(5.0)
        sib_out4_base = torch.empty((1, 1, vocab), dtype=torch.float32, device=device)
        sib_out4_untouched = torch.empty((1, 1, vocab), dtype=torch.float32, device=device)
        torch._dynamo.reset()

        def _aot_cuda_multi_write_valid_reads():
            aot_slice_writer.run_disjoint(ones_col, sib_t4[:, :1, :], all_valid, all_lim, dummy)
            aot_slice_writer.run_disjoint(twos_col, sib_t4[:, 1:2, :], all_valid, all_lim, dummy)
            aot_slice_writer.run_disjoint(sib_t4[:, :1, :], sib_out4_base, all_valid, all_lim, dummy)
            aot_slice_writer.run_disjoint(sib_alias4_s2, sib_out4_untouched, all_valid, all_lim, dummy)
            return sib_out4_base, sib_out4_untouched

        torch.compile(_aot_cuda_multi_write_valid_reads, backend="aot_eager", fullgraph=True)()
        torch.cuda.synchronize(device)
        assert torch.equal(sib_out4_base, ones_col)
        assert torch.equal(sib_out4_untouched, torch.full_like(ones_col, 5.0))
