# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary-tiled normalization preserves filtering and row validity under native replay."""

import os

import pytest
import torch

from hyperflare_recipes.components.probability_normalization import PreparedProbabilityNormalization
from ignition.preparation.compile_pool import CompilePool
from ignition.preparation.graphs import PreparedGraphBundle

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                              reason="requires an assigned CUDA device")


class NormalizationForward:
    def __init__(self, operation, probabilities, params):
        self.operation, self.probabilities, self.params = operation, probabilities, params

    def __call__(self):
        return self.operation(self.probabilities, self.params)


@pytest.mark.parametrize("vocabulary", [17, 65537, 129280])
@torch.no_grad()
def test_probability_normalization_metadata_and_native_replay(vocabulary, tmp_path):
    device = torch.device("cuda", 0)
    torch.manual_seed(4813)
    probabilities = torch.randn((2, 4, vocabulary), device=device).softmax(-1)
    probabilities[0, 1].fill_(float("nan"))
    params = torch.zeros((2, 6), device=device)
    params[:, 0] = .8
    valid = torch.ones((2, 4), dtype=torch.bool, device=device)
    valid[0, 1] = False
    incoming = valid.clone()
    output = torch.empty_like(probabilities)
    operation = PreparedProbabilityNormalization(output, valid)
    forward = NormalizationForward(operation, probabilities, params)
    path = tmp_path / "probabilities.bin"
    with CompilePool(device) as compiler:
        compiler.submit(forward, path).result()
    with path.open("rb") as file:
        compiled = torch.compiler.load_compiled_function(file)
    compiled(forward)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(forward)
    bundle = PreparedGraphBundle(device=0, graphs={"normalization": graph},
        buffers={"probabilities": probabilities, "params": params, "output": output, "valid": valid},
        resources=(operation, forward, compiled))
    worker = bundle.start_worker()
    try:
        ids = torch.arange(vocabulary, device=device)
        for minimum in ((0., .05), (1.1, float("nan")), (0., 0.)):
            params[:, 2].copy_(torch.tensor(minimum, device=device))
            valid.copy_(incoming)
            output.fill_(float("nan"))
            operation.maxima.fill_(float("nan"))
            operation.masses.fill_(float("nan"))
            operation.totals.fill_(float("nan"))
            maximum = probabilities.amax(-1, keepdim=True)
            eligible = (probabilities > 0) & (probabilities >= maximum * params[:, None, 2:3])
            filtered = torch.where(eligible, probabilities, 0.)
            mass = filtered.sum(-1, keepdim=True)
            expected_valid = incoming & torch.isfinite(mass.squeeze(-1)) & (mass.squeeze(-1) > 0)
            expected = filtered / mass.clamp_min(torch.finfo(torch.float32).tiny)
            expected = torch.where(expected_valid[:, :, None], expected, (ids == 0).float())
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()
            ticket = worker.submit(0, repetitions=3)
            completion = worker.poll(timeout_ms=120000)
            assert completion is not None and completion.ticket == ticket and completion.error is None
            after = torch.cuda.memory_stats()
            for key in ("allocation.all.allocated", "allocation.all.freed",
                        "segment.all.allocated", "segment.all.freed"):
                assert before[key] == after[key]
            torch.testing.assert_close(valid, expected_valid, rtol=0, atol=0)
            torch.testing.assert_close(output, expected, rtol=2e-6, atol=1e-7)
    finally:
        worker.close()
        graph.reset()


@pytest.mark.parametrize("temperature", [.7, 1.])
@torch.no_grad()
def test_nucleus_distributions_match_sorted_probability_reference(temperature):
    from ignition.components.sampling import DeviceRequestState, RequestAdmission
    from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions
    from ignition.preparation.compilation import compile_forward

    vocabulary = 129280
    torch.manual_seed(4831)
    logits = torch.randn((1, 4, vocabulary), device="cuda") * 3
    state = DeviceRequestState.allocate("cuda", vocab_size=vocabulary)
    state.admit(0, RequestAdmission(generation=1, seed=17, max_new_tokens=100,
        temperature=temperature, top_k=0, top_p=.95, min_p=0, eos_token_ids=()), [])
    slots = torch.tensor([0], device="cuda", dtype=torch.int32)
    generations = torch.tensor([1], device="cuda", dtype=torch.int64)
    live = torch.tensor([1], device="cuda", dtype=torch.int32)
    candidates = torch.tensor([[3, 4, 5]], device="cuda", dtype=torch.int64)
    operation = PreparedSpeculativeDistributions(logits, state, slots, generations, live, candidates)
    operation.prepare()
    compiled = compile_forward(operation)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    graph.replay()

    probabilities = (logits.double() / temperature).softmax(-1)
    ordered = probabilities.sort(descending=True).values
    crossing = (ordered.cumsum(-1) < .95).sum(-1, keepdim=True)
    cutoff = ordered.gather(-1, crossing)
    expected = torch.where(probabilities >= cutoff, probabilities, 0.)
    expected /= expected.sum(-1, keepdim=True)
    assert operation.valid.all()
    torch.testing.assert_close(operation.probabilities, expected.float(), rtol=2e-5, atol=1e-8)
    assert state.parameters[0, 1].item() == pytest.approx(.95)
    graph.reset()


@torch.no_grad()
def test_probability_normalization_cuda_device_context_and_overlap_guard(monkeypatch):
    device = torch.device("cuda", 0)
    torch.manual_seed(4841)
    backing = torch.randn((2 * 4 * 4097 + 4097,), device=device, dtype=torch.float32)
    probabilities = backing[: 2 * 4 * 4097].view(2, 4, 4097)
    probabilities.copy_(probabilities.softmax(-1))
    shifted_output = backing[4097 : 4097 + 2 * 4 * 4097].view(2, 4, 4097)
    before_backing = backing.clone()
    params = torch.zeros((2, 6), device=device, dtype=torch.float32)
    params[:, 2] = torch.tensor([0.0, 0.05], device=device)
    valid = torch.ones((2, 4), dtype=torch.bool, device=device)
    operation = PreparedProbabilityNormalization(torch.empty_like(probabilities), valid.clone()).functional()

    entered, exited = [], []
    real_device = torch.cuda.device

    class _RecordingDevice(real_device):
        def __enter__(self):
            entered.append(self.idx)
            return super().__enter__()

        def __exit__(self, exc_type, exc_val, exc_tb):
            exited.append(self.idx)
            return super().__exit__(exc_type, exc_val, exc_tb)

    monkeypatch.setattr(torch.cuda, "device", _RecordingDevice)

    # Partial overlap fails before entering device context or mutating backing storage.
    with pytest.raises(ValueError, match="disjoint or identical"):
        operation.run(probabilities, params, shifted_output, valid)
    assert entered == [] and exited == []
    assert torch.equal(backing, before_backing)

    # Exact same-storage view runs in-place within balanced torch.cuda.device context.
    expected_in = probabilities.clone()
    out = operation.run(probabilities, params, probabilities.view_as(probabilities), valid)
    assert entered == [0] and exited == [0]
    maximum = expected_in.amax(-1, keepdim=True)
    minimum = params[:, None, 2:3]
    eligible = torch.where(minimum == 0.0, expected_in > 0.0, (expected_in > 0.0) & (expected_in >= maximum * minimum))
    filtered = torch.where(eligible, expected_in, 0.0)
    expected = filtered / filtered.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    torch.testing.assert_close(out, expected, rtol=2e-6, atol=1e-7)
    assert valid.all()


@pytest.mark.parametrize("in_place", [False, True])
@torch.no_grad()
def test_probability_normalization_functional_dynamic_rows_and_inductor_inplace(in_place):
    device = torch.device("cuda", 0)
    vocabulary = 8193
    torch.manual_seed(4859)

    # Functional run with dynamic (batch_cur, width_cur) different from prepared (batch, width).
    op_func = PreparedProbabilityNormalization(
        torch.empty((1, 2, vocabulary), dtype=torch.float32, device=device),
        torch.ones((1, 2), dtype=torch.bool, device=device),
    ).functional()
    dyn_probs = torch.randn((3, 5, vocabulary), device=device).softmax(-1)
    dyn_params = torch.zeros((3, 12), device=device)[:, :6]
    dyn_params[:, 2] = torch.tensor([0.0, 0.02, 1.2], device=device)
    dyn_valid = torch.ones((3, 5), dtype=torch.bool, device=device)
    dyn_valid[0, 3] = False
    dyn_out = dyn_probs.clone() if in_place else torch.empty_like(dyn_probs)
    dyn_in = dyn_out if in_place else dyn_probs
    op_func.run(dyn_in, dyn_params, dyn_out, dyn_valid)

    maximum = dyn_probs.amax(-1, keepdim=True)
    minimum = dyn_params[:, None, 2:3]
    eligible = torch.where(minimum == 0.0, dyn_probs > 0.0, (dyn_probs > 0.0) & (dyn_probs >= maximum * minimum))
    filtered = torch.where(eligible, dyn_probs, 0.0)
    mass = filtered.sum(-1, keepdim=True)
    incoming = torch.ones((3, 5), dtype=torch.bool, device=device)
    incoming[0, 3] = False
    expected_valid = incoming & torch.isfinite(mass.squeeze(-1)) & (mass.squeeze(-1) > 0.0)
    ids = torch.arange(vocabulary, device=device)
    expected = torch.where(
        expected_valid[:, :, None],
        filtered / mass.clamp_min(torch.finfo(torch.float32).tiny),
        (ids == 0).float(),
    )
    torch.testing.assert_close(dyn_valid, expected_valid, rtol=0, atol=0)
    torch.testing.assert_close(dyn_out, expected, rtol=2e-6, atol=1e-7)

    # Bound torch.compile(backend="inductor", fullgraph=True, dynamic=False) + zero-alloc CUDAGraph replay.
    template = torch.randn((2, 4, vocabulary), device=device).softmax(-1)
    template[0, 1].fill_(-1.0)  # all-nonpositive row must become invalid and one-hot at token 0
    params = torch.zeros((2, 6), device=device)
    params[:, 2] = torch.tensor([0.0, 0.05], device=device)
    t_max = template.amax(-1, keepdim=True)
    t_min = params[:, None, 2:3]
    t_elig = torch.where(t_min == 0.0, template > 0.0, (template > 0.0) & (template >= t_max * t_min))
    t_filt = torch.where(t_elig, template, 0.0)
    t_mass = t_filt.sum(-1, keepdim=True)
    t_exp_valid = torch.isfinite(t_mass.squeeze(-1)) & (t_mass.squeeze(-1) > 0.0)
    t_exp = torch.where(
        t_exp_valid[:, :, None],
        t_filt / t_mass.clamp_min(torch.finfo(torch.float32).tiny),
        (ids == 0).float(),
    )

    output = template.clone() if in_place else torch.full_like(template, float("nan"))
    probs = output if in_place else template.clone()
    valid = torch.ones((2, 4), dtype=torch.bool, device=device)
    op = PreparedProbabilityNormalization(output, valid)
    out_ptr = output.data_ptr()
    valid_ptr = valid.data_ptr()

    def compiled_fn(p, pa):
        return op(p, pa)

    compiled = torch.compile(compiled_fn, backend="inductor", fullgraph=True, dynamic=False)
    res = compiled(probs, params)
    assert res.data_ptr() == out_ptr
    assert op.valid.data_ptr() == valid_ptr
    torch.testing.assert_close(valid, t_exp_valid, rtol=0, atol=0)
    torch.testing.assert_close(output, t_exp, rtol=2e-6, atol=1e-7)
    if not in_place:
        assert torch.equal(probs, template)

    # Warmed CUDAGraph capture & zero-allocation bitwise replay.
    if in_place:
        output.copy_(template)
    else:
        output.fill_(float("nan"))
        probs.copy_(template)
    valid.fill_(True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(probs, params)
    torch.cuda.synchronize()
    if in_place:
        output.copy_(template)
    else:
        output.fill_(float("nan"))
        probs.copy_(template)
    valid.fill_(True)
    before = torch.cuda.memory_stats()
    graph.replay()
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats()
    for key in (
        "allocation.all.allocated",
        "allocation.all.freed",
        "segment.all.allocated",
        "segment.all.freed",
    ):
        assert before[key] == after[key]
    torch.testing.assert_close(valid, t_exp_valid, rtol=0, atol=0)
    torch.testing.assert_close(output, t_exp, rtol=2e-6, atol=1e-7)
    if not in_place:
        assert torch.equal(probs, template)
    first_bits = output.view(torch.int32).clone()
    if in_place:
        output.copy_(template)
    else:
        output.fill_(float("nan"))
        probs.copy_(template)
    valid.fill_(True)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(output.view(torch.int32), first_bits)
    if not in_place:
        assert torch.equal(probs, template)
    graph.reset()

    # Warmed Inductor functional graph rejects shifted overlapping views at runtime
    # without mutating backing storage (both direct same-storage compile and distinct
    # DLPack wrappers over the same backing memory under error_on_recompile=True).
    if not in_place:
        torch._dynamo.reset()
        compiled_run = torch.compile(
            lambda p, pa, o, v: op_func.run(p, pa, o, v),
            backend="inductor",
            fullgraph=True,
            dynamic=False,
        )
        ok_out = torch.full_like(template, float("nan"))
        ok_valid = torch.ones((2, 4), dtype=torch.bool, device=device)
        compiled_run(template, params, ok_out, ok_valid)
        torch.testing.assert_close(ok_out, t_exp, rtol=2e-6, atol=1e-7)
        # Shift by 4 float32 elements (16 bytes) so the DLPack alias satisfies Inductor's
        # 16-byte alignment contract without triggering an alignment copy, exercising _guard_storage directly.
        backing = torch.randn((2 * 4 * vocabulary + 4,), device=device, dtype=torch.float32)
        before_backing = backing.clone()
        p_overlap = backing[: 2 * 4 * vocabulary].view(2, 4, vocabulary)
        o_dlpack_overlap = torch.from_dlpack(backing)[4 : 4 + 2 * 4 * vocabulary].view(
            2, 4, vocabulary
        )
        with torch._dynamo.config.patch(error_on_recompile=True):
            with pytest.raises(ValueError, match="disjoint or identical"):
                compiled_run(p_overlap, params, o_dlpack_overlap, ok_valid)
        assert torch.equal(backing, before_backing)
        # Direct compilation on same-storage overlapping views is also rejected before mutation.
        o_same_storage = backing[4 : 4 + 2 * 4 * vocabulary].view(2, 4, vocabulary)
        compiled_overlap = torch.compile(
            lambda p, pa, o, v: op_func.run(p, pa, o, v),
            backend="inductor",
            fullgraph=True,
            dynamic=False,
        )
        with pytest.raises(ValueError, match="disjoint or identical"):
            compiled_overlap(p_overlap, params, o_same_storage, ok_valid)
        assert torch.equal(backing, before_backing)
