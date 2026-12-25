# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, tracing, PTX, and interpreter tests for PreparedProbabilityNormalization."""

from contextlib import nullcontext
import os
from pathlib import Path
import subprocess

import pytest
import torch
from torch._dynamo.testing import CompileCounter
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
import triton

from hyperflare_recipes.components import probability_normalization as pn
from hyperflare_recipes.components.probability_normalization import (
    PreparedProbabilityNormalization,
    validate_probability_normalization,
)


def _operands(batch=2, width=4, vocab=17, *, device="cpu", param_cols=6, param_stride=None):
    probabilities = torch.full((batch, width, vocab), 1.0 / vocab, dtype=torch.float32, device=device)
    if param_stride is None:
        params = torch.zeros((batch, param_cols), dtype=torch.float32, device=device)
    else:
        params = torch.zeros((batch, param_stride), dtype=torch.float32, device=device)[:, :param_cols]
    output = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
    valid = torch.ones((batch, width), dtype=torch.bool, device=device)
    return probabilities, params, output, valid


def _reference_normalize(probabilities, params, incoming_valid):
    batch, width, vocab = probabilities.shape
    minimum = params[:batch, 2].view(batch, 1, 1)
    # Match Triton tl.max (NaN-ignoring max across vocabulary), while NaN minimum
    # still yields False in the threshold comparison.
    maximum = torch.where(torch.isnan(probabilities), -float("inf"), probabilities).amax(dim=-1, keepdim=True)
    eligible = torch.where(
        minimum == 0.0,
        probabilities > 0.0,
        (probabilities > 0.0) & (probabilities >= maximum * minimum),
    )
    filtered = torch.where(eligible, probabilities, 0.0)
    mass = filtered.sum(dim=-1, keepdim=True)
    expected_valid = incoming_valid & torch.isfinite(mass.squeeze(-1)) & (mass.squeeze(-1) > 0.0)
    denom = mass.clamp_min(torch.finfo(torch.float32).tiny)
    expected = filtered / denom
    ids = torch.arange(vocab, device=probabilities.device)
    expected = torch.where(expected_valid[:, :, None], expected, (ids == 0).to(torch.float32))
    return expected, expected_valid


def test_validate_accepts_separate_identical_and_strided_or_broadcast_params():
    probabilities, params, output, valid = _operands(param_cols=6, param_stride=12)
    assert validate_probability_normalization(probabilities, params, output, valid, vocabulary=17) is None
    assert validate_probability_normalization(probabilities, params, probabilities, valid, vocabulary=17) is None
    assert (
        validate_probability_normalization(
            probabilities, params, probabilities.view_as(probabilities), valid, vocabulary=17
        )
        is None
    )
    assert pn._validate_operands(probabilities, params, output, valid, vocabulary=17) is False
    assert pn._validate_operands(probabilities, params, probabilities, valid, vocabulary=17) is True
    assert (
        pn._validate_operands(
            probabilities, params, probabilities.view_as(probabilities), valid, vocabulary=17
        )
        is True
    )
    broadcast_params = torch.zeros((1, 3), dtype=torch.float32).expand(2, 3)
    assert validate_probability_normalization(probabilities, broadcast_params, output, valid) is None
    extra_rows_params = torch.zeros((5, 3), dtype=torch.float32)
    assert validate_probability_normalization(probabilities, extra_rows_params, output, valid) is None


def test_validate_rejects_non_tensor_sparse_nested_negated_and_heterogeneous_fake():
    probabilities, params, output, valid = _operands()
    with pytest.raises(ValueError, match="strided non-nested"):
        validate_probability_normalization(probabilities.tolist(), params, output, valid)
    with pytest.raises(ValueError, match="strided non-nested"):
        validate_probability_normalization(probabilities.to_sparse(), params, output, valid)
    nested = torch.nested.nested_tensor([torch.ones(4, 17), torch.ones(3, 17)], dtype=torch.float32, layout=torch.jagged)
    with pytest.raises(ValueError, match="strided non-nested"):
        validate_probability_normalization(nested, params, output, valid)
    with pytest.raises(ValueError, match="lazy-negated"):
        validate_probability_normalization(torch._neg_view(probabilities), params, output, valid)
    with FakeTensorMode():
        fake_probs = torch.empty(probabilities.shape, dtype=probabilities.dtype)
    with pytest.raises(ValueError, match="real or fake tensor mode"):
        validate_probability_normalization(fake_probs, params, output, valid)


def test_validate_rejects_bad_shapes_dtypes_contiguity_devices_and_grid_limits():
    probabilities, params, output, valid = _operands()
    with pytest.raises(ValueError, match="3D float32"):
        validate_probability_normalization(probabilities.to(torch.bfloat16), params, output, valid)
    with pytest.raises(ValueError, match="3D float32"):
        validate_probability_normalization(probabilities.transpose(0, 1), params, output, valid)
    with pytest.raises(ValueError, match="prepared vocabulary"):
        validate_probability_normalization(probabilities, params, output, valid, vocabulary=19)
    with pytest.raises(ValueError, match="matching probabilities"):
        validate_probability_normalization(probabilities, params, output[:, :2].contiguous(), valid)
    with pytest.raises(ValueError, match="matching probabilities"):
        validate_probability_normalization(probabilities, params, output.to(torch.float16), valid)
    with pytest.raises(ValueError, match="matching probabilities"):
        validate_probability_normalization(probabilities, params, output.transpose(0, 1).transpose(0, 1)[:2, :2], valid)
    with pytest.raises(ValueError, match="bool valid mask"):
        validate_probability_normalization(probabilities, params, output, valid.to(torch.int8))
    with pytest.raises(ValueError, match="bool valid mask"):
        validate_probability_normalization(probabilities, params, output, valid.reshape(-1))
    noncontig_valid = torch.ones((2, 8), dtype=torch.bool)[:, :4]
    with pytest.raises(ValueError, match="bool valid mask"):
        validate_probability_normalization(probabilities, params, output, noncontig_valid)
    with pytest.raises(ValueError, match="2D float32 params"):
        validate_probability_normalization(probabilities, params[:, :2].contiguous(), output, valid)
    with pytest.raises(ValueError, match="2D float32 params"):
        validate_probability_normalization(probabilities, params[:1], output, valid)
    with pytest.raises(ValueError, match="2D float32 params"):
        validate_probability_normalization(probabilities, params.to(torch.bfloat16), output, valid)
    with pytest.raises(ValueError, match="2D float32 params"):
        validate_probability_normalization(probabilities, torch.zeros((2, 6))[:, ::2], output, valid)
    with pytest.raises(ValueError, match="one device"):
        validate_probability_normalization(probabilities, params, output, valid.to("meta"))
    with pytest.raises(ValueError, match="positive batch, width, and vocabulary"):
        validate_probability_normalization(
            torch.empty((0, 4, 17)),
            torch.empty((0, 3)),
            torch.empty((0, 4, 17)),
            torch.empty((0, 4), dtype=torch.bool),
        )

    # Grid dimension bounds verified on meta tensors without host memory allocation.
    big_vocab = (pn._MAX_BLOCKS + 1) * pn._BLOCK
    with pytest.raises(ValueError, match="gridDim.y"):
        validate_probability_normalization(
            torch.empty((1, 1, big_vocab), device="meta"),
            torch.empty((1, 3), device="meta"),
            torch.empty((1, 1, big_vocab), device="meta"),
            torch.empty((1, 1), dtype=torch.bool, device="meta"),
        )
    with pytest.raises(ValueError, match="gridDim.x"):
        validate_probability_normalization(
            torch.empty((1 << 16, 1 << 15, 1), device="meta"),
            torch.empty((1 << 16, 3), device="meta"),
            torch.empty((1 << 16, 1 << 15, 1), device="meta"),
            torch.empty((1 << 16, 1 << 15), dtype=torch.bool, device="meta"),
        )


def test_validate_rejects_partial_overlap_cross_alias_and_misaligned_frombuffer():
    # Shifted view partial overlap between probabilities and output is a data race.
    backing = torch.zeros(2 * 4 * 17 + 17, dtype=torch.float32)
    probabilities = backing[: 2 * 4 * 17].view(2, 4, 17)
    shifted_output = backing[17 : 17 + 2 * 4 * 17].view(2, 4, 17)
    params = torch.zeros((2, 6), dtype=torch.float32)
    valid = torch.ones((2, 4), dtype=torch.bool)
    with pytest.raises(ValueError, match="disjoint or identical"):
        validate_probability_normalization(probabilities, params, shifted_output, valid)

    # Distinct torch.frombuffer wrappers over the same backing bytes: exact match accepted, shifted rejected.
    raw = bytearray((2 * 4 * 17 + 8) * 4)
    p_buf = torch.frombuffer(raw, dtype=torch.float32, count=2 * 4 * 17, offset=0).view(2, 4, 17)
    o_same = torch.frombuffer(raw, dtype=torch.float32, count=2 * 4 * 17, offset=0).view(2, 4, 17)
    o_shift = torch.frombuffer(raw, dtype=torch.float32, count=2 * 4 * 17, offset=4).view(2, 4, 17)
    assert validate_probability_normalization(p_buf, params, o_same, valid) is None
    assert pn._validate_operands(p_buf, params, o_same, valid) is True
    with pytest.raises(ValueError, match="disjoint or identical"):
        validate_probability_normalization(p_buf, params, o_shift, valid)

    # Cross-operand aliasing (valid or params overlapping probabilities/output).
    valid_alias = torch.frombuffer(raw, dtype=torch.bool, count=2 * 4, offset=0).view(2, 4)
    with pytest.raises(ValueError, match="must not overlap"):
        validate_probability_normalization(p_buf, params, o_same, valid_alias)
    params_alias = torch.frombuffer(raw, dtype=torch.float32, count=2 * 6, offset=0).view(2, 6)
    with pytest.raises(ValueError, match="must not overlap"):
        validate_probability_normalization(p_buf, params_alias, torch.empty_like(p_buf), valid)

    # Misaligned float32 buffer rejected before kernel launch.
    misaligned = torch.frombuffer(raw, dtype=torch.float32, count=2 * 4 * 17, offset=1).view(2, 4, 17)
    with pytest.raises(ValueError, match="naturally aligned"):
        validate_probability_normalization(misaligned, params, torch.empty_like(p_buf), valid)

    # Disjoint output inside strided params padding gap is accepted; element overlap is rejected.
    base = torch.zeros(20, dtype=torch.float32)
    strided_params = base.view(2, 10)[:, :3]
    gap_output = base[3:7].view(2, 1, 2)
    small_probs = torch.full((2, 1, 2), 0.5, dtype=torch.float32)
    small_valid = torch.ones((2, 1), dtype=torch.bool)
    assert validate_probability_normalization(small_probs, strided_params, gap_output, small_valid) is None
    with pytest.raises(ValueError, match="must not overlap"):
        validate_probability_normalization(small_probs, strided_params, base[2:6].view(2, 1, 2), small_valid)
    with pytest.raises(ValueError, match="must not overlap"):
        validate_probability_normalization(small_probs, strided_params, base[10:14].view(2, 1, 2), small_valid)


def test_mixed_wrapped_and_concrete_overlap_and_alignment_checks():
    raw = bytearray((2 * 4 * 17 + 8) * 4)
    backing = torch.frombuffer(raw, dtype=torch.float32, count=2 * 4 * 17 + 4, offset=0)
    concrete_probs = backing[: 2 * 4 * 17].view(2, 4, 17)
    concrete_shifted = backing[1 : 1 + 2 * 4 * 17].view(2, 4, 17)
    concrete_same = torch.frombuffer(raw, dtype=torch.float32, count=2 * 4 * 17, offset=0).view(2, 4, 17)
    concrete_valid_alias = torch.frombuffer(raw, dtype=torch.bool, count=2 * 4, offset=0).view(2, 4)
    params = torch.zeros((2, 6), dtype=torch.float32)
    valid = torch.ones((2, 4), dtype=torch.bool)

    # torch.func.functionalize: functionalized input overlapping closed-over concrete output or valid.
    with pytest.raises(ValueError, match="disjoint or identical"):
        torch.func.functionalize(
            lambda p: validate_probability_normalization(p, params, concrete_shifted, valid)
        )(concrete_probs)
    with pytest.raises(ValueError, match="must not overlap"):
        torch.func.functionalize(
            lambda p: validate_probability_normalization(p, params, torch.empty_like(concrete_probs), concrete_valid_alias)
        )(concrete_probs)

    # FunctionalTensor.to_functional paired with plain concrete tensors.
    with FunctionalTensorMode():
        wrapped_probs = FunctionalTensor.to_functional(concrete_probs)
    assert validate_probability_normalization(wrapped_probs, params, concrete_same, valid) is None
    assert pn._validate_operands(wrapped_probs, params, concrete_same, valid) is True
    with pytest.raises(ValueError, match="disjoint or identical"):
        validate_probability_normalization(wrapped_probs, params, concrete_shifted, valid)
    with pytest.raises(ValueError, match="must not overlap"):
        validate_probability_normalization(wrapped_probs, params, torch.empty_like(concrete_probs), concrete_valid_alias)

    # Misaligned concrete buffer wrapped in FunctionalTensor is still rejected.
    misaligned = torch.frombuffer(raw, dtype=torch.float32, count=2 * 4 * 17, offset=1).view(2, 4, 17)
    with FunctionalTensorMode():
        wrapped_misaligned = FunctionalTensor.to_functional(misaligned)
    with pytest.raises(ValueError, match="naturally aligned"):
        validate_probability_normalization(wrapped_misaligned, params, torch.empty_like(concrete_probs), valid)


def test_prepared_init_chunked_views_lifecycle_and_preallocation_validation(monkeypatch):
    # Chunked slices (matching PreparedSpeculativeDistributions) are accepted at __init__
    # and validated for contiguity at launch time, including disjoint valid masks in row gaps.
    full_probs = torch.empty((2, 4, 17), dtype=torch.float32)
    full_valid = torch.ones((2, 4), dtype=torch.bool)
    op = PreparedProbabilityNormalization(full_probs[:, :2], full_valid[:, :2])
    assert (op.rows, op.width, op.vocabulary) == (4, 2, 17)
    with pytest.raises(ValueError, match="matching probabilities"):
        op(torch.empty((2, 2, 17), dtype=torch.float32), torch.zeros((2, 6), dtype=torch.float32))
    gap_base = torch.empty((2, 2), dtype=torch.float32)
    gap_output = gap_base[:, :1].unsqueeze(-1)
    gap_valid = gap_base.view(torch.bool).flatten()[4:6].view(2, 1)
    gap_op = PreparedProbabilityNormalization(gap_output, gap_valid).functional()
    assert (gap_op.rows, gap_op.width, gap_op.vocabulary) == (2, 1, 1)

    # Overlapping output/valid rejected before scratch allocation.
    alloc_calls = 0
    real_new_empty = torch.Tensor.new_empty

    def counted_new_empty(self, *args, **kwargs):
        nonlocal alloc_calls
        alloc_calls += 1
        return real_new_empty(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "new_empty", counted_new_empty)
    raw = bytearray(2 * 4 * 17 * 4)
    out_buf = torch.frombuffer(raw, dtype=torch.float32, count=2 * 4 * 17).view(2, 4, 17)
    val_alias = torch.frombuffer(raw, dtype=torch.bool, count=2 * 4).view(2, 4)
    with pytest.raises(ValueError, match="must not overlap"):
        PreparedProbabilityNormalization(out_buf, val_alias)
    assert alloc_calls == 0

    # Functional lifecycle is idempotent and __call__ fails before scratch allocation.
    probabilities, params, output, valid = _operands()
    op = PreparedProbabilityNormalization(output, valid)
    assert op.functional() is op
    assert op.functional() is op
    alloc_before = alloc_calls
    with pytest.raises(ValueError, match="unavailable"):
        op(probabilities, params)
    with pytest.raises(ValueError, match="requires CUDA"):
        op.run(probabilities, params, output, valid)
    assert alloc_calls == alloc_before

    # Direct release of output/valid attributes also fails closed in __call__.
    op2 = PreparedProbabilityNormalization(output, valid)
    op2.output = None
    op2.valid = None
    with pytest.raises(ValueError, match="unavailable"):
        op2(probabilities, params)


def test_escaped_fake_tensor_skips_cuda_device_context_and_uses_new_empty(monkeypatch):
    with FakeTensorMode():
        probabilities = torch.empty((2, 4, 17), dtype=torch.float32, device="cuda")
        params = torch.empty((2, 6), dtype=torch.float32, device="cuda")
        output = torch.empty((2, 4, 17), dtype=torch.float32, device="cuda")
        valid = torch.empty((2, 4), dtype=torch.bool, device="cuda")

    op = PreparedProbabilityNormalization(output, valid)
    assert op.maxima.device == output.device
    op.functional()

    entered_devices = []
    launched = []

    class _SpyDevice(torch.cuda.device):
        def __enter__(self):
            entered_devices.append(self.idx)
            return super().__enter__()

    class _FakeWrapped:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launched.append((self.kernel, grid, args, kwargs))

            return _launch

    monkeypatch.setattr(torch.cuda, "device", _SpyDevice)
    monkeypatch.setattr(torch.library, "wrap_triton", _FakeWrapped)

    result = op.run(probabilities, params, output, valid)
    assert result is output
    assert entered_devices == []
    assert [entry[0] for entry in launched] == [pn._maxima, pn._filter, pn._totals, pn._apply]
    assert launched[1][2][-1] is False

    # Same-view call on escaped FakeTensor sets IN_PLACE=True.
    launched.clear()
    op.run(probabilities, params, probabilities.view_as(probabilities), valid)
    assert launched[1][2][-1] is True

    # FunctionalTensor and C++ FunctionalTensorWrapper around escaped cuda:1 FakeTensors
    # also skip torch.cuda.device.
    with FakeTensorMode():
        probs_dev1 = torch.empty((2, 4, 17), dtype=torch.float32, device="cuda:1")
        params_dev1 = torch.empty((2, 6), dtype=torch.float32, device="cuda:1")
        output_dev1 = torch.empty((2, 4, 17), dtype=torch.float32, device="cuda:1")
        valid_dev1 = torch.empty((2, 4), dtype=torch.bool, device="cuda:1")
    with FunctionalTensorMode():
        ft_probs = FunctionalTensor.to_functional(probs_dev1)
        ft_params = FunctionalTensor.to_functional(params_dev1)
        ft_output = FunctionalTensor.to_functional(output_dev1)
        ft_valid = FunctionalTensor.to_functional(valid_dev1)
    with pn._launch_device_context(ft_probs, ft_params, ft_output, ft_valid):
        pass
    cpp_probs = torch._to_functional_tensor(probs_dev1)
    cpp_params = torch._to_functional_tensor(params_dev1)
    cpp_output = torch._to_functional_tensor(output_dev1)
    cpp_valid = torch._to_functional_tensor(valid_dev1)
    with pn._launch_device_context(cpp_probs, cpp_params, cpp_output, cpp_valid):
        pass
    assert entered_devices == []


def test_make_fx_and_torch_compile_contracts():
    backing = torch.zeros(2 * 4 * 17 + 17, dtype=torch.float32)
    probabilities = backing[: 2 * 4 * 17].view(2, 4, 17)
    params = torch.zeros((2, 6), dtype=torch.float32)
    output = torch.empty((2, 4, 17), dtype=torch.float32)
    valid = torch.ones((2, 4), dtype=torch.bool)

    def bad_partial(b, pa, va):
        p = b[: 2 * 4 * 17].view(2, 4, 17)
        o = b[17 : 17 + 2 * 4 * 17].view(2, 4, 17)
        validate_probability_normalization(p, pa, o, va)
        return o

    for mode in ("fake", "real"):
        with pytest.raises(ValueError, match="disjoint or identical"):
            make_fx(bad_partial, tracing_mode=mode)(backing, params, valid)

    def bad_param_overlap(p, o, va):
        pa = o.view(-1)[: 2 * 6].view(2, 6)
        validate_probability_normalization(p, pa, o, va)
        return o

    for mode in ("fake", "real"):
        with pytest.raises(ValueError, match="must not overlap"):
            make_fx(bad_param_overlap, tracing_mode=mode)(probabilities, output, valid)

    def bad_neg_view(p, pa, o, va):
        validate_probability_normalization(torch._neg_view(p), pa, o, va)
        return o

    for mode in ("fake", "real"):
        with pytest.raises(ValueError, match="lazy-negated"):
            make_fx(bad_neg_view, tracing_mode=mode)(probabilities, params, output, valid)

    # Direct make_fx preserves _guard_storage in the traced graph: real-mode tracing rejects
    # separate overlapping frombuffer wrappers immediately, and replaying a fake-traced graph
    # rejects shifted views and misaligned buffers at runtime.
    raw_fx = bytearray((2 * 4 * 17 + 8) * 4)
    p_fx = torch.frombuffer(raw_fx, dtype=torch.float32, count=2 * 4 * 17, offset=0).view(2, 4, 17)
    o_fx_shift = torch.frombuffer(raw_fx, dtype=torch.float32, count=2 * 4 * 17, offset=4).view(2, 4, 17)
    misaligned_fx = torch.frombuffer(raw_fx, dtype=torch.float32, count=2 * 4 * 17, offset=1).view(2, 4, 17)

    def ok_validate(p, pa, o, va):
        validate_probability_normalization(p, pa, o, va, vocabulary=17)
        return o + 0

    with pytest.raises(ValueError, match="disjoint or identical"):
        make_fx(ok_validate, tracing_mode="real")(p_fx, params, o_fx_shift, valid)
    traced_fx = make_fx(ok_validate, tracing_mode="fake")(probabilities, params, output, valid)
    assert traced_fx(probabilities, params, output, valid).shape == output.shape
    with pytest.raises(ValueError, match="disjoint or identical"):
        traced_fx(p_fx, params, o_fx_shift, valid)
    with pytest.raises(ValueError, match="naturally aligned"):
        traced_fx(misaligned_fx, params, output, valid)

    # Standalone make_fx replay rejects changed params row stride when param_stride is traced.
    strided_params = torch.zeros((2, 12), dtype=torch.float32)[:, :6]

    def guarded_stride(p, pa, o, va):
        pn._guard_storage(o, [va], [p, pa], p.shape[0], pa.stride(0))
        return o + 0

    traced_stride = make_fx(guarded_stride, tracing_mode="fake")(probabilities, strided_params, output, valid)
    assert traced_stride(probabilities, strided_params, output, valid).shape == output.shape
    with pytest.raises(ValueError, match="traced stride"):
        traced_stride(probabilities, params, output, valid)
    with pytest.raises(ValueError, match="contiguous"):
        traced_stride(probabilities.transpose(1, 2), strided_params, output, valid)

    # Lifted scratch inputs in make_fx replay must also remain contiguous.
    maxima_s = torch.empty((8, 1), dtype=torch.float32)
    masses_s = torch.empty((8, 1), dtype=torch.float32)
    totals_s = torch.empty((8,), dtype=torch.float32)

    def guarded_scratch(p, pa, o, va, mx, ms, tot):
        pn._guard_storage(o, [va, mx, ms, tot], [p, pa], p.shape[0], pa.stride(0))
        return o + 0

    traced_scratch = make_fx(guarded_scratch, tracing_mode="fake")(
        probabilities, strided_params, output, valid, maxima_s, masses_s, totals_s
    )
    assert traced_scratch(probabilities, strided_params, output, valid, maxima_s, masses_s, totals_s).shape == output.shape
    with pytest.raises(ValueError, match="contiguous"):
        traced_scratch(
            probabilities, strided_params, output, valid, maxima_s, masses_s, torch.empty((1,), dtype=torch.float32).expand(8)
        )

    # Tracing distinct same-storage views under make_fx must NOT bake IN_PLACE=True,
    # so replaying the traced graph with disjoint buffers remains sound.
    in_place_flags = []

    def trace_in_place(p, pa, o, va):
        in_place_flags.append(pn._validate_operands(p, pa, o, va, vocabulary=17))
        return o + 0

    traced_same = make_fx(trace_in_place, tracing_mode="fake")(
        probabilities, params, probabilities.view_as(probabilities), valid
    )
    assert in_place_flags == [False]
    assert traced_same(probabilities, params, output, valid).shape == output.shape

    def compiled_validate_separate(p, pa, o, va):
        validate_probability_normalization(p, pa, o, va, vocabulary=17)
        return o + 0

    counter = CompileCounter()
    res = torch.compile(compiled_validate_separate, backend=counter, fullgraph=True)(
        probabilities, params, output, valid
    )
    assert res.shape == output.shape
    assert counter.frame_count == 1

    def compiled_validate_inplace(p, pa, va):
        validate_probability_normalization(p, pa, p, va, vocabulary=17)
        return p + 0

    counter2 = CompileCounter()
    res2 = torch.compile(compiled_validate_inplace, backend=counter2, fullgraph=True)(
        probabilities, params, valid
    )
    assert res2.shape == probabilities.shape
    assert counter2.frame_count == 1

    # Compiled Inductor graph enforces runtime overlap and alignment rejection
    # across distinct views without recompiling (error_on_recompile=True).
    torch._dynamo.reset()
    compiled_inductor = torch.compile(
        compiled_validate_separate, backend="inductor", fullgraph=True, dynamic=False
    )
    assert compiled_inductor(probabilities, params, output, valid).shape == output.shape
    shifted_output = backing[17 : 17 + 2 * 4 * 17].view(2, 4, 17)
    raw = bytearray((2 * 4 * 17 + 8) * 4)
    misaligned = torch.frombuffer(raw, dtype=torch.float32, count=2 * 4 * 17, offset=1).view(2, 4, 17)
    with torch._dynamo.config.patch(error_on_recompile=True):
        # Exact same-span distinct view is accepted.
        assert compiled_inductor(probabilities, params, probabilities.view_as(probabilities), valid).shape == output.shape
        # Partially overlapping distinct views are rejected at runtime.
        with pytest.raises(ValueError, match="disjoint or identical"):
            compiled_inductor(probabilities, params, shifted_output, valid)
        # Misaligned concrete buffer is rejected at runtime.
        with pytest.raises(ValueError, match="naturally aligned"):
            compiled_inductor(misaligned, params, output, valid)


@pytest.mark.parametrize("vocabulary", [17, 65537, 129280, 262144])
def test_sm120_ptx_uses_int64_indexing_and_zero_spills(vocabulary, tmp_path):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    target = GPUTarget("cuda", 120, 32)
    blocks = triton.cdiv(vocabulary, pn._BLOCK)
    reduce = triton.next_power_of_2(blocks)
    triton_bin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin"
    ptxas_path = triton_bin / "ptxas-blackwell"
    if not ptxas_path.is_file():
        ptxas_path = triton_bin / "ptxas"
    ptxas = str(ptxas_path) if ptxas_path.is_file() else None

    specs = [
        (
            "maxima",
            pn._maxima,
            {"Probabilities": "*fp32", "Params": "*fp32", "Maxima": "*fp32"},
            {"V": vocabulary, "WIDTH": 4, "PARAM_STRIDE": 6, "BLOCKS": blocks, "BLOCK": pn._BLOCK},
            {},
        ),
        (
            "filter_oop",
            pn._filter,
            {"Probabilities": "*fp32", "Params": "*fp32", "Maxima": "*fp32", "Masses": "*fp32", "Output": "*fp32"},
            {
                "V": vocabulary,
                "WIDTH": 4,
                "PARAM_STRIDE": 6,
                "BLOCKS": blocks,
                "REDUCE": reduce,
                "BLOCK": pn._BLOCK,
                "IN_PLACE": False,
            },
            {"enable_fp_fusion": False},
        ),
        (
            "filter_inplace",
            pn._filter,
            {"Probabilities": "*fp32", "Params": "*fp32", "Maxima": "*fp32", "Masses": "*fp32", "Output": "*fp32"},
            {
                "V": vocabulary,
                "WIDTH": 4,
                "PARAM_STRIDE": 6,
                "BLOCKS": blocks,
                "REDUCE": reduce,
                "BLOCK": pn._BLOCK,
                "IN_PLACE": True,
            },
            {"enable_fp_fusion": False},
        ),
        (
            "totals",
            pn._totals,
            {"Masses": "*fp32", "Totals": "*fp32", "Valid": "*i1"},
            {"BLOCKS": blocks, "REDUCE": reduce},
            {},
        ),
        (
            "apply",
            pn._apply,
            {"Output": "*fp32", "Valid": "*i1", "Totals": "*fp32"},
            {"V": vocabulary, "BLOCK": pn._BLOCK},
            {},
        ),
    ]

    for name, kernel, sig, constexprs, options in specs:
        src = ASTSource(fn=kernel, signature=sig, constexprs=constexprs)
        compiled = triton_compile(src, target=target, options=options)
        ttir = compiled.asm["ttir"]
        ptx = compiled.asm["ptx"]
        addptr_lines = [line for line in ttir.splitlines() if "tt.addptr " in line]
        assert addptr_lines, f"{name} TTIR missing tt.addptr instructions"
        for line in addptr_lines:
            assert "i64" in line and "i32" not in line.split("tt.addptr", 1)[1], (
                f"{name} (V={vocabulary}) uses 32-bit pointer offset in TTIR: {line}"
            )
        assert ".local " not in ptx, f"{name} (V={vocabulary}) emitted local spill storage in PTX"
        if ptxas is not None:
            ptx_path = tmp_path / f"{name}_{vocabulary}.ptx"
            cubin_path = tmp_path / f"{name}_{vocabulary}.cubin"
            ptx_path.write_text(ptx)
            proc = subprocess.run(
                [ptxas, "-arch=sm_120a", "--warn-on-spills", "--warning-as-error", str(ptx_path), "-o", str(cubin_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"ptxas failed for {name} (V={vocabulary}): {proc.stderr}"


@pytest.mark.parametrize("vocabulary", [17, 4097])
@pytest.mark.parametrize("in_place", [False, True])
def test_interpreted_kernels_match_reference(vocabulary, in_place):
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires TRITON_INTERPRET=1")

    batch, width = 5, 2
    rows = batch * width
    blocks = triton.cdiv(vocabulary, pn._BLOCK)
    reduce = triton.next_power_of_2(blocks)

    probs = torch.zeros((batch, width, vocabulary), dtype=torch.float32)
    flat = probs.view(rows, vocabulary)
    flat[0] = torch.linspace(0.01, 1.0, vocabulary)
    flat[1, 0] = 1e-40  # subnormal positive row normalized under min_p=0.0
    flat[2, :3] = torch.tensor([float("nan"), 0.5, 0.5])  # mixed NaN + positive under min_p=0.2
    flat[3, 0] = float("inf")
    flat[3, 1] = 0.5
    flat[4, :4] = torch.tensor([-1.0, -0.0, 0.0, 0.25])  # under min_p=1.1 (filters all)
    flat[5].fill_(-1.0)
    flat[6, :3] = torch.tensor([0.1, 0.2, 0.7])  # under negative min_p=-0.5
    flat[7, :4] = torch.tensor([-1.0, -0.0, 0.0, 0.25])  # under negative min_p=-0.5
    flat[8].fill_(float("nan"))  # all-NaN under min_p=NaN
    flat[9, :3] = torch.tensor([0.2, 0.3, 0.5])  # positive row invalidated by min_p=NaN

    params = torch.zeros((batch, 12), dtype=torch.float32)[:, :6]
    params[:, 2] = torch.tensor([0.0, 0.2, 1.1, -0.5, float("nan")], dtype=torch.float32)
    incoming = torch.tensor(
        [[True, True], [True, True], [True, False], [True, True], [True, True]],
        dtype=torch.bool,
    )

    expected, expected_valid = _reference_normalize(probs, params, incoming)

    src = probs.clone()
    out = src if in_place else torch.full_like(probs, float("nan"))
    valid = incoming.clone()
    maxima = torch.full((rows, blocks), float("nan"), dtype=torch.float32)
    masses = torch.full((rows, blocks), float("nan"), dtype=torch.float32)
    totals = torch.full((rows,), float("nan"), dtype=torch.float32)

    grid = (rows, blocks)
    with nullcontext():
        pn._maxima[grid](src, params, maxima, vocabulary, width, params.stride(0), blocks, pn._BLOCK)
        pn._filter[grid](
            src,
            params,
            maxima,
            masses,
            out,
            vocabulary,
            width,
            params.stride(0),
            blocks,
            reduce,
            pn._BLOCK,
            in_place,
        )
        pn._totals[(rows,)](masses, totals, valid, blocks, reduce)
        pn._apply[grid](out, valid, totals, vocabulary, pn._BLOCK)

    torch.testing.assert_close(valid, expected_valid, rtol=0, atol=0)
    torch.testing.assert_close(out, expected, rtol=2e-6, atol=1e-7)
