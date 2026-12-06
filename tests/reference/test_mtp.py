# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch

from qualify.mtp import MODEL_ID, REVISION, fixture_from_trace


def trace():
    layers = []
    for rows in (3, 1, 1):
        layers.append(torch.arange(48 * rows * 10240, dtype=torch.float32).reshape(48, rows, 10240).bfloat16().float())
    return {'model_id': MODEL_ID, 'revision': REVISION, 'prompt_tokens': [12, 34, 56],
            'teacher_tokens': [78, 90], 'layer_outputs': layers}


def test_pairs_shift_tokens_but_not_target_hidden_or_position(monkeypatch):
    def unexpected_cuda_access():
        pytest.fail("CPU draft fixtures must not access CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", unexpected_cuda_access)
    source = trace()
    fixture = fixture_from_trace(source)
    first, second = fixture['cases']
    assert first['token_ids'].tolist() == [34, 56, 78]
    assert first['positions'].tolist() == [0, 1, 2]
    assert torch.equal(first['hidden'], source['layer_outputs'][0][-1].bfloat16())
    assert second['token_ids'].tolist() == [90]
    assert second['positions'].tolist() == [3]
    assert torch.equal(second['hidden'], source['layer_outputs'][1][-1].bfloat16())
    assert fixture['unconsumed_target_contexts'] == 1


@pytest.mark.parametrize('change,match', [
    (lambda x: x.update(revision='other'), 'exact checkpoint'),
    (lambda x: x['layer_outputs'].pop(), 'one target context'),
    (lambda x: x['layer_outputs'].__setitem__(0, torch.zeros(48, 3, 2560)), 'four-stream'),
    (lambda x: x['layer_outputs'][0][-1].fill_(float('nan')), 'finite'),
    (lambda x: x['layer_outputs'][0][-1].fill_(0.1234567), 'exact BF16'),
])
def test_rejects_wrong_identity_alignment_or_lossy_feedback(change, match):
    source = trace()
    change(source)
    with pytest.raises(ValueError, match=match):
        fixture_from_trace(source)


def test_reference_tail_selection_is_explicit_and_metrics_use_reference_norm():
    from qualify.mtp import compare_output
    actual = {'residual': torch.tensor([[99., 99.], [3., 4.]]),
              'hidden': torch.tensor([[99., 99.], [3., 4.]]),
              'logits': torch.arange(12, dtype=torch.float32)[None]}
    reference = {'selected_rows': [1], 'residual': torch.tensor([[0., 4.]]),
                 'hidden': torch.tensor([[3., 4.]]), 'logits': actual['logits'].clone()}
    result = compare_output(actual, reference)
    assert result['residual']['relative_l2'] == .75
    assert result['hidden']['fp32_value_bits_equal']
    assert result['logits']['fp32_value_bits_equal']
    reference['selected_rows'] = [0]
    with pytest.raises(ValueError, match='exact request-tail'):
        compare_output(actual, reference)


def test_reference_tail_rejects_nonfinite_outputs():
    from qualify.mtp import compare_output
    actual = {'residual': torch.zeros(1, 2), 'hidden': torch.zeros(1, 2), 'logits': torch.zeros(1, 12)}
    reference = {'selected_rows': [0], **copy.deepcopy(actual)}
    reference['hidden'][0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        compare_output(actual, reference)


def test_stage_copies_preserve_return_identity_and_do_not_retain_mutable_view():
    from types import SimpleNamespace

    from qualify.mtp import StageTrace
    tensor = torch.tensor([[1., 2.], [3., 4.]])
    owner = SimpleNamespace(operation=lambda value: value)
    original = owner.operation
    trace = StageTrace()
    trace.wrap(owner, 'operation', after=lambda args, kwargs, result: trace.record('result', result))
    assert owner.operation(tensor) is tensor
    tensor.zero_()
    assert torch.equal(trace.buffers['result'], torch.tensor([[1., 2.], [3., 4.]]))
    trace.close()
    assert owner.operation is original


def test_hyperconnection_stage_trace_excludes_volatile_gate_workspace():
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
    )
    from qualify.mtp import StageTrace

    for method_name in ('mix_runtime', 'combine_runtime', 'combine_norm_runtime'):
        assert callable(getattr(PreparedHyperconnection, method_name))

    scratch = HyperconnectionScratch.allocate(2, torch.device('cpu'))
    scratch.gate_workspace.fill_(float('nan'))
    # Fill unused scratch buffers with distinct sentinel values to prove StageTrace
    # captures the live call operands rather than stale scratch storage.
    scratch.normalized.fill_(99.0)
    scratch.bottleneck.fill_(88.0)

    live_norm = torch.zeros((2, 10240), dtype=torch.bfloat16)
    live_projected = torch.full((2, 336), 1.5, dtype=torch.bfloat16)
    live_projected[:, 320:324] = 2.0
    live_bottleneck = torch.full((2, 320), 0.5, dtype=torch.bfloat16)
    live_mixed = torch.full((2, 2560), 3.0, dtype=torch.bfloat16)
    live_residual = torch.ones((2, 10240), dtype=torch.bfloat16)

    mixers = []
    originals = []
    for index in range(3):
        has_inj = index < 2
        mixer = PreparedHyperconnection.__new__(PreparedHyperconnection)
        mixer.scratch = scratch
        mixer.lowrank = 320
        mixer.has_injection = has_inj
        mixer.injection = scratch.injection_logits if has_inj else None

        orig_down = lambda norm: live_projected
        orig_gate = lambda bn, norm: live_mixed
        mixer.down = orig_down
        mixer.gate = orig_gate

        def make_mix(m):
            def mix_runtime(residual, normalized=None):
                norm = live_norm if normalized is None else normalized
                proj = m.down(norm)
                inj = proj[:, m.lowrank:m.lowrank + 4] if m.has_injection else None
                return m.gate(live_bottleneck, norm), inj
            return mix_runtime

        orig_mix = make_mix(mixer)
        mixer.mix_runtime = orig_mix
        orig_combine = orig_combine_norm = None
        if has_inj:
            orig_combine = lambda residual, block, inj: residual
            orig_combine_norm = lambda residual, block, inj: (residual, live_norm)
            mixer.combine_runtime = orig_combine
            mixer.combine_norm_runtime = orig_combine_norm
        originals.append((orig_down, orig_gate, orig_mix, orig_combine, orig_combine_norm))
        mixers.append(mixer)

    op = SimpleNamespace(attn_hc=mixers[0], mlp_hc=mixers[1], final_mixer=mixers[2],
                         feedback=lambda: None, attention=lambda: None, moe=lambda: None)
    trace = StageTrace()
    try:
        trace.install_flare(op)
        for mixer in mixers:
            mixed, inj = mixer.mix_runtime(live_residual)
            assert mixed is live_mixed
            if mixer.has_injection:
                assert torch.equal(inj, live_projected[:, 320:324])
            else:
                assert inj is None
        out_res, out_norm = mixers[0].combine_norm_runtime(live_residual, live_mixed, live_projected[:, 320:324])
        assert out_res is live_residual and out_norm is live_norm
        assert mixers[1].combine_runtime(live_residual, live_mixed, live_projected[:, 320:324]) is live_residual
        expected = {f'{prefix}_{field}' for prefix in ('attn', 'mlp', 'final')
                    for field in ('normalized', 'projected_down', 'bottleneck', 'mix')}
        expected.update(('attn_injection_logits', 'mlp_injection_logits', 'attn_residual', 'mlp_residual'))
        assert set(trace.buffers) == expected
        assert all(torch.isfinite(value).all() for value in trace.buffers.values())
        assert torch.equal(trace.buffers['attn_normalized'], live_norm)
        assert torch.equal(trace.buffers['attn_projected_down'], live_projected[:, :320])
        assert torch.equal(trace.buffers['attn_bottleneck'], live_bottleneck)
        assert torch.equal(trace.buffers['attn_injection_logits'], live_projected[:, 320:324])
        assert torch.equal(trace.buffers['attn_residual'], live_residual)
        live_norm.fill_(17)
        assert not trace.buffers['attn_normalized'].count_nonzero()
        assert scratch.gate_workspace.isnan().all()
    finally:
        trace.close()
    for mixer, (orig_down, orig_gate, orig_mix, orig_combine, orig_combine_norm) in zip(mixers, originals, strict=True):
        assert mixer.down is orig_down
        assert mixer.gate is orig_gate
        assert mixer.mix_runtime is orig_mix
        if orig_combine is not None:
            assert mixer.combine_runtime is orig_combine
            assert mixer.combine_norm_runtime is orig_combine_norm


def test_hyperconnection_stage_trace_records_functional_outputs_after_scratch_clear():
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.qwen38.hyperconnection import PreparedHyperconnection
    from qualify.mtp import StageTrace

    mixed = torch.ones((2, 2560), dtype=torch.bfloat16)
    injection = torch.full((2, 4), 2.0, dtype=torch.bfloat16)
    residual = torch.full((2, 10240), 3.0, dtype=torch.bfloat16)
    normalized = torch.full((2, 10240), 4.0, dtype=torch.bfloat16)
    projected = torch.full((2, 324), 5.0, dtype=torch.bfloat16)
    bottleneck = torch.full((2, 320), 6.0, dtype=torch.bfloat16)

    def make_functional_mixer(has_injection):
        mixer = PreparedHyperconnection.__new__(PreparedHyperconnection)
        mixer.scratch = None
        mixer.injection = None
        mixer.lowrank = 320
        mixer.has_injection = has_injection
        orig_down = lambda norm: projected
        orig_gate = lambda bn, norm: mixed
        mixer.down = orig_down
        mixer.gate = orig_gate

        def mix_runtime(res, norm=None):
            n = normalized if norm is None else norm
            mixer.down(n)
            return mixer.gate(bottleneck, n), (injection if has_injection else None)

        orig_mix = mix_runtime
        mixer.mix_runtime = orig_mix
        orig_combine = orig_combine_norm = None
        if has_injection:
            orig_combine = lambda res, block, inj: residual
            orig_combine_norm = lambda res, block, inj: (residual, normalized)
            mixer.combine_runtime = orig_combine
            mixer.combine_norm_runtime = orig_combine_norm
        return mixer, (orig_down, orig_gate, orig_mix, orig_combine, orig_combine_norm)

    attn_hc, attn_orig = make_functional_mixer(True)
    mlp_hc, mlp_orig = make_functional_mixer(True)
    final_mixer, final_orig = make_functional_mixer(False)
    op = SimpleNamespace(
        attn_hc=attn_hc,
        mlp_hc=mlp_hc,
        final_mixer=final_mixer,
        feedback=lambda: None,
        attention=lambda: None,
        moe=lambda: None,
    )
    trace = StageTrace()
    try:
        trace.install_flare(op)
        out_m, out_i = attn_hc.mix_runtime(residual)
        assert out_m is mixed and out_i is injection
        out_r, out_n = attn_hc.combine_norm_runtime(residual, mixed, injection)
        assert out_r is residual and out_n is normalized
        out_m, out_i = mlp_hc.mix_runtime(residual, normalized)
        assert out_m is mixed and out_i is injection
        assert mlp_hc.combine_runtime(residual, mixed, injection) is residual
        out_m, out_i = final_mixer.mix_runtime(residual)
        assert out_m is mixed and out_i is None
        expected = {
            f'{prefix}_{field}'
            for prefix in ('attn', 'mlp', 'final')
            for field in ('normalized', 'projected_down', 'bottleneck', 'mix')
        }
        expected.update(('attn_injection_logits', 'mlp_injection_logits', 'attn_residual', 'mlp_residual'))
        assert set(trace.buffers) == expected
        assert torch.equal(trace.buffers['attn_normalized'], normalized)
        assert torch.equal(trace.buffers['attn_projected_down'], projected[:, :320])
        assert torch.equal(trace.buffers['attn_bottleneck'], bottleneck)
        assert torch.equal(trace.buffers['attn_injection_logits'], injection)
        assert torch.equal(trace.buffers['attn_residual'], residual)
        assert torch.equal(trace.buffers['mlp_residual'], residual)
    finally:
        trace.close()
    for mixer, (orig_down, orig_gate, orig_mix, orig_combine, orig_combine_norm) in (
        (attn_hc, attn_orig),
        (mlp_hc, mlp_orig),
        (final_mixer, final_orig),
    ):
        assert mixer.down is orig_down
        assert mixer.gate is orig_gate
        assert mixer.mix_runtime is orig_mix
        if orig_combine is not None:
            assert mixer.combine_runtime is orig_combine
            assert mixer.combine_norm_runtime is orig_combine_norm

def test_stage_comparison_only_selects_declared_request_tail_and_records_missing_keys():
    from qualify.mtp import compare_output
    actual = {'residual': torch.zeros(2, 2), 'hidden': torch.zeros(2, 2), 'logits': torch.zeros(1, 12),
              'stages': {'feedback': torch.ones(2, 2), 'mlp_mix': torch.tensor([[1., 2.], [3., 4.]]),
                         'only_actual': torch.zeros(2, 2)}}
    reference = {'selected_rows': [1], 'residual': torch.zeros(1, 2), 'hidden': torch.zeros(1, 2),
                 'logits': torch.zeros(1, 12), 'stages': {'feedback': torch.ones(2, 2),
                 'mlp_mix': torch.tensor([[3., 4.]]), 'only_reference': torch.zeros(1, 2)}}
    measured = compare_output(actual, reference)
    assert measured['stages']['feedback']['selected_actual_rows'] is None
    assert measured['stages']['mlp_mix']['selected_actual_rows'] == [1]
    assert measured['stages']['mlp_mix']['fp32_value_bits_equal']
    assert measured['stage_coverage'] == {'missing_in_flare': ['only_reference'], 'missing_in_reference': ['only_actual']}


def test_functional_linear_observer_preserves_values_and_restores_function():
    import torch.nn.functional as functional

    from qualify.mtp import observe_functional_linear
    module = torch.nn.Linear(3, 2, bias=False)
    value = torch.tensor([[1., 2., 3.]])
    original, expected = functional.linear, module(value)
    with observe_functional_linear(module) as calls:
        actual = module(value)
        assert torch.equal(actual, expected)
    assert functional.linear is original
    assert calls == [{'modules': [''], 'source_shape': [1, 3], 'weight_shape': [2, 3],
                      'source_dtype': 'torch.float32', 'weight_dtype': 'torch.float32', 'output_dtype': 'torch.float32'}]
    with pytest.raises(RuntimeError, match='observer test'):
        with observe_functional_linear(module):
            raise RuntimeError('observer test')
    assert functional.linear is original
