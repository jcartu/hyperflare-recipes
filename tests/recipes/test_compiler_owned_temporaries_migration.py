# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and functional regression tests for Step-5 and Muse Spark temporary migration (MiMo V2 landed in #260)."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard


def _rms_norm(values, weight, eps=1e-6, *, zero_centered=False):
    x = values.float()
    gain = (1.0 + weight.float()) if zero_centered else weight.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * gain).to(values.dtype)


class _StepNorm:
    def __init__(self, weight, eps=1e-6):
        self.weight, self.eps = weight, eps

    def __call__(self, source, residual=None):
        if residual is not None:
            source.add_(residual)
        return _rms_norm(source, self.weight, self.eps, zero_centered=True).bfloat16()


class _StepReducedNorm:
    def __init__(self, weight, eps=1e-6):
        self.weight, self.eps = weight, eps

    def __call__(self, update, residual):
        residual.add_(update.float())
        return _rms_norm(residual, self.weight, self.eps, zero_centered=True).bfloat16()


class _StepReducedAdd:
    def __call__(self, update, residual):
        residual.add_(update.float())
        return residual


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("final_add", [False, True])
@pytest.mark.parametrize("draft", [False, True])
def test_step5_decoder_functional_matches_reference(fused, final_add, draft):
    from hyperflare_recipes.recipes.step5.decoder import PreparedDecoder, PreparedDecoderLayer

    if final_add and not fused:
        pytest.skip("final_add only applies when fused collectives are enabled")

    torch.manual_seed(7)
    tokens, hidden, vocabulary = 4, 16, 12
    embedding = (torch.randn(tokens, hidden) * 0.25).bfloat16()
    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder.weights = SimpleNamespace(draft=(1,) if draft else None)
    decoder.mode = "verify"
    decoder.vision = None
    decoder.scoring = decoder.score_norm = None
    decoder.scratch = SimpleNamespace(placeholder=torch.empty(1))
    decoder.metadata = SimpleNamespace(placeholder=torch.empty(1))
    decoder.auxiliary = torch.empty(1)
    decoder.sampled_hidden = torch.empty(1)
    decoder.embedding = SimpleNamespace(
        lookup=lambda *, token_ids, num_rows: embedding,
        gather=lambda local: local,
    )
    decoder.layers = []
    reference_layers = []
    weights = [
        SimpleNamespace(
            input_norm=(torch.randn(hidden) * 0.1).bfloat16(),
            post_attention_norm=(torch.randn(hidden) * 0.1).bfloat16(),
        )
        for _ in range(2)
    ]

    for index, gains in enumerate(weights):
        aw = (torch.randn(hidden, hidden) * 0.15).bfloat16()
        fw = (torch.randn(hidden, hidden) * 0.15).bfloat16()
        layer = PreparedDecoderLayer.__new__(PreparedDecoderLayer)
        nn.Module.__init__(layer)
        layer.attention = (
            lambda source, *, metadata, proposal=None, w=aw: (source @ w, (source.clone(),))
        )
        layer.attention.release_examples = lambda: None
        layer.feed_forward = lambda source, *, metadata=None, w=fw: (source @ w).float()
        layer.feed_forward.scratch = torch.empty(1)
        layer.input_norm = None if fused and index else _StepNorm(gains.input_norm)
        layer.fused_attention = fused
        layer.post_attention_norm = (
            _StepReducedNorm(gains.post_attention_norm) if fused else _StepNorm(gains.post_attention_norm)
        )
        layer.output_norm = _StepReducedNorm(weights[index + 1].input_norm) if fused and index + 1 < 2 else None
        layer.output_add = _StepReducedAdd() if (final_add and index == 1) else None
        decoder.layers.append(layer)
        reference_layers.append((gains, aw, fw))

    final_weight = (torch.randn(hidden) * 0.1).bfloat16()
    decoder.norm = _StepNorm(final_weight)
    head = (torch.randn(hidden, vocabulary) * 0.1).bfloat16()
    decoder.head = lambda source: source @ head

    metadata = SimpleNamespace(
        token_ids=torch.arange(tokens),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        sample_indices=torch.tensor([0, 2]),
    )
    expected = embedding.float()
    for gains, aw, fw in reference_layers:
        h = _rms_norm(expected, gains.input_norm, zero_centered=True).bfloat16()
        expected = expected + (h @ aw).float()
        h = _rms_norm(expected, gains.post_attention_norm, zero_centered=True).bfloat16()
        expected = expected + (h @ fw).float()
    expected_hidden = _rms_norm(expected[metadata.sample_indices].bfloat16(), final_weight, zero_centered=True).bfloat16()

    hidden_states, logits, auxiliary, records = decoder(metadata)
    torch.testing.assert_close(hidden_states, expected_hidden, rtol=0, atol=0)
    torch.testing.assert_close(logits, expected_hidden @ head, rtol=0, atol=0)
    assert len(records) == 2
    if draft:
        torch.testing.assert_close(auxiliary[0], expected.bfloat16(), rtol=0, atol=0)
        assert torch.equal(auxiliary[1], embedding)
    else:
        assert auxiliary is None

    decoder.release_outputs()
    assert decoder.scratch is None and decoder.metadata is None and decoder.auxiliary is None
    assert all(layer.feed_forward.scratch is None for layer in decoder.layers)
    repeated = decoder(metadata)
    torch.testing.assert_close(repeated[0], hidden_states, rtol=0, atol=0)
    assert repeated[0].data_ptr() != hidden_states.data_ptr()


def test_step5_feedforward_forwards_num_valid_tokens_only_when_configured():
    from hyperflare_recipes.recipes.step5.decoder import PreparedFeedForward

    seen = []
    ffn = PreparedFeedForward.__new__(PreparedFeedForward)
    nn.Module.__init__(ffn)
    ffn.concurrent = None
    ffn.use_valid_tokens = True
    ffn.router_projection = lambda x: x
    ffn.router = lambda logits, *, num_valid_tokens=None: (
        seen.append(("router", num_valid_tokens)),
        SimpleNamespace(ids=torch.zeros((2, 1), dtype=torch.int32), weights=torch.ones((2, 1))),
    )[1]
    ffn.experts = lambda hidden, ids, weights, *, router_logits=None, num_valid_tokens=None: (
        seen.append(("experts", num_valid_tokens)),
        hidden,
    )[1]
    ffn.mlp = lambda hidden: hidden
    ffn.reduction = None

    metadata = SimpleNamespace(live_counts=torch.tensor([1, 1], dtype=torch.int32))
    out = ffn(torch.ones((2, 4), dtype=torch.bfloat16), metadata=metadata)
    assert out.shape == (2, 4)
    assert seen[0][0] == "router" and seen[0][1].tolist() == [1]
    assert seen[1][0] == "experts" and seen[1][1].tolist() == [1]

    seen.clear()
    ffn.use_valid_tokens = False
    ffn(torch.ones((2, 4), dtype=torch.bfloat16), metadata=metadata)
    assert seen == [("router", None), ("experts", None)]


def test_step5_accepted_context_keeps_only_the_committed_prefix():
    from hyperflare_recipes.recipes.step5.mtp import PreparedAcceptedContext

    hidden, width, rows = 4, 4, 3
    regions = {
        "draft.pending_tokens": torch.full((rows, width), 91, dtype=torch.int64),
        "draft.pending_hidden": torch.full((rows, width, hidden), 92, dtype=torch.bfloat16),
        "draft.pending_embedding": torch.full((rows, width, hidden), 93, dtype=torch.bfloat16),
        "draft.pending_count": torch.full((rows, 1), 94, dtype=torch.int32),
    }
    metadata = Metadata.allocate(6, 2, 1, "cpu")
    metadata.token_ids.copy_(torch.arange(6))
    metadata.query_start_loc.copy_(torch.tensor([0, 3, 6], dtype=torch.int32))
    metadata.state_rows.copy_(torch.tensor([1, 2]))
    target = torch.arange(24).reshape(6, hidden).bfloat16()
    context = PreparedAcceptedContext(
        SimpleNamespace(draft=(1, 2, 3)),
        metadata,
        SimpleNamespace(reserved_region=regions.__getitem__),
    ).functional()
    context((target, target + 32), torch.tensor([2, 0], dtype=torch.int32), metadata)
    assert regions["draft.pending_tokens"][1].tolist() == [0, 1, 0, 0]
    assert torch.equal(regions["draft.pending_hidden"][1, :2], target[:2])
    assert torch.equal(regions["draft.pending_embedding"][1, :2], (target + 32)[:2])
    assert regions["draft.pending_count"].flatten().tolist() == [94, 2, 94]
    assert (regions["draft.pending_hidden"][[0, 2]] == 92).all()
    assert context.metadata is None


@pytest.mark.parametrize("batch", [1, 2])
def test_step5_proposal_state_threads_pending_rows_and_preserves_inactive_history(batch):
    from hyperflare_recipes.recipes.step5.mtp import PreparedProposals

    rows, pending_width, hidden = 3, 4, 2
    regions = {
        "draft.pending_count": torch.tensor([[0], [2], [1]], dtype=torch.int32),
        "draft.pending_tokens": torch.arange(rows * pending_width).view(rows, pending_width),
        "draft.pending_hidden": torch.arange(rows * pending_width * hidden).view(rows, pending_width, hidden).bfloat16(),
        "draft.pending_embedding": torch.arange(rows * pending_width * hidden).view(rows, pending_width, hidden).bfloat16() + 32,
    }
    histories = tuple(
        torch.arange(rows * hidden).view(rows, hidden).bfloat16() + 64 * index
        for index in range(3)
    )
    proposal = PreparedProposals.__new__(PreparedProposals)
    proposal.batch, proposal.pending_width, proposal.depth, proposal.pitch = batch, pending_width, 1, 5
    proposal.pool = SimpleNamespace(reserved_region=regions.__getitem__)
    proposal.histories = histories
    proposal.embedding = lambda *, token_ids: token_ids[:, None].expand(-1, hidden).bfloat16()
    observed = []

    class Predictor:
        cache_only = False

        def __init__(self):
            self.layer = SimpleNamespace(attention=SimpleNamespace(commit=self.commit))

        def commit(self, counts, records, metadata):
            assert torch.equal(counts, torch.tensor([2, 0], dtype=torch.int32)[:batch])
            assert metadata.state_rows.tolist() == [1, 0][:batch]
            assert records is not None

        def __call__(self, source, metadata, *, embedded):
            assert metadata.requests.is_contiguous()
            observed.append((source.clone(), metadata, embedded.clone()))
            output = torch.where((metadata.positions >= 0)[:, None], source + embedded, 0)
            return output, output[metadata.sample_indices], (source, embedded)

    proposal.predictors = tuple((None, Predictor()) for _ in histories)
    states, active = torch.tensor([1, 2])[:batch], torch.tensor([True, False])[:batch]
    before = torch.tensor([10, 12])[:batch]
    state = proposal.begin(states)
    independent = proposal.begin(states)
    assert state.ids.data_ptr() != independent.ids.data_ptr()
    inactive_history = tuple(value[2].clone() for value in histories)
    logits, state = proposal.step(state, 0, torch.tensor([77, 78])[:batch], before, states, active)
    source, metadata, embedded = observed[0]
    assert state.ids[0, 2] == 77
    if batch > 1:
        assert state.ids[1, 1] == 0
    assert independent.ids[0, 2] != 77
    assert metadata.positions.tolist() == [8, 9, 10, -1, -1] + [-1] * (5 * (batch - 1))
    torch.testing.assert_close(source[0], histories[0][1], rtol=0, atol=0)
    torch.testing.assert_close(source[1:3], regions["draft.pending_hidden"][1, :2], rtol=0, atol=0)
    torch.testing.assert_close(logits[0], source[2] + embedded[2], rtol=0, atol=0)
    proposal.finish(state, before, states, active)
    assert regions["draft.pending_count"].flatten().tolist() == [0, 0, 1]
    for history, untouched in zip(histories, inactive_history, strict=True):
        assert torch.equal(history[2], untouched)
    torch.testing.assert_close(histories[0][1], regions["draft.pending_hidden"][1, 1], rtol=0, atol=0)


def test_step5_vision_attention_and_input_allocation_are_functional():
    from hyperflare_recipes.recipes.step5.vision import PreparedVision, VisionAttention

    operation = VisionAttention.__new__(VisionAttention)
    nn.Module.__init__(operation)
    operation.query_shape = (2, 1, 80)
    operation.qkv = nn.Linear(80, 240, dtype=torch.bfloat16)
    operation.output = nn.Linear(80, 80, dtype=torch.bfloat16)
    operation.bias = torch.zeros(80, dtype=torch.bfloat16)
    operation.reduction = lambda source: source
    cu = torch.tensor([0, 2], dtype=torch.int32)
    observed = []

    def attention(query, key, value, boundaries):
        assert boundaries is cu
        assert all(tensor.is_contiguous() for tensor in (query, key, value))
        observed.append((query, key, value))
        return value.clone()

    operation.attention = attention
    source = torch.randn(2, 80).bfloat16()
    output, auxiliary = operation(source, position_embeddings=(torch.ones(2, 1, 80), torch.zeros(2, 1, 80)), cu=cu)
    assert auxiliary is None and output.shape == source.shape and observed
    expected_value = operation.qkv(source).chunk(3, -1)[2].reshape(2, 1, 80)
    torch.testing.assert_close(observed[0][2], expected_value, rtol=0, atol=0)

    encoder = PreparedVision.__new__(PreparedVision)
    encoder.scratch = torch.empty(1)
    encoder.inputs = SimpleNamespace(vision_slot=torch.zeros(1, dtype=torch.int32))
    encoder.input_layout = {"patches": ((4, 588), torch.bfloat16), "cu": ((2,), torch.int32)}
    encoder.cu = torch.zeros(2, dtype=torch.int32)
    encoder.blocks = [SimpleNamespace(self_attn=SimpleNamespace(scratch=torch.empty(1)), mlp=SimpleNamespace(scratch=torch.empty(1)))]
    first = encoder.allocate_inputs()
    second = encoder.allocate_inputs()
    assert first["patches"].data_ptr() != second["patches"].data_ptr()
    encoder.release_outputs()
    assert encoder.scratch is None and encoder.cu is None
    assert encoder.blocks[0].self_attn.scratch is None and encoder.blocks[0].mlp.scratch is None


def test_muse_spark_decoder_functional_and_softcapped_scoring():
    from hyperflare_recipes.recipes.muse_spark.decoder import PreparedDecoder, SoftcappedProjection

    torch.manual_seed(11)
    tokens, hidden, vocab = 3, 8, 6
    decoder = PreparedDecoder.__new__(PreparedDecoder)
    embedded = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    decoder.embedding = lambda *, token_ids, num_rows: embedded
    decoder.embedding_norm = lambda x: x
    committed = []

    class _Attn:
        def __init__(self, idx):
            self.idx = idx

        def __call__(self, x, *, metadata):
            return x * 0.25, (self.idx, x.clone())

        def commit(self, counts, record, metadata):
            committed.append((self.idx, counts, record[0]))

    class Layer:
        def __init__(self, idx):
            self.input_layernorm = lambda x: x
            self.post_attention_layernorm = lambda x: x
            self.post_attention_residual_gate = lambda r, u: r + u
            self.pre_feedforward_layernorm = lambda x: x
            self.post_feedforward_layernorm = lambda x: x
            self.post_feedforward_residual_gate = lambda r, u: r + u
            self.self_attn = _Attn(idx)
            self.mlp = lambda x, *, metadata: x * 0.5

    decoder.layers = [Layer(idx) for idx in range(2)]

    decoder.norm = lambda x: x
    decoder.target_layers = (1,)
    decoder.auxiliary_shape = (tokens, hidden)
    decoder.auxiliary = torch.empty(tokens, hidden, dtype=torch.bfloat16)
    decoder.scratch = SimpleNamespace(placeholder=torch.empty(1))
    scored = []
    softcap = SoftcappedProjection(lambda s: s[:, :vocab] * 2.0, multiplier=0.5, softcap=20.0)
    decoder.scoring = lambda normalized: scored.append(softcap(normalized))
    decoder.head = lambda x: x[:, :vocab] * 2.0
    decoder.output_multiplier = 0.5
    decoder.softcap = 20.0

    metadata = SimpleNamespace(
        token_ids=torch.arange(tokens),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        sample_indices=torch.tensor([0, 2]),
    )
    selected, logits, auxiliary, records = decoder(metadata)
    expected_logits = torch.tanh(selected[:, :vocab] * 2.0 * 0.5 / 20.0) * 20.0
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
    assert len(scored) == 1 and scored[0].shape == (tokens, vocab)
    assert auxiliary.shape == (tokens, hidden)
    assert len(records) == 2

    decoder.commit(torch.tensor([2], dtype=torch.int32), records, metadata)
    assert [item[0] for item in committed] == [0, 1]
    assert [item[2] for item in committed] == [0, 1]

    decoder.release_outputs()
    assert decoder.scratch is None and decoder.auxiliary is None
    repeated = decoder(metadata)
    torch.testing.assert_close(repeated[1], logits, rtol=0, atol=0)
    assert repeated[1].data_ptr() != logits.data_ptr()


@pytest.mark.parametrize("bf16", [False, True])
def test_muse_spark_feedforward_masks_inactive_rows_and_forwards_live_counts(bf16):
    from hyperflare_recipes.recipes.muse_spark.decoder import PreparedFeedForward

    ffn = PreparedFeedForward.__new__(PreparedFeedForward)
    nn.Module.__init__(ffn)
    ffn.top_k = 2
    ffn.bf16 = bf16
    ffn.multiplier = 1.0
    ffn.scaling = 1.0
    ffn.correction = torch.zeros(4)
    ffn.router_projection = lambda x: torch.tensor([[4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0]])
    ffn.pre_projection = lambda x: x
    ffn.pre_gather = lambda x: x
    ffn.pre_norm = lambda x: x
    seen = {}

    if bf16:
        class _BF16:
            def run(self, src, ids, weights, live_counts):
                seen["ids"] = ids.clone()
                seen["weights"] = weights.clone()
                seen["live"] = live_counts.clone()
                return src[:, None, :].expand(-1, 2, -1).contiguous()
        ffn.routed = _BF16()
    else:
        def _routed(src, ids, weights, *, num_valid_tokens=None):
            seen["ids"] = ids.clone()
            seen["weights"] = weights.clone()
            seen["live"] = num_valid_tokens.clone()
            return src[:, None, :].expand(-1, 2, -1).contiguous()
        ffn.routed = _routed

    ffn.reduce = lambda x: x
    ffn.finalize = SimpleNamespace(run=lambda reduced, weights, ids, live: reduced.sum(1))
    ffn.post_projection = lambda x: x
    ffn.post_gather = lambda x: x

    metadata = SimpleNamespace(live_counts=torch.tensor([1, 1], dtype=torch.int32))
    out = ffn(torch.ones((2, 4), dtype=torch.bfloat16), metadata=metadata)
    assert out.shape == (2, 4)
    assert seen["live"].tolist() == [1]
    assert (seen["ids"][0] >= 0).all()
    assert seen["ids"][1].tolist() == [-1, -1]
    assert seen["weights"][1].tolist() == [0.0, 0.0]


def test_step5_feedforward_constructor_preserves_swiglu_limits_and_concurrent_overlap(monkeypatch):
    from hyperflare_recipes.recipes.step5 import decoder as step5_decoder

    mlp_calls = []
    overlap_calls = []
    finalizers = []

    class _FakeMLP:
        def __init__(self, *args, **kwargs):
            mlp_calls.append(kwargs)

        def functional(self, *, session):
            return self

    class _FakeProj:
        def __init__(self, *args, **kwargs):
            self.plan = "router_proj_plan"

        def functional(self, *, session):
            return self

    class _FakeRouter:
        def __init__(self, *args, **kwargs):
            self.plan = "router_plan"
            self.kwargs = kwargs

        def functional(self, *, session):
            return self

    class _FakeExperts:
        def __init__(self, *args, **kwargs):
            self.plan = "experts_plan"
            self.binding = SimpleNamespace(implementation="micro")

        def functional(self, *, session):
            return self

    class _FakeOverlap:
        def __init__(self, mlp, *, parallel_plans, session, workspace):
            self.parallel_plans = parallel_plans
            self.defer_launch = False
            overlap_calls.append(self)

        def functional(self, *, session):
            return self

    monkeypatch.setattr(step5_decoder, "PreparedMLP", _FakeMLP)
    monkeypatch.setattr(step5_decoder, "UnquantizedProjection", _FakeProj)
    monkeypatch.setattr(step5_decoder, "PreparedRouter", _FakeRouter)
    monkeypatch.setattr(step5_decoder, "PreparedRoutedExperts", _FakeExperts)
    monkeypatch.setattr(step5_decoder, "ConcurrentSharedExpert", _FakeOverlap)
    monkeypatch.setattr(step5_decoder, "register_finalizer", lambda session, fn, *, workspace=None: finalizers.append(fn))

    config = SimpleNamespace(text={
        "swiglu_limits": [7.0, 8.0],
        "swiglu_limits_shared": [9.0, 10.0],
        "moe_router_scaling_factor": 2.5,
    })

    def make_scratch(rows):
        return SimpleNamespace(
            normalized=torch.zeros(rows, 16, dtype=torch.bfloat16),
            shared=SimpleNamespace(gate_up=torch.zeros(1), intermediate=torch.zeros(1), output=torch.zeros(1)),
            dense=SimpleNamespace(gate_up=torch.zeros(1), intermediate=torch.zeros(1), output=torch.zeros(1)),
            router_logits=torch.zeros(rows, 4),
            router=SimpleNamespace(ids=torch.zeros(rows, 2, dtype=torch.int32), weights=torch.zeros(rows, 2)),
            experts=torch.zeros(rows, 16, dtype=torch.bfloat16),
            partial=torch.zeros(rows, 16),
            reduced=torch.zeros(rows, 16),
        )

    weights_routed = SimpleNamespace(mlp="mlp_w", router="router_w", correction="corr", experts="exp_w")
    ffn_small = step5_decoder.PreparedFeedForward(
        1, weights_routed, config, make_scratch(2), runtime=None, coordinator=None, session=None,
        name="l1.mlp", workspace="arena", overlap=True, reduce_output=False, num_valid_tokens=torch.tensor([2]),
    )
    assert mlp_calls[-1]["swiglu_limit"] == 10.0
    assert mlp_calls[-1]["round_silu"] is False
    assert mlp_calls[-1]["clamp_after_silu"] is True
    assert len(overlap_calls) == 1
    assert overlap_calls[0].parallel_plans == ("router_proj_plan", "router_plan", "experts_plan")
    assert len(finalizers) == 1
    finalizers[0]()
    assert ffn_small.concurrent.defer_launch is True

    # 2 < rows <= 256 with micro implementation: concurrent stays active, defer_launch must stay False
    ffn_medium = step5_decoder.PreparedFeedForward(
        1, weights_routed, config, make_scratch(8), runtime=None, coordinator=None, session=None,
        name="l1.mlp.mid", workspace="arena", overlap=True, reduce_output=False, num_valid_tokens=torch.tensor([8]),
    )
    assert ffn_medium.concurrent is not None
    finalizers[-1]()
    assert ffn_medium.concurrent.defer_launch is False

    # rows <= 2 with non-micro implementation: concurrent stays active, defer_launch must stay False
    class _CoopExperts(_FakeExperts):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.binding = SimpleNamespace(implementation="cooperative")

    monkeypatch.setattr(step5_decoder, "PreparedRoutedExperts", _CoopExperts)
    ffn_coop = step5_decoder.PreparedFeedForward(
        1, weights_routed, config, make_scratch(2), runtime=None, coordinator=None, session=None,
        name="l1.mlp.coop", workspace="arena", overlap=True, reduce_output=False, num_valid_tokens=torch.tensor([2]),
    )
    assert ffn_coop.concurrent is not None
    finalizers[-1]()
    assert ffn_coop.concurrent.defer_launch is False
    monkeypatch.setattr(step5_decoder, "PreparedRoutedExperts", _FakeExperts)

    # > 256 tokens must skip ConcurrentSharedExpert overlap
    ffn_large = step5_decoder.PreparedFeedForward(
        0, weights_routed, config, make_scratch(512), runtime=None, coordinator=None, session=None,
        name="l0.mlp", workspace="arena", overlap=True, reduce_output=False,
    )
    assert ffn_large.concurrent is None
    assert mlp_calls[-1]["swiglu_limit"] == 9.0

    # Dense layer uses swiglu_limits[layer]
    weights_dense = SimpleNamespace(mlp="mlp_w", router=None, correction=None, experts=None)
    step5_decoder.PreparedFeedForward(
        0, weights_dense, config, make_scratch(4), runtime=None, coordinator=None, session=None,
        name="dense.mlp", workspace="arena", overlap=True, reduce_output=False,
    )
    assert mlp_calls[-1]["swiglu_limit"] == 7.0


def test_step5_speculative_preparation_releases_declaration_examples():
    from hyperflare_recipes.recipes.step5.speculative import SpeculativePreparation

    requests = SimpleNamespace(capacity=4)
    pool = SimpleNamespace(backing=torch.empty(0))
    rng = SimpleNamespace(state=torch.zeros(4, dtype=torch.int64))
    offset = torch.zeros(4, dtype=torch.int64)
    generation = torch.zeros(4, dtype=torch.int64)
    owner = SpeculativePreparation(
        weights="w", pool=pool, inputs="in", requests=requests,
        scratch=SimpleNamespace(embedding=torch.empty(2, 16)),
        draft_scratch=SimpleNamespace(embedding=torch.empty(6, 16)),
        session=None, workspace=None, collectives={}, overlap=True,
        completion=None, frame=None, sequence=None, rng=rng,
        offset=offset, generation=generation,
    )
    owner.release_examples()
    assert owner.scratch is None and owner.draft_scratch is None
    assert owner.requests is requests and owner.pool is pool and owner.rng is rng
    assert owner.offset is offset and owner.generation is generation
