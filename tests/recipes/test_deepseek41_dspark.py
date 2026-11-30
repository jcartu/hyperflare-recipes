# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DSpark capacity declarations and packed verification coordinates."""

from dataclasses import replace

import pytest
import torch

from ignition.parameters import SpeculationParameters
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.config import DSparkConfig
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE


def test_dspark_preparation_and_recipe_draft_defaults():
    base = PreparationConfig()
    config = replace(base, parameters=replace(base.parameters, max_concurrency=4))
    assert config.speculative_widths == (1, 2, 3, 4, 5, 6)
    assert config.draft_tokens == 5 and config.decode_tokens == 24
    assert config.packed_verification
    assert config.draft_prefix_selection == "gpu"
    assert RECIPE.speculation.draft_tokens == 7 and RECIPE.max_draft_tokens == 7
    assert RECIPE.speculation.adaptive
    plain = replace(base, parameters=replace(base.parameters, speculation=None))
    assert plain.speculative_shapes == ()
    assert plain.draft_tokens == 0
    with pytest.raises(ValueError):
        replace(
            base,
            parameters=replace(
                base.parameters,
                speculation=SpeculationParameters(draft_tokens=8, max_draft_tokens=8, token_capacity=128,
                                                  packed_verification=True, draft_prefix_selection="gpu", graph_budget=64),
            ),
        )


@pytest.mark.parametrize("draft,markov", [(None, None), ("nvfp4", None), (None, "nvfp4"), ("nvfp4", "nvfp4")])
def test_draft_precision_preserves_graph_capacities(draft, markov):
    from hyperflare_recipes.recipes.deepseek4.bootstrap import PreparationConfig as V4Config

    for configuration in (PreparationConfig, V4Config):
        base = configuration()
        control = replace(base, parameters=replace(base.parameters, max_concurrency=16))
        candidate = replace(
            control,
            parameters=replace(
                control.parameters,
                draft_quantization=replace(
                    control.parameters.draft_quantization,
                    draft_head_quantization=draft,
                    markov_head_quantization=markov,
                ),
            ),
        )
        if configuration is V4Config:
            assert candidate.speculative_round_shapes == control.speculative_round_shapes
        else:
            assert candidate.speculative_shapes == control.speculative_shapes
        assert candidate.prefill_capacities == control.prefill_capacities
        if draft or markov:
            with pytest.raises(ValueError, match="positive learned"):
                replace(candidate, parameters=replace(candidate.parameters, speculation=None))


def test_mxfp8_draft_head_preserves_deepseek41_capacities_and_markov_precision():
    from hyperflare_recipes.recipes.deepseek4.bootstrap import PreparationConfig as V4Config

    base = PreparationConfig()
    control = replace(base, parameters=replace(base.parameters, max_concurrency=16))
    candidate = replace(
        control,
        parameters=replace(
            control.parameters,
            draft_quantization=replace(control.parameters.draft_quantization, draft_head_quantization="mxfp8"),
        ),
    )
    assert candidate.speculative_shapes == control.speculative_shapes
    assert candidate.prefill_capacities == control.prefill_capacities
    assert candidate.markov_head_quantization is None
    v4_base = V4Config()
    with pytest.raises(ValueError, match="DeepSeek V4 draft head"):
        replace(
            v4_base,
            parameters=replace(
                v4_base.parameters,
                draft_quantization=replace(v4_base.parameters.draft_quantization, draft_head_quantization="mxfp8"),
            ),
        )


@pytest.mark.parametrize("width", range(1, 9))
def test_explicit_draft_limit_sizes_the_parallel_block(width):
    base = PreparationConfig()
    drafts = width - 1
    spec = SpeculationParameters(
        draft_tokens=drafts, max_draft_tokens=7, token_capacity=128,
        packed_verification=drafts > 0, draft_prefix_selection="gpu" if drafts > 0 else "cpu",
        graph_budget=64 if drafts > 0 else None,
    )
    config = replace(base, parameters=replace(base.parameters, max_concurrency=4, speculation=spec))
    assert config.draft_tokens == width - 1
    assert config.decode_tokens == 4 * width
    assert config.packed_verification == (width > 1)


def test_native_dspark_geometry():
    text = dict(num_nextn_predict_layers=3, dspark_block_size=5, dspark_noise_token_id=128799,
        dspark_target_layer_ids=[37, 38, 39], dspark_markov_rank=256, dspark_n_routed_experts=128,
        dspark_num_experts_per_tok=3, num_hidden_layers=40, vocab_size=129280, compress_ratios=[0] * 43)
    assert DSparkConfig.from_text(text).target_layers == (37, 38, 39)
    assert DSparkConfig.from_text({**text, "dspark_block_size": 7}).block_size == 7
    with pytest.raises(ValueError):
        DSparkConfig.from_text({**text, "dspark_target_layer_ids": [39, 37, 38]})


def test_verification_packs_partial_and_inactive_requests_without_crossing_sequences():
    metadata = Metadata.allocate(24, 4, 8, "cpu", samples=24)
    tokens = torch.arange(24).view(4, 6) + 100
    pages = torch.arange(32, dtype=torch.int32).view(4, 8)
    metadata.set(torch.tensor([127, 80, 200, 4]), torch.tensor([3, 0, 1, 5]),
        torch.tensor([3, 4, 5, 6]), pages, tokens, torch.tensor([4]))
    assert metadata.live_counts.tolist() == [9, 4]
    assert metadata.query_start_loc.tolist() == [0, 3, 3, 4, 9]
    assert metadata.token_ids[:9].tolist() == [100, 101, 102, 112, 118, 119, 120, 121, 122]
    assert metadata.positions[:9].tolist() == [127, 128, 129, 200, 4, 5, 6, 7, 8]
    assert metadata.positions[9:].eq(-1).all()
    assert metadata.state_rows.tolist() == [3, 0, 5, 6]
    assert metadata.sample_indices.view(4, 6)[:, 0].tolist() == [0, 3, 3, 4]


def test_single_token_verification_packs_page_tables_across_inactive_rows():
    metadata = Metadata.allocate(4, 4, 8, "cpu")
    pages = torch.arange(32, dtype=torch.int32).view(4, 8)
    metadata.set(torch.tensor([127, 80, 200, 4]), torch.tensor([1, 0, 1, 0]),
        torch.tensor([3, 4, 5, 6]), pages, torch.tensor([[10], [11], [12], [13]]), torch.tensor([4]))
    assert metadata.token_ids.tolist() == [10, 12, 0, 0]
    assert metadata.positions.tolist() == [127, 200, -1, -1]
    assert torch.equal(metadata.token_page_table[:2], pages[[0, 2]])
    assert torch.equal(metadata.page_table, pages)


@pytest.mark.parametrize("world", [1, 4])
def test_decode_page_tables_follow_packed_tokens_across_inactive_rows(world):
    from types import SimpleNamespace
    from hyperflare_recipes.components.paged_batch import BatchInputs, PreparedBatch

    inputs = BatchInputs.allocate(4, 8, "cpu", capacity=4)
    inputs.row_slot_ids.copy_(torch.tensor([3, 1, 0, 2]))
    inputs.live_rows.fill_(4)
    inputs.token_ids.copy_(torch.tensor([10, 11, 12, 13]))
    inputs.request_state_rows[:, 0].copy_(torch.tensor([1, 2, 3, 4]))
    inputs.page_tables.copy_(torch.arange(32).view(4, 8))
    batch = PreparedBatch.__new__(PreparedBatch)
    batch.inputs = inputs
    batch.requests = SimpleNamespace(capacity=4, status=torch.ones(4, dtype=torch.int32),
        error_code=torch.zeros(4, dtype=torch.int32), generation=torch.zeros(4, dtype=torch.int64))
    batch.metadata = None
    batch.token_state = SimpleNamespace(gather=lambda: (torch.tensor([20, 21, 22, 23]),
        torch.tensor([127, 80, 200, 4]), None, torch.tensor([1, 0, 1, 0])))
    batch.shard = SimpleNamespace(world_size=world)
    batch.rows, batch.tokens, batch.mode = 4, 4, "decode"
    batch.present = torch.ones(4, dtype=torch.bool)
    batch.sample_count, batch.max_query_tokens = 4, 1
    metadata = batch.begin(torch.tensor([[0, 0, 0, 0] + [batch.shard.world_size] * 4]), present=batch.present)
    assert metadata.token_ids.tolist() == [20, 22, 0, 0]
    assert metadata.positions.tolist() == [127, 200, -1, -1]
    assert torch.equal(metadata.token_page_table[:2], inputs.page_tables[[3, 0]])



def test_vocabulary_parallel_sampling_requires_exact_retained_proposal_formats():
    default = PreparationConfig()
    base = replace(
        default,
        parameters=replace(
            default.parameters,
            vocabulary_parallel_sampling=True,
            draft_quantization=replace(default.parameters.draft_quantization, markov_head_quantization="fp8"),
        ),
    )
    assert base.draft_tokens > 0
    assert replace(
        base,
        parameters=replace(
            base.parameters,
            draft_quantization=replace(base.parameters.draft_quantization, markov_head_quantization=None),
        ),
    ).vocabulary_parallel_sampling
    with pytest.raises(ValueError, match="BF16 or row-scaled FP8"):
        replace(
            base.parameters,
            draft_quantization=replace(base.parameters.draft_quantization, markov_head_quantization="nvfp4"),
        )
    with pytest.raises(ValueError, match="positive learned"):
        replace(base.parameters, speculation=None)


def test_draft_confidence_consumes_local_hidden_before_head_normalization():
    from types import SimpleNamespace

    from hyperflare_recipes.components.parallel_draft import DraftProposalState
    from hyperflare_recipes.components.split_draft import PreparedDraftConfidence
    from hyperflare_recipes.recipes.deepseek41.dspark import PreparedDraft

    embedding = torch.arange(32, dtype=torch.float32).view(8, 4).bfloat16() / 8
    norm = torch.tensor([1., 2., 3., 4.], dtype=torch.bfloat16)
    head = torch.arange(12, dtype=torch.float32).view(3, 4) / 16
    markov = torch.arange(16, dtype=torch.float32).view(8, 2) / 32
    confidence_weight = torch.arange(6, dtype=torch.float32).view(1, 6) / 16
    draft = object.__new__(PreparedDraft)
    draft.weights = SimpleNamespace(draft=SimpleNamespace(norm=norm),
        config=SimpleNamespace(text={"rms_norm_eps": 1e-5}))
    draft.embedding = lambda *, token_ids, num_rows: embedding[token_ids]
    draft.window_metadata = lambda metadata: None
    draft.layers = ()
    draft.head = lambda values: torch.nn.functional.linear(values.float(), head).bfloat16()
    confidence = object.__new__(PreparedDraftConfidence)
    confidence.batch, confidence.depth, confidence.offset = 2, 1, 1
    confidence.feature_dtype = torch.float32
    confidence.embedding = lambda *, token_ids: markov[token_ids]
    confidence.projection = lambda values: torch.nn.functional.linear(values, confidence_weight)

    def forward(metadata, candidates, active):
        logits, _, features = draft(metadata)
        proposal = DraftProposalState(torch.zeros(2, dtype=torch.int64), active,
            candidates, candidates[:, 1:], active[:, None], torch.zeros(2, dtype=torch.int64),
            metadata, features)
        return logits, features["head_hidden"], confidence(proposal)

    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    previous = None
    for tokens in (torch.tensor([[1, 2], [3, 4]]), torch.tensor([[4, 5], [6, 7]])):
        metadata = Metadata.pack(torch.zeros(2, dtype=torch.int64), torch.full((2,), 2, dtype=torch.int32),
            torch.tensor([1, 2]), torch.zeros((2, 1), dtype=torch.int32), tokens,
            torch.tensor([2], dtype=torch.int32), token_capacity=4, sample_count=4)
        active = torch.tensor([True, False])
        logits, features, actual = compiled(metadata, tokens, active)
        expected_features = embedding[tokens]
        torch.testing.assert_close(features, expected_features, rtol=0, atol=0)
        hidden = expected_features.view(4, 4).float()
        normalized = (hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + 1e-5) * norm.float()).bfloat16()
        torch.testing.assert_close(logits, torch.nn.functional.linear(normalized.float(), head).bfloat16(), rtol=0, atol=0)
        preceding = torch.where(active, tokens[:, 0], 0)
        expected = torch.nn.functional.linear(
            torch.cat((expected_features[:, 1].float(), markov[preceding]), dim=1), confidence_weight).sigmoid()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if previous is not None:
            torch.testing.assert_close(previous, embedding[torch.tensor([[1, 2], [3, 4]])], rtol=0, atol=0)
        previous = features


def test_ratio_two_compressor_commit_updates_even_pending_rows_and_preserves_inactive():
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedCompressor
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool

    cfg = ModelConfig({
        "num_hidden_layers": 4,
        "hidden_size": 5120,
        "sliding_window": 128,
        "rms_norm_eps": 1e-6,
        "compress_ratios": [0, 0, 2, 2],
        "kv_source_layer_ids": [2],
        "index_source_layer_ids": [2],
    }, {})
    pool = ContinuationPool.allocate(cfg, 5, 2, "cpu")
    metadata = Metadata.allocate(12, 3, 2, "cpu", samples=12)
    metadata.query_start_loc.copy_(torch.tensor([0, 4, 8, 12], dtype=torch.int32))
    metadata.starts.copy_(torch.tensor([127, 8, 88], dtype=torch.int64))
    metadata.state_rows.copy_(torch.tensor([1, 2, 3], dtype=torch.int64))
    op = PreparedCompressor.__new__(PreparedCompressor)
    op.pool, op.layer, op.ratio = pool, 2, 2
    values = torch.arange(12 * 512, dtype=torch.float32).view(12, 512)
    gates = -values
    for name in ("pending_values", "pending_gates", "pending_position"):
        pool.region("layer2." + name).fill_(42)
    op.commit(torch.tensor([2, 2, 0], dtype=torch.int32), (values, gates), metadata)
    assert pool.region("layer2.pending_position")[:, 0].tolist() == [42, 128, -1, 42, 42]
    assert torch.equal(pool.region("layer2.pending_values")[1], values[1])
    assert torch.equal(pool.region("layer2.pending_gates")[1], gates[1])
    assert pool.region("layer2.pending_values")[2:].eq(42).all()


def test_packed_proposal_depth_across_batches_and_budgets():
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _packed_proposal_depth

    for max_drafts in (5, 7):
        for batch in (1, 2, 4, 6, 8, 12, 16, 24, 32):
            upper = min(128, batch * max_drafts + batch)
            for packed_tokens in range(batch + 1, upper + 1):
                depth = _packed_proposal_depth(batch, packed_tokens, max_drafts)
                assert 1 <= depth <= max_drafts
                assert depth <= packed_tokens - batch
    assert _packed_proposal_depth(1, 2, 5) == 1
    assert _packed_proposal_depth(1, 6, 5) == 5
    assert _packed_proposal_depth(4, 5, 5) == 1
    assert _packed_proposal_depth(4, 12, 5) == 5
    assert _packed_proposal_depth(32, 64, 5) == 3
    assert _packed_proposal_depth(32, 128, 7) == 7


def test_prepared_draft_logit_slice_reuses_backbone_and_matches_full_block(monkeypatch):
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.deepseek41 import dspark

    batch, block, hidden_dim, vocab = 2, 8, 4, 6
    embedding_table = (torch.arange(16 * hidden_dim, dtype=torch.float32).view(16, hidden_dim) + 1) / 16
    norm_weight = torch.tensor([1., 1.5, 2., 2.5], dtype=torch.bfloat16)
    head_weight = (torch.arange(vocab * hidden_dim, dtype=torch.float32).view(vocab, hidden_dim) - 8) / 16

    layer_builds = []
    link_calls = []
    window_func_calls = []
    head_calls = []

    class FakeEmbedding:
        def __init__(self, weight, token_ids, out, *, num_rows, session, name):
            self.weight = weight

        def functional(self, *, session, dynamic_inputs):
            return self

        def __call__(self, *, token_ids, num_rows):
            return self.weight[token_ids]

    class FakeWindowMetadata:
        def __init__(self, metadata, *, mode, tokens, page_size, width):
            self.metadata = metadata

        def functional(self):
            window_func_calls.append(True)
            return self

        def __call__(self, metadata):
            return "indices"

    class FakeLayer:
        def __init__(self, idx, *args, **kwargs):
            layer_builds.append(idx)

        def __call__(self, incoming, pre_mix, metadata, indices, selection):
            # Distinct per-token shift across all 8 block positions.
            shifted = (incoming[0].float() + 0.125).bfloat16()
            return (shifted,), pre_mix, None, selection

    class FakeHead:
        def __init__(self, source, weight, local_out, out, **kwargs):
            self.rows = source.shape[0]
            self.weight = weight
            self.name = kwargs["name"]

        def functional(self, *, session):
            return self

        def __call__(self, hidden):
            assert hidden.shape[0] == self.rows
            head_calls.append((self.name, hidden.shape[0]))
            return torch.nn.functional.linear(hidden.float(), self.weight.float()).bfloat16()

    monkeypatch.setattr(dspark, "PreparedEmbedding", FakeEmbedding)
    monkeypatch.setattr(dspark, "Rotary", lambda cfg, dev: "rotary")
    monkeypatch.setattr(dspark, "AttentionIndices", FakeWindowMetadata)
    monkeypatch.setattr(dspark, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(dspark, "_link_fused_mhc_layers", lambda layers: link_calls.append(len(layers)))
    monkeypatch.setattr(dspark, "PreparedVocabularyProjection", FakeHead)
    monkeypatch.setattr(dspark, "register_finalizer", lambda session, fn: None)

    weights = SimpleNamespace(
        embedding=embedding_table.bfloat16(),
        head=head_weight.bfloat16(),
        shard=SimpleNamespace(rank=0, world_size=1),
        config=SimpleNamespace(text={"rms_norm_eps": 1e-5}),
        draft=SimpleNamespace(layers=[object(), object()], draft_head=None, norm=norm_weight),
    )
    scratch = SimpleNamespace(
        embedding=torch.empty((batch * block, hidden_dim), dtype=torch.bfloat16),
        hidden=torch.empty((batch * block, hidden_dim), dtype=torch.bfloat16),
        local_logits=torch.empty((batch * block, vocab), dtype=torch.bfloat16),
        logits=torch.empty((batch * block, vocab), dtype=torch.bfloat16),
    )
    metadata = Metadata.allocate(batch * block, batch, 4, "cpu", samples=batch * block)

    backbone = dspark.PreparedDraft(
        weights, scratch, metadata, pool=None, runtime=None, vocabulary_runtime=None,
        coordinator=None, session=None, name="proposal2x9.draft", workspace=None,
    )
    assert layer_builds == [0, 1]
    assert link_calls == [2]
    assert window_func_calls == [True]
    assert backbone.logit_pre_sliced is False
    assert backbone.logit_shape == (batch * block, vocab)

    sliced = dspark.PreparedDraft(
        weights, scratch, metadata, pool=None, runtime=None, vocabulary_runtime=None,
        coordinator=None, session=None, name="proposal2x4.draft", workspace=None,
        logit_slice=(1, 4), backbone=backbone,
    )
    assert layer_builds == [0, 1]
    assert link_calls == [2]
    assert window_func_calls == [True]
    assert sliced.embedding is backbone.embedding
    assert sliced.window_metadata is backbone.window_metadata
    assert sliced.layers is backbone.layers
    assert sliced.logit_pre_sliced is True
    assert sliced.head_hidden_shape == (batch * block, hidden_dim)
    assert sliced.logit_shape == (batch * 3, vocab)
    assert sliced.local_logit_shape == (batch * 3, vocab)

    tokens = torch.arange(batch * block, dtype=torch.int64).view(batch, block)
    run_meta = Metadata.pack(
        torch.zeros(batch, dtype=torch.int64),
        torch.full((batch,), block, dtype=torch.int32),
        torch.arange(batch, dtype=torch.int64),
        torch.zeros((batch, 4), dtype=torch.int32),
        tokens,
        torch.tensor([batch], dtype=torch.int32),
        token_capacity=batch * block,
        sample_count=batch * block,
    )
    full_logits, _, full_features = backbone(run_meta)
    slice_logits, _, slice_features = sliced(run_meta)
    assert slice_features["head_hidden"].shape == (batch, block, hidden_dim)
    assert torch.equal(slice_features["head_hidden"], full_features["head_hidden"])
    assert head_calls == [("proposal2x9.draft.head", batch * block), ("proposal2x4.draft.head", batch * 3)]
    assert torch.equal(slice_logits.view(batch, 3, vocab), full_logits.view(batch, block, vocab)[:, 1:4])

    for bad_slice in ((-1, 2), (3, 3), (2, block + 1)):
        with pytest.raises(ValueError, match="logit_slice"):
            dspark.PreparedDraft(
                weights, scratch, metadata, pool=None, runtime=None, vocabulary_runtime=None,
                coordinator=None, session=None, name="bad.draft", workspace=None,
                logit_slice=bad_slice, backbone=backbone,
            )


def test_parallel_draft_accepts_param_and_pre_sliced_logit_indexing():
    from functools import partial
    from types import SimpleNamespace

    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound, _draft_accepts_param
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _prepare_draft
    from hyperflare_recipes.recipes.deepseek41.dfly2 import PreparedDFly2Draft

    dspark_factory = partial(_prepare_draft, draft_vocabulary_runtime=None, mla_compute_mode="auto")
    assert _draft_accepts_param(dspark_factory, "logit_slice") is True
    assert _draft_accepts_param(dspark_factory, "backbone") is True
    assert _draft_accepts_param(PreparedDFly2Draft, "logit_slice") is False
    assert _draft_accepts_param(PreparedDFly2Draft, "backbone") is False

    # Verify non-vocab-parallel propose() uses i (not i + logit_offset) when logit_pre_sliced is True.
    requests = SimpleNamespace(
        capacity=2, vocab_size=5, histogram=torch.zeros(2, 5, dtype=torch.int32),
        consumed_tokens=torch.tensor([3, 7]), pending_token=torch.tensor([1, 2]),
        generation=torch.tensor([4, 5]), seed=torch.tensor([101, 102], dtype=torch.int64),
    )
    inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
        query_lengths=torch.tensor([3, 3], dtype=torch.int32),
        request_state_rows=torch.tensor([[1], [2]]),
        page_tables=torch.tensor([[0], [1]], dtype=torch.int32),
        live_rows=torch.tensor([2], dtype=torch.int32),
    )
    owner = SimpleNamespace(
        requests=requests, inputs=inputs, block_size=8, logit_offset=1,
        weights=SimpleNamespace(config=SimpleNamespace(draft=SimpleNamespace(noise_token=4))),
        generation=torch.tensor([4, 5]), offset=torch.tensor([0, 0]),
    )
    operation = object.__new__(PreparedParallelDraftRound)
    operation.owner, operation.batch, operation.width = owner, 2, 3
    operation.generate_proposals, operation.vocabulary_parallel = True, False
    operation.validator = SimpleNamespace(
        validate=lambda: (torch.zeros(1, 5), torch.tensor([True, True])),
        begin=lambda totals, present: SimpleNamespace(lengths=torch.tensor([1, 1])),
    )
    operation.validation = lambda values: values
    pre_sliced_logits = torch.arange(2 * 2 * 5, dtype=torch.bfloat16).view(2, 2, 5)

    class PreSlicedDraft:
        logit_pre_sliced = True

        def __call__(self, metadata):
            return pre_sliced_logits.view(4, 5), None, {"head_hidden": torch.zeros(2, 8, 4)}

    seen_source_logits = []

    class StepSampler:
        has_source_logits = True
        layout = {"probabilities": ((2, 1, 5), torch.float32), "valid": ((2, 1), torch.bool)}

        def __init__(self, idx):
            self.idx = idx

        def run(self, scratch, logits, *, source_logits, shortlist_ids, candidates, seed, offset, sampled):
            seen_source_logits.append((self.idx, source_logits.clone()))
            sampled.fill_(self.idx + 1)
            scratch["valid"].fill_(True)
            scratch["probabilities"].fill_(0.2)
            return scratch["probabilities"]

    operation.draft = PreSlicedDraft()
    operation.operations = None, (StepSampler(0), StepSampler(1)), None, None
    operation.shortlisted_selector = operation.selector = operation.markov = None
    operation.full_proposal = operation.proposal_block = None
    probabilities = torch.empty(2, 2, 5)
    operation.propose(probabilities=probabilities)
    assert len(seen_source_logits) == 2
    assert torch.equal(seen_source_logits[0][1], pre_sliced_logits[:, 0])
    assert torch.equal(seen_source_logits[1][1], pre_sliced_logits[:, 1])
