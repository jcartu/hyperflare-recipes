# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for MiniMax M3 selector-aware pre-sliced draft logits and narrowed packed widths."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import parallel_draft
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.components.split_draft import PreparedDraftConfidence
from hyperflare_recipes.recipes.minimax_m3 import draft as minimax_draft
from hyperflare_recipes.recipes.minimax_m3.bootstrap import (
    PreparationConfig,
    _packed_proposal_depth,
    _prepare_speculation_catalog,
)
from hyperflare_recipes.recipes.minimax_m3.draft import (
    PreparedDraft,
    RoundCombinedLogitsSelector,
    round_combined_logits,
)
from hyperflare_recipes.recipes.minimax_m3.recipe import RECIPE
from ignition.components.capacity import request_capacity
from ignition.components.sampling import DeviceRequestState
from ignition.preparation.execution import GraphSignature


def _register_catalog(monkeypatch, config, *, selected=None):
    from hyperflare_recipes.components import packed_speculation

    proposals = []
    targets = []
    packed_rounds = []

    class FakeRound:
        def __init__(self, owner, batch, width, name, **options):
            self.owner = owner
            self.batch = batch
            self.width = width
            self.name = name
            self.options = options
            self.prepared = False
            if options.get("proposal_only"):
                self.draft = SimpleNamespace(name=name + ".draft", batch=batch, width=width)
                proposals.append(self)
            else:
                self.draft = None
                targets.append(self)

        def prepare(self):
            self.prepared = True

    class FakePackedRound:
        def __init__(self, source, target, prefix_limits, confidence, *, name):
            self.source = source
            self.target = target
            self.prefix_limits = prefix_limits
            self.confidence = confidence
            self.name = name
            packed_rounds.append(self)

    monkeypatch.setattr(parallel_draft, "PreparedParallelDraftRound", FakeRound)
    monkeypatch.setattr(packed_speculation, "PreparedPackedSpeculativeRound", FakePackedRound)

    signatures = {}
    forwards = {}

    def add(name, forward, kind, rows, tokens, fields, enabled=None, *, packed_tokens=0, draft_tokens=None):
        forwards[name] = forward
        signatures[name] = GraphSignature(
            kind,
            rows,
            tokens,
            tuple(fields),
            speculation_enabled=enabled,
            packed_token_capacity=packed_tokens,
            draft_tokens=draft_tokens,
            confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0,
        )

    draft_depth = max(config.speculative_widths) - 1 if config.dspark else 0
    slots = request_capacity(config.max_active)
    buffers = {}
    confidence = None
    if draft_depth:
        confidence = SimpleNamespace(device_view=torch.zeros((2, slots, draft_depth), dtype=torch.float32))
        buffers["proposal_confidence"] = confidence.device_view
        if config.packed_verification:
            buffers["speculative_prefix_limits"] = torch.zeros(slots, dtype=torch.int32)

    _prepare_speculation_catalog(
        config,
        lambda: SimpleNamespace(),
        add=add,
        buffers=buffers,
        confidence=confidence,
        forward_inputs=("row_slot_ids", "query_lengths", "request_state_rows", "sampling_grammar_mask"),
        selected=selected,
    )
    return signatures, forwards, proposals, targets, packed_rounds


@pytest.mark.parametrize(
    "batch,packed_tokens,max_drafts,expected",
    [
        (1, 2, 5, 1),
        (1, 3, 5, 2),
        (1, 5, 5, 4),
        (1, 6, 5, 5),
        (2, 4, 5, 3),
        (2, 5, 5, 4),
        (2, 6, 5, 5),
        (4, 6, 7, 5),
        (4, 7, 7, 6),
        (4, 8, 7, 7),
    ],
)
def test_packed_proposal_depth_bounds(batch, packed_tokens, max_drafts, expected):
    assert _packed_proposal_depth(batch, packed_tokens, max_drafts) == expected


@pytest.mark.parametrize("args", [(0, 2, 5), (2, 2, 5), (2, 1, 5), (1, 2, 0)])
def test_packed_proposal_depth_rejects_invalid_inputs(args):
    with pytest.raises(ValueError, match="packed proposal depth"):
        _packed_proposal_depth(*args)


def test_default_minimax_m3_catalog_narrows_packed_widths_and_shares_backbones(monkeypatch):
    config = PreparationConfig()
    signatures, forwards, proposals, targets, packed_rounds = _register_catalog(monkeypatch, config)

    packed = [(forwards[name], sig) for name, sig in signatures.items() if sig.draft_tokens > 0]
    width_one = [sig for sig in signatures.values() if sig.draft_tokens == 0]
    assert len(packed) == len(config.packed_speculative_shapes) == 64
    assert len(width_one) == len(config.speculative_shapes)
    assert all(sig.token_capacity == 1 for sig in width_one)

    narrowed = []
    for forward, sig in packed:
        expected_drafts = _packed_proposal_depth(sig.batch_capacity, sig.packed_token_capacity, 5)
        assert sig.token_capacity == 6
        assert sig.draft_tokens == expected_drafts
        assert sig.confidence_width == expected_drafts
        assert forward.source.batch == sig.batch_capacity
        assert forward.source.width == expected_drafts + 1
        assert forward.target.width == expected_drafts + 1
        assert forward.target.options["target_token_capacity"] == sig.packed_token_capacity
        assert forward.target.options["reported_verification_width"] == 6
        assert forward.source.prepared and forward.target.prepared
        assert "query_lengths" not in sig.inputs
        assert "speculative_prefix_limits" in sig.inputs
        if expected_drafts < 5:
            narrowed.append((sig.batch_capacity, sig.packed_token_capacity, expected_drafts))
    assert sorted(narrowed) == [(1, 2, 1), (1, 3, 2), (1, 4, 3), (1, 5, 4), (2, 4, 3), (2, 5, 4)]

    by_batch = {}
    for prop in proposals:
        by_batch.setdefault(prop.batch, []).append(prop)
    for batch, batch_props in by_batch.items():
        widths = [p.width for p in batch_props]
        assert widths == sorted(widths, reverse=True)
        widest = batch_props[0]
        assert "draft_backbone" not in widest.options
        for narrower in batch_props[1:]:
            assert narrower.options["draft_backbone"] is widest.draft


def test_draft_tokens_seven_catalog_narrows_twelve_shapes(monkeypatch):
    params = replace(
        RECIPE.parameters,
        speculation=replace(RECIPE.parameters.speculation, draft_tokens=7, token_capacity=256),
    )
    config = PreparationConfig(parameters=params)
    signatures, forwards, proposals, _, _ = _register_catalog(monkeypatch, config)

    narrowed = []
    for name, sig in signatures.items():
        if sig.draft_tokens == 0:
            continue
        expected_drafts = _packed_proposal_depth(sig.batch_capacity, sig.packed_token_capacity, 7)
        assert sig.token_capacity == 8
        assert sig.draft_tokens == expected_drafts
        assert sig.confidence_width == expected_drafts
        assert forwards[name].source.width == forwards[name].target.width == expected_drafts + 1
        assert forwards[name].target.options["reported_verification_width"] == 8
        if expected_drafts < 7:
            narrowed.append((sig.batch_capacity, sig.packed_token_capacity, expected_drafts))
    assert len(narrowed) == 12
    assert (4, 6, 5) in narrowed and (4, 7, 6) in narrowed


def test_selected_diagnostic_subset_omits_unused_full_depth_proposals(monkeypatch):
    config = PreparationConfig()
    selected = {
        "packed-speculative1x6-drafts1-tokens2",
        "packed-speculative1x6-drafts3-tokens4",
        "packed-speculative2x6-drafts3-tokens4",
    }
    signatures, _, proposals, _, _ = _register_catalog(monkeypatch, config, selected=selected)
    assert set(signatures) == selected
    assert {(p.batch, p.width - 1) for p in proposals} == {(1, 3), (1, 1), (2, 3)}
    batch1 = {p.width - 1: p for p in proposals if p.batch == 1}
    assert "draft_backbone" not in batch1[3].options
    assert batch1[1].options["draft_backbone"] is batch1[3].draft
    batch2 = [p for p in proposals if p.batch == 2]
    assert len(batch2) == 1 and "draft_backbone" not in batch2[0].options


def test_rectangular_diagnostic_mode_skips_unused_proposal_only_rounds(monkeypatch):
    from ignition.parameters import SpeculationParameters

    params = replace(
        RECIPE.parameters,
        max_concurrency=4,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            adaptive=False,
            token_capacity=32,
            packed_verification=False,
            draft_prefix_selection="cpu",
        ),
    )
    config = PreparationConfig(parameters=params, diagnostic_graphs=("speculative4x6",))
    signatures, _, proposals, targets, packed_rounds = _register_catalog(
        monkeypatch, config, selected={"speculative4x6"}
    )
    assert set(signatures) == {"speculative4x6"}
    assert proposals == []
    assert packed_rounds == []
    assert len(targets) == 1 and targets[0].width == 6 and targets[0].options["generate_proposals"] is True


def test_round_combined_logits_selector_apply_matches_bf16_roundtrip_bit_exact():
    assert isinstance(round_combined_logits, RoundCombinedLogitsSelector)

    special = torch.tensor(
        [
            [0.0, -0.0, 1.0001234, -3.1415927, 1e-38, 65504.0, float("inf"), float("-inf"), float("nan")],
            [0.12345678, -0.9876543, 1234.5678, -42.125, 1e-7, -1e-7, 2.5, -2.5, 0.33333334],
        ],
        dtype=torch.float32,
    )
    predecessor = torch.tensor([3, 7], dtype=torch.int64)
    expected = special.to(torch.bfloat16).to(torch.float32)

    original = special.clone()
    for pos in (0, 1, 5, 6):
        applied = round_combined_logits.apply(special, predecessor, pos, None)
        assert applied is not special
        assert applied.dtype == torch.float32
        assert torch.equal(applied.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(special.view(torch.int32), original.view(torch.int32))


def _build_mock_minimax_draft(monkeypatch, *, batch=2, block=7, hidden=16, vocab=24, local_vocab=12):
    embed_calls = []
    attn_inits = []
    mlp_inits = []
    head_init_rows = []
    head_call_rows = []
    norm_call_rows = []

    class FakeEmbedding:
        def __init__(self, weight, token_ids, local_out, out, **kwargs):
            self.weight = weight
            embed_calls.append(tuple(token_ids.shape))

        def functional(self, **kwargs):
            return self

        def __call__(self, *, token_ids, num_rows):
            return self.weight[token_ids.long()]

    class FakeAttention(torch.nn.Module):
        def __init__(self, index, *args, **kwargs):
            super().__init__()
            attn_inits.append(index)
            self.s = self.m = self.key = self.value = self.lengths = object()
            self.scale = 1.0 + 0.05 * (index + 1)

        def forward(self, hidden_states, *, metadata, **kwargs):
            return (hidden_states * self.scale).to(torch.bfloat16), None

    class FakeMLP(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            mlp_inits.append(1)

        def forward(self, hidden_states):
            return (hidden_states * 0.5).to(torch.bfloat16)

    class FakeLayer(torch.nn.Module):
        def forward(self, hidden_states, *, metadata=None, **kwargs):
            h = self.input_layernorm(hidden_states)
            a, _ = self.self_attn(h, metadata=metadata)
            hidden_states = hidden_states + a
            h2 = self.post_attention_layernorm(hidden_states)
            return hidden_states + self.mlp(h2)

    class FakeNorm(torch.nn.Module):
        def __init__(self, weight, eps, *, track=False):
            super().__init__()
            self.weight = weight
            self.eps = eps
            self.track = track

        def forward(self, x):
            if self.track:
                norm_call_rows.append(x.shape[0])
            xf = x.float()
            out = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps) * (1.0 + self.weight.float())
            return out.to(torch.bfloat16)

    class FakeVocabProj:
        def __init__(self, head_in, weight, local_out, out, **kwargs):
            head_init_rows.append((head_in.shape[0], local_out.shape[0], out.shape[0]))
            self.weight = weight

        def functional(self, **kwargs):
            return self

        def __call__(self, x):
            head_call_rows.append(x.shape[0])
            return torch.nn.functional.linear(x.float(), self.weight.float()).to(torch.bfloat16)

    monkeypatch.setattr(minimax_draft, "PreparedShardedEmbedding", FakeEmbedding)
    monkeypatch.setattr(minimax_draft, "_Attention", FakeAttention)
    monkeypatch.setattr(minimax_draft, "_MLP", FakeMLP)
    monkeypatch.setattr(minimax_draft, "MiniMaxM3VLDecoderLayer", FakeLayer)
    monkeypatch.setattr(minimax_draft, "PreparedVocabularyProjection", FakeVocabProj)

    torch.manual_seed(17)
    final_norm_w = torch.randn(hidden, dtype=torch.bfloat16) * 0.1
    layer_norms = [
        (torch.randn(hidden, dtype=torch.bfloat16) * 0.1, torch.randn(hidden, dtype=torch.bfloat16) * 0.1)
        for _ in range(2)
    ]

    def fake_canonical_norm(weight, eps):
        return FakeNorm(weight, eps, track=(weight is final_norm_w))

    monkeypatch.setattr(minimax_draft, "canonical_norm", fake_canonical_norm)

    draft_cfg = SimpleNamespace(block_size=block, text={"rms_norm_eps": 1e-6})
    draft_weights = SimpleNamespace(
        embedding=torch.randn((vocab, hidden), dtype=torch.bfloat16) * 0.2,
        head=torch.randn((vocab, hidden), dtype=torch.bfloat16) * 0.2,
        norm=final_norm_w,
        layers=tuple(
            SimpleNamespace(input_norm=in_w, post_attention_norm=post_w, mlp=SimpleNamespace())
            for in_w, post_w in layer_norms
        ),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=draft_cfg, hidden=hidden, vocabulary=vocab),
        draft=draft_weights,
        shard=SimpleNamespace(world_size=2, rank=0),
    )
    tokens = batch * block
    scratch = SimpleNamespace(
        local_embedding=torch.zeros((tokens, hidden // 2), dtype=torch.bfloat16),
        embedding=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        local_logits=torch.zeros((tokens, local_vocab), dtype=torch.bfloat16),
        logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16),
    )
    metadata = SimpleNamespace(
        token_ids=torch.randint(0, vocab, (tokens,), dtype=torch.int64),
        live_counts=torch.tensor([tokens], dtype=torch.int32),
        starts=torch.zeros(batch, dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
        sample_indices=torch.arange(tokens, dtype=torch.int64),
    )
    stats = SimpleNamespace(
        embed_calls=embed_calls,
        attn_inits=attn_inits,
        mlp_inits=mlp_inits,
        head_init_rows=head_init_rows,
        head_call_rows=head_call_rows,
        norm_call_rows=norm_call_rows,
    )
    return weights, scratch, metadata, stats


def test_prepared_draft_pre_slicing_and_backbone_sharing_match_full_block(monkeypatch):
    batch, block, hidden, vocab, local_vocab = 2, 7, 16, 24, 12
    weights, scratch, metadata, stats = _build_mock_minimax_draft(
        monkeypatch, batch=batch, block=block, hidden=hidden, vocab=vocab, local_vocab=local_vocab
    )
    common = dict(
        block=block,
        runtime=None,
        vocabulary_runtime=None,
        embedding_runtime=None,
        coordinator=None,
        session=SimpleNamespace(),
        workspace=None,
    )
    full = PreparedDraft(weights, scratch, metadata, pool=None, name="draft.full", **common)
    assert full.logit_pre_sliced is False
    assert full.selector_pre_sliced is False
    assert full.head_hidden_pre_sliced is False
    assert full.logit_shape == (batch * block, vocab)
    assert full.local_logit_shape == (batch * block, local_vocab)
    assert full.head_hidden_shape == (batch * block, hidden)
    assert full.selector is round_combined_logits

    # Construct widest pre-sliced draft, release outputs, then share backbone with narrower slice.
    widest = PreparedDraft(weights, scratch, metadata, pool=None, name="draft.wide", logit_slice=(0, 5), **common)
    assert widest.logit_pre_sliced is True
    assert widest.selector_pre_sliced is True
    assert widest.head_hidden_pre_sliced is True
    assert widest.logit_shape == (batch * 5, vocab)
    assert widest.local_logit_shape == (batch * 5, local_vocab)
    widest.release_outputs()
    assert widest.head_hidden is None
    assert widest.head_hidden_shape == (batch * block, hidden)

    before_embed = len(stats.embed_calls)
    before_attn = len(stats.attn_inits)
    before_mlp = len(stats.mlp_inits)

    narrower = PreparedDraft(
        weights, scratch, metadata, pool=None, name="draft.narrow", logit_slice=(1, 4), backbone=widest, **common
    )
    assert len(stats.embed_calls) == before_embed
    assert len(stats.attn_inits) == before_attn
    assert len(stats.mlp_inits) == before_mlp
    assert narrower.embedding is widest.embedding
    assert narrower.layers is widest.layers
    assert narrower.norm is widest.norm
    assert narrower.logit_shape == (batch * 3, vocab)
    assert narrower.local_logit_shape == (batch * 3, local_vocab)
    assert stats.head_init_rows == [
        (batch * 7, batch * 7, batch * 7),
        (batch * 5, batch * 5, batch * 5),
        (batch * 3, batch * 3, batch * 3),
    ]

    full_logits, full_sel_feat, full_features = full(metadata)
    wide_logits, wide_sel_feat, wide_features = widest(metadata)
    narrow_logits, narrow_sel_feat, narrow_features = narrower(metadata)

    assert full_sel_feat is None and wide_sel_feat is None and narrow_sel_feat is None
    assert stats.norm_call_rows == [batch * 7, batch * 5, batch * 3]
    assert stats.head_call_rows == [batch * 7, batch * 5, batch * 3]

    full_logits_3d = full_logits.view(batch, block, vocab)
    assert torch.equal(wide_logits.view(batch, 5, vocab), full_logits_3d[:, 0:5])
    assert torch.equal(narrow_logits.view(batch, 3, vocab), full_logits_3d[:, 1:4])
    assert full_features["head_hidden"].shape == (batch, block, hidden)
    assert wide_features["head_hidden"].shape == (batch, 5, hidden)
    assert narrow_features["head_hidden"].shape == (batch, 3, hidden)
    assert torch.equal(wide_features["head_hidden"], full_features["head_hidden"][:, 0:5])
    assert torch.equal(narrow_features["head_hidden"], full_features["head_hidden"][:, 1:4])


def test_prepared_draft_validation_rejects_bad_slice_and_backbone(monkeypatch):
    weights, scratch, metadata, _ = _build_mock_minimax_draft(monkeypatch)
    common = dict(
        block=7,
        runtime=None,
        vocabulary_runtime=None,
        embedding_runtime=None,
        coordinator=None,
        session=SimpleNamespace(),
        workspace=None,
    )
    backbone = PreparedDraft(weights, scratch, metadata, pool=None, name="draft.base", **common)

    for bad_slice in ((False, True), (0, True), [0, 3], (-1, 3), (3, 3), (4, 3), (0, 8)):
        with pytest.raises(ValueError, match="logit_slice"):
            PreparedDraft(weights, scratch, metadata, pool=None, name="draft.bad", logit_slice=bad_slice, **common)

    with pytest.raises(ValueError, match="draft backbone geometry"):
        PreparedDraft(
            weights,
            scratch,
            metadata,
            pool=None,
            name="draft.bad_bb_type",
            backbone=SimpleNamespace(head_hidden_shape=backbone.head_hidden_shape, weights=weights, block=7),
            **common,
        )

    other_weights = SimpleNamespace(
        config=weights.config,
        draft=weights.draft,
        shard=weights.shard,
    )
    with pytest.raises(ValueError, match="draft backbone geometry"):
        PreparedDraft(
            other_weights, scratch, metadata, pool=None, name="draft.bad_bb_weights", backbone=backbone, **common
        )

    bad_scratch = SimpleNamespace(**{**scratch.__dict__, "hidden": torch.zeros((6, 16), dtype=torch.bfloat16)})
    with pytest.raises(ValueError, match="scratch rows"):
        PreparedDraft(weights, bad_scratch, metadata, pool=None, name="draft.bad_scratch", logit_slice=(0, 3), **common)

    bad_samples = SimpleNamespace(**{**metadata.__dict__, "sample_indices": torch.arange(6, dtype=torch.int64)})
    with pytest.raises(ValueError, match="sample_indices"):
        PreparedDraft(weights, scratch, bad_samples, pool=None, name="draft.bad_samples", logit_slice=(0, 3), **common)

    # Backbone bound to a different pool or session must be rejected even with identical weights and shapes.
    other_pool = SimpleNamespace(tag="other-pool")
    with pytest.raises(ValueError, match="draft backbone geometry"):
        PreparedDraft(weights, scratch, metadata, pool=other_pool, name="draft.bad_pool", backbone=backbone, **common)

    other_session_common = {**common, "session": SimpleNamespace(tag="other-session")}
    with pytest.raises(ValueError, match="draft backbone geometry"):
        PreparedDraft(
            weights, scratch, metadata, pool=None, name="draft.bad_session", backbone=backbone, **other_session_common
        )


def _patch_cpu_prepare_batch(monkeypatch, batch):
    monkeypatch.setattr(
        parallel_draft,
        "prepare_batch",
        lambda *args, **kwargs: SimpleNamespace(
            validation_input=torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
            validation_sum=torch.zeros((1, 2 * batch), dtype=torch.bfloat16),
            functional=lambda: None,
            validate=lambda: (torch.zeros((1, 2 * batch), dtype=torch.bfloat16), torch.ones(batch, dtype=torch.bool)),
            begin=lambda values, present=None: SimpleNamespace(lengths=torch.ones(batch, dtype=torch.int32)),
        ),
    )


def _make_parallel_draft_owner(batch, block, vocab, *, logit_offset=0):
    requests = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=vocab, capacity=batch)
    requests.status[:] = 1
    requests.generation[:] = 1
    requests.pending_token[:] = torch.arange(1, batch + 1, dtype=torch.int64)
    inputs = SimpleNamespace(
        page_tables=torch.zeros((batch, 4), dtype=torch.int32),
        row_slot_ids=torch.arange(batch, dtype=torch.int32),
        row_generations=torch.ones(batch, dtype=torch.int32),
        live_rows=torch.tensor([batch], dtype=torch.int32),
        request_state_rows=torch.zeros((batch, block + 1), dtype=torch.int64),
        query_lengths=torch.full((batch,), block + 1, dtype=torch.int32),
    )
    pool = SimpleNamespace(
        backing=torch.zeros((batch, 16), dtype=torch.uint8),
        reserved_region=lambda name: torch.zeros((batch, 16), dtype=torch.int32),
        layout=SimpleNamespace(has=lambda name: False),
    )
    scratch = SimpleNamespace(
        rows=lambda *args: SimpleNamespace(
            local_logits=torch.zeros((batch * block, vocab), dtype=torch.bfloat16),
            logits=torch.zeros((batch * block, vocab), dtype=torch.bfloat16),
        ),
        local_logits=torch.zeros((batch * block, vocab), dtype=torch.bfloat16),
        logits=torch.zeros((batch * block, vocab), dtype=torch.bfloat16),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=SimpleNamespace(noise_token=0, block_size=block), vocabulary=vocab),
        draft=SimpleNamespace(confidence_head=None),
        shard=SimpleNamespace(rank=0, world_size=1),
    )
    return SimpleNamespace(
        weights=weights,
        tables=None,
        pool=pool,
        requests=requests,
        inputs=inputs,
        scratch=scratch,
        draft_scratch=scratch,
        completion=None,
        frame=torch.zeros(1, dtype=torch.int32),
        sequence=torch.zeros(1, dtype=torch.int64),
        session=SimpleNamespace(),
        workspace=None,
        collectives={"runtime": None, "vocabulary_runtime": None, "coordinator": None},
        page_tokens=16,
        block_size=block,
        logit_offset=logit_offset,
        markov_runtime=None,
        rng=SimpleNamespace(offset=torch.zeros(batch, dtype=torch.int64)),
        offset=torch.zeros(batch, dtype=torch.int64),
        generation=torch.zeros(batch, dtype=torch.int64),
        vocabulary_parallel_sampling=False,
        forwards=None,
    )


@pytest.mark.parametrize("logit_offset", [0, 1])
def test_parallel_draft_selector_aware_pre_sliced_propose_matches_full_block(
    monkeypatch, logit_offset
):
    batch, block, width, vocab = 2, 7, 4, 8
    _patch_cpu_prepare_batch(monkeypatch, batch)
    monkeypatch.setattr(
        Metadata,
        "pack",
        staticmethod(lambda *args, **kwargs: SimpleNamespace(args=args, kwargs=kwargs)),
    )

    torch.manual_seed(91)
    full_logits = (torch.randn((batch, block, vocab), dtype=torch.float32) * 0.7).to(torch.bfloat16)
    markov_table = (torch.randn((vocab, vocab), dtype=torch.float32) * 0.3).to(torch.bfloat16)

    def run_propose(*, pre_sliced, selector):
        owner = _make_parallel_draft_owner(batch, block, vocab, logit_offset=logit_offset)
        seen_proposal_logits = []

        def make_draft(*args, logit_slice=None, **kwargs):
            if pre_sliced:
                assert logit_slice == (logit_offset, logit_offset + width - 1)
                start, stop = logit_slice
                out = full_logits[:, start:stop].reshape(-1, vocab)
            else:
                out = full_logits.reshape(-1, vocab)

            class FakeDraft:
                logit_pre_sliced = pre_sliced
                selector_pre_sliced = pre_sliced
                logit_shape = tuple(out.shape)
                logit_dtype = out.dtype
                local_logit_shape = tuple(out.shape)
                local_logit_dtype = out.dtype

                def __init__(self):
                    self.selector = selector

                def __call__(self, metadata):
                    return out, None, {"head_hidden": torch.zeros((batch, width - 1 if pre_sliced else block, 4))}

                def release_outputs(self):
                    pass

            return FakeDraft()

        def make_markov(weights, tokens, **kwargs):
            return lambda tok: markov_table[tok.clamp(0, vocab - 1)]

        owner.forwards = SimpleNamespace(decoder=None, context=None, draft=make_draft, markov=make_markov)
        rnd = PreparedParallelDraftRound(owner, batch, width, "proposal", proposal_only=True)

        class FakeSampler:
            has_source_logits = False
            layout = {"valid": ((batch, 1), torch.bool)}

            def run(self, scratch, proposal_logits, *, sampled, **kwargs):
                seen_proposal_logits.append(proposal_logits.clone())
                probs = torch.softmax(proposal_logits, dim=-1)
                sampled.copy_(proposal_logits[:, 0].argmax(dim=-1))
                scratch["valid"].fill_(True)
                return probs

        rnd.operations = (None, tuple(FakeSampler() for _ in range(width - 1)), None, None)
        probabilities = torch.empty(rnd.probability_shape, dtype=torch.float32)
        proposal = rnd.propose(advance_rng=False, probabilities=probabilities)
        return proposal, probabilities, seen_proposal_logits

    prop_full, probs_full, logits_full = run_propose(pre_sliced=False, selector=round_combined_logits)
    prop_sliced, probs_sliced, logits_sliced = run_propose(pre_sliced=True, selector=round_combined_logits)

    assert torch.equal(prop_sliced.drafts, prop_full.drafts)
    assert torch.equal(prop_sliced.valid, prop_full.valid)
    assert torch.equal(probs_sliced, probs_full)
    assert len(logits_sliced) == len(logits_full) == width - 1
    for actual, expected in zip(logits_sliced, logits_full, strict=True):
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        # Verify BF16 rounding actually occurred on the combined logits.
        assert torch.equal(actual.view(torch.int32), actual.to(torch.bfloat16).float().view(torch.int32))


@pytest.mark.parametrize("logit_offset", [0, 1])
def test_prepared_draft_confidence_handles_pre_sliced_head_hidden(monkeypatch, logit_offset):
    from hyperflare_recipes.components import embedding as emb_mod
    from hyperflare_recipes.components import split_draft

    class FakeEmbed:
        def __init__(self, weight, tokens, out, **kwargs):
            self.weight = weight

        def functional(self, **kwargs):
            return self

        def __call__(self, *, token_ids):
            return self.weight[token_ids.long()]

    class FakeLinear:
        def __init__(self, features, weight, logits, *, bias=None, **kwargs):
            self.weight = weight
            self.bias = bias

        def functional(self, **kwargs):
            return self

        def __call__(self, x):
            return torch.nn.functional.linear(x.float(), self.weight.float(), None if self.bias is None else self.bias.float())

    monkeypatch.setattr(emb_mod, "PreparedEmbedding", FakeEmbed)
    monkeypatch.setattr(split_draft, "UnquantizedProjection", FakeLinear)

    torch.manual_seed(33)
    batch, block, width, hidden, rank, vocab = 2, 7, 4, 8, 4, 16
    depth = width - 1
    full_hidden = torch.randn((batch, block, hidden), dtype=torch.bfloat16)
    markov_emb = torch.randn((vocab, rank), dtype=torch.bfloat16)
    weight = torch.randn((1, hidden + rank), dtype=torch.bfloat16) * 0.1
    bias = torch.tensor([0.25], dtype=torch.float32)

    owner = SimpleNamespace(logit_offset=logit_offset, session=SimpleNamespace())
    markov = SimpleNamespace(embed=SimpleNamespace(weight=markov_emb))

    unsliced_source = SimpleNamespace(
        owner=owner,
        batch=batch,
        width=width,
        draft=SimpleNamespace(head_hidden_shape=(batch * block, hidden), head_hidden_pre_sliced=False),
        markov=markov,
    )
    sliced_source = SimpleNamespace(
        owner=owner,
        batch=batch,
        width=width,
        draft=SimpleNamespace(
            head_hidden_shape=(batch * block, hidden),
            head_hidden_pre_sliced=True,
            logit_slice=(logit_offset, logit_offset + depth),
        ),
        markov=markov,
    )

    conf_full = PreparedDraftConfidence(unsliced_source, weight, torch.empty((batch, depth)), name="c.full", bias=bias)
    conf_sliced = PreparedDraftConfidence(sliced_source, weight, torch.empty((batch, depth)), name="c.sliced", bias=bias)

    active = torch.tensor([True, True])
    candidates = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]], dtype=torch.int64)
    drafts = candidates[:, 1:]
    out_full = conf_full(SimpleNamespace(active=active, candidates=candidates, drafts=drafts, features={"head_hidden": full_hidden}))
    out_sliced = conf_sliced(
        SimpleNamespace(
            active=active,
            candidates=candidates,
            drafts=drafts,
            features={"head_hidden": full_hidden[:, logit_offset:logit_offset + depth]},
        )
    )
    assert torch.equal(out_sliced, out_full)

    bad_source = SimpleNamespace(
        owner=owner,
        batch=batch,
        width=width,
        draft=SimpleNamespace(
            head_hidden_shape=(batch * block, hidden),
            head_hidden_pre_sliced=True,
            logit_slice=(logit_offset, logit_offset + depth + 1),
        ),
        markov=markov,
    )
    with pytest.raises(ValueError, match="pre-sliced draft head_hidden slice"):
        PreparedDraftConfidence(bad_source, weight, torch.empty((batch, depth)), name="c.bad", bias=bias)

    for bad_draft in (
        SimpleNamespace(
            head_hidden_shape=(batch * block, hidden),
            head_hidden_pre_sliced=True,
            logit_slice=None,
        ),
        SimpleNamespace(
            head_hidden_shape=(batch * block, hidden),
            head_hidden_pre_sliced=True,
        ),
    ):
        none_slice_source = SimpleNamespace(
            owner=owner,
            batch=batch,
            width=width,
            draft=bad_draft,
            markov=markov,
        )
        with pytest.raises(ValueError, match="pre-sliced draft head_hidden slice"):
            PreparedDraftConfidence(
                none_slice_source, weight, torch.empty((batch, depth)), name="c.bad.none", bias=bias
            )


def test_packed_speculative_round_zero_pad_with_narrowed_minimax_widths(monkeypatch):
    from hyperflare_recipes.components import packed_speculation
    from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
    from hyperflare_recipes.components.parallel_draft import DraftProposalState

    batch, slots, eff_drafts, max_drafts, vocab = 2, 4, 3, 5, 8
    width = eff_drafts + 1
    packed_tokens = 4

    requests = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=vocab, capacity=slots)
    requests.status[:] = 1
    requests.generation[:] = 1
    inputs = SimpleNamespace(
        row_slot_ids=torch.arange(slots, dtype=torch.int32),
        row_generations=torch.ones(slots, dtype=torch.int32),
        live_rows=torch.tensor([batch], dtype=torch.int32),
        query_lengths=torch.zeros(slots, dtype=torch.int32),
    )
    owner = SimpleNamespace(
        inputs=inputs,
        requests=requests,
        pool=SimpleNamespace(backing=torch.zeros((slots, 16), dtype=torch.uint8)),
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=1),
            draft=SimpleNamespace(confidence_head=torch.zeros((1, 12), dtype=torch.bfloat16)),
        ),
        collectives={"runtime": None, "vocabulary_runtime": None, "coordinator": None},
        session=SimpleNamespace(),
        frame=torch.zeros(1, dtype=torch.int32),
    )

    monkeypatch.setattr(
        packed_speculation,
        "PreparedDraftConfidence",
        lambda *args, **kwargs: (lambda proposal: torch.full((batch, eff_drafts), 0.9, dtype=torch.float32)),
    )

    class FakeAllReduce:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, tensor):
            return tensor

    class FakeAllocator:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, confidence, slots_t, submitted, source_valid, limits, query_lengths):
            query_lengths.copy_(limits)
            return submitted.clone()

    class FakeBroadcast:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, tensors):
            return tensors

    monkeypatch.setattr(packed_speculation, "PreparedAllReduce", FakeAllReduce)
    monkeypatch.setattr(packed_speculation, "PreparedCausalPrefixAllocation", FakeAllocator)
    monkeypatch.setattr(packed_speculation, "PreparedBroadcast", FakeBroadcast)

    verified = {}

    class FakeSource:
        def __init__(self):
            self.owner = owner
            self.batch = batch
            self.width = width
            self.probability_shape = (batch, eff_drafts, vocab)

        def propose(self, *, advance_rng, probabilities):
            probabilities.fill_(1.0 / vocab)
            return DraftProposalState(
                before=torch.zeros(batch, dtype=torch.int64),
                active=torch.ones(batch, dtype=torch.bool),
                candidates=torch.arange(batch * width, dtype=torch.int64).view(batch, width),
                drafts=torch.arange(batch * eff_drafts, dtype=torch.int64).view(batch, eff_drafts),
                valid=torch.ones((batch, eff_drafts), dtype=torch.bool),
                base_offset=torch.zeros(batch, dtype=torch.int64),
                metadata=None,
                features={"head_hidden": torch.zeros((batch, eff_drafts, 8), dtype=torch.bfloat16)},
            )

        def commit_draft_rng(self, *, proposal):
            pass

    class FakeTarget:
        def __init__(self):
            self.owner = owner
            self.batch = batch
            self.width = width
            self.target_token_capacity = packed_tokens

        def verify(self, admitted, *, probabilities, proposal):
            verified["prob_shape"] = tuple(probabilities.shape)
            verified["cand_shape"] = tuple(proposal.candidates.shape)
            verified["draft_shape"] = tuple(proposal.drafts.shape)
            return "verified"

    pad_calls = []
    orig_pad = torch.nn.functional.pad

    def spy_pad(tensor, pad, *args, **kwargs):
        pad_calls.append((tuple(tensor.shape), tuple(pad)))
        return orig_pad(tensor, pad, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "pad", spy_pad)

    prefix_limits = torch.full((slots,), 2, dtype=torch.int32)
    # Seed both frames with nonzero sentinels to prove active frame tails/inactive rows clear while frame 1 stays intact.
    confidence_out = torch.full((2, slots, max_drafts), -7.0, dtype=torch.float32)
    packed_round = PreparedPackedSpeculativeRound(
        FakeSource(), FakeTarget(), prefix_limits, confidence_out, name="packed.zero_pad"
    )
    assert packed_round() == "verified"
    assert verified == {
        "prob_shape": (batch, eff_drafts, vocab),
        "cand_shape": (batch, width),
        "draft_shape": (batch, eff_drafts),
    }
    # Only the confidence frame write pads (batch, eff_drafts) -> (slots, max_drafts); zero padding on probabilities/proposal.
    assert pad_calls == [((batch, eff_drafts), (0, max_drafts - eff_drafts, 0, slots - batch))]
    assert torch.allclose(confidence_out[0, :batch, :eff_drafts], torch.full((batch, eff_drafts), 0.9))
    assert torch.all(confidence_out[0, :batch, eff_drafts:] == 0.0)
    assert torch.all(confidence_out[0, batch:, :] == 0.0)
    assert torch.all(confidence_out[1] == -7.0)
