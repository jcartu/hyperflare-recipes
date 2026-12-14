# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live CUDA graph-capture parity for MiniMax M3 pre-sliced draft logits, shared backbones, and confidence."""

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.split_draft import PreparedDraftConfidence
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.minimax_m3.draft import (
    DraftConfig,
    DraftScratch,
    PreparedDraft,
    PreparedMarkov,
    round_combined_logits,
)
from ignition.components.state import StateLayout, StateStorage
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device",
)


def _make_single_rank_draft_fixture(device, *, batch=2, hidden=256, ffn_hidden=512, vocab=512, layers=2):
    torch.manual_seed(617)
    block = 7
    window = 4096
    heads = 16
    kv_heads = 1
    head_dim = 128
    markov_rank = 64

    draft_cfg = DraftConfig(
        text={
            "hidden_size": hidden,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "rotary_dim": 64,
            "partial_rotary_factor": 0.5,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000.0,
            "sliding_window": window,
            "num_hidden_layers": layers,
            "dspark_block_size": block,
            "dspark_ffn_hidden_size": ffn_hidden,
            "dspark_markov_rank": markov_rank,
            "swiglu_limit": 7.0,
            "swiglu_alpha": 1.702,
            "swiglu_beta": 1.0,
        },
        quantization={},
        auxiliary_layers=(),
    )

    def bf16(shape, scale=0.05):
        return (torch.randn(shape, device=device) * scale).to(torch.bfloat16)

    qkv_out = (heads + 2 * kv_heads) * head_dim
    layer_weights = tuple(
        SimpleNamespace(
            qkv=bf16((qkv_out, hidden)),
            query_norm=bf16((head_dim,), 0.1),
            key_norm=bf16((head_dim,), 0.1),
            output=bf16((hidden, heads * head_dim)),
            input_norm=bf16((hidden,), 0.1),
            post_attention_norm=bf16((hidden,), 0.1),
            mlp=MLPWeights(
                gate_up=bf16((2 * ffn_hidden, hidden)),
                down=bf16((hidden, ffn_hidden)),
            ),
        )
        for _ in range(layers)
    )
    draft_weights = SimpleNamespace(
        embedding=bf16((vocab, hidden), 0.1),
        head=bf16((vocab, hidden), 0.05),
        norm=bf16((hidden,), 0.1),
        markov_embedding=bf16((vocab, markov_rank), 0.1),
        markov_head=bf16((vocab, markov_rank), 0.05),
        confidence_head=bf16((1, hidden + markov_rank), 0.05),
        confidence_bias=torch.tensor([0.35], dtype=torch.float32, device=device),
        layers=layer_weights,
    )
    config = SimpleNamespace(
        hidden=hidden,
        vocabulary=vocab,
        draft=draft_cfg,
        vocabulary_partition=lambda shard: (0, vocab, vocab),
    )
    shard = TensorParallelShard(0, 1)
    weights = SimpleNamespace(config=config, draft=draft_weights, shard=shard)

    specs = [
        (f"draft{i}.{role}", (window, kv_heads, head_dim), torch.float8_e4m3fn)
        for i in range(layers)
        for role in ("key", "value")
    ]
    storage = StateStorage.allocate(StateLayout.from_specs(specs), batch + 2, device)
    for i in range(layers):
        for role in ("key", "value"):
            t = storage.region(f"draft{i}.{role}")
            t.copy_((torch.randn(t.shape, device=device) * 0.15).to(torch.float8_e4m3fn))
    pool = SimpleNamespace(backing=storage.backing, reserved_region=storage.region, region=storage.region)
    return weights, pool, shard, block


def _init_metadata(device, *, batch, block, starts, state_rows, token_ids):
    tokens = batch * block
    m = Metadata.allocate(tokens, batch, 4, device, samples=tokens)
    m.starts.copy_(torch.tensor(starts, dtype=torch.int64, device=device))
    m.lengths.copy_(torch.full((batch,), block, dtype=torch.int32, device=device))
    m.state_rows.copy_(torch.tensor(state_rows, dtype=torch.int64, device=device))
    m.query_start_loc.copy_(torch.arange(batch + 1, dtype=torch.int32, device=device) * block)
    m.positions.copy_(torch.cat([torch.arange(s, s + block) for s in starts]).to(device))
    m.sample_indices.copy_(torch.arange(tokens, dtype=torch.int64, device=device))
    m.token_ids.copy_(token_ids)
    m.live_counts.fill_(tokens)
    return m


@pytest.mark.parametrize("eff_drafts", [1, 3, 5])
@torch.no_grad()
def test_minimax_m3_presliced_draft_backbone_and_confidence_cuda_graph_parity(eff_drafts):
    """Verify production shared-backbone lifecycle (widest released before narrower constructed),
    independent metadata buffers, disjoint scratch (zero aliasing), and zero-alloc CUDA-graph parity."""
    device = torch.device("cuda:0")
    batch = 2
    widest_depth = 5
    weights, pool, shard, block = _make_single_rank_draft_fixture(device, batch=batch)
    tokens = batch * block
    vocab = weights.config.vocabulary

    # Separate scratch buffers prevent any output aliasing between full reference and shared siblings.
    scratch_ref = DraftScratch.allocate(weights.config, shard, tokens, tokens, device)
    scratch_shared = DraftScratch.allocate(weights.config, shard, tokens, tokens, device)

    # Distinct metadata buffers verify shared backbone layers never read stale init-time metadata.
    meta_ref = _init_metadata(
        device, batch=batch, block=block, starts=[5, 19], state_rows=[1, 2],
        token_ids=torch.randint(0, vocab, (tokens,), dtype=torch.int64, device=device),
    )
    meta_wide = _init_metadata(
        device, batch=batch, block=block, starts=[11, 27], state_rows=[2, 3],
        token_ids=torch.randint(0, vocab, (tokens,), dtype=torch.int64, device=device),
    )
    meta_narrow = _init_metadata(
        device, batch=batch, block=block, starts=[5, 19], state_rows=[1, 2],
        token_ids=meta_ref.token_ids.clone(),
    )

    markov_tokens = torch.tensor([11, 29], dtype=torch.int64, device=device)
    active = torch.tensor([True, True], dtype=torch.bool, device=device)
    candidates = torch.randint(0, vocab, (batch, eff_drafts + 1), dtype=torch.int64, device=device)
    drafts = candidates[:, 1:]

    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"minimax-preslice-{eff_drafts}",
        workload_schema="minimax-preslice",
        numerical_policy="default",
        compile_workers=1,
    ) as session:
        session.register_scratch(arena)
        common = dict(
            block=block,
            runtime=None,
            vocabulary_runtime=None,
            embedding_runtime=None,
            coordinator=None,
            session=session,
            workspace=arena,
        )
        # 1. Independent unshared full-block reference draft on disjoint scratch.
        full_ref = PreparedDraft(weights, scratch_ref, meta_ref, pool, name="draft.full_ref", **common)

        # 2. Production ordering: construct widest pre-sliced draft, release its outputs, THEN share backbone.
        widest_draft = PreparedDraft(
            weights, scratch_shared, meta_wide, pool, name="draft.wide5", logit_slice=(0, widest_depth), **common
        )
        widest_draft.release_outputs()
        assert widest_draft.head_hidden is None
        assert widest_draft.head_hidden_shape == (tokens, weights.config.hidden)

        narrow_draft = PreparedDraft(
            weights,
            scratch_shared,
            meta_narrow,
            pool,
            name=f"draft.narrow{eff_drafts}",
            logit_slice=(0, eff_drafts),
            backbone=widest_draft,
            **common,
        )
        assert narrow_draft.embedding is widest_draft.embedding
        assert narrow_draft.layers is widest_draft.layers
        assert narrow_draft.norm is widest_draft.norm
        assert narrow_draft.logit_pre_sliced is True
        assert narrow_draft.selector_pre_sliced is True
        assert narrow_draft.head_hidden_pre_sliced is True

        markov = PreparedMarkov(
            weights, markov_tokens, runtime=None, coordinator=None, session=session, name="markov"
        )
        owner = SimpleNamespace(logit_offset=0, session=session)
        conf_ref = PreparedDraftConfidence(
            SimpleNamespace(owner=owner, batch=batch, width=eff_drafts + 1, draft=full_ref, markov=markov),
            weights.draft.confidence_head,
            torch.empty((batch, eff_drafts), dtype=torch.float32, device=device),
            name="conf.ref",
            bias=weights.draft.confidence_bias,
        )
        conf_narrow = PreparedDraftConfidence(
            SimpleNamespace(owner=owner, batch=batch, width=eff_drafts + 1, draft=narrow_draft, markov=markov),
            weights.draft.confidence_head,
            torch.empty((batch, eff_drafts), dtype=torch.float32, device=device),
            name="conf.narrow",
            bias=weights.draft.confidence_bias,
        )

        # Session tuning + arena release triggers registered finalizers (matching production bootstrap).
        session.tune()
        arena.release_preparation()

        out_ref_logits = torch.empty((batch, eff_drafts, vocab), dtype=torch.float32, device=device)
        out_narrow_logits = torch.empty((batch, eff_drafts, vocab), dtype=torch.float32, device=device)
        out_wide_logits = torch.empty((batch, widest_depth, vocab), dtype=torch.float32, device=device)
        out_ref_conf = torch.empty((batch, eff_drafts), dtype=torch.float32, device=device)
        out_narrow_conf = torch.empty((batch, eff_drafts), dtype=torch.float32, device=device)

        def fwd_ref():
            bias = markov(markov_tokens)
            fl, _, ffeat = full_ref(meta_ref)
            fl3 = fl.view(batch, block, vocab)
            for i in range(eff_drafts):
                out_ref_logits[:, i].copy_(
                    round_combined_logits.apply(fl3[:, i].float() + bias, markov_tokens, i, None)
                )
            out_ref_conf.copy_(
                conf_ref(SimpleNamespace(active=active, candidates=candidates, drafts=drafts, features=ffeat))
            )

        def fwd_wide():
            wl, _, _ = widest_draft(meta_wide)
            out_wide_logits.copy_(wl.view(batch, widest_depth, vocab).float())

        def fwd_narrow():
            bias = markov(markov_tokens)
            packed = Metadata.pack(
                meta_narrow.starts, meta_narrow.lengths, meta_narrow.state_rows, meta_narrow.page_table,
                meta_narrow.token_ids.view(batch, block), meta_narrow.live_counts[1:],
                token_capacity=tokens, sample_count=batch * eff_drafts,
            )
            nl, _, nfeat = narrow_draft(packed)
            nl3 = nl.view(batch, eff_drafts, vocab)
            for i in range(eff_drafts):
                out_narrow_logits[:, i].copy_(
                    round_combined_logits.apply(nl3[:, i].float() + bias, markov_tokens, i, None)
                )
            out_narrow_conf.copy_(
                conf_narrow(SimpleNamespace(active=active, candidates=candidates, drafts=drafts, features=nfeat))
            )

        c_ref = compile_forward(fwd_ref)
        c_wide = compile_forward(fwd_wide)
        c_narrow = compile_forward(fwd_narrow)
        c_ref()
        c_wide()
        c_narrow()

        g_ref = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(g_ref):
            c_ref()
        g_wide = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(g_wide):
            c_wide()
        g_narrow = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(g_narrow):
            c_narrow()
        session.freeze()

        for step in range(3):
            # Give meta_wide completely different token IDs and state rows to catch any stale metadata binding.
            fresh_tokens = torch.randint(0, vocab, (tokens,), dtype=torch.int64, device=device)
            other_tokens = torch.randint(0, vocab, (tokens,), dtype=torch.int64, device=device)
            meta_ref.token_ids.copy_(fresh_tokens)
            meta_narrow.token_ids.copy_(fresh_tokens)
            meta_wide.token_ids.copy_(other_tokens)
            meta_wide.state_rows.copy_(torch.tensor([3, 1], dtype=torch.int64, device=device))
            markov_tokens.copy_(torch.randint(0, vocab, (batch,), dtype=torch.int64, device=device))
            candidates.copy_(
                torch.randint(0, vocab, (batch, eff_drafts + 1), dtype=torch.int64, device=device)
            )
            out_ref_logits.fill_(float("nan"))
            out_narrow_logits.fill_(float("nan"))
            out_wide_logits.fill_(float("nan"))
            out_ref_conf.fill_(float("nan"))
            out_narrow_conf.fill_(float("nan"))

            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            g_wide.replay()
            g_ref.replay()
            g_narrow.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before

            assert torch.isfinite(out_wide_logits).all()
            torch.testing.assert_close(out_narrow_logits, out_ref_logits, atol=1e-2, rtol=1e-2)
            assert torch.equal(
                out_narrow_logits.view(torch.int32),
                out_narrow_logits.to(torch.bfloat16).float().view(torch.int32),
            )
            torch.testing.assert_close(out_narrow_conf, out_ref_conf, atol=1e-5, rtol=1e-5)
        g_ref.reset()
        g_wide.reset()
        g_narrow.reset()
