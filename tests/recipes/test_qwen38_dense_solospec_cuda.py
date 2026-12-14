# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured SoloSpec draft attention and masked draft decoder over a frozen Qwen target."""

import os
from types import SimpleNamespace

import pytest
import torch
from torch.utils._pytree import tree_flatten

from hyperflare_recipes.components.model import canonical_tree
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig, PAGE_TOKENS
from hyperflare_recipes.recipes.qwen38_dense.decoder import Scratch
from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool
from hyperflare_recipes.recipes.qwen38_dense.solospec import DraftPass, SoloSpecPreparation
from hyperflare_recipes.recipes.qwen38_dense.solospec_config import MASK_ID, RANK, SoloSpecConfig
from hyperflare_recipes.recipes.qwen38_dense.solospec_weights import HEAD_SHAPES, SoloSpecWeights
from hyperflare_recipes.recipes.qwen38_dense.weights import ModelWeights
from ignition.components.completion import CompletionOutputs
from ignition.components.sampling import DeviceRequestState
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned GPU",
)

# Qwen3.8-27B full-attention geometry: 24 query heads over 4 FP8 KV heads of width 256,
# verified as one masked block of 16 tokens with two private tail pages per request.
WIDTH, HEADS, KV_HEADS, DIM, TABLE_PAGES = 16, 24, 4, 256, 4
FP8_NAN = 0x7F


@torch.no_grad()
def test_noncausal_verify_reads_committed_prefix_and_private_tail():
    device = torch.device("cuda", 0)
    generator = torch.Generator(device=device).manual_seed(432)

    def randn(*shape):
        return torch.randn(shape, device=device, generator=generator) * .2

    # Six physical pages, two of them never referenced, in a permuted page table.
    key = randn(6, PAGE_TOKENS, KV_HEADS, DIM).to(torch.float8_e4m3fn)
    value = randn(6, PAGE_TOKENS, KV_HEADS, DIM).to(torch.float8_e4m3fn)
    clean_key, clean_value = key.clone(), value.clone()
    pages = torch.tensor([[5, 2, 4, 1]], dtype=torch.int32, device=device)
    query = randn(WIDTH, HEADS, DIM).bfloat16()
    block_key = randn(WIDTH, KV_HEADS, DIM).to(torch.float8_e4m3fn)
    block_value = randn(WIDTH, KV_HEADS, DIM).to(torch.float8_e4m3fn)
    starts = torch.zeros(1, dtype=torch.int64, device=device)
    counts = torch.full((1,), WIDTH, dtype=torch.int32, device=device)
    cu = torch.tensor([0, WIDTH], dtype=torch.int32, device=device)
    columns = torch.arange(WIDTH, device=device)
    tail_shape = (2, PAGE_TOKENS, KV_HEADS, DIM)

    def expected(committed):
        token_pages = pages[0].long().repeat_interleave(PAGE_TOKENS)[:committed]
        rows = torch.arange(committed, device=device) % PAGE_TOKENS
        k = torch.cat((clean_key[token_pages, rows], block_key)).float()
        v = torch.cat((clean_value[token_pages, rows], block_value)).float()
        k, v = (t.repeat_interleave(HEADS // KV_HEADS, dim=1).transpose(0, 1) for t in (k, v))
        scores = query.float().transpose(0, 1) @ k.transpose(1, 2) / DIM ** .5
        return (scores.softmax(-1) @ v).transpose(0, 1)

    with RecordedPreparationSession(
        device=device, checkpoint="qwen-solospec-tail", workload_schema="qwen-solospec-tail",
        numerical_policy="default",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        prepared = PreparedPagedAttention(
            query, key, value, pages, starts.int() + counts, cu, torch.zeros_like(query),
            mode="verify", width=WIDTH, causal=False,
            tail_key=key.new_empty(tail_shape), tail_value=value.new_empty(tail_shape),
            tuning_page_count=key.shape[0], session=session, workspace=arena,
            name="solospec.attention", caller_owned_placeholders=True,
        )
        assert prepared.decode and prepared.tma is None
        attention = prepared.functional(session=session, cache_seqlens=None, page_table=None,
                                        cu_seqlens_q=None, tail_key=None, tail_value=None)

        def draft_attention():
            # Production order: stage the committed partial page, then write the block's own KV.
            metadata = SimpleNamespace(starts=starts, lengths=counts, page_table=pages,
                                       positions=starts + columns)
            tail_key, tail_value = DraftPass.tail(key, metadata), DraftPass.tail(value, metadata)
            slots = DraftPass.slots(metadata)
            for tail, block in ((tail_key, block_key), (tail_value, block_value)):
                tail.view(torch.uint8).view(-1, KV_HEADS, DIM).index_copy_(0, slots, block.view(torch.uint8))
            lengths = (starts + counts).to(torch.int32)
            return attention(query, page_table=pages, cu_seqlens_q=cu, cache_seqlens=lengths,
                             tail_key=tail_key, tail_value=tail_value)

        session.tune()
        compiled = compile_forward(draft_attention)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            output = compiled()
        session.freeze()

        def replay():
            allocated = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated
            return output

        table_columns = torch.arange(TABLE_PAGES * PAGE_TOKENS, device=device)
        # Page-aligned, unaligned, boundary-crossing (start % 128 > 112), and empty prefixes.
        for committed in (0, 1, 112, 113, 125, 127, 128, 129, 255, 256, 383, 495):
            starts.fill_(committed)
            key.copy_(clean_key)
            value.copy_(clean_value)
            clean = replay().clone()
            torch.testing.assert_close(clean.float(), expected(committed), atol=.002, rtol=.02,
                                       msg=lambda message, c=committed: f"committed={c}: {message}")
            # Uncommitted target rows, including the remainder of the tail-start page, are never read.
            uncommitted = table_columns[committed:]
            physical = pages[0, uncommitted // PAGE_TOKENS].long() * PAGE_TOKENS + uncommitted % PAGE_TOKENS
            for cache in (key, value):
                cache.view(torch.uint8).view(-1, KV_HEADS, DIM)[physical] = FP8_NAN
            poisoned_key, poisoned_value = key.clone(), value.clone()
            assert torch.equal(replay(), clean), f"committed={committed}: uncommitted target rows changed the draft"
            # The draft block writes only private tails.
            assert torch.equal(key.view(torch.uint8), poisoned_key.view(torch.uint8))
            assert torch.equal(value.view(torch.uint8), poisoned_value.view(torch.uint8))
        graph.reset()


def _synthetic_target(device, generator):
    """Two Qwen3.8-27B layers (one GDN, one full attention) with BF16 projections and SoloSpec factors."""
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    def randn(shape, scale, dtype=torch.bfloat16):
        return (torch.randn(shape, device=device, generator=generator) * scale).to(dtype)

    text = dict(model_type="qwen3_5_text", hidden_act="silu", attention_bias=False, linear_conv_kernel_dim=4,
                linear_key_head_dim=128, linear_num_key_heads=16, linear_num_value_heads=48,
                linear_value_head_dim=128, head_dim=DIM, tie_word_embeddings=False, hidden_size=5120,
                intermediate_size=17408, vocab_size=248320, num_hidden_layers=2, num_attention_heads=HEADS,
                num_key_value_heads=KV_HEADS, max_position_embeddings=4096,
                layer_types=["linear_attention", "full_attention"], rms_norm_eps=1e-6,
                rope_parameters=dict(rope_type="default", partial_rotary_factor=.25, rope_theta=1e7))
    config = ModelConfig(text, {}, draft=SoloSpecConfig({}))
    tree = canonical_tree(Qwen3_5TextModel, Qwen3_5TextConfig.from_dict(text))
    projections = {}
    for name, parameter in list(tree.named_parameters()):
        parent, _, field = name.rpartition(".")
        module = tree.get_submodule(parent)
        linear = isinstance(module, torch.nn.Linear)
        if field == "A_log":
            tensor = randn(parameter.shape, .5, torch.float32)
        elif name.endswith("norm.weight"):
            tensor = 1 + randn(parameter.shape, .05, torch.float32)
        else:
            tensor = randn(parameter.shape, parameter.shape[1] ** -.5 if linear else 1 if "embed" in name else .1)
        setattr(module, field, torch.nn.Parameter(tensor, requires_grad=False))
        if linear and not parent.endswith(("in_proj_b", "in_proj_a")):
            projections[parent] = tensor
    # BF16 checkpoints load GDN gates as one grouped projection.
    prefix = "layers.0.linear_attn."
    projections[prefix + "in_proj_ba"] = torch.cat((tree.get_parameter(prefix + "in_proj_b.weight"),
                                                    tree.get_parameter(prefix + "in_proj_a.weight")))
    factors = tuple((randn((RANK, 6144), .01, torch.float32), randn((5120, RANK), .01, torch.float32))
                    for _ in range(2))
    head = {name: randn(shape, .02, torch.float32) for name, shape in HEAD_SHAPES.items()}
    return ModelWeights(config, tree, projections, randn((248320, 5120), 5120 ** -.5), 0,
                        draft=SoloSpecWeights(factors, head))


@torch.no_grad()
def test_captured_masked_draft_decoder_leaves_target_state_frozen():
    device = torch.device("cuda", 0)
    generator = torch.Generator(device=device).manual_seed(433)
    torch.cuda.reset_peak_memory_stats(device)
    weights = _synthetic_target(device, generator)
    config = weights.config
    pool = ContinuationPool.for_model(config, 3, TABLE_PAGES, device, mtp=True, verification_width=WIDTH)
    key_cache, value_cache = pool.attention(1, config)
    for cache in (key_cache, value_cache):
        cache.copy_((torch.randn(cache.shape, device=device, generator=generator) * .5).to(cache.dtype))
    state = pool.recurrent(0)
    state.convolution.copy_(torch.randn(state.convolution.shape, device=device, generator=generator) * .1)
    state.recurrent.copy_(torch.randn(state.recurrent.shape, device=device, generator=generator) * .01)
    clean_key, clean_value = key_cache.clone(), value_cache.clone()

    # A packed target can sample every position while processing only a two-token prefix.
    target_scratch = Scratch.allocate(2, WIDTH, config, device)
    metadata = Metadata.allocate(WIDTH, 1, TABLE_PAGES, device, samples=WIDTH)
    rows = torch.ones(1, dtype=torch.int64, device=device)
    pages = torch.arange(TABLE_PAGES, dtype=torch.int32, device=device).flip(0)[None]
    tokens = torch.full((1, WIDTH), MASK_ID, device=device)
    tokens[0, 0] = 1234
    live = torch.ones(1, dtype=torch.int32, device=device)

    def set_inputs(committed):
        metadata.set(torch.tensor([committed], device=device), torch.tensor([WIDTH], dtype=torch.int32, device=device),
                     rows, pages, tokens, live)

    set_inputs(130)
    with RecordedPreparationSession(
        device=device, checkpoint="qwen-solospec-draft", workload_schema="qwen-solospec-draft",
        numerical_policy="default",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        owner = SoloSpecPreparation(weights, pool, DeviceRequestState.allocate(device, vocab_size=config.vocabulary, capacity=1),
            BatchInputs.allocate(WIDTH, TABLE_PAGES, device, capacity=1), target_scratch,
            completion=CompletionOutputs.allocate((2, 1, 16 + WIDTH), device=device),
            frame=torch.zeros(1, dtype=torch.int32, device=device),
            sequence=torch.ones(1, dtype=torch.int64, device=device),
            session=session, workspace=arena, verification_width=WIDTH)
        draft = owner.proposer(owner.weights, owner.draft_scratch.rows(WIDTH, WIDTH), metadata, pool,
                               runtime=None, vocabulary_runtime=None, coordinator=None, session=session,
                               name="solospec.draft", workspace=arena)
        session.tune()
        owner.release_examples()
        compiled = compile_forward(lambda: draft(metadata))
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            output = tree_flatten(compiled())[0]
        session.freeze()

        def replay():
            allocated = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated
            return output

        table_columns = torch.arange(TABLE_PAGES * PAGE_TOKENS, device=device)
        # Unaligned, page-aligned, and page-crossing masked blocks after a committed prefix.
        for committed in (1, 125, 127, 128, 130, 255, 300):
            key_cache.copy_(clean_key)
            value_cache.copy_(clean_value)
            set_inputs(committed)
            expected = [t.clone() for t in tree_flatten(compiled())[0]]
            backing = pool.backing.clone()
            observed = replay()
            assert all(torch.equal(a, b) for a, b in zip(observed, expected, strict=True)), committed
            assert all(torch.isfinite(t).all() for t in observed if t.is_floating_point()), committed
            assert not (observed[1] == MASK_ID).any(), committed
            # The draft writes neither KV pages nor recurrent or convolution rows of the target.
            assert torch.equal(pool.backing, backing), committed
            # Disposable draft convolution scratch and uncommitted target rows are never read.
            owner.convolution.fill_(float("nan"))
            uncommitted = table_columns[committed:]
            physical = pages[0, uncommitted // PAGE_TOKENS].long() * PAGE_TOKENS + uncommitted % PAGE_TOKENS
            for cache in (key_cache, value_cache):
                cache.view(torch.uint8).view(-1, KV_HEADS, DIM)[physical] = FP8_NAN
            assert all(torch.equal(a, b) for a, b in zip(replay(), expected, strict=True)), committed
        graph.reset()
    print(f"device={torch.cuda.get_device_name(device)} "
          f"peak_allocated_gib={torch.cuda.max_memory_allocated(device) / 2**30:.2f}", flush=True)
