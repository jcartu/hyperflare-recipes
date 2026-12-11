# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Two-host RoCE CUDA parity and graph-capture test for sharded QSA selection.

Run on two assigned hosts with FLARE_RUN_ROCE_TESTS=1, FLARE_TEST_RANK=0 or 1,
and the same FLARE_TEST_RENDEZVOUS=tcp://ADDRESS:PORT.
"""

from __future__ import annotations

from datetime import timedelta
import os
import socket
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
import torch
import torch.distributed as dist

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.qwen38.attention import (
    PreparedAttention,
    QSAMetadata,
    QSAScratch,
    QSAState,
    RotaryTables,
)
from hyperflare_recipes.recipes.qwen38.qsa_sharded import (
    DECODE_GATHER_COLUMNS,
    PREFILL_GATHER_COLUMNS,
    sharded_decode_max_rows,
    sharded_prefill_max_rows,
)
from ignition.preparation.aot import ForwardCache
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_ranks import _use_interface
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_ROCE_TESTS") != "1",
    reason="requires two assigned RoCE hosts",
)


def _make_dummy_qsa_module(device: torch.device):
    q_norm = torch.nn.RMSNorm(256, eps=1e-6, device=device, dtype=torch.bfloat16).requires_grad_(False)
    k_norm = torch.nn.RMSNorm(256, eps=1e-6, device=device, dtype=torch.bfloat16).requires_grad_(False)
    return SimpleNamespace(
        config=SimpleNamespace(rms_norm_eps=1e-6),
        q_norm=q_norm,
        k_norm=k_norm,
        indexer=SimpleNamespace(
            q_layernorm=SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16, device=device)),
            k_layernorm=SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16, device=device)),
        ),
    )


def _make_weights(device: torch.device, q_heads: int, kv_heads: int, seed: int):
    from b12x.gemm.blockscaled import pack_weight

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def mat(out_f: int, in_f: int):
        w = torch.randn((out_f, in_f), generator=gen) * 0.02
        return pack_weight(
            w.to(torch.float8_e4m3fn).to(device),
            torch.full((out_f, in_f // 32), 127, dtype=torch.uint8, device=device),
            recipe="mxfp8",
        )

    return {
        "qkv_proj": mat(q_heads * 512 + 2 * kv_heads * 256, 2560),
        "indexer.index_qk_proj": mat(640, 2560),
        "o_proj": mat(2560, q_heads * 256),
    }


def _make_rotary(context: int, device: torch.device):
    cfg = SimpleNamespace(
        head_dim=256,
        rope_parameters={"partial_rotary_factor": 0.25, "mrope_section": (11, 11, 10), "rope_theta": 10000000},
    )
    return RotaryTables.allocate(cfg, context, device)


class _ShardedQSAForward:
    def __init__(self, attn: PreparedAttention, source: torch.Tensor, meta: QSAMetadata, output: torch.Tensor):
        self.attn = attn
        self.source = source
        self.meta = meta
        self.output = output

    def __call__(self):
        self.output.copy_(self.attn(self.source, self.meta))


def _reset_caches(states, *, seed: int, exact_ties: bool, device: torch.device):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    k_init = torch.randn(states[0].main_k_cache.shape, generator=gen).to(torch.float8_e4m3fn).to(device)
    v_init = torch.randn(states[0].main_v_cache.shape, generator=gen).to(torch.float8_e4m3fn).to(device)
    if exact_ties:
        c_init = torch.ones(states[0].compressed_k_cache.shape, dtype=torch.bfloat16, device=device) * 0.25
    else:
        c_init = (torch.randn(states[0].compressed_k_cache.shape, generator=gen) * 0.5).bfloat16().to(device)
    for st in states:
        st.main_k_cache.copy_(k_init)
        st.main_v_cache.copy_(v_init)
        st.compressed_k_cache.copy_(c_init)
        st.raw_k_ring.zero_()
        st.raw_logical_positions.fill_(-1)
        st.raw_rope_positions.fill_(-1)
        st.raw_interval_start_positions.fill_(-1)
    return gen


def _assert_zero_allocations(before: dict, after: dict) -> None:
    for counter in (
        "allocation.all.allocated",
        "allocation.all.freed",
        "segment.all.allocated",
        "segment.all.freed",
    ):
        assert before[counter] == after[counter], f"{counter} changed: {before[counter]} -> {after[counter]}"


def _assert_replicated_caches_equal(actual: QSAState, reference: QSAState, label: str) -> None:
    assert torch.equal(actual.compressed_k_cache, reference.compressed_k_cache), label
    assert torch.equal(actual.raw_k_ring, reference.raw_k_ring), label
    assert torch.equal(actual.raw_logical_positions, reference.raw_logical_positions), label
    assert torch.equal(actual.raw_rope_positions, reference.raw_rope_positions), label
    assert torch.equal(actual.raw_interval_start_positions, reference.raw_interval_start_positions), label


@torch.no_grad()
def test_roce_sharded_qsa_decode_and_prefill_parity(tmp_path):
    """Two-host RoCE sharded QSA matches unsharded QSA at both 1024-col prefill and 2048-col decode widths."""
    rank = int(os.environ["FLARE_TEST_RANK"])
    rendezvous = os.environ["FLARE_TEST_RENDEZVOUS"]
    address = urlsplit(rendezvous)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
        route.connect((address.hostname, address.port))
        _use_interface(route.getsockname()[0])

    world = 2
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(minutes=5)
    )

    runtime = None
    session = None
    session_entered = False
    graphs = []
    try:
        group = dist.group.WORLD
        coordinator = CollectivePreparation(group)
        assert coordinator.spans_hosts
        shard = TensorParallelShard(rank, world)

        context = 524416
        page_size = 64
        multi_chunk_seqlens = [64, 65536, context, 0]
        num_pages = sum((length + page_size - 1) // page_size for length in multi_chunk_seqlens)
        decode_tokens, decode_batch = 32, 4
        prefill_tokens, prefill_batch = 512, 1

        decode_max_rows = sharded_decode_max_rows(context=context, max_rows=decode_tokens, world_size=world)
        prefill_max_rows = sharded_prefill_max_rows(prefill_chunk_size=prefill_tokens, world_size=world)
        assert decode_max_rows == decode_tokens
        assert prefill_max_rows == prefill_tokens // world
        gather_bytes = max(
            decode_max_rows * DECODE_GATHER_COLUMNS * 2,
            prefill_max_rows * PREFILL_GATHER_COLUMNS * 2,
        )
        runtime = create_roce_runtime(
            group,
            device,
            max_tokens=decode_tokens,
            pipe_tokens=prefill_tokens,
            hidden_size=2560,
            gather_bytes=gather_bytes,
        )

        session = RecordedPreparationSession(
            device=device,
            checkpoint="roce-sharded-qsa",
            workload_schema="roce-sharded-qsa-v1",
            numerical_policy="default",
            coordinator=coordinator,
            autotune_effort="off",
            compile_workers=1,
        )
        session.__enter__()
        session_entered = True

        module = _make_dummy_qsa_module(device)
        weights = _make_weights(device, q_heads=12, kv_heads=1, seed=41)
        rotary = _make_rotary(context, device)
        arena = ScratchArena(device, overlap=True)
        session.register_scratch(arena)

        state_ref = QSAState.allocate(pages=1, slots=decode_batch + 1, device=device, draft_tokens=7, kv_heads=1)
        state_shd = QSAState.allocate(pages=1, slots=decode_batch + 1, device=device, draft_tokens=7, kv_heads=1)

        decode_ex = torch.zeros((decode_tokens, 2560), dtype=torch.bfloat16, device=device)
        decode_meta_ex = QSAMetadata.allocate(tokens=decode_tokens, batch=decode_batch, context=context, device=device)
        ref_decode = PreparedAttention(
            module, weights, decode_ex,
            QSAScratch.allocate(decode_tokens, device, world_size=world),
            state_ref, decode_meta_ex, rotary,
            session=session, name="ref_decode", draft_tokens=7,
            workspace=arena, projection_workspace=arena, max_cache_pages=num_pages,
        ).functional(session=session)
        shd_decode = PreparedAttention(
            module, weights, decode_ex,
            QSAScratch.allocate(decode_tokens, device, world_size=world),
            state_shd, decode_meta_ex, rotary,
            session=session, name="shd_decode", draft_tokens=7,
            workspace=arena, projection_workspace=arena, max_cache_pages=num_pages,
            shard=shard, qsa_gather_runtime=runtime, qsa_shard_mode="group", coordinator=coordinator,
        ).functional(session=session)

        prefill_ex = torch.zeros((prefill_tokens, 2560), dtype=torch.bfloat16, device=device)
        prefill_meta_ex = QSAMetadata.allocate(
            tokens=prefill_tokens, batch=prefill_batch, context=context, device=device
        )
        ref_prefill = PreparedAttention(
            module, weights, prefill_ex,
            QSAScratch.allocate(prefill_tokens, device, world_size=world),
            state_ref, prefill_meta_ex, rotary,
            session=session, name="ref_prefill", draft_tokens=7,
            workspace=arena, projection_workspace=arena, max_cache_pages=num_pages,
        ).functional(session=session)
        shd_prefill = PreparedAttention(
            module, weights, prefill_ex,
            QSAScratch.allocate(prefill_tokens, device, world_size=world),
            state_shd, prefill_meta_ex, rotary,
            session=session, name="shd_prefill", draft_tokens=7,
            workspace=arena, projection_workspace=arena, max_cache_pages=num_pages,
            shard=shard, qsa_gather_runtime=runtime, qsa_shard_mode="row", coordinator=coordinator,
        ).functional(session=session)

        session.tune(show_progress=False)
        select_state = shd_decode.sharded.select_plan._prepared.state
        assert select_state.caps.max_groups > select_state.score_chunk_groups
        assert select_state.num_score_chunks == 2
        arena.release_preparation()

        # RoCE forces single-stream serial execution even on an overlapping arena with MXFP8 weights.
        assert shd_decode.sharded.overlap is False
        assert shd_decode.parallel_projections is None
        assert shd_decode.sharded.gather.roce is True
        assert shd_decode.sharded.send_shape == (decode_tokens, DECODE_GATHER_COLUMNS)
        assert shd_prefill.sharded.overlap is False
        assert shd_prefill.parallel_projections is None
        assert shd_prefill.sharded.gather.roce is True
        assert shd_prefill.sharded.send_shape == (prefill_tokens // world, PREFILL_GATHER_COLUMNS)

        final_ref = state_ref.resize_pages_for_preparation(num_pages)
        final_shd = state_shd.resize_pages_for_preparation(num_pages)
        for attn in (ref_decode, ref_prefill):
            attn.rebind_pages_for_preparation(final_ref)
        for attn in (shd_decode, shd_prefill):
            attn.rebind_pages_for_preparation(final_shd)

        decode_src = torch.zeros((decode_tokens, 2560), dtype=torch.bfloat16, device=device)
        decode_meta = QSAMetadata.allocate(tokens=decode_tokens, batch=decode_batch, context=context, device=device)
        decode_out = torch.empty((decode_tokens, 2560), dtype=torch.bfloat16, device=device)
        decode_fwd = _ShardedQSAForward(shd_decode, decode_src, decode_meta, decode_out)

        prefill_src = torch.zeros((prefill_tokens, 2560), dtype=torch.bfloat16, device=device)
        prefill_meta = QSAMetadata.allocate(tokens=prefill_tokens, batch=prefill_batch, context=context, device=device)
        prefill_out = torch.empty((prefill_tokens, 2560), dtype=torch.bfloat16, device=device)
        prefill_fwd = _ShardedQSAForward(shd_prefill, prefill_src, prefill_meta, prefill_out)

        cache = ForwardCache(
            namespace={"test": "roce-sharded-qsa"},
            device=device,
            root=tmp_path,
            compile_workers=1,
        )
        bound = cache.prepare_many(
            {"decode": decode_fwd, "prefill": prefill_fwd},
            {
                "decode": GraphSignature("decode", decode_tokens, 1),
                "prefill": GraphSignature("prefill", 1, prefill_tokens),
            },
            coordinator=coordinator,
        )

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        captured = {}
        for name in ("decode", "prefill"):
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with runtime.capture(stream=stream), session.capture(), torch.cuda.graph(graph, stream=stream):
                bound[name]()
            graphs.append(graph)
            captured[name] = graph
        torch.cuda.synchronize(device)

        # Group-split RoCE decode covers short, boundary, inactive, tied, and multi-chunk rows.
        decode_scenarios = (
            ("mixed_short_and_boundary", [1, 63, 64, 2048], False),
            ("inactive_and_long", [0, 4096, 6144, 7936], False),
            ("exact_ties_across_ranks", [4096, 5120, 6144, 7168], True),
            ("multi_chunk_tail_and_empty_followup", multi_chunk_seqlens, False),
        )
        width = decode_tokens // decode_batch
        for label, seqlens, exact_ties in decode_scenarios:
            gen = _reset_caches((final_ref, final_shd), seed=900 + len(label), exact_ties=exact_ties, device=device)
            decode_src.copy_((torch.randn((decode_tokens, 2560), generator=gen) * 0.5).bfloat16().to(device))
            decode_meta.main_block_table.fill_(-1)
            decode_meta.compressed_block_table.fill_(-1)
            decode_meta.raw_state_slot_ids.fill_(-1)
            decode_meta.request_ids.fill_(-1)
            decode_meta.query_positions.fill_(-1)
            decode_meta.rope_positions.fill_(-1)
            decode_meta.sequence_lengths.zero_()
            decode_meta.query_start_loc.zero_()
            decode_meta.num_accepted_tokens.fill_(1)
            decode_meta.is_prefilling.fill_(False)
            decode_meta.slot_mapping.fill_(-1)
            offset = 0
            next_page = 0
            for b_idx, slen in enumerate(seqlens):
                if slen == 0:
                    decode_meta.query_start_loc[b_idx + 1] = offset
                    continue
                pages = (slen + page_size - 1) // page_size
                decode_meta.main_block_table[b_idx, :pages] = torch.arange(
                    next_page, next_page + pages, dtype=torch.int32, device=device
                )
                next_page += pages
                decode_meta.raw_state_slot_ids[b_idx] = b_idx + 1
                live_w = min(width, slen)
                decode_meta.request_ids[offset : offset + live_w] = b_idx
                pos = torch.arange(slen - live_w, slen, dtype=torch.int64, device=device)
                decode_meta.query_positions[offset : offset + live_w] = pos
                decode_meta.rope_positions[offset : offset + live_w] = pos[:, None].expand(-1, 3)
                decode_meta.sequence_lengths[b_idx] = slen
                decode_meta.slot_mapping[offset : offset + live_w] = (
                    decode_meta.main_block_table[b_idx, pos // page_size].long() * page_size + pos % page_size
                )
                offset += live_w
                decode_meta.query_start_loc[b_idx + 1] = offset
            decode_meta.compressed_block_table.copy_(decode_meta.main_block_table)

            with torch.cuda.stream(stream):
                ref_out = ref_decode(decode_src, decode_meta)
            torch.cuda.synchronize(device)
            dist.barrier()
            before = torch.cuda.memory_stats(device)
            captured["decode"].replay()
            torch.cuda.synchronize(device)
            after = torch.cuda.memory_stats(device)
            runtime.check_health()
            _assert_zero_allocations(before, after)
            _assert_replicated_caches_equal(final_shd, final_ref, label)
            max_diff = (decode_out.float() - ref_out.float()).abs().max().item()
            assert max_diff <= 2e-2, f"{label}: max diff {max_diff}"
            local_cpu = decode_out.cpu()
            gathered = [torch.empty_like(local_cpu) for _ in range(world)]
            dist.all_gather(gathered, local_cpu, group=group)
            assert torch.equal(gathered[0], gathered[1]), f"{label}: rank outputs diverged"

        # Row-split RoCE prefill scenarios: boundary, partial chunk, and exact score ties.
        prefill_scenarios = (
            ("boundary_2050", 2050, 512, False),
            ("long_6000_partial", 6000, 384, False),
            ("ties_6000", 6000, 512, True),
        )
        for label, seqlen, live_tokens, exact_ties in prefill_scenarios:
            gen = _reset_caches((final_ref, final_shd), seed=1200 + len(label), exact_ties=exact_ties, device=device)
            prefill_src.copy_((torch.randn((prefill_tokens, 2560), generator=gen) * 0.5).bfloat16().to(device))
            prefill_meta.main_block_table.fill_(-1)
            prefill_meta.compressed_block_table.fill_(-1)
            prefill_meta.raw_state_slot_ids.fill_(-1)
            prefill_meta.request_ids.fill_(-1)
            prefill_meta.query_positions.fill_(-1)
            prefill_meta.rope_positions.fill_(-1)
            prefill_meta.sequence_lengths.zero_()
            prefill_meta.query_start_loc.zero_()
            prefill_meta.num_accepted_tokens.fill_(1)
            prefill_meta.is_prefilling.fill_(True)
            prefill_meta.slot_mapping.fill_(-1)

            pages = (seqlen + page_size - 1) // page_size
            prefill_meta.main_block_table[0, :pages] = torch.arange(pages, dtype=torch.int32, device=device)
            prefill_meta.compressed_block_table.copy_(prefill_meta.main_block_table)
            prefill_meta.raw_state_slot_ids[0] = 1
            prefill_meta.request_ids[:live_tokens] = 0
            pos = torch.arange(seqlen - live_tokens, seqlen, dtype=torch.int64, device=device)
            prefill_meta.query_positions[:live_tokens] = pos
            prefill_meta.rope_positions[:live_tokens] = pos[:, None].expand(-1, 3)
            prefill_meta.sequence_lengths[0] = seqlen
            prefill_meta.query_start_loc[1] = live_tokens
            prefill_meta.slot_mapping[:live_tokens] = pos

            with torch.cuda.stream(stream):
                ref_out = ref_prefill(prefill_src, prefill_meta)
            torch.cuda.synchronize(device)
            dist.barrier()
            before = torch.cuda.memory_stats(device)
            captured["prefill"].replay()
            torch.cuda.synchronize(device)
            after = torch.cuda.memory_stats(device)
            runtime.check_health()
            _assert_zero_allocations(before, after)
            _assert_replicated_caches_equal(final_shd, final_ref, label)
            assert torch.equal(prefill_out, ref_out), (
                f"{label}: max diff {(prefill_out.float() - ref_out.float()).abs().max().item()}"
            )
    finally:
        for graph in graphs:
            graph.reset()
        if session_entered:
            session.__exit__(None, None, None)
        if session is not None:
            session.close()
        if runtime is not None:
            runtime.close()
        dist.destroy_process_group()
