# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CUDA tests for paged NVFP4 (nvfp4_4o6k) KV writer, attention, and partial-page state transfer."""

from __future__ import annotations

import gc
import os

import pytest
import torch

from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.paged_state import (
    NVFP4_BLOCK_SIZE,
    NVFP4_HEAD_DIM,
    NVFP4_PAGE_TOKENS,
    PagedStateStorage,
    nvfp4_kv_page_specs,
)
from ignition.components.state import StateLayout
from ignition.components.state_transfer import PreparedStateTransfer, StateCommands
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned SM120/SM121 GPU",
)

_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _require_sm120_sm121():
    cap = torch.cuda.get_device_capability(0)
    if cap not in ((12, 0), (12, 1)):
        pytest.skip(f"nvfp4_4o6k kernels require SM120/SM121, got SM{cap[0]}{cap[1]}")


def _dequantize_nvfp4_4o6k(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize packed uint8 [..., D//2] + E4M3 uint8 [..., D//16] into float32 [..., D]."""
    lut = _FP4_LUT.to(packed.device)
    lo = lut[(packed & 0x0F).long()]
    hi = lut[((packed >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    sc = scales.view(torch.float8_e4m3fn).float()
    return (vals.reshape(*packed.shape[:-1], -1, NVFP4_BLOCK_SIZE) * sc.unsqueeze(-1)).reshape(vals.shape)


def _sdpa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    start: int,
    window: int = -1,
    sink: torch.Tensor | None = None,
    rel_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal GQA SDPA reference for one request with optional sliding window, sink, and relative bias."""
    q_len, hq, dim = q.shape
    kv_len, hkv, _ = k.shape
    repeat = hq // hkv
    kf = k.float().repeat_interleave(repeat, dim=1)
    vf = v.float().repeat_interleave(repeat, dim=1)
    scores = torch.einsum("qhd,khd->qhk", q.float(), kf) / (dim ** 0.5)
    q_pos = torch.arange(start, start + q_len, device=q.device)[:, None]
    k_pos = torch.arange(kv_len, device=q.device)[None, :]
    dist = q_pos - k_pos
    mask = dist < 0
    if window >= 0:
        mask = mask | (dist > window)
    if rel_bias is not None:
        extent = rel_bias.shape[-1]
        in_range = (dist >= 0) & (dist < extent)
        gathered = rel_bias.float().gather(2, dist.clamp(0, extent - 1)[:, None, :].expand(-1, hq, -1))
        scores = scores + torch.where(in_range[:, None, :], gathered, 0.0)
    scores = scores.masked_fill(mask[:, None, :], float("-inf"))
    if sink is not None:
        s = sink.float()
        if s.ndim == 1:
            s = s[None, :, None].expand(q_len, -1, 1)
        else:
            s = s.unsqueeze(-1)
        probs = torch.cat((scores, s), dim=-1).softmax(dim=-1)[..., :-1]
        probs = torch.where(torch.isposinf(s), torch.zeros_like(probs), probs)
    else:
        probs = scores.softmax(dim=-1)
    return torch.einsum("qhk,khd->qhd", probs, vf)


@pytest.mark.parametrize("caller_owned", [False, True])
@pytest.mark.parametrize("mode,batch,width,counts,start", [
    ("prefill", 1, 1, [257], 130),
    ("prefill", 4, 128, [64, 0, 128, 37], 129),
    ("decode", 4, 1, [1, 0, 1, 1], 131),
    ("verify", 4, 8, [6, 1, 0, 2], 127),
])
@torch.no_grad()
def test_nvfp4_writer_and_attention_compiled_graph_replay(caller_owned, mode, batch, width, counts, start):
    _require_sm120_sm121()
    device = torch.device("cuda", 0)
    torch.manual_seed(17)
    hq, hkv, dim = 16, 2, NVFP4_HEAD_DIM
    total_q = sum(counts) if mode != "prefill" or batch > 1 else counts[0]
    if mode == "prefill" and batch > 1:
        total_q = 256
    elif mode == "decode":
        total_q = batch
    elif mode == "verify":
        total_q = batch * width
    max_seq = start + max(counts)
    pages_per_req = (max_seq + NVFP4_PAGE_TOKENS - 1) // NVFP4_PAGE_TOKENS
    total_pages = batch * pages_per_req

    k_cache = torch.zeros((total_pages, NVFP4_PAGE_TOKENS, hkv, dim // 2), dtype=torch.uint8, device=device)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros((total_pages, NVFP4_PAGE_TOKENS, hkv, dim // NVFP4_BLOCK_SIZE), dtype=torch.uint8, device=device)
    v_scales = torch.zeros_like(k_scales)

    # Seed prefix history [0..start) in pages via a separate writer pass.
    prefix_k = torch.randn((batch * start, hkv, dim), dtype=torch.bfloat16, device=device) * 0.4
    prefix_v = torch.randn((batch * start, hkv, dim), dtype=torch.bfloat16, device=device) * 0.4
    prefix_slots = torch.cat([
        torch.arange(b * pages_per_req * NVFP4_PAGE_TOKENS, b * pages_per_req * NVFP4_PAGE_TOKENS + start,
                     dtype=torch.int64, device=device)
        for b in range(batch)
    ])

    q = torch.randn((total_q, hq, dim), dtype=torch.bfloat16, device=device) * 0.25
    k_new = torch.randn((total_q, hkv, dim), dtype=torch.bfloat16, device=device) * 0.4
    v_new = torch.randn((total_q, hkv, dim), dtype=torch.bfloat16, device=device) * 0.4
    out_ex = torch.empty_like(q)
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(batch, pages_per_req)
    lengths = torch.tensor([start + c if c > 0 else 0 for c in counts], dtype=torch.int32, device=device)
    cu = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32, device=device)
    slots = torch.full((total_q,), -1, dtype=torch.int64, device=device)
    offset = 0
    for b, c in enumerate(counts):
        if c > 0:
            base = b * pages_per_req * NVFP4_PAGE_TOKENS + start
            slots[offset : offset + c] = torch.arange(base, base + c, dtype=torch.int64, device=device)
        offset += c

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"nvfp4-comp-{mode}-{batch}-{width}-{caller_owned}",
        workload_schema="nvfp4-component-test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        prefix_writer = PreparedPagedKVWriter(
            prefix_k, prefix_v, k_cache, v_cache, prefix_slots,
            k_scales=k_scales, v_scales=v_scales,
            session=session, name="prefix_write", caller_owned_placeholders=caller_owned,
        )
        writer = PreparedPagedKVWriter(
            k_new, v_new, k_cache, v_cache, slots,
            k_scales=k_scales, v_scales=v_scales,
            session=session, name="live_write", caller_owned_placeholders=caller_owned,
        ).functional()
        attention = PreparedPagedAttention(
            q, k_cache, v_cache, page_table, lengths, cu, out_ex,
            mode=mode, width=width, k_scales=k_scales, v_scales=v_scales,
            session=session, workspace=arena, name="attend",
            caller_owned_placeholders=caller_owned,
        ).functional(session=session, page_table=None, cache_seqlens=None, cu_seqlens_q=None)
        session.tune()
        prefix_writer()
        torch.cuda.synchronize()
        init_k, init_ks = k_cache.clone(), k_scales.clone()
        init_v, init_vs = v_cache.clone(), v_scales.clone()

        def step():
            writer(k_new, v_new, slots)
            return attention(q, page_table=page_table, cache_seqlens=lengths, cu_seqlens_q=cu)

        compiled = compile_forward(step)
        compiled()
        session.freeze()

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            actual = compiled()

        k_cache.copy_(init_k)
        k_scales.copy_(init_ks)
        v_cache.copy_(init_v)
        v_scales.copy_(init_vs)
        gc.collect()
        torch.cuda.synchronize()
        allocs = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs
        first = actual.clone()

        # Verify numerical parity against exact dequantized NVFP4 K/V and BF16 SDPA.
        k_deq = _dequantize_nvfp4_4o6k(k_cache, k_scales).view(batch, pages_per_req * NVFP4_PAGE_TOKENS, hkv, dim)
        v_deq = _dequantize_nvfp4_4o6k(v_cache, v_scales).view(batch, pages_per_req * NVFP4_PAGE_TOKENS, hkv, dim)
        offset = 0
        for b, c in enumerate(counts):
            if c == 0:
                continue
            ref_deq = _sdpa_reference(
                q[offset : offset + c], k_deq[b, : start + c], v_deq[b, : start + c], start=start
            )
            obs = first[offset : offset + c].float()
            rel_err = (obs - ref_deq).norm() / ref_deq.norm().clamp_min(1e-6)
            cos = torch.nn.functional.cosine_similarity(obs.flatten(), ref_deq.flatten(), dim=0)
            if mode == "prefill":
                # SM120 FP8 E4M3 MMA prefill precision.
                assert cos.item() > 0.999, f"{mode} req {b} cos={cos.item():.6f}"
                assert rel_err.item() < 0.04, f"{mode} req {b} rel_err={rel_err.item():.4f}"
            else:
                assert cos.item() > 0.9998, f"{mode} req {b} cos={cos.item():.6f}"
                assert rel_err.item() < 0.005, f"{mode} req {b} rel_err={rel_err.item():.4f}"
            offset += c

        # Replay determinism + inactive zero-length replay leaves caches untouched.
        saved_k, saved_ks = k_cache.clone(), k_scales.clone()
        saved_v, saved_vs = v_cache.clone(), v_scales.clone()
        slots_orig, lengths_orig, cu_orig = slots.clone(), lengths.clone(), cu.clone()
        slots.fill_(-1)
        lengths.zero_()
        cu.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(k_cache, saved_k) and torch.equal(k_scales, saved_ks)
        assert torch.equal(v_cache, saved_v) and torch.equal(v_scales, saved_vs)

        slots.copy_(slots_orig)
        lengths.copy_(lengths_orig)
        cu.copy_(cu_orig)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual[: sum(counts)], first[: sum(counts)], rtol=0, atol=0)
        graph.reset()


@pytest.mark.parametrize("mode,width,window,sink_layout,use_rel_bias", [
    ("prefill", 1, 256, "head", False),
    ("prefill", 257, -1, "row", True),
    ("decode", 1, 256, "head", False),
    ("decode", 1, -1, "row", True),
    ("verify", 4, -1, "row", True),
])
@torch.no_grad()
def test_nvfp4_sliding_window_sinks_and_relative_bias(mode, width, window, sink_layout, use_rel_bias):
    _require_sm120_sm121()
    device = torch.device("cuda", 0)
    torch.manual_seed(31)
    hq, hkv, dim = 12, 2, NVFP4_HEAD_DIM
    batch = 1 if mode == "prefill" else 2
    q_len = 257 if mode == "prefill" else width
    total_q = batch * q_len
    start = 300
    pages_per_req = (start + q_len + NVFP4_PAGE_TOKENS - 1) // NVFP4_PAGE_TOKENS
    total_pages = batch * pages_per_req

    k_cache = torch.zeros((total_pages, NVFP4_PAGE_TOKENS, hkv, dim // 2), dtype=torch.uint8, device=device)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros((total_pages, NVFP4_PAGE_TOKENS, hkv, dim // NVFP4_BLOCK_SIZE), dtype=torch.uint8, device=device)
    v_scales = torch.zeros_like(k_scales)

    full_k = torch.randn((batch, start + q_len, hkv, dim), dtype=torch.bfloat16, device=device) * 0.35
    full_v = torch.randn((batch, start + q_len, hkv, dim), dtype=torch.bfloat16, device=device) * 0.35
    write_slots = torch.cat([
        torch.arange(b * pages_per_req * NVFP4_PAGE_TOKENS, b * pages_per_req * NVFP4_PAGE_TOKENS + start + q_len,
                     dtype=torch.int64, device=device)
        for b in range(batch)
    ])

    q = torch.randn((total_q, hq, dim), dtype=torch.bfloat16, device=device) * 0.25
    out_ex = torch.empty_like(q)
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(batch, pages_per_req)
    lengths = torch.full((batch,), start + q_len, dtype=torch.int32, device=device)
    cu = torch.arange(batch + 1, dtype=torch.int32, device=device) * q_len

    sink = (
        torch.randn((total_q, hq), dtype=torch.float32, device=device)
        if sink_layout == "row"
        else torch.randn((hq,), dtype=torch.float32, device=device)
    )
    rel_extent = 1024
    rel_kwargs = {}
    rel_factors = rel_proj = rel_dense = None
    if use_rel_bias:
        rel_factors = torch.randn((total_q, hq, 16), dtype=torch.bfloat16, device=device) * 0.2
        rel_proj = torch.randn((rel_extent, 16), dtype=torch.bfloat16, device=device) * 0.2
        rel_dense = (rel_factors.float() @ rel_proj.float().T).bfloat16().contiguous()
        if mode == "prefill":
            rel_kwargs = dict(relative_bias_factors=rel_factors, relative_bias_projection=rel_proj)
        else:
            rel_kwargs = dict(relative_bias=rel_dense)

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"nvfp4-feat-{mode}-{window}-{sink_layout}-{use_rel_bias}",
        workload_schema="nvfp4-feature-test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        writer = PreparedPagedKVWriter(
            full_k.reshape(-1, hkv, dim), full_v.reshape(-1, hkv, dim),
            k_cache, v_cache, write_slots, k_scales=k_scales, v_scales=v_scales,
            session=session, name="write", caller_owned_placeholders=True,
        )
        attention = PreparedPagedAttention(
            q, k_cache, v_cache, page_table, lengths, cu, out_ex,
            sink=sink, mode=mode, window=window, width=width,
            k_scales=k_scales, v_scales=v_scales,
            session=session, workspace=arena, name="attend",
            caller_owned_placeholders=True, **rel_kwargs,
        )
        session.tune()
        writer()
        actual = attention()
        torch.cuda.synchronize()

        k_deq = _dequantize_nvfp4_4o6k(k_cache, k_scales).view(batch, pages_per_req * NVFP4_PAGE_TOKENS, hkv, dim)
        v_deq = _dequantize_nvfp4_4o6k(v_cache, v_scales).view(batch, pages_per_req * NVFP4_PAGE_TOKENS, hkv, dim)
        for b in range(batch):
            qs = q[b * q_len : (b + 1) * q_len]
            s_b = sink[b * q_len : (b + 1) * q_len] if sink_layout == "row" else sink
            rb_b = rel_dense[b * q_len : (b + 1) * q_len] if use_rel_bias else None
            ref = _sdpa_reference(
                qs, k_deq[b, : start + q_len], v_deq[b, : start + q_len],
                start=start, window=window, sink=s_b, rel_bias=rb_b,
            )
            obs = actual[b * q_len : (b + 1) * q_len].float()
            rel_err = (obs - ref).norm() / ref.norm().clamp_min(1e-6)
            cos = torch.nn.functional.cosine_similarity(obs.flatten(), ref.flatten(), dim=0)
            if mode == "prefill":
                assert cos.item() > 0.999, f"feature test cos={cos.item():.6f}"
                assert rel_err.item() < 0.04, f"feature test rel_err={rel_err.item():.4f}"
            else:
                assert cos.item() > 0.9998, f"feature test cos={cos.item():.6f}"
                assert rel_err.item() < 0.005, f"feature test rel_err={rel_err.item():.4f}"


@torch.no_grad()
def test_nvfp4_state_transfer_snapshots_and_restores_all_four_planes():
    from ignition.components.sampling import DeviceRequestState

    _require_sm120_sm121()
    device = torch.device("cuda", 0)
    endpoint = 150
    specs = [
        *nvfp4_kv_page_specs("layer0", page_tokens=NVFP4_PAGE_TOKENS, kv_heads=2, head_dim=NVFP4_HEAD_DIM),
        *nvfp4_kv_page_specs("layer1", page_tokens=NVFP4_PAGE_TOKENS, kv_heads=2, head_dim=NVFP4_HEAD_DIM),
    ]
    layout = StateLayout.from_specs([
        *[(name, shape, torch.uint8) for name, shape in specs],
        ("consumed_tokens", (1,), torch.int64),
    ])
    pool = PagedStateStorage.allocate(layout, specs, slots=8, pages=5, device=device)
    commands = StateCommands.allocate(device, capacity=4)
    tables = torch.full((4, 2), 3, dtype=torch.int32, device=device)
    tables[1].fill_(2)
    tables[2].fill_(1)
    consumed = pool.region("consumed_tokens")
    requests = DeviceRequestState.allocate(device, vocab_size=128, capacity=4, consumed_tokens=consumed[1:5, 0])
    rows = torch.arange(1, 5, device=device)[:, None].expand(4, 8).contiguous()
    transfer = PreparedStateTransfer(
        pool, commands, tables, pages=pool.partial_pages(), page_tokens=NVFP4_PAGE_TOKENS,
        state_rows=rows, requests=requests,
    )
    transfer.prepare()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        transfer.validate()
        transfer.apply()

    def replay(ops):
        commands.num_ops.fill_(len(ops))
        for idx, (src, dst, slot) in enumerate(ops):
            commands.source_slots[idx] = src
            commands.destination_slots[idx] = dst
            commands.operation[idx] = 0
            commands.expected_consumed[idx] = endpoint
            commands.request_slots[idx] = slot
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        assert not commands.errors.count_nonzero()

    pool.backing[1].random_(0, 256)
    consumed[1] = endpoint
    for cache in pool.pages.values():
        cache.random_(0, 256)
    tails = {name: cache[3].clone() for name, cache in pool.partial_pages()}
    assert len(tails) == 8  # 2 layers x 4 NVFP4 planes

    expected = pool.backing[1].clone()
    for name, value in tails.items():
        region = pool.layout.region(name)
        expected[region.offset : region.offset + region.nbytes].copy_(value)

    replay([(1, 5, 0)])
    assert torch.equal(pool.backing[5], expected)

    pool.backing[1].fill_(255)
    for cache in pool.pages.values():
        cache.zero_()
    replay([(5, 2, 1), (5, 3, 2)])
    for row in (2, 3, 5):
        assert torch.equal(pool.backing[row], expected)
    for name, cache in pool.partial_pages():
        assert torch.equal(cache[1], tails[name]), f"plane {name} mismatch on slot 2 restore"
        assert torch.equal(cache[2], tails[name]), f"plane {name} mismatch on slot 1 restore"
        assert not cache[3:].count_nonzero()
    graph.reset()


@torch.no_grad()
def test_nvfp4_prefill_split_kv_cached_prefix_graph_replay():
    _require_sm120_sm121()
    device = torch.device("cuda", 0)
    torch.manual_seed(9180)
    hq, hkv, dim = 16, 2, NVFP4_HEAD_DIM
    batch = 2
    max_q_per_req = 256
    total_q = batch * max_q_per_req
    prefix_len = 4096
    max_seq = prefix_len + max_q_per_req
    pages_per_req = (max_seq + NVFP4_PAGE_TOKENS - 1) // NVFP4_PAGE_TOKENS
    total_pages = batch * pages_per_req

    k_cache = torch.zeros((total_pages, NVFP4_PAGE_TOKENS, hkv, dim // 2), dtype=torch.uint8, device=device)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros((total_pages, NVFP4_PAGE_TOKENS, hkv, dim // NVFP4_BLOCK_SIZE), dtype=torch.uint8, device=device)
    v_scales = torch.zeros_like(k_scales)

    full_k = torch.randn((batch * max_seq, hkv, dim), dtype=torch.bfloat16, device=device) * 0.35
    full_v = torch.randn((batch * max_seq, hkv, dim), dtype=torch.bfloat16, device=device) * 0.35
    write_slots = torch.cat([
        torch.arange(
            b * pages_per_req * NVFP4_PAGE_TOKENS,
            b * pages_per_req * NVFP4_PAGE_TOKENS + max_seq,
            dtype=torch.int64,
            device=device,
        )
        for b in range(batch)
    ])

    q = torch.randn((total_q, hq, dim), dtype=torch.bfloat16, device=device) * 0.25
    out_ex = torch.empty_like(q)
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(batch, pages_per_req)
    lengths = torch.full((batch,), max_seq, dtype=torch.int32, device=device)
    cu = torch.tensor([0, max_q_per_req, total_q], dtype=torch.int32, device=device)
    sink = torch.randn((total_q, hq), dtype=torch.float32, device=device) * 0.4
    sink[:, 0] = float("inf")
    rel_factors = torch.randn((total_q, hq, 16), dtype=torch.bfloat16, device=device) * 0.2
    rel_proj = torch.randn((1024, 16), dtype=torch.bfloat16, device=device) * 0.2
    rel_dense = (rel_factors.float() @ rel_proj.float().T).bfloat16().contiguous()

    with RecordedPreparationSession(
        device=device,
        checkpoint="nvfp4-prefill-split-kv-cached",
        workload_schema="nvfp4-prefill-split-kv",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)
        writer = PreparedPagedKVWriter(
            full_k, full_v, k_cache, v_cache, write_slots,
            k_scales=k_scales, v_scales=v_scales,
            session=session, name="write", caller_owned_placeholders=True,
        )
        attention = PreparedPagedAttention(
            q, k_cache, v_cache, page_table, lengths, cu, out_ex,
            sink=sink, mode="prefill", width=max_q_per_req,
            k_scales=k_scales, v_scales=v_scales,
            relative_bias_factors=rel_factors,
            relative_bias_projection=rel_proj,
            session=session, workspace=arena, name="attend",
            caller_owned_placeholders=True,
        )
        from b12x.preparation.types import require_prepared

        session.tune()
        assert require_prepared(attention.plan, "attention.paged_nvfp4").config.split_kv is True
        writer()
        torch.cuda.synchronize()
        k_deq = _dequantize_nvfp4_4o6k(k_cache, k_scales).view(batch, pages_per_req * NVFP4_PAGE_TOKENS, hkv, dim)
        v_deq = _dequantize_nvfp4_4o6k(v_cache, v_scales).view(batch, pages_per_req * NVFP4_PAGE_TOKENS, hkv, dim)

        def step():
            arena.tensor.fill_(0x7F)
            return attention()

        compiled = compile_forward(step)
        compiled()
        session.freeze()

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            actual = compiled()

        turns = [
            ([29, 0], [prefix_len + 29, 0]),
            ([128, 64], [prefix_len + 128, prefix_len - 193 + 64]),
            ([0, 0], [0, 0]),
            ([200, 33], [prefix_len + 200, 640 + 33]),
        ]
        for counts, seq_lens in turns:
            cu_vals = [0, counts[0], counts[0] + counts[1]]
            cu.copy_(torch.tensor(cu_vals, dtype=torch.int32, device=device))
            lengths.copy_(torch.tensor(seq_lens, dtype=torch.int32, device=device))
            actual.fill_(float("nan"))
            torch.cuda.synchronize()
            allocs = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocs
            if cu_vals[-1] == 0:
                assert torch.isnan(actual).all()
                continue
            assert torch.isnan(actual[cu_vals[-1] :]).all()
            offset = 0
            for b, (c, sl) in enumerate(zip(counts, seq_lens, strict=True)):
                if c == 0:
                    continue
                ref = _sdpa_reference(
                    q[offset : offset + c],
                    k_deq[b, :sl],
                    v_deq[b, :sl],
                    start=sl - c,
                    sink=sink[offset : offset + c],
                    rel_bias=rel_dense[offset : offset + c],
                )
                obs = actual[offset : offset + c].float()
                assert torch.isfinite(obs).all()
                assert torch.equal(obs[:, 0], torch.zeros_like(obs[:, 0]))
                rel_err = (obs - ref).norm() / ref.norm().clamp_min(1e-6)
                cos = torch.nn.functional.cosine_similarity(obs.flatten(), ref.flatten(), dim=0)
                assert cos.item() > 0.999, f"counts={counts} req={b} cos={cos.item():.6f}"
                assert rel_err.item() < 0.04, f"counts={counts} req={b} rel_err={rel_err.item():.4f}"
                offset += c
        graph.reset()
