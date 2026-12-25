# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA PTX, parity, contract, compile, and zero-alloc CUDAGraph tests for ergo_qk_norm_rope."""

from __future__ import annotations

import os

import pytest
import torch
import triton

from hyperflare_recipes.components import ergo_qk_norm_rope as eq

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    f32 = x.float()
    return (f32 * torch.rsqrt(f32.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _ref_interleaved_rope(values: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    f32 = values.float()
    even, odd = f32[..., 0::2], f32[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2).to(values.dtype)


def _ref_neox_rope(values: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    angles = positions.clamp_min(0).to(torch.float64)[:, None] * inv_freq.to(torch.float64)[None, :]
    cos = torch.cos(angles).float()[:, None, :]
    sin = torch.sin(angles).float()[:, None, :]
    f32 = values.float()
    left, right = f32.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1).to(values.dtype)


def test_ergo_qk_norm_rope_scatter_evict_first_ptx_parity_and_cudagraph():
    device = torch.device("cuda", 0)
    torch.manual_seed(672)
    tokens, q_heads, kv_heads, head_dim, page_size = 64, 32, 4, 128, 64
    num_pages = 2
    qkv = torch.randn((tokens, (q_heads + 2 * kv_heads) * head_dim), dtype=torch.bfloat16, device=device)
    qw = torch.randn((head_dim,), dtype=torch.float32, device=device)
    kw = torch.randn((head_dim,), dtype=torch.float32, device=device)
    positions = torch.arange(tokens, dtype=torch.int64, device=device)
    cos_sin = eq.precompute_ergo_cos_sin(256, head_dim, device=device)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    slots[-1] = -1

    q_out = torch.full((tokens, q_heads, head_dim), float("nan"), dtype=torch.bfloat16, device=device)
    k_cache = torch.full((num_pages, page_size, kv_heads, head_dim), float("nan"), dtype=torch.bfloat16, device=device)
    v_cache = torch.full_like(k_cache, float("nan"))

    block_t = 16 if tokens >= 64 else 4
    grid = (triton.cdiv(tokens, block_t), q_heads + 2 * kv_heads)
    compiled = eq._ergo_qk_norm_rope_scatter_kernel[grid](
        qkv, qkv.stride(0), positions, qw, kw, cos_sin, cos_sin.stride(0), cos_sin.shape[0],
        q_out, q_out.stride(0),
        k_cache, k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache, v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        slots, num_pages * page_size, tokens,
        eps=1e-6, NUM_Q_HEADS=q_heads, NUM_KV_HEADS=kv_heads, HEAD_DIM=head_dim,
        APPLY_ROPE=True, USE_INV_FREQ=False, CACHE_PAGE_SIZE=page_size, BLOCK_T=block_t,
        num_warps=4, enable_fp_fusion=False,
    )
    torch.cuda.synchronize(device)
    assert compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in compiled.asm["ptx"].splitlines())

    q_ref, k_ref, v_ref = eq.ergo_qk_norm_rope(
        qkv, q_weight=qw, k_weight=kw, num_q_heads=q_heads, num_kv_heads=kv_heads,
        eps=1e-6, positions=positions, cos_sin_cache=cos_sin,
    )
    assert torch.equal(q_out, q_ref)
    assert torch.equal(k_cache[0, : tokens - 1], k_ref[: tokens - 1])
    assert torch.equal(v_cache[0, : tokens - 1], v_ref[: tokens - 1])
    assert torch.isnan(k_cache[0, tokens - 1]).all() and torch.isnan(v_cache[0, tokens - 1]).all()

    expected_q, expected_k, expected_v = q_out.clone(), k_cache[0, : tokens - 1].clone(), v_cache[0, : tokens - 1].clone()
    q_out.fill_(float("nan"))
    k_cache.fill_(float("nan"))
    v_cache.fill_(float("nan"))

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            eq.ergo_qk_norm_rope(
                qkv, q_weight=qw, k_weight=kw, num_q_heads=q_heads, num_kv_heads=kv_heads,
                eps=1e-6, positions=positions, cos_sin_cache=cos_sin,
                q_out=q_out, k_cache=k_cache, v_cache=v_cache, cache_slots=slots,
            )
        q_out.fill_(float("nan"))
        k_cache.fill_(float("nan"))
        v_cache.fill_(float("nan"))
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before
        assert torch.equal(q_out, expected_q)
        assert torch.equal(k_cache[0, : tokens - 1], expected_k)
        assert torch.equal(v_cache[0, : tokens - 1], expected_v)
    finally:
        graph.reset()


def test_ergo_qk_norm_rope_table_bounds_1m_context_and_disjoint_caches():
    device = torch.device("cuda", 0)
    torch.manual_seed(734)
    hq, hkv, d, eps = 8, 2, 128, 1e-6
    max_pos = 32
    cos_sin = eq.precompute_ergo_cos_sin(max_pos, d, device=device)

    # 1) Table-mode RoPE upper & lower bounds: -5, 0, max_pos - 1, max_pos, INT64_MAX
    positions = torch.tensor([-5, 0, max_pos - 1, max_pos, (1 << 63) - 1], dtype=torch.int64, device=device)
    tokens = positions.numel()
    qkv = torch.randn((tokens, (hq + 2 * hkv) * d), dtype=torch.bfloat16, device=device)
    qw = torch.randn((d,), dtype=torch.float32, device=device)
    kw = torch.randn((d,), dtype=torch.float32, device=device)
    q_tab, k_tab, v_tab = eq.ergo_qk_norm_rope(
        qkv, q_weight=qw, k_weight=kw, num_q_heads=hq, num_kv_heads=hkv,
        eps=eps, positions=positions, cos_sin_cache=cos_sin,
    )
    q_raw, k_raw, v_raw = qkv.view(tokens, hq + 2 * hkv, d).split((hq, hkv, hkv), dim=1)
    assert torch.equal(v_tab, v_raw)
    in_bounds = (positions >= 0) & (positions < max_pos)
    safe_pos = torch.where(in_bounds, positions, torch.zeros_like(positions))
    cos = torch.where(in_bounds[:, None], cos_sin[safe_pos, : d // 2], torch.ones((tokens, d // 2), device=device))[:, None, :]
    sin = torch.where(in_bounds[:, None], cos_sin[safe_pos, d // 2 :], torch.zeros((tokens, d // 2), device=device))[:, None, :]
    torch.testing.assert_close(q_tab, _ref_interleaved_rope(_ref_rms_norm(q_raw, qw, eps), cos, sin), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k_tab, _ref_interleaved_rope(_ref_rms_norm(k_raw, kw, eps), cos, sin), rtol=1e-2, atol=1e-2)

    # 2) 1M-context inv_freq parity
    pos_1m = torch.tensor([0, 127, 65_536, 524_288, 1_000_000, 1_048_575], dtype=torch.int64, device=device)
    inv_freq = eq.precompute_ergo_inv_freq(d, device=device)
    qkv_1m = torch.randn((pos_1m.numel(), (hq + 2 * hkv) * d), dtype=torch.bfloat16, device=device)
    q_1m, k_1m, v_1m = eq.ergo_qk_norm_rope(
        qkv_1m, q_weight=qw, k_weight=kw, num_q_heads=hq, num_kv_heads=hkv,
        eps=1e-12, positions=pos_1m, cos_sin_cache=inv_freq,
    )
    angles_1m = pos_1m.double()[:, None] * inv_freq[None, :]
    cos_1m = torch.cos(angles_1m).float()[:, None, :]
    sin_1m = torch.sin(angles_1m).float()[:, None, :]
    q1_raw, k1_raw, v1_raw = qkv_1m.view(pos_1m.numel(), hq + 2 * hkv, d).split((hq, hkv, hkv), dim=1)
    torch.testing.assert_close(q_1m, _ref_interleaved_rope(_ref_rms_norm(q1_raw, qw, 1e-12), cos_1m, sin_1m), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k_1m, _ref_interleaved_rope(_ref_rms_norm(k1_raw, kw, 1e-12), cos_1m, sin_1m), rtol=2e-2, atol=2e-2)
    assert torch.equal(v_1m, v1_raw)

    # 3) Interleaved FP8 K/V in shared reserved_backing + partial k_out only + disjoint 2-outer-dim BF16 caches
    window, slots_n = 16, 4
    region_bytes = window * hkv * d
    backing = torch.zeros((slots_n, 3 * region_bytes), dtype=torch.uint8, device=device)
    k_cache = backing[:, 0:region_bytes].view(torch.float8_e4m3fn).view(slots_n, window, hkv, d)
    v_cache = backing[:, region_bytes : 2 * region_bytes].view(torch.float8_e4m3fn).view(slots_n, window, hkv, d)
    cache_slots = torch.tensor([0, 1, -1, 16, 9999], dtype=torch.int64, device=device)
    q_out = torch.empty((tokens, hq, d), dtype=torch.bfloat16, device=device)
    k_out = torch.empty((tokens, hkv, d), dtype=torch.bfloat16, device=device)
    q_got, k_got, v_got = eq.ergo_qk_norm_rope(
        qkv, q_weight=qw, k_weight=kw, num_q_heads=hq, num_kv_heads=hkv,
        eps=eps, positions=positions, cos_sin_cache=cos_sin,
        q_out=q_out, k_out=k_out, v_out=None,
        k_cache=k_cache, v_cache=v_cache, cache_slots=cache_slots,
    )
    assert q_got is q_out and k_got is k_out and v_got is None
    assert torch.equal(q_out, q_tab) and torch.equal(k_out, k_tab)
    assert torch.equal(k_cache[0, 0], k_tab[0].float().to(torch.float8_e4m3fn))
    assert torch.equal(v_cache[1, 0], v_tab[3].float().to(torch.float8_e4m3fn))

    # 2-outer-dim disjoint caches: shape (2, 2, 1, 128) strides (640, 256, 128, 1) offsets 0 vs 128
    buf_2d = torch.zeros((4096,), dtype=torch.bfloat16, device=device)
    k_2d = buf_2d.as_strided((2, 2, 1, d), (640, 256, d, 1), storage_offset=0)
    v_2d = buf_2d.as_strided((2, 2, 1, d), (640, 256, d, 1), storage_offset=d)
    qkv_1h = torch.randn((2, (hq + 2) * d), dtype=torch.bfloat16, device=device)
    q_2d, _, _ = eq.ergo_qk_norm_rope(
        qkv_1h, q_weight=qw, k_weight=kw, num_q_heads=hq, num_kv_heads=1,
        eps=eps, k_cache=k_2d, v_cache=v_2d,
        cache_slots=torch.tensor([0, 3], dtype=torch.int64, device=device),
    )
    assert q_2d.shape == (2, hq, d)


def test_dspark_cuda_parity_singleton_page_and_inductor_guards():
    device = torch.device("cuda", 0)
    torch.manual_seed(735)
    tokens, hidden, hq, hkv, d = 11, 512, 8, 2, 128
    eps = 1e-6

    # 1) dspark_rms_norm on padded-row input
    x = torch.randn((tokens, hidden + 64), dtype=torch.bfloat16, device=device)[:, :hidden]
    w_bf16 = torch.randn((hidden,), dtype=torch.bfloat16, device=device)
    got_rms = eq.dspark_rms_norm(x, w_bf16, eps)
    assert got_rms.is_contiguous()
    torch.testing.assert_close(got_rms, _ref_rms_norm(x, w_bf16, eps), rtol=1e-2, atol=1e-2)

    # 2) dspark_qk_norm_neox_rope with BF16 weights
    qkv = torch.randn((tokens, (hq + 2 * hkv) * d), dtype=torch.bfloat16, device=device)
    qw = torch.randn((d,), dtype=torch.bfloat16, device=device)
    kw = torch.randn((d,), dtype=torch.bfloat16, device=device)
    inv_freq = eq.precompute_ergo_inv_freq(d, device=device)
    positions = torch.tensor([-2, 0, 5, 100, 1024, 65536, 131072, 262144, 524288, 999999, 1048575], dtype=torch.int64, device=device)
    dq, dk, dv = eq.dspark_qk_norm_neox_rope(
        qkv, q_weight=qw, k_weight=kw, inv_freq=inv_freq, positions=positions,
        num_q_heads=hq, num_kv_heads=hkv, eps=eps,
    )
    q_raw, k_raw, v_raw = qkv.view(tokens, hq + 2 * hkv, d).split((hq, hkv, hkv), dim=1)
    torch.testing.assert_close(dq, _ref_neox_rope(_ref_rms_norm(q_raw, qw, eps), positions, inv_freq), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dk, _ref_neox_rope(_ref_rms_norm(k_raw, kw, eps), positions, inv_freq), rtol=1e-2, atol=1e-2)
    assert torch.equal(dv, v_raw)

    # 3) dspark_context_kv_norm_rope_write_5l with singleton page_size=1 and padded slot stride=320
    width = hkv * d
    kv = torch.randn((tokens, 5 * 2 * width), dtype=torch.bfloat16, device=device)
    key_norms = torch.randn((5, d), dtype=torch.bfloat16, device=device)
    slots = torch.tensor([0, 1, -1, 8, 9, 15, 16, 99, 3, 4, 5], dtype=torch.int64, device=device)
    k_bufs = [torch.full((16 * 320,), float("nan"), dtype=torch.bfloat16, device=device) for _ in range(5)]
    v_bufs = [torch.full((16 * 320,), float("nan"), dtype=torch.bfloat16, device=device) for _ in range(5)]
    k_caches = tuple(b.as_strided((16, 1, hkv, d), (320, 256, d, 1)) for b in k_bufs)
    v_caches = tuple(b.as_strided((16, 1, hkv, d), (320, 256, d, 1)) for b in v_bufs)
    eq.dspark_context_kv_norm_rope_write_5l(
        kv, key_norms=key_norms, inv_freq=inv_freq, positions=positions, slots=slots,
        k_caches=k_caches, v_caches=v_caches, num_kv_heads=hkv, head_dim=d, eps=eps,
    )
    chunks = kv.view(tokens, 5, 2 * width)
    for layer in range(5):
        exp_k = _ref_neox_rope(_ref_rms_norm(chunks[:, layer, :width].view(tokens, hkv, d), key_norms[layer], eps), positions, inv_freq)
        raw_v = chunks[:, layer, width:].view(tokens, hkv, d)
        for tok_i, s in enumerate(slots.tolist()):
            if 0 <= s < 16:
                torch.testing.assert_close(k_caches[layer][s, 0], exp_k[tok_i], rtol=1e-2, atol=1e-2)
                assert torch.equal(v_caches[layer][s, 0], raw_v[tok_i])
        assert torch.isnan(k_caches[layer][2, 0]).all() and torch.isnan(v_caches[layer][2, 0]).all()

    # 4) Inductor fullgraph parity for lazy-negated padded 2D and 3D kv inputs (recomputed strides after resolve_neg)
    def _compiled_5l(kv_in, kn, inv, pos, sl, k0, k1, k2, k3, k4, v0, v1, v2, v3, v4):
        eq.dspark_context_kv_norm_rope_write_5l(
            torch._neg_view(kv_in), key_norms=kn, inv_freq=inv, positions=pos, slots=sl,
            k_caches=(k0, k1, k2, k3, k4), v_caches=(v0, v1, v2, v3, v4),
            num_kv_heads=hkv, head_dim=d, eps=eps,
        )
        return k0

    compiled_5l = torch.compile(_compiled_5l, backend="inductor", fullgraph=True)
    # Padded 2D kv
    kv_pad2d = torch.randn((tokens, 5 * 2 * width + 64), dtype=torch.bfloat16, device=device)[:, : 5 * 2 * width]
    k_c2 = tuple(torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device) for _ in range(5))
    v_c2 = tuple(torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device) for _ in range(5))
    compiled_5l(kv_pad2d, key_norms, inv_freq, positions, slots, *k_c2, *v_c2)
    k_ref2 = tuple(torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device) for _ in range(5))
    v_ref2 = tuple(torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device) for _ in range(5))
    eq.dspark_context_kv_norm_rope_write_5l(
        (-kv_pad2d).contiguous(), key_norms=key_norms, inv_freq=inv_freq, positions=positions, slots=slots,
        k_caches=k_ref2, v_caches=v_ref2, num_kv_heads=hkv, head_dim=d, eps=eps,
    )
    for layer in range(5):
        assert torch.equal(k_c2[layer], k_ref2[layer])
        assert torch.equal(v_c2[layer], v_ref2[layer])

    # Padded 3D kv
    kv_pad3d = torch.randn((tokens, 6, 2 * width + 32), dtype=torch.bfloat16, device=device)[:, :5, : 2 * width]
    k_c3 = tuple(torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device) for _ in range(5))
    v_c3 = tuple(torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device) for _ in range(5))
    compiled_5l(kv_pad3d, key_norms, inv_freq, positions, slots, *k_c3, *v_c3)
    k_ref3 = tuple(torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device) for _ in range(5))
    v_ref3 = tuple(torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device) for _ in range(5))
    eq.dspark_context_kv_norm_rope_write_5l(
        (-kv_pad3d).contiguous(), key_norms=key_norms, inv_freq=inv_freq, positions=positions, slots=slots,
        k_caches=k_ref3, v_caches=v_ref3, num_kv_heads=hkv, head_dim=d, eps=eps,
    )
    for layer in range(5):
        assert torch.equal(k_c3[layer], k_ref3[layer])
        assert torch.equal(v_c3[layer], v_ref3[layer])

    # 5) Inductor fullgraph runtime storage guard rejects broadcast q_out, overlapping Q/K outs, and aliased K/V caches
    qw32 = qw.float()
    kw32 = kw.float()
    compiled_ergo_outs = torch.compile(
        lambda a, b, c, qo, ko, vo: eq.ergo_qk_norm_rope(
            a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv, eps=eps,
            q_out=qo, k_out=ko, v_out=vo,
        ),
        backend="inductor",
        fullgraph=True,
    )
    qo_ok = torch.empty((tokens, hq, d), dtype=torch.bfloat16, device=device)
    ko_ok = torch.empty((tokens, hkv, d), dtype=torch.bfloat16, device=device)
    vo_ok = torch.empty((tokens, hkv, d), dtype=torch.bfloat16, device=device)
    cq, ck, cv = compiled_ergo_outs(qkv, qw32, kw32, qo_ok, ko_ok, vo_ok)
    eq_q, eq_k, eq_v = eq.ergo_qk_norm_rope(qkv, q_weight=qw32, k_weight=kw32, num_q_heads=hq, num_kv_heads=hkv, eps=eps)
    assert torch.equal(cq, eq_q) and torch.equal(ck, eq_k) and torch.equal(cv, eq_v)

    # Broadcast q_out rejected under compiled fullgraph (Dynamo wraps compile-time ValueError)
    with pytest.raises((ValueError, torch._dynamo.exc.Unsupported)) as exc_info:
        compiled_ergo_outs(
            qkv, qw32, kw32,
            torch.empty((1, hq, d), dtype=torch.bfloat16, device=device).expand(tokens, hq, d),
            ko_ok, vo_ok,
        )
    assert "row self-overlap" in str(exc_info.value) or "broadcast" in str(exc_info.value)

    # Secondary lazy-negated output k_out rejected under compiled fullgraph (mutates_args=("outputs",))
    with pytest.raises((ValueError, RuntimeError, torch._dynamo.exc.TorchRuntimeError)):
        compiled_ergo_outs(qkv, qw32, kw32, qo_ok, torch._neg_view(ko_ok), vo_ok)

    # Overlapping q_out and k_out (matching contiguous strides -> hits compiled graph directly)
    # rejected at runtime by flare::ergo_qk_norm_rope_guard_storage
    ko_alias = qo_ok.view(-1)[: tokens * hkv * d].view(tokens, hkv, d)
    with pytest.raises(ValueError, match="overlap"):
        compiled_ergo_outs(qkv, qw32, kw32, qo_ok, ko_alias, vo_ok)

    # Compiled fullgraph dspark_rms_norm parity on Inductor
    compiled_rms = torch.compile(
        lambda a, b: eq.dspark_rms_norm(a, b, eps),
        backend="inductor",
        fullgraph=True,
    )
    assert torch.equal(compiled_rms(x, w_bf16), got_rms)

    # Aliased k_cache and v_cache rejected under compiled fullgraph
    compiled_ergo_scatter = torch.compile(
        lambda a, b, c, kc, vc, sl: eq.ergo_qk_norm_rope(
            a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv, eps=eps,
            k_cache=kc, v_cache=vc, cache_slots=sl,
        ),
        backend="inductor",
        fullgraph=True,
    )
    kc_ok = torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device)
    vc_ok = torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device)
    compiled_ergo_scatter(qkv, qw32, kw32, kc_ok, vc_ok, slots)
    with pytest.raises(ValueError, match="overlap"):
        compiled_ergo_scatter(qkv, qw32, kw32, kc_ok, kc_ok, slots)

    # 6) Compiled fullgraph static-shape decode (num_tokens=1) captures BLOCK_T=1 directly in the
    #    compiled FX graph (and dynamic=True across t=3,5 compiles once with BLOCK_T=16 without recompile)
    def _extract_triton_block_t(gm) -> list[int]:
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

        bts: list[int] = []
        for n in gm.graph.nodes:
            if n.target is torch.ops.higher_order.triton_kernel_wrapper_mutation:
                kw = n.kwargs.get("kwargs", {})
                if "BLOCK_T" in kw:
                    bts.append(int(kw["BLOCK_T"]))
                elif "constant_args_idx" in n.kwargs:
                    const_kw = kernel_side_table.get_constant_args(n.kwargs["constant_args_idx"])
                    if "BLOCK_T" in const_kw:
                        bts.append(int(const_kw["BLOCK_T"]))
        return bts

    static_bts: list[int] = []
    dyn_bts: list[int] = []
    dyn_compiles = 0

    def _inspect_and_inductor(store: list[int], count_compiles: bool = False):
        def _backend(gm, example_inputs):
            nonlocal dyn_compiles
            if count_compiles:
                dyn_compiles += 1
            store.extend(_extract_triton_block_t(gm))
            return torch._inductor.compile(gm, example_inputs)

        return _backend

    try:
        torch._dynamo.reset()
        compiled_dec1 = torch.compile(
            lambda a, b, c, p, f: eq.ergo_qk_norm_rope(
                a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv,
                eps=eps, positions=p, cos_sin_cache=f,
            ),
            backend=_inspect_and_inductor(static_bts),
            fullgraph=True,
            dynamic=False,
        )
        qkv_1 = qkv[:1].contiguous()
        pos_1 = positions[:1].contiguous()
        dq1, dk1, dv1 = compiled_dec1(qkv_1, qw32, kw32, pos_1, inv_freq)
        assert static_bts == [1]
        eq1, ek1, ev1 = eq.ergo_qk_norm_rope(
            qkv_1, q_weight=qw32, k_weight=kw32, num_q_heads=hq, num_kv_heads=hkv,
            eps=eps, positions=pos_1, cos_sin_cache=inv_freq,
        )
        assert torch.equal(dq1, eq1) and torch.equal(dk1, ek1) and torch.equal(dv1, ev1)

        torch._dynamo.reset()
        compiled_dyn = torch.compile(
            lambda a, b, c, p, f: eq.ergo_qk_norm_rope(
                a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv,
                eps=eps, positions=p, cos_sin_cache=f,
            ),
            backend=_inspect_and_inductor(dyn_bts, count_compiles=True),
            fullgraph=True,
            dynamic=True,
        )
        qkv_3, pos_3 = qkv[:3].contiguous(), positions[:3].contiguous()
        qkv_5, pos_5 = qkv[:5].contiguous(), positions[:5].contiguous()
        dq3, dk3, dv3 = compiled_dyn(qkv_3, qw32, kw32, pos_3, inv_freq)
        compiles_after_first = dyn_compiles
        assert compiles_after_first >= 1 and dyn_bts and all(bt == 16 for bt in dyn_bts)
        with torch._dynamo.config.patch(error_on_recompile=True):
            dq5, dk5, dv5 = compiled_dyn(qkv_5, qw32, kw32, pos_5, inv_freq)
        assert dyn_compiles == compiles_after_first and all(bt == 16 for bt in dyn_bts)
        eq3, ek3, ev3 = eq.ergo_qk_norm_rope(
            qkv_3, q_weight=qw32, k_weight=kw32, num_q_heads=hq, num_kv_heads=hkv,
            eps=eps, positions=pos_3, cos_sin_cache=inv_freq,
        )
        eq5, ek5, ev5 = eq.ergo_qk_norm_rope(
            qkv_5, q_weight=qw32, k_weight=kw32, num_q_heads=hq, num_kv_heads=hkv,
            eps=eps, positions=pos_5, cos_sin_cache=inv_freq,
        )
        assert torch.equal(dq3, eq3) and torch.equal(dk3, ek3) and torch.equal(dv3, ev3)
        assert torch.equal(dq5, eq5) and torch.equal(dk5, ek5) and torch.equal(dv5, ev5)
    finally:
        torch._dynamo.reset()

    # 7) Compiled fullgraph partial scatter_kv (k_out-only and v_out-only) preserves exact parity
    #    without aliasing q_out or mutating read-only qkv
    qkv_snap = qkv.clone()
    compiled_scatter_k_only = torch.compile(
        lambda a, b, c, p, f, qo, ko, kc, vc, sl: eq.ergo_qk_norm_rope(
            a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv,
            eps=eps, positions=p, cos_sin_cache=f, q_out=qo, k_out=ko,
            k_cache=kc, v_cache=vc, cache_slots=sl,
        ),
        backend="inductor",
        fullgraph=True,
    )
    compiled_scatter_v_only = torch.compile(
        lambda a, b, c, p, f, qo, vo, kc, vc, sl: eq.ergo_qk_norm_rope(
            a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv,
            eps=eps, positions=p, cos_sin_cache=f, q_out=qo, v_out=vo,
            k_cache=kc, v_cache=vc, cache_slots=sl,
        ),
        backend="inductor",
        fullgraph=True,
    )
    qo_ck = torch.empty((tokens, hq, d), dtype=torch.bfloat16, device=device)
    ko_ck = torch.empty((tokens, hkv, d), dtype=torch.bfloat16, device=device)
    kc_ck = torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device)
    vc_ck = torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device)
    compiled_scatter_k_only(qkv, qw32, kw32, positions, inv_freq, qo_ck, ko_ck, kc_ck, vc_ck, slots)
    assert torch.equal(qkv, qkv_snap)

    qo_rk = torch.empty_like(qo_ck)
    ko_rk = torch.empty_like(ko_ck)
    kc_rk = torch.zeros_like(kc_ck)
    vc_rk = torch.zeros_like(vc_ck)
    eq.ergo_qk_norm_rope(
        qkv, q_weight=qw32, k_weight=kw32, num_q_heads=hq, num_kv_heads=hkv,
        eps=eps, positions=positions, cos_sin_cache=inv_freq, q_out=qo_rk, k_out=ko_rk,
        k_cache=kc_rk, v_cache=vc_rk, cache_slots=slots,
    )
    assert torch.equal(qo_ck, qo_rk) and torch.equal(ko_ck, ko_rk)
    assert torch.equal(kc_ck, kc_rk) and torch.equal(vc_ck, vc_rk)

    qo_cv = torch.empty((tokens, hq, d), dtype=torch.bfloat16, device=device)
    vo_cv = torch.empty((tokens, hkv, d), dtype=torch.bfloat16, device=device)
    kc_cv = torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device)
    vc_cv = torch.zeros((2, 8, hkv, d), dtype=torch.bfloat16, device=device)
    compiled_scatter_v_only(qkv, qw32, kw32, positions, inv_freq, qo_cv, vo_cv, kc_cv, vc_cv, slots)
    assert torch.equal(qkv, qkv_snap)

    qo_rv = torch.empty_like(qo_cv)
    vo_rv = torch.empty_like(vo_cv)
    kc_rv = torch.zeros_like(kc_cv)
    vc_rv = torch.zeros_like(vc_cv)
    eq.ergo_qk_norm_rope(
        qkv, q_weight=qw32, k_weight=kw32, num_q_heads=hq, num_kv_heads=hkv,
        eps=eps, positions=positions, cos_sin_cache=inv_freq, q_out=qo_rv, v_out=vo_rv,
        k_cache=kc_rv, v_cache=vc_rv, cache_slots=slots,
    )
    assert torch.equal(qo_cv, qo_rv) and torch.equal(vo_cv, vo_rv)
    assert torch.equal(kc_cv, kc_rv) and torch.equal(vc_cv, vc_rv)
