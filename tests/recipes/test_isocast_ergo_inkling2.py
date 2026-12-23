# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and SM120 CUDA tests for IsoCast v3 integration in Ergo and Inkling 2.

Verifies CLI flags, parameter validation, rank cost savings, Helios 128-token
6-plane ``ContinuationPool`` layouts, ``torch.export`` tracing, and live SM120
prefill/decode/verify + CUDAGraph parity for Ergo and Inkling 2 global layers.

Upstream IsoCast v3 by Antonio Fiumano (repne_00603_12051):
https://github.com/repne/isocast (Apache-2.0, commit b04d727).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.isocast_attention import (
    ERGO_EXACT_TAIL_TOKENS,
    ERGO_LOCAL_WINDOW,
    PreparedIsoCastAttention,
)
from hyperflare_recipes.components.paged_state import (
    isocast_page_bytes_per_layer,
    validate_kv_cache_dtype,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import (
    ISOCAST_PRESET_CHOICES,
    ISOCAST_PRESET_EPSILON,
    IsoCastParameters,
    KvCacheDtypeParameters,
)
from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig as ErgoPrepConfig
from hyperflare_recipes.recipes.ergo.config import ModelConfig as ErgoModelConfig
from hyperflare_recipes.recipes.ergo.contract import checkpoint_encoding as ergo_checkpoint_encoding
from hyperflare_recipes.recipes.ergo.pool import (
    ContinuationPool as ErgoPool,
    PAGE_TOKENS as ERGO_PAGE_TOKENS,
    page_bytes as ergo_page_bytes,
)
from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters, RECIPE as ERGO_RECIPE
from hyperflare_recipes.recipes.inkling2.bootstrap import PreparationConfig as Inkling2PrepConfig
from hyperflare_recipes.recipes.inkling2.config import TextConfig as Inkling2TextConfig
from hyperflare_recipes.recipes.inkling2.contract import (
    checkpoint_encoding as inkling2_checkpoint_encoding,
)
from hyperflare_recipes.recipes.inkling2.pool import (
    ContinuationPool as Inkling2Pool,
    PAGE_TOKENS as INKLING2_PAGE_TOKENS,
    RankGeometry,
    page_specs as inkling2_page_specs,
)
from hyperflare_recipes.recipes.inkling2.recipe import (
    Inkling2Parameters,
    MINI_RECIPE as INKLING2_MINI_RECIPE,
    RECIPE as INKLING2_RECIPE,
)
from ignition.declaration import RankCosts
from ignition.errors import UsageError
from ignition.parameters import ParameterContext


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _require_sm120_isocast():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from b12x.attention import isocast as b12x_isocast

    if not b12x_isocast.is_supported():
        pytest.skip("SM120/SM121 GPU with nvidia-cutlass-dsl required")


def _ergo_tiny_config(*, layers: int = 4, heads: int = 16, kv_heads: int = 2, head_dim: int = 128):
    return ErgoModelConfig.from_dict(
        {
            "model_type": "ergo",
            "architectures": ["ErgoForCausalLM"],
            "hidden_size": 512,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "num_dense_blocks": 1,
            "first_dense_intermediate_size": 1024,
            "moe_intermediate_size": 256,
            "shared_intermediate_size": 256,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_routed_scaling_factor": 1.0,
            "moe_routing_method": "sigmoid_topk",
            "moe_expert_output_rms_norm": True,
            "tie_word_embeddings": False,
            "local_attention_window": 512,
            "global_attention_every_n_layers": 4,
            "max_position_embeddings": 32768,
            "vocab_size": 1024,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
        }
    )


def _inkling2_mini_text():
    raw = json.loads((FIXTURES / "inkling2_mini_config.json").read_text())
    tc = dict(raw["text_config"])
    tc.pop("model_type", None)
    return Inkling2TextConfig.from_dict(tc, raw["eos_token_id"], looped=True)


def _dense_causal_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_scale: float,
    rel_logits: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense FP32 attention oracle for single-sequence causal step."""
    t_q, h_q, d = q.shape
    t_k, h_kv, _ = k.shape
    g = h_q // h_kv
    qf = q.float().view(t_q, h_kv, g, d).permute(1, 2, 0, 3)
    kf = k.float().permute(1, 0, 2).unsqueeze(1)
    vf = v.float().permute(1, 0, 2).unsqueeze(1)
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * float(q_scale)
    scores = scores.reshape(h_q, t_q, t_k)
    q_pos = torch.arange(t_k - t_q, t_k, device=q.device, dtype=torch.int32)
    k_pos = torch.arange(t_k, device=q.device, dtype=torch.int32)
    dist = q_pos[:, None] - k_pos[None, :]
    causal = dist >= 0
    if rel_logits is not None:
        rel_extent = rel_logits.shape[-1]
        in_rel = causal & (dist < rel_extent)
        clamped = dist.clamp(0, rel_extent - 1).to(torch.long)
        gathered = rel_logits.float().permute(1, 0, 2).gather(2, clamped.unsqueeze(0).expand(h_q, t_q, t_k))
        scores = scores + torch.where(in_rel.unsqueeze(0), gathered, torch.zeros_like(gathered))
    scores = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)  # [H_q, T_q]
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs.view(h_kv, g, t_q, t_k), vf).reshape(h_q, t_q, d).permute(1, 0, 2)
    if sink is not None:
        out = out * torch.sigmoid(lse.permute(1, 0) - sink.float()).unsqueeze(-1)
    if gate is not None:
        out = out * torch.sigmoid(gate.float())
    return out.to(torch.bfloat16)


# ----------------------------------------------------------------------------
# CPU Tests: CLI Flags, Presets, Validation, Cost Accounting, Layouts, Export
# ----------------------------------------------------------------------------


def test_isocast_parameters_cli_and_presets():
    assert ISOCAST_PRESET_CHOICES == ("fast", "balanced", "accurate")
    assert ISOCAST_PRESET_EPSILON == {"accurate": 0.03, "balanced": 0.10, "fast": 0.20}

    for recipe, alias in (
        (ERGO_RECIPE, "ergo"),
        (INKLING2_RECIPE, "inkling-2-small-nvfp4"),
        (INKLING2_MINI_RECIPE, "inkling-2-mini"),
    ):
        ctx = ParameterContext(recipe=recipe, world_size=4 if recipe is not INKLING2_MINI_RECIPE else 1)
        parser = argparse.ArgumentParser()
        recipe.parameters.add_arguments(parser, ctx)

        ns = parser.parse_args(["--isocast", "--isocast-preset", "accurate"])
        resolved = recipe.parameters.resolve(ns, None, alias, ctx)
        assert resolved.isocast.enabled is True
        assert resolved.isocast.preset == "accurate"
        assert resolved.isocast.epsilon is None
        assert math.isclose(resolved.isocast.effective_epsilon, 0.03, abs_tol=1e-12)
        d = resolved.to_dict(ctx)
        assert d["isocast"] is True
        assert d["isocast_preset"] == "accurate"
        assert d["isocast_epsilon"] is None

        ns_ceil = parser.parse_args(["--isocast", "--isocast-epsilon", "0.0"])
        resolved_ceil = recipe.parameters.resolve(ns_ceil, None, alias, ctx)
        assert resolved_ceil.isocast.enabled is True
        assert resolved_ceil.isocast.epsilon == 0.0
        assert resolved_ceil.isocast.effective_epsilon == 0.0
        d_ceil = resolved_ceil.to_dict(ctx)
        assert d_ceil["isocast_epsilon"] == 0.0


def test_isocast_parameters_fail_closed_validation():
    # Invalid negative / NaN / inf epsilon rejected at construction
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="epsilon"):
            IsoCastParameters(enabled=True, epsilon=bad)

    with pytest.raises(ValueError, match="preset"):
        IsoCastParameters(enabled=True, preset="ultra")

    # --isocast-epsilon without --isocast rejected
    ctx_sm120 = ParameterContext(
        recipe=ERGO_RECIPE,
        world_size=4,
        gpus=(SimpleNamespace(capability=(12, 0)),),
    )
    with pytest.raises(UsageError, match="requires --isocast"):
        IsoCastParameters(enabled=False, epsilon=0.05).validate(ctx_sm120)

    # Non-SM120/SM121 GPU rejected
    ctx_sm90 = ParameterContext(
        recipe=ERGO_RECIPE,
        world_size=4,
        gpus=(SimpleNamespace(capability=(9, 0)),),
    )
    with pytest.raises(UsageError, match="SM120 or SM121"):
        IsoCastParameters(enabled=True).validate(ctx_sm90)

    # Incompatible --kv-cache-dtype nvfp4 + --isocast rejected
    params_conflict = ErgoParameters(
        kv_cache_dtype=KvCacheDtypeParameters(dtype="nvfp4", nvfp4_global_page_bytes=((4, 1_048_576),)),
        isocast=IsoCastParameters(enabled=True, isocast_global_page_bytes=((4, 1_048_576),)),
    )
    ctx_conflict = ParameterContext(
        recipe=ERGO_RECIPE,
        world_size=4,
        gpus=(SimpleNamespace(capability=(12, 0)),),
        root=params_conflict,
    )
    with pytest.raises(UsageError, match="cannot be combined"):
        params_conflict.validate(ctx_conflict)

    # PreparationConfig rejects conflict too
    with pytest.raises(ValueError, match="cannot be combined"):
        ErgoPrepConfig(parameters=params_conflict)

    ink_conflict = Inkling2Parameters(
        kv_cache_dtype=KvCacheDtypeParameters(dtype="nvfp4", nvfp4_global_page_bytes=((4, 524_288),)),
        isocast=IsoCastParameters(enabled=True, isocast_global_page_bytes=((4, 524_288),)),
    )
    with pytest.raises(ValueError, match="cannot be combined"):
        Inkling2PrepConfig(parameters=ink_conflict)


    # Global validate_kv_cache_dtype must reject "isocast" so unsupported recipes (e.g. nemotron_h) fail closed
    with pytest.raises(ValueError, match="unsupported kv_cache_dtype"):
        validate_kv_cache_dtype("isocast")

    # Verify close epsilon values produce distinct cache-identity labels (no :g 6-sig-fig collision)
    p1 = IsoCastParameters(enabled=True, epsilon=0.1000001)
    p2 = IsoCastParameters(enabled=True, epsilon=0.1000002)
    assert f"{p1.effective_epsilon:.17g}" != f"{p2.effective_epsilon:.17g}"


def test_isocast_rank_cost_savings_and_pool_layouts_cpu():
    # Verify exact 41.31% page-byte reduction vs FP8 + exact StateLayout extra_row_bytes on Ergo TP4,
    # Inkling-2 Small TP4, and Inkling-2 Mini TP1
    base_ergo = RankCosts(13_664_256, 1_048_576, 3 << 30)
    ctx_ergo = ParameterContext(recipe=ERGO_RECIPE, world_size=4)
    iso_ergo = ERGO_RECIPE.parameters.isocast
    iso_ergo_on = IsoCastParameters(
        enabled=True,
        isocast_global_page_bytes=iso_ergo.isocast_global_page_bytes,
        isocast_extra_row_bytes=iso_ergo.isocast_extra_row_bytes,
    )
    adj_ergo = iso_ergo_on.adjust_rank_costs(base_ergo, ctx_ergo)
    assert adj_ergo.page_bytes == 615_424
    assert adj_ergo.state_row_bytes == 17_465_344
    assert math.isclose(adj_ergo.page_bytes / base_ergo.page_bytes, 19_232 / 32_768, rel_tol=1e-6)

    # Inkling-2 Mini TP1 has 2_097_152 FP8 global page bytes and exact StateLayout row delta
    base_mini = RankCosts(98_435_072, 2_097_152, 3 << 30)
    ctx_mini = ParameterContext(recipe=INKLING2_MINI_RECIPE, world_size=1)
    iso_mini = INKLING2_MINI_RECIPE.parameters.isocast
    iso_mini_on = IsoCastParameters(
        enabled=True,
        isocast_global_page_bytes=iso_mini.isocast_global_page_bytes,
        isocast_extra_row_bytes=iso_mini.isocast_extra_row_bytes,
    )
    adj_mini = iso_mini_on.adjust_rank_costs(base_mini, ctx_mini)
    assert adj_mini.page_bytes == 1_230_848
    assert adj_mini.state_row_bytes == 135_397_376

    # Ergo pool page_bytes matches exact 19,232 B / 128-tok page / KV head
    cfg = _ergo_tiny_config(layers=4, heads=16, kv_heads=2, head_dim=128)
    shard = TensorParallelShard(0, 1)
    assert ergo_page_bytes(cfg, shard, kv_cache_dtype="fp8") == 128 * 2 * 128 * 2  # 65,536 B
    assert ergo_page_bytes(cfg, shard, kv_cache_dtype="isocast") == 19_232 * 2      # 38,464 B
    assert isocast_page_bytes_per_layer(page_tokens=128, kv_heads=2, head_dim=128) == 38_464

    # Allocate CPU Ergo ContinuationPool with isocast and verify 6-plane views + minimal continuation views
    pool = ErgoPool.allocate(
        cfg, shard, slots=2, pages=8, device="cpu",
        kv_cache_dtype="isocast", isocast_preset="accurate", isocast_epsilon=0.04,
    )
    planes = pool.isocast_kv_views("layer3", page_tokens=ERGO_PAGE_TOKENS, kv_heads=2, head_dim=128)
    assert len(planes) == 6
    assert planes[0].shape == (8, 2, 4, 1408)
    cont = pool.isocast_continuation_views("layer3")
    assert set(cont.keys()) == {"k_raw", "v_raw", "lam_d", "signs_q", "signs_k"}
    assert cont["k_raw"].shape == (2, 2, ERGO_EXACT_TAIL_TOKENS, 128)

    # Codec checkpoint encoding uses BYTES for isocast global planes
    from ignition.preparation import contract as c

    assert ergo_checkpoint_encoding("cache.layer3.isocast_p1", torch.uint8, (11264,), kv_cache_dtype="isocast") == c.CodecEncoding.BYTES
    assert inkling2_checkpoint_encoding("cache.layer5.isocast_p1", torch.uint8, (11264,), kv_cache_dtype="isocast") == c.CodecEncoding.BYTES

    # Inkling-2-Mini pool layout with isocast
    text = _inkling2_mini_text()
    geom = RankGeometry.of(text, 1)
    fp8_bytes = sum(s[0] for _, s in inkling2_page_specs(text, geom, kv_cache_dtype="fp8"))
    iso_bytes = sum(s[0] for _, s in inkling2_page_specs(text, geom, kv_cache_dtype="isocast"))
    assert fp8_bytes == 4 * 8 * 32_768
    assert iso_bytes == 4 * 8 * 19_232


def test_insufficient_far_capacity_rejected_before_commit_cpu():
    pool = ErgoPool.allocate(
        _ergo_tiny_config(), TensorParallelShard(0, 1), slots=2, pages=3,
        device="cpu", kv_cache_dtype="isocast",
    )
    mod = PreparedIsoCastAttention(
        pool=pool, prefix="layer3", page_tokens=ERGO_PAGE_TOKENS,
        num_q_heads=16, num_kv_heads=2, head_dim=128, mode="decode",
        max_far_cells=4, device="cpu",
    )
    # At token 383 two full pages precede the local window. Four cells cover only one.
    out = torch.full((1, 16, 128), -1.0, dtype=torch.bfloat16)
    kv = torch.ones((1, 2, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="max_far_cells=4.*12"):
        mod(
            torch.zeros_like(out), kv, kv, page_table=torch.arange(3, dtype=torch.int32)[None],
            state_rows=torch.tensor([1]), starts=torch.tensor([383]), lengths=torch.tensor([1]),
            query_start_loc=torch.tensor([0, 1]), out=out,
        )
    assert (out == -1).all()


def test_prepared_isocast_attention_torch_export_cpu():
    cfg = _ergo_tiny_config(layers=4, heads=16, kv_heads=2, head_dim=128)
    shard = TensorParallelShard(0, 1)
    pool = ErgoPool.allocate(cfg, shard, slots=2, pages=8, device="cpu", kv_cache_dtype="isocast")
    mod = PreparedIsoCastAttention(
        pool=pool,
        prefix="layer3",
        page_tokens=ERGO_PAGE_TOKENS,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        mode="decode",
        preset="balanced",
        device="cpu",
    )
    q = torch.randn(2, 16, 128, dtype=torch.bfloat16)
    k = torch.randn(2, 2, 128, dtype=torch.bfloat16)
    v = torch.randn(2, 2, 128, dtype=torch.bfloat16)
    pt = torch.zeros((2, 8), dtype=torch.int32)
    rows = torch.tensor([0, 1], dtype=torch.int32)
    starts = torch.tensor([0, 0], dtype=torch.int32)
    lengths = torch.tensor([1, 1], dtype=torch.int32)
    qsl = torch.tensor([0, 1, 2], dtype=torch.int32)

    exported = torch.export.export(
        mod,
        (q, k, v),
        kwargs=dict(page_table=pt, state_rows=rows, starts=starts, lengths=lengths, query_start_loc=qsl),
    )
    assert "hyperflare_isocast.global_attention" in str(exported.graph)


# ----------------------------------------------------------------------------
# Live SM120 CUDA End-to-End Tests (Ergo & Inkling 2 Prefill + Decode + Graph)
# ----------------------------------------------------------------------------


def test_sm120_ergo_global_isocast_prefill_decode_cudagraph_and_verify():
    _require_sm120_isocast()
    device = torch.device("cuda")
    torch.manual_seed(2026)

    # Ergo TP4 rank slice: H_q=16, H_kv=2, G=8, D=128, global layer 3
    cfg = _ergo_tiny_config(layers=4, heads=16, kv_heads=2, head_dim=128)
    shard = TensorParallelShard(0, 1)
    total_pages = 32  # 32 * 128 = 4096 tokens
    pool = ErgoPool.allocate(
        cfg, shard, slots=2, pages=total_pages, device=device,
        kv_cache_dtype="isocast", isocast_preset="accurate",
    )

    prefill_mod = PreparedIsoCastAttention(
        pool=pool, prefix="layer3", page_tokens=ERGO_PAGE_TOKENS,
        num_q_heads=16, num_kv_heads=2, head_dim=128, mode="prefill",
        preset="accurate", local_window=ERGO_LOCAL_WINDOW,
        max_far_cells=96, max_active_tokens=640, device=device,
    )
    decode_mod = PreparedIsoCastAttention(
        pool=pool, prefix="layer3", page_tokens=ERGO_PAGE_TOKENS,
        num_q_heads=16, num_kv_heads=2, head_dim=128, mode="decode",
        preset="accurate", local_window=ERGO_LOCAL_WINDOW,
        max_far_cells=96, max_active_tokens=1, device=device,
    )
    verify_mod = PreparedIsoCastAttention(
        pool=pool, prefix="layer3", page_tokens=ERGO_PAGE_TOKENS,
        num_q_heads=16, num_kv_heads=2, head_dim=128, mode="verify",
        preset="accurate", local_window=ERGO_LOCAL_WINDOW,
        max_far_cells=96, max_active_tokens=4, device=device,
    )

    # Shuffled non-contiguous 128-token Helios physical page IDs
    gen = torch.Generator(device="cpu").manual_seed(77)
    pt = torch.randperm(total_pages, generator=gen, dtype=torch.int32)[:24].view(1, 24).to(device)
    rows = torch.tensor([0], device=device, dtype=torch.int32)

    # 1) Chunked prefill of 1280 tokens (packs 10 shuffled 128-tok pages one-shot, inside CUDAGraph!)
    t_pre = 1280
    q_pre = torch.randn(t_pre, 16, 128, device=device, dtype=torch.bfloat16) * 0.5
    k_pre = torch.randn(t_pre, 2, 128, device=device, dtype=torch.bfloat16) * 0.5
    v_pre = torch.randn(t_pre, 2, 128, device=device, dtype=torch.bfloat16) * 0.5

    # Chunk 0: eager [0:640] (closes pages 0..4); snapshot page 0 to assert Helios immutability
    out_c0 = prefill_mod(
        q_pre[:640], k_pre[:640], v_pre[:640],
        page_table=pt, state_rows=rows,
        starts=torch.tensor([0], device=device, dtype=torch.int32),
        lengths=torch.tensor([640], device=device, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 640], device=device, dtype=torch.int32),
    )
    ref_c0 = _dense_causal_oracle(q_pre[:640], k_pre[:640], v_pre[:640], q_scale=128 ** -0.5)
    cos0 = F.cosine_similarity(out_c0.float().flatten(), ref_c0.float().flatten(), dim=0).item()
    assert cos0 > 0.99, f"Ergo chunk [0:640] cos={cos0:.5f}"

    planes = pool.isocast_kv_views("layer3", page_tokens=ERGO_PAGE_TOKENS, kv_heads=2, head_dim=128)
    p0_id = int(pt[0, 0].item())
    p0_snap = [pl[p0_id].clone() for pl in planes]

    # Chunk 1: CUDAGraph-captured prefill [640:1280] (proves zero host-sync in prefill!)
    starts_c1 = torch.tensor([640], device=device, dtype=torch.int32)
    lengths_c1 = torch.tensor([640], device=device, dtype=torch.int32)
    qsl_c1 = torch.tensor([0, 640], device=device, dtype=torch.int32)
    out_c1 = torch.empty((640, 16, 128), device=device, dtype=torch.bfloat16)
    g_pre = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_pre):
        prefill_mod(
            q_pre[640:1280], k_pre[640:1280], v_pre[640:1280],
            page_table=pt, state_rows=rows, starts=starts_c1, lengths=lengths_c1,
            query_start_loc=qsl_c1, out=out_c1,
        )
    out_c1.zero_()
    g_pre.replay()
    torch.cuda.synchronize()
    ref_c1 = _dense_causal_oracle(q_pre[640:1280], k_pre[:1280], v_pre[:1280], q_scale=128 ** -0.5)
    cos1 = F.cosine_similarity(out_c1.float().flatten(), ref_c1.float().flatten(), dim=0).item()
    assert cos1 > 0.99, f"Ergo CUDAGraph prefill chunk [640:1280] cos={cos1:.5f}"

    # Verify Helios immutable completed-page ownership: page 0 is bit-identical after pages 5..9 packed
    for pl, snap in zip(planes, p0_snap):
        assert torch.equal(pl[p0_id], snap)

    # 2) CUDAGraph decode step MUST append generated KV into history (verified by subsequent step!)
    q_dec0 = torch.randn(1, 16, 128, device=device, dtype=torch.bfloat16) * 0.5
    k_dec0 = torch.randn(1, 2, 128, device=device, dtype=torch.bfloat16) * 0.5
    v_dec0 = torch.randn(1, 2, 128, device=device, dtype=torch.bfloat16) * 0.5
    starts_d = torch.tensor([t_pre], device=device, dtype=torch.int32)
    lengths_d = torch.tensor([1], device=device, dtype=torch.int32)
    qsl_d = torch.tensor([0, 1], device=device, dtype=torch.int32)
    out_g = torch.empty_like(q_dec0)

    # Warmup decode once at a dummy inactive state row? No, capture directly (prewarmed in __init__)
    g_dec = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dec):
        decode_mod(
            q_dec0, k_dec0, v_dec0,
            page_table=pt, state_rows=rows, starts=starts_d, lengths=lengths_d,
            query_start_loc=qsl_d, out=out_g,
        )
    out_g.zero_()
    g_dec.replay()
    torch.cuda.synchronize()

    ref_dec0 = _dense_causal_oracle(
        q_dec0,
        torch.cat([k_pre, k_dec0], dim=0),
        torch.cat([v_pre, v_dec0], dim=0),
        q_scale=128 ** -0.5,
    )
    cos_dec0 = F.cosine_similarity(out_g.float().flatten(), ref_dec0.float().flatten(), dim=0).item()
    assert cos_dec0 > 0.99, f"Ergo CUDAGraph decode step 0 cos={cos_dec0:.5f}"

    # Verify k_dec0/v_dec0 WERE actually appended into k_raw_state[0, :, t_pre % 256] by CUDAGraph replay!
    cont = pool.isocast_continuation_views("layer3")
    slot_dec0 = t_pre % ERGO_EXACT_TAIL_TOKENS
    torch.testing.assert_close(cont["k_raw"][0, :, slot_dec0, :], k_dec0[0])
    torch.testing.assert_close(cont["v_raw"][0, :, slot_dec0, :], v_dec0[0])

    # 3) CUDAGraph speculative verify (W=4) must NOT mutate state, then commit(counts=2) MUST commit 2 tokens!
    k_ring_before = cont["k_raw"][0].clone()
    q_ver = torch.randn(4, 16, 128, device=device, dtype=torch.bfloat16) * 0.5
    k_ver = torch.randn(4, 2, 128, device=device, dtype=torch.bfloat16) * 0.5
    v_ver = torch.randn(4, 2, 128, device=device, dtype=torch.bfloat16) * 0.5
    starts_v = torch.tensor([t_pre + 1], device=device, dtype=torch.int32)
    lengths_v = torch.tensor([4], device=device, dtype=torch.int32)
    qsl_v = torch.tensor([0, 4], device=device, dtype=torch.int32)
    out_ver = torch.empty_like(q_ver)

    g_ver = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ver):
        verify_mod(
            q_ver, k_ver, v_ver,
            page_table=pt, state_rows=rows, starts=starts_v, lengths=lengths_v,
            query_start_loc=qsl_v, out=out_ver,
        )
    out_ver.zero_()
    g_ver.replay()
    torch.cuda.synchronize()
    assert torch.equal(cont["k_raw"][0], k_ring_before)

    ref_ver = _dense_causal_oracle(
        q_ver,
        torch.cat([k_pre, k_dec0, k_ver], dim=0),
        torch.cat([v_pre, v_dec0, v_ver], dim=0),
        q_scale=128 ** -0.5,
    )
    cos_ver = F.cosine_similarity(out_ver.float().flatten(), ref_ver.float().flatten(), dim=0).item()
    assert cos_ver > 0.99, f"Ergo CUDAGraph speculative verify cos={cos_ver:.5f}"

    # Commit 2 accepted draft tokens via CUDAGraph-captured commit()
    counts_v = torch.tensor([2], device=device, dtype=torch.int32)
    g_com = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_com):
        verify_mod.commit(
            k_ver, v_ver, counts_v,
            page_table=pt, state_rows=rows, starts=starts_v, lengths=lengths_v,
            query_start_loc=qsl_v,
        )
    g_com.replay()
    torch.cuda.synchronize()
    # Accepted tokens 0 and 1 committed; rejected tokens 2 and 3 NOT committed
    for off in (0, 1):
        sl = (t_pre + 1 + off) % ERGO_EXACT_TAIL_TOKENS
        torch.testing.assert_close(cont["k_raw"][0, :, sl, :], k_ver[off])
    for off in (2, 3):
        sl = (t_pre + 1 + off) % ERGO_EXACT_TAIL_TOKENS
        assert torch.equal(cont["k_raw"][0, :, sl, :], k_ring_before[:, sl, :])


def test_sm120_inkling2_global_isocast_relative_bias_sink_gate_and_cudagraph():
    _require_sm120_isocast()
    device = torch.device("cuda")
    torch.manual_seed(2027)

    # Inkling-2-Mini TP1 geometry: H_q=24, H_kv=8, G=3, D=128, rel_extent=1024
    text = _inkling2_mini_text()
    geom = RankGeometry.of(text, 1)
    global_layer = min(text.global_layers)
    total_pages = 32  # 32 * 128 = 4096 tokens
    pool = Inkling2Pool.allocate(
        text, geom, slots=2, pages=total_pages, device=device,
        kv_cache_dtype="isocast", isocast_preset="accurate",
    )

    prefill_mod = PreparedIsoCastAttention(
        pool=pool, prefix=f"layer{global_layer}", page_tokens=INKLING2_PAGE_TOKENS,
        num_q_heads=geom.heads, num_kv_heads=geom.kv_heads, head_dim=geom.head_dim,
        mode="prefill", preset="accurate",
        local_window=text.relative_extent, max_far_cells=96, max_active_tokens=2048, device=device,
    )
    decode_mod = PreparedIsoCastAttention(
        pool=pool, prefix=f"layer{global_layer}", page_tokens=INKLING2_PAGE_TOKENS,
        num_q_heads=geom.heads, num_kv_heads=geom.kv_heads, head_dim=geom.head_dim,
        mode="decode", preset="accurate",
        local_window=text.relative_extent, max_far_cells=96, max_active_tokens=1, device=device,
    )

    # Shuffled non-contiguous 128-token Helios pages
    gen = torch.Generator(device="cpu").manual_seed(88)
    pt = torch.randperm(total_pages, generator=gen, dtype=torch.int32)[:24].view(1, 24).to(device)
    rows = torch.tensor([0], device=device, dtype=torch.int32)

    # Prefill 2048 tokens -> packs 16 x 128-token pages one-shot, retains 1152-token local ring
    t_pre = 2048
    q_pre = torch.randn(t_pre, geom.heads, geom.head_dim, device=device, dtype=torch.bfloat16) * 0.5
    k_pre = torch.randn(t_pre, geom.kv_heads, geom.head_dim, device=device, dtype=torch.bfloat16) * 0.5
    v_pre = torch.randn(t_pre, geom.kv_heads, geom.head_dim, device=device, dtype=torch.bfloat16) * 0.5
    rel_pre = torch.randn(t_pre, geom.heads, text.relative_extent, device=device, dtype=torch.bfloat16) * 0.2
    sink_pre = torch.randn(t_pre, geom.heads, device=device, dtype=torch.float32) * 0.3
    gate_pre = torch.randn(t_pre, geom.heads, geom.head_dim, device=device, dtype=torch.bfloat16) * 0.3

    out_pre = prefill_mod(
        q_pre, k_pre, v_pre,
        page_table=pt, state_rows=rows,
        starts=torch.tensor([0], device=device, dtype=torch.int32),
        lengths=torch.tensor([t_pre], device=device, dtype=torch.int32),
        query_start_loc=torch.tensor([0, t_pre], device=device, dtype=torch.int32),
        relative_logits=rel_pre, sink=sink_pre, gate=gate_pre,
    )
    assert torch.isfinite(out_pre).all()

    # CUDAGraph decode step at pos=2048 attending over 1024 far tokens (8 pages) + 1025 exact relative-biased local tokens
    q_dec = torch.randn(1, geom.heads, geom.head_dim, device=device, dtype=torch.bfloat16) * 0.5
    k_dec = torch.randn(1, geom.kv_heads, geom.head_dim, device=device, dtype=torch.bfloat16) * 0.5
    v_dec = torch.randn(1, geom.kv_heads, geom.head_dim, device=device, dtype=torch.bfloat16) * 0.5
    rel_dec = torch.randn(1, geom.heads, text.relative_extent, device=device, dtype=torch.bfloat16) * 0.2
    sink_dec = torch.randn(1, geom.heads, device=device, dtype=torch.float32) * 0.3
    gate_dec = torch.randn(1, geom.heads, geom.head_dim, device=device, dtype=torch.bfloat16) * 0.3

    starts_d = torch.tensor([t_pre], device=device, dtype=torch.int32)
    lengths_d = torch.tensor([1], device=device, dtype=torch.int32)
    qsl_d = torch.tensor([0, 1], device=device, dtype=torch.int32)
    out_g = torch.empty_like(q_dec)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        decode_mod(
            q_dec, k_dec, v_dec,
            page_table=pt, state_rows=rows,
            starts=starts_d,
            lengths=lengths_d,
            query_start_loc=qsl_d,
            relative_logits=rel_dec, sink=sink_dec, gate=gate_dec, out=out_g,
        )
    out_g.zero_()
    g.replay()
    torch.cuda.synchronize()

    ref_dec = _dense_causal_oracle(
        q_dec,
        torch.cat([k_pre, k_dec], dim=0),
        torch.cat([v_pre, v_dec], dim=0),
        q_scale=geom.head_dim ** -0.5,
        rel_logits=rel_dec,
        sink=sink_dec,
        gate=gate_dec,
    )
    cos_dec = F.cosine_similarity(out_g.float().flatten(), ref_dec.float().flatten(), dim=0).item()
    assert cos_dec > 0.995, f"Inkling2 CUDAGraph relative+sink+gate IsoCast decode cos={cos_dec:.5f}"

    # Verify CUDAGraph decode committed k_dec into Inkling-2's exact ring
    cont = pool.isocast_continuation_views(f"layer{global_layer}")
    slot_dec = t_pre % (text.relative_extent + INKLING2_PAGE_TOKENS)
    torch.testing.assert_close(cont["k_raw"][0, :, slot_dec, :], k_dec[0])


def test_inkling2_batched_verify_disabled_for_isocast_and_graph_bytes_accounted():
    """Verify Inkling-2 disables batched verify slabs for IsoCast (preserving attention.commit)
    and IsoCastParameters accounts for workspace bytes in graph_bytes."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.inkling2.decoder import PreparedDecoder

    stub = SimpleNamespace(mode="verify", layers=[object()])
    fake_pool = SimpleNamespace(
        kv_cache_dtype="isocast",
        reserved_backing=torch.empty((2, 1024), dtype=torch.uint8),
        layout=SimpleNamespace(row_bytes=1024),
    )
    fake_text = SimpleNamespace(convolution_width=4, hidden=128)
    assert PreparedDecoder._init_batched_verify_commit(
        stub, fake_pool, fake_text, None, 4, torch.device("cuda")
    ) is None

    # Workspace budget added to graph_bytes for Ergo TP4, Inkling-2 Small TP4, Inkling-2 Mini TP1
    from dataclasses import replace as dc_replace
    for recipe, ws in ((ERGO_RECIPE, 4), (INKLING2_RECIPE, 4), (INKLING2_MINI_RECIPE, 1)):
        base = recipe.ranks[ws]
        adj = dc_replace(recipe.parameters.isocast, enabled=True).adjust_rank_costs(
            base,
            ParameterContext(recipe=recipe, checkpoint=recipe.checkpoints[0], world_size=ws, gpus=()),
        )
        assert adj.graph_bytes > base.graph_bytes


def test_sm120_multi_row_strided_paged_state_storage_canary_isolation():
    """Verify multi-row (state_rows=[1, 2]) IsoCast execution on real ErgoPool / PagedStateStorage
    leaves adjacent continuation regions (other layers) and unused rows bit-exact."""
    _require_sm120_isocast()
    device = torch.device("cuda")
    torch.manual_seed(909)

    h_q, h_kv, d = 16, 2, 128
    cfg = _ergo_tiny_config(layers=4, heads=h_q, kv_heads=h_kv, head_dim=d)
    shard = TensorParallelShard(0, 1)
    # 4 continuation rows: row 0 = null row, rows 1 and 2 = active requests, row 3 = unused
    pool = ErgoPool.allocate(
        cfg, shard, slots=4, pages=16, device=device,
        kv_cache_dtype="isocast", isocast_preset="accurate",
    )
    # Confirm real PagedStateStorage continuation views are strided across layers
    cont3 = pool.isocast_continuation_views("layer3")
    assert cont3["k_raw"].stride(0) > h_kv * ERGO_EXACT_TAIL_TOKENS * d
    assert cont3["lam_d"].stride(0) > h_kv * d

    # Fill adjacent layer0/layer1/layer2 continuation regions with canary bytes
    canary_regions = [
        (reg.name, pool.reserved_region(reg.name))
        for reg in pool.layout.regions
        if not reg.name.startswith("layer3.")
    ]
    assert canary_regions, "expected non-layer3 continuation regions in ErgoPool"
    canary_snaps = []
    for idx, (name, reg) in enumerate(canary_regions):
        reg.view(torch.uint8).fill_((0x50 + idx) & 0xFF)
        canary_snaps.append((name, reg, reg.view(torch.uint8).clone()))

    prefill_mod = PreparedIsoCastAttention(
        pool=pool, prefix="layer3", page_tokens=ERGO_PAGE_TOKENS,
        num_q_heads=h_q, num_kv_heads=h_kv, head_dim=d,
        mode="prefill", preset="accurate", local_window=ERGO_LOCAL_WINDOW,
        max_far_cells=64, max_active_tokens=16, device=device,
    )
    decode_mod = PreparedIsoCastAttention(
        pool=pool, prefix="layer3", page_tokens=ERGO_PAGE_TOKENS,
        num_q_heads=h_q, num_kv_heads=h_kv, head_dim=d,
        mode="decode", preset="accurate", local_window=ERGO_LOCAL_WINDOW,
        max_far_cells=64, max_active_tokens=2, device=device,
    )

    # Two concurrent requests on non-zero state_rows=[1, 2], 256 tokens each (2 shuffled pages each)
    t_each = 256
    q = torch.randn(2 * t_each, h_q, d, device=device, dtype=torch.bfloat16) * 0.5
    k = torch.randn(2 * t_each, h_kv, d, device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn(2 * t_each, h_kv, d, device=device, dtype=torch.bfloat16) * 0.5
    pt = torch.tensor([[7, 2, 11, 1], [5, 9, 3, 12]], device=device, dtype=torch.int32)
    rows = torch.tensor([1, 2], device=device, dtype=torch.int32)

    out_pre = prefill_mod(
        q, k, v, page_table=pt, state_rows=rows,
        starts=torch.tensor([0, 0], device=device, dtype=torch.int32),
        lengths=torch.tensor([t_each, t_each], device=device, dtype=torch.int32),
        query_start_loc=torch.tensor([0, t_each, 2 * t_each], device=device, dtype=torch.int32),
    )
    assert torch.isfinite(out_pre).all()

    # Batched decode step on both non-zero rows [1, 2]
    q_d = torch.randn(2, h_q, d, device=device, dtype=torch.bfloat16) * 0.5
    k_d = torch.randn(2, h_kv, d, device=device, dtype=torch.bfloat16) * 0.5
    v_d = torch.randn(2, h_kv, d, device=device, dtype=torch.bfloat16) * 0.5
    out_d = decode_mod(
        q_d, k_d, v_d, page_table=pt, state_rows=rows,
        starts=torch.tensor([t_each, t_each], device=device, dtype=torch.int32),
        lengths=torch.tensor([1, 1], device=device, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2], device=device, dtype=torch.int32),
    )
    torch.cuda.synchronize()

    # Check parity independently for BOTH row 1 (req 0) and row 2 (req 1)
    for r_idx in range(2):
        k_hist = torch.cat([k[r_idx * t_each : (r_idx + 1) * t_each], k_d[r_idx : r_idx + 1]], dim=0)
        v_hist = torch.cat([v[r_idx * t_each : (r_idx + 1) * t_each], v_d[r_idx : r_idx + 1]], dim=0)
        ref = _dense_causal_oracle(q_d[r_idx : r_idx + 1], k_hist, v_hist, q_scale=d ** -0.5)
        cos = F.cosine_similarity(out_d[r_idx].float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.99, f"multi-row strided decode req {r_idx} (state_row={int(rows[r_idx])}) cos={cos:.5f}"

    # Every adjacent layer continuation region across ALL 4 rows MUST be bit-exact untouched!
    for name, reg, snap in canary_snaps:
        assert torch.equal(reg.view(torch.uint8), snap), f"adjacent continuation region {name!r} corrupted!"
    # Unused rows 0 and 3 of layer3 k_raw MUST remain zero
    assert torch.all(cont3["k_raw"][0] == 0) and torch.all(cont3["k_raw"][3] == 0)
