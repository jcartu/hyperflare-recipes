# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne / repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for IsoIndex isotropic bit-plane indexing integration in Qwen3.8 and Qwen4 recipes.

Credits: Antonio Fiumano (repne / repne_00603_12051, https://github.com/repne/isoindex, Apache-2.0).
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import isoindex as b12x_isoindex
from ignition.errors import UsageError
from ignition.parameters import ParameterContext

from hyperflare_recipes.parameters import IsoIndexParameters
from hyperflare_recipes.recipes.qwen38.attention import QSAState
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, _identity
from hyperflare_recipes.recipes.qwen38.export import disposable_ranges
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY, QWEN38_GEOMETRY
from hyperflare_recipes.recipes.qwen38.recipe import (
    QWEN4_35B_RECIPE,
    RECIPE,
    Qwen4Parameters,
    Qwen38Parameters,
)
from hyperflare_recipes.recipes.qwen38.state import HybridStateLayout


def _gpu(major: int, minor: int):
    return SimpleNamespace(capability=(major, minor), total_bytes=96 << 30)


def _context(recipe, root, *, world_size: int = 1, gpus=None):
    return ParameterContext(
        recipe=recipe,
        checkpoint=recipe.checkpoints[0],
        world_size=world_size,
        gpus=() if gpus is None else tuple(gpus),
        root=root,
    )


def _parse_params(recipe, argv: list[str]):
    parser = argparse.ArgumentParser()
    base = recipe.parameters
    ctx = _context(recipe, base)
    base.add_arguments(parser, ctx)
    ns = parser.parse_args(argv)
    return base.resolve(ns, None, recipe.checkpoints[0].alias, context=ctx)


@pytest.mark.parametrize("recipe", [RECIPE, QWEN4_35B_RECIPE], ids=["qwen38", "qwen4_35b"])
def test_cli_flags_presets_and_epsilon_resolution(recipe):
    """Both Qwen3.8 and Qwen4 expose --isoindex, --isoindex-preset, --isoindex-epsilon, --isoindex-gauge."""
    default_params = _parse_params(recipe, [])
    assert default_params.isoindex.enabled is False
    assert default_params.isoindex.resolve_config(page_size_groups=16) is None
    assert default_params.isoindex.reproduction_args(_context(recipe, default_params)) == []

    # Default --isoindex selects balanced (2+4b, z=1.0)
    bal = _parse_params(recipe, ["--isoindex"])
    assert bal.isoindex.enabled is True
    assert bal.isoindex.preset == "balanced"
    assert bal.isoindex.epsilon is None
    bal_cfg = bal.isoindex.resolve_config(page_size_groups=16)
    assert bal_cfg.lsb_bits == 4
    assert bal_cfg.z_param == pytest.approx(1.0)
    assert bal_cfg.page_size_groups == 16
    assert bal.isoindex.reproduction_args(_context(recipe, bal)) == ["--isoindex"]

    # Fast preset (2+2b, z=1.0)
    fast = _parse_params(recipe, ["--isoindex", "--isoindex-preset", "fast"])
    fast_cfg = fast.isoindex.resolve_config(page_size_groups=16)
    assert fast_cfg.lsb_bits == 2
    assert fast_cfg.z_param == pytest.approx(1.0)
    assert fast.isoindex.reproduction_args(_context(recipe, fast)) == [
        "--isoindex",
        "--isoindex-preset",
        "fast",
    ]

    # Accurate preset (2+4b, z=1.5)
    acc = _parse_params(recipe, ["--isoindex", "--isoindex-preset", "accurate"])
    acc_cfg = acc.isoindex.resolve_config(page_size_groups=16)
    assert acc_cfg.lsb_bits == 4
    assert acc_cfg.z_param == pytest.approx(1.5)

    # Custom epsilon overrides preset z_param
    eps = _parse_params(recipe, ["--isoindex", "--isoindex-preset", "fast", "--isoindex-epsilon", "0.025"])
    eps_cfg = eps.isoindex.resolve_config(page_size_groups=16)
    assert eps_cfg.lsb_bits == 2
    assert eps_cfg.epsilon == pytest.approx(0.025)
    assert eps_cfg.z_param == pytest.approx(1.959964, abs=1e-4)
    assert "eps=0.025" in eps.isoindex.status_parts(_context(recipe, eps))[0]


def test_isoindex_validation_errors(tmp_path):
    """Reject companion flags without --isoindex, invalid epsilon, missing gauge, and non-SM12x GPUs."""
    # Companion flag without --isoindex
    bad_preset = Qwen4Parameters(isoindex=IsoIndexParameters(enabled=False, preset="fast"))
    with pytest.raises(UsageError, match="require --isoindex"):
        bad_preset.isoindex.validate(_context(QWEN4_35B_RECIPE, bad_preset))

    bad_eps = Qwen4Parameters(isoindex=IsoIndexParameters(enabled=False, epsilon=0.05))
    with pytest.raises(UsageError, match="require --isoindex"):
        bad_eps.isoindex.validate(_context(QWEN4_35B_RECIPE, bad_eps))

    # Out-of-range epsilon
    with pytest.raises(ValueError, match=r"\[0\.0, 0\.5\)"):
        IsoIndexParameters(enabled=True, epsilon=0.5)
    with pytest.raises(ValueError, match=r"\[0\.0, 0\.5\)"):
        IsoIndexParameters(enabled=True, epsilon=-0.01)

    # Non-SM120/SM121 GPU rejected
    on = _parse_params(QWEN4_35B_RECIPE, ["--isoindex"])
    with pytest.raises(UsageError, match="SM120 or SM121"):
        on.isoindex.validate(_context(QWEN4_35B_RECIPE, on, gpus=[_gpu(9, 0)]))
    # SM120 and SM121 accepted
    on.isoindex.validate(_context(QWEN4_35B_RECIPE, on, gpus=[_gpu(12, 0)]))
    on.isoindex.validate(_context(QWEN4_35B_RECIPE, on, gpus=[_gpu(12, 1)]))

    # Missing gauge file rejected; existing file accepted + hashed into manifest
    missing = _parse_params(QWEN4_35B_RECIPE, ["--isoindex", "--isoindex-gauge", str(tmp_path / "missing.pt")])
    with pytest.raises(UsageError, match="does not exist"):
        missing.isoindex.validate(_context(QWEN4_35B_RECIPE, missing, gpus=[_gpu(12, 0)]))

    gauge_file = tmp_path / "gauge.pt"
    gauge_file.write_bytes(b"fake-gauge-payload")
    ok_gauge = _parse_params(QWEN4_35B_RECIPE, ["--isoindex", "--isoindex-gauge", str(gauge_file)])
    ok_gauge.isoindex.validate(_context(QWEN4_35B_RECIPE, ok_gauge, gpus=[_gpu(12, 0)]))
    manifest = dict((k, v) for k, _, v in ok_gauge.isoindex.manifest_parameters(_context(QWEN4_35B_RECIPE, ok_gauge)))
    assert manifest["isoindex"] is True
    assert manifest["isoindex_preset"] == "balanced"
    assert len(manifest["isoindex_gauge_sha256"]) == 64


@pytest.mark.parametrize(
    "recipe,target_qsa_layers",
    [(RECIPE, 12), (QWEN4_35B_RECIPE, 10)],
    ids=["qwen38", "qwen4_35b"],
)
def test_rank_cost_selector_savings(recipe, target_qsa_layers: int):
    """IsoIndex reduces selector page_bytes and state_row_bytes by exact per-layer bit-plane delta."""
    base_params = recipe.parameters
    base_costs = recipe.ranks[1]
    base_ctx = _context(recipe, base_params, gpus=[_gpu(12, 0)])
    # With default MTP speculation: page_layers = target + 1, boundary_layers = target + 2
    assert base_params.isoindex.adjust_rank_costs(base_costs, base_ctx) == base_costs

    fast_params = _parse_params(recipe, ["--isoindex", "--isoindex-preset", "fast"])
    fast_costs = fast_params.isoindex.adjust_rank_costs(base_costs, _context(recipe, fast_params, gpus=[_gpu(12, 0)]))
    # Dedicated page pools: 4096 - 1056 = 3040 B saved per QSA layer.
    # Boundary state row regions are 256B-aligned: 4096 - (512 + 256 + 512) = 2816 B saved per boundary layer.
    assert base_costs.page_bytes - fast_costs.page_bytes == (target_qsa_layers + 1) * 3040
    assert base_costs.state_row_bytes - fast_costs.state_row_bytes == (target_qsa_layers + 2) * 2816

    bal_params = _parse_params(recipe, ["--isoindex", "--isoindex-preset", "balanced"])
    bal_costs = bal_params.isoindex.adjust_rank_costs(base_costs, _context(recipe, bal_params, gpus=[_gpu(12, 0)]))
    # Dedicated page pools: 4096 - 1568 = 2528 B saved per QSA layer.
    # Boundary state row regions are 256B-aligned: 4096 - (512 + 256 + 1024) = 2304 B saved per boundary layer.
    assert base_costs.page_bytes - bal_costs.page_bytes == (target_qsa_layers + 1) * 2528
    assert base_costs.state_row_bytes - bal_costs.state_row_bytes == (target_qsa_layers + 2) * 2304

    geom = QWEN4_35B_GEOMETRY if recipe is QWEN4_35B_RECIPE else QWEN38_GEOMETRY
    bf16_layout = HybridStateLayout.build(speculative_tokens=7, world_size=1, geometry=geom)
    fast_layout = HybridStateLayout.build(
        speculative_tokens=7,
        world_size=1,
        geometry=geom,
        isoindex_config=b12x_isoindex.resolve_isoindex_config(preset="fast", page_size_groups=16),
    )
    bal_layout = HybridStateLayout.build(
        speculative_tokens=7,
        world_size=1,
        geometry=geom,
        isoindex_config=b12x_isoindex.resolve_isoindex_config(preset="balanced", page_size_groups=16),
    )
    assert bf16_layout.row_bytes - fast_layout.row_bytes == base_costs.state_row_bytes - fast_costs.state_row_bytes
    assert bf16_layout.row_bytes - bal_layout.row_bytes == base_costs.state_row_bytes - bal_costs.state_row_bytes


@pytest.mark.parametrize("preset,expected_sel_bytes", [("fast", 1056), ("balanced", 1568), ("accurate", 1568)])
def test_qsa_state_and_hybrid_layout_cpu(preset: str, expected_sel_bytes: int):
    """QSAState, HybridStateLayout, resize_pages_for_preparation, and disposable_ranges match bit-plane bytes."""
    cfg = b12x_isoindex.resolve_isoindex_config(preset=preset, page_size_groups=16)

    bf16_state = QSAState.allocate(pages=4, slots=3, device=torch.device("cpu"))
    assert bf16_state.uses_isoindex is False
    assert bf16_state.compressed_k_cache is not None
    assert bf16_state.compressed_k_cache.nbytes == 4 * 4096
    assert all(getattr(bf16_state, f) is not None for f in bf16_state.__dataclass_fields__)
    assert len(bf16_state.__dataclass_fields__) == 7

    iso_state = QSAState.allocate(pages=4, slots=3, device=torch.device("cpu"), isoindex_config=cfg)
    assert iso_state.uses_isoindex is True
    assert iso_state.compressed_k_cache is None
    assert all(getattr(iso_state, f) is not None for f in iso_state.__dataclass_fields__)
    assert iso_state.primary_selector_tensor is iso_state.isoindex_msb
    sel_bytes = iso_state.isoindex_msb.nbytes + iso_state.isoindex_scale.nbytes + iso_state.isoindex_lsb.nbytes
    assert sel_bytes == 4 * expected_sel_bytes

    resized = iso_state.resize_pages_for_preparation(8)
    assert resized.uses_isoindex is True
    assert resized.isoindex_msb.shape[0] == 8
    assert resized.isoindex_scale.shape[0] == 8
    assert resized.isoindex_lsb.shape[0] == 8
    assert resized.raw_k_ring.data_ptr() == iso_state.raw_k_ring.data_ptr()

    ranges = disposable_ranges(cache={3: resized})
    assert len(ranges) >= 1

    # HybridStateLayout with and without IsoIndex
    for geom in (QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY):
        bf16_layout = HybridStateLayout.build(speculative_tokens=7, world_size=1, geometry=geom)
        iso_layout = HybridStateLayout.build(speculative_tokens=7, world_size=1, geometry=geom, isoindex_config=cfg)
        iso_names = {r.name for r in iso_layout.regions}
        first_qsa = geom.qsa_layers[0]
        assert f"qsa.{first_qsa}.boundary_isoindex_msb" in iso_names
        assert f"qsa.{first_qsa}.boundary_isoindex_scale" in iso_names
        assert f"qsa.{first_qsa}.boundary_isoindex_lsb" in iso_names
        assert f"qsa.{first_qsa}.boundary_selector" not in iso_names
        assert "draft_boundary_isoindex_msb_extra" in iso_names
        assert iso_layout.row_bytes < bf16_layout.row_bytes


def test_identity_separates_isoindex_configs():
    """Core build identity changes cleanly whenever IsoIndex enablement, preset, or epsilon changes."""
    manifest = SimpleNamespace(
        geometry=QWEN4_35B_GEOMETRY,
        headers_sha256="a" * 64,
        metadata_sha256={"config.json": "b" * 64},
    )
    id_off = _identity(manifest, config=PreparationConfig(parameters=Qwen4Parameters()))
    id_bal = _identity(manifest, config=PreparationConfig(parameters=Qwen4Parameters(isoindex=IsoIndexParameters(enabled=True))))
    id_fast = _identity(manifest, config=PreparationConfig(parameters=Qwen4Parameters(isoindex=IsoIndexParameters(enabled=True, preset="fast"))))
    id_eps = _identity(manifest, config=PreparationConfig(parameters=Qwen4Parameters(isoindex=IsoIndexParameters(enabled=True, epsilon=0.04))))
    assert len({id_off, id_bal, id_fast, id_eps}) == 4


def test_isoindex_runtime_per_layer_gauge_cpu(tmp_path, monkeypatch):
    """IsoIndexRuntime loads per-layer calibrated gauges via gauge_for_layer without TypeError."""
    from hyperflare_recipes.recipes.qwen38.isoindex import IsoIndexRuntime

    pt_path = tmp_path / "bures_per_layer.pt"
    eye = torch.eye(64, dtype=torch.float32)
    ones = torch.ones(64, dtype=torch.float32)
    rad = torch.ones(128, dtype=torch.float32)
    torch.save(
        {
            "layer.3.mu_k_nope": torch.full((64,), 0.25, dtype=torch.float32),
            "layer.3.gq_rope": ones,
            "layer.3.GQ_nope": eye,
            "layer.3.gk_rope": ones,
            "layer.3.GK_nope": eye,
            "layer.3.rad128": rad,
            "layer.7.mu_k_nope": torch.full((64,), 0.5, dtype=torch.float32),
            "layer.7.gq_rope": ones * 2.0,
            "layer.7.GQ_nope": eye,
            "layer.7.gk_rope": ones * 0.5,
            "layer.7.GK_nope": eye,
            "layer.7.rad128": -rad,
        },
        pt_path,
    )
    from b12x.attention.isoindex import api as isoindex_api

    fake_ws = SimpleNamespace(max_batch=4, max_groups=64, max_batch_groups=256)
    monkeypatch.setattr(b12x_isoindex, "allocate_workspace", lambda **kwargs: fake_ws)
    monkeypatch.setattr(
        isoindex_api,
        "_qsa_mod",
        lambda: SimpleNamespace(IsoIndexGauge=lambda **kw: SimpleNamespace(**kw)),
    )
    cfg = b12x_isoindex.resolve_isoindex_config("balanced", page_size_groups=16)
    # Must NOT require layer.0 (GDN layer); QSA layers start at 3.
    runtime = IsoIndexRuntime.allocate(
        config=cfg, max_batch=4, max_seq_len=256, device=torch.device("cpu"), gauge_path=str(pt_path)
    )
    g3 = runtime.gauge_for_layer(3)
    g7 = runtime.gauge_for_layer(7)
    assert float(g3.mu_k_nope[0].item()) == pytest.approx(0.25)
    assert float(g7.mu_k_nope[0].item()) == pytest.approx(0.5)
    assert float(g7.rad128[0].item()) == -1.0


@pytest.mark.skipif(not b12x_isoindex.is_supported(), reason="SM120/SM121 + CuTeDSL required")
def test_qwen38_isoindex_runtime_and_functional_qsa_sm120():
    """Live SM120 GPU verification of IsoIndexRuntime + QSAState + FunctionalIsoIndexQSA + CUDAGraph."""
    from hyperflare_recipes.recipes.qwen38.isoindex import FunctionalIsoIndexQSA, IsoIndexRuntime

    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(42)
    cfg = b12x_isoindex.resolve_isoindex_config(preset="balanced", page_size_groups=16)
    runtime = IsoIndexRuntime.allocate(config=cfg, max_batch=4, max_seq_len=8192, device=dev)

    B = 2
    num_pages_per_req = 128  # 8192 tokens -> 2048 groups (> 512)
    total_pages = B * num_pages_per_req
    state = QSAState.allocate(pages=total_pages, slots=B + 1, device=dev, page_size=64, kv_heads=2, isoindex_config=cfg)

    # Pre-populate main KV and IsoIndex selector pages
    state.main_k_cache.copy_(torch.randn((total_pages, 64, 2, 256), device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn))
    state.main_v_cache.copy_(torch.randn((total_pages, 64, 2, 256), device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn))
    pool = b12x_isoindex.pool_from_tensors(state.isoindex_msb, state.isoindex_scale, state.isoindex_lsb)
    k_comp = torch.randn((total_pages * 16, 128), device=dev, dtype=torch.bfloat16) * 0.5
    b12x_isoindex.pack_groups(
        pool=pool,
        ws=runtime.workspace,
        gauge=runtime.gauge,
        k_in=k_comp,
        slot_mapping=torch.arange(total_pages * 16, device=dev, dtype=torch.int32),
        from_raw=False,
    )

    dummy_attn = SimpleNamespace(
        tokens=B,
        q_heads=16,
        kv_heads=2,
        cache_only=False,
        sparse=None,
        module=SimpleNamespace(config=SimpleNamespace(rms_norm_eps=1e-6)),
    )
    fn = FunctionalIsoIndexQSA(dummy_attn, runtime, max_batch=B)

    bt = torch.arange(total_pages, device=dev, dtype=torch.int32).view(B, num_pages_per_req).contiguous()
    output = torch.zeros((B, 16, 256), device=dev, dtype=torch.bfloat16)
    selected = torch.full((B, 2051), -1, device=dev, dtype=torch.int32)
    bindings = {
        "main_k_cache": state.main_k_cache,
        "main_v_cache": state.main_v_cache,
        "isoindex_msb": state.isoindex_msb,
        "isoindex_scale": state.isoindex_scale,
        "isoindex_lsb": state.isoindex_lsb,
        "raw_k_ring": state.raw_k_ring,
        "raw_logical_positions": state.raw_logical_positions,
        "raw_rope_positions": state.raw_rope_positions,
        "raw_interval_start_positions": state.raw_interval_start_positions,
        "main_block_table": bt,
        "compressed_block_table": bt,
        "raw_state_slot_ids": torch.arange(B, device=dev, dtype=torch.int64),
        "index_q_norm_weight": torch.ones((128,), device=dev, dtype=torch.float32),
        "index_k_norm_weight": torch.ones((128,), device=dev, dtype=torch.float32),
        "rope_cos": torch.ones((8200, 32), device=dev, dtype=torch.float32),
        "rope_sin": torch.zeros((8200, 32), device=dev, dtype=torch.float32),
        "k_descale": torch.ones((1,), device=dev, dtype=torch.float32),
        "v_descale": torch.ones((1,), device=dev, dtype=torch.float32),
        "output": output,
        "selected_positions": selected,
    }
    q_pos = torch.full((B,), 8191, device=dev, dtype=torch.int64)
    dynamic = {
        "query": torch.randn((B, 16, 256), device=dev, dtype=torch.bfloat16) * 0.5,
        "index_query": torch.randn((B, 4, 128), device=dev, dtype=torch.bfloat16) * 0.5,
        "raw_index_key": torch.randn((B, 128), device=dev, dtype=torch.bfloat16) * 0.5,
        "request_ids": torch.arange(B, device=dev, dtype=torch.int64),
        "query_positions": q_pos,
        "rope_positions": q_pos.unsqueeze(-1).expand(B, 3).contiguous(),
        "sequence_lengths": torch.full((B,), 8192, device=dev, dtype=torch.int32),
        "query_start_loc": torch.arange(B + 1, device=dev, dtype=torch.int64),
        "num_accepted_tokens": torch.zeros((B,), device=dev, dtype=torch.int32),
        "is_prefilling": torch.zeros((B,), device=dev, dtype=torch.bool),
    }
    source = torch.empty((B, 2048), device=dev, dtype=torch.bfloat16)
    ws_dummy = torch.empty((0,), device=dev, dtype=torch.uint8)

    fn.warmup(bindings, dynamic)
    torch.cuda.synchronize()
    assert torch.isfinite(output).all()
    assert output.abs().max().item() > 0.0

    eager_out = output.clone()
    output.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn(source, bindings, dynamic, ws_dummy)
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(output.float(), eager_out.float(), atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not b12x_isoindex.is_supported(), reason="SM120/SM121 + CuTeDSL required")
def test_qwen38_prepared_attention_rebind_and_checkpoint_caches_sm120():
    """Verify full PreparedAttention + PreparationSession + rebind + PreparedCheckpointCaches + CUDAGraph on SM120."""
    from dataclasses import replace as dc_replace
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.qwen38.attention import (
        PreparedAttention,
        QSAMetadata,
        QSAScratch,
        RotaryTables,
    )
    from hyperflare_recipes.recipes.qwen38.isoindex import IsoIndexRuntime
    from hyperflare_recipes.recipes.qwen38.state import (
        COPY,
        HybridStatePool,
        PreparedCheckpointCaches,
        StateTransferMetadata,
    )

    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(2026)
    cfg = b12x_isoindex.resolve_isoindex_config(preset="balanced", page_size_groups=16)

    B = 2
    context = 512
    q_heads, kv_heads, hidden_size = 16, 2, 2048
    runtime = IsoIndexRuntime.allocate(config=cfg, max_batch=B, max_seq_len=context, device=dev)
    rotary_cfg = SimpleNamespace(
        head_dim=256,
        rope_parameters={
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "rope_theta": 10000000,
            "rope_type": "default",
        },
    )
    rotary = dc_replace(RotaryTables.allocate(rotary_cfg, context, dev), isoindex_runtime=runtime)
    state = QSAState.allocate(pages=2, slots=B + 1, device=dev, page_size=64, kv_heads=kv_heads, isoindex_config=cfg)
    metadata = QSAMetadata.allocate(tokens=B, batch=B, context=context, device=dev, page_size=64)
    scratch = QSAScratch.allocate(B, dev, q_heads=q_heads, kv_heads=kv_heads, hidden_size=hidden_size)
    source = torch.randn((B, hidden_size), device=dev, dtype=torch.bfloat16) * 0.1

    q_norm = torch.nn.RMSNorm(256, eps=1e-6, device=dev, dtype=torch.bfloat16)
    k_norm = torch.nn.RMSNorm(256, eps=1e-6, device=dev, dtype=torch.bfloat16)
    idx_q_norm = SimpleNamespace(weight=torch.ones((128,), device=dev, dtype=torch.bfloat16))
    idx_k_norm = SimpleNamespace(weight=torch.ones((128,), device=dev, dtype=torch.bfloat16))
    module = SimpleNamespace(
        q_norm=q_norm,
        k_norm=k_norm,
        indexer=SimpleNamespace(q_layernorm=idx_q_norm, k_layernorm=idx_k_norm),
        config=SimpleNamespace(rms_norm_eps=1e-6),
    )
    qkv_out_dim = q_heads * 512 + 2 * kv_heads * 256
    weights = {
        "qkv_proj": torch.randn((qkv_out_dim, hidden_size), device=dev, dtype=torch.bfloat16) * 0.02,
        "indexer.index_qk_proj": torch.randn((640, hidden_size), device=dev, dtype=torch.bfloat16) * 0.02,
        "o_proj": torch.randn((hidden_size, q_heads * 256), device=dev, dtype=torch.bfloat16) * 0.02,
    }
    arena = ScratchArena(dev, overlap=False)
    with PreparationSession(device=dev) as session:
        attn = PreparedAttention(
            module,
            weights,
            source,
            scratch,
            state,
            metadata,
            rotary,
            session=session,
            name="layer3.qsa",
            workspace=arena,
            projection_workspace=arena,
            max_cache_pages=16,
        )
        attn.functional(session=session)
    assert attn.plan is None
    assert attn.workspace_bytes == 0

    # Rebind to larger Helios-sized page pool before CUDAGraph capture
    final_state = state.resize_pages_for_preparation(16)
    attn.rebind_pages_for_preparation(final_state)
    assert attn.state is final_state

    # Activate 2 requests and run eager + CUDAGraph replay
    metadata.main_block_table[0, :8] = torch.arange(0, 8, device=dev, dtype=torch.int32)
    metadata.main_block_table[1, :8] = torch.arange(8, 16, device=dev, dtype=torch.int32)
    metadata.compressed_block_table.copy_(metadata.main_block_table)
    metadata.raw_state_slot_ids[:] = torch.tensor([0, 1], device=dev, dtype=torch.int64)
    metadata.request_ids[:] = torch.tensor([0, 1], device=dev, dtype=torch.int64)
    metadata.query_positions[:] = torch.tensor([3, 3], device=dev, dtype=torch.int64)
    metadata.rope_positions[:] = 3
    metadata.sequence_lengths[:] = torch.tensor([4, 4], device=dev, dtype=torch.int32)
    metadata.query_start_loc[:] = torch.tensor([0, 1, 2], device=dev, dtype=torch.int64)
    metadata.slot_mapping[:] = torch.tensor([3, 8 * 64 + 3], device=dev, dtype=torch.int64)

    out_eager = attn(source, metadata)
    torch.cuda.synchronize()
    assert tuple(out_eager.shape) == (B, hidden_size)
    assert torch.isfinite(out_eager).all()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_cg = attn(source, metadata)
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(out_cg).all()
    assert torch.allclose(out_cg.float(), out_eager.float(), atol=5e-2, rtol=5e-2)

    # Verify PreparedCheckpointCaches saves/restores IsoIndex boundary pages cleanly
    pool = HybridStatePool.allocate(4, dev, speculative_tokens=0, world_size=1, geometry=QWEN4_35B_GEOMETRY, isoindex_config=cfg)
    qsa_states = tuple(
        QSAState.allocate(pages=4, slots=3, device=dev, page_size=64, kv_heads=kv_heads, isoindex_config=cfg)
        for _ in QWEN4_35B_GEOMETRY.qsa_layers
    )
    qsa_states[0].isoindex_msb[0].fill_(0xA5)
    qsa_states[0].isoindex_scale[0].fill_(1.5)
    qsa_states[0].isoindex_lsb[0].fill_(0x3C)
    tables = torch.full((2, 4), -1, device=dev, dtype=torch.int32)
    tables[0, 0] = 0
    tables[1, 0] = 1
    transfer = StateTransferMetadata.allocate(2, dev)
    transfer.source_slots[0] = 1
    transfer.destination_slots[0] = 2
    transfer.operation[0] = COPY
    transfer.expected_consumed[0] = 16
    transfer.num_ops[0] = 1
    transfer.request_slots[0] = 0
    transfer.qsa_slots[0] = -1  # snapshot (save live page 0 -> snapshot row 2)
    state_rows = torch.tensor([1, 2], device=dev, dtype=torch.int64)
    ckpt = PreparedCheckpointCaches(pool, transfer, qsa_states, tables, state_rows=state_rows)
    ckpt()
    torch.cuda.synchronize()
    # Now restore from snapshot row 2 -> live request slot 1 (using page 1)
    qsa_states[0].isoindex_msb[1].zero_()
    qsa_states[0].isoindex_scale[1].zero_()
    qsa_states[0].isoindex_lsb[1].zero_()
    transfer.source_slots[0] = 2
    transfer.destination_slots[0] = 1
    transfer.request_slots[0] = 1
    transfer.qsa_slots[0] = 1  # restore (copy snapshot row 2 -> live page 1)
    ckpt()
    torch.cuda.synchronize()
    assert torch.equal(qsa_states[0].isoindex_msb[1], qsa_states[0].isoindex_msb[0])
    assert torch.equal(qsa_states[0].isoindex_scale[1], qsa_states[0].isoindex_scale[0])
    assert torch.equal(qsa_states[0].isoindex_lsb[1], qsa_states[0].isoindex_lsb[0])
