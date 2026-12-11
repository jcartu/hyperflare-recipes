# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and contract tests for DeepSeek-V4.1 Flash multi-LoRA integration."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.lora import load_lora_bank
from hyperflare_recipes.components.mlp import PreparedMLP
from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import bootstrap
from hyperflare_recipes.recipes.deepseek41.attention import AttentionScratch, PreparedAttention
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, _preparation_identities
from hyperflare_recipes.recipes.deepseek41.config import TEXT_GEOMETRY
from hyperflare_recipes.recipes.deepseek41.contract import prepare as prepare_contract
from hyperflare_recipes.recipes.deepseek41.decoder import deepseek41_lora_sites
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from ignition.parameters import EXPLICIT_FLAGS_ATTR, ParameterContext, ParameterScope
from tests.lora_adapters import write_q_proj_adapters



def test_deepseek41_lora_sites_geometry_and_tp_sharding() -> None:
    sites_default = deepseek41_lora_sites(TEXT_GEOMETRY, TensorParallelShard(rank=0, world_size=4))
    assert len(sites_default) == 40 * 7
    assert not any(".experts." in s.module for s in sites_default)

    layer0 = {s.module: s for s in sites_default if s.layer == 0}
    assert layer0["self_attn.q_a_proj"].full_in_features == 5120
    assert layer0["self_attn.q_a_proj"].full_out_features == 1280
    assert layer0["self_attn.q_a_proj"].parallelism == "replicated"
    assert layer0["self_attn.kv_a_proj_with_mqa"].full_in_features == 5120
    assert layer0["self_attn.kv_a_proj_with_mqa"].full_out_features == 512
    assert layer0["self_attn.kv_a_proj_with_mqa"].parallelism == "replicated"
    assert layer0["self_attn.q_b_proj"].full_in_features == 1280
    assert layer0["self_attn.q_b_proj"].full_out_features == 64 * 512
    assert layer0["self_attn.q_b_proj"].parallelism == "column"
    assert layer0["self_attn.o_proj"].full_in_features == 64 * 512
    assert layer0["self_attn.o_proj"].full_out_features == 5120
    assert layer0["self_attn.o_proj"].parallelism == "row"
    assert layer0["mlp.shared_experts.gate_proj"].parallelism == "column"
    assert layer0["mlp.shared_experts.up_proj"].parallelism == "column"
    assert layer0["mlp.shared_experts.down_proj"].parallelism == "row"
    assert layer0["self_attn.q_b_proj"].out_features == (64 * 512) // 4
    assert layer0["self_attn.o_proj"].in_features == (64 * 512) // 4
    assert layer0["mlp.shared_experts.gate_proj"].out_features == 2304 // 4
    assert layer0["mlp.shared_experts.down_proj"].in_features == 2304 // 4


@pytest.mark.parametrize("world", [1, 2, 3, 4, 6])
def test_deepseek41_adapter_features_match_rank_weights(tmp_path, world):
    # Physical attention partitions own whole groups of eight heads; the adapter file has no padding.
    widths = {
        "self_attn.q_b_proj": (1280, 32768),
        "self_attn.o_proj": (32768, 5120),
        "self_attn.q_a_proj": (5120, 1280),
        "self_attn.kv_a_proj_with_mqa": (5120, 512),
        "mlp.shared_experts.gate_proj": (5120, 2304),
        "mlp.shared_experts.up_proj": (5120, 2304),
        "mlp.shared_experts.down_proj": (2304, 5120),
    }
    tensors = {}
    for module, (n_in, n_out) in widths.items():
        prefix = f"layers.0.{module}"
        tensors[prefix + ".lora_A.weight"] = (torch.arange(n_in) % 97 + 1).float()[None, :]
        tensors[prefix + ".lora_B.weight"] = (torch.arange(n_out) % 89 + 1).float()[:, None]
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 2}))
    save_file(tensors, tmp_path / "adapter_model.safetensors")

    scratch = AttentionScratch.allocate(1, world, torch.device("cpu"))
    attn_width = scratch.query.numel()
    assert scratch.attended.numel() == attn_width
    for rank in range(world):
        shard = TensorParallelShard(rank, world)
        bank = load_lora_bank([tmp_path], deepseek41_lora_sites(TEXT_GEOMETRY, shard), shard=shard)
        for module in widths:
            a, bt = bank.adapters[0].weights[0, module]
            prefix = f"layers.0.{module}"
            want_a = tensors[prefix + ".lora_A.weight"][0]
            assert bank.adapters[0].scaling == 2.0
            want_b = tensors[prefix + ".lora_B.weight"][:, 0]
            if module in ("self_attn.q_b_proj", "self_attn.o_proj"):
                # Base wq_b rows and grouped wo input heads have the same zero-filled tail.
                pad = (0, world * attn_width - 32768)
                if module == "self_attn.q_b_proj":
                    want_b = torch.nn.functional.pad(want_b, pad).view(world, attn_width)[rank]
                else:
                    want_a = torch.nn.functional.pad(want_a, pad).view(world, attn_width)[rank]
            elif module.startswith("mlp."):
                lo, hi = shard.partition(2304, alignment=32)
                if module.endswith(".down_proj"):
                    want_a = want_a[lo:hi]
                else:
                    want_b = want_b[lo:hi]
            assert torch.equal(a[0], want_a)
            assert torch.equal(bt[0], want_b)
            assert not a[1:].count_nonzero() and not bt[1:].count_nonzero()


@pytest.mark.parametrize(("change", "error"), [
    ({"num_attention_heads": 63}, "whole output groups"),
    ({"moe_intermediate_size": 2303}, "aligned rank partitions"),
    ({"moe_intermediate_size": 2307}, "aligned rank partitions"),
])
def test_deepseek41_lora_rejects_indivisible_geometry(change, error):
    with pytest.raises(ValueError, match=error):
        deepseek41_lora_sites({**TEXT_GEOMETRY, **change}, TensorParallelShard(0, 3))


@pytest.mark.parametrize(("invalid", "error"), [
    ("padded_checkpoint", "LoRA shape mismatch"),
    ("missing_B", "missing lora_A or lora_B"),
    ("routed_expert", "not a supported injection site"),
])
def test_deepseek41_lora_rejects_invalid_pair_even_on_padding_only_rank(tmp_path, invalid, error):
    prefix = "layers.0.self_attn.q_b_proj."
    tensors = {prefix + "lora_A.weight": torch.ones(1, 1280),
               prefix + "lora_B.weight": torch.ones(32768, 1)}
    if invalid == "padded_checkpoint":
        tensors[prefix + "lora_B.weight"] = torch.ones(49152, 1)
    elif invalid == "missing_B":
        del tensors[prefix + "lora_B.weight"]
    else:
        tensors["layers.0.mlp.experts.0.down_proj.lora_A.weight"] = torch.ones(1, 2304)
        tensors["layers.0.mlp.experts.0.down_proj.lora_B.weight"] = torch.ones(5120, 1)
    (tmp_path / "adapter_config.json").write_text('{"r": 1}')
    save_file(tensors, tmp_path / "adapter_model.safetensors")
    shard = TensorParallelShard(5, 6)
    with pytest.raises(ValueError, match=error):
        load_lora_bank([tmp_path], deepseek41_lora_sites(TEXT_GEOMETRY, shard), shard=shard)


def test_deepseek41_slot_capacity_separates_core_and_forward_cache_only(tmp_path):
    tuning = {"lora_bank_sha256": "same-bank", "world_size": 3}
    tiered_moe = {"offload": "enabled"}
    lora = replace(DeepSeek41Parameters().lora, adapters=write_q_proj_adapters(tmp_path, 3))
    def identities(slots):
        return _preparation_identities(tuning, tiered_moe, replace(lora, device_slots=slots))

    assert identities(0) == identities(3)
    resident, one_slot, two_slots = (identities(n) for n in (0, 1, 2))
    assert resident[0] == one_slot[0] == two_slots[0]
    assert len({resident[1], one_slot[1], two_slots[1]}) == 3
    assert resident[2] != one_slot[2] != two_slots[2]
    assert _preparation_identities({}, tiered_moe, DeepSeek41Parameters().lora)[2] == tiered_moe


def _parse_ds41_params(argv: list[str]) -> DeepSeek41Parameters:
    parser = argparse.ArgumentParser()
    base = DeepSeek41Parameters()
    ctx = ParameterContext()
    base.add_arguments(parser, ctx)
    ns = parser.parse_args(argv)
    explicit = set()
    if "--lora" in argv:
        explicit.add("lora_adapters")
    if "--lora-device-slots" in argv:
        explicit.add("lora_device_slots")
    if "--row-shard-prefill" in argv:
        explicit.add("row_shard_prefill")
    setattr(ns, EXPLICIT_FLAGS_ATTR, explicit)
    return base.resolve(ns, None, "test", ctx)


def test_deepseek41_parameters_cli_and_target_weight_scope_invariance(tmp_path) -> None:
    base = DeepSeek41Parameters()
    paths = [tmp_path / name for name in ("code", "math")]
    for i, path in enumerate(paths, 1):
        path.mkdir()
        (path / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": i}))
        save_file({"layers.0.self_attn.q_a_proj.lora_A.weight": torch.ones(1, 5120),
                   "layers.0.self_attn.q_a_proj.lora_B.weight": torch.ones(1280, 1)},
                  path / "adapter_model.safetensors")
    with_lora = _parse_ds41_params([
        "--lora", str(paths[0]), "--lora", str(paths[1]),
        "--lora-device-slots", "2",
    ])
    assert base.lora.adapters == ()
    assert with_lora.lora.adapters == tuple(map(str, paths))
    assert with_lora.lora.device_slots == 2

    ctx = ParameterContext()
    base_manifest = base.manifest_parameters(ctx)
    shard = TensorParallelShard(0, 1)
    bank = with_lora.lora.load_bank(deepseek41_lora_sites(TEXT_GEOMETRY, shard), shard=shard)
    lora_manifest = with_lora.manifest_parameters(ctx)

    # TARGET_WEIGHT manifest keys/values MUST remain identical with vs without --lora (including minimal config fixtures omitting q_lora_rank)
    base_tw = [(k, v) for k, scope, v in base_manifest if scope == ParameterScope.TARGET_WEIGHT]
    lora_tw = [(k, v) for k, scope, v in lora_manifest if scope == ParameterScope.TARGET_WEIGHT]
    assert lora_tw == base_tw

    lora_combine = {k: v for k, scope, v in lora_manifest if scope == ParameterScope.COMBINE}
    assert lora_combine["lora.adapter_count"] == 2
    assert lora_combine["lora.member_sha256"] == tuple(adapter.sha256 for adapter in bank.adapters)
    deployment = {k: v for k, scope, v in lora_manifest if scope == ParameterScope.DEPLOYMENT}
    assert deployment["lora.device_slots"] == 2
    assert deployment["lora.tiered"] is False


def test_deepseek41_preparation_config_lora_validation(tmp_path) -> None:
    paths = write_q_proj_adapters(tmp_path, 10)
    bank_args = [arg for path in paths for arg in ("--lora", path)]
    base_kw = dict(
        devices=(0, 1, 2, 3),
        context=4096,
    )
    # Valid resident config
    p_res = replace(_parse_ds41_params(bank_args[:4]), max_concurrency=8, prefill_chunk=1024)
    cfg_res = PreparationConfig(parameters=p_res, **base_kw)
    assert cfg_res.lora_adapters == paths[:2]
    assert cfg_res.lora_device_slots == 0

    # Valid tiered config (slots >= min(max_active=8, adapters=10) == 8)
    p_tiered = replace(
        _parse_ds41_params([*bank_args, "--lora-device-slots", "8"]),
        max_concurrency=8, prefill_chunk=1024,
    )
    cfg_tiered = PreparationConfig(parameters=p_tiered, **base_kw)
    assert cfg_tiered.lora_device_slots == 8

    # Invalid tiered config: slots < min(max_active, adapters)
    p_bad_slots = replace(
        _parse_ds41_params([*bank_args, "--lora-device-slots", "4"]),
        max_concurrency=8, prefill_chunk=1024,
    )
    with pytest.raises(ValueError, match="--lora-device-slots"):
        PreparationConfig(parameters=p_bad_slots, **base_kw)

    # Invalid combination: --lora with --row-shard-prefill
    p_rs = replace(_parse_ds41_params([*bank_args[:2], "--row-shard-prefill"]), max_concurrency=8, prefill_chunk=1024)
    with pytest.raises(ValueError, match="--lora cannot accompany --row-shard-prefill"):
        PreparationConfig(parameters=p_rs, **base_kw)


@pytest.mark.parametrize(("slots", "remote", "transport"), [
    (0, False, "dma"), (2, False, "dma"), (1, False, "pcie"), (1, True, "roce"),
])
def test_prefill_transport_for_adapter_bank(monkeypatch, tmp_path, slots, remote, transport):
    params = DeepSeek41Parameters()
    config = PreparationConfig(
        devices=(0,) * 4 if remote else (0, 1, 2, 3),
        hosts=("a", "b", "c", "d") if remote else None,
        parameters=replace(params, max_concurrency=1, prefill_chunk=4096, speculation=None,
                           lora=replace(params.lora, adapters=write_q_proj_adapters(tmp_path, 2), device_slots=slots)),
    )
    dma, roce = object(), object()
    def create_dma(*args, **kwargs):
        assert transport == "dma"
        return dma

    monkeypatch.setattr(bootstrap, "create_dma_all_reduce_runtime", create_dma)
    monkeypatch.setattr(bootstrap, "create_roce_runtime", lambda *args, **kwargs: roce)
    monkeypatch.setattr(bootstrap, "create_all_reduce_runtime", lambda *args, max_tokens, **kwargs: max_tokens)
    monkeypatch.setattr(bootstrap, "create_all_gather_runtime", lambda *args, **kwargs: object())
    collective, prefill, *_ = bootstrap._collective_runtimes(
        config, None, torch.device("cpu"), coordinator=SimpleNamespace(spans_hosts=remote),
        core_storage=SimpleNamespace(peer_storage=None), verification_samples=1,
    )
    if transport == "roce":
        assert collective is prefill is roce
    elif transport == "dma":
        assert prefill is dma
    else:
        assert prefill is None
        assert collective >= config.prefill_chunk_size


def test_deepseek41_contract_zero_impact_and_lora_binding() -> None:
    @dataclass(frozen=True)
    class _Region:
        offset: int
        nbytes: int

    class _Layout:
        row_bytes = 64

        def region(self, name: str) -> _Region:
            return _Region(offset=0, nbytes=8)

    pool = SimpleNamespace(
        pages={},
        layout=_Layout(),
        config=SimpleNamespace(text={"compress_ratios": [0] * 40}),
    )
    inputs_base = BatchInputs.allocate(16, 4, torch.device("cpu"), capacity=4, steering=False, lora=False)
    inputs_lora = BatchInputs.allocate(16, 4, torch.device("cpu"), capacity=4, steering=False, lora=True)
    assert "lora_adapters" not in inputs_base.buffers()
    assert "lora_scales" not in inputs_base.buffers()
    assert "lora_adapters" in inputs_lora.buffers()
    assert "lora_scales" in inputs_lora.buffers()

    common_buffers = {
        "state_pool": torch.zeros((8, 64), dtype=torch.uint8),
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
        "sampling_grammar_mask": torch.zeros((4, 8), dtype=torch.int32),
    }
    base_bufs = {**inputs_base.buffers(), **common_buffers}
    lora_bufs = {**inputs_lora.buffers(), **common_buffers}

    sig_base = {
        "decode4": GraphSignature("decode", 4, 1, (*inputs_base.buffers(), "sampling_grammar_mask")),
        "resume4": GraphSignature("resume", 4, 1, ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", "sampling_grammar_mask")),
    }
    sig_lora = {
        "decode4": GraphSignature("decode", 4, 1, (*inputs_lora.buffers(), "sampling_grammar_mask")),
        "resume4": GraphSignature("resume", 4, 1, ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", "lora_adapters", "lora_scales", "sampling_grammar_mask")),
    }

    c_base = prepare_contract(sig_base, base_bufs, pool, page_tokens=128, draft_lag=None, lora_adapters=0)
    c_lora = prepare_contract(sig_lora, lora_bufs, pool, page_tokens=128, draft_lag=None, lora_adapters=3)

    assert c_base.get("core_parameters", []) == []
    lora_params = {p["name"]: p for p in c_lora["core_parameters"]}
    assert set(lora_params) == {"lora_adapter", "lora_scale"}
    assert lora_params["lora_adapter"]["range"] == {"min": 0.0, "max": 3.0}
    assert lora_params["lora_scale"]["range"] == {"min": 0.0, "max": 2.0}


def test_lora_prefill_retains_bf16_attention_heads(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import attention
    from tests.recipes.test_deepseek41_fused_mxfp8_wo import _fake_wo_weights, _patch_cuda_arch

    _patch_cuda_arch(monkeypatch)
    monkeypatch.setattr(attention, "supports_fused_mxfp8_wo", lambda: True)
    prefill = dict(mode="prefill", mla_tokens=64, heads=16, output_weight=_fake_wo_weights(groups=2),
                   angles=SimpleNamespace(split=True), device=torch.device("cuda", 0))
    assert attention._supports_fused_mxfp8_wo(**prefill, has_o_proj_lora=False)
    assert not attention._supports_fused_mxfp8_wo(**prefill, has_o_proj_lora=True)


def test_deepseek41_suffix_and_attention_mlp_lora_wiring() -> None:
    # 1. Metadata + PreparedDecoderSuffix propagation (zero impact when disabled, carried when enabled)
    m_off = Metadata.allocate(256, 1, 4, torch.device("cpu"), lora=False)
    assert m_off.lora_adapters is None and m_off.lora_scales is None
    suf_off = PreparedDecoderSuffix(m_off, window=128)
    assert suf_off.metadata.lora_adapters is None

    m_on = Metadata.allocate(256, 1, 4, torch.device("cpu"), lora=True)
    m_on.lengths.fill_(200)
    m_on.positions.copy_(torch.arange(256))
    m_on.lora_adapters.fill_(2.0)
    m_on.lora_scales.fill_(0.75)
    suf_on = PreparedDecoderSuffix(m_on, window=128)
    dec_suf = suf_on.begin(m_on)
    assert torch.equal(dec_suf.metadata.lora_adapters, m_on.lora_adapters)
    assert torch.equal(dec_suf.metadata.lora_scales, m_on.lora_scales)
    m_multi = Metadata.allocate(256, 2, 4, torch.device("cpu"), lora=True)
    with pytest.raises(ValueError, match="single-request"):
        suf_on.begin(m_multi)
    packed_rot = Metadata.pack(
        starts=torch.tensor([0, 4], dtype=torch.int64),
        lengths=torch.tensor([2, 2], dtype=torch.int32),
        state_rows=torch.tensor([1, 2], dtype=torch.int64),
        pages=torch.zeros((2, 4), dtype=torch.int32),
        tokens=torch.ones((2, 2), dtype=torch.int64),
        live_rows=torch.tensor(2, dtype=torch.int32),
        token_capacity=4,
        rotary_offset=torch.tensor([10, 20], dtype=torch.int64),
        lora_adapters=torch.tensor([1.0, 2.0], dtype=torch.float32),
        lora_scales=torch.tensor([0.5, 1.5], dtype=torch.float32),
    )
    assert packed_rot.rotary_positions is not None
    assert torch.equal(packed_rot.lora_adapters, torch.tensor([1.0, 2.0], dtype=torch.float32))
    assert torch.equal(packed_rot.lora_scales, torch.tensor([0.5, 1.5], dtype=torch.float32))

    # 2. PreparedAttention._project_q_b_with_rope applies q_b_proj LoRA BEFORE RoPE
    events: list[str] = []

    class _FakeRuntime:
        def has_site(self, layer, module):
            return True

        def apply_projection(self, ctx, layer, module, x, y, *, out_col_offset=0):
            events.append(f"lora:{layer}:{module}:{out_col_offset}")
            return y + 1.0

    class _FakeAngles:
        def apply(self, q, angles, inverse=False):
            events.append(f"rope:inv={inverse}")

    attn = object.__new__(PreparedAttention)
    attn.layer = 5
    attn.projections = {"q_b": lambda x: torch.zeros((2, 64), dtype=torch.bfloat16)}
    attn.q_b_fused_rope = True
    attn.q_b_dense_rope = True
    attn.query_shape = (2, 4, 16)
    attn.angles = _FakeAngles()

    fake_ctx = SimpleNamespace(runtime=_FakeRuntime())
    q_out = attn._project_q_b_with_rope(torch.zeros((2, 8), dtype=torch.bfloat16), None, lora_ctx=fake_ctx)
    assert events == ["lora:5:self_attn.q_b_proj:0", "rope:inv=False"]
    assert torch.all(q_out == 1.0)

    # 3. PreparedMLP.__call__ applies gate_proj (col 0), up_proj (col width), down_proj on intermediate
    mlp_events: list[str] = []

    class _FakeMLPRuntime:
        def apply_projection(self, ctx, layer, module, x, y, *, out_col_offset=0):
            mlp_events.append(f"{layer}:{module}:{out_col_offset}")
            return y

    mlp = object.__new__(PreparedMLP)
    mlp.fused_swiglu_down = None
    mlp._functional_layout = (None,) * 9
    mlp.up_projection = lambda x, **kw: torch.zeros((2, 16), dtype=torch.bfloat16)
    mlp.run_swiglu_functional = lambda gu: torch.zeros((2, 8), dtype=torch.bfloat16)
    mlp.down_projection = lambda inter: torch.zeros((2, 4), dtype=torch.bfloat16)

    mlp(
        torch.zeros((2, 4), dtype=torch.bfloat16),
        lora_ctx=SimpleNamespace(runtime=_FakeMLPRuntime()),
        lora_layer=3,
        lora_module_prefix="mlp.shared_experts",
    )
    assert mlp_events == [
        "3:mlp.shared_experts.gate_proj:0",
        "3:mlp.shared_experts.up_proj:8",
        "3:mlp.shared_experts.down_proj:0",
    ]
    mlp_fused = object.__new__(PreparedMLP)
    mlp_fused.fused_swiglu_down = lambda gu, residual=None: gu
    mlp_fused._functional_layout = (None,) * 9
    rt_with_down = SimpleNamespace(has_site=lambda layer, mod: mod.endswith(".down_proj"))
    with pytest.raises(RuntimeError, match="allow_fused_swiglu_down=False"):
        mlp_fused(
            torch.zeros((2, 4), dtype=torch.bfloat16),
            lora_ctx=SimpleNamespace(runtime=rt_with_down),
            lora_layer=3,
            lora_module_prefix="mlp.shared_experts",
        )


def test_deepseek41_lora_fast_path_gating_is_per_layer_and_per_subsystem(monkeypatch) -> None:
    """SF1: LoRA fast-path disablements must be scoped to the specific layer and subsystem."""
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.deepseek41 import attention, decoder
    from tests.recipes.test_deepseek41_fused_mxfp8_wo import _fake_wo_weights, _patch_cuda_arch

    _patch_cuda_arch(monkeypatch)
    monkeypatch.setattr(attention, "supports_fused_mxfp8_wo", lambda: True)

    class _FakeLoRARuntime:
        def __init__(self, sites: set[tuple[int, str]]):
            self._sites = sites
            self.applied: list[tuple[int, str]] = []

        def has_site(self, layer: int, module: str) -> bool:
            return (layer, module) in self._sites

        def has_any_site(self, layer: int, modules: tuple[str, ...]) -> bool:
            return any((layer, m) in self._sites for m in modules)

        def apply_projection(self, lora_ctx, layer: int, module: str, x, y, *, out_col_offset: int = 0):
            if (layer, module) in self._sites:
                self.applied.append((layer, module))
                return y + 1.0
            return y

    # Adapter targets ONLY q_b_proj on layer 0, o_proj on layer 2, and shared_experts.down_proj on layer 3.
    # Layer 1 has no LoRA sites at all.
    rt = _FakeLoRARuntime({
        (0, "self_attn.q_b_proj"),
        (2, "self_attn.o_proj"),
        (3, "mlp.shared_experts.down_proj"),
    })

    # Per-layer shared-expert gating matches _SHARED_EXPERT_LORA_SITES strictly.
    assert not rt.has_any_site(0, decoder._SHARED_EXPERT_LORA_SITES)
    assert not rt.has_any_site(1, decoder._SHARED_EXPERT_LORA_SITES)
    assert not rt.has_any_site(2, decoder._SHARED_EXPERT_LORA_SITES)
    assert rt.has_any_site(3, decoder._SHARED_EXPERT_LORA_SITES)

    # _supports_fused_mxfp8_wo disables ONLY when self_attn.o_proj is active on that layer.
    prefill_args = dict(
        mode="prefill",
        mla_tokens=64,
        heads=16,
        output_weight=_fake_wo_weights(groups=2),
        angles=SimpleNamespace(split=True),
        device=torch.device("cuda", 0),
    )
    assert attention._supports_fused_mxfp8_wo(**prefill_args, has_o_proj_lora=rt.has_site(0, "self_attn.o_proj"))
    assert attention._supports_fused_mxfp8_wo(**prefill_args, has_o_proj_lora=rt.has_site(1, "self_attn.o_proj"))
    assert not attention._supports_fused_mxfp8_wo(**prefill_args, has_o_proj_lora=rt.has_site(2, "self_attn.o_proj"))
    assert attention._supports_fused_mxfp8_wo(**prefill_args, has_o_proj_lora=rt.has_site(3, "self_attn.o_proj"))

    # _project_q_b_with_rope keeps fused RoPE on layers without self_attn.q_b_proj even when lora_ctx is present,
    # and falls back to unfused q_b + apply_projection + standalone angles.apply on layers with self_attn.q_b_proj.
    class _FakeAngles:
        def __init__(self):
            self.calls = 0

        def apply(self, tensor, layer_angles):
            self.calls += 1

    lora_ctx = SimpleNamespace(runtime=rt)
    query_low = torch.zeros((2, 16), dtype=torch.bfloat16)
    layer_angles = torch.zeros((2, 64), dtype=torch.bfloat16)

    fused_calls: list[int] = []
    orig_fused = attention.run_mxfp8_projection_rope

    def _fake_fused(q_b, q_low, ang, *, head_dim):
        fused_calls.append(head_dim)
        return torch.full((2, 8), 5.0, dtype=torch.bfloat16)

    attention.run_mxfp8_projection_rope = _fake_fused
    try:
        # Layer 3 (shared-expert LoRA only): fused q_b RoPE stays active!
        a3 = object.__new__(attention.PreparedAttention)
        a3.layer = 3
        a3.q_b_fused_rope = True
        a3.q_b_dense_rope = False
        a3.query_shape = (2, 1, 8)
        a3.angles = _FakeAngles()
        a3.projections = {"q_b": lambda x: torch.zeros((2, 8), dtype=torch.bfloat16)}
        out3 = a3._project_q_b_with_rope(query_low, layer_angles, lora_ctx=lora_ctx)
        assert fused_calls == [512]
        assert a3.angles.calls == 0
        assert torch.all(out3 == 5.0)

        # Layer 0 (q_b_proj LoRA): fused q_b RoPE bypassed, apply_projection + angles.apply run!
        a0 = object.__new__(attention.PreparedAttention)
        a0.layer = 0
        a0.q_b_fused_rope = True
        a0.q_b_dense_rope = False
        a0.query_shape = (2, 1, 8)
        a0.angles = _FakeAngles()
        a0.projections = {"q_b": lambda x: torch.zeros((2, 8), dtype=torch.bfloat16)}
        out0 = a0._project_q_b_with_rope(query_low, layer_angles, lora_ctx=lora_ctx)
        assert fused_calls == [512]  # unchanged
        assert a0.angles.calls == 1
        assert rt.applied == [(0, "self_attn.q_b_proj")]
        assert torch.all(out0 == 1.0)
    finally:
        attention.run_mxfp8_projection_rope = orig_fused



def test_deepseek41_lora_pipelined_full_carry_transition_and_row_shard_guard():
    """Verify PreparedLayer carry=True -> pipelined_attn=full (pipelined_attn_hc=False) and row-shard LoRA guards."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.deepseek41 import decoder

    def _build_layer(attn_hc):
        layer = object.__new__(decoder.PreparedLayer)
        layer.row_shard_dma = False
        layer.row_shard_roce = False
        layer.engram = None
        layer.half_tokens = 2
        layer.pipelined_attn = "full"
        layer.pipelined_attn_hc = False
        layer.pipelined_ffn = True
        layer.defer_mlp_b = False
        layer.post = None
        layer.has_image_mask = False
        layer.has_valid_tokens = False
        layer.steering = None
        layer.attention_hc = attn_hc
        layer.attention = SimpleNamespace(
            mode="prefill",
            init_window_cache=lambda meta, dev: "wc",
            run_half=lambda norm, *a, **kw: norm + 1.0,
            commit=lambda *a, **kw: None,
        )
        _cr = SimpleNamespace(
            start=lambda x, dependencies=(): ("pending", x),
            finish=lambda p, dep: p[1],
        )
        layer.cr_att_0 = _cr
        layer.cr_att_1 = _cr
        layer.cr_mlp_0 = _cr
        layer.cr_mlp_1 = _cr
        layer.ffn_hc = lambda att, res, post, comb, pre_mix, pre_out: (res, post, comb, att)
        layer.router_projection = lambda norm: norm
        layer.router = lambda logits, image_mask=None, **kw: SimpleNamespace(
            ids=logits, weights=logits, selected_logits=logits
        )
        layer.experts = lambda norm, *a, **kw: norm
        class _Shared:
            supports_residual = True

            def __call__(self, norm, residual=None):
                return norm if residual is None else norm + residual

        layer.shared = _Shared()
        return layer

    # Case 1: carry=True (4-tuple from a preceding non-pipelined LoRA layer) into
    # pipelined_attn="full", pipelined_attn_hc=False must slice all 4 incoming tensors per half.
    class _PostPreHC:
        operation = "post_pre"

        def __init__(self):
            self.calls = []

        def __call__(self, *inputs, pre_mix, pre_out):
            # Mirrors PreparedMHC.__call__ (components/mhc.py:196) indexing inputs[1] for post_pre.
            _ = inputs[0 if self.operation == "pre" else 1]
            self.calls.append((tuple(t.clone() for t in inputs), pre_mix.clone()))
            return inputs[1], inputs[2], inputs[3], inputs[0]

    hc_carry = _PostPreHC()
    layer_carry = _build_layer(hc_carry)
    out_t = torch.arange(16, dtype=torch.float32).view(4, 4)
    res_t = torch.arange(100, 116, dtype=torch.float32).view(4, 4)
    post_t = torch.arange(200, 216, dtype=torch.float32).view(4, 4)
    comb_t = torch.arange(300, 316, dtype=torch.float32).view(4, 4)
    pre_mix = torch.arange(400, 416, dtype=torch.float32).view(4, 4)
    next_incoming, next_mix, records, selection = layer_carry(
        (out_t, res_t, post_t, comb_t), pre_mix, SimpleNamespace(lengths=None), None, None
    )
    assert len(hc_carry.calls) == 2
    assert len(hc_carry.calls[0][0]) == 4 and len(hc_carry.calls[1][0]) == 4
    for idx, full in enumerate((out_t, res_t, post_t, comb_t)):
        assert torch.equal(hc_carry.calls[0][0][idx], full[:2])
        assert torch.equal(hc_carry.calls[1][0][idx], full[2:])
    assert torch.equal(hc_carry.calls[0][1], pre_mix[:2])
    assert torch.equal(hc_carry.calls[1][1], pre_mix[2:])
    assert len(next_incoming) == 4
    assert torch.equal(next_incoming[1], res_t)
    assert next_mix.shape == pre_mix.shape
    assert records == ("wc", None) and selection is None

    # Case 2: carry=False (1-tuple incoming) continues passing a 1-tuple slice per half.
    class _PreHC:
        operation = "pre"

        def __init__(self):
            self.calls = []

        def __call__(self, *inputs, pre_mix, pre_out):
            assert len(inputs) == 1
            self.calls.append(inputs[0].clone())
            return inputs[0], inputs[0], inputs[0], inputs[0]

    hc_pre = _PreHC()
    layer_pre = _build_layer(hc_pre)
    layer_pre((out_t,), pre_mix, SimpleNamespace(lengths=None), None, None)
    assert len(hc_pre.calls) == 2
    assert torch.equal(hc_pre.calls[0], out_t[:2])
    assert torch.equal(hc_pre.calls[1], out_t[2:])

    # Case 3: row-sharded DMA / RoCE prefill fail-closed when lora_ctx is supplied.
    dummy_layer = object.__new__(decoder.PreparedLayer)
    dummy_layer.row_shard_dma = True
    dummy_layer.row_shard_roce = False
    with pytest.raises(ValueError, match="row-sharded DMA prefill does not support LoRA"):
        dummy_layer((), None, None, None, None, lora_ctx=object())

    dummy_layer.row_shard_dma = False
    dummy_layer.row_shard_roce = True
    with pytest.raises(ValueError, match="row-sharded RoCE prefill does not support LoRA"):
        dummy_layer((), None, None, None, None, lora_ctx=object())
