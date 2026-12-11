# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for PEFT LoRA loading, TP sharding, slab packing, and CoreParameter contract."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import multiprocessing
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
from ignition.errors import UsageError
from ignition.parameters import EXPLICIT_FLAGS_ATTR, ParameterContext, ParameterScope
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.lora import (
    ALIGN_256,
    ALIGN_4K,
    LORA_ADAPTER_BUFFER,
    LORA_ADAPTER_PARAM,
    LORA_SCALE_BUFFER,
    LORA_SCALE_PARAM,
    LoRAParameters,
    LoRASiteSpec,
    LoRASlabLayout,
    align_rank,
    bind_lora_contract,
    load_lora_bank,
    pack_adapter_slab,
    resolve_token_lora,
    shard_lora_pair,
    write_lora_extents,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from tests.lora_adapters import write_peft_adapter, write_q_proj_adapters


@pytest.mark.parametrize(("slab_bytes", "expected_max"), [
    (2 << 20, 8 << 20),         # Four slabs already end on a host page.
    (33_423_360, 128 << 20),    # Four complete Qwen slabs need part of the final page.
    (4096, 2 << 20),            # A sub-page bank still needs one mapped page.
])
def test_async_transfer_host_ceiling(tmp_path, slab_bytes, expected_max):
    from types import SimpleNamespace
    from hyperflare_recipes.components.lora.runtime import LoRARuntime

    fields = SimpleNamespace(tiered=True, num_adapters=4, slab_bytes=slab_bytes,
                             dir_path=tmp_path / "directory.bin", seg_paths=(tmp_path / "slabs",),
                             seg_names=(), channel_name="lora", control_bytes=4864,
                             completion_slots=64, ring_capacity=64)
    assert LoRARuntime.async_transfer_channel(fields).max_host_pool_bytes == expected_max


def _demo_sites(shard: TensorParallelShard = TensorParallelShard(0, 1)) -> tuple[LoRASiteSpec, ...]:
    q_lo, q_hi = shard.partition(256)
    o_lo, o_hi = shard.partition(128)
    g_lo, g_hi = shard.partition(64)
    d_lo, d_hi = shard.partition(64)
    return (
        LoRASiteSpec(0, "self_attn.q_proj", 128, q_hi - q_lo, 128, 256, "column"),
        LoRASiteSpec(0, "self_attn.o_proj", o_hi - o_lo, 128, 128, 128, "row"),
        LoRASiteSpec(0, "mlp.shared_expert.gate_proj", 128, g_hi - g_lo, 128, 64, "column"),
        LoRASiteSpec(0, "mlp.shared_expert.down_proj", d_hi - d_lo, 128, 64, 128, "row"),
    )


def test_qwen_lora_manifest_binds_planned_members_in_selector_order(tmp_path):
    from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters

    tensors = {"layers.0.self_attn.q_proj.lora_A.weight": torch.ones(1, 128),
               "layers.0.self_attn.q_proj.lora_B.weight": torch.ones(256, 1)}
    a = write_peft_adapter(tmp_path / "a", rank=1, alpha=1, tensors=tensors)
    b = write_peft_adapter(tmp_path / "b", rank=1, alpha=2, tensors=tensors)
    ctx = ParameterContext()

    def manifest(params):
        return {k: (s, v) for k, s, v in params.manifest_parameters(ctx) if k.startswith("lora.")}

    def load(paths, rank=0, width=1, slots=0):
        params = replace(Qwen38Parameters(), lora=LoRAParameters(tuple(map(str, paths)), device_slots=slots))
        shard = TensorParallelShard(rank, width)
        params.lora.load_bank(_demo_sites(shard), shard=shard)
        return params

    assert manifest(Qwen38Parameters()) == {}
    original = replace(Qwen38Parameters(), lora=LoRAParameters((str(a), str(b))))
    entries = manifest(original)
    scope, (first, second) = entries["lora.member_sha256"]

    def canonical(path):
        config = hashlib.sha256((path / "adapter_config.json").read_bytes()).hexdigest()
        weights = hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()
        return hashlib.sha256(f"{config}:{weights}".encode("ascii")).hexdigest()

    assert scope == ParameterScope.COMBINE
    assert (first, second) == (canonical(a), canonical(b)) and first != second
    assert entries["lora.adapter_count"] == (scope, 2)
    assert not any(s == ParameterScope.TARGET_WEIGHT for s, _ in entries.values())
    moved = b.rename(tmp_path / "moved")
    for rank in (0, 1):
        tiered = manifest(load((a, moved), rank, 2, slots=1))
        assert tiered["lora.member_sha256"] == (scope, (first, second))
        assert tiered["lora.device_slots"] == (ParameterScope.DEPLOYMENT, 1)
        assert tiered["lora.tiered"] == (ParameterScope.DEPLOYMENT, True)
    reversed_bank = replace(original.lora, adapters=(str(moved), str(a)))
    assert manifest(reversed_bank)["lora.member_sha256"] == (scope, (second, first))
    assert manifest(replace(reversed_bank, adapters=())) == {}
    fewer = manifest(load((a,)))
    assert fewer["lora.adapter_count"] == (scope, 1)
    assert fewer["lora.member_sha256"] == (scope, (first,))
    tensors["layers.0.self_attn.q_proj.lora_B.weight"].zero_()
    save_file(tensors, moved / "adapter_model.safetensors")
    _, (unchanged, replacement) = manifest(load((a, moved)))["lora.member_sha256"]
    assert unchanged == first and replacement not in (first, second)
    assert manifest(original) == entries  # Serialization does not reopen adapter files.
    moved.rename(b)
    assert manifest(replace(original.lora, device_slots=1))["lora.member_sha256"] == (scope, (first, second))
    rebound = replace(original.lora, adapters=original.lora.adapters)
    assert manifest(rebound)["lora.member_sha256"] == (scope, (first, replacement))
    with pytest.raises(ValueError, match="adapter 2 differs from the preparation plan"):
        original.lora.load_bank(_demo_sites(), shard=TensorParallelShard(0, 1))


def test_qwen_lora_parent_manifest_across_spawned_rank_load(tmp_path, monkeypatch):
    from ignition.planning import Gpu, plan
    from ignition.preparation.rebuild_manifest import from_plan
    from hyperflare_recipes.recipes import ResolvedModel
    from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE as recipe

    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "membership-test")
    paths = write_q_proj_adapters(tmp_path, 2)
    params = replace(recipe.parameters, lora=LoRAParameters(paths), speculation=None, max_concurrency=1)
    gpus = tuple(Gpu(i, "RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0)) for i in range(2))
    model = ResolvedModel(recipe, recipe.checkpoints[0])
    deployment = plan(recipe, model.checkpoint, gpus, selected=(0, 1), parameters=params)
    before = from_plan(model, deployment)
    entry = next(p for p in before["parameters"] if p["key"] == "lora.member_sha256")
    assert entry["scope"] == ParameterScope.COMBINE.value
    expected = tuple(v["string_value"] for v in entry["value"]["list_value"]["values"])
    assert len(expected) == 2 and expected[0] != expected[1]

    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as worker:
        lora = deployment.parameters.lora
        shard = TensorParallelShard(1, 2)
        sites = (LoRASiteSpec(0, "self_attn.q_proj", 8, 4, 8, 8, "column"),)
        bank = worker.submit(lora.load_bank, sites, shard=shard).result()
        assert tuple(a.sha256 for a in bank.adapters) == expected
        config = Path(paths[0]) / "adapter_config.json"
        config.write_bytes(config.read_bytes() + b"\n")
        with pytest.raises(ValueError, match="adapter 1 differs from the preparation plan"):
            worker.submit(lora.load_bank, sites, shard=shard).result()
    assert from_plan(model, deployment) == before


@pytest.mark.parametrize("metadata", ["identical", "relocated", "replaced", "reordered", "missing_manifest",
                                      "count_only", "target_count_only", "empty_members", "base", "both_base"])
def test_native_combine_adapter_membership(tmp_path, metadata, monkeypatch):
    import shutil
    from google.protobuf.json_format import ParseDict
    from ignition.planning import Gpu, plan
    from ignition.preparation.core_file import combine
    from ignition.preparation.core_snapshot import export_options, payload_combine
    from ignition.preparation.rebuild_manifest import from_plan
    from hyperflare_recipes.recipes import ResolvedModel
    from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE as recipe

    import os
    import ignition

    root = Path(os.environ.get("FLARE_TEST_ENGINE_ROOT", Path(ignition.__file__).resolve().parents[1]))
    core_tests = root / "tests" / "preparation"
    if not (core_tests / "payload_fixture.py").is_file():
        pytest.skip("requires the NVIDIA/hyperflare-inference host-only rank source fixture")
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(core_tests))
    from payload_fixture import rank_source
    from helios.tests.signing import publisher

    signer = publisher()
    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "membership-test")
    a, b, c = write_q_proj_adapters(tmp_path, 3)
    checkpoint = recipe.checkpoints[0]
    model = ResolvedModel(recipe, checkpoint)

    def export(width, kind):
        paths = (a, b)
        if kind == "base":
            paths = ()
        elif kind == "relocated":
            paths = (a, str(shutil.copytree(b, tmp_path / "relocated")))
        elif kind == "replaced":
            paths = (a, c)
        elif kind == "reordered":
            paths = (b, a)
        lora = LoRAParameters(paths)
        params = replace(recipe.parameters, lora=lora, speculation=None, max_concurrency=1)
        gpus = tuple(Gpu(i, "RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0)) for i in range(width))
        deployment = plan(recipe, checkpoint, gpus, selected=tuple(range(width)), parameters=params)
        manifest = from_plan(model, deployment)
        sources = []
        for rank in range(width):
            index = p.ModelIndex(version=4)
            index.contract.model_id = recipe.served_model_name
            data = b"base"
            if lora.enabled:
                shard = TensorParallelShard(rank, width)
                site = LoRASiteSpec(0, "self_attn.q_proj", 8, 8 // width, 8, 8, "column")
                bank = deployment.parameters.lora.load_bank((site,), shard=shard)
                layout = LoRASlabLayout.build(bank.sites, pad_rank=bank.pad_rank)
                # The host fixture reserves 4 KiB for weights; omit trailing slab alignment.
                offsets = layout.sites[site.key]
                end = offsets.off_b + offsets.bytes_b
                data = b"".join(pack_adapter_slab(a, layout)[:end].numpy().tobytes() for a in bank.adapters)
            if kind != "missing_manifest":
                if kind in ("count_only", "target_count_only"):
                    manifest["parameters"] = [v for v in manifest["parameters"] if v["key"] != "lora.member_sha256"]
                    if kind == "target_count_only":
                        count = next(v for v in manifest["parameters"] if v["key"] == "lora.adapter_count")
                        count["scope"] = ParameterScope.TARGET_WEIGHT.value
                elif kind == "empty_members":
                    member = next(v for v in manifest["parameters"] if v["key"] == "lora.member_sha256")
                    member["value"] = {"list_value": {"values": []}}
                ParseDict(manifest, index.preparation)
            sources.append(rank_source(tmp_path / f"tp{width}-r{rank}", data=data, index=index))
        core = tmp_path / f"core-tp{width}"
        with export_options(tmp_path / "cache"):
            combine(core, sources, [], publisher=signer)
        return core

    kinds = ("base", "base") if metadata == "both_base" else ("identical", metadata)
    cores = [export(width, kind) for width, kind in enumerate(kinds, 1)]
    output = tmp_path / "combined"
    options = dict(publisher=signer, accepted=signer.namespace, target_accepted=signer.namespace,
                   profiles=[dict(namespace=signer.namespace, development=False, public_key=list(signer.public_key))])
    if metadata in ("identical", "relocated", "both_base"):
        payload_combine(cores, output, **options)
        assert (output / "model.safetensors").is_file()
    else:
        with pytest.raises(ValueError, match="disagree on checkpoint or preparation semantics"):
            payload_combine(cores, output, **options)


def test_peft_loader_heterogeneous_ranks_and_extent_packing(tmp_path: Path) -> None:
    torch.manual_seed(42)
    a1 = write_peft_adapter(
        tmp_path / "adapter_r8",
        rank=8,
        alpha=16.0,
        tensors={
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 128),
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(256, 8),
            "base_model.model.model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight": torch.randn(8, 128),
            "base_model.model.model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_B.weight": torch.randn(64, 8),
        },
    )
    a2 = write_peft_adapter(
        tmp_path / "adapter_r24",
        rank=24,
        alpha=48.0,
        tensors={
            "model.layers.0.self_attn.q_proj.lora_A.default.weight": torch.randn(24, 128),
            "model.layers.0.self_attn.q_proj.lora_B.default.weight": torch.randn(256, 24),
            "model.layers.0.self_attn.o_proj.lora_A.default.weight": torch.randn(24, 128),
            "model.layers.0.self_attn.o_proj.lora_B.default.weight": torch.randn(128, 24),
        },
    )

    sites = _demo_sites()
    bank = load_lora_bank((a1, a2), sites)
    assert bank.num_adapters == 2
    assert bank.max_rank == 24
    assert bank.pad_rank == align_rank(24, 16) == 32
    assert len(bank.sites) == 3  # q_proj, o_proj, shared_expert.gate_proj

    # Adapter 1 has zero weights on o_proj and zero-padded ranks 8..31 on q_proj.
    a1_q_a, a1_q_b = bank.adapters[0].weights[(0, "self_attn.q_proj")]
    assert a1_q_a.shape == (32, 128) and a1_q_a.dtype == torch.bfloat16
    assert a1_q_b.shape == (32, 256) and a1_q_b.dtype == torch.bfloat16
    assert torch.all(a1_q_a[8:] == 0)
    assert torch.all(a1_q_b[8:] == 0)
    a1_o_a, a1_o_b = bank.adapters[0].weights[(0, "self_attn.o_proj")]
    assert torch.all(a1_o_a == 0) and torch.all(a1_o_b == 0)

    layout = LoRASlabLayout.build(bank.sites, pad_rank=bank.pad_rank)
    assert layout.slab_bytes % ALIGN_4K == 0
    for entry in layout.ordered_sites:
        assert entry.off_a % ALIGN_256 == 0
        assert entry.off_b % ALIGN_256 == 0
        assert entry.off_b >= entry.off_a + entry.bytes_a

    slab1 = pack_adapter_slab(bank.adapters[0], layout)
    assert slab1.shape == (layout.slab_bytes,)
    dir_path, seg_paths, seg_names = write_lora_extents(bank, layout, tmp_path / "extents")
    assert len(seg_paths) == 1 and len(seg_names) == 1
    assert seg_paths[0].stat().st_size == 2 * layout.slab_bytes
    entries = list(struct.iter_unpack("<IIQQ", dir_path.read_bytes()))
    assert entries == [(0, 0, 0, layout.slab_bytes), (0, 0, layout.slab_bytes, layout.slab_bytes)]


def test_tp_sharding_mathematical_equivalence() -> None:
    torch.manual_seed(7)
    world = 4
    r, pad_r, full_in, full_out = 12, 16, 128, 256
    scaling = 1.5
    x = (torch.randn(5, full_in) * 0.2).bfloat16()
    lora_a = (torch.randn(r, full_in) * 0.2).bfloat16()
    lora_b = (torch.randn(full_out, r) * 0.2).bfloat16()
    ref = ((x.float() @ lora_a.float().T) @ (lora_b.float() * scaling).T)

    # Column-parallel: replicate A, shard B along out -> concat rank outputs == ref.
    col_parts = []
    for rk in range(world):
        sh = TensorParallelShard(rk, world)
        lo, hi = sh.partition(full_out)
        site = LoRASiteSpec(0, "self_attn.q_proj", full_in, hi - lo, full_in, full_out, "column")
        a_p, b_t_p = shard_lora_pair(lora_a, lora_b, site=site, shard=sh, scaling=scaling, pad_rank=pad_r)
        # B_t is stored unscaled in BF16; adapter scaling is multiplied in FP32 during shrink.
        torch.testing.assert_close(b_t_p[:r], lora_b[lo:hi].T.contiguous().bfloat16(), atol=0, rtol=0)
        col_parts.append(((x.float() @ a_p.float().T) * scaling) @ b_t_p.float())
    torch.testing.assert_close(torch.cat(col_parts, dim=-1), ref, atol=2e-2, rtol=2e-2)

    # Row-parallel: shard A along in, replicate B -> sum rank partial outputs (via existing AllReduce) == ref.
    row_sum = torch.zeros_like(ref)
    for rk in range(world):
        sh = TensorParallelShard(rk, world)
        lo, hi = sh.partition(full_in)
        site = LoRASiteSpec(0, "self_attn.o_proj", hi - lo, full_out, full_in, full_out, "row")
        a_p, b_t_p = shard_lora_pair(lora_a, lora_b, site=site, shard=sh, scaling=scaling, pad_rank=pad_r)
        row_sum = row_sum + ((x[:, lo:hi].float() @ a_p.float().T) * scaling) @ b_t_p.float()
    torch.testing.assert_close(row_sum, ref, atol=2e-2, rtol=2e-2)


def test_contract_bindings_and_token_resolution() -> None:
    inputs = {"prefill": {}, "decode": {}, "mixed": {}, "speculative": {}, "init": {}}
    assert bind_lora_contract(inputs, num_adapters=0) == []
    assert all(len(v) == 0 for v in inputs.values())

    params = bind_lora_contract(inputs, num_adapters=4)
    assert [param["name"] for param in params] == [LORA_ADAPTER_PARAM, LORA_SCALE_PARAM]
    assert params[0]["default_value"] == 0.0 and params[0]["range"]["max"] == 4.0
    assert params[1]["default_value"] == 1.0 and params[1]["range"]["max"] == 2.0
    for kind in ("prefill", "decode", "mixed", "speculative"):
        assert inputs[kind][LORA_ADAPTER_BUFFER]["source"] == p.CORE_PARAMETER
        assert inputs[kind][LORA_ADAPTER_BUFFER]["parameter"] == LORA_ADAPTER_PARAM
        assert inputs[kind][LORA_SCALE_BUFFER]["parameter"] == LORA_SCALE_PARAM
    assert inputs["init"] == {}

    row_adapters = torch.tensor([0.0, 1.0, 2.0, 4.0], dtype=torch.float32)
    row_scales = torch.tensor([1.0, 1.0, 0.0, 0.75], dtype=torch.float32)
    req_ids = torch.tensor([0, 1, 2, 3, -1, 1], dtype=torch.int32)
    live = torch.tensor([True, True, True, True, True, False])
    tok_a, tok_s = resolve_token_lora(row_adapters, row_scales, req_ids, live, num_adapters=4)
    assert tok_a.tolist() == [0, 1, 0, 4, 0, 0]
    assert tok_s.tolist() == [0.0, 1.0, 0.0, 0.75, 0.0, 0.0]


def test_lora_parameters_cli_and_validation(tmp_path: Path) -> None:
    a1 = write_peft_adapter(
        tmp_path / "a1", rank=8, alpha=8.0,
        tensors={
            "layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(8, 32),
            "layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(32, 8),
        },
    )
    a2 = write_peft_adapter(
        tmp_path / "a2", rank=8, alpha=8.0,
        tensors={
            "layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(8, 32),
            "layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(32, 8),
        },
    )
    ctx = ParameterContext()
    group = LoRAParameters()
    parser = argparse.ArgumentParser()
    group.add_arguments(parser, ctx)
    ns = parser.parse_args(["--lora", str(a1), "--lora", str(a2), "--lora-device-slots", "1"])
    setattr(ns, EXPLICIT_FLAGS_ATTR, {"lora_adapters", "lora_device_slots"})
    resolved = group.resolve(ns, None, "test", ctx)
    resolved.validate(ctx)
    assert resolved.enabled and resolved.tiered
    assert resolved.adapters == (str(a1), str(a2))
    assert resolved.effective_device_slots() == 1
    assert "--lora-device-slots" in resolved.reproduction_args(ctx)
    assert [value for key, _, value in resolved.manifest_parameters(ctx) if key == "lora.adapter_count"] == [2]
    ns = parser.parse_args(["--lora-device-slots", "0"])
    ns.lora_adapters = []
    cleared = resolved.resolve(ns, None, "test", ctx)
    cleared.validate(ctx)
    assert cleared.manifest_parameters(ctx) == []
    with pytest.raises(UsageError, match="directory does not exist"):
        group.resolve(parser.parse_args(["--lora", str(tmp_path / "absent")]), None, "test", ctx)

    with pytest.raises(UsageError, match="requires at least one --lora"):
        LoRAParameters(adapters=(), device_slots=2).validate(ctx)


def test_qwen38_lora_sites_and_tp_partitioning() -> None:
    from hyperflare_recipes.recipes.qwen38.decoder import qwen38_lora_sites
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY

    sites_tp1 = qwen38_lora_sites(QWEN4_35B_GEOMETRY, TensorParallelShard(0, 1))
    # 10 full-attention layers * 4 projections + 40 shared-expert layers * 3 projections = 160 sites.
    assert len(sites_tp1) == 10 * 4 + 40 * 3
    q_site = next(s for s in sites_tp1 if s.layer == 3 and s.module == "self_attn.q_proj")
    assert (q_site.in_features, q_site.out_features) == (2048, 8192)
    o_site = next(s for s in sites_tp1 if s.layer == 3 and s.module == "self_attn.o_proj")
    assert (o_site.in_features, o_site.out_features) == (4096, 2048)

    sites_tp2_r1 = qwen38_lora_sites(QWEN4_35B_GEOMETRY, TensorParallelShard(1, 2))
    q_tp2 = next(s for s in sites_tp2_r1 if s.layer == 3 and s.module == "self_attn.q_proj")
    o_tp2 = next(s for s in sites_tp2_r1 if s.layer == 3 and s.module == "self_attn.o_proj")
    assert (q_tp2.in_features, q_tp2.out_features) == (2048, 4096)
    assert (o_tp2.in_features, o_tp2.out_features) == (2048, 2048)


def test_lora_step_context_slice_and_index_select():
    from hyperflare_recipes.components.lora.runtime import LoRAStepContext

    ctx = LoRAStepContext(
        runtime=None,  # type: ignore[arg-type]
        token_slots=torch.tensor([-1, 0, 1, -1], dtype=torch.int32),
        token_scales=torch.tensor([0.0, 1.0, 0.5, 0.0], dtype=torch.float32),
    )
    sub = ctx.slice(1, 3)
    assert sub.token_slots.tolist() == [0, 1]
    assert sub.token_scales.tolist() == [1.0, 0.5]

    sel = ctx.index_select(torch.tensor([2, 0], dtype=torch.int64))
    assert sel.token_slots.tolist() == [1, -1]
    assert sel.token_scales.tolist() == [0.5, 0.0]


def test_qwen38_contract_zero_lora_unchanged_and_enabled_binds_both_params():
    from types import SimpleNamespace
    from dataclasses import replace
    from ignition.preparation.execution import GraphSignature
    from hyperflare_recipes.recipes.qwen38 import contract as qwen_contract

    fields = ("token_ids", LORA_ADAPTER_BUFFER, LORA_SCALE_BUFFER)
    sigs = {
        "prefill512": GraphSignature("prefill", 1, 512, fields),
        "decode4": GraphSignature("decode", 4, 1, fields),
        "mixed2": GraphSignature("mixed", 2, 1, (*fields, "prefill_row"),
                                 prefill_capacity=64, speculation_enabled=False),
        "verify2": GraphSignature("speculative", 2, 3, fields, speculation_enabled=True),
    }
    pool = SimpleNamespace(
        layout=SimpleNamespace(
            row_bytes=64,
            region=lambda name: SimpleNamespace(offset=0, nbytes=64),
        )
    )
    # Without LoRA: zero core parameters emitted
    sigs_nolora = {
        k: replace(v, inputs=tuple(f for f in v.inputs if f not in (LORA_ADAPTER_BUFFER, LORA_SCALE_BUFFER)))
        for k, v in sigs.items()
    }
    res_off = qwen_contract.prepare(sigs_nolora, {}, pool, page_tokens=64, draft_lag=None, lora_adapters=0)
    assert res_off.get("core_parameters", []) == []

    # With LoRA: lora_adapter and lora_scale emitted with expected bounds
    res_on = qwen_contract.prepare(sigs, {}, pool, page_tokens=64, draft_lag=1, lora_adapters=4)
    for graph in res_on["graphs"]:
        assert {(i["buffer"], i["parameter"], i["indexing"])
                for i in graph["inputs"] if i["source"] == p.CORE_PARAMETER} == {
            (LORA_ADAPTER_BUFFER, LORA_ADAPTER_PARAM, p.SUBMISSION_ROW),
            (LORA_SCALE_BUFFER, LORA_SCALE_PARAM, p.SUBMISSION_ROW),
        }
    cps = {cp["name"]: cp for cp in res_on["core_parameters"]}
    assert set(cps) == {"lora_adapter", "lora_scale"}
    assert cps["lora_adapter"]["default_value"] == 0.0
    assert cps["lora_adapter"]["range"] == {"min": 0.0, "max": 4.0}
    assert cps["lora_scale"]["default_value"] == 1.0
    assert cps["lora_scale"]["range"] == {"min": 0.0, "max": 2.0}


def test_fractional_adapter_ids_and_non_finite_do_not_activate():
    from hyperflare_recipes.components.lora import resolve_token_lora

    adapters = torch.tensor([1.4, 1.5, 2.0, float("nan"), float("inf")], dtype=torch.float32)
    scales = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    req_ids = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
    live = torch.tensor([True, True, True, True, True], dtype=torch.bool)
    tok_a, tok_s = resolve_token_lora(adapters, scales, req_ids, live, num_adapters=4)
    assert tok_a.tolist() == [0, 0, 2, 0, 0]
    assert tok_s.tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]


def test_loader_rejects_unsupported_peft_patterns_and_rank_mismatch(tmp_path):
    from safetensors.torch import save_file
    from hyperflare_recipes.components.lora import LoRASiteSpec, load_lora_bank

    sites = (LoRASiteSpec(0, "self_attn.q_proj", 32, 64, 32, 64, "column"),)

    d1 = tmp_path / "bad_alpha_pat"
    d1.mkdir()
    (d1 / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 8, "lora_alpha": 16, "alpha_pattern": {"q_proj": 32},
    }))
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 32, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(64, 8, dtype=torch.bfloat16),
    }, str(d1 / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="alpha_pattern"):
        load_lora_bank((d1,), sites)

    d2 = tmp_path / "bad_dora"
    d2.mkdir()
    (d2 / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 8, "lora_alpha": 16, "use_dora": True,
    }))
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 32, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(64, 8, dtype=torch.bfloat16),
    }, str(d2 / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="DoRA"):
        load_lora_bank((d2,), sites)

    d3 = tmp_path / "bad_rank"
    d3.mkdir()
    (d3 / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 8, "lora_alpha": 16,
    }))
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(12, 32, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(64, 12, dtype=torch.bfloat16),
    }, str(d3 / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="rank mismatch"):
        load_lora_bank((d3,), sites)


def test_layout_order_hashes_bank_and_extent_cache_authenticates_bytes(tmp_path):
    from safetensors.torch import save_file
    from hyperflare_recipes.components.lora import LoRASiteSpec, LoRASlabLayout, load_lora_bank, write_lora_extents

    d = tmp_path / "a1"
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}))
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(8, 32, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(64, 8, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight": torch.full((8, 32), 2.0, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight": torch.full((64, 8), 2.0, dtype=torch.bfloat16),
    }, str(d / "adapter_model.safetensors"))

    s_qk = (
        LoRASiteSpec(0, "self_attn.q_proj", 32, 64, 32, 64, "column"),
        LoRASiteSpec(0, "self_attn.k_proj", 32, 64, 32, 64, "column"),
    )
    s_kq = (s_qk[1], s_qk[0])
    b1 = load_lora_bank((d,), s_qk)
    b2 = load_lora_bank((d,), s_kq)
    assert b1.bank_sha256 != b2.bank_sha256

    layout = LoRASlabLayout.build(b1.sites, pad_rank=b1.pad_rank)
    ext_dir = tmp_path / "ext"
    dir_p, (seg_p,), _ = write_lora_extents(b1, layout, ext_dir)
    orig_bytes = seg_p.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[0] ^= 0xFF
    seg_p.chmod(0o644)
    seg_p.write_bytes(bytes(tampered))
    dir_p2, (seg_p2,), _ = write_lora_extents(b1, layout, ext_dir)
    assert dir_p2 == dir_p and seg_p2 == seg_p
    assert seg_p2.read_bytes() == orig_bytes


def test_loader_rejects_alora_and_extent_cache_rejects_forged_manifest(tmp_path):
    from safetensors.torch import save_file
    from hyperflare_recipes.components.lora import LoRASiteSpec, LoRASlabLayout, load_lora_bank, write_lora_extents

    sites = (LoRASiteSpec(0, "self_attn.q_proj", 32, 64, 32, 64, "column"),)
    d_alora = tmp_path / "alora"
    d_alora.mkdir()
    (d_alora / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 8, "lora_alpha": 16, "alora_invocation_tokens": [100, 101],
    }))
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(8, 32, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(64, 8, dtype=torch.bfloat16),
    }, str(d_alora / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="alora_invocation_tokens"):
        load_lora_bank((d_alora,), sites)

    # Forged cache attack: attacker alters BOTH segment bytes AND manifest seg_sha256.
    # write_lora_extents must authenticate against the source bank digest and restore authentic bytes!
    d_ok = tmp_path / "ok"
    d_ok.mkdir()
    (d_ok / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}))
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(8, 32, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(64, 8, dtype=torch.bfloat16),
    }, str(d_ok / "adapter_model.safetensors"))
    bank = load_lora_bank((d_ok,), sites)
    layout = LoRASlabLayout.build(bank.sites, pad_rank=bank.pad_rank)
    ext_dir = tmp_path / "ext_forge"
    dir_p, (seg_p,), _ = write_lora_extents(bank, layout, ext_dir)
    orig_bytes = seg_p.read_bytes()

    forged = bytearray(orig_bytes)
    forged[0] ^= 0xAA
    seg_p.chmod(0o644)
    seg_p.write_bytes(bytes(forged))
    manifest_p = dir_p.parent / "manifest.json"
    meta = json.loads(manifest_p.read_text(encoding="utf-8"))
    import hashlib
    meta["seg_sha256"] = hashlib.sha256(bytes(forged)).hexdigest()
    manifest_p.chmod(0o644)
    manifest_p.write_text(json.dumps(meta), encoding="utf-8")

    _, (seg_p2,), _ = write_lora_extents(bank, layout, ext_dir)
    assert seg_p2.read_bytes() == orig_bytes


def test_lora_step_context_disjoint_token_offsets():
    from hyperflare_recipes.components.lora.runtime import LoRAStepContext

    ctx = LoRAStepContext(
        runtime=None,  # type: ignore[arg-type]
        token_slots=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        token_scales=torch.ones(4, dtype=torch.float32),
    )
    half_a = ctx.slice(0, 2)
    half_b = ctx.slice(2, 4)
    assert half_a.token_offset == 0
    assert half_b.token_offset == 2


def test_qwen38_preparation_config_enforces_lora_slot_capacity_invariant(tmp_path):
    from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters

    # 4 adapters with max_active=4 and lora_device_slots=2 must be rejected so no concurrent batch can overflow.
    lora = LoRAParameters(write_q_proj_adapters(tmp_path, 4), device_slots=2)
    params_bad = Qwen38Parameters(max_concurrency=4, lora=lora)
    with pytest.raises(ValueError, match="lora-device-slots"):
        PreparationConfig(parameters=params_bad)

    # 4 adapters with max_concurrency=2 and lora_device_slots=2 is valid (tiered swapping across 4 adapters in 2 slots).
    params_ok = replace(params_bad, max_concurrency=2)
    cfg_ok = PreparationConfig(parameters=params_ok)
    assert cfg_ok.lora_device_slots == 2


def test_qwen38_lora_placement_separates_core_and_forward_cache(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ignition.preparation.aot import ForwardCache
    from hyperflare_recipes.recipes.qwen38 import bootstrap
    from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters

    manifest = SimpleNamespace(headers_sha256="headers", metadata_sha256={"config.json": "config"})
    bank_hash = "af" * 32
    adapters = write_q_proj_adapters(tmp_path, 4)

    def config(slots, paths=adapters):
        return bootstrap.PreparationConfig(parameters=Qwen38Parameters(
            max_concurrency=2, lora=LoRAParameters(adapters=paths, device_slots=slots),
        ))

    placements = [config(n) for n in (0, 4, 8, 2, 3)]

    def check_placements(keys):
        resident, exact, oversized, two_slots, three_slots = keys
        assert resident == exact == oversized
        assert len({resident, two_slots, three_slots}) == 3

    check_placements([bootstrap._identity(manifest, config=c, lora_bank_sha256=bank_hash)
                      for c in placements])
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(
        name="SM120", major=12, minor=0, multi_processor_count=1,
    ))

    def cache_root(fields):
        return ForwardCache(namespace=fields, device="cuda:0", root=tmp_path).root

    check_placements([cache_root(bootstrap._lora_identity_fields(c, bank_hash)) for c in placements])
    assert cache_root(bootstrap._lora_identity_fields(config(0, ()), None)) == cache_root({})


def test_bank_sha256_is_rank_invariant_across_tp_ranks_and_rejects_nan(tmp_path):
    from safetensors.torch import save_file
    from hyperflare_recipes.components.lora import LoRASiteSpec, load_lora_bank
    from hyperflare_recipes.components.parallel import TensorParallelShard

    d = tmp_path / "tp_adapter"
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}))
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 64, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(128, 8, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": torch.randn(8, 128, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": torch.randn(64, 8, dtype=torch.bfloat16),
    }, str(d / "adapter_model.safetensors"))

    s0 = (
        LoRASiteSpec(0, "self_attn.q_proj", 64, 64, 64, 128, "column"),
        LoRASiteSpec(0, "self_attn.o_proj", 64, 64, 128, 64, "row"),
    )
    b0 = load_lora_bank((d,), s0, shard=TensorParallelShard(0, 2))
    b1 = load_lora_bank((d,), s0, shard=TensorParallelShard(1, 2))
    assert b0.bank_sha256 == b1.bank_sha256

    # Reject NaN weights
    d_nan = tmp_path / "nan_adapter"
    d_nan.mkdir()
    (d_nan / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}))
    bad_a = torch.randn(8, 64, dtype=torch.bfloat16)
    bad_a[0, 0] = float("nan")
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": bad_a,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(128, 8, dtype=torch.bfloat16),
    }, str(d_nan / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="NaN/Inf"):
        load_lora_bank((d_nan,), s0, shard=TensorParallelShard(0, 2))


def test_qwen38_attention_qkv_lora_column_offsets():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention

    recorded = []

    class _FakeRuntime:
        def apply_projection(self, ctx, layer, module, x, y, *, out_col_offset=0):
            recorded.append((layer, module, out_col_offset, tuple(x.shape), tuple(y.shape)))
            return y

    fake_attn = SimpleNamespace(q_heads=16, kv_heads=2, _lora_layer=3, _kv_only_proj=False)
    fake_ctx = SimpleNamespace(runtime=_FakeRuntime())
    x = torch.zeros(4, 2048, dtype=torch.bfloat16)
    y_qkv = torch.zeros(4, 16 * 512 + 2 * 256 + 2 * 256, dtype=torch.bfloat16)
    PreparedAttention._apply_qkv_lora(fake_attn, x, y_qkv, fake_ctx)
    assert recorded == [
        (3, "self_attn.q_proj", 0, (4, 2048), (4, 9216)),
        (3, "self_attn.k_proj", 8192, (4, 2048), (4, 9216)),
        (3, "self_attn.v_proj", 8704, (4, 2048), (4, 9216)),
    ]


def test_loader_rejects_unconverted_pissa_and_post_scale_bf16_overflow(tmp_path):
    from safetensors.torch import save_file
    from hyperflare_recipes.components.lora import LoRASiteSpec, load_lora_bank

    sites = (LoRASiteSpec(0, "self_attn.q_proj", 32, 64, 32, 64, "column"),)

    d_pissa = tmp_path / "pissa"
    d_pissa.mkdir()
    (d_pissa / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 8, "lora_alpha": 16, "init_lora_weights": "pissa_niter_4",
    }))
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(8, 32, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(64, 8, dtype=torch.bfloat16),
    }, str(d_pissa / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="init_lora_weights"):
        load_lora_bank((d_pissa,), sites)

    d_ovf = tmp_path / "ovf"
    d_ovf.mkdir()
    (d_ovf / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 1, "lora_alpha": 2.0,
    }))
    b_huge = torch.full((64, 1), 2e38, dtype=torch.float32)
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(1, 32, dtype=torch.float32),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b_huge,
    }, str(d_ovf / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="non-finite"):
        load_lora_bank((d_ovf,), sites)


def test_loader_rejects_same_length_layer_replication_and_packer_rejects_symlink_or_shared_dir(tmp_path):
    import os
    from safetensors.torch import save_file
    from hyperflare_recipes.components.lora import LoRASiteSpec, LoRASlabLayout, load_lora_bank, write_lora_extents

    sites = (LoRASiteSpec(0, "self_attn.q_proj", 32, 64, 32, 64, "column"),)
    d_rep = tmp_path / "layer_rep"
    d_rep.mkdir()
    (d_rep / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 8, "lora_alpha": 16, "layer_replication": [[0, 1]],
    }))
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(8, 32, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(64, 8, dtype=torch.bfloat16),
    }, str(d_rep / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="layer_replication"):
        load_lora_bank((d_rep,), sites)

    # Verify write_lora_extents rejects group/world-writable staging roots and symlinks
    d_ok = tmp_path / "ok_priv"
    d_ok.mkdir()
    (d_ok / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}))
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(8, 32, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(64, 8, dtype=torch.bfloat16),
    }, str(d_ok / "adapter_model.safetensors"))
    bank = load_lora_bank((d_ok,), sites)
    layout = LoRASlabLayout.build(bank.sites, pad_rank=bank.pad_rank)

    shared_dir = tmp_path / "shared_writable"
    shared_dir.mkdir(mode=0o777)
    os.chmod(shared_dir, 0o777)
    with pytest.raises(PermissionError, match="group/world writable"):
        write_lora_extents(bank, layout, shared_dir)

    real_dir = tmp_path / "real_priv"
    real_dir.mkdir(mode=0o700)
    sym_dir = tmp_path / "sym_priv"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(PermissionError, match="symlink"):
        write_lora_extents(bank, layout, sym_dir)


def test_loader_allowlist_rejects_lora_ga_and_kernel_ext_rejects_writable_ancestor(tmp_path):
    import os
    from safetensors.torch import save_file
    from hyperflare_recipes.components.lora import LoRASiteSpec, load_lora_bank
    from hyperflare_recipes.components.lora.kernel_ext import _ensure_private_dir, _validate_trusted_ancestors

    sites = (LoRASiteSpec(0, "self_attn.q_proj", 32, 64, 32, 64, "column"),)
    d_ga = tmp_path / "lora_ga"
    d_ga.mkdir()
    (d_ga / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 8, "lora_alpha": 16, "init_lora_weights": "lora_ga",
    }))
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(8, 32, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(64, 8, dtype=torch.bfloat16),
    }, str(d_ga / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="init_lora_weights"):
        load_lora_bank((d_ga,), sites)

    # Writable non-sticky parent must be rejected even if the child would be 0700.
    unsafe_parent = tmp_path / "unsafe_parent"
    unsafe_parent.mkdir(mode=0o777)
    os.chmod(unsafe_parent, 0o777)
    child_cache = unsafe_parent / "cache"
    child_cache.mkdir(mode=0o700)
    with pytest.raises(PermissionError, match="sticky bit"):
        _validate_trusted_ancestors(child_cache)

    # Owner-only 0700 parent + race-safe repeated _ensure_private_dir calls succeed.
    safe_parent = tmp_path / "safe_parent"
    safe_parent.mkdir(mode=0o700)
    os.chmod(safe_parent, 0o700)
    _validate_trusted_ancestors(safe_parent)
    sub = safe_parent / "flare-lora-swap"
    _ensure_private_dir(sub)
    _ensure_private_dir(sub)  # idempotent on FileExistsError


def test_production_entry_points_reject_symlink_cache_and_unsafe_staging_ancestor(tmp_path):
    import os
    from safetensors.torch import save_file
    from hyperflare_recipes.components.lora import (
        LoRASiteSpec,
        LoRASlabLayout,
        load_lora_bank,
        write_lora_extents,
    )
    from hyperflare_recipes.components.lora.kernel_ext import initialize as init_lora_kernel

    # 1. Production entry point kernel_ext.initialize() must reject symlinks and '..' BEFORE resolving.
    trusted_target = tmp_path / "trusted_target"
    trusted_target.mkdir(mode=0o700)
    os.chmod(trusted_target, 0o700)
    symlink_cache = tmp_path / "symlink_cache"
    symlink_cache.symlink_to(trusted_target)
    with pytest.raises(PermissionError, match="symlink"):
        init_lora_kernel(symlink_cache)

    traversal_cache = trusted_target / "sub" / ".." / "leaf"
    with pytest.raises(PermissionError, match="parent-traversal"):
        init_lora_kernel(traversal_cache)

    # 2. write_lora_extents() must reject a 0700 child nested under a writable non-sticky parent.
    sites = (LoRASiteSpec(0, "self_attn.q_proj", 32, 64, 32, 64, "column"),)
    d = tmp_path / "adapter_ok"
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 8}))
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(8, 32, dtype=torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(64, 8, dtype=torch.bfloat16),
    }, str(d / "adapter_model.safetensors"))
    bank = load_lora_bank((d,), sites)
    layout = LoRASlabLayout.build(sites, pad_rank=bank.pad_rank)

    unsafe_tmp_parent = tmp_path / "unsafe_tmp_parent"
    unsafe_tmp_parent.mkdir(mode=0o777)
    os.chmod(unsafe_tmp_parent, 0o777)
    nested_staging = unsafe_tmp_parent / "private_child"
    nested_staging.mkdir(mode=0o700)
    os.chmod(nested_staging, 0o700)
    with pytest.raises(PermissionError, match="sticky bit"):
        write_lora_extents(bank, layout, nested_staging)


def test_lora_runtime_close_cleans_ephemeral_staging_even_if_cuda_teardown_raises(tmp_path):
    from hyperflare_recipes.components.lora.runtime import LoRARuntime

    staging = tmp_path / "ephemeral_staging"
    staging.mkdir(mode=0o700)
    (staging / "lora_seg_000_r0.bin").write_bytes(b"payload")

    class _FailingGraph:
        def reset(self):
            raise RuntimeError("simulated async CUDA error")

    class _RecordingControl:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    import threading
    rt = LoRARuntime.__new__(LoRARuntime)
    rt._state_lock = threading.RLock()
    rt._closed = False
    rt._export_sealed = False
    rt._graph_captured = False
    rt._has_step_event = False
    rt._active_step_epoch = 0
    rt._step_stream = None
    rt._init_graph = _FailingGraph()
    rt._owns_control_region = True
    rt.control_region = _RecordingControl()
    rt._ephemeral_extents_dir = staging

    rt.close()
    assert rt._init_graph is None
    assert rt.control_region is None
    assert rt._ephemeral_extents_dir is None
    assert not staging.exists()


def test_lora_runtime_rejects_stale_step_context_after_newer_prepare():
    from hyperflare_recipes.components.lora.runtime import LoRARuntime, LoRAStepContext

    import threading
    rt = LoRARuntime.__new__(LoRARuntime)
    rt._state_lock = threading.RLock()
    rt._closed = False
    rt._export_sealed = False
    rt.tiered = False
    rt._graph_captured = False
    rt._has_step_event = False
    rt._step_stream = None
    rt._active_step_epoch = 2
    rt.layout = type("_L", (), {"sites": {}})()

    stale = LoRAStepContext(
        runtime=rt,
        token_slots=torch.zeros(4, dtype=torch.int32),
        token_scales=torch.ones(4, dtype=torch.float32),
        token_offset=0,
        step_epoch=1,
    )
    fresh = LoRAStepContext(
        runtime=rt,
        token_slots=torch.zeros(4, dtype=torch.int32),
        token_scales=torch.ones(4, dtype=torch.float32),
        token_offset=0,
        step_epoch=2,
    )
    assert stale.slice(1, 3).step_epoch == 1
    assert fresh.slice(1, 3).step_epoch == 2
    assert fresh.index_select(torch.tensor([0, 2])).step_epoch == 2

    x = torch.zeros(4, 8, dtype=torch.bfloat16)
    y = torch.zeros(4, 8, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="stale LoRAStepContext"):
        rt.apply_projection(stale, 0, "self_attn.q_proj", x, y)
    with pytest.raises(RuntimeError, match="stale LoRAStepContext"):
        rt.apply_projection(stale.slice(0, 2), 0, "self_attn.q_proj", x[:2], y[:2])
    with pytest.raises(RuntimeError, match="stale LoRAStepContext"):
        stale.index_select(torch.tensor([0, 2]))
    assert rt.apply_projection(fresh, 0, "self_attn.q_proj", x, y) is y


def test_lora_runtime_enforces_capture_handoff_and_refuses_busy_worker_close(tmp_path, monkeypatch):
    import struct
    from hyperflare_recipes.components.lora.runtime import LoRARuntime, LoRAStepContext

    # 1. Tiered runtime enforces strict mutual exclusion between eager steps and CUDA graph capture/replay.
    import threading
    rt = LoRARuntime.__new__(LoRARuntime)
    rt._state_lock = threading.RLock()
    rt.tiered = True
    rt._graph_captured = False
    rt._closed = False
    rt._export_sealed = False
    rt._active_step_epoch = 1
    rt.device = torch.device("cpu")
    rt.layout = type("_L", (), {"sites": {}})()

    ctx = LoRAStepContext(
        runtime=rt,
        token_slots=torch.zeros(4, dtype=torch.int32),
        token_scales=torch.ones(4, dtype=torch.float32),
        token_offset=0,
        step_epoch=1,
    )
    x = torch.zeros(4, 8, dtype=torch.bfloat16)
    y = torch.zeros(4, 8, dtype=torch.bfloat16)
    assert rt.apply_projection(ctx, 0, "self_attn.q_proj", x, y) is y

    # Exercise the actual first-capture transition deterministically:
    # pending eager event must block first capture; completed event transitions to graph mode,
    # advances _active_step_epoch, and blocks subsequent eager calls for BOTH resident and tiered modes.
    import hyperflare_recipes.components.lora.runtime as lora_rt_mod

    class _FakeEvent:
        def __init__(self, ready: bool):
            self.ready = ready

        def query(self) -> bool:
            return self.ready

        def record(self, _stream) -> None:
            pass

    rt.tiered = False  # verify resident mode enforces the exact same handoff for mid_scratch safety
    rt.num_adapters = 2
    rt.max_tokens = 8
    rt.slab_bytes = 4096
    rt.cache_dir = str(tmp_path)
    rt.control_tensor = torch.zeros(256, dtype=torch.uint8)
    rt.device_completions = torch.zeros(4, dtype=torch.int64)
    rt.dir_meta = torch.zeros(16, dtype=torch.int64)
    rt.device_pool = torch.zeros(16, dtype=torch.uint8)
    rt.vram_slot = torch.zeros(2, dtype=torch.int32)
    rt.vram_owner = torch.zeros(2, dtype=torch.int32)
    rt.vram_last_use = torch.zeros(2, dtype=torch.int64)
    rt.vram_pin_step = torch.zeros(2, dtype=torch.int64)
    rt.ram_slot = torch.zeros(2, dtype=torch.int32)
    rt.ram_owner = torch.zeros(2, dtype=torch.int32)
    rt.ram_last_use = torch.zeros(2, dtype=torch.int64)
    rt.ram_pin_step = torch.zeros(2, dtype=torch.int64)
    rt.comp_expected = torch.zeros(4, dtype=torch.int64)
    rt._step_event = _FakeEvent(ready=False)
    rt._has_step_event = True
    rt._step_stream = None

    monkeypatch.setattr(lora_rt_mod, "_current_capture_id", lambda _dev: 777)
    monkeypatch.setattr(lora_rt_mod.torch.cuda, "current_stream", lambda _dev: "fake_stream")
    monkeypatch.setattr(lora_rt_mod, "ensure_resident_op", lambda *a, **kw: None)

    cap_ctx = rt.prepare_step(torch.zeros(1), torch.ones(1), torch.zeros(1, dtype=torch.int32), torch.ones(1, dtype=torch.bool))
    assert rt._graph_captured is True
    assert cap_ctx.step_epoch is rt._active_step_epoch
    assert cap_ctx.step_epoch is not ctx.step_epoch
    assert cap_ctx.capture_id == 777

    # Switch back to eager (capture_id=None): eager calls must now be rejected in BOTH resident and tiered modes.
    monkeypatch.setattr(lora_rt_mod, "_current_capture_id", lambda _dev: None)
    for tiered_flag in (False, True):
        rt.tiered = tiered_flag
        with pytest.raises(RuntimeError, match="once CUDA graph capture has begun"):
            rt.prepare_step(torch.zeros(1), torch.ones(1), torch.zeros(1, dtype=torch.int32), torch.ones(1, dtype=torch.bool))
        with pytest.raises(RuntimeError, match="once CUDA graph capture has begun"):
            rt.apply_projection(cap_ctx, 0, "self_attn.q_proj", x, y)
        with pytest.raises(RuntimeError, match="once CUDA graph capture has begun"):
            cap_ctx.index_select(torch.tensor([0]))
    rt._active_step_epoch = 1

    # 2. LoRARuntime.close() must refuse to unmap owned control_region while worker is running/busy,
    #    and succeed cleanly once stopped & quiescent.
    staging = tmp_path / "ephemeral_busy"
    staging.mkdir(mode=0o700)
    (staging / "seg.bin").write_bytes(b"data")

    class _MockRegion:
        def __init__(self):
            self.host_view = torch.zeros(256, dtype=torch.uint8)
            self.closed = False

        def close(self):
            self.closed = True

    from ignition.components import async_transfer

    reg = _MockRegion()
    buf = reg.host_view.numpy()

    rt2 = LoRARuntime.__new__(LoRARuntime)
    rt2._state_lock = threading.RLock()
    rt2._closed = False
    rt2._export_sealed = False
    rt2._active_step_epoch = 0
    rt2._step_stream = None
    rt2._init_graph = None
    rt2._owns_control_region = True
    rt2.control_region = reg
    rt2._ephemeral_extents_dir = staging
    rt2._graph_captured = False
    rt2._has_step_event = False

    for state in (async_transfer.STATE_RUNNING, async_transfer.STATE_DRAINING, async_transfer.STATE_FAILED_DRAIN):
        struct.pack_into("<I", buf, 136, state)
        with pytest.raises(RuntimeError, match="still running or has in-flight transfers"):
            rt2.close()
        assert not reg.closed
        assert rt2.control_region is reg
        assert staging.exists()

    # Busy-worker refusal must leave runtime open & retryable.
    assert not getattr(rt2, "_closed", False)

    # Stopped worker with empty ring and zero inflight, but unretired commands (submitted != retired),
    # must STILL refuse teardown and remain open & retryable.
    struct.pack_into("<I", buf, 136, async_transfer.STATE_STOPPED)
    struct.pack_into("<Q", buf, 192, 3)  # submitted_cmds = 3
    struct.pack_into("<Q", buf, 200, 2)  # completed_cmds = 2
    with pytest.raises(RuntimeError, match="still running or has in-flight transfers"):
        rt2.close()
    assert not reg.closed
    assert not getattr(rt2, "_closed", False)

    # Quiesce worker (all commands retired) -> close() now releases mapping, marks closed, and cleans staging.
    struct.pack_into("<Q", buf, 200, 3)  # completed_cmds = 3
    rt2._active_step_epoch = 1
    rt2.control_tensor = torch.zeros(256, dtype=torch.uint8)
    rt2.layout = type("_L", (), {"sites": {}})()
    ctx2 = LoRAStepContext(
        runtime=rt2,
        token_slots=torch.zeros(4, dtype=torch.int32),
        token_scales=torch.ones(4, dtype=torch.float32),
        step_epoch=1,
    )
    rt2.close()
    assert reg.closed
    assert rt2.control_region is None
    assert rt2.control_tensor is None
    assert rt2._closed is True
    assert not staging.exists()
    rt2.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        rt2.prepare_step(torch.zeros(1), torch.ones(1), torch.zeros(1, dtype=torch.int32), torch.ones(1, dtype=torch.bool))
    with pytest.raises(RuntimeError, match="closed"):
        rt2.apply_projection(None, 0, "self_attn.q_proj", x, y)
    with pytest.raises(RuntimeError, match="closed"):
        rt2.apply_projection(ctx2, 0, "self_attn.q_proj", x, y)
    with pytest.raises(RuntimeError, match="closed"):
        ctx2.index_select(torch.tensor([0]))

    # 3. Captured context cannot be applied eagerly (and eager context cannot be mixed into a capture).
    captured_ctx = LoRAStepContext(
        runtime=rt,
        token_slots=torch.zeros(4, dtype=torch.int32),
        token_scales=torch.ones(4, dtype=torch.float32),
        step_epoch=1,
        capture_id=12345,
    )
    rt._graph_captured = False
    with pytest.raises(RuntimeError, match="capture mismatch"):
        rt.apply_projection(captured_ctx, 0, "self_attn.q_proj", x, y)
    with pytest.raises(RuntimeError, match="capture mismatch"):
        captured_ctx.index_select(torch.tensor([0]))

    # 4. Sealed export runtime rejects further eager step calls and duplicate startup-graph builds.
    rt._export_sealed = True
    rt._closed = False
    with pytest.raises(RuntimeError, match="sealed"):
        rt.prepare_step(torch.zeros(1), torch.ones(1), torch.zeros(1, dtype=torch.int32), torch.ones(1, dtype=torch.bool))
    with pytest.raises(RuntimeError, match="sealed"):
        rt.apply_projection(ctx, 0, "self_attn.q_proj", x, y)
    with pytest.raises(RuntimeError, match="sealed"):
        ctx.index_select(torch.tensor([0]))
    with pytest.raises(RuntimeError, match="sealed"):
        rt.build_startup_tuning_graph(stream=None, graph_pool=None, core_storage=None, serving_graph_names=())

    # Sealed export close() must defer ephemeral extent removal via atexit so Ignition's
    # Assemble core payloads phase can still read staged files after Release preparation resources.
    sealed_dir = tmp_path / "sealed_ephemeral"
    sealed_dir.mkdir(mode=0o700)
    (sealed_dir / "directory.bin").write_bytes(b"dir")
    registered: list[tuple] = []
    monkeypatch.setattr(lora_rt_mod.atexit, "register", lambda fn, *a: registered.append((fn, a)))
    rt._init_graph = None
    rt._owns_control_region = False
    rt.control_region = None
    rt._ephemeral_extents_dir = sealed_dir
    rt._graph_captured = False
    rt._has_step_event = False
    rt.close()
    assert sealed_dir.exists()
    assert len(registered) == 1 and registered[0][1][0] == str(sealed_dir)


def test_qwen38_tp4_replicated_kv_lora_sharding_and_numerical_equivalence(tmp_path):
    from safetensors.torch import save_file
    from hyperflare_recipes.components.lora import load_lora_bank
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.decoder import qwen38_lora_sites
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY

    g = QWEN4_35B_GEOMETRY
    assert g.num_key_value_heads == 2 and g.head_dim == 256
    full_kv = g.num_key_value_heads * g.head_dim  # 512

    # Build a synthetic PEFT adapter targeting layer 3 k_proj & v_proj (full_out = 512).
    torch.manual_seed(42)
    r = 8
    a_k = torch.randn(r, g.hidden_size, dtype=torch.bfloat16) * 0.1
    b_k = torch.randn(full_kv, r, dtype=torch.bfloat16) * 0.1
    a_v = torch.randn(r, g.hidden_size, dtype=torch.bfloat16) * 0.1
    b_v = torch.randn(full_kv, r, dtype=torch.bfloat16) * 0.1
    d = tmp_path / "tp4_kv_adapter"
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": r}))
    save_file(
        {
            "base_model.model.model.layers.3.self_attn.k_proj.lora_A.weight": a_k,
            "base_model.model.model.layers.3.self_attn.k_proj.lora_B.weight": b_k,
            "base_model.model.model.layers.3.self_attn.v_proj.lora_A.weight": a_v,
            "base_model.model.model.layers.3.self_attn.v_proj.lora_B.weight": b_v,
        },
        str(d / "adapter_model.safetensors"),
    )

    x = torch.randn(3, g.hidden_size, dtype=torch.bfloat16)
    full_delta_k = (x.float() @ a_k.float().T) @ b_k.float().T
    full_delta_v = (x.float() @ a_v.float().T) @ b_v.float().T

    for rank in range(4):
        shard = TensorParallelShard(rank, 4)
        sites = qwen38_lora_sites(g, shard)
        k_site = next(s for s in sites if s.layer == 3 and s.module == "self_attn.k_proj")
        v_site = next(s for s in sites if s.layer == 3 and s.module == "self_attn.v_proj")
        expected_range = (0, 256) if rank < 2 else (256, 512)
        assert k_site.out_features == 256 and k_site.shard_range == expected_range
        assert v_site.out_features == 256 and v_site.shard_range == expected_range

        bank = load_lora_bank((d,), (k_site, v_site), shard=shard)
        ak_loc, bk_t_loc = bank.adapters[0].weights[(3, "self_attn.k_proj")]
        av_loc, bv_t_loc = bank.adapters[0].weights[(3, "self_attn.v_proj")]
        assert bk_t_loc.shape == (bank.pad_rank, 256)
        assert bv_t_loc.shape == (bank.pad_rank, 256)

        lo, hi = expected_range
        local_delta_k = (x.float() @ ak_loc[:r].float().T) @ bk_t_loc[:r].float()
        local_delta_v = (x.float() @ av_loc[:r].float().T) @ bv_t_loc[:r].float()
        torch.testing.assert_close(local_delta_k, full_delta_k[:, lo:hi], atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(local_delta_v, full_delta_v[:, lo:hi], atol=2e-2, rtol=2e-2)


def test_qwen38_parameters_validate_and_runtime_enforce_slot_capacity_and_packaging(tmp_path):
    import tomllib
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from safetensors.torch import save_file
    from hyperflare_recipes.components.lora import LoRAParameters, LoRARuntime, LoRASiteSpec, load_lora_bank
    from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder
    from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters

    # 1. Qwen38Parameters.validate() rejects --lora-device-slots < min(--max-concurrency, len(--lora))
    adapter_dirs = []
    for i in range(4):
        d = tmp_path / f"a{i}"
        d.mkdir()
        (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 8}))
        save_file(
            {
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(8, 32, dtype=torch.bfloat16),
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(64, 8, dtype=torch.bfloat16),
            },
            str(d / "adapter_model.safetensors"),
        )
        adapter_dirs.append(str(d))

    ctx = ParameterContext(world_size=1)
    bad_params = Qwen38Parameters(
        max_concurrency=4,
        lora=LoRAParameters(adapters=tuple(adapter_dirs), device_slots=2),
    )
    with pytest.raises(UsageError, match="--lora-device-slots"):
        bad_params.validate(ctx)

    ok_params = Qwen38Parameters(
        max_concurrency=2,
        lora=LoRAParameters(adapters=tuple(adapter_dirs), device_slots=2),
    )
    ok_params.validate(ctx)

    # 2. LoRARuntime.__init__() enforces max_batch_adapters before touching CUDA kernels
    sites = (LoRASiteSpec(0, "self_attn.q_proj", 32, 64, 32, 64, "column"),)
    bank = load_lora_bank(tuple(adapter_dirs), sites)
    with pytest.raises(ValueError, match="LoRARuntime device_slots"):
        LoRARuntime(
            bank,
            device=torch.device("cuda:0"),
            device_slots=2,
            max_tokens=16,
            kernel_cache=tmp_path,
            max_batch_adapters=4,
        )

    # 3. PreparedDecoder disables row_shard_dma when LoRA is attached and dispatches to _run_pipelined
    from types import SimpleNamespace

    for world_size in (2, 4):
        tp_shard = TensorParallelShard(rank=0, world_size=world_size)
        dec_no_lora = object.__new__(PreparedDecoder)
        dec_no_lora.pipelined_prefill = True
        dec_no_lora._lora = None
        assert dec_no_lora._allow_row_shard_dma(tp_shard, None, 40) is True

        dec_with_lora = object.__new__(PreparedDecoder)
        dec_with_lora.pipelined_prefill = True
        dec_with_lora._lora = object()
        assert dec_with_lora._allow_row_shard_dma(tp_shard, None, 40) is False

    # Execute PreparedDecoder.__call__() on CPU with pipelined_prefill=True + LoRA attached
    calls = []
    stub_ctx = object()

    class _StubLora:
        def prepare_step(self, adapters, scales, req_ids, live_mask):
            calls.append(("prepare_step", adapters.shape, scales.shape, req_ids.shape, live_mask.tolist()))
            return stub_ctx

    dec = object.__new__(PreparedDecoder)
    dec.geometry = SimpleNamespace(hidden_size=4, residual_width=16)
    dec.ple = SimpleNamespace(
        publish_lookahead=lambda *a, **kw: None,
        embedding_lookup=SimpleNamespace(publish=lambda *a, **kw: None),
    )
    dec.embedding = lambda *, token_ids, num_rows: torch.zeros(2, 4, dtype=torch.bfloat16)
    dec._tiered_moe = None
    dec.embedding_injection = None
    dec.record_layout = None
    dec.context_capture = None
    dec.weights = SimpleNamespace(steering=None)
    dec.pipelined_prefill = True
    dec.reductions = ()
    dec._lora = _StubLora()
    dec.row_shard_dma = dec._allow_row_shard_dma(TensorParallelShard(rank=0, world_size=4), None, 40)
    assert dec.row_shard_dma is False
    dec._run_pipelined = lambda runtime, residual, capture, token_scale=None, lora_ctx=None: (
        calls.append(("run_pipelined", lora_ctx is stub_ctx)) or (residual, None)
    )
    dec.sample = False
    dec.state = SimpleNamespace(finish_runtime=lambda runtime, logits, res: calls.append(("finish", res.shape)))
    dec.completion_recorder = None

    rt_in = SimpleNamespace(
        ple=SimpleNamespace(token_ids=torch.tensor([1, 2], dtype=torch.int32)),
        gdn=SimpleNamespace(num_tokens=2),
        inputs=SimpleNamespace(
            lora_adapters=torch.tensor([1.0], dtype=torch.float32),
            lora_scales=torch.tensor([1.0], dtype=torch.float32),
        ),
        qsa=SimpleNamespace(
            request_ids=torch.tensor([0, 0], dtype=torch.int32),
            query_positions=torch.tensor([0, 1], dtype=torch.int32),
        ),
        capture_metadata=None,
    )
    dec(rt_in)
    assert [c[0] for c in calls] == ["prepare_step", "run_pipelined", "finish"]
    assert calls[1] == ("run_pipelined", True)

    # Forcing row_shard_dma=True with LoRA still fails closed with ValueError
    dec.row_shard_dma = True
    with pytest.raises(ValueError, match="row_shard_dma"):
        dec(rt_in)

    # 4. pyproject.toml ships components/lora csrc files for wheel/non-editable installs
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    pkg_data = pyproject["tool"]["setuptools"]["package-data"]
    assert pkg_data["hyperflare_recipes.components.lora"] == ["csrc/*.cu", "csrc/*.cuh", "csrc/*.cpp"]


def _selected_lora_step(rt, req_ids, live, adapters, scales, x, y):
    ctx = rt.prepare_step(adapters, scales, req_ids, live)
    sub = ctx.index_select(req_ids.to(torch.int64))
    return rt.apply_projection(sub, 0, "self_attn.q_proj", x, y), sub


@pytest.fixture
def lora_trace_runtime():
    import threading
    from hyperflare_recipes.components.lora import runtime as rt_mod
    rt = object.__new__(rt_mod.LoRARuntime)
    rt._state_lock = threading.RLock()
    rt._closed = False
    rt._export_sealed = False
    rt._graph_captured = False
    rt._has_step_event = False
    rt._step_stream = None
    rt._active_step_epoch = rt_mod._StepEpoch()
    rt.num_adapters = 4
    rt.device_slots = 2
    rt.tiered = True
    rt.max_tokens = 8
    rt.slab_bytes = 4096
    rt.pad_rank = 16
    rt.cache_dir = "/tmp"
    rt.control_tensor = torch.zeros(256, dtype=torch.uint8)
    rt.device_completions = torch.zeros(4, dtype=torch.int64)
    rt.dir_meta = torch.zeros(16, dtype=torch.int64)
    rt.device_pool = torch.zeros(2 * 4096, dtype=torch.uint8)
    rt.vram_slot = torch.full((4,), -1, dtype=torch.int32)
    rt.vram_owner = torch.full((2,), -1, dtype=torch.int32)
    rt.vram_last_use = torch.zeros(2, dtype=torch.int64)
    rt.vram_pin_step = torch.zeros(2, dtype=torch.int64)
    rt.ram_slot = torch.full((4,), -1, dtype=torch.int32)
    rt.ram_owner = torch.full((4,), -1, dtype=torch.int32)
    rt.ram_last_use = torch.zeros(4, dtype=torch.int64)
    rt.ram_pin_step = torch.zeros(4, dtype=torch.int64)
    rt.comp_expected = torch.zeros(4, dtype=torch.int64)
    rt.adapter_scalings = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    rt.mid_scratch = torch.zeros(8, 16, dtype=torch.float32)
    site = LoRASiteSpec(0, "self_attn.q_proj", 8, 8, 8, 8, "column")
    rt.layout = LoRASlabLayout.build((site,), pad_rank=16)
    return rt


def test_compile_worker_traces_lora_without_exporter_ownership(lora_trace_runtime, tmp_path, monkeypatch):
    from functools import partial
    import os
    import sys
    from ignition.preparation import compile_pool
    from ignition.preparation.core_storage import HostVmmRegion
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(sys.path))
    from lora_adapters import trace_lora_worker_payload

    rt = lora_trace_runtime
    # Exercise the exporter's mapping type without allocating or transmitting a live address.
    region = object.__new__(HostVmmRegion)
    region.address = 123456789
    region.device_view = rt.control_tensor
    import pickle
    import threading
    import types

    class _UnpicklableHandle:
        def __reduce__(self):
            raise TypeError("non-picklable CUDA handle")

    fake_mod = types.ModuleType("flare_lora_fake_ext")
    fake_graph = _UnpicklableHandle()
    fake_event = _UnpicklableHandle()
    fake_stream = _UnpicklableHandle()
    fake_lock = threading.RLock()
    rt.mod = fake_mod
    rt._init_graph = fake_graph
    rt._step_event = fake_event
    rt._has_step_event = True
    rt._step_stream = fake_stream
    rt._state_lock = fake_lock
    rt.control_region = region
    rt._owns_control_region = False
    rt._ephemeral_extents_dir = tmp_path

    # Direct pickle roundtrip must strip every C++/CUDA handle and RLock cleanly.
    restored = pickle.loads(pickle.dumps(rt))
    assert restored.mod is None
    assert restored.control_region is None
    assert restored._init_graph is None
    assert restored._step_event is None
    assert restored._has_step_event is False
    assert restored._step_stream is None
    assert restored._ephemeral_extents_dir is None
    assert restored._state_lock is not None and restored._state_lock is not fake_lock

    args = (torch.tensor([1.0]), torch.tensor([0.5]), torch.tensor([0], dtype=torch.int32), torch.tensor([True]))
    # Use the compile pool's ordinary forward transport, stopping before CUDA lowering.
    monkeypatch.setattr(compile_pool, "_compile_forward", trace_lora_worker_payload)
    with compile_pool.CompilePool("cpu", workers=1) as compiler:
        compiler.submit(partial(rt.prepare_step, *args), tmp_path / "forward").result(timeout=90)
    assert rt.control_region is region and rt._ephemeral_extents_dir == tmp_path
    assert rt.mod is fake_mod and rt._init_graph is fake_graph and rt._step_event is fake_event


@pytest.fixture
def proxy_runtime(lora_trace_runtime):
    lora_trace_runtime.device = torch.device("cuda:0")
    lora_trace_runtime._graph_captured = True
    return lora_trace_runtime


@pytest.mark.parametrize("mode", ["fake", "symbolic", "fake-input"])
def test_lora_make_fx_index_select(proxy_runtime, mode):
    from torch.fx.experimental.proxy_tensor import make_fx
    from hyperflare_recipes.components.lora.runtime import LoRAStepContext

    rt = proxy_runtime
    ctx = LoRAStepContext(rt, torch.tensor([1, -1, 0], dtype=torch.int32),
                          torch.tensor([0.5, 0.0, 2.0]), step_epoch=rt._active_step_epoch)

    def select(indices):
        sub = ctx.index_select(indices)
        return sub.token_slots, sub.token_scales

    indices = torch.tensor([1, 0])
    with pytest.raises(RuntimeError, match="cannot execute eager steps once CUDA graph capture has begun"):
        make_fx(select, tracing_mode="real")(indices)
    if mode == "fake-input":
        from torch._subclasses.fake_tensor import FakeTensorMode

        fake_indices = FakeTensorMode(allow_non_fake_inputs=True).from_tensor(indices)
        graph = make_fx(select, tracing_mode="real")(fake_indices)
    else:
        graph = make_fx(select, tracing_mode=mode, _allow_non_fake_inputs=True)(indices)
    slots, scales = graph(torch.tensor([2, 1]))
    assert slots.tolist() == [0, -1]
    assert scales.tolist() == [2.0, 0.0]


def test_lora_make_fx_prepare_step(proxy_runtime):
    from torch.fx.experimental.proxy_tensor import make_fx

    rt = proxy_runtime
    req_ids = torch.tensor([1, 0], dtype=torch.int32)
    live = torch.tensor([True, False])

    def prepare(adapters, scales):
        ctx = rt.prepare_step(adapters, scales, req_ids, live)
        assert ctx.step_epoch is rt._active_step_epoch
        return ctx.token_slots, ctx.token_scales

    epoch = rt._active_step_epoch
    trace = make_fx(prepare, tracing_mode="fake", _allow_non_fake_inputs=True)
    args = (torch.tensor([1.0, 2.0]), torch.tensor([0.5, 1.5]))
    with pytest.raises(RuntimeError, match="cannot execute eager steps once CUDA graph capture has begun"):
        make_fx(prepare, tracing_mode="real")(*args)
    graph = trace(*args).graph
    resident, = graph.find_nodes(op="call_function", target=torch.ops.flare_lora.ensure_resident.default)
    output, = graph.find_nodes(op="output")
    out_slots, out_scales = output.args[0]
    assert out_slots == resident.args[15]
    assert out_scales.op == "call_function" and resident.args[14] in out_scales.args
    assert rt._active_step_epoch is not epoch
    rt._export_sealed = True
    with pytest.raises(RuntimeError, match="sealed"):
        trace(*args)


def test_lora_make_fx_apply_projection(proxy_runtime):
    from torch.fx.experimental.proxy_tensor import make_fx
    from hyperflare_recipes.components.lora.runtime import LoRAStepContext

    rt = proxy_runtime
    ctx = LoRAStepContext(rt, torch.tensor([0, -1], dtype=torch.int32),
                          torch.tensor([0.5, 0.0]), step_epoch=rt._active_step_epoch)

    def project(x, y):
        return rt.apply_projection(ctx, 0, "self_attn.q_proj", x, y)

    trace = make_fx(project, tracing_mode="fake", _allow_non_fake_inputs=True)
    args = (torch.ones(2, 8, dtype=torch.bfloat16), torch.zeros(2, 8, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="cannot execute eager steps once CUDA graph capture has begun"):
        make_fx(project, tracing_mode="real")(*args)
    graph = trace(*args).graph
    apply, = graph.find_nodes(op="call_function", target=torch.ops.flare_lora.apply_add.default)
    assert tuple(graph.find_nodes(op="placeholder")) == apply.args[:2]
    output, = graph.find_nodes(op="output")
    assert output.args == (apply.args[1],)
    rt._closed = True
    with pytest.raises(RuntimeError, match="closed"):
        trace(*args)


def test_lora_runtime_torch_compile_fullgraph_preserves_stale_context_and_lifecycle_guards(lora_trace_runtime, monkeypatch):
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.source_identity import source_roots
    from hyperflare_recipes.components.lora import runtime as rt_mod

    # Stub custom ops so this test exercises Dynamo fullgraph=True tracing on CPU without CUDA.
    monkeypatch.setattr(rt_mod, "ensure_resident_op", lambda *args, **kwargs: None)
    monkeypatch.setattr(rt_mod, "apply_add_op", lambda *args, **kwargs: None)
    rt = lora_trace_runtime

    req_ids = torch.tensor([0, 1], dtype=torch.int32)
    live = torch.tensor([True, True])
    x = torch.zeros(2, 8, dtype=torch.bfloat16)
    y = torch.zeros(2, 8, dtype=torch.bfloat16)

    adapters = torch.tensor([1.0, 0.0])
    scales = torch.tensor([0.5, 1.0])
    args = (rt, req_ids, live, adapters, scales, x, y)
    single_args = (rt, req_ids[:1], live[:1], adapters, scales, x[:1], y[:1])
    with source_roots((("hyperflare_recipes", Path(rt_mod.__file__).parents[2]),)):
        compiled = aot_forward(_selected_lora_step, example_args=args)
        single = aot_forward(_selected_lora_step, example_args=single_args)
    for scale in (0.5, 1.5, 2.0):
        scales[0] = scale
        out, ctx = compiled(_selected_lora_step, args)
        torch.testing.assert_close(ctx.token_scales, torch.tensor([scale, 0.0]))
        assert out is y
        assert ctx.step_epoch is rt._active_step_epoch
        _, next_ctx = single(_selected_lora_step, single_args)
        torch.testing.assert_close(next_ctx.token_scales, torch.tensor([scale]))
        with pytest.raises(RuntimeError, match="stale LoRAStepContext"):
            ctx.index_select(req_ids.to(torch.int64))

    @torch.compile(fullgraph=True)
    def stale_tiered_step(a1, a2, scales, x_in, y_in):
        ctx1 = rt.prepare_step(a1, scales, req_ids, live)
        _ctx2 = rt.prepare_step(a2, scales, req_ids, live)
        return rt.apply_projection(ctx1, 0, "self_attn.q_proj", x_in, y_in)

    with pytest.raises(RuntimeError, match="stale LoRAStepContext"):
        stale_tiered_step(
            torch.tensor([1.0, 2.0]),
            torch.tensor([3.0, 4.0]),
            torch.tensor([1.0, 1.0]),
            x,
            y,
        )

    @torch.compile(fullgraph=True)
    def sealed_step(adapters, scales, x_in, y_in):
        return rt.prepare_step(adapters, scales, req_ids, live).token_slots

    rt._export_sealed = True
    assert not compiled.guard_check(_selected_lora_step, args)
    with pytest.raises(RuntimeError, match="sealed"):
        sealed_step(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 1.0]), x, y)

    @torch.compile(fullgraph=True)
    def closed_step(adapters, scales, x_in, y_in):
        return rt.prepare_step(adapters, scales, req_ids, live).token_slots

    rt._export_sealed = False
    rt._closed = True
    assert not compiled.guard_check(_selected_lora_step, args)
    with pytest.raises(RuntimeError, match="closed"):
        closed_step(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 1.0]), x, y)


def test_lora_zero_ranges_includes_init_status_and_control_header_abi(lora_trace_runtime) -> None:
    import ctypes
    from ignition.components import async_transfer
    from hyperflare_recipes.components.lora.runtime import _ControlHeader, _read_control_header

    rt = lora_trace_runtime
    rt.init_status = torch.zeros(1, dtype=torch.int32)
    ranges = rt.zero_ranges()
    init_range = (int(rt.init_status.data_ptr()), int(rt.init_status.numel() * rt.init_status.element_size()))
    assert init_range in ranges

    # Verify _ControlHeader matches async_transfer.HEADER_BYTES and canonical ABI offsets.
    assert ctypes.sizeof(_ControlHeader) == async_transfer.HEADER_BYTES == 256
    assert _ControlHeader.cmd_tail.offset == 64
    assert _ControlHeader.cmd_head.offset == 128
    assert _ControlHeader.worker_state.offset == 136
    assert _ControlHeader.submitted_cmds.offset == 192
    assert _ControlHeader.completed_cmds.offset == 200
    assert _ControlHeader.canceled_cmds.offset == 208
    assert _ControlHeader.rejected_cmds.offset == 216
    assert _ControlHeader.active_inflight.offset == 248

    raw = bytearray(async_transfer.HEADER_BYTES)
    struct.pack_into("<Q", raw, 64, 7)
    struct.pack_into("<Q", raw, 128, 7)
    struct.pack_into("<I", raw, 136, async_transfer.STATE_STOPPED)
    struct.pack_into("<Q", raw, 192, 5)
    struct.pack_into("<Q", raw, 200, 3)
    struct.pack_into("<Q", raw, 208, 1)
    struct.pack_into("<Q", raw, 216, 1)
    struct.pack_into("<Q", raw, 248, 0)
    hdr = _read_control_header(bytes(raw))
    assert hdr.cmd_tail == 7 and hdr.cmd_head == 7
    assert hdr.worker_state == async_transfer.STATE_STOPPED
    assert hdr.submitted_cmds == hdr.completed_cmds + hdr.canceled_cmds + hdr.rejected_cmds == 5
    assert hdr.active_inflight == 0


def test_lora_fp32_adapter_scalings_rslora_precision(lora_trace_runtime) -> None:
    import math

    rt = lora_trace_runtime
    rslora_scale = 16.0 / math.sqrt(12.0)
    rt.adapter_scalings = torch.tensor([0.0, 2.0, rslora_scale, 0.25, 1.0], dtype=torch.float32)
    adapters = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    req_scales = torch.tensor([1.0, 0.75, 1.25, 0.5], dtype=torch.float32)
    eff = rt._apply_adapter_scalings(adapters, req_scales)
    expected = torch.tensor([0.0, 1.5, 1.25 * rslora_scale, 0.125], dtype=torch.float32)
    torch.testing.assert_close(eff, expected, atol=0.0, rtol=1e-6)


def test_lora_projection_parallelism_validates_site_specs(tmp_path) -> None:
    from safetensors.torch import save_file

    d = tmp_path / "a1"
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}))
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(8, 32, dtype=torch.bfloat16),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(64, 8, dtype=torch.bfloat16),
        },
        str(d / "adapter_model.safetensors"),
    )
    bad_site = (LoRASiteSpec(0, "self_attn.q_proj", 32, 64, 32, 64, "row"),)
    with pytest.raises(ValueError, match="parallelism mismatch"):
        load_lora_bank((d,), bad_site)


def test_lora_kernel_ext_loaded_cache_key_includes_sm_capability(tmp_path, monkeypatch) -> None:
    from hyperflare_recipes.components.lora import kernel_ext

    monkeypatch.setattr(kernel_ext, "_LOADED", {})
    monkeypatch.setattr(kernel_ext, "_validate_trusted_ancestors", lambda p, **kw: (p.resolve(), []))
    monkeypatch.setattr(kernel_ext, "_csrc_digest", lambda: "deadbeef")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    caps = {0: (12, 0), 1: (12, 1)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: caps[dev])
    built = []

    def fake_build(cache_dir, major, minor, digest):
        tok = (major, minor, len(built))
        built.append(tok)
        return tok

    monkeypatch.setattr(kernel_ext, "_build", fake_build)
    m0 = kernel_ext.initialize(tmp_path, device=0)
    m0_again = kernel_ext.initialize(tmp_path, device=0)
    m1 = kernel_ext.initialize(tmp_path, device=1)
    assert m0 is m0_again
    assert m0 != m1
    assert len(built) == 2



def test_resolve_token_lora_float_overflow_bounds_before_int32_cast() -> None:
    """Extreme out-of-range FP32 adapter IDs (|x| >= 2^31) must resolve inactive without UB."""
    from hyperflare_recipes.components.lora.contract import resolve_token_lora

    adapters = torch.tensor([1e20, -1e20, float("inf"), float("-inf"), float("nan"), 1.0, 2.0], dtype=torch.float32)
    scales = torch.ones_like(adapters)
    req_ids = torch.arange(adapters.numel(), dtype=torch.int32)
    live = torch.ones(adapters.numel(), dtype=torch.bool)
    tok_a, tok_s = resolve_token_lora(adapters, scales, req_ids, live, num_adapters=2)
    assert tok_a.tolist() == [0, 0, 0, 0, 0, 1, 2]
    assert tok_s.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]


def test_lora_runtime_init_validates_ring_capacity_and_completion_slots(monkeypatch) -> None:
    """LoRARuntime.__init__ rejects invalid ring_capacity and completion_slots eagerly."""
    from hyperflare_recipes.components.lora.runtime import LoRARuntime

    monkeypatch.setattr("hyperflare_recipes.components.lora.runtime.torch.cuda.is_available", lambda: True)
    fake_bank = SimpleNamespace(sites=(), pad_rank=16, num_adapters=2, adapters=(), bank_sha256="0" * 64)
    monkeypatch.setattr("hyperflare_recipes.components.lora.runtime.LoRASlabLayout.build", lambda *a, **kw: SimpleNamespace(slab_bytes=256, pad_rank=16))

    for bad_ring in (0, 8, 24, -16):
        with pytest.raises(ValueError, match="ring_capacity"):
            LoRARuntime(fake_bank, device=torch.device("cuda:0"), device_slots=0, max_tokens=16, kernel_cache="/tmp", ring_capacity=bad_ring)
    for bad_comp in (0, 3, -1):
        with pytest.raises(ValueError, match="completion_slots"):
            LoRARuntime(fake_bank, device=torch.device("cuda:0"), device_slots=0, max_tokens=16, kernel_cache="/tmp", completion_slots=bad_comp)


def test_lora_runtime_eager_apply_projection_bounds_guard() -> None:
    """Eager apply_projection rejects negative or overflowing step_ctx.token_offset before slicing."""
    import threading
    from hyperflare_recipes.components.lora.runtime import LoRARuntime, LoRAStepContext, _StepEpoch

    rt = object.__new__(LoRARuntime)
    rt._state_lock = threading.RLock()
    rt._closed = False
    rt._export_sealed = False
    rt._graph_captured = False
    rt._active_step_epoch = _StepEpoch()
    rt.device = torch.device("cpu")
    rt.mid_scratch = torch.zeros((4, 16), dtype=torch.float32)
    rt.layout = SimpleNamespace(sites={(0, "self_attn.q_proj"): object()})

    x = torch.zeros((3, 8), dtype=torch.bfloat16)
    y = torch.zeros((3, 8), dtype=torch.bfloat16)
    for bad_offset in (-1, 2):
        ctx = LoRAStepContext(
            runtime=rt,
            token_slots=torch.zeros(3, dtype=torch.int32),
            token_scales=torch.ones(3, dtype=torch.float32),
            step_epoch=rt._active_step_epoch,
            capture_id=None,
            token_offset=bad_offset,
        )
        with pytest.raises(ValueError, match="exceeds mid_scratch capacity"):
            rt.apply_projection(ctx, 0, "self_attn.q_proj", x, y)


def test_lora_runtime_merge_export_kwargs() -> None:
    """LoRARuntime.merge_export_kwargs combines async_transfers, tuning_graphs, and tuned_bindings."""
    from hyperflare_recipes.components.lora.runtime import LoRARuntime

    base = {
        "async_transfers": ("moe",),
        "tuning_graphs": {"moe_init": "g0"},
        "tuned_bindings": {"prefill": ("b0",), "decode": ("b1",)},
        "extra_flag": True,
    }
    extra = {
        "async_transfers": ("lora",),
        "tuning_graphs": {"lora_init": "g1"},
        "tuned_bindings": {"decode": ("b2",), "verify": ("b3",)},
    }
    merged = LoRARuntime.merge_export_kwargs(base, extra)
    assert merged["async_transfers"] == ("moe", "lora")
    assert merged["tuning_graphs"] == {"moe_init": "g0", "lora_init": "g1"}
    assert merged["tuned_bindings"] == {"prefill": ("b0",), "decode": ("b1", "b2"), "verify": ("b3",)}
    assert merged["extra_flag"] is True
    assert LoRARuntime.merge_export_kwargs(base, {}) == base



def test_lora_runtime_defaults_device_slots_floor_when_max_batch_adapters_omitted(tmp_path):
    """SF3: omitting max_batch_adapters enforces min(max_tokens, num_adapters) floor."""
    from types import SimpleNamespace
    from hyperflare_recipes.components.lora.runtime import LoRARuntime

    sites = (LoRASiteSpec(0, "self_attn.q_proj", 32, 64, 32, 64, "column"),)
    fake_bank = SimpleNamespace(num_adapters=4, sites=sites, pad_rank=16, bank_sha256="0" * 64)
    with pytest.raises(ValueError, match="LoRARuntime device_slots"):
        LoRARuntime(
            fake_bank,
            device=torch.device("cuda:0"),
            device_slots=2,
            max_tokens=8,
            kernel_cache=tmp_path,
        )



def test_lora_step_context_index_select_rejects_nonzero_token_offset():
    from hyperflare_recipes.components.lora.runtime import LoRAStepContext

    ctx = LoRAStepContext(
        runtime=None,
        token_slots=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        token_scales=torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.float32),
        token_offset=0,
    )
    selected = ctx.index_select(torch.tensor([3, 1], dtype=torch.int64))
    assert selected.token_offset == 0
    assert selected.token_slots.tolist() == [3, 1]
    assert selected.token_scales.tolist() == [2.0, 1.0]

    sliced = ctx.slice(1, 4)
    assert sliced.token_offset == 1
    with pytest.raises(ValueError, match="token_offset == 0"):
        sliced.index_select(torch.tensor([0, 1], dtype=torch.int64))
