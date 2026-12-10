# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Resolve directory checkpoints and compare their per-rank budgets with registered Kimi profiles."""

from dataclasses import replace
import json

import pytest

from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.registry import resolve
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE as DEEPSEEK41
from hyperflare_recipes.recipes.kimi3.recipe import RECIPE as K3
from hyperflare_recipes.recipes.kimi31.recipe import RECIPE as K31


def _write_snapshot(root, recipe, layout, stored, native_size):
    metadata = root
    shard = "model-00001-of-00094.safetensors"
    if layout == "container":
        metadata = root / "metadata"
        metadata.mkdir()
        (root / "manifest.json").write_text(json.dumps({
            "schema": "lil-mxfp4-csf-checkpoint/1", "codec": "row-base-offset1-u24-exceptions/1",
            "compressed_weight_file_bytes": stored,
            "shards": [{"file": shard, "target_file_bytes": stored}],
        }))
    quant = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized", "quantization_status": "compressed"}
    projection = "language_model.model.layers.1.block_sparse_moe.experts.0.w1"
    scale = projection + ".weight_scale"
    weight_map = {scale: shard, projection + ".weight_packed": shard}
    if layout == "container":
        weight_map = {projection + ".scale": shard, projection + ".weight": shard}
    elif layout in ("csf32", "config-only"):
        quant["weight_scale_encoding"] = "csf_32x2_v1"
        weight_map = {f"{scale}.csf32_{suffix}": shard for suffix in
                      ("bases", "codes", "page_bases", "offsets", "exceptions")}
        weight_map[projection + ".weight_packed"] = shard
    (metadata / "config.json").write_text(json.dumps({
        "architectures": ["KimiK31ForConditionalGeneration" if recipe is K31 else "KimiK3ForConditionalGeneration"],
        "model_type": "kimi_k31" if recipe is K31 else "kimi_k3",
        "text_config": {"quantization_config": quant},
    }))
    if layout != "config-only":
        # A container preserves its native logical index. Its manifest describes physical storage.
        (metadata / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": native_size if layout == "container" else stored}, "weight_map": weight_map,
        }))


@pytest.mark.parametrize("recipe,alias", [(K3, "kimi-k3"), (K31, "kimi-k3.1-pro")], ids=["k3", "k31"])
@pytest.mark.parametrize("layout", ["native", "csf32", "container", "config-only"])
def test_local_kimi_rank_budget(tmp_path, recipe, alias, layout):
    native = resolve(alias, recipes=(K3, K31)).checkpoint
    csf_target = native.scale_compressed_device_bytes["csf"] - native.draft_bytes
    stored = native.stored_bytes if layout == "native" else csf_target
    _write_snapshot(tmp_path, recipe, layout, stored, native.stored_bytes)
    model = resolve(str(tmp_path), recipes=(K3, K31))
    assert model.recipe is recipe
    indexer = 24 * 2 * (4096 * 1536 + 128 * 7168 + 32 * 7168 + 2 * 128) if recipe is K31 else 0
    for flags, target in (([], csf_target), (["--expert-scale-compression", "native"], native.stored_bytes)):
        args = parse_args(["export", str(tmp_path), *flags], recipes=(K3, K31))
        params = preparation.resolve_parameters(model, args)
        for world in (8, 16):
            expected = -(-(target - indexer + native.draft_bytes) // world) + indexer
            assert recipe.weights_bytes(model.checkpoint, world, params) == expected
            assert recipe.weights_bytes(native, world, params) == expected
            plain = replace(params, speculation=None)
            assert recipe.weights_bytes(model.checkpoint, world, plain) == -(-(target - indexer) // world) + indexer
    cp = model.checkpoint
    assert cp.stored_bytes == stored and cp.draft_bytes == native.draft_bytes
    assert cp.expansion_bytes == native.stored_bytes - stored
    assert cp.device_bytes == stored + cp.draft_bytes
    assert cp.scale_compressed_device_bytes["csf"] + cp.expansion_bytes == csf_target + cp.draft_bytes


@pytest.mark.parametrize("layout", ["native", "csf32"])
def test_target_size_change_does_not_scale_external_draft(tmp_path, layout):
    native = resolve("kimi-k3", recipes=(K3,)).checkpoint
    saving = native.device_bytes - native.scale_compressed_device_bytes["csf"]
    reference = native.stored_bytes - (saving if layout == "csf32" else 0)
    stored = reference // 2 + 1
    _write_snapshot(tmp_path, K3, layout, stored, native.stored_bytes)
    cp = resolve(str(tmp_path), recipes=(K3,)).checkpoint
    assert cp.draft_bytes == native.draft_bytes
    assert cp.device_bytes == stored + native.draft_bytes
    if layout == "csf32":
        assert cp.expansion_bytes == saving // 2 + 1
        assert cp.scale_compressed_device_bytes["csf"] + cp.expansion_bytes == cp.device_bytes
    else:
        assert cp.expansion_bytes == 0
        assert cp.scale_compressed_device_bytes["csf"] == cp.device_bytes - saving // 2


def test_container_expansion_uses_logical_source_index(tmp_path):
    native = K31.checkpoints[0]
    physical = native.scale_compressed_device_bytes["csf"] - native.draft_bytes + 8192
    _write_snapshot(tmp_path, K31, "container", physical, native.stored_bytes)
    cp = resolve(str(tmp_path), recipes=(K3, K31)).checkpoint
    assert cp.expansion_bytes == native.stored_bytes - physical
    assert cp.device_bytes + cp.expansion_bytes == native.device_bytes
    assert cp.scale_compressed_device_bytes["csf"] + cp.expansion_bytes == physical + native.draft_bytes


@pytest.mark.parametrize("suffixes,compressed", [
    (("csf32_bases", "csf32_codes", "csf32_page_bases", "csf32_offsets", "csf32_exceptions"), True),
    (("mxfp4_csf_fixed", "mxfp4_csf_exceptions"), True), (("aux",), False),
], ids=["csf32", "csf", "unrelated"])
def test_index_scale_plane_discriminator(tmp_path, suffixes, compressed):
    native = K31.checkpoints[0]
    csf_size = native.scale_compressed_device_bytes["csf"] - native.draft_bytes
    size = csf_size if compressed else native.stored_bytes
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["KimiK31ForConditionalGeneration"]}))
    scale = "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale"
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": size},
        "weight_map": {f"{scale}.{suffix}": "model-00001-of-00094.safetensors" for suffix in suffixes},
    }))
    cp = resolve(str(tmp_path), recipes=(K31,)).checkpoint
    assert cp.expansion_bytes == native.stored_bytes - size


def test_required_non_kimi_scale_encoding_does_not_fall_back():
    model = resolve("deepseek-v4.1-flash", recipes=(DEEPSEEK41,))
    # Exercise the declared default on a replacement without this capability.
    replacement = replace(model, checkpoint=replace(model.checkpoint, scale_compressed_device_bytes={}))
    for flags in ([], ["--expert-scale-compression", "csf"]):
        args = parse_args(["export", model.checkpoint.alias, *flags], recipes=(DEEPSEEK41,))
        with pytest.raises(UsageError, match="--expert-scale-compression csf"):
            preparation.resolve_parameters(replacement, args)
    args = parse_args(["export", model.checkpoint.alias, "--expert-scale-compression", "native"], recipes=(DEEPSEEK41,))
    assert preparation.resolve_parameters(replacement, args).expert_scale_compression.encoding is None
