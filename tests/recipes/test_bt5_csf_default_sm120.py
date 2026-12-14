# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline scale storage, calibrated activation and checkpoint selection contracts."""

from dataclasses import replace

import pytest
from ignition.cli import parse_args
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, fit

from hyperflare_recipes.recipes import recipes
from hyperflare_recipes.recipes.glm53.weights import GlmWeightLoader, TEXT_PREFIX


def _parameters(alias, *args):
    recipe, checkpoint = next((r, c) for r in recipes() for c in r.checkpoints if c.alias == alias)
    context = ParameterContext(recipe=recipe, checkpoint=checkpoint, defaults=recipe.parameters, command="export")
    cli = parse_args(["export", alias, *args], recipes=recipes())
    params = recipe.parameters.resolve(cli, None, alias, context)
    params.validate(context)
    return params, replace(context, root=params)


@pytest.mark.parametrize("alias", [
    "glm-5.3-flash", "glm-5.3-flash-nvfp4", "qwen3.8-flash", "qwen4-35b-a3b",
    "gemma-4-26b-a4b-nvfp4", "minimax-m3-1-flash",
])
def test_compression_cli_round_trip(alias):
    params, context = _parameters(alias)
    assert params.expert_scale_compression.for_preparation(context).encoding == "csf"
    for flag in ("none", "native"):
        native, ctx = _parameters(alias, "--expert-scale-compression", flag)
        assert native.expert_scale_compression.for_preparation(ctx).encoding is None
        assert native.expert_scale_compression.reproduction_args(ctx) == ["--expert-scale-compression", "native"]


@pytest.mark.parametrize("alias", ["gemma-4-26b-a4b", "gemma-4-e4b-nvfp4", "gemma-4-31b"])
def test_dense_or_bf16_gemma_does_not_compress(alias):
    params, context = _parameters(alias)
    assert params.expert_scale_compression.for_preparation(context).encoding is None


def _gpus(capability, world):
    return tuple(Gpu(i, "GPU", str(i), 96 << 30, 94 << 30, capability) for i in range(world))


@pytest.mark.parametrize("alias", ["gemma-4-26b-a4b-nvfp4", "minimax-m3-1-flash"])
def test_sm103_uses_native_scales_and_rejects_explicit_csf(alias):
    params, context = _parameters(alias)
    context = replace(context, world_size=4, gpus=_gpus((10, 3), 4))
    params.validate(context)
    assert params.expert_scale_compression.for_preparation(context).encoding is None
    explicit, _ = _parameters(alias, "--expert-scale-compression", "csf")
    with pytest.raises(UsageError, match="--expert-scale-compression requires SM120/121 GPUs"):
        explicit.validate(context)


@pytest.mark.parametrize("capability,encoding", [((10, 3), None), ((12, 0), "csf"), ((12, 1), "csf")])
def test_minimax_preparation_resolves_expert_scales(monkeypatch, tmp_path, capability, encoding):
    params, context = _parameters("minimax-m3-1-flash")
    plan = fit(context.recipe, context.checkpoint, _gpus(capability, 4), parameters=params)
    monkeypatch.setattr("ignition.preparation.rank_group.prepare_group",
                        lambda snapshot, config, prepare_rank, **kwargs: config)
    config = context.recipe.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None)
    assert config.expert_scale_compression == encoding
    assert config.parameters.compiled_forwards is False


@pytest.mark.parametrize("capability,world,expand", [
    ((12, 0), 2, False), ((12, 0), 4, True), ((12, 1), 4, False), ((10, 3), 4, True), ((10, 3), 2, True),
])
def test_glm_scale_storage(capability, world, expand):
    params, context = _parameters("glm-5.3-flash")
    context = replace(context, world_size=world, gpus=_gpus(capability, world))
    assert params.expand_expert_scales(context) is expand
    scales = params.expert_scale_compression
    assert (scales.for_preparation(context).encoding is None) is expand
    assert scales.reproduction_args(context) == ["--expert-scale-compression", "native" if expand else "csf"]
    shared = replace(params, tiered_moe_offload=replace(params.tiered_moe_offload, enabled=True))
    assert shared.expand_expert_scales(context)
    shared_context = replace(context, root=shared)
    assert scales.for_preparation(shared_context).encoding is None
    assert scales.reproduction_args(shared_context) == ["--expert-scale-compression", "native"]


def test_glm_explicit_csf_keeps_inline_scales_at_sm120_tp4():
    params, context = _parameters("glm-5.3-flash", "--expert-scale-compression", "csf")
    context = replace(context, world_size=4, gpus=_gpus((12, 0), 4))
    params.validate(context)
    assert params.expand_expert_scales(context) is False
    assert params.expert_scale_compression.reproduction_args(context) == ["--expert-scale-compression", "csf"]


@pytest.mark.parametrize("algo,encoding,expected", [
    ("NVFP4", "csf", ("nvfp4", "a16", "csf", True)),
    ("NVFP4", None, ("nvfp4", "a4", None, False)),
    ("W4A16_NVFP4", "csf", ("nvfp4", "a16", "csf", False)),
    ("MXFP8", "csf", ("mxfp8", "a8", None, False)),
])
def test_glm_calibrated_online_prefill_and_scratch(algo, encoding, expected):
    prefix = f"{TEXT_PREFIX}.layers.3.mlp.experts"
    loader = GlmWeightLoader.__new__(GlmWeightLoader)
    loader.device = "cpu"
    loader.expert_activation = "a16"
    loader.expert_scale_compression = encoding
    loader.quantization = {prefix: {"quant_algo": algo, "group_size": 32 if algo == "MXFP8" else 16}}
    assert loader._expert_policy(prefix) == expected
    assert loader.needs_expert_scale_scratch(4) == (expected[2] == "csf")
