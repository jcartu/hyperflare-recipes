# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM target activation selection, checkpoint admission and expert layout contracts."""

from dataclasses import replace
import json

import pytest
from ignition import planning
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterScope
from ignition.preparation import rebuild_manifest
from ignition.registry import resolve

from hyperflare_recipes.recipes.glm53.recipe import RECIPE


MODEL = resolve("glm-5.3-flash", recipes=(RECIPE,))
GPUS = tuple(planning.Gpu(i, "RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0)) for i in range(4))
FLAG = "--target-expert-activation"


def _plan(*options):
    args = parse_args(["export", MODEL.checkpoint.alias, "--gpus", "0-3", *options], recipes=(RECIPE,))
    return planning.plan(RECIPE, MODEL.checkpoint, GPUS, selected=(0, 1, 2, 3),
                         parameters=resolve_parameters(MODEL, args), reserve_bytes=0)


def test_target_expert_precision_separates_rebuild_and_forward_identity(tmp_path):
    import torch
    from safetensors.torch import save_file
    from hyperflare_recipes.recipes.glm53.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.glm53.steering import SteeringSidecar

    sidecar = tmp_path / "steering.safetensors"
    basis = torch.zeros(1, 4096)
    basis[0, 0] = 1
    save_file({"layers.3.strength": torch.tensor(1.), "layers.3.basis": basis}, str(sidecar))
    steering = SteeringSidecar.load(sidecar, torch.device("cpu"), hidden_size=4096, layer_count=45)
    options = ("--steering-sidecar", str(sidecar), "--draft-head-quantization", "nvfp4",
               "--draft-projection-quantization", "nvfp4")
    default, enabled = _plan(*options), _plan(*options, FLAG, "a4")
    assert FLAG not in rebuild_manifest.reproduction_arguments(MODEL, default)
    assert "target_expert_activation" not in default.to_dict()
    assert all(key != "target_expert_activation" for key, _, _ in default.parameters.manifest_parameters(default.parameter_context))
    assert enabled.to_dict()["target_expert_activation"] == "a4"
    args = rebuild_manifest.reproduction_arguments(MODEL, enabled)
    restored = resolve_parameters(MODEL, parse_args(args[1:], recipes=(RECIPE,)))
    assert restored.target_expert_activation == "a4"
    assert ("target_expert_activation", ParameterScope.TARGET_WEIGHT, "a4") in restored.manifest_parameters(enabled.parameter_context)
    assert enabled.parameters.speculation == default.parameters.speculation
    baseline = PreparationConfig(parameters=default.parameters).forward_identity(steering)
    assert baseline == {"draft_head_quantization": "nvfp4", "draft_projection_quantization": "nvfp4",
                        "steering_sidecar_sha256": steering.sha256.hex()}
    assert PreparationConfig(parameters=restored).forward_identity(steering) == {**baseline, "target_expert_activation": "a4"}
    assert PreparationConfig().forward_identity(None) == {}


@pytest.mark.parametrize("options", [("--enable-offload",), ("--enable-offload", "--offload-only"),
                                     ("--offload-extents-dir", "extents")])
def test_target_activation_rejects_shared_expert_storage(options):
    with pytest.raises(UsageError, match="resident experts"):
        _plan(FLAG, "a4", *options)


def test_target_activation_requires_sm120_on_every_rank():
    with pytest.raises(UsageError, match="SM120 on every rank"):
        planning.fit(RECIPE, MODEL.checkpoint, (*GPUS[:3], replace(GPUS[3], capability=(10, 3))),
                     parameters=_plan(FLAG, "a4").parameters)
    with pytest.raises(SystemExit) as exc:
        _plan(FLAG, "a8")
    assert exc.value.code == 2


def _declarations():
    layers = {f"model.language_model.layers.{i}.mlp.experts": {
        "quant_algo": "NVFP4", "group_size": 16, "weight_scale_encoding": "csf_32x2_v1",
    } for i in range(3, 45)}
    layers["model.language_model.layers.45.mlp.experts"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    return layers


@pytest.mark.parametrize("bad", [None, {"quant_algo": "NVFP4", "group_size": 16},
                                 {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                                 {"quant_algo": "MXFP8", "group_size": 32}])
def test_mixed_or_missing_target_fails_before_template_or_weight_loading(tmp_path, bad):
    layers = _declarations()
    last = "model.language_model.layers.44.mlp.experts"
    if bad is None:
        del layers[last]
    else:
        layers[last] = bad
    config = {"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                                      "quantized_layers": layers}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match=r"layers\.44\.mlp\.experts"):
        RECIPE.prepare(tmp_path, _plan(FLAG, "a4"), compile_forwards=False, kernel_cache=None, progress=None)


def test_calibrated_target_uses_native_modelopt_scales_and_dynamic_plans():
    import torch
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.moe import fused_moe as moe
    from b12x.preparation import DeviceIdentity, FrozenMapping
    from ignition.preparation.quantization import expert_format
    from hyperflare_recipes.components.weights import prepare_experts_weights
    from hyperflare_recipes.recipes.glm53.weights import _expert_scales, require_csf_target_experts

    layers = _declarations()
    require_csf_target_experts(layers)
    assert expert_format(layers, "model.language_model.layers.45.mlp.experts") == ("nvfp4", "a16")
    plan = _plan(FLAG, "a4", "--no-mtp")
    assert FLAG in rebuild_manifest.reproduction_arguments(MODEL, plan)
    source = moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13")
    activation = moe.ActivationSpec(mode=plan.parameters.target_expert_activation, nonlinearity="silu",
                                    io_dtype=torch.bfloat16, swiglu_limit=10.)
    geometry = moe.MoEGeometry(num_experts=2, hidden_size=256, intermediate_size=128)
    small = moe.plan_weights(source=source, activation=activation, geometry=geometry)
    values = {}
    for i in range(2):
        for projection, gain, scale in (("up", .125, .25), ("gate", .125, .5), ("down", .25, .125)):
            prefix = f"expert.{i}.{projection}_proj"
            values[f"{prefix}.weight_scale_2"] = torch.tensor(gain * (i + 1))
            values[f"{prefix}.input_scale"] = torch.tensor(scale / (i + 1))
    gains = _expert_scales(values, ("expert.0", "expert.1"))
    packed = moe.PackedWeights(
        torch.arange(2 * 256 * 128, dtype=torch.uint8).reshape(2, 256, 128),
        torch.arange(2 * 256 * 64, dtype=torch.uint8).reshape(2, 256, 64),
        swizzle_block_scale(torch.ones(2, 256, 16).to(torch.float8_e4m3fn)),
        swizzle_block_scale(torch.ones(2, 256, 8).to(torch.float8_e4m3fn)),
        *gains, immutable_input_scales=True,
    )
    experts = prepare_experts_weights(plan=small, weights=packed)
    assert experts.w1_fp4 is packed.w13 and experts.w2_fp4 is packed.w2
    assert experts.w1_blockscale is packed.w13_block_scales and experts.w2_blockscale is packed.w2_block_scales
    assert experts.a1_gscale.tolist() == [2., 4.] and experts.a2_gscale.tolist() == [8., 16.]
    assert experts.w1_alphas.tolist() == [.0625, .0625] and experts.w2_alphas.tolist() == [.03125, .03125]
    values["expert.1.gate_proj.input_scale"] = torch.tensor(float("nan"))
    with pytest.raises(ValueError, match="finite positive"):
        _expert_scales(values, ("expert.0", "expert.1"))

    e, k, n = 288, 4096, 2048 // plan.world_size
    geometry = moe.MoEGeometry(num_experts=e, hidden_size=k, intermediate_size=n)
    target = moe.plan_weights(source=source, activation=activation, geometry=geometry)
    with torch.device("meta"):
        weights = moe.PackedWeights(
            torch.empty(e, 2*n, k//2, dtype=torch.uint8), torch.empty(e, k, n//2, dtype=torch.uint8),
            torch.empty(e, 2*n, k//16, dtype=torch.float8_e4m3fn), torch.empty(e, k, n//16, dtype=torch.float8_e4m3fn),
            *(torch.empty(e) for _ in range(4)), immutable_input_scales=True,
        )
    experts = prepare_experts_weights(plan=target, weights=weights)
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "SM120")
    for rows in (8, 16, 32, 33, 4096):
        execution = moe.plan_execution(experts=experts, capacity=moe.ExecutionCapacity(max_tokens=rows, top_k=8),
                                       invocation=FrozenMapping({"a4_prefill": False}))
        query = execution.query
        assert query.quant_modes == ("nvfp4",) and query.swiglu_limit == 10. and not query.swiglu_clamp_after_silu
        candidates = [cfg for _, cfg in execution.contract.eligible_plan(query, sm120).candidates]
        assert any(cfg.backend == "dynamic" for cfg in candidates)
        assert any(cfg.nvfp4_decode_tc for cfg in candidates) == (rows <= 32)
        assert not any(cfg.csf_inline_scales or cfg.nvfp4_materialize_intermediate for cfg in candidates)
