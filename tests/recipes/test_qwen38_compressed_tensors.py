# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for general compressed-tensors NVFP4 support in Qwen3.8/Qwen4."""

from __future__ import annotations

import builtins
from dataclasses import fields
import json
from types import SimpleNamespace

import pytest
import torch

from ignition.declaration import Checkpoint
from ignition.errors import UsageError
from ignition.preparation.checkpoint import CheckpointError

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.qwen38 import checkpoint_schema as qwen38
from hyperflare_recipes.recipes.qwen38.bootstrap import _qwen4_template_asset
from hyperflare_recipes.recipes.qwen38.checkpoint import (
    CheckpointManifest,
    _compile_matcher,
    _inspect_frontend_assets,
    _validate_config,
    _validate_tensors,
    inspect_qwen38_checkpoint,
    is_compressed_tensors_quantization,
    qwen38_quantized_layers,
)
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY, QwenGeometry
from hyperflare_recipes.recipes.qwen38.mtp_weights import MTPWeightLoader
from hyperflare_recipes.recipes.qwen38.ple import _validate_geometry
from hyperflare_recipes.recipes.qwen38.recipe import (
    RECIPE,
    inspect_replacement,
)
from hyperflare_recipes.recipes.qwen38.weights import (
    QwenWeightLoader,
    _expert_scale_vectors,
    expert_memory_plan,
)


def _base_config(
    geometry: QwenGeometry = QWEN38_GEOMETRY,
    *,
    ple_embedding_dtype: str | None = "float8_e4m3fn",
    input_activations: dict | None = None,
    ignore: list[str] | None = None,
    targets: list[str] | None = None,
    config_groups: dict | None = None,
    extra_quant: dict | None = None,
) -> dict:
    text = dict(geometry.text_geometry)
    if ple_embedding_dtype is None:
        text.pop("ple_embedding_dtype", None)
    else:
        text["ple_embedding_dtype"] = ple_embedding_dtype
    text["layer_types"] = [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(geometry.num_hidden_layers)
    ]
    text["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
    }
    if ignore is None:
        ignore = [
            "lm_head",
            "re:.*embed.*",
            "re:.*linear_attn.*",
            "re:.*self_attn.*",
            "re:.*shared_expert.*",
            "re:.*visual.*",
            "re:.*hyper_connection.*",
            "re:.*ple.*",
            "re:.*mtp.*",
        ]
    if config_groups is None:
        config_groups = {
            "group_0": {
                "format": "nvfp4-pack-quantized",
                "targets": ["Linear"] if targets is None else targets,
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16,
                    "strategy": "tensor_group",
                    "symmetric": True,
                    "dynamic": False,
                    "actorder": None,
                    "scale_dtype": None,
                },
                "input_activations": input_activations,
                "output_activations": None,
            }
        }
    qcfg = {
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "kv_cache_scheme": None,
        "sparsity_config": {},
        "format": "nvfp4-pack-quantized",
        "config_groups": config_groups,
        "ignore": ignore,
    }
    if extra_quant:
        qcfg.update(extra_quant)
    return {
        "architectures": [geometry.architecture],
        "model_type": geometry.model_type,
        "text_config": text,
        "vision_config": dict(geometry.vision_geometry),
        "quantization_config": qcfg,
    }


def _w4a4_activations(*, dynamic: bool | str = "local") -> dict:
    return {
        "num_bits": 4,
        "type": "float",
        "group_size": 16,
        "strategy": "tensor_group",
        "symmetric": True,
        "dynamic": dynamic,
        "scale_dtype": "torch.float8_e4m3fn",
    }


def _tiny_geometry() -> QwenGeometry:
    return QwenGeometry(
        name="qwen38_tiny_test",
        architecture=QWEN38_GEOMETRY.architecture,
        model_type=QWEN38_GEOMETRY.model_type,
        text_model_type=QWEN38_GEOMETRY.text_model_type,
        vision_model_type=QWEN38_GEOMETRY.vision_model_type,
        hidden_size=2560,
        vocab_size=248320,
        num_hidden_layers=4,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        hc_count=4,
        hc_lowrank=320,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=640,
        shared_expert_intermediate_size=640,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        max_position_embeddings=262144,
        ple_embed_dim=2560,
        ple_table_planes=2,
        ple_rows_per_plane=16,
        ple_base_table_size=20000000,
        ple_table_alignment=128,
        vision_out_hidden_size=2560,
        norm_weight_dtypes=("F32",),
        strict_frontend_hashes=True,
    )


@pytest.mark.parametrize("geometry", [QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY])
@pytest.mark.parametrize("ple_dtype,expected_ple", [
    ("float8_e4m3fn", {"quant_algo": "FP8"}),
    ("fp8", {"quant_algo": "FP8"}),
    ("nvfp4", {"quant_algo": "NVFP4", "group_size": 16}),
    (None, {"quant_algo": "NVFP4", "group_size": 16}),
])
def test_compressed_tensors_w4a16_config_validates_for_both_geometries(geometry, ple_dtype, expected_ple):
    cfg = _base_config(geometry, ple_embedding_dtype=ple_dtype)
    assert is_compressed_tensors_quantization(cfg)
    assert _validate_config(cfg) is geometry
    ql = qwen38_quantized_layers(cfg, geometry)
    ple_key = f"{qwen38.PLE_PREFIX}.ngram_embedding"
    assert ql[ple_key] == expected_ple
    for layer in range(geometry.num_hidden_layers):
        assert ql[f"{qwen38.TEXT_PREFIX}.layers.{layer}.mlp.experts"] == {
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "storage": "compressed_tensors",
        }
    assert "mtp.layers.0.mlp.experts" not in ql
    assert f"{qwen38.TEXT_PREFIX}.layers.0.linear_attn.out_proj" not in ql
    assert "model.visual.blocks.0.attn.qkv" not in ql


@pytest.mark.parametrize("dynamic", ["local", False])
def test_compressed_tensors_w4a4_and_quantized_mtp_and_dense_nvfp4(dynamic):
    g = _tiny_geometry()
    cfg = _base_config(
        g,
        ple_embedding_dtype="float8_e4m3fn",
        input_activations=_w4a4_activations(dynamic=dynamic),
        ignore=[
            "lm_head",
            "model.visual",
            "re:.*hyper_connection.*",
            "re:.*ple.*",
            "re:.*shared_expert_gate$",
            "re:.*linear_attn.*",
            r"re:.*shared_expert\..*",
            "mtp.fc_embedding",
            "mtp.fc_hidden",
            "mtp.layers.0.self_attn",
            "mtp.layers.0.mlp.shared_expert",
        ],
    )
    ql = qwen38_quantized_layers(cfg, g)
    expected_spec = {"quant_algo": "NVFP4", "group_size": 16, "storage": "compressed_tensors"}
    assert ql[f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts"] == expected_spec
    assert ql["mtp.layers.0.mlp.experts"] == expected_spec
    assert ql[f"{qwen38.TEXT_PREFIX}.layers.3.self_attn.q_proj"] == expected_spec
    assert f"{qwen38.TEXT_PREFIX}.layers.0.linear_attn.out_proj" not in ql
    assert "model.visual.blocks.0.attn.qkv" not in ql


def test_compressed_tensors_multi_group_anchored_regex_and_ignore_linear():
    g = _tiny_geometry()
    groups = {
        "decoder_experts": {
            "format": "nvfp4-pack-quantized",
            "targets": [r"re:^model\.language_model\.layers\.[0-9]+\.mlp\.experts\."],
            "weights": {"num_bits": 4, "type": "float", "group_size": 16, "strategy": "tensor_group", "symmetric": True, "dynamic": False},
            "input_activations": _w4a4_activations(dynamic="local"),
            "output_activations": None,
        },
        "mtp_experts": {
            "format": "nvfp4-pack-quantized",
            "targets": [r"re:^mtp\.layers\.0\.mlp\.experts\."],
            "weights": {"num_bits": 4, "type": "float", "group_size": 16, "strategy": "tensor_group", "symmetric": True, "dynamic": False},
            "input_activations": None,
            "output_activations": None,
        },
    }
    cfg = _base_config(g, config_groups=groups, ignore=["lm_head", "re:(?i).*visual.*", "*nonexistent*"])
    ql = qwen38_quantized_layers(cfg, g)
    assert ql[f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts"]["quant_algo"] == "NVFP4"
    assert ql["mtp.layers.0.mlp.experts"]["quant_algo"] == "W4A16_NVFP4"

    # re: patterns use re.match (anchored at start), so re:visual.* does NOT ignore model.visual.*.
    cfg_unanchored = _base_config(
        g,
        targets=[r"re:.*mlp\.experts\.", r"re:^model\.visual\.blocks\.0\.attn\.qkv$"],
        ignore=["re:visual.*"],
    )
    ql_unanchored = qwen38_quantized_layers(cfg_unanchored, g)
    assert "model.visual.blocks.0.attn.qkv" in ql_unanchored

    # Backreference regexes work independently without combined-alternation group renumbering.
    cfg_backref = _base_config(
        g,
        targets=[r"re:.*mlp\.experts\."],
        ignore=[r"re:(unused)", r"re:(model)\.language_model\.layers\.(\d+)\.mlp\.experts\.\2\."],
    )
    with pytest.raises(ValueError, match="partial expert quantization"):
        qwen38_quantized_layers(cfg_backref, g)

    # "Linear" in ignore excludes all nn.Linear modules cleanly.
    cfg_ignore_linear = _base_config(g, targets=["Linear"], ignore=["Linear"])
    ql_none = qwen38_quantized_layers(cfg_ignore_linear, g)
    assert set(ql_none) == {f"{qwen38.PLE_PREFIX}.ngram_embedding"}


@pytest.mark.parametrize("target", [
    r"re:^model\.language_model\.layers\.3\.self_attn\.q_proj$",
    r"re:^model\.language_model\.layers\.0\.linear_attn\.in_proj_qkv$",
    r"re:^model\.language_model\.layers\.0\.linear_attn\.in_proj_a$",
    r"re:^model\.language_model\.layers\.0\.mlp\.shared_expert\.gate_proj$",
])
def test_compressed_tensors_rejects_partial_fused_dense_groups(target):
    g = _tiny_geometry()
    cfg = _base_config(g, targets=[r"re:.*mlp\.experts\.", target], ignore=["lm_head"])
    with pytest.raises(ValueError, match="fused dense projections"):
        qwen38_quantized_layers(cfg, g)


@pytest.mark.parametrize("mutator,pattern", [
    (lambda q: q.update(kv_cache_scheme={"num_bits": 8}), "kv_cache_scheme"),
    (lambda q: q.update(sparsity_config={"format": "sparse-24"}), "sparsity_config"),
    (lambda q: q.update(transform_config={"type": "hadamard"}), "transform_config"),
    (lambda q: q.update(quantization_status="initialized"), "quantization_status"),
    (lambda q: q["config_groups"]["group_0"].update(output_activations={"num_bits": 8}), "output_activations"),
    (lambda q: q["config_groups"]["group_0"].update(format="float-quantized"), "group format"),
    (lambda q: q["config_groups"]["group_0"].update(format="pack-quantized"), "group format"),
    (lambda q: q["config_groups"]["group_0"]["weights"].update(num_bits=8), "weight specification"),
    (lambda q: q["config_groups"]["group_0"]["weights"].update(num_bits=True), "weight specification"),
    (lambda q: q["config_groups"]["group_0"]["weights"].update(group_size=32), "weight specification"),
    (lambda q: q["config_groups"]["group_0"]["weights"].update(type="int"), "weight specification"),
    (lambda q: q["config_groups"]["group_0"]["weights"].update(dynamic=True), "weight specification"),
    (lambda q: q["config_groups"]["group_0"]["weights"].update(symmetric=False), "weight specification"),
    (lambda q: q["config_groups"]["group_0"]["weights"].update(actorder="group"), "weight specification"),
    (lambda q: q["config_groups"]["group_0"].update(input_activations={"num_bits": 8, "type": "float", "group_size": 16, "dynamic": False}), "activation specification"),
    (lambda q: q["config_groups"]["group_0"].update(input_activations={"num_bits": 4, "type": "float", "group_size": 16, "dynamic": True}), "activation specification"),
    (lambda q: q["ignore"].append("re:[unclosed"), "invalid compressed-tensors regex"),
])
def test_compressed_tensors_rejects_unsupported_schemes(mutator, pattern):
    g = _tiny_geometry()
    cfg = _base_config(g)
    mutator(cfg["quantization_config"])
    with pytest.raises(ValueError, match=pattern):
        qwen38_quantized_layers(cfg, g)


@pytest.mark.parametrize("bad_target,bad_ignore,match", [
    (["Linear"], ["re:.*mlp.*", "re:.*attn.*", "re:.*visual.*", "re:.*hyper_connection.*", "re:.*ple.*", "re:.*mtp.*"], "lm_head"),
    ([r"re:.*mlp\.gate$"], [], "mlp.gate"),
    (["re:.*embed_tokens$"], [], "embed_tokens"),
    (["Linear"], ["lm_head", "re:.*attn.*", "re:.*visual.*", "re:.*hyper_connection.*", "re:.*ple.*", "re:.*mtp.*", r"re:.*shared_expert\."], "shared_expert_gate"),
    (["Linear"], ["lm_head", "re:.*embed.*", "re:.*attn.*", "re:.*shared_expert.*", "re:.*visual.*", "re:.*hyper_connection.*", "re:.*ple.*", "re:.*mtp.*", r"re:.*experts\.0\.gate_proj$"], "partial expert quantization"),
])
def test_compressed_tensors_rejects_unquantizable_and_partial_experts(bad_target, bad_ignore, match):
    g = _tiny_geometry()
    cfg = _base_config(g, targets=bad_target, ignore=bad_ignore)
    with pytest.raises(ValueError, match=match):
        qwen38_quantized_layers(cfg, g)


def test_compressed_tensors_rejects_conflicting_groups_and_missing_decoder_experts():
    g = _tiny_geometry()
    conflict_groups = {
        "g0": {
            "format": "nvfp4-pack-quantized",
            "targets": [r"re:.*experts\."],
            "weights": {"num_bits": 4, "type": "float", "group_size": 16, "dynamic": False, "symmetric": True},
            "input_activations": None,
            "output_activations": None,
        },
        "g1": {
            "format": "nvfp4-pack-quantized",
            "targets": [r"re:.*experts\."],
            "weights": {"num_bits": 4, "type": "float", "group_size": 16, "dynamic": False, "symmetric": True},
            "input_activations": _w4a4_activations(),
            "output_activations": None,
        },
    }
    cfg = _base_config(g, config_groups=conflict_groups, ignore=["lm_head", "mtp"])
    with pytest.raises(ValueError, match="multiple conflicting"):
        qwen38_quantized_layers(cfg, g)

    # Ignoring all experts fails _validate_config cleanly.
    no_exp = _base_config(QWEN38_GEOMETRY, targets=[r"re:^model\.language_model\.layers\.0\.linear_attn\.out_proj$"], ignore=[])
    with pytest.raises(CheckpointError, match="layers.0.mlp.experts"):
        _validate_config(no_exp)

    # Unsupported ple_embedding_dtype fails cleanly.
    bad_ple = _base_config(QWEN38_GEOMETRY, ple_embedding_dtype="bfloat16")
    with pytest.raises(CheckpointError, match="ple_embedding_dtype"):
        _validate_config(bad_ple)


def test_modelopt_qwen38_strict_rules_unchanged(tmp_path):
    # 1. Strict QWEN38 ModelOpt still rejects float8_e4m3fn PLE.
    text = dict(QWEN38_GEOMETRY.text_geometry)
    text["ple_embedding_dtype"] = "float8_e4m3fn"
    text["layer_types"] = [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(QWEN38_GEOMETRY.num_hidden_layers)
    ]
    text["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
    }
    cfg = {
        "architectures": [QWEN38_GEOMETRY.architecture],
        "model_type": QWEN38_GEOMETRY.model_type,
        "text_config": text,
        "vision_config": dict(QWEN38_GEOMETRY.vision_geometry),
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": qwen38.expected_quantization(QWEN38_GEOMETRY),
        },
    }
    with pytest.raises(CheckpointError, match="ple_embedding_dtype"):
        _validate_config(cfg)

    # 2. Strict QWEN38 ModelOpt still rejects modified frontend SHA256 assets.
    for name in qwen38.FRONTEND_SHA256:
        (tmp_path / name).write_bytes(b"not-pinned-content")
    with pytest.raises(CheckpointError, match="SHA256"):
        _inspect_frontend_assets(tmp_path, QWEN38_GEOMETRY)

    # 3. Strict QWEN38 ModelOpt still rejects BF16 hc_norm and PLE norms.
    g = _tiny_geometry()
    modelopt_ql = qwen38.expected_quantization(g)
    tensors = {
        name: SimpleNamespace(
            dtype=dtype[0] if isinstance(dtype, tuple) else dtype,
            shape=tuple(1 if d is None else d for d in shape),
        )
        for name, dtype, shape in qwen38.expected_tensors(modelopt_ql, g)
    }
    _validate_tensors(tensors, modelopt_ql, g)
    bad_hc = dict(tensors)
    hc_key = f"{qwen38.TEXT_PREFIX}.hyper_connection_mixer.hc_norm.weight"
    bad_hc[hc_key] = SimpleNamespace(dtype="BF16", shape=bad_hc[hc_key].shape)
    with pytest.raises(CheckpointError, match="hc_norm"):
        _validate_tensors(bad_hc, modelopt_ql, g)
    bad_ple_norm = dict(tensors)
    ple_norm_key = f"{qwen38.TEXT_PREFIX}.layers.1.ple.norm_key.weight"
    bad_ple_norm[ple_norm_key] = SimpleNamespace(dtype="BF16", shape=bad_ple_norm[ple_norm_key].shape)
    with pytest.raises(CheckpointError, match="norm_key"):
        _validate_tensors(bad_ple_norm, modelopt_ql, g)


@pytest.mark.parametrize("scalar_shape", [(), (1,)])
@pytest.mark.parametrize("norm_dtype", ["BF16", "F32"])
@pytest.mark.parametrize("w4a4", [False, True])
def test_compressed_tensors_tensor_schema_validation(scalar_shape, norm_dtype, w4a4):
    g = _tiny_geometry()
    cfg = _base_config(
        g,
        ple_embedding_dtype="float8_e4m3fn",
        input_activations=_w4a4_activations() if w4a4 else None,
        ignore=[
            "lm_head",
            "re:.*embed.*",
            "re:.*linear_attn.*",
            "re:.*self_attn.*",
            "re:.*shared_expert.*",
            "re:.*visual.*",
            "re:.*hyper_connection.*",
            "re:.*ple.*",
            *(["re:.*mtp.*"] if not w4a4 else [
                "mtp.fc_embedding", "mtp.fc_hidden", "mtp.layers.0.self_attn", "mtp.layers.0.mlp.shared_expert"
            ]),
        ],
    )
    ql = qwen38_quantized_layers(cfg, g)
    tensors = {}
    for name, dtype, shape in qwen38.expected_tensors(ql, g):
        resolved_dtype = norm_dtype if isinstance(dtype, tuple) else dtype
        if shape == (1,) and (
            name.endswith((".weight_global_scale", ".input_global_scale"))
            or name == f"{qwen38.PLE_PREFIX}.ngram_embedding.weight_scale"
        ):
            resolved_shape = scalar_shape
        else:
            resolved_shape = tuple(1 if d is None else d for d in shape)
        tensors[name] = SimpleNamespace(dtype=resolved_dtype, shape=resolved_shape)

    _validate_tensors(tensors, ql, g)

    # Check key expected names are present.
    assert f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts.0.gate_proj.weight_packed" in tensors
    assert f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts.0.gate_proj.weight_global_scale" in tensors
    assert (f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts.0.gate_proj.input_global_scale" in tensors) is w4a4
    assert f"{qwen38.TEXT_PREFIX}.layers.0.linear_attn.out_proj.weight" in tensors
    assert tensors[f"{qwen38.TEXT_PREFIX}.layers.0.linear_attn.out_proj.weight"].dtype == "BF16"
    assert ("mtp.layers.0.mlp.experts.gate_up_proj" in tensors) is (not w4a4)

    # Reject wrong global scale shape (2,).
    bad = dict(tensors)
    key = f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts.0.gate_proj.weight_global_scale"
    bad[key] = SimpleNamespace(dtype="F32", shape=(2,))
    with pytest.raises(CheckpointError, match="weight_global_scale"):
        _validate_tensors(bad, ql, g)

    # Reject unexpected input_global_scale on W4A16.
    if not w4a4:
        extra = dict(tensors)
        extra[f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts.0.gate_proj.input_global_scale"] = SimpleNamespace(
            dtype="F32", shape=(1,)
        )
        with pytest.raises(CheckpointError, match="unmapped tensor"):
            _validate_tensors(extra, ql, g)


def test_compressed_tensors_frontend_assets_and_no_torch_import(tmp_path, monkeypatch):
    for name in qwen38.FRONTEND_SHA256:
        (tmp_path / name).write_bytes(f"custom-{name}".encode())
    with pytest.raises(CheckpointError, match="SHA256"):
        _inspect_frontend_assets(tmp_path, QWEN38_GEOMETRY)
    digests = _inspect_frontend_assets(tmp_path, QWEN38_GEOMETRY, strict_frontend_hashes=False)
    assert set(digests) == set(qwen38.FRONTEND_SHA256)

    # Parser must not import torch.
    original_import = builtins.__import__

    def no_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            pytest.fail("compressed-tensors metadata parsing imported torch")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    ql = qwen38_quantized_layers(_base_config(_tiny_geometry()), _tiny_geometry())
    assert len(ql) == 5


def test_inspect_replacement_accounts_for_compressed_tensors_fp8_ple_and_bf16_mtp(tmp_path):
    cfg = _base_config(QWEN38_GEOMETRY, ple_embedding_dtype="float8_e4m3fn")
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    base = RECIPE.checkpoints[0]
    replacement = Checkpoint(
        **{
            **{f.name: getattr(base, f.name) for f in fields(Checkpoint)},
            "stored_bytes": 130_000_000_000,
        }
    )
    inspected = inspect_replacement(tmp_path, replacement)
    assert inspected is not None
    assert inspected.device_bytes == 130_000_000_000 - QWEN38_GEOMETRY.ple_fp8_bytes
    assert inspected.expansion_bytes == 0
    assert inspected.scale_compressed_device_bytes["csf"] < inspected.device_bytes
    assert inspected.bf16_mtp_experts is True

    # Quantized MTP experts clear bf16_mtp_experts.
    cfg_quant_mtp = _base_config(
        QWEN38_GEOMETRY,
        ple_embedding_dtype="float8_e4m3fn",
        ignore=[
            "lm_head", "re:.*embed.*", "re:.*linear_attn.*", "re:.*self_attn.*",
            "re:.*shared_expert.*", "re:.*visual.*", "re:.*hyper_connection.*",
            "re:.*ple.*", "mtp.fc_embedding", "mtp.fc_hidden",
        ],
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg_quant_mtp))
    inspected_mtp = inspect_replacement(tmp_path, replacement)
    assert inspected_mtp is not None
    assert inspected_mtp.bf16_mtp_experts is False

    # Invalid compressed-tensors config surfaces cleanly as UsageError.
    bad = _base_config(QWEN38_GEOMETRY)
    bad["quantization_config"]["kv_cache_scheme"] = {"num_bits": 8}
    (tmp_path / "config.json").write_text(json.dumps(bad))
    with pytest.raises(UsageError, match="kv_cache_scheme"):
        inspect_replacement(tmp_path, replacement)


def test_expert_memory_plan_counts_compressed_tensors_storage():
    tensors = {}
    for expert in (0, 1):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts.{expert}.{proj}"
            tensors[f"{prefix}.weight_packed"] = SimpleNamespace(nbytes=1000)
            tensors[f"{prefix}.weight_global_scale"] = SimpleNamespace(nbytes=4)
            tensors[f"{prefix}.input_global_scale"] = SimpleNamespace(nbytes=4)
    manifest = SimpleNamespace(geometry=QWEN38_GEOMETRY, tensors=tensors)
    plan = expert_memory_plan(manifest, 0, (0, 1))
    assert plan.packed_bytes == 6000
    assert plan.scalar_bytes == 48
    assert plan.csf_bytes == 0


def test_compressed_expert_scale_vectors_reciprocal_and_direct_input_scales():
    sources = {}
    # Expert 3 has distinct up/gate weight_global_scale & input_global_scale; expert 5 has equal scales.
    for expert, wg, ig in (
        (3, {"up_proj": 2.0, "gate_proj": 4.0, "down_proj": 8.0}, {"up_proj": 10.0, "gate_proj": 6.0, "down_proj": 12.0}),
        (5, {"up_proj": 5.0, "gate_proj": 5.0, "down_proj": 10.0}, {"up_proj": 3.0, "gate_proj": 3.0, "down_proj": 4.0}),
    ):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts.{expert}.{proj}"
            sources[f"{prefix}.weight_global_scale"] = torch.tensor([wg[proj]], dtype=torch.float32)
            sources[f"{prefix}.input_global_scale"] = torch.tensor([ig[proj]], dtype=torch.float32)

    w13, w2, a1, a2 = _expert_scale_vectors(sources, 0, (5, 3), compressed=True)
    # Physical w13 order is (up_proj, gate_proj) with reciprocal inversion.
    torch.testing.assert_close(w13, torch.tensor([[0.2, 0.2], [0.5, 0.25]]), rtol=0, atol=0)
    torch.testing.assert_close(w2, torch.tensor([0.1, 0.125]), rtol=0, atol=0)
    # input_global_scale is passed directly (NOT inverted), using min(up, gate) for a1.
    torch.testing.assert_close(a1, torch.tensor([3.0, 6.0]), rtol=0, atol=0)
    torch.testing.assert_close(a2, torch.tensor([4.0, 12.0]), rtol=0, atol=0)

    # When all selected experts have equal up/gate weight_global_scale, w13 collapses to 1D.
    w13_eq, _, _, _ = _expert_scale_vectors(sources, 0, (5,), compressed=True)
    assert w13_eq.shape == (1,)
    torch.testing.assert_close(w13_eq, torch.tensor([0.2]), rtol=0, atol=0)

    # Overflow to inf (1 / 1e-40) is rejected.
    bad = dict(sources)
    bad[f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts.5.down_proj.weight_global_scale"] = torch.tensor([1e-40], dtype=torch.float32)
    with pytest.raises(ValueError, match="remain finite"):
        _expert_scale_vectors(bad, 0, (5,), compressed=True)


def test_w4a16_shared_fc1_scales_succeed_and_distinct_scales_or_force_a16_fail_closed(monkeypatch):
    from b12x.moe import fused_moe
    from b12x.moe._shared.kernels.w4a16.host import unswizzle_expert_scales

    g = _tiny_geometry()
    hidden, inter = 128, 32
    prefix = f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts"
    sources = {}
    for expert, (fc1_g, down_g) in enumerate(((2.0, 8.0), (4.0, 2.0))):
        for proj, rows, cols, gscale in (
            ("up_proj", inter, hidden, fc1_g),
            ("gate_proj", inter, hidden, fc1_g),
            ("down_proj", hidden, inter, down_g),
        ):
            p = f"{prefix}.{expert}.{proj}"
            sources[f"{p}.weight_packed"] = torch.zeros((rows, cols // 2), dtype=torch.uint8)
            sources[f"{p}.weight_scale"] = torch.full((rows, cols // 16), 2.0, dtype=torch.float8_e4m3fn)
            sources[f"{p}.weight_global_scale"] = torch.tensor([gscale], dtype=torch.float32)

    captured = {}
    actual_plan_weights = fused_moe.plan_weights

    def plan_weights(**kwargs):
        captured.update(kwargs)
        return actual_plan_weights(**kwargs)

    monkeypatch.setattr(fused_moe, "plan_weights", plan_weights)
    monkeypatch.setattr(fused_moe, "prepare_weights", lambda **kwargs: kwargs["weights"])

    manifest = SimpleNamespace(geometry=g, tensors={}, files=())
    loader = QwenWeightLoader(manifest, "cpu", shard=TensorParallelShard(0, 1))
    loader.geometry = SimpleNamespace(
        num_hidden_layers=4, num_experts=2, hidden_size=hidden, moe_intermediate_size=inter,
    )
    loader.quantization = {
        prefix: {"quant_algo": "W4A16_NVFP4", "group_size": 16, "storage": "compressed_tensors"}
    }
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._sources = sources
    loader._copy = lambda dst, src: dst.copy_(src)

    packed = loader.load_experts(0, expert_ids=(0, 1))
    assert captured["activation"].mode.value == "a16"
    assert packed.w13_global_scales.shape == (2,)
    torch.testing.assert_close(packed.w13_global_scales, torch.tensor([0.5, 0.25]), rtol=0, atol=0)
    torch.testing.assert_close(packed.w2_global_scales, torch.tensor([0.125, 0.5]), rtol=0, atol=0)
    s13 = unswizzle_expert_scales(packed.w13_block_scales, rows=2 * inter, cols=hidden)
    assert torch.all(s13.float() == 2.0)

    # Distinct gate_proj vs up_proj weight_global_scale on W4A16 fails closed without silent rescaling.
    bad_sources = dict(sources)
    bad_sources[f"{prefix}.0.gate_proj.weight_global_scale"] = torch.tensor([4.0], dtype=torch.float32)
    loader._sources = bad_sources
    with pytest.raises(ValueError, match="equal gate_proj and up_proj weight_global_scale"):
        loader.load_experts(0, expert_ids=(0, 1))

    # force_moe_decode_a16 fails fast on W4A16 checkpoints.
    loader_a16 = QwenWeightLoader(manifest, "cpu", shard=TensorParallelShard(0, 1), force_moe_decode_a16=True)
    loader_a16.geometry = loader.geometry
    loader_a16.quantization = loader.quantization
    loader_a16._session = loader._session
    loader_a16._sources = sources
    with pytest.raises(ValueError, match="calibrated W4A4 NVFP4"):
        loader_a16.load_experts(0, expert_ids=(0, 1))


def test_mtp_loader_forwards_compressed_tensors_storage_options(monkeypatch):
    calls = []
    manifest = SimpleNamespace(geometry=_tiny_geometry(), tensors={}, files=())
    loader = MTPWeightLoader(manifest, "cpu")
    loader._session = object()
    loader._sources = {}
    loader.quantization = {
        "mtp.layers.0.mlp.experts": {
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "storage": "compressed_tensors",
        }
    }
    monkeypatch.setattr(loader, "load_fp4_experts", lambda prefixes, **kw: calls.append((prefixes, kw)) or "ok")
    assert loader.load_experts(expert_ids=(0, 1)) == "ok"
    assert len(calls) == 1
    prefixes, kw = calls[0]
    assert prefixes == ("mtp.layers.0.mlp.experts.0", "mtp.layers.0.mlp.experts.1")
    assert kw["weight_name"] == "weight_packed"
    assert kw["global_scale_name"] == "weight_global_scale"
    assert kw["global_scale_kind"] == "reciprocal"
    assert kw["input_scale_name"] is None
    assert kw["activation_mode"] == "a16"
    assert kw["scale_vectors"] is None


def test_ple_validate_geometry_bf16_norm_opt_in_and_template_fallback():
    def fake_module(norm_dtype):
        return SimpleNamespace(
            hidden_size=2560,
            hc_count=4,
            short_conv_state_len=9,
            conv1d=SimpleNamespace(weight=torch.empty((10240, 1, 4), dtype=torch.bfloat16), bias=None),
            norm_key=SimpleNamespace(weight=torch.empty((10240,), dtype=norm_dtype), group_size=2560),
            norm_query=SimpleNamespace(weight=torch.empty((10240,), dtype=norm_dtype), group_size=2560),
            norm_conv=SimpleNamespace(weight=torch.empty((10240,), dtype=norm_dtype), group_size=2560),
        )

    _validate_geometry(fake_module(torch.float32))
    with pytest.raises(ValueError, match="group norm weights"):
        _validate_geometry(fake_module(torch.bfloat16))
    _validate_geometry(fake_module(torch.bfloat16), allow_bf16_norms=True)

    # Community chat template fallback converts standard Qwen4/3.8 template cleanly.
    sample = (
        b"{{- '<|im_end|>\\n' -}}{%- for message in messages -%}"
        b"{%- generation -%}x{%- endgeneration -%}{%- endfor -%}"
        b"{%- if add_generation_prompt -%}y{%- endif -%}"
    )
    rendered = _qwen4_template_asset(sample)
    assert "{%- mark -%}" in rendered["text"]
    assert "{%- generation -%}" not in rendered["text"]


def test_dense_nvfp4_disables_concurrent_attention_and_gdn_parallel_projections(monkeypatch):
    from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight
    from hyperflare_recipes.components import gated_delta
    from hyperflare_recipes.components.linear import ParallelProjections, QuantizedProjection
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.qwen38 import attention as qsa_attn
    from hyperflare_recipes.recipes.qwen38 import checkpoint_schema as schema

    nvfp4_weight = NVFP4LinearWeight(
        values=torch.zeros((16, 8), dtype=torch.uint8),
        scale_mma=torch.zeros((16, 1), dtype=torch.float8_e4m3fn),
        global_scale=torch.ones((1,), dtype=torch.float32),
        global_scale_kind="reciprocal",
        in_features=16,
        out_features=16,
    )
    mxfp8_weight = MXFP8LinearWeight(
        weight=SimpleNamespace(
            values=torch.zeros((16, 16), dtype=torch.float8_e4m3fn),
            scale_mma=torch.zeros((16, 1), dtype=torch.uint8),
        ),
        in_features=16,
        padded_in_features=16,
        out_features=16,
    )

    class _StubQuantizedProjection(QuantizedProjection):
        def __init__(self, weight, output):
            self.weight = weight
            self.bias = None
            self.output = output
            self.plan = SimpleNamespace(handle=1)

    nvfp4_proj = _StubQuantizedProjection(nvfp4_weight, torch.zeros((4, 16), dtype=torch.bfloat16))
    mxfp8_proj = _StubQuantizedProjection(mxfp8_weight, torch.zeros((4, 16), dtype=torch.bfloat16))
    assert ParallelProjections.supports(nvfp4_proj, nvfp4_proj) is False
    assert ParallelProjections.supports(mxfp8_proj, mxfp8_proj) is True
    assert ParallelProjections.supports(mxfp8_proj, nvfp4_proj) is False

    # 1. PreparedAttention under overlap=True with dense NVFP4 vs MXFP8 projections.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def _build_attention(weight, *, stub_concurrent=False):
        device = torch.device("cpu")
        source = torch.zeros((4, 2560), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
        scratch = qsa_attn.QSAScratch.allocate(4, device)
        state = qsa_attn.QSAState.allocate(pages=1, slots=1, device=device)
        metadata = qsa_attn.QSAMetadata.allocate(tokens=4, batch=1, context=128, device=device)
        module = SimpleNamespace(
            config=SimpleNamespace(rms_norm_eps=1e-6),
            q_norm=torch.nn.RMSNorm(256, eps=1e-6),
            k_norm=torch.nn.RMSNorm(256, eps=1e-6),
            indexer=SimpleNamespace(
                q_layernorm=SimpleNamespace(weight=torch.zeros(128)),
                k_layernorm=SimpleNamespace(weight=torch.zeros(128)),
            ),
        )
        rotary = qsa_attn.RotaryTables(
            torch.ones(128, 32), torch.zeros(128, 32), torch.zeros(32, dtype=torch.int64)
        )
        arena = ScratchArena("cpu")
        arena.overlap = True
        fake_plan = SimpleNamespace(
            request=lambda **kw: ("req", kw),
            scratch_specs=lambda: (),
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0),
        )
        fake_writer = SimpleNamespace(request=lambda **kw: ("wreq", kw))
        concurrent_calls = []

        with monkeypatch.context() as mp:
            mp.setattr(
                qsa_attn,
                "QuantizedProjection",
                lambda inputs, w, output, **kw: _StubQuantizedProjection(w, output),
            )
            mp.setattr(qsa_attn, "persistent_copy", lambda t: t)
            mp.setattr(qsa_attn.qsa, "Caps", lambda **kw: SimpleNamespace(**kw))
            mp.setattr(qsa_attn.qsa, "invocation_from_tensors", lambda *a, **kw: SimpleNamespace(**kw))
            mp.setattr(qsa_attn.qsa, "plan", lambda *a, **kw: fake_plan)
            mp.setattr(qsa_attn.paged_kv_write, "Caps", lambda **kw: SimpleNamespace(**kw))
            mp.setattr(qsa_attn.paged_kv_write, "plan", lambda *a, **kw: fake_writer)
            mp.setattr(qsa_attn.qsa_fixtures, "input_factory", lambda *a, **kw: (lambda: None))
            mp.setattr(qsa_attn, "declare", lambda *a, **kw: None)
            mp.setattr(qsa_attn, "register_finalizer", lambda *a, **kw: None)
            mp.setattr(qsa_attn.sm103, "is_sm103", lambda *a, **kw: False)
            if stub_concurrent:
                mp.setattr(
                    qsa_attn,
                    "ConcurrentAttention",
                    lambda attn, **kw: concurrent_calls.append(attn) or "CONCURRENT",
                )
            weights = {name: weight for name in ("qkv_proj", "o_proj", "indexer.index_qk_proj")}
            prepared = qsa_attn.PreparedAttention(
                module,
                weights,
                source,
                scratch,
                state,
                metadata,
                rotary,
                session=SimpleNamespace(),
                name="qsa",
                workspace=arena,
                projection_workspace=arena,
                max_cache_pages=2,
            )
        return prepared, concurrent_calls

    # NVFP4 must NOT instantiate ConcurrentAttention (which would raise ValueError).
    nvfp4_attn, _ = _build_attention(nvfp4_weight, stub_concurrent=False)
    assert nvfp4_attn.concurrent is None
    # MXFP8 positive control: ConcurrentAttention IS selected.
    mxfp8_attn, concurrent_calls = _build_attention(mxfp8_weight, stub_concurrent=True)
    assert mxfp8_attn.concurrent == "CONCURRENT"
    assert len(concurrent_calls) == 1

    # 2. PreparedGDN under mode="decode" + overlap=True with dense NVFP4 vs MXFP8 projections.
    class _FakeCudaDeviceTensor(torch.Tensor):
        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 0)

        @property
        def is_cuda(self) -> bool:
            return True

    def _as_fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaDeviceTensor)

    def _build_gdn(weight, *, stub_parallel=False):
        tokens = 4
        k_heads, v_heads = 1, 2
        conv_dim = (2 * k_heads + v_heads) * 128
        hidden = 32
        module = SimpleNamespace(
            num_k_heads=k_heads,
            num_v_heads=v_heads,
            head_k_dim=128,
            head_v_dim=128,
            conv_dim=conv_dim,
            conv_kernel_size=4,
            hidden_size=hidden,
            activation="silu",
            conv1d=SimpleNamespace(weight=_as_fake_cuda(torch.zeros((conv_dim, 1, 4), dtype=torch.bfloat16)), bias=None),
            A_log=_as_fake_cuda(torch.zeros((v_heads,), dtype=torch.float32)),
            dt_bias=_as_fake_cuda(torch.zeros((v_heads,), dtype=torch.bfloat16)),
            norm=SimpleNamespace(weight=_as_fake_cuda(torch.ones((128,), dtype=torch.bfloat16)), eps=1e-6, activation="silu"),
        )
        source = _as_fake_cuda(torch.zeros((tokens, hidden), dtype=torch.bfloat16))
        raw_scratch = gated_delta.GDNScratch.allocate(
            tokens, torch.device("cpu"), key_heads=k_heads, value_heads=v_heads, hidden_size=hidden,
        )
        scratch = gated_delta.GDNScratch(
            *(_as_fake_cuda(getattr(raw_scratch, f.name)) for f in fields(raw_scratch))
        )
        state = SimpleNamespace(
            convolution=torch.zeros((1, conv_dim, 3), dtype=torch.bfloat16),
            recurrent=torch.zeros((1, v_heads, 128, 128), dtype=torch.float32),
        )
        metadata = SimpleNamespace(
            query_start_loc=torch.arange(tokens + 1, dtype=torch.int32),
            state_indices=torch.zeros((tokens, 1), dtype=torch.int32),
            num_tokens=torch.zeros((), dtype=torch.int32),
            num_seqs=torch.zeros((), dtype=torch.int32),
        )
        arena = ScratchArena("cpu")
        arena.overlap = True
        parallel_calls = []

        with monkeypatch.context() as mp:
            mp.setattr(
                gated_delta,
                "QuantizedProjection",
                lambda inputs, w, output, **kw: _StubQuantizedProjection(w, output),
            )
            mp.setattr(gated_delta.sm103, "is_sm103", lambda *a, **kw: False)
            if stub_parallel:
                mp.setattr(
                    ParallelProjections,
                    "__init__",
                    lambda self, *a, **kw: parallel_calls.append(a) or None,
                )
            projections = {
                "in_proj_qkvz": weight,
                "in_proj_ba": weight,
                "out_proj": weight,
            }
            prepared = gated_delta.PreparedGDN(
                module,
                projections,
                source,
                scratch,
                state,
                metadata,
                mode="decode",
                session=SimpleNamespace(),
                name="gdn",
                workspace=arena,
                projection_workspace=arena,
                partitions=SimpleNamespace(parts=()),
            )
        return prepared, parallel_calls

    # NVFP4 must NOT instantiate ParallelProjections (which would raise ValueError).
    nvfp4_gdn, _ = _build_gdn(nvfp4_weight, stub_parallel=False)
    assert nvfp4_gdn.parallel_projections is None
    # MXFP8 positive control: ParallelProjections IS selected.
    mxfp8_gdn, parallel_calls = _build_gdn(mxfp8_weight, stub_parallel=True)
    assert mxfp8_gdn.parallel_projections is not None
    assert len(parallel_calls) == 1
    assert schema.TEXT_PREFIX == "model.language_model"


def test_compile_matcher_ancestor_lookup_and_single_parse_caching(tmp_path, monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import checkpoint as ckpt_mod
    from hyperflare_recipes.recipes.qwen38 import weights as weights_mod

    # 1. _compile_matcher O(depth) ancestor matching with 1,000 exact entries.
    ignores = [f"model.language_model.layers.{i}.self_attn" for i in range(1000)]
    ignores.append("model.visual.")
    matcher = _compile_matcher(ignores, allow_prefix=True)
    assert matcher("model.language_model.layers.0.self_attn")
    assert matcher("model.language_model.layers.999.self_attn.q_proj")
    assert matcher("model.language_model.layers.42.self_attn.indexer.index_qk_proj")
    assert not matcher("model.language_model.layers.999.self_attn_extra.q_proj")
    assert not matcher("model.language_model.layers.1000.self_attn.q_proj")
    # Trailing dot pattern matches its dotted child just like startswith(pattern + ".").
    assert matcher("model.visual..patch")
    assert not matcher("model.visual.patch")

    # 2. Single qwen38_quantized_layers parse across inspect + to_dict + QwenWeightLoader.
    g = _tiny_geometry()
    cfg = _base_config(g, ple_embedding_dtype="float8_e4m3fn")
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [1]}))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    for name in qwen38.FRONTEND_SHA256:
        (tmp_path / name).write_bytes(b"community-frontend")

    calls = 0
    real_fn = ckpt_mod.qwen38_quantized_layers

    def counting_fn(config, geometry=QWEN38_GEOMETRY):
        nonlocal calls
        calls += 1
        return real_fn(config, geometry)

    monkeypatch.setattr(ckpt_mod, "qwen38_quantized_layers", counting_fn)
    monkeypatch.setattr(weights_mod, "qwen38_quantized_layers", counting_fn)
    monkeypatch.setattr(ckpt_mod, "geometry_for_config", lambda _cfg: g)
    monkeypatch.setattr(
        ckpt_mod,
        "_inspect_indexed_checkpoint",
        lambda _snap, _idx: SimpleNamespace(tensors={}, shards=()),
    )
    monkeypatch.setattr(ckpt_mod, "_validate_tensors", lambda *a, **kw: None)

    manifest = inspect_qwen38_checkpoint(tmp_path)
    assert calls == 1
    assert manifest.quantized_layers is not None
    assert manifest.strict_frontend_hashes is False
    # to_dict() and QwenWeightLoader.quantization reuse manifest.quantized_layers without re-parsing.
    payload = manifest.to_dict()
    assert payload["quantization"]["module_counts"]["W4A16_NVFP4"] == g.num_hidden_layers
    loader = QwenWeightLoader(manifest, "cpu")
    assert loader.quantization is manifest.quantized_layers
    assert calls == 1


def test_manifest_to_dict_clears_reference_revision_for_compressed_tensors_only(tmp_path, monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import checkpoint as ckpt_mod

    # 1. Compressed-tensors on QWEN38_GEOMETRY: reference_revision MUST be None.
    ct_dir = tmp_path / "ct"
    ct_dir.mkdir()
    ct_cfg = _base_config(QWEN38_GEOMETRY, ple_embedding_dtype="float8_e4m3fn")
    (ct_dir / "config.json").write_text(json.dumps(ct_cfg))
    (ct_dir / "generation_config.json").write_text(json.dumps({"eos_token_id": [1]}))
    (ct_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    for name in qwen38.FRONTEND_SHA256:
        (ct_dir / name).write_bytes(b"community-re-serialized")

    monkeypatch.setattr(
        ckpt_mod,
        "_inspect_indexed_checkpoint",
        lambda _snap, _idx: SimpleNamespace(tensors={}, shards=()),
    )
    monkeypatch.setattr(ckpt_mod, "_validate_tensors", lambda *a, **kw: None)

    ct_manifest = inspect_qwen38_checkpoint(ct_dir)
    assert ct_manifest.strict_frontend_hashes is False
    assert ct_manifest.to_dict()["reference_revision"] is None

    # Direct CheckpointManifest construction without cached fields also clears reference_revision.
    direct_ct = CheckpointManifest(
        ct_dir, {}, (), ct_manifest.metadata_sha256, "00", {}, QWEN38_GEOMETRY,
    )
    assert direct_ct.to_dict()["reference_revision"] is None

    # 2. Pinned ModelOpt on QWEN38_GEOMETRY: reference_revision stays qwen38.REVISION.
    mo_dir = tmp_path / "modelopt"
    mo_dir.mkdir()
    mo_cfg = _base_config(QWEN38_GEOMETRY, ple_embedding_dtype="nvfp4")
    mo_cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": None,
        "quantized_layers": qwen38.expected_quantization(QWEN38_GEOMETRY),
    }
    (mo_dir / "config.json").write_text(json.dumps(mo_cfg))
    (mo_dir / "generation_config.json").write_text(json.dumps({"eos_token_id": [1]}))
    (mo_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    fake_hashes = dict(qwen38.FRONTEND_SHA256)
    monkeypatch.setattr(
        ckpt_mod,
        "_inspect_frontend_assets",
        lambda _snap, _geom, *, strict_frontend_hashes=None: (
            fake_hashes if strict_frontend_hashes else (_ for _ in ()).throw(AssertionError("expected strict=True"))
        ),
    )

    mo_manifest = inspect_qwen38_checkpoint(mo_dir)
    assert mo_manifest.strict_frontend_hashes is True
    assert mo_manifest.to_dict()["reference_revision"] == qwen38.REVISION

    # Direct CheckpointManifest construction without strict_frontend_hashes=True never attests REVISION.
    mismatched_hashes = {name: "0" * 64 for name in qwen38.FRONTEND_SHA256}
    direct_mo = CheckpointManifest(
        mo_dir, {}, (), mismatched_hashes, "00", {}, QWEN38_GEOMETRY,
    )
    assert direct_mo.to_dict()["reference_revision"] is None


def test_compressed_tensors_rejects_stray_input_scale_and_non_bool_activation_dynamic():
    # Nit #1: stray ModelOpt .input_scale alongside compressed-tensors W4A4 must fail closed.
    g = _tiny_geometry()
    o_proj = f"{qwen38.TEXT_PREFIX}.layers.3.self_attn.o_proj"
    cfg = _base_config(
        g,
        ple_embedding_dtype="float8_e4m3fn",
        targets=[
            rf"re:^{qwen38.TEXT_PREFIX}\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$",
            o_proj,
        ],
        ignore=[],
        input_activations={
            "num_bits": 4,
            "type": "float",
            "group_size": 16,
            "dynamic": False,
            "symmetric": True,
            "strategy": "tensor_group",
            "scale_dtype": "float8_e4m3fn",
        },
    )
    quant = qwen38_quantized_layers(cfg, g)
    assert quant[o_proj] == {
        "quant_algo": "NVFP4",
        "group_size": 16,
        "storage": "compressed_tensors",
    }
    tensors = {}
    for name, dtype, shape in qwen38.expected_tensors(quant, g):
        resolved_dtype = "BF16" if isinstance(dtype, tuple) else dtype
        resolved_shape = (1,) if name.endswith((".weight_global_scale", ".input_global_scale")) else tuple(
            1 if d is None else d for d in shape
        )
        tensors[name] = SimpleNamespace(name=name, dtype=resolved_dtype, shape=resolved_shape)
    assert f"{o_proj}.input_global_scale" in tensors
    _validate_tensors(tensors, quant, g)

    stray_name = f"{o_proj}.input_scale"
    tensors[stray_name] = SimpleNamespace(name=stray_name, dtype="F32", shape=(1,))
    with pytest.raises(CheckpointError, match=f"unmapped tensor: {stray_name}"):
        _validate_tensors(tensors, quant, g)

    # Nit #2: integer 0 for activations.dynamic must be rejected; omitted defaults to False.
    bad_zero = _base_config(
        g,
        ple_embedding_dtype="float8_e4m3fn",
        input_activations={
            "num_bits": 4,
            "type": "float",
            "group_size": 16,
            "dynamic": 0,
            "symmetric": True,
            "strategy": "tensor_group",
            "scale_dtype": "float8_e4m3fn",
        },
    )
    with pytest.raises(ValueError, match="unsupported compressed-tensors NVFP4 activation"):
        qwen38_quantized_layers(bad_zero, g)

    omitted_dynamic = _base_config(
        g,
        ple_embedding_dtype="float8_e4m3fn",
        input_activations={
            "num_bits": 4,
            "type": "float",
            "group_size": 16,
            "symmetric": True,
            "strategy": "tensor_group",
            "scale_dtype": "float8_e4m3fn",
        },
    )
    omitted_layers = qwen38_quantized_layers(omitted_dynamic, g)
    assert omitted_layers[f"{qwen38.TEXT_PREFIX}.layers.0.mlp.experts"]["quant_algo"] == "NVFP4"


def test_ple_table_layout_reuses_raw_config_without_rereading_disk(tmp_path, monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import ple

    g = _tiny_geometry()
    cfg = _base_config(g, ple_embedding_dtype="float8_e4m3fn")
    cfg["text_config"].update(
        eos_token_id=1,
        ngram_vocab_size_base=2500000,
        make_ngram_vocab_size_divisible_by=4,
    )
    manifest = SimpleNamespace(
        snapshot=tmp_path,  # No config.json written on disk; reading disk would raise FileNotFoundError.
        geometry=g,
        tensors={
            f"{ple.PLE_PREFIX}.ngram_embedding.weight": SimpleNamespace(dtype="F8_E4M3", shape=(1, 1)),
            f"{ple.PLE_PREFIX}.ngram_embedding.weight_scale": SimpleNamespace(dtype="BF16", shape=(1,)),
        },
    )
    fake_layout = SimpleNamespace(
        weight_shape=(g.ple_table_rows, g.ple_embedding_width),
        weight_scale_shape=None,
    )
    monkeypatch.setattr(ple, "_read_small", lambda _m, _n: torch.zeros(1))
    monkeypatch.setattr(ple.ple_embedding, "compute_geometry", lambda *a, **kw: "geom")
    monkeypatch.setattr(ple.ple_embedding, "storage_layout", lambda *a, **kw: fake_layout)

    text_cfg, layout = ple.table_layout(manifest, "cuda:0", raw_config=cfg)
    assert text_cfg == cfg["text_config"]
    assert layout is fake_layout


def test_thinkingcap_issue74_config_layout_validates():
    # Matches bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4@df3922b21fc28a8604cc9b31451495690d155194
    # from NVIDIA/hyperflare-inference#74: single W4A16 NVFP4 group targeting routed + MTP experts,
    # empty ignore list, BF16 dense/norms, and FP8 per-tensor PLE.
    cfg = _base_config(
        QWEN38_GEOMETRY,
        ple_embedding_dtype="float8_e4m3fn",
        targets=[r"re:.*mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"],
        ignore=[],
        input_activations=None,
    )
    assert _validate_config(cfg) is QWEN38_GEOMETRY
    layers = qwen38_quantized_layers(cfg, QWEN38_GEOMETRY)
    assert layers[f"{qwen38.PLE_PREFIX}.ngram_embedding"] == {"quant_algo": "FP8"}
    for i in range(QWEN38_GEOMETRY.num_hidden_layers):
        assert layers[f"{qwen38.TEXT_PREFIX}.layers.{i}.mlp.experts"] == {
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "storage": "compressed_tensors",
        }
    assert layers["mtp.layers.0.mlp.experts"] == {
        "quant_algo": "W4A16_NVFP4",
        "group_size": 16,
        "storage": "compressed_tensors",
    }
    # All dense projections remain unquantized (BF16).
    assert f"{qwen38.TEXT_PREFIX}.layers.3.self_attn.o_proj" not in layers
    assert f"{qwen38.TEXT_PREFIX}.layers.0.linear_attn.out_proj" not in layers
