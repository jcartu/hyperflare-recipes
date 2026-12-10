# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA tests for opt-in Qwen3.8/Qwen4-35B target lm_head MXFP8 quantization."""

from dataclasses import dataclass, fields, replace
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, _identity
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY


def test_preparation_config_validates_target_head_quantization():
    from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE, RECIPE

    cfg_none = PreparationConfig()
    assert cfg_none.target_head_quantization is None

    cfg_qwen38 = PreparationConfig(
        parameters=replace(RECIPE.parameters, target_head_quantization="mxfp8"),
    )
    assert cfg_qwen38.target_head_quantization == "mxfp8"

    cfg_qwen4 = PreparationConfig(
        geometry=QWEN4_35B_GEOMETRY,
        parameters=replace(QWEN4_35B_RECIPE.parameters, target_head_quantization="mxfp8"),
    )
    assert cfg_qwen4.target_head_quantization == "mxfp8"

    with pytest.raises(ValueError, match="target head quantization"):
        PreparationConfig(
            parameters=replace(RECIPE.parameters, target_head_quantization="nvfp4"),
        )


@pytest.mark.parametrize(
    ("recipe_attr", "geometry", "expected_tp1_savings"),
    [
        ("RECIPE", QWEN38_GEOMETRY, 595_968_000),
        ("QWEN4_35B_RECIPE", QWEN4_35B_GEOMETRY, 476_774_400),
    ],
)
def test_qwen_parameters_parse_validate_and_adjust_weights_bytes(
    recipe_attr, geometry, expected_tp1_savings,
):
    from ignition.cli import parse_args, preparation
    from ignition.declaration import Checkpoint
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, ParameterScope
    from ignition.registry import ResolvedModel
    from hyperflare_recipes.recipes.qwen38 import recipe as recipe_mod

    recipe = getattr(recipe_mod, recipe_attr)
    checkpoint = recipe.checkpoints[0]
    model = ResolvedModel(recipe, checkpoint)

    default_args = parse_args(["export", checkpoint.alias], recipes=(recipe,))
    default_params = preparation.resolve_parameters(model, default_args)
    assert default_params.target_head_quantization is None

    mxfp8_args = parse_args(
        ["export", checkpoint.alias, "--target-head-quantization", "mxfp8"],
        recipes=(recipe,),
    )
    mxfp8_params = preparation.resolve_parameters(model, mxfp8_args)
    assert mxfp8_params.target_head_quantization == "mxfp8"

    ctx_default = ParameterContext(
        recipe=recipe, checkpoint=checkpoint, root=default_params, defaults=recipe.parameters, world_size=1,
    )
    for capability in ((12, 0), (12, 1), (10, 3)):
        gpu = SimpleNamespace(free_bytes=96 << 30, total_bytes=96 << 30, capability=capability)
        ctx_mxfp8 = ParameterContext(
            recipe=recipe, checkpoint=checkpoint, root=mxfp8_params,
            defaults=recipe.parameters, world_size=1, gpus=(gpu,),
        )
        mxfp8_params.validate(ctx_mxfp8)

    ctx_mxfp8 = ParameterContext(
        recipe=recipe, checkpoint=checkpoint, root=mxfp8_params, defaults=recipe.parameters, world_size=1,
    )
    assert all(k != "target_head_quantization" for k, _, _ in default_params.manifest_parameters(ctx_default))
    assert (
        "target_head_quantization", ParameterScope.TARGET_WEIGHT, "mxfp8",
    ) in mxfp8_params.manifest_parameters(ctx_mxfp8)
    assert "--target-head-quantization" not in default_params.reproduction_args(ctx_default)
    repro = mxfp8_params.reproduction_args(ctx_mxfp8)
    idx = repro.index("--target-head-quantization")
    assert repro[idx:idx + 2] == ["--target-head-quantization", "mxfp8"]

    bad_params = replace(recipe.parameters, target_head_quantization="nvfp4")
    with pytest.raises(UsageError, match="--target-head-quantization nvfp4"):
        bad_params.validate(ParameterContext(
            recipe=recipe, checkpoint=checkpoint, root=bad_params, defaults=recipe.parameters, world_size=1,
        ))

    assert recipe_mod._target_head_mxfp8_savings(geometry) == expected_tp1_savings
    for world_size in (1, 2, 4):
        base_bytes = recipe.weights_bytes(checkpoint, world_size, default_params)
        mxfp8_bytes = recipe.weights_bytes(checkpoint, world_size, mxfp8_params)
        expected_savings = expected_tp1_savings // world_size
        assert base_bytes - mxfp8_bytes == expected_savings

    # Combined MTP expert NVFP4 + target head MXFP8 savings stack cleanly.
    bf16_ckpt = recipe_mod.Qwen38Checkpoint(
        **{f.name: getattr(checkpoint, f.name) for f in fields(Checkpoint)},
        bf16_mtp_experts=True,
    )
    mtp_only = replace(default_params, mtp_expert_quantization="nvfp4")
    both = replace(mtp_only, target_head_quantization="mxfp8")
    mtp_bytes = recipe.weights_bytes(bf16_ckpt, 1, mtp_only)
    both_bytes = recipe.weights_bytes(bf16_ckpt, 1, both)
    assert mtp_bytes - both_bytes == expected_tp1_savings

    # Combining --target-head-quantization mxfp8 with --online-mxfp8 --online-mxfp8-scope all
    # must not double-subtract lm_head savings.
    online_all = replace(
        default_params,
        online_mxfp8=replace(default_params.online_mxfp8, enabled=True, scope="all"),
    )
    online_all_and_target = replace(online_all, target_head_quantization="mxfp8")
    for world_size in (1, 2, 4):
        assert recipe.weights_bytes(checkpoint, world_size, online_all_and_target) == recipe.weights_bytes(
            checkpoint, world_size, online_all
        )


@pytest.mark.parametrize(
    ("recipe_attr", "geometry", "expected_tp1_savings"),
    [
        ("RECIPE", QWEN38_GEOMETRY, 595_968_000),
        ("QWEN4_35B_RECIPE", QWEN4_35B_GEOMETRY, 476_774_400),
    ],
)
def test_target_head_quantization_interacts_cleanly_with_native_mxfp8_lm_head(
    monkeypatch, recipe_attr, geometry, expected_tp1_savings,
):
    from ignition.declaration import Checkpoint
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.recipes.qwen38 import bootstrap, recipe as recipe_mod

    recipe = getattr(recipe_mod, recipe_attr)
    base_ckpt = recipe.checkpoints[0]
    base_fields = {f.name: getattr(base_ckpt, f.name) for f in fields(Checkpoint)}
    bf16_ckpt = recipe_mod.Qwen38Checkpoint(**base_fields, mxfp8_lm_head=False)
    native_mxfp8_ckpt = recipe_mod.Qwen38Checkpoint(**base_fields, mxfp8_lm_head=True)

    default_params = recipe.parameters
    mxfp8_params = replace(default_params, target_head_quantization="mxfp8")

    # validate() accepts BF16 checkpoints and rejects checkpoint-native MXFP8 lm_head.
    ctx_bf16 = ParameterContext(
        recipe=recipe, checkpoint=bf16_ckpt, root=mxfp8_params, defaults=default_params, world_size=1,
    )
    mxfp8_params.validate(ctx_bf16)

    ctx_native = replace(ctx_bf16, checkpoint=native_mxfp8_ckpt)
    with pytest.raises(UsageError, match="--target-head-quantization requires BF16"):
        mxfp8_params.validate(ctx_native)
    default_params.validate(replace(ctx_native, root=default_params))

    # adjust_weights_bytes() subtracts only when checkpoint.mxfp8_lm_head is False.
    for world_size in (1, 2, 4):
        assert (
            recipe.weights_bytes(bf16_ckpt, world_size, default_params)
            - recipe.weights_bytes(bf16_ckpt, world_size, mxfp8_params)
            == expected_tp1_savings // world_size
        )
        assert recipe.weights_bytes(native_mxfp8_ckpt, world_size, mxfp8_params) == recipe.weights_bytes(
            native_mxfp8_ckpt, world_size, default_params
        )

    # bootstrap.prepare_model() fails fast after checkpoint inspection before ModelWeights.load.
    load_called = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    monkeypatch.setattr(
        bootstrap,
        "inspect_qwen38_checkpoint",
        lambda _snap: SimpleNamespace(
            geometry=geometry,
            quantized_layers={"lm_head": {"quant_algo": "MXFP8", "group_size": 32}},
        ),
    )
    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        classmethod(lambda cls, *a, **kw: load_called.append(True)),
    )
    cfg = bootstrap.PreparationConfig(
        parameters=mxfp8_params,
        geometry=geometry,
        snapshot_budget_bytes=256 << 20,
    )
    with pytest.raises(ValueError, match="vocabulary head conversion requires BF16"):
        bootstrap.prepare_model("/tmp/fake-snap", cfg)
    assert load_called == []


@pytest.mark.parametrize("native_mxfp8", [False, True])
@pytest.mark.parametrize("target_head_quantization", [None, "mxfp8"])
def test_model_weights_load_sets_temporary_for_target_head_quantization(
    monkeypatch, native_mxfp8, target_head_quantization,
):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38 import checkpoint_schema, decoder as decoder_mod

    mini_geometry = replace(QWEN4_35B_GEOMETRY, num_hidden_layers=0)
    shard = TensorParallelShard(0, 2)
    loaded_calls = []

    meta_head = torch.nn.Parameter(torch.empty((4, 32), dtype=torch.bfloat16, device="meta"), requires_grad=False)
    packed_mxfp8 = SimpleNamespace(tag="native_mxfp8")
    bf16_tensor = torch.zeros((128, 128), dtype=torch.bfloat16)

    class FakeModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = meta_head

    class FakeLanguageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = FakeModule()
            self.hyper_connection_mixer = SimpleNamespace(block_inject_weight=None)
            self.layers = torch.nn.ModuleList()

    class FakeTree(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = FakeModule()
            self.model = SimpleNamespace(language_model=FakeLanguageModel(), visual=object())
            self._extra = {}

        def get_submodule(self, name):
            if name == "lm_head":
                return self.lm_head
            if name == f"{checkpoint_schema.TEXT_PREFIX}.embed_tokens":
                return self.model.language_model.embed_tokens
            if name == f"{checkpoint_schema.TEXT_PREFIX}.hyper_connection_mixer":
                return self.model.language_model.hyper_connection_mixer
            return self._extra.setdefault(name, SimpleNamespace(block_inject_weight=None))

    class FakeLoader:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load_tensors(self, paths, extents=None, *, temporary=False):
            return [torch.zeros((4, 32), dtype=torch.bfloat16) for _ in paths]

        def load_linear(self, prefix, *, rows=None, columns=None, temporary=False):
            loaded_calls.append((prefix, rows, columns, temporary))
            return packed_mxfp8 if native_mxfp8 else bf16_tensor

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    monkeypatch.setattr(decoder_mod, "device_memory_info", lambda _dev: (64 << 30, 64 << 30))
    monkeypatch.setattr(decoder_mod, "allocated_tensor_bytes", lambda _dev: 0)
    monkeypatch.setattr(decoder_mod, "create_model_tree", lambda _m: FakeTree())
    monkeypatch.setattr(decoder_mod, "packed_down_projection", lambda _m: None)
    monkeypatch.setattr(decoder_mod, "QwenWeightLoader", FakeLoader)
    monkeypatch.setattr(decoder_mod.VisionWeights, "load", classmethod(lambda cls, visual, loader: None))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev: None)

    manifest = SimpleNamespace(
        geometry=mini_geometry,
        tensors={},
        quantized_layers={"lm_head": {"quant_algo": "MXFP8", "group_size": 32}} if native_mxfp8 else {},
    )
    weights = decoder_mod.ModelWeights.load(
        manifest,
        torch.device("cuda", 0),
        shard=shard,
        target_head_quantization=target_head_quantization,
    )
    expected_temporary = target_head_quantization is not None and not native_mxfp8
    assert loaded_calls == [("lm_head", shard.partition(mini_geometry.vocab_size), None, expected_temporary)]
    if native_mxfp8:
        assert weights.lm_head is packed_mxfp8
        assert weights.target_lm_head is packed_mxfp8
    else:
        assert weights.lm_head is None
        assert weights.target_lm_head is weights.tree.lm_head.weight


@pytest.mark.parametrize("geometry", [QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY])
def test_identity_distinguishes_target_head_quantization(geometry):
    from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE, RECIPE

    active = QWEN4_35B_RECIPE if geometry is QWEN4_35B_GEOMETRY else RECIPE
    manifest = SimpleNamespace(
        geometry=geometry,
        headers_sha256="headers-sha",
        metadata_sha256={"config.json": "config-sha"},
    )
    cfg_default = PreparationConfig(geometry=geometry, parameters=active.parameters)
    cfg_mxfp8 = PreparationConfig(
        geometry=geometry,
        parameters=replace(active.parameters, target_head_quantization="mxfp8"),
    )
    assert _identity(manifest, 1, config=cfg_default) != _identity(manifest, 1, config=cfg_mxfp8)


def test_non_sampling_decoder_keeps_lm_head_none_with_quantized_target_head(monkeypatch):
    import hyperflare_recipes.components.gated_delta as gdn_mod
    import hyperflare_recipes.components.linear as linear_mod
    import hyperflare_recipes.recipes.qwen38.attention as attention_mod
    from tests.recipes.test_qwen38_bootstrap import _build_stub_decoder_env

    decoder_mod, weights, scratch, state, qsa_states, _ = _build_stub_decoder_env(
        monkeypatch, tokens=512, rows=1, mode="prefill"
    )
    base_dummy = attention_mod.PreparedAttention

    class _CompatDummyOp(base_dummy):
        all_inputs_encoded = False
        accepts_input_encoded = False

    monkeypatch.setattr(attention_mod, "PreparedAttention", _CompatDummyOp)
    monkeypatch.setattr(gdn_mod, "PreparedGDN", _CompatDummyOp)
    quantized_calls = []
    monkeypatch.setattr(
        linear_mod,
        "QuantizedProjection",
        lambda *a, **kw: quantized_calls.append((a, kw)) or _CompatDummyOp(*a, **kw),
    )

    quantized_head = object()
    weights.target_lm_head = quantized_head
    nonterm = decoder_mod.PreparedDecoder(
        weights, scratch, state, qsa_states, None, None, None,
        None, None, None, session=None, name="prefill512", sample=False,
    )
    assert nonterm.lm_head is None
    assert not quantized_calls

    workspace = object()
    term = decoder_mod.PreparedDecoder(
        weights, scratch, state, qsa_states, None, None, workspace,
        None, None, None, session=None, name="prefill512_term", sample=True,
    )
    assert term.lm_head is not None
    assert len(quantized_calls) == 1
    args, kwargs = quantized_calls[0]
    assert args[1] is quantized_head
    assert kwargs["activation_mode"] == "auto"
    assert kwargs["workspace"] is workspace


@pytest.mark.parametrize(
    ("draft_head", "lm_head_is_tensor", "vocabulary_runtime", "expected_cls", "expected_mode"),
    [
        ("nvfp4_draft", False, None, "quantized", "a16"),
        ("nvfp4_draft", False, "vocab_rt", "vocab", "a16"),
        (None, True, None, "unquantized", None),
    ],
)
def test_mtp_layer_keeps_nvfp4_draft_head_a16_when_lm_head_cleared(
    monkeypatch, draft_head, lm_head_is_tensor, vocabulary_runtime, expected_cls, expected_mode,
):
    from hyperflare_recipes.components import vocabulary as vocab_mod
    from hyperflare_recipes.recipes.qwen38 import mtp as mtp_mod

    recorded = []

    class _StubHC:
        def __init__(self, *args, **kwargs):
            pass

        def prepare_combine_norm(self, *args, **kwargs):
            pass

    class _StubProj:
        def __init__(self, kind, *args, **kwargs):
            recorded.append((kind, args, kwargs))

    monkeypatch.setattr(mtp_mod, "PreparedEmbedding", lambda *a, **kw: object())
    monkeypatch.setattr(mtp_mod, "PreparedMTPFeedback", lambda *a, **kw: object())
    monkeypatch.setattr(mtp_mod, "PreparedHyperconnection", _StubHC)
    monkeypatch.setattr(mtp_mod, "PreparedAttention", lambda *a, **kw: object())
    monkeypatch.setattr(mtp_mod, "PreparedQwenMoe", lambda *a, **kw: SimpleNamespace(output=None, experts=None))
    monkeypatch.setattr(mtp_mod, "UnquantizedProjection", lambda *a, **kw: _StubProj("unquantized", *a, **kw))
    monkeypatch.setattr(mtp_mod, "QuantizedProjection", lambda *a, **kw: _StubProj("quantized", *a, **kw))
    monkeypatch.setattr(
        vocab_mod, "PreparedVocabularyProjection", lambda *a, **kw: _StubProj("vocab", *a, **kw),
    )

    @dataclass(frozen=True)
    class _StubHCScratch:
        block_input: object = None

    tokens, rows, hidden = 4, 2, 64
    residual_width = 4 * hidden
    target_hidden = torch.zeros((tokens, residual_width), dtype=torch.bfloat16)
    residual = torch.zeros((tokens, residual_width), dtype=torch.bfloat16)
    token_ids = torch.zeros((tokens,), dtype=torch.int64)
    output_indices = torch.zeros((rows,), dtype=torch.int64)
    metadata = SimpleNamespace(request_ids=torch.zeros((tokens,), dtype=torch.int32))
    scratch = SimpleNamespace(
        residual=residual,
        hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        selected_hidden=torch.zeros((rows, hidden), dtype=torch.bfloat16),
        logits=torch.zeros((rows, 128), dtype=torch.bfloat16),
        local_logits=torch.zeros((rows, 64), dtype=torch.bfloat16),
        embedding=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        embedding_ids=token_ids,
        hyperconnection=_StubHCScratch(),
        qsa=SimpleNamespace(output=None),
        moe=None,
    )
    layer = SimpleNamespace(
        attn_hyper_connection=object(),
        self_attn=object(),
        mlp_hyper_connection=object(),
    )
    module = SimpleNamespace(layers=[layer], hyper_connection_mixer=object())
    lm_head = torch.zeros((128, hidden), dtype=torch.bfloat16) if lm_head_is_tensor else None
    weights = SimpleNamespace(
        module=module,
        attention=object(),
        moe=object(),
        embedding=object(),
        lm_head=lm_head,
        draft_head=object() if draft_head is not None else None,
    )
    workspace = object()
    mtp_mod.PreparedMTP(
        weights, scratch, token_ids, target_hidden, None, metadata, None, workspace,
        output_indices=output_indices, session=None, name="mtp",
        vocabulary_runtime=vocabulary_runtime,
    )

    assert len(recorded) == 1
    kind, args, kwargs = recorded[0]
    assert kind == expected_cls
    expected_head = weights.draft_head if draft_head is not None else weights.lm_head
    assert args[1] is expected_head
    if expected_mode is not None:
        assert kwargs["activation_mode"] == expected_mode
        assert kwargs["workspace"] is workspace


def test_mxfp8_packed_bytes_helper():
    from hyperflare_recipes.parameters import mxfp8_packed_bytes

    assert mxfp8_packed_bytes(248320, 2560) == 675_430_400
    assert mxfp8_packed_bytes(248320, 2048) == 540_344_320
    with pytest.raises(ValueError, match="128-aligned"):
        mxfp8_packed_bytes(192, 256)
    with pytest.raises(ValueError, match="128-aligned"):
        mxfp8_packed_bytes(0, 256)


@pytest.mark.parametrize("has_draft_head,expected_mode", [(False, "auto"), (True, "a16")])
def test_qwen38_dflash_speculative_preparation_head_activation_mode(monkeypatch, has_draft_head, expected_mode):
    import hyperflare_recipes.recipes.qwen38.dflash as qwen_dflash
    from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY

    monkeypatch.setattr(qwen_dflash.GDNLayerRecords, "allocate", lambda *a, **kw: SimpleNamespace())

    target_head = object()
    draft_head = object() if has_draft_head else None
    weights = SimpleNamespace(
        geometry=QWEN38_GEOMETRY,
        shard=TensorParallelShard(0, 1),
        lora=None,
        target_lm_head=target_head,
    )
    draft_config = SimpleNamespace(
        block_size=8,
        text=dict(hidden_size=2560, intermediate_size=6144, vocab_size=256, dflash_config={"conv_kernel_size": 4, "conv_group_size": 16, "selector_top_k": 16}),
        attention=DraftAttentionGeometry(32, 8, 128, 128, 128, 10000., 2048),
    )
    pool = SimpleNamespace(
        backing=torch.empty((1,), device="cpu"),
        gdn={0: SimpleNamespace(recurrent=torch.empty((1, 16, 128, 128), device="cpu"))},
    )
    requests = SimpleNamespace(
        capacity=2,
        generation=torch.zeros((2,), dtype=torch.int64),
    )
    prep = qwen_dflash.SpeculativePreparation(
        weights=weights, draft_weights=SimpleNamespace(), draft_config=draft_config,
        draft_embedding=torch.empty((256, 2560), dtype=torch.bfloat16),
        draft_head=draft_head, pool=pool, requests=requests, inputs=SimpleNamespace(),
        scratch=SimpleNamespace(), completion=SimpleNamespace(), frame=SimpleNamespace(),
        sequence=SimpleNamespace(), session=SimpleNamespace(), workspaces=SimpleNamespace(),
        rotary=SimpleNamespace(), cache=SimpleNamespace(), table=SimpleNamespace(),
        context=2048, prefill_capacity=2048, max_cache_pages=32, verification_width=8,
    )
    assert prep.forwards.draft.keywords["head"] is (draft_head if has_draft_head else target_head)
    assert prep.forwards.draft.keywords["head_activation_mode"] == expected_mode


@pytest.mark.parametrize("shortlist_only", [True, False])
@pytest.mark.parametrize("head_activation_mode", ["auto", "a16"])
def test_dflash2_prepared_draft_honors_head_activation_mode(monkeypatch, shortlist_only, head_activation_mode):
    import hyperflare_recipes.components.dflash2 as dflash2_mod
    from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
    from hyperflare_recipes.components.parallel import TensorParallelShard

    seen = []

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.projected = torch.empty((1,))

        def functional(self, **kwargs):
            return self

    class _StubVocab(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            seen.append((args[1], kwargs["activation_mode"], kwargs.get("gather", True)))

    monkeypatch.setattr(dflash2_mod, "PreparedShardedEmbedding", _StubOp)
    monkeypatch.setattr(dflash2_mod, "PreparedVocabularyProjection", _StubVocab)
    monkeypatch.setattr(dflash2_mod, "PreparedCandidateSelector", _StubOp)
    monkeypatch.setattr(dflash2_mod, "persistent_copy", lambda t: t)

    draft_config = SimpleNamespace(
        block_size=8,
        text=dict(hidden_size=128, intermediate_size=256, vocab_size=256, rms_norm_eps=1e-6,
                  dflash_config={"selector_top_k": 16, "conv_kernel_size": 4, "conv_group_size": 16}),
        attention=DraftAttentionGeometry(4, 2, 32, 32, 32, 10000., 64),
    )
    shard = TensorParallelShard(0, 1)
    scratch = dflash2_mod.DraftScratch.allocate(draft_config, shard, 8, "cpu")
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=draft_config),
        shard=shard,
        draft=SimpleNamespace(
            layers=[],
            norm=torch.ones(128, dtype=torch.bfloat16),
            selector=SimpleNamespace(),
        ),
    )
    metadata = SimpleNamespace(starts=torch.zeros((1,), dtype=torch.int64), token_ids=torch.zeros((8,), dtype=torch.int64), live_counts=torch.ones((1,), dtype=torch.int32))
    embedding = torch.zeros((256, 128), dtype=torch.bfloat16)
    head = object()

    dflash2_mod.PreparedDraft(
        weights, scratch, metadata, SimpleNamespace(),
        runtime=None, vocabulary_runtime=None, embedding_runtime=None,
        coordinator=None, session=SimpleNamespace(), name="draft", workspace=None,
        embedding=embedding, head=head, output_multiplier=1.0, final_logit_softcapping=None,
        shortlist_only=shortlist_only, head_activation_mode=head_activation_mode,
    )
    assert seen == [(head, head_activation_mode, not shortlist_only)]


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA device and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("rows", [1, 8, 32])
@torch.no_grad()
def test_mxfp8_target_head_projection_matches_bf16_and_saves_memory(rows):
    from ignition.preparation.persistent import allocated_tensor_bytes
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

    device = torch.device("cuda:0")
    vocab, hidden = 4096, 2560
    g = torch.Generator(device=device).manual_seed(1234)
    weight = (torch.randn((vocab, hidden), generator=g, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    x = torch.randn((rows, hidden), generator=g, device=device, dtype=torch.bfloat16).contiguous()
    # Add a realistic LM logit margin on one target token per row.
    targets = torch.arange(rows, device=device) * 97 + 13
    x = (x + 10.0 * weight[targets]).contiguous()

    before = allocated_tensor_bytes(device)
    mxfp8_weight = mxfp8_draft_head(weight)
    mxfp8_bytes = allocated_tensor_bytes(device) - before
    assert 0 < mxfp8_bytes < weight.nbytes * 0.60

    out_bf16 = torch.empty((rows, vocab), dtype=torch.bfloat16, device=device)
    out_mxfp8 = torch.empty((rows, vocab), dtype=torch.bfloat16, device=device)
    arena = ScratchArena(device)
    with preparation_session(device=device, checkpoint="test", autotune_effort="off") as session:
        p_bf16 = UnquantizedProjection(x, weight, out_bf16, session=session, name="bf16_head")
        p_mxfp8 = QuantizedProjection(
            x, mxfp8_weight, out_mxfp8, session=session, name="mxfp8_head",
            activation_mode="auto", workspace=arena,
        )
        p_bf16.functional(session=session)
        p_mxfp8.functional(session=session)
        session.register_scratch(arena)
        session.tune()
        ref = p_bf16(x).float()
        got = p_mxfp8(x).float()

    cos = torch.nn.functional.cosine_similarity(ref, got, dim=-1).min().item()
    assert cos > 0.997, f"cosine similarity too low: {cos}"
    assert torch.equal(ref.argmax(-1), got.argmax(-1)), "top-1 argmax diverged"
