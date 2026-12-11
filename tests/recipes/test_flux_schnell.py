# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and parity tests for the FLUX.1-schnell Flare v0.7.4 diffusion recipe."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from google.protobuf import json_format
from ignition.components.sampling import ERROR, INACTIVE, RUNNING
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.diffusion import diffusion_server_config
from ignition.preparation.frontend import frontend_assets, prepare_frontend
import pytest
import torch

from hyperflare_recipes.components.flux_vae import FluxVaeConfig, FluxVaeDecoder
from hyperflare_recipes.recipes import aliases, recipes
from hyperflare_recipes.recipes.flux_schnell.bootstrap import (
    CLIP_POOLED_DIM,
    DEFAULT_RESOLUTIONS,
    DEFAULT_STEPS,
    LATENT_BYTES,
    LATENT_OFFSET,
    MAX_PATCH_TOKENS,
    MAX_PROMPT_TOKENS,
    PATCH_DIM,
    STATE_ROW_BYTES,
    T5_HIDDEN_SIZE,
    _StateViews,
    build_signatures_and_contract,
    patch_tokens_for_resolution,
)
from hyperflare_recipes.recipes.flux_schnell.clip_bpe import (
    CLIP_BOS_ID,
    CLIP_EOS_ID,
    CLIP_MAX_LENGTH,
    T5ToClipBpeTranscoder,
)
from hyperflare_recipes.recipes.flux_schnell.config import (
    ClipTextConfig,
    FluxSchnellSchedulerConfig,
    FluxTransformerConfig,
    T5EncoderConfig,
)
from hyperflare_recipes.recipes.flux_schnell.text_encoders import (
    ClipTextEncoder,
    FluxDualTextEncoder,
    T5TextEncoder,
    load_clip_text_encoder,
)
from hyperflare_recipes.recipes.flux_schnell.transformer import (
    FluxTransformer2D,
    pack_latents,
    unpack_latents,
)

_FLUX_SNAPSHOT_ENV = os.environ.get("FLARE_FLUX_SCHNELL_SNAPSHOT")
_FLUX_SNAPSHOT = Path(_FLUX_SNAPSHOT_ENV) if _FLUX_SNAPSHOT_ENV else None
_HAS_SNAPSHOT = _FLUX_SNAPSHOT is not None and (_FLUX_SNAPSHOT / "model_index.json").is_file()
_HAS_DIFFUSERS = importlib.util.find_spec("diffusers") is not None


def test_flux_schnell_recipe_registered_and_contract_valid() -> None:
    by_name = {r.name: r for r in recipes()}
    assert "flux_schnell" in by_name
    recipe = by_name["flux_schnell"]
    assert recipe.served_model_name == "FLUX.1-schnell"
    assert recipe.context == MAX_PROMPT_TOKENS
    assert recipe.page_tokens == 0
    assert recipe.verification_rows == 0
    assert recipe.sampling_defaults is None
    assert "flux-schnell" in aliases()

    assert STATE_ROW_BYTES % 256 == 0
    assert LATENT_OFFSET == 0
    assert LATENT_BYTES % 256 == 0

    signatures, model_contract = build_signatures_and_contract()
    assert set(signatures.keys()) == {
        f"encode_b1_{MAX_PROMPT_TOKENS}",
        "denoise_b1_4096",
        "denoise_b1_3840",
        "decode_b1_1024x1024",
        "decode_b1_1280x768",
        "decode_b1_768x1280",
    }
    assert model_contract["vocabulary"] == 0
    assert model_contract["input_vocabulary"] == 32128
    assert model_contract["cache"]["page_tokens"] == 0
    assert model_contract["iteration_bounds"] == {
        "default_steps": DEFAULT_STEPS,
        "min_steps": 1,
        "max_steps": 8,
    }
    wire = json_format.ParseDict(model_contract, pb.ModelContract())
    assert wire.input_vocabulary == 32128
    assert len(wire.graphs) == 6

    # Verify StateViews aliasing without overlap.
    pool = torch.zeros((3, STATE_ROW_BYTES), dtype=torch.uint8)
    views = _StateViews(pool)
    assert views.latents.shape == (3, MAX_PATCH_TOKENS, PATCH_DIM)
    assert views.t5_embeds.shape == (3, MAX_PROMPT_TOKENS, T5_HIDDEN_SIZE)
    assert views.clip_pool.shape == (3, CLIP_POOLED_DIM)
    views.latents[1].fill_(1.5)
    views.t5_embeds[1].fill_(2.0)
    views.clip_pool[1].fill_(-0.5)
    assert torch.all(views.latents[1] == 1.5)
    assert torch.all(views.t5_embeds[1] == 2.0)
    assert torch.all(views.clip_pool[1] == -0.5)
    assert torch.all(views.latents[2] == 0.0)


def test_pack_unpack_latents_roundtrip_and_resolution_validation() -> None:
    for w, h, _ in DEFAULT_RESOLUTIONS:
        pt = patch_tokens_for_resolution(w, h)
        assert pt == (w // 16) * (h // 16)
        x = torch.randn(1, 16, h // 8, w // 8)
        packed = pack_latents(x)
        assert packed.shape == (1, pt, 64)
        unpacked = unpack_latents(packed, h // 8, w // 8)
        assert torch.equal(x, unpacked)

    with pytest.raises(ValueError, match="multiples of 16"):
        patch_tokens_for_resolution(1020, 1024)
    with pytest.raises(ValueError, match="expected <="):
        patch_tokens_for_resolution(2048, 2048)


def test_t5_encoder_matches_transformers_reference_cpu() -> None:
    from transformers import T5Config, T5EncoderModel

    torch.manual_seed(0)
    hf_cfg = T5Config(
        vocab_size=256,
        d_model=64,
        d_kv=16,
        d_ff=128,
        num_layers=2,
        num_heads=4,
        relative_attention_num_buckets=16,
        relative_attention_max_distance=32,
        layer_norm_epsilon=1e-6,
        is_gated_act=True,
        dense_act_fn="gelu_new",
        feed_forward_proj="gated-gelu",
        dropout_rate=0.0,
    )
    ref = T5EncoderModel(hf_cfg).eval()

    ours_cfg = T5EncoderConfig(
        vocab_size=256,
        d_model=64,
        d_kv=16,
        d_ff=128,
        num_layers=2,
        num_heads=4,
        relative_attention_num_buckets=16,
        relative_attention_max_distance=32,
        layer_norm_epsilon=1e-6,
        max_sequence_length=32,
    )
    ours = T5TextEncoder(ours_cfg).eval()

    mapped: dict[str, torch.Tensor] = {}
    for k, v in ref.state_dict().items():
        if k in ("shared.weight", "encoder.embed_tokens.weight"):
            mapped["shared.weight"] = v
        elif k == "encoder.final_layer_norm.weight":
            mapped["final_layer_norm.weight"] = v
        elif k.startswith("encoder.block."):
            parts = k.split(".")
            idx = parts[2]
            sub = ".".join(parts[3:])
            if sub == "layer.0.layer_norm.weight":
                mapped[f"blocks.{idx}.norm1.weight"] = v
            elif sub.startswith("layer.0.SelfAttention."):
                mapped[f"blocks.{idx}.attn.{sub[len("layer.0.SelfAttention."):]}"] = v
            elif sub == "layer.1.layer_norm.weight":
                mapped[f"blocks.{idx}.norm2.weight"] = v
            elif sub.startswith("layer.1.DenseReluDense."):
                mapped[f"blocks.{idx}.ffn.{sub[len("layer.1.DenseReluDense."):]}"] = v
    missing, unexpected = ours.load_state_dict(mapped, strict=True)
    assert not missing and not unexpected

    ids = torch.randint(0, 256, (2, 32), dtype=torch.long)
    with torch.no_grad():
        ref_out = ref(ids).last_hidden_state
        ours_out = ours(ids)
    max_diff = (ref_out - ours_out).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(ref_out.flatten(), ours_out.flatten(), dim=0).item()
    assert max_diff < 1e-5, f"T5 max_diff={max_diff}"
    assert cos > 0.999999, f"T5 cos={cos}"


def test_clip_encoder_matches_transformers_reference_cpu() -> None:
    from transformers import CLIPTextConfig as HFClipTextConfig, CLIPTextModel

    torch.manual_seed(1)
    hf_cfg = HFClipTextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        layer_norm_eps=1e-5,
        hidden_act="quick_gelu",
        bos_token_id=254,
        eos_token_id=255,
    )
    ref = CLIPTextModel(hf_cfg).eval()
    ours_cfg = ClipTextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        layer_norm_eps=1e-5,
        bos_token_id=254,
        eos_token_id=255,
    )
    ours = ClipTextEncoder(ours_cfg).eval()

    mapped: dict[str, torch.Tensor] = {}
    for k, v in ref.state_dict().items():
        k_norm = k[len("text_model.") :] if k.startswith("text_model.") else k
        if k_norm == "embeddings.token_embedding.weight":
            mapped["token_embedding.weight"] = v
        elif k_norm == "embeddings.position_embedding.weight":
            mapped["position_embedding.weight"] = v
        elif k_norm.startswith("encoder.layers."):
            mapped[k_norm[len("encoder.") :]] = v
        elif k_norm.startswith("final_layer_norm."):
            mapped[k_norm] = v
    missing, unexpected = ours.load_state_dict(mapped, strict=True)
    assert not missing and not unexpected

    ids = torch.full((2, 32), 255, dtype=torch.long)
    ids[:, 0] = 254
    ids[0, 1:9] = torch.randint(0, 250, (8,))
    ids[1, 1:17] = torch.randint(0, 250, (16,))
    with torch.no_grad():
        ref_pool = ref(ids).pooler_output
        ours_pool = ours(ids)
    max_diff = (ref_pool - ours_pool).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(ref_pool.flatten(), ours_pool.flatten(), dim=0).item()
    assert max_diff < 1e-5, f"CLIP max_diff={max_diff}"
    assert cos > 0.999999, f"CLIP cos={cos}"


def test_prepare_t5_ids_appends_eos_and_pads() -> None:
    t5 = T5TextEncoder(
        T5EncoderConfig(
            vocab_size=64, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2, max_sequence_length=8
        )
    )
    clip = ClipTextEncoder(
        ClipTextConfig(
            vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            max_position_embeddings=8,
        )
    )
    dummy_bpe = T5ToClipBpeTranscoder(
        t5_bytes=torch.zeros((64, 4), dtype=torch.uint8),
        t5_lens=torch.zeros((64,), dtype=torch.int32),
        byte_to_mid=torch.zeros((256,), dtype=torch.int32),
        byte_to_eow=torch.zeros((256,), dtype=torch.int32),
        ht_key=torch.full((131072,), -1, dtype=torch.int32),
        ht_rank=torch.full((131072,), 1 << 30, dtype=torch.int32),
        ht_merged=torch.full((131072,), -1, dtype=torch.int32),
        max_probe=1,
    )
    dual = FluxDualTextEncoder(t5, dummy_bpe, clip)
    raw = torch.tensor([[10, 11, 12, 99, 99, 99, 99, 99], [5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.int32)
    qlen = torch.tensor([3, 8], dtype=torch.int32)
    out = dual.prepare_t5_ids(raw, qlen)
    assert out[0].tolist() == [10, 11, 12, 1, 0, 0, 0, 0]
    assert out[1].tolist() == [5, 6, 7, 8, 9, 10, 11, 1]


@pytest.mark.skipif(not _HAS_DIFFUSERS, reason="diffusers not installed")
@pytest.mark.parametrize("w_px,h_px", [(256, 256), (384, 256), (256, 384)])
@pytest.mark.parametrize("steps", [1, 2, 4, 8])
def test_flux_transformer_matches_diffusers_reference_cpu(w_px: int, h_px: int, steps: int) -> None:
    from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
    from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
    import numpy as np

    torch.manual_seed(7)
    ref = FluxTransformer2DModel(
        patch_size=1,
        in_channels=16,
        out_channels=16,
        num_layers=2,
        num_single_layers=2,
        attention_head_dim=32,
        num_attention_heads=4,
        joint_attention_dim=64,
        pooled_projection_dim=32,
        guidance_embeds=False,
        axes_dims_rope=(4, 14, 14),
    ).eval()

    ours_cfg = FluxTransformerConfig(
        in_channels=16,
        out_channels=16,
        num_layers=2,
        num_single_layers=2,
        attention_head_dim=32,
        num_attention_heads=4,
        joint_attention_dim=64,
        pooled_projection_dim=32,
        patch_size=1,
        guidance_embeds=False,
        axes_dims_rope=(4, 14, 14),
    )
    ours = FluxTransformer2D(ours_cfg).eval()
    missing, unexpected = ours.load_state_dict(ref.state_dict(), strict=True)
    assert not missing and not unexpected

    h_t, w_t = h_px // 16, w_px // 16
    s_img = h_t * w_t
    s_txt = 16
    x = torch.randn(1, s_img, 16)
    enc = torch.randn(1, s_txt, 64)
    pooled = torch.randn(1, 32)

    img_ids = torch.zeros(h_t, w_t, 3)
    img_ids[..., 1] = torch.arange(h_t)[:, None]
    img_ids[..., 2] = torch.arange(w_t)[None, :]
    img_ids = img_ids.reshape(s_img, 3)
    txt_ids = torch.zeros(s_txt, 3)

    # Compare multi-step FlowMatch Euler rollout across n_steps in (1, 2, 4, 8) against diffusers!
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
    sigmas = np.linspace(1.0, 1.0 / steps, steps)
    sched.set_timesteps(sigmas=sigmas, device="cpu")

    lat_ref = x.clone()
    lat_ours = x.clone()
    width_t = torch.tensor([w_px], dtype=torch.int32)
    n_steps = torch.tensor([steps], dtype=torch.int32)
    with torch.no_grad():
        for k, t in enumerate(sched.timesteps):
            pred_ref = ref(
                hidden_states=lat_ref,
                encoder_hidden_states=enc,
                pooled_projections=pooled,
                timestep=t.unsqueeze(0) / 1000.0,
                img_ids=img_ids,
                txt_ids=txt_ids,
                return_dict=False,
            )[0]
            lat_ref = sched.step(pred_ref, t, lat_ref, return_dict=False)[0]
            lat_ours = ours.denoise_step(
                lat_ours,
                enc,
                pooled,
                torch.tensor([k], dtype=torch.int32),
                n_steps,
                width_t,
            )

    max_diff = (lat_ref - lat_ours).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(lat_ref.flatten(), lat_ours.flatten(), dim=0).item()
    assert max_diff < 1e-5, f"FluxTransformer2D {w_px}x{h_px} max_diff={max_diff}"
    assert cos > 0.999999, f"FluxTransformer2D {w_px}x{h_px} cos={cos}"


@pytest.mark.skipif(not _HAS_SNAPSHOT, reason="FLUX.1-schnell snapshot not present locally")
def test_real_snapshot_configs_frontend_clip_bpe_and_strict_keys() -> None:
    assert _FLUX_SNAPSHOT is not None
    from safetensors import safe_open
    from tokenizers import Tokenizer
    from transformers import CLIPTextModel, CLIPTokenizer, T5TokenizerFast

    # 1. Validate all real snapshot JSON configs.
    clip_cfg = ClipTextConfig.from_file(_FLUX_SNAPSHOT / "text_encoder" / "config.json")
    t5_cfg = T5EncoderConfig.from_file(_FLUX_SNAPSHOT / "text_encoder_2" / "config.json")
    tr_cfg = FluxTransformerConfig.from_file(_FLUX_SNAPSHOT / "transformer" / "config.json")
    sc_cfg = FluxSchnellSchedulerConfig.from_file(_FLUX_SNAPSHOT / "scheduler" / "scheduler_config.json")
    vae_cfg = FluxVaeConfig.from_file(_FLUX_SNAPSHOT / "vae" / "config.json")
    assert clip_cfg.hidden_size == 768
    assert t5_cfg.d_model == 4096 and t5_cfg.num_layers == 24
    assert tr_cfg.num_layers == 19 and tr_cfg.num_single_layers == 38 and tr_cfg.guidance_embeds is False
    assert sc_cfg.shift == 1.0 and sc_cfg.use_dynamic_shifting is False
    assert vae_cfg.scaling_factor == pytest.approx(0.3611) and vae_cfg.shift_factor == pytest.approx(0.1159)

    # 2. Validate Flare v0.7.4 PROMPT_RAW_TEXT frontend + diffusion_server_config.
    tok_dir = _FLUX_SNAPSHOT / "tokenizer_2"
    frontend = prepare_frontend(tok_dir, eos_token_ids=(), prompt_encoder="PROMPT_RAW_TEXT", encode_only=True)
    assets = frontend_assets(tok_dir, prompt_encoder="PROMPT_RAW_TEXT")
    assert frontend["prompt_encoder"] == 4
    assert "tokenizer" in assets and "chat_template" not in assets
    _, model_contract = build_signatures_and_contract(input_vocabulary=t5_cfg.vocab_size)
    srv = diffusion_server_config(
        model_id="FLUX.1-schnell",
        identity="test-identity",
        model_contract=model_contract,
        max_sequence_tokens=MAX_PROMPT_TOKENS,
        state_rows=2,
        frontend=frontend,
        assets=assets,
        max_active=2,
        served_names=("FLUX.1-schnell", "flux-schnell"),
    )
    assert srv["pages"] == 0 and srv["state_rows"] == 2

    # 3. Verify T5ToClipBpeTranscoder bit-exactness across diverse prompts (including empty & >77 tokens).
    transcoder = T5ToClipBpeTranscoder.from_snapshot(_FLUX_SNAPSHOT, device="cpu")
    clip_tok = CLIPTokenizer.from_pretrained(str(_FLUX_SNAPSHOT / "tokenizer"), local_files_only=True)
    t5_tok = T5TokenizerFast.from_pretrained(str(_FLUX_SNAPSHOT / "tokenizer_2"), local_files_only=True)
    rust_tok = Tokenizer.from_file(str(_FLUX_SNAPSHOT / "tokenizer_2" / "tokenizer.json"))
    rust_tok.no_truncation()
    rust_tok.no_padding()

    prompts = [
        "",
        "apple",
        "A cat holding a sign that says hello world",
        "Cyberpunk neon Tokyo street at night in pouring rain, reflective puddles, 8k photorealistic",
        "Oil painting of a medieval castle on a misty cliff at sunrise, dramatic lighting, Rembrandt style",
        "Don't stop believing! It's a 1980s retro synthwave poster with \"NEON DREAMS\" in chrome text.",
        "hyper-detailed isometric cross-section of a steampunk airship engine room, brass gears",
        "It'll be 3.14159x better, wouldn't you say? They've & we're ready!",
        "A very long detailed prompt " + " ".join(f"word{i}" for i in range(90)),
        " ".join(["photorealistic", "cinematic", "architecture", "atmosphere", "reflection", "illuminated", "landscape"] * 10),
    ]
    batch_t5 = torch.zeros((len(prompts), MAX_PROMPT_TOKENS), dtype=torch.int32)
    batch_len = torch.zeros((len(prompts),), dtype=torch.int32)
    expected_clip = []
    for i, p in enumerate(prompts):
        raw = rust_tok.encode(p, add_special_tokens=False).ids[: MAX_PROMPT_TOKENS - 1]
        ref_t5 = t5_tok(p, padding="max_length", max_length=MAX_PROMPT_TOKENS, truncation=True).input_ids
        assert raw + [1] + [0] * (MAX_PROMPT_TOKENS - len(raw) - 1) == ref_t5
        batch_t5[i, : len(raw)] = torch.tensor(raw, dtype=torch.int32)
        batch_len[i] = len(raw)
        expected_clip.append(
            clip_tok(p, padding="max_length", max_length=CLIP_MAX_LENGTH, truncation=True, return_tensors="pt")
            .input_ids[0]
        )
    pred_clip = transcoder(batch_t5, batch_len)
    for i, p in enumerate(prompts):
        assert pred_clip[i, 0].item() == CLIP_BOS_ID
        assert pred_clip[i, -1].item() == CLIP_EOS_ID
        assert torch.equal(pred_clip[i], expected_clip[i]), f"CLIP BPE mismatch on {p!r}"

    # 4. Real 0.23 GiB CLIP-L weights exact parity against transformers.CLIPTextModel!
    ours_clip = load_clip_text_encoder(_FLUX_SNAPSHOT / "text_encoder", device="cpu", dtype=torch.float32)
    ref_clip = CLIPTextModel.from_pretrained(
        str(_FLUX_SNAPSHOT / "text_encoder"), local_files_only=True, torch_dtype=torch.float32
    ).eval()
    with torch.no_grad():
        ours_pool = ours_clip(pred_clip[:4])
        ref_pool = ref_clip(torch.stack(expected_clip[:4], dim=0)).pooler_output
    assert (ours_pool - ref_pool).abs().max().item() < 1e-4
    assert torch.nn.functional.cosine_similarity(ours_pool.flatten(), ref_pool.flatten(), dim=0).item() > 0.999999

    # 5. Meta-device strict key + shape verification across ALL 1,156 transformer + 219 T5 + 138 VAE tensors!
    with torch.device("meta"):
        tr_meta = FluxTransformer2D(tr_cfg)
        t5_meta = T5TextEncoder(t5_cfg)
        vae_meta = FluxVaeDecoder(vae_cfg)

    tr_keys: dict[str, tuple[int, ...]] = {}
    for shard in sorted((_FLUX_SNAPSHOT / "transformer").glob("diffusion_pytorch_model*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                tr_keys[k] = tuple(sf.get_slice(k).get_shape())
    assert set(tr_keys.keys()) == set(tr_meta.state_dict().keys())
    for k, t in tr_meta.state_dict().items():
        assert tr_keys[k] == tuple(t.shape), f"Transformer shape mismatch on {k}"

    t5_keys: dict[str, tuple[int, ...]] = {}
    for shard in sorted((_FLUX_SNAPSHOT / "text_encoder_2").glob("model*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                t5_keys[k] = tuple(sf.get_slice(k).get_shape())
    mapped_t5: dict[str, tuple[int, ...]] = {}
    for k, s in t5_keys.items():
        if k in ("shared.weight", "encoder.embed_tokens.weight"):
            mapped_t5["shared.weight"] = s
        elif k == "encoder.final_layer_norm.weight":
            mapped_t5["final_layer_norm.weight"] = s
        elif k.startswith("encoder.block."):
            parts = k.split(".")
            idx = parts[2]
            sub = ".".join(parts[3:])
            if sub == "layer.0.layer_norm.weight":
                mapped_t5[f"blocks.{idx}.norm1.weight"] = s
            elif sub.startswith("layer.0.SelfAttention."):
                mapped_t5[f"blocks.{idx}.attn.{sub[len("layer.0.SelfAttention."):]}"] = s
            elif sub == "layer.1.layer_norm.weight":
                mapped_t5[f"blocks.{idx}.norm2.weight"] = s
            elif sub.startswith("layer.1.DenseReluDense."):
                mapped_t5[f"blocks.{idx}.ffn.{sub[len("layer.1.DenseReluDense."):]}"] = s
    assert set(mapped_t5.keys()) == set(t5_meta.state_dict().keys())
    for k, t in t5_meta.state_dict().items():
        assert mapped_t5[k] == tuple(t.shape), f"T5 shape mismatch on {k}"

    vae_keys: dict[str, tuple[int, ...]] = {}
    with safe_open(_FLUX_SNAPSHOT / "vae" / "diffusion_pytorch_model.safetensors", framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k.startswith("decoder."):
                vae_keys[k[len("decoder.") :]] = tuple(sf.get_slice(k).get_shape())
    assert set(vae_keys.keys()) == set(vae_meta.state_dict().keys())
    for k, t in vae_meta.state_dict().items():
        assert vae_keys[k] == tuple(t.shape), f"VAE decoder shape mismatch on {k}"


def test_build_forwards_end_to_end_cpu_smoke() -> None:
    from hyperflare_recipes.components.diffusion_completion import (
        COMPLETION_RECORD_FIELDS,
        DiffusionCompletionWriter,
    )
    from hyperflare_recipes.recipes.flux_schnell import bootstrap as bs

    # Minimal tiny modules matching FLUX.1-schnell shapes for encode -> denoise -> decode wiring check.
    class _FakeDualEncoder(torch.nn.Module):
        def forward(self, tokens: torch.Tensor, qlen: torch.Tensor):
            b = int(tokens.shape[0])
            return (
                torch.ones((b, bs.MAX_PROMPT_TOKENS, bs.T5_HIDDEN_SIZE), dtype=torch.bfloat16),
                torch.full((b, bs.CLIP_POOLED_DIM), 0.5, dtype=torch.bfloat16),
            )

    class _FakeTransformer(torch.nn.Module):
        def denoise_step(self, x_cur, t5_emb, clip_p, step_idx, step_cnt, img_w):
            assert t5_emb.shape == (1, bs.MAX_PROMPT_TOKENS, bs.T5_HIDDEN_SIZE)
            assert clip_p.shape == (1, bs.CLIP_POOLED_DIM)
            return x_cur * 0.5

    class _FakeVae(torch.nn.Module):
        def decode_to_rgb_u8(self, latents: torch.Tensor) -> torch.Tensor:
            b, c, h_lat, w_lat = latents.shape
            assert c == bs.LATENT_CHANNELS
            return torch.full((b, h_lat * 8, w_lat * 8, 3), 123, dtype=torch.uint8)

    res = ((64, 64, True), (96, 64, False), (64, 96, False))
    state_pool = torch.zeros((3, bs.STATE_ROW_BYTES), dtype=torch.uint8)
    views = bs._StateViews(state_pool)
    buffers = {
        "completion_records": torch.zeros((2, 2, COMPLETION_RECORD_FIELDS), dtype=torch.int64),
        "frame_index": torch.zeros((1,), dtype=torch.int32),
        "submission_sequence": torch.tensor([7], dtype=torch.int64),
        "request_state_rows": torch.tensor([[1], [0]], dtype=torch.int32),
        "row_slot_ids": torch.tensor([0, -1], dtype=torch.int32),
        "row_generations": torch.tensor([11, 0], dtype=torch.int64),
        "live_rows": torch.tensor([1], dtype=torch.int32),
        "sampling_seed": torch.tensor([42, 0], dtype=torch.int64),
        "image_width": torch.tensor([64, 64], dtype=torch.int32),
        "image_height": torch.tensor([64, 64], dtype=torch.int32),
        "diffusion_step_count": torch.tensor([4, 4], dtype=torch.int32),
        "diffusion_step_index": torch.tensor([0, 0], dtype=torch.int32),
        "token_ids": torch.full((bs.MAX_PROMPT_TOKENS,), 3, dtype=torch.int32),
        "query_lengths": torch.tensor([4, 0], dtype=torch.int32),
        "state_pool": state_pool,
        "rgb_64x64": torch.zeros((1, 64, 64, 3), dtype=torch.uint8),
        "rgb_96x64": torch.zeros((1, 64, 96, 3), dtype=torch.uint8),
        "rgb_64x96": torch.zeros((1, 96, 64, 3), dtype=torch.uint8),
    }
    writer = DiffusionCompletionWriter(
        buffers["completion_records"],
        buffers["frame_index"],
        buffers["submission_sequence"],
        device="cpu",
    )
    forwards = bs._build_forwards(
        dual_encoder=_FakeDualEncoder(),
        transformer=_FakeTransformer(),
        vae=_FakeVae(),
        buffers=buffers,
        state_views=views,
        completion_writer=writer,
        resolutions=res,
    )
    assert set(forwards.keys()) == {
        f"encode_b1_{bs.MAX_PROMPT_TOKENS}",
        "denoise_b1_16",
        "denoise_b1_24",
        "decode_b1_64x64",
        "decode_b1_96x64",
        "decode_b1_64x96",
    }

    forwards[f"encode_b1_{bs.MAX_PROMPT_TOKENS}"]()
    lat0 = views.latents[1, :16].clone()
    assert lat0.abs().sum().item() > 0.0
    assert torch.all(views.t5_embeds[1] == 1.0)
    assert torch.all(views.clip_pool[1] == 0.5)
    assert buffers["completion_records"][0, 0, 0].item() == 11
    assert buffers["completion_records"][0, 0, 5].item() == RUNNING
    assert buffers["completion_records"][0, 0, 6].item() == 0

    forwards["denoise_b1_16"]()
    assert torch.allclose(views.latents[1, :16], lat0 * 0.5)

    forwards["decode_b1_64x64"]()
    assert torch.all(buffers["rgb_64x64"] == 123)
    assert torch.all(views.latents[2] == 0.0)

    # B2: Slot-1 request (row_slot_ids=[1, -1]) must read/write request_state_rows[1, 0] (row 2)
    # and leave slot-0 state (row 1) untouched.
    row1_lat_saved = views.latents[1].clone()
    row1_t5_saved = views.t5_embeds[1].clone()
    row1_clip_saved = views.clip_pool[1].clone()
    buffers["request_state_rows"][1, 0] = 2
    buffers["row_slot_ids"][0] = 1
    buffers["sampling_seed"][0] = 99
    forwards[f"encode_b1_{bs.MAX_PROMPT_TOKENS}"]()
    assert torch.equal(views.latents[1], row1_lat_saved)
    assert torch.equal(views.t5_embeds[1], row1_t5_saved)
    assert torch.equal(views.clip_pool[1], row1_clip_saved)
    lat2 = views.latents[2, :16].clone()
    assert lat2.abs().sum().item() > 0.0
    forwards["denoise_b1_16"]()
    assert torch.allclose(views.latents[2, :16], lat2 * 0.5)
    assert torch.equal(views.latents[1], row1_lat_saved)

    # B2: Inactive dispatch (live_rows=[0]) must NOT mutate live state rows 1/2 or rgb_64x64, and reports INACTIVE.
    row2_lat_saved = views.latents[2].clone()
    buffers["rgb_64x64"].fill_(77)
    buffers["live_rows"][0] = 0
    for key in (f"encode_b1_{bs.MAX_PROMPT_TOKENS}", "denoise_b1_16", "decode_b1_64x64"):
        forwards[key]()
        assert torch.all(buffers["completion_records"][0, :, 5] == INACTIVE)
        assert torch.all(buffers["completion_records"][0, :, 6] == 0)
    assert torch.equal(views.latents[1], row1_lat_saved)
    assert torch.equal(views.latents[2], row2_lat_saved)
    assert torch.all(buffers["rgb_64x64"] == 77)

    # SF1: Invalid/OOB request_state_rows or live_rows > 1 preserves sentinel isolation AND emits ERROR completion.
    buffers["live_rows"][0] = 1
    buffers["row_slot_ids"][0] = 0
    buffers["request_state_rows"][0, 0] = 99
    for key in (f"encode_b1_{bs.MAX_PROMPT_TOKENS}", "denoise_b1_16", "decode_b1_64x64"):
        forwards[key]()
        assert buffers["completion_records"][0, 0, 5].item() == ERROR
        assert buffers["completion_records"][0, 0, 6].item() != 0
        assert buffers["completion_records"][0, 1, 5].item() == INACTIVE
    assert torch.equal(views.latents[1], row1_lat_saved)
    assert torch.equal(views.latents[2], row2_lat_saved)
    assert torch.all(buffers["rgb_64x64"] == 77)

    buffers["request_state_rows"][0, 0] = 1
    buffers["live_rows"][0] = 2
    for key in (f"encode_b1_{bs.MAX_PROMPT_TOKENS}", "denoise_b1_16", "decode_b1_64x64"):
        forwards[key]()
        assert buffers["completion_records"][0, 0, 5].item() == ERROR
        assert buffers["completion_records"][0, 0, 6].item() != 0
    assert torch.equal(views.latents[1], row1_lat_saved)
    assert torch.all(buffers["rgb_64x64"] == 77)

    # B2 + SF3: Invalid slot (-1) redirects safely without mutating live rows, rgb_64x64, or null sentinel row 0.
    buffers["live_rows"][0] = 1
    buffers["row_slot_ids"][0] = -1
    forwards[f"encode_b1_{bs.MAX_PROMPT_TOKENS}"]()
    forwards["denoise_b1_16"]()
    forwards["decode_b1_64x64"]()
    assert torch.equal(views.latents[1], row1_lat_saved)
    assert torch.equal(views.latents[2], row2_lat_saved)
    assert torch.all(buffers["rgb_64x64"] == 77)
    assert int(views.pool[0].count_nonzero().item()) == 0


def test_recipe_declaration_imports_without_torch_or_safetensors() -> None:
    import subprocess
    import sys

    code = (
        "import sys; "
        "from hyperflare_recipes.recipes.flux_schnell.recipe import RECIPE; "
        "assert RECIPE.name == 'flux_schnell'; "
        "assert RECIPE.benchmark_world_sizes == (); "
        "assert RECIPE.checkpoints[0].device_bytes <= RECIPE.checkpoints[0].stored_bytes; "
        "leaked = {'torch', 'safetensors', 'transformers', 'flare_heliopause'} & set(sys.modules); "
        "assert not leaked, f'leaked imports: {leaked}'"
    )
    res = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_flux_transformer_rope_clamps_zero_image_width_cpu() -> None:
    cfg = FluxTransformerConfig(
        in_channels=64,
        out_channels=64,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=32,
        num_attention_heads=2,
        joint_attention_dim=64,
        pooled_projection_dim=32,
        axes_dims_rope=(8, 12, 12),
    )
    model = FluxTransformer2D(cfg, max_axis_len=32).eval()
    cos, sin = model._build_rotary_emb(8, 256, torch.tensor([0], dtype=torch.int32), torch.device("cpu"))
    assert cos.shape == (8 + 256, 32)
    assert sin.shape == (8 + 256, 32)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()


def test_recipe_identity_tracks_tokenizer_text_encoder_and_shards_cpu(tmp_path: Path) -> None:
    import json
    from safetensors.torch import save_file
    from hyperflare_recipes.recipes.flux_schnell.bootstrap import PreparationConfig, _recipe_identity
    from hyperflare_recipes.recipes.flux_schnell.recipe import FluxSchnellParameters

    for sub in ("transformer", "vae", "scheduler", "tokenizer", "tokenizer_2", "text_encoder", "text_encoder_2"):
        (tmp_path / sub).mkdir(parents=True)
    (tmp_path / "transformer/config.json").write_text(json.dumps({"num_layers": 19}), encoding="utf-8")
    (tmp_path / "vae/config.json").write_text(json.dumps({"latent_channels": 16}), encoding="utf-8")
    (tmp_path / "scheduler/scheduler_config.json").write_text(json.dumps({"shift": 1.0}), encoding="utf-8")
    (tmp_path / "tokenizer/vocab.json").write_text(json.dumps({"a": 0}), encoding="utf-8")
    (tmp_path / "tokenizer/merges.txt").write_text("#version: 0.2\na b\n", encoding="utf-8")
    (tmp_path / "tokenizer_2/tokenizer.json").write_text(json.dumps({"version": "1"}), encoding="utf-8")
    (tmp_path / "text_encoder/config.json").write_text(json.dumps({"hidden_size": 768}), encoding="utf-8")
    (tmp_path / "text_encoder_2/config.json").write_text(json.dumps({"d_model": 4096}), encoding="utf-8")
    save_file({"w": torch.zeros((2, 2))}, str(tmp_path / "transformer/diffusion_pytorch_model.safetensors"))

    from hyperflare_recipes.recipes.flux_schnell.recipe import RECIPE

    cfg = PreparationConfig()
    assert cfg.parameters == RECIPE.parameters
    base = _recipe_identity(tmp_path, cfg)
    assert base != _recipe_identity(tmp_path, PreparationConfig(parameters=FluxSchnellParameters(compiled_forwards=True)))

    for rel, content in (
        ("tokenizer/vocab.json", json.dumps({"a": 1})),
        ("tokenizer/merges.txt", "#version: 0.2\na c\n"),
        ("tokenizer_2/tokenizer.json", json.dumps({"version": "2"})),
        ("text_encoder/config.json", json.dumps({"hidden_size": 512})),
        ("text_encoder_2/config.json", json.dumps({"d_model": 2048})),
    ):
        p = tmp_path / rel
        orig = p.read_text(encoding="utf-8")
        p.write_text(content, encoding="utf-8")
        assert _recipe_identity(tmp_path, cfg) != base, f"_recipe_identity missed change to {rel}"
        p.write_text(orig, encoding="utf-8")

    save_file({"w": torch.zeros((4, 2))}, str(tmp_path / "transformer/diffusion_pytorch_model.safetensors"))
    assert _recipe_identity(tmp_path, cfg) != base


def test_clip_bpe_transcoder_long_prompt_over_600_bytes_and_long_piece_cpu(tmp_path: Path) -> None:
    import json
    from hyperflare_recipes.recipes.flux_schnell.clip_bpe import (
        CLIP_BOS_ID,
        CLIP_EOS_ID,
        CLIP_MAX_LENGTH,
        T5ToClipBpeTranscoder,
        _bytes_to_unicode,
    )

    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer_2").mkdir()
    b2u = _bytes_to_unicode()
    vocab: dict[str, int] = {}
    idx = 0
    for b in range(256):
        vocab[b2u[b]] = idx
        idx += 1
        vocab[b2u[b] + "</w>"] = idx
        idx += 1
    # Merge "abcdefghij" -> single CLIP word token (10 bytes -> 1 token, 65 words = 715 bytes!)
    word = "abcdefghij"
    merges = ["#version: 0.2"]
    cur = word[0]
    for ch in word[1:-1]:
        nxt = cur + ch
        merges.append(f"{cur} {ch}")
        vocab[nxt] = idx
        idx += 1
        cur = nxt
    full_tok = cur + word[-1] + "</w>"
    merges.append(f"{cur} {word[-1]}</w>")
    word_tok_id = idx
    vocab[full_tok] = word_tok_id
    idx += 1
    vocab["<|startoftext|>"] = CLIP_BOS_ID
    vocab["<|endoftext|>"] = CLIP_EOS_ID

    (tmp_path / "tokenizer/vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "tokenizer/merges.txt").write_text("\n".join(merges) + "\n", encoding="utf-8")
    long_piece = "\u2581" + "a" * 24  # >20 UTF-8 bytes
    t5_json = {
        "model": {"vocab": [["<pad>", 0], ["</s>", 0], ["<unk>", 0], [f"\u2581{word}", 0], [long_piece, 0]]},
        "added_tokens": [{"id": 0, "special": True}, {"id": 1, "special": True}, {"id": 2, "special": True}],
    }
    (tmp_path / "tokenizer_2/tokenizer.json").write_text(json.dumps(t5_json), encoding="utf-8")

    tr = T5ToClipBpeTranscoder.from_snapshot(tmp_path, device="cpu")
    assert tr.max_piece_bytes == 25  # space + 24 'a's, not truncated at 20!

    # 65 copies of 10-char word = 715 bytes (>512!), must produce 65 intact word_tok_id tokens!
    t5_ids = torch.zeros((1, 128), dtype=torch.int32)
    t5_ids[0, :65] = 3
    out = tr(t5_ids, torch.tensor([65], dtype=torch.int32))
    assert out.shape == (1, CLIP_MAX_LENGTH)
    assert out[0, 0].item() == CLIP_BOS_ID
    assert (out[0, 1:66] == word_tok_id).all().item()
    assert out[0, 66].item() == CLIP_EOS_ID

@pytest.mark.parametrize("steps", [1, 2, 4, 8])
def test_flux_transformer_denoise_step_schedule_cpu(steps: int) -> None:
    """Verify FlowMatch Euler denoise_step matches exact linear sigma schedule across n_steps in (1, 2, 4, 8)."""
    torch.manual_seed(17 + steps)
    cfg = FluxTransformerConfig(
        in_channels=64,
        out_channels=64,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=32,
        num_attention_heads=2,
        joint_attention_dim=64,
        pooled_projection_dim=32,
        axes_dims_rope=(8, 12, 12),
    )
    model = FluxTransformer2D(cfg, max_axis_len=32).eval()
    x = torch.randn((1, 16, 64), dtype=torch.float32)
    enc = torch.randn((1, 8, 64), dtype=torch.float32)
    pooled = torch.randn((1, 32), dtype=torch.float32)
    width_t = torch.tensor([64], dtype=torch.int32)
    n_steps = torch.tensor([steps], dtype=torch.int32)

    lat_ours = x.clone()
    lat_ref = x.clone()
    with torch.no_grad():
        for k in range(steps):
            sigma_k = (steps - k) / float(steps)
            sigma_next = (steps - k - 1) / float(steps)
            pred = model(lat_ref, enc, pooled, torch.tensor([sigma_k], dtype=torch.float32), width_t)
            lat_ref = lat_ref + (sigma_next - sigma_k) * pred
            lat_ours = model.denoise_step(
                lat_ours,
                enc,
                pooled,
                torch.tensor([k], dtype=torch.int32),
                n_steps,
                width_t,
            )
    torch.testing.assert_close(lat_ours, lat_ref, rtol=0.0, atol=1e-6)


def test_prepare_t5_ids_clamps_oob_and_negative_tokens_cpu() -> None:
    from hyperflare_recipes.recipes.flux_schnell.config import T5EncoderConfig
    from hyperflare_recipes.recipes.flux_schnell.text_encoders import FluxDualTextEncoder, T5TextEncoder

    t5 = T5TextEncoder(T5EncoderConfig(vocab_size=64, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2, max_sequence_length=8))
    dual = FluxDualTextEncoder(t5=t5, clip_bpe=None, clip=None)  # type: ignore[arg-type]
    raw = torch.tensor([[-10, 0, 5, 99999, 12, 0, 0, 0]], dtype=torch.int32)
    qlen = torch.tensor([5], dtype=torch.int32)
    prepared = dual.prepare_t5_ids(raw, qlen)
    assert prepared.tolist() == [[0, 0, 5, 63, 12, t5.config.eos_token_id, t5.config.pad_token_id, t5.config.pad_token_id]]


def test_clip_bpe_transcoder_28_byte_word_boundary_cpu(tmp_path: Path) -> None:
    import json
    from hyperflare_recipes.recipes.flux_schnell.clip_bpe import (
        CLIP_BOS_ID,
        CLIP_EOS_ID,
        _MAX_WORD_LEN,
        T5ToClipBpeTranscoder,
        _bytes_to_unicode,
    )

    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer_2").mkdir()
    b2u = _bytes_to_unicode()
    vocab: dict[str, int] = {}
    idx = 0
    for b in range(256):
        vocab[b2u[b]] = idx
        idx += 1
        vocab[b2u[b] + "</w>"] = idx
        idx += 1
    vocab[b2u[ord("x")] + b2u[ord("y")]] = idx
    (tmp_path / "tokenizer/vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "tokenizer/merges.txt").write_text(f"#version: 0.2\n{b2u[ord("x")]} {b2u[ord("y")]}\n", encoding="utf-8")
    word28 = "a" * _MAX_WORD_LEN
    word32 = "a" * (_MAX_WORD_LEN + 4)
    (tmp_path / "tokenizer_2/tokenizer.json").write_text(
        json.dumps({"model": {"vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], [f"\u2581{word28}", 0.0], [f"\u2581{word32}", 0.0]]}}),
        encoding="utf-8",
    )
    transcoder = T5ToClipBpeTranscoder.from_snapshot(tmp_path, device="cpu")
    a_mid = vocab[b2u[ord("a")]]
    a_eow = vocab[b2u[ord("a")] + "</w>"]

    # Exactly 28 bytes fits in the word grid and preserves the trailing </w> marker.
    out28 = transcoder(torch.tensor([[3, 0, 0, 0]], dtype=torch.int32), torch.tensor([1], dtype=torch.int32))[0].tolist()
    assert out28[0] == CLIP_BOS_ID
    assert out28[1 : 1 + _MAX_WORD_LEN] == [a_mid] * (_MAX_WORD_LEN - 1) + [a_eow]
    assert out28[1 + _MAX_WORD_LEN] == CLIP_EOS_ID

    # >28 bytes safely truncates at _MAX_WORD_LEN without crashing and omits the trailing </w> marker.
    out32 = transcoder(torch.tensor([[4, 0, 0, 0]], dtype=torch.int32), torch.tensor([1], dtype=torch.int32))[0].tolist()
    assert out32[0] == CLIP_BOS_ID
    assert out32[1 : 1 + _MAX_WORD_LEN] == [a_mid] * _MAX_WORD_LEN
    assert out32[1 + _MAX_WORD_LEN] == CLIP_EOS_ID


def test_flux_vae_loader_raises_value_error_on_missing_weights_cpu(tmp_path: Path) -> None:
    import json
    from safetensors.torch import save_file
    from hyperflare_recipes.components.flux_vae import load_flux_vae_decoder

    vae_dir = tmp_path / "vae"
    vae_dir.mkdir()
    (vae_dir / "config.json").write_text(
        json.dumps(
            {
                "in_channels": 3,
                "out_channels": 3,
                "latent_channels": 4,
                "block_out_channels": [8, 8],
                "layers_per_block": 1,
                "norm_num_groups": 4,
                "scaling_factor": 0.3611,
                "shift_factor": 0.1159,
                "use_post_quant_conv": False,
            }
        ),
        encoding="utf-8",
    )
    save_file({"decoder.conv_in.weight": torch.zeros((8, 4, 3, 3))}, str(vae_dir / "diffusion_pytorch_model.safetensors"))
    with pytest.raises(ValueError, match="FluxVaeDecoder weight mismatch"):
        load_flux_vae_decoder(vae_dir, device="cpu", dtype=torch.float32)
