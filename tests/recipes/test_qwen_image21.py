# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU mathematical parity and Flare v0.7.4 contract tests for Qwen-Image-2.1-Turbo."""

from __future__ import annotations

import math
import os
from pathlib import Path

from ignition.components.sampling import ERROR, INACTIVE, RUNNING, philox4x32_reference
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.diffusion import diffusion_server_config
import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.diffusion_completion import (
    COMPLETION_RECORD_FIELDS,
    DiffusionCompletionWriter,
)
from hyperflare_recipes.components.philox_noise import philox_randn
from hyperflare_recipes.recipes import aliases, recipes
from hyperflare_recipes.recipes.qwen_image21.bootstrap import (
    CAP_LEN_OFFSET,
    DEFAULT_RESOLUTIONS,
    DEFAULT_STEPS,
    KV_CACHE_OFFSET,
    LATENT_OFFSET,
    MAX_PATCH_TOKENS,
    MAX_PREFIX_TOKENS,
    MAX_PROMPT_TOKENS,
    MAX_STEPS,
    MIN_STEPS,
    STATE_ROW_BYTES,
    _StateViews,
    _allocate_state_pool,
    _state_row_counts,
    _build_forwards,
    build_signatures_and_contract,
    patch_tokens_for_resolution,
)
from hyperflare_recipes.recipes.qwen_image21.text_encoder import (
    SYSTEM_PROMPT_DROP_TOKENS,
    Qwen3VLTextConfig,
    Qwen3VLTextEncoder,
)
from hyperflare_recipes.recipes.qwen_image21.transformer import (
    DEFAULT_TURBO_SIGMAS,
    QwenImage21Transformer,
    QwenImage21TransformerConfig,
    _apply_complex_rope_real,
    _rope_cos_sin,
    _ZeroCenterRMSNorm,
    unpack_latents,
)
from hyperflare_recipes.recipes.qwen_image21.vae import (
    QwenImage21VaeConfig,
    QwenImage21VaeDecoder,
    _DupUp2d,
    _WanRMSNorm2d,
)


def test_zero_center_rms_norm_matches_exact_formula():
    torch.manual_seed(0)
    norm = _ZeroCenterRMSNorm(64, eps=1e-6)
    x = torch.randn((2, 5, 64), dtype=torch.float32)
    # Zero-initialized weight -> effective scale is 1.0 (NOT 0.0!)
    y_zero = norm(x)
    ref_zero = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(y_zero, ref_zero, rtol=1e-6, atol=1e-6)

    with torch.no_grad():
        norm.weight.copy_(torch.randn((64,)))
    y = norm(x)
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (norm.weight + 1.0)
    torch.testing.assert_close(y, ref, rtol=1e-6, atol=1e-6)


def test_complex_rope_matches_polar_and_dynamic_rectangular_grid():
    torch.manual_seed(1)
    # 1. Exact complex-number equivalence
    x = torch.randn((1, 7, 4, 32), dtype=torch.float32)
    idx = torch.tensor([-3, -2, -1, 0, 1, 2, 5], dtype=torch.int64)
    c0, s0 = _rope_cos_sin(idx, 16)
    c1, s1 = _rope_cos_sin(idx, 16)
    cos = torch.cat((c0, c1), dim=-1).view(1, 7, 1, 16)
    sin = torch.cat((s0, s1), dim=-1).view(1, 7, 1, 16)
    out = _apply_complex_rope_real(x, cos, sin)

    freqs_cis = torch.complex(cos.squeeze(2), sin.squeeze(2)).unsqueeze(2)
    x_c = torch.view_as_complex(x.reshape(1, 7, 4, 16, 2))
    ref = torch.view_as_real(x_c * freqs_cis).flatten(3)
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)

    # 2. Dynamic rectangular RoPE sharing patch_tokens=6144 between 1536x1024 and 1024x1536
    cfg = QwenImage21TransformerConfig(
        in_channels=16,
        out_channels=16,
        num_layers=1,
        num_attention_heads=4,
        attention_head_dim=32,
        context_in_dim=128,
        axes_dims_rope=(4, 14, 14),
    )
    model = QwenImage21Transformer(cfg, max_prefix_tokens=32)
    cap_len = torch.tensor([11], dtype=torch.int32)
    for w_px, h_px in ((1024, 1024), (1536, 1024), (1024, 1536)):
        h_lat, w_lat = h_px // 16, w_px // 16
        pt = h_lat * w_lat
        c_dyn, s_dyn = model._target_rope(pt, cap_len, torch.tensor([w_px], dtype=torch.int32))
        # Independent reference matching QwenImage21Rope.forward
        f_ref = torch.full((pt,), 11, dtype=torch.int64)
        h_ref = torch.tensor([h for h in range(-(h_lat - h_lat // 2), h_lat // 2) for _ in range(w_lat)])
        w_ref = torch.tensor([w for _ in range(h_lat) for w in range(-(w_lat - w_lat // 2), w_lat // 2)])
        fc, fs = _rope_cos_sin(f_ref, 4)
        hc, hs = _rope_cos_sin(h_ref, 14)
        wc, ws = _rope_cos_sin(w_ref, 14)
        ref_c = torch.cat((fc, hc, wc), dim=-1).view(1, pt, 1, 16)
        ref_s = torch.cat((fs, hs, ws), dim=-1).view(1, pt, 1, 16)
        torch.testing.assert_close(c_dyn, ref_c, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(s_dyn, ref_s, rtol=1e-6, atol=1e-6)


def test_prefix_kv_cache_matches_unpadded_full_block_causal_dit():
    """Prove split prefill_prefix_kv + cached predict_velocity is bit-equivalent to
    unpadded joint block-causal QwenImage21Transformer2DModel forward!
    """
    torch.manual_seed(42)
    cfg = QwenImage21TransformerConfig(
        in_channels=16,
        out_channels=16,
        num_layers=2,
        num_attention_heads=4,
        attention_head_dim=32,
        context_in_dim=128,
        mlp_ratio=2,
        axes_dims_rope=(4, 14, 14),
        eps=1e-6,
    )
    max_prefix = 24
    valid_txt = 7
    h_lat, w_lat = 4, 6
    n_img = h_lat * w_lat
    model = QwenImage21Transformer(cfg, max_prefix_tokens=max_prefix)
    model.eval()

    prompt_full = torch.randn((1, max_prefix, 128), dtype=torch.float32)
    # Deliberately inject large garbage into right-padded text positions to prove zero leakage
    prompt_full[:, valid_txt:, :] = 777.0
    latents = torch.randn((1, n_img, 16), dtype=torch.float32)
    t_val = torch.tensor([0.845148], dtype=torch.float32)
    cap_len = torch.tensor([valid_txt], dtype=torch.int32)
    img_w = torch.tensor([w_lat * 16], dtype=torch.int32)

    with torch.no_grad():
        # Path A: Split prefix KV prefill + target-only cached forward
        k_cache, v_cache = model.prefill_prefix_kv(prompt_full, cap_len)
        v_cached = model.predict_velocity(latents, k_cache, v_cache, cap_len, t_val, img_w)

        # Path B: Independent unpadded joint block-causal forward (exact diffusers math!)
        txt_emb = model.txt_in(prompt_full[:, :valid_txt, :])
        img_emb = model.img_in(latents)
        joint = torch.cat((txt_emb, img_emb), dim=1)  # [1, valid_txt + n_img, 128]

        # Build joint 3-axis RoPE
        t_pos = torch.arange(valid_txt, dtype=torch.int64)
        f_idx = torch.cat((t_pos, torch.full((n_img,), valid_txt, dtype=torch.int64)))
        h_idx = torch.cat((
            t_pos,
            torch.tensor([h for h in range(-(h_lat - h_lat // 2), h_lat // 2) for _ in range(w_lat)]),
        ))
        w_idx = torch.cat((
            t_pos,
            torch.tensor([w for _ in range(h_lat) for w in range(-(w_lat - w_lat // 2), w_lat // 2)]),
        ))
        fc, fs = _rope_cos_sin(f_idx, 4)
        hc, hs = _rope_cos_sin(h_idx, 14)
        wc, ws = _rope_cos_sin(w_idx, 14)
        j_cos = torch.cat((fc, hc, wc), dim=-1).view(1, valid_txt + n_img, 1, 16)
        j_sin = torch.cat((fs, hs, ws), dim=-1).view(1, valid_txt + n_img, 1, 16)

        # Modulation: [real_t, zero_t]
        temb = model.time_text_embed(torch.cat((t_val, torch.zeros((1,))), dim=0), joint.dtype)
        mod = model.modulation(temb)  # [2, 4*128]
        is_target = torch.cat((torch.zeros(valid_txt, dtype=torch.bool), torch.ones(n_img, dtype=torch.bool)))
        s1, g1, s2, g2 = mod.chunk(4, dim=-1)
        s1_j = torch.where(is_target.view(1, -1, 1), s1[0:1].unsqueeze(1), s1[1:2].unsqueeze(1))
        g1_j = torch.where(is_target.view(1, -1, 1), g1[0:1].unsqueeze(1), g1[1:2].unsqueeze(1))
        s2_j = torch.where(is_target.view(1, -1, 1), s2[0:1].unsqueeze(1), s2[1:2].unsqueeze(1))
        g2_j = torch.where(is_target.view(1, -1, 1), g2[0:1].unsqueeze(1), g2[1:2].unsqueeze(1))

        # Block-causal mask: text strictly causal; target image sees all text + all target image
        total_s = valid_txt + n_img
        q_idx = torch.arange(total_s)[:, None]
        kv_idx = torch.arange(total_s)[None, :]
        same_img = (q_idx >= valid_txt) & (kv_idx >= valid_txt)
        mask = ((q_idx >= kv_idx) | same_img).view(1, 1, total_s, total_s)

        h = joint
        for block in model.transformer_blocks:
            n1 = F.layer_norm(h, (128,), eps=1e-6) * (1.0 + s1_j)
            q, k, v = block.attn._qkv(n1, j_cos, j_sin)
            ao = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
            h = h + g1_j.tanh() * block.attn.to_out[0](ao.transpose(1, 2).contiguous().flatten(2, 3))
            n2 = F.layer_norm(h, (128,), eps=1e-6) * (1.0 + s2_j)
            h = h + g2_j.tanh() * block.img_mlp(n2)

        v_full = model.proj_out(model.norm_out(h[:, valid_txt:, :], temb[0:1]))

    torch.testing.assert_close(v_cached, v_full, rtol=1e-5, atol=1e-5)


def test_turbo_sigmas_and_euler_step_contract():
    cfg = QwenImage21TransformerConfig(
        in_channels=16,
        out_channels=16,
        num_layers=1,
        num_attention_heads=4,
        attention_head_dim=32,
        context_in_dim=128,
        axes_dims_rope=(4, 14, 14),
    )
    model = QwenImage21Transformer(cfg, max_prefix_tokens=16)
    expected = (*DEFAULT_TURBO_SIGMAS, 0.0)
    for step in range(8):
        sc, sn = model._sigmas_for_step(torch.tensor([step], dtype=torch.int32), torch.tensor([8], dtype=torch.int32))
        assert math.isclose(float(sc.item()), expected[step], rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(float(sn.item()), expected[step + 1], rel_tol=1e-6, abs_tol=1e-6)
    # Out-of-range step index clamps cleanly into the 8-step Turbo schedule without host sync
    sc_clamped, sn_clamped = model._sigmas_for_step(
        torch.tensor([99], dtype=torch.int32), torch.tensor([8], dtype=torch.int32)
    )
    assert math.isclose(float(sc_clamped.item()), expected[-2], rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(float(sn_clamped.item()), 0.0, abs_tol=1e-6)


def test_vae_2d_dupup_wan_norm_and_rgba_decode_exact():
    torch.manual_seed(7)
    # 1. Exact DupUp2d vs 5D QwenImage21DupUp3D(first_chunk=True)
    for in_c, out_c, ft in ((32, 32, 2), (32, 16, 2), (16, 8, 1)):
        x2d = torch.randn((1, in_c, 4, 6), dtype=torch.float32)
        y2d = _DupUp2d(in_c, out_c, factor_t=ft, factor_s=2)(x2d)
        # 5D reference from diffusers autoencoder_kl_qwenimage21.py
        x5d = x2d.unsqueeze(2)
        repeats = out_c * ft * 4 // in_c
        r = x5d.repeat_interleave(repeats, dim=1)
        r = r.view(1, out_c, ft, 2, 2, 1, 4, 6).permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        r = r.view(1, out_c, ft, 8, 12)[:, :, ft - 1 :, :, :].squeeze(2)
        assert torch.equal(y2d, r)

    # 2. Exact WanRMSNorm2d
    x = torch.randn((1, 16, 4, 4), dtype=torch.bfloat16)
    wn = _WanRMSNorm2d(16, shape_4d=True).to(torch.bfloat16)
    y_wn = wn(x)
    ref_wn = F.normalize(x.float(), dim=1).to(x.dtype) * math.sqrt(16) * wn.gamma.view(1, 16, 1, 1)
    assert torch.equal(y_wn, ref_wn)

    # 3. Full miniature RGBA decoder shapes & unpack_latents
    vcfg = QwenImage21VaeConfig(
        base_dim=8,
        decoder_base_dim=8,
        z_dim=8,
        dim_mult=(1, 2, 2, 4, 4),
        num_res_blocks=1,
        temperal_downsample=(False, True, True, True),
        in_channels=4,
        out_channels=4,
        latents_mean=tuple(0.1 * i for i in range(8)),
        latents_std=tuple(1.0 + 0.1 * i for i in range(8)),
    )
    dec = QwenImage21VaeDecoder(vcfg).eval()
    packed = torch.randn((1, 2 * 3, 8), dtype=torch.float32)
    z = unpack_latents(packed, height_lat=2, width_lat=3)
    assert tuple(z.shape) == (1, 8, 2, 3)
    with torch.no_grad():
        rgba = dec.decode_to_rgba_u8(z)
    assert rgba.dtype == torch.uint8
    assert tuple(rgba.shape) == (1, 32, 48, 4)


def test_text_encoder_pre_final_norm_and_chat_template():
    torch.manual_seed(9)
    tcfg = Qwen3VLTextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    enc = Qwen3VLTextEncoder(tcfg, max_seq_len=32, drop_idx=14).eval()
    # Must NOT have a final RMSNorm parameter (pre-final-norm contract!)
    assert not any(name.startswith("norm.") for name, _ in enc.named_parameters())

    ids_a = torch.randint(1, 255, (1, 32), dtype=torch.int32)
    ids_b = ids_a.clone()
    ids_b[:, 20:] = 250  # Garbage past query_length=20 must not affect output
    qlen = torch.tensor([20], dtype=torch.int32)
    with torch.no_grad():
        ea, la = enc(ids_a, qlen)
        eb, lb = enc(ids_b, qlen)
    assert int(la.item()) == 6 and int(lb.item()) == 6
    assert tuple(ea.shape) == (1, 32, 64)
    torch.testing.assert_close(ea, eb, rtol=1e-6, atol=1e-6)
    assert (ea[:, 6:, :] == 0).all()

    # Exact official T2I chat template check
    tpl_path = (
        Path(__file__).parents[2]
        / "hyperflare_recipes"
        / "recipes"
        / "qwen_image21"
        / "assets"
        / "chat_template.jinja"
    )
    jinja2 = pytest.importorskip("jinja2")
    tpl = jinja2.Template(tpl_path.read_text(encoding="utf-8"))
    rendered = tpl.render(messages=[{"role": "user", "content": "A cat"}], add_generation_prompt=True)
    assert rendered == (
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
        "<|im_start|>user\nA cat<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    rendered_empty = tpl.render(messages=[{"role": "user", "content": ""}], add_generation_prompt=True)
    assert "<|im_start|>user\n <|im_end|>\n" in rendered_empty


def test_contract_state_layout_registration_and_components():
    # Alignment & state view checks
    assert LATENT_OFFSET % 256 == 0
    assert KV_CACHE_OFFSET % 256 == 0
    assert CAP_LEN_OFFSET % 256 == 0
    assert STATE_ROW_BYTES % 256 == 0
    assert MAX_PREFIX_TOKENS == 512 and MAX_PREFIX_TOKENS % 128 == 0 and SYSTEM_PROMPT_DROP_TOKENS == 14
    assert patch_tokens_for_resolution(1024, 1024) == 4096
    assert patch_tokens_for_resolution(1536, 1024) == 6144
    assert patch_tokens_for_resolution(1024, 1536) == 6144
    assert patch_tokens_for_resolution(2048, 2048) == MAX_PATCH_TOKENS == 16384

    pool = torch.zeros((2, STATE_ROW_BYTES), dtype=torch.uint8)
    views = _StateViews(pool)
    assert tuple(views.latents.shape) == (2, 16384, 64)
    assert tuple(views.k_cache.shape) == (2, 32, 512, 32, 128)
    assert tuple(views.v_cache.shape) == (2, 32, 512, 32, 128)
    assert tuple(views.cap_len.shape) == (2,)

    sigs, contract = build_signatures_and_contract(resolutions=DEFAULT_RESOLUTIONS)
    assert "encode_b1_512" in sigs
    assert "denoise_b1_4096" in sigs and "denoise_b1_6144" in sigs
    for w, h, _ in DEFAULT_RESOLUTIONS:
        assert f"decode_b1_{w}x{h}" in sigs
    assert contract["iteration_bounds"]["default_steps"] == DEFAULT_STEPS

    server_cfg = diffusion_server_config(
        model_id="Qwen-Image-2.1-Turbo",
        identity="test-id",
        model_contract=contract,
        max_sequence_tokens=MAX_PROMPT_TOKENS,
        state_rows=3,
        frontend={"prompt_encoder": "PROMPT_JINJA"},
        assets={},
        max_active=2,
    )
    assert server_cfg["pages"] == 0 and server_cfg["state_rows"] == 3
    rgba_outputs = [
        out
        for g in contract["graphs"]
        for out in g.get("outputs", ())
        if out.get("kind") == pb.IMAGE_RGBA_U8
    ]
    assert len(rgba_outputs) == len(DEFAULT_RESOLUTIONS)
    assert sum(1 for o in rgba_outputs if o.get("default_variant")) == 1

    # Protobuf wire round-trip validation of ModelContract
    from google.protobuf.json_format import ParseDict

    proto_contract = ParseDict(contract, pb.ModelContract())
    wire = proto_contract.SerializeToString()
    decoded = pb.ModelContract()
    decoded.ParseFromString(wire)
    assert len(decoded.graphs) == len(sigs)
    assert (MIN_STEPS, DEFAULT_STEPS, MAX_STEPS) == (8, 8, 8)
    assert decoded.iteration_bounds.default_steps == DEFAULT_STEPS
    assert decoded.iteration_bounds.min_steps == MIN_STEPS
    assert decoded.iteration_bounds.max_steps == MAX_STEPS
    # SF4: no diffusion graph may declare a pending_token view aliased onto state_pool
    for graph_contract in decoded.graphs:
        assert not graph_contract.HasField("pending_token")
        by_buf = {inp.buffer: inp for inp in graph_contract.inputs}
        assert by_buf["request_state_rows"].indexing == pb.REQUEST_ROW
        for sub_buf in (
            "row_slot_ids",
            "row_generations",
            "sampling_seed",
            "query_lengths",
            "image_width",
            "image_height",
            "diffusion_step_index",
            "diffusion_step_count",
        ):
            if sub_buf in by_buf:
                assert by_buf[sub_buf].indexing == pb.SUBMISSION_ROW
    assert any(g.kind == pb.DIFFUSION_ENCODE for g in decoded.graphs)
    assert any(
        o.kind == pb.IMAGE_RGBA_U8 and o.default_variant
        for g in decoded.graphs
        for o in g.outputs
    )

    # Recipe registry check
    assert "qwen-image-2.1-turbo" in aliases()
    assert any(r.name == "qwen_image21" for r in recipes())

    # Completion writer & Philox noise smoke
    recs = torch.zeros((2, 2, COMPLETION_RECORD_FIELDS), dtype=torch.int64)
    writer = DiffusionCompletionWriter(
        recs, torch.tensor([0], dtype=torch.int32), torch.tensor([7], dtype=torch.int64), device="cpu"
    )
    writer.write(
        torch.tensor([1, 0], dtype=torch.int32),
        torch.tensor([99, 0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        batch_capacity=1,
    )
    assert int(recs[0, 1, 0].item()) == 99 and int(recs[0, 1, 5].item()) == RUNNING and int(recs[0, 1, 6].item()) == 0
    z_noise = philox_randn(torch.tensor([42], dtype=torch.int64), (16, 64), dtype=torch.float32)
    assert tuple(z_noise.shape) == (1, 16, 64) and torch.isfinite(z_noise).all()


def test_real_checkpoint_configs_and_key_coverage_metadata_only():
    snapshot_dir = os.environ.get("FLARE_QWEN_IMAGE21_SNAPSHOT")
    if not snapshot_dir:
        pytest.skip("FLARE_QWEN_IMAGE21_SNAPSHOT not set")
    snap = Path(snapshot_dir)
    if not snap.is_dir():
        pytest.skip("FLARE_QWEN_IMAGE21_SNAPSHOT directory not found")
    tcfg = Qwen3VLTextConfig.from_file(snap / "text_encoder" / "config.json")
    assert (tcfg.hidden_size, tcfg.num_hidden_layers, tcfg.rope_theta) == (4096, 36, 5_000_000.0)
    dcfg = QwenImage21TransformerConfig.from_snapshot(snap)
    assert (dcfg.in_channels, dcfg.num_layers, dcfg.num_attention_heads, dcfg.attention_head_dim) == (64, 32, 32, 128)
    assert len(dcfg.sample_sigmas) == 8
    vcfg = QwenImage21VaeConfig.from_file(snap / "vae" / "config.json")
    assert (vcfg.z_dim, vcfg.out_channels, vcfg.decoder_base_dim, len(vcfg.latents_mean), len(vcfg.latents_std)) == (
        64,
        4,
        144,
        64,
        64,
    )

    # Verify 100% parameter key coverage against real safetensors headers on meta device (ZERO RAM/GPU!)
    import json
    import struct

    def _keys(path: Path) -> set[str]:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            return {k for k in json.loads(f.read(n)) if k != "__metadata__"}

    with torch.device("meta"):
        te = Qwen3VLTextEncoder(tcfg)
        tr = QwenImage21Transformer(dcfg)
        va = QwenImage21VaeDecoder(vcfg)

    te_keys = {k.removeprefix("model.language_model.") for k in _keys(snap / "text_encoder" / "model.safetensors") if k.startswith("model.language_model.")}
    te_params = set(dict(te.named_parameters()).keys())
    assert te_params <= te_keys
    assert te_keys - te_params == {"norm.weight"}

    tr_keys = (
        _keys(snap / "transformer" / "diffusion_pytorch_model-00001-of-00002.safetensors")
        | _keys(snap / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors")
    )
    assert set(dict(tr.named_parameters()).keys()) == tr_keys

    va_keys = _keys(snap / "vae" / "diffusion_pytorch_model.safetensors")
    va_params = set(dict(va.named_parameters()).keys())
    assert va_params <= va_keys
    assert all(
        k.startswith(("encoder.", "quant_conv.")) or "time_conv" in k
        for k in (va_keys - va_params)
    )

    tok_json = snap / "processor" / "tokenizer.json"
    if not tok_json.is_file():
        tok_json = snap / "tokenizer" / "tokenizer.json"
    if tok_json.is_file():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_json))
        prefix_text = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
        assert len(tok.encode(prefix_text, add_special_tokens=False).ids) == SYSTEM_PROMPT_DROP_TOKENS


def test_allocate_state_pool_and_recipe_discovery_without_torch():
    import subprocess
    import sys

    from hyperflare_recipes.recipes.qwen_image21 import recipe as recipe_mod

    assert recipe_mod.MAX_PROMPT_TOKENS == MAX_PROMPT_TOKENS
    assert recipe_mod.STATE_ROW_BYTES == STATE_ROW_BYTES
    assert len(recipe_mod.RECIPE.checkpoints[0].revision) == 40
    assert recipe_mod.RECIPE.benchmark_world_sizes == ()
    assert recipe_mod.RECIPE.ranks[1].graph_bytes >= 11 << 30

    # SF1: importing recipe declaration must not import torch or safetensors.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hyperflare_recipes.recipes.qwen_image21.recipe import RECIPE; "
            "assert RECIPE.name == 'qwen_image21'; "
            "assert not {'torch', 'safetensors', 'transformers'} & set(sys.modules)",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, probe.stderr

    # SF5: exercise production _allocate_state_pool on both CPU and mock core_storage paths.
    pool, cap = _allocate_state_pool(2, device=torch.device("cpu"))
    assert pool.dtype == torch.uint8
    assert tuple(pool.shape) == (3, STATE_ROW_BYTES)
    assert pool.stride() == (STATE_ROW_BYTES, 1)
    assert pool.nbytes == 3 * STATE_ROW_BYTES
    assert cap.dtype == torch.int64 and tuple(cap.shape) == (2,) and cap.stride() == (1,)
    assert cap.nbytes == 16 and cap.tolist() == [3, 0]

    recorded = {}

    class _FakeStorage:
        def device_allocate(self, name, shape, dtype, *, group, maximum, minimum):
            recorded.update(
                name=name, shape=shape, dtype=dtype, group=group, maximum=maximum, minimum=minimum
            )
            return torch.zeros(shape, dtype=dtype)

    pool2, cap2 = _allocate_state_pool(2, device=torch.device("cpu"), core_storage=_FakeStorage())
    assert recorded == {
        "name": "state_pool",
        "shape": (3, STATE_ROW_BYTES),
        "dtype": torch.uint8,
        "group": "STATE_ROWS",
        "maximum": 3,
        "minimum": 3,
    }
    assert tuple(pool2.shape) == (3, STATE_ROW_BYTES) and cap2.tolist() == [3, 0]
    with pytest.raises(ValueError, match="positive integer"):
        _allocate_state_pool(0, device=torch.device("cpu"))


def test_philox_and_completion_writer_edge_cases():
    from hyperflare_recipes.components.philox_noise import _philox4x32_10, _uint32_to_unit_open

    # Determinism, seed sensitivity, and N(0, 1) moments.
    z_a = philox_randn(torch.tensor([12345], dtype=torch.int64), (16384,), dtype=torch.float32)
    z_b = philox_randn(torch.tensor([12345], dtype=torch.int64), (16384,), dtype=torch.float32)
    z_c = philox_randn(torch.tensor([12346], dtype=torch.int64), (16384,), dtype=torch.float32)
    assert torch.equal(z_a, z_b)
    assert not torch.equal(z_a, z_c)
    assert abs(float(z_a.mean().item())) < 0.05
    assert abs(float(z_a.std().item()) - 1.0) < 0.05

    # Nit 2: exact FP32 open-interval Box-Muller mapping stays strictly in (0, 1) across all uint32 endpoints.
    r_edges = torch.tensor([0, 1, (1 << 32) - 129, (1 << 32) - 128, (1 << 32) - 1], dtype=torch.int64)
    u = _uint32_to_unit_open(r_edges)
    assert bool((u > 0.0).all() and (u < 1.0).all())
    for seed_val, ctr_val in ((0, 0), (42, 7), (0x123456789ABCDEF0, 0x0000000200003039)):
        expected_words = philox4x32_reference(seed_val, ctr_val)
        got_words = _philox4x32_10(
            torch.tensor([[ctr_val & 0xFFFFFFFF]], dtype=torch.int64),
            torch.tensor([[(ctr_val >> 32) & 0xFFFFFFFF]], dtype=torch.int64),
            torch.zeros((1, 1), dtype=torch.int64),
            torch.zeros((1, 1), dtype=torch.int64),
            torch.tensor([[seed_val & 0xFFFFFFFF]], dtype=torch.int64),
            torch.tensor([[(seed_val >> 32) & 0xFFFFFFFF]], dtype=torch.int64),
        )
        assert tuple(int(w.item()) for w in got_words) == expected_words

    # SF5 + Nit 3: DiffusionCompletionWriter idle clearing, frame_index=1, OOB frame clamp,
    # duplicate-slot masking, and batch_capacity bounds validation.
    recs = torch.zeros((2, 4, COMPLETION_RECORD_FIELDS), dtype=torch.int64)
    frame = torch.tensor([1], dtype=torch.int32)
    seq = torch.tensor([77], dtype=torch.int64)
    writer = DiffusionCompletionWriter(recs, frame, seq, device="cpu")
    writer.write(
        torch.tensor([2, 2, 1, 0], dtype=torch.int32),
        torch.tensor([10, 20, 30, 40], dtype=torch.int64),
        torch.tensor([3], dtype=torch.int32),
        batch_capacity=3,
    )
    # Slot 2 keeps first lane (gen=10), duplicate lane masked; slot 1 gets gen=30; slot 0 stays INACTIVE.
    assert int(recs[1, 2, 0].item()) == 10 and int(recs[1, 2, 5].item()) == RUNNING and int(recs[1, 2, 6].item()) == 0
    assert int(recs[1, 1, 0].item()) == 30 and int(recs[1, 1, 5].item()) == RUNNING and int(recs[1, 1, 6].item()) == 0
    assert int(recs[1, 0, 5].item()) == INACTIVE
    assert int(recs[1, 2, 1].item()) == 77

    # row_valid=False surfaces ERROR status and non-zero error_code on the active slot.
    writer.write(
        torch.tensor([2, 1], dtype=torch.int32),
        torch.tensor([10, 20], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        batch_capacity=1,
        row_valid=torch.tensor([False], dtype=torch.bool),
    )
    assert int(recs[1, 2, 5].item()) == ERROR and int(recs[1, 2, 6].item()) != 0
    assert int(recs[1, 1, 5].item()) == INACTIVE

    # live_rows == 0 clears active entries in target frame to INACTIVE.
    writer.write(
        torch.tensor([2, 1, 0, 0], dtype=torch.int32),
        torch.tensor([10, 20, 30, 40], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int32),
        batch_capacity=2,
    )
    assert bool((recs[1, :, 5] == INACTIVE).all())

    # OOB frame_index clamps cleanly to COMPLETION_FRAMES - 1 (1).
    frame.fill_(99)
    writer.write(
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([55, 66], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        batch_capacity=1,
    )
    assert int(recs[1, 0, 0].item()) == 55 and int(recs[1, 0, 5].item()) == RUNNING

    with pytest.raises(ValueError, match="batch_capacity"):
        writer.write(
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int32),
            batch_capacity=2,
        )


def test_inactive_and_oob_state_rows_never_mutate_live_row_or_decode_output():
    class _StubTE:
        def __call__(self, tokens, qlen):
            return torch.ones((1, MAX_PREFIX_TOKENS, 4), dtype=torch.bfloat16), torch.tensor([5], dtype=torch.int32)

    class _StubTR:
        def prefill_prefix_kv(
            self,
            embeds,
            cap_len,
            *,
            dest_k=None,
            dest_v=None,
            state_idx=None,
            active=None,
        ):
            if dest_k is not None and dest_v is not None and state_idx is not None and active is not None:
                mask = active.view(1, 1, 1, 1)
                k_l = torch.full((1, MAX_PREFIX_TOKENS, 32, 128), 2.0, dtype=dest_k.dtype)
                v_l = torch.full((1, MAX_PREFIX_TOKENS, 32, 128), 3.0, dtype=dest_v.dtype)
                for layer_idx in range(dest_k.shape[1]):
                    cur_k = dest_k[:, layer_idx].index_select(0, state_idx)
                    cur_v = dest_v[:, layer_idx].index_select(0, state_idx)
                    dest_k[:, layer_idx].index_copy_(0, state_idx, torch.where(mask, k_l, cur_k))
                    dest_v[:, layer_idx].index_copy_(0, state_idx, torch.where(mask, v_l, cur_v))
                return None, None
            k = torch.full((1, 32, MAX_PREFIX_TOKENS, 32, 128), 2.0, dtype=torch.bfloat16)
            v = torch.full((1, 32, MAX_PREFIX_TOKENS, 32, 128), 3.0, dtype=torch.bfloat16)
            return k, v

        def denoise_step(self, x_cur, k_c, v_c, cap_len, step_idx, step_cnt, img_w):
            return x_cur + 7.0

    class _StubVAE:
        def decode_to_rgba_u8(self, latents):
            b, _, h, w = latents.shape
            return torch.full((b, h * 16, w * 16, 4), 200, dtype=torch.uint8)

    pool, mem_cap = _allocate_state_pool(2, device=torch.device("cpu"))
    views = _StateViews(pool)
    views.latents[1].fill_(42.0)
    views.latents[2].fill_(100.0)
    views.cap_len[1] = 19
    views.cap_len[2] = 23

    resolutions = ((32, 32, True),)
    buffers = {
        "frame_index": torch.zeros((1,), dtype=torch.int32),
        "submission_sequence": torch.tensor([1], dtype=torch.int64),
        "completion_records": torch.zeros((2, 2, COMPLETION_RECORD_FIELDS), dtype=torch.int64),
        "request_state_rows": torch.tensor([[1], [2]], dtype=torch.int32),
        "row_slot_ids": torch.tensor([0, 1], dtype=torch.int32),
        "row_generations": torch.tensor([5, 6], dtype=torch.int64),
        "live_rows": torch.tensor([0], dtype=torch.int32),
        "sampling_seed": torch.tensor([42, 42], dtype=torch.int64),
        "image_width": torch.tensor([32, 32], dtype=torch.int32),
        "image_height": torch.tensor([32, 32], dtype=torch.int32),
        "diffusion_step_count": torch.tensor([8, 8], dtype=torch.int32),
        "diffusion_step_index": torch.tensor([0, 0], dtype=torch.int32),
        "token_ids": torch.ones((MAX_PROMPT_TOKENS,), dtype=torch.int32),
        "query_lengths": torch.tensor([20, 20], dtype=torch.int32),
        "state_pool": pool,
        "memory_capacity": mem_cap,
        "rgba_32x32": torch.full((1, 32, 32, 4), 11, dtype=torch.uint8),
    }
    writer = DiffusionCompletionWriter(
        buffers["completion_records"],
        buffers["frame_index"],
        buffers["submission_sequence"],
        device="cpu",
    )
    fwds = _build_forwards(
        text_encoder=_StubTE(),
        transformer=_StubTR(),
        vae=_StubVAE(),
        buffers=buffers,
        state_views=views,
        completion_writer=writer,
        resolutions=resolutions,
    )

    # Inactive replay (live_rows == 0) must NOT touch live rows or decode output, and reports INACTIVE.
    for key in (f"encode_b1_{MAX_PROMPT_TOKENS}", "denoise_b1_4", "decode_b1_32x32"):
        fwds[key]()
        assert bool((buffers["completion_records"][0, :, 5] == INACTIVE).all())
        assert bool((buffers["completion_records"][0, :, 6] == 0).all())
    assert float(views.latents[1, 0, 0].item()) == 42.0
    assert float(views.latents[2, 0, 0].item()) == 100.0
    assert int(views.cap_len[1].item()) == 19
    assert int(buffers["rgba_32x32"][0, 0, 0, 0].item()) == 11

    # OOB state row (live_rows == 1, request_state_rows[0, 0] == 99) keeps sentinel isolation AND reports ERROR.
    buffers["live_rows"].fill_(1)
    buffers["request_state_rows"][0, 0] = 99
    for key in (f"encode_b1_{MAX_PROMPT_TOKENS}", "denoise_b1_4", "decode_b1_32x32"):
        fwds[key]()
        assert int(buffers["completion_records"][0, 0, 5].item()) == ERROR
        assert int(buffers["completion_records"][0, 0, 6].item()) != 0
        assert int(buffers["completion_records"][0, 1, 5].item()) == INACTIVE
    assert float(views.latents[1, 0, 0].item()) == 42.0
    assert float(views.latents[2, 0, 0].item()) == 100.0
    assert int(buffers["rgba_32x32"][0, 0, 0, 0].item()) == 11

    # live_rows == 2 exceeding batch_capacity == 1 keeps sentinel isolation AND reports ERROR.
    buffers["request_state_rows"][0, 0] = 1
    buffers["live_rows"].fill_(2)
    for key in (f"encode_b1_{MAX_PROMPT_TOKENS}", "denoise_b1_4", "decode_b1_32x32"):
        fwds[key]()
        assert int(buffers["completion_records"][0, 0, 5].item()) == ERROR
        assert int(buffers["completion_records"][0, 0, 6].item()) != 0
    assert float(views.latents[1, 0, 0].item()) == 42.0
    assert int(buffers["rgba_32x32"][0, 0, 0, 0].item()) == 11

    # Negative row_slot_ids[0] == -1 keeps sentinel isolation and leaves live rows and rgba untouched.
    buffers["live_rows"].fill_(1)
    buffers["row_slot_ids"][0] = -1
    fwds["denoise_b1_4"]()
    fwds["decode_b1_32x32"]()
    assert float(views.latents[1, 0, 0].item()) == 42.0
    assert int(buffers["rgba_32x32"][0, 0, 0, 0].item()) == 11

    # Valid active slot 0 -> row 1 updates cleanly and reports RUNNING.
    buffers["row_slot_ids"][0] = 0
    buffers["request_state_rows"][0, 0] = 1
    fwds["denoise_b1_4"]()
    assert float(views.latents[1, 0, 0].item()) == 49.0
    assert float(views.latents[2, 0, 0].item()) == 100.0
    assert int(buffers["completion_records"][0, 0, 5].item()) == RUNNING
    assert int(buffers["completion_records"][0, 0, 6].item()) == 0
    fwds["decode_b1_32x32"]()
    assert int(buffers["rgba_32x32"][0, 0, 0, 0].item()) == 200
    assert int(buffers["completion_records"][0, 0, 5].item()) == RUNNING

    # Multi-slot REQUEST_ROW isolation: slot 1 -> state row 2 leaves row 1 untouched and stamps RUNNING on slot 1.
    buffers["row_slot_ids"][0] = 1
    buffers["row_slot_ids"][1] = 0
    buffers["request_state_rows"][0, 0] = 1
    buffers["request_state_rows"][1, 0] = 2
    buffers["rgba_32x32"].fill_(11)
    fwds["denoise_b1_4"]()
    assert float(views.latents[1, 0, 0].item()) == 49.0
    assert float(views.latents[2, 0, 0].item()) == 107.0
    assert int(buffers["completion_records"][0, 1, 5].item()) == RUNNING
    assert int(buffers["completion_records"][0, 1, 6].item()) == 0
    assert int(buffers["completion_records"][0, 0, 5].item()) == INACTIVE
    fwds["decode_b1_32x32"]()
    assert int(buffers["rgba_32x32"][0, 0, 0, 0].item()) == 200
    assert int(buffers["completion_records"][0, 1, 5].item()) == RUNNING

    # SF1: mismatched image_width/image_height surfaces ERROR without mutating live rows, rgba, or sentinel row 0.
    buffers["rgba_32x32"].fill_(11)
    buffers["image_width"][0] = 64
    buffers["image_height"][0] = 32
    for key in ("denoise_b1_4", "decode_b1_32x32"):
        fwds[key]()
        assert int(buffers["completion_records"][0, 1, 5].item()) == ERROR
        assert int(buffers["completion_records"][0, 1, 6].item()) != 0
    assert float(views.latents[2, 0, 0].item()) == 107.0
    assert int(buffers["rgba_32x32"][0, 0, 0, 0].item()) == 11
    assert int(pool[0].count_nonzero().item()) == 0


def test_vae_loader_rejects_missing_or_mismatched_latents_stats(tmp_path: Path):
    import json

    from hyperflare_recipes.recipes.qwen_image21.vae import load_qwen_image21_vae_decoder

    vae_dir = tmp_path / "vae"
    vae_dir.mkdir()
    (vae_dir / "config.json").write_text(
        json.dumps({"z_dim": 64, "out_channels": 4, "latents_mean": [], "latents_std": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="latents_mean"):
        load_qwen_image21_vae_decoder(vae_dir, device="cpu")


def test_transformer_config_rejects_mismatched_sample_sigmas_length(tmp_path: Path):
    import json

    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text(json.dumps({"num_layers": 32}), encoding="utf-8")
    (tmp_path / "model_index.json").write_text(
        json.dumps({"sample_sigmas": [1.0, 0.75, 0.5, 0.25]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sample_sigmas"):
        QwenImage21TransformerConfig.from_snapshot(tmp_path)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefill_prefix_kv_streaming_matches_stacked_and_preserves_sentinel(dtype):
    cfg = QwenImage21TransformerConfig(
        in_channels=16,
        out_channels=16,
        patch_size=1,
        num_layers=2,
        num_attention_heads=2,
        attention_head_dim=16,
        context_in_dim=32,
        mlp_ratio=2,
        axes_dims_rope=(4, 6, 6),
    )
    tr = QwenImage21Transformer(cfg, max_prefix_tokens=8).to(dtype).eval()
    prompt_embeds = torch.randn((1, 8, 32), dtype=dtype)
    cap_len = torch.tensor([5], dtype=torch.int32)

    with torch.no_grad():
        k_ref, v_ref = tr.prefill_prefix_kv(prompt_embeds, cap_len)
        dest_k = torch.zeros((3, 2, 8, 2, 16), dtype=dtype)
        dest_v = torch.zeros((3, 2, 8, 2, 16), dtype=dtype)
        # Inactive call writes to sentinel row 0 -> must stay all zero!
        tr.prefill_prefix_kv(
            prompt_embeds,
            cap_len,
            dest_k=dest_k,
            dest_v=dest_v,
            state_idx=torch.tensor([0], dtype=torch.long),
            active=torch.tensor([False], dtype=torch.bool),
        )
        assert int(dest_k.count_nonzero().item()) == 0
        assert int(dest_v.count_nonzero().item()) == 0

        # Active call writes to row 2 -> exact match with stacked output, rows 0 & 1 untouched!
        tr.prefill_prefix_kv(
            prompt_embeds,
            cap_len,
            dest_k=dest_k,
            dest_v=dest_v,
            state_idx=torch.tensor([2], dtype=torch.long),
            active=torch.tensor([True], dtype=torch.bool),
        )
    assert torch.equal(dest_k[2:3], k_ref)
    assert torch.equal(dest_v[2:3], v_ref)
    assert int(dest_k[0].count_nonzero().item()) == 0
    assert int(dest_k[1].count_nonzero().item()) == 0


def test_non_bucket_max_active_state_pool_passes_diagnostic_options():
    """SF1: state_rows must be sized from slots = request_capacity(max_active)."""
    import types

    from ignition.cli import serve
    from ignition.preparation.diffusion import diffusion_server_config
    from ignition.components.capacity import request_capacity

    # Default max_concurrency=2 is an exact power-of-two bucket (no-op vs SM120 receipt).
    assert _state_row_counts(2) == (2, 2, 3)
    assert request_capacity(2) == 2

    # Non-bucket max_active=3 expands to slots=4 -> state_rows=4 -> pool_rows=5.
    slots, state_rows, pool_rows = _state_row_counts(3)
    assert (slots, state_rows, pool_rows) == (4, 4, 5)
    assert slots == request_capacity(3)

    _, contract = build_signatures_and_contract(
        resolutions=DEFAULT_RESOLUTIONS,
        input_vocabulary=151936,
        max_prompt_tokens=MAX_PROMPT_TOKENS,
        state_row_bytes=STATE_ROW_BYTES,
    )
    server_config = diffusion_server_config(
        model_id="Qwen-Image-2.1-Turbo",
        identity="test-identity",
        model_contract=contract,
        max_sequence_tokens=MAX_PROMPT_TOKENS,
        state_rows=state_rows,
        frontend={"prompt_encoder": "PROMPT_JINJA"},
        assets={},
        max_active=3,
        served_names=("Qwen-Image-2.1-Turbo",),
    )

    pool, cap = _allocate_state_pool(state_rows, device=torch.device("cpu"))
    assert tuple(pool.shape) == (5, STATE_ROW_BYTES)
    assert cap.tolist() == [5, 0]
    execution_rows = request_capacity(3) * max(
        g["state_rows_per_request"] for g in server_config["model_contract"]["graphs"]
    )
    assert cap[0].item() == execution_rows + 1 == 5

    # Verify serve._diagnostic_options row-backing gate accepts pool_rows=5 (with pages=1 for zero-KV bypass).
    model = types.SimpleNamespace(
        max_active=3,
        server_config=server_config,
        buffers={"memory_capacity": torch.tensor([int(cap[0].item()), 1], dtype=torch.int64)},
    )
    opts = serve._diagnostic_options(model, {"bind": "127.0.0.1:0"})
    assert opts["bind"] == "127.0.0.1:0"

    # Negative control: sizing state_rows from raw max_active=3 (pool_rows=4 <= execution_rows=4) fails.
    _, bad_cap = _allocate_state_pool(3, device=torch.device("cpu"))
    assert bad_cap.tolist() == [4, 0]
    bad_model = types.SimpleNamespace(
        max_active=3,
        server_config=server_config,
        buffers={"memory_capacity": torch.tensor([int(bad_cap[0].item()), 1], dtype=torch.int64)},
    )
    with pytest.raises(serve.PreparationError, match="cannot hold"):
        serve._diagnostic_options(bad_model, {"bind": "127.0.0.1:0"})
