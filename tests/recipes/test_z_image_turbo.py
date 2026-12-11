# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and Flare v0.7.4 contract tests for Tongyi-MAI/Z-Image-Turbo diffusion recipe."""

from __future__ import annotations

import json
from pathlib import Path

from google.protobuf import json_format
import pytest
import torch

from ignition.components.sampling import ERROR, INACTIVE, RUNNING
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.diffusion import diffusion_server_config
from ignition.preparation.execution import PreparedExecution
from ignition.preparation.frontend import PromptEncoder, frontend_assets, prepare_frontend

from hyperflare_recipes.components.diffusion_completion import (
    COMPLETION_RECORD_FIELDS,
    DiffusionCompletionWriter,
)
from hyperflare_recipes.components.flux_vae import FluxVaeConfig, FluxVaeDecoder
from hyperflare_recipes.components.philox_noise import philox_randn
from hyperflare_recipes.recipes import aliases, resolve
from hyperflare_recipes.recipes.z_image_turbo.bootstrap import (
    DEFAULT_RESOLUTIONS,
    DEFAULT_STEPS,
    MAX_PROMPT_TOKENS,
    STATE_ROW_BYTES,
    _StateViews,
    build_signatures_and_contract,
    patch_tokens_for_resolution,
)
from hyperflare_recipes.recipes.z_image_turbo.recipe import RECIPE
from hyperflare_recipes.recipes.z_image_turbo.text_encoder import Qwen3EncoderConfig, Qwen3TextEncoder
from hyperflare_recipes.recipes.z_image_turbo.transformer import (
    ZImageTransformer,
    ZImageTransformerConfig,
    flow_match_euler_sigmas,
    patchify_latents,
    unpatchify_latents,
)


class _FakeGraph:
    def __init__(self, handle: int) -> None:
        self._handle = handle

    def raw_cuda_graph_exec(self) -> int:
        return self._handle

    def raw_cuda_graph(self) -> int:
        return self._handle


class _CpuPreparedExecution(PreparedExecution):
    def _validate_resources(self, *, export_graphs=False):
        handles = [g.raw_cuda_graph_exec() for g in self.graphs.values()]
        spans = []
        addr = 0x10_0000
        for tensor in self.buffers.values():
            nbytes = tensor.numel() * tensor.element_size()
            addr = (addr + 255) // 256 * 256
            spans.append((addr, nbytes))
            addr += nbytes
        return (1, handles, spans)


def test_recipe_registration_and_zero_kv_declaration():
    assert "z-image-turbo" in aliases()
    resolved = resolve("z-image-turbo")
    assert resolved.recipe is RECIPE
    assert resolved.checkpoint.repository == "Tongyi-MAI/Z-Image-Turbo"
    assert RECIPE.page_tokens == 0
    assert RECIPE.sampling_defaults is None
    assert RECIPE.ranks[1].page_bytes == 0
    assert RECIPE.ranks[1].state_row_bytes == STATE_ROW_BYTES
    assert RECIPE.benchmark_world_sizes == ()


def test_philox_noise_deterministic_and_normal():
    seeds = torch.tensor([7, 42, 7], dtype=torch.int64)
    out = philox_randn(seeds, (16, 16, 16), dtype=torch.float32)
    assert out.shape == (3, 16, 16, 16)
    assert torch.isfinite(out).all()
    assert torch.equal(out[0], out[2])
    assert not torch.equal(out[0], out[1])
    assert abs(out.mean().item()) < 0.05
    assert 0.9 < out.std().item() < 1.1


def test_diffusion_completion_writer_matches_helios_abi():
    records = torch.zeros((2, 4, COMPLETION_RECORD_FIELDS), dtype=torch.int64)
    frame_index = torch.tensor([1], dtype=torch.int32)
    sub_seq = torch.tensor([123], dtype=torch.int64)
    writer = DiffusionCompletionWriter(records, frame_index, sub_seq, device="cpu")
    writer.write(
        torch.tensor([2, -1], dtype=torch.int32),
        torch.tensor([99, 0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        batch_capacity=2,
    )
    active = records[1, 2]
    assert active[0].item() == 99
    assert active[1].item() == 123
    assert active[4].item() == -1
    assert active[5].item() == RUNNING
    assert active[6].item() == 0
    assert active[12].item() == -1
    assert active[13].item() == -1
    assert active[15].item() == 1
    assert (active[16:] == -1).all()
    for idle_slot in (0, 1, 3):
        assert records[1, idle_slot, 5].item() == INACTIVE
        assert records[1, idle_slot, 6].item() == 0

    # Invalid active row surfaces ERROR status and non-zero error_code without affecting idle slots.
    writer.write(
        torch.tensor([2, -1], dtype=torch.int32),
        torch.tensor([99, 0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        batch_capacity=2,
        row_valid=torch.tensor([False, True], dtype=torch.bool),
    )
    assert records[1, 2, 5].item() == ERROR
    assert records[1, 2, 6].item() != 0
    for idle_slot in (0, 1, 3):
        assert records[1, idle_slot, 5].item() == INACTIVE
        assert records[1, idle_slot, 6].item() == 0


def test_flow_match_euler_sigmas_match_diffusers_shift3():
    expected = [1.0, 0.95454545, 0.9, 0.83333333, 0.75, 0.64285714, 0.5, 0.3, 0.0]
    for k in range(DEFAULT_STEPS):
        sk, sn = flow_match_euler_sigmas(
            torch.tensor([k], dtype=torch.int32),
            torch.tensor([DEFAULT_STEPS], dtype=torch.int32),
            shift=3.0,
        )
        assert abs(sk.item() - expected[k]) < 1e-6
        assert abs(sn.item() - expected[k + 1]) < 1e-6


def test_patchify_unpatchify_roundtrip():
    for width, height, _ in DEFAULT_RESOLUTIONS:
        lat = torch.randn(1, 16, height // 8, width // 8)
        patches = patchify_latents(lat, patch_size=2)
        assert patches.shape == (1, patch_tokens_for_resolution(width, height), 64)
        restored = unpatchify_latents(patches, height // 8, width // 8, channels=16, patch_size=2)
        assert torch.equal(lat, restored)


def test_tiny_text_encoder_and_transformer_padding_invariance():
    te_cfg = Qwen3EncoderConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    te = Qwen3TextEncoder(te_cfg, max_seq_len=64, output_layer_index=-2).eval()
    assert te.run_layers == 2 and not te.apply_final_norm

    tr_cfg = ZImageTransformerConfig(
        dim=128,
        n_layers=2,
        n_refiner_layers=1,
        n_heads=2,
        n_kv_heads=2,
        cap_feat_dim=64,
        axes_dims=(16, 24, 24),
        axes_lens=(256, 64, 64),
    )
    tr = ZImageTransformer(tr_cfg).eval()

    ids_a = torch.randint(0, 128, (1, 64), dtype=torch.int32)
    ids_b = ids_a.clone()
    ids_b[:, 11:] = 99
    qlen = torch.tensor([11], dtype=torch.int32)

    with torch.no_grad():
        h_a = te(ids_a, qlen)
        h_b = te(ids_b, qlen)
        assert torch.allclose(h_a[:, :11], h_b[:, :11], atol=1e-5, rtol=1e-5)

        cap_a, cl_a = tr.encode_caption(h_a, qlen)
        cap_b, cl_b = tr.encode_caption(h_b, qlen)
        assert cl_a.item() == 32 and cl_b.item() == 32
        assert torch.allclose(cap_a, cap_b, atol=1e-5, rtol=1e-5)

        x0 = torch.randn(1, 32, 64)  # 4x8 or 8x4 patches
        y_land = tr.denoise_step(x0, cap_a, cl_a, torch.tensor([0]), torch.tensor([8]), torch.tensor([128]))
        y_port = tr.denoise_step(x0, cap_a, cl_a, torch.tensor([0]), torch.tensor([8]), torch.tensor([64]))
        y_land_b = tr.denoise_step(x0, cap_b, cl_b, torch.tensor([0]), torch.tensor([8]), torch.tensor([128]))
        assert torch.allclose(y_land, y_land_b, atol=1e-5, rtol=1e-5)
        # Landscape vs portrait share patch_tokens=32 but have distinct (h, w) 3D RoPE grids.
        assert not torch.allclose(y_land, y_port, atol=1e-4)


def test_tiny_flux_vae_decoder_outputs_rgb_u8():
    cfg = FluxVaeConfig(
        latent_channels=16,
        out_channels=3,
        block_out_channels=(32, 64, 64, 64),
        layers_per_block=1,
        norm_num_groups=8,
    )
    vae = FluxVaeDecoder(cfg).eval()
    with torch.no_grad():
        rgb = vae.decode_to_rgb_u8(torch.randn(1, 16, 4, 4))
    assert rgb.shape == (1, 32, 32, 3)
    assert rgb.dtype == torch.uint8
    assert rgb.is_contiguous()


def test_v074_diffusion_contract_and_manifest_roundtrip(tmp_path: Path):
    signatures, contract = build_signatures_and_contract()
    assert set(signatures) == {
        f"encode_b1_{MAX_PROMPT_TOKENS}",
        "denoise_b1_4096",
        "denoise_b1_3840",
        "decode_b1_1024x1024",
        "decode_b1_1280x768",
        "decode_b1_768x1280",
    }

    # Wire protobuf round-trip of ModelContract.
    wire = json_format.ParseDict(contract, pb.ModelContract())
    decoded = pb.ModelContract()
    decoded.ParseFromString(wire.SerializeToString())
    assert decoded.vocabulary == 0
    assert decoded.input_vocabulary == 151936
    assert decoded.cache.page_tokens == 0
    assert (decoded.iteration_bounds.min_steps, decoded.iteration_bounds.default_steps, decoded.iteration_bounds.max_steps) == (1, 8, 16)
    for graph in decoded.graphs:
        state_row_inputs = [inp for inp in graph.inputs if inp.buffer == "request_state_rows"]
        assert len(state_row_inputs) == 1
        assert state_row_inputs[0].indexing == pb.REQUEST_ROW

    # Validate PreparedExecution export manifest (tiny buffers with matching shapes for decode outputs).
    slots = 2
    state_rows = 2
    pool_rows = state_rows + 1
    buffers = {
        "frame_index": torch.zeros((1,), dtype=torch.int32),
        "submission_sequence": torch.zeros((1,), dtype=torch.int64),
        "completion_records": torch.zeros((2, slots, COMPLETION_RECORD_FIELDS), dtype=torch.int64),
        "request_state_rows": torch.ones((slots, 1), dtype=torch.int32),
        "row_slot_ids": torch.zeros((slots,), dtype=torch.int32),
        "row_generations": torch.ones((slots,), dtype=torch.int64),
        "live_rows": torch.ones((1,), dtype=torch.int32),
        "sampling_seed": torch.zeros((slots,), dtype=torch.int64),
        "image_width": torch.full((slots,), 1024, dtype=torch.int32),
        "image_height": torch.full((slots,), 1024, dtype=torch.int32),
        "diffusion_step_count": torch.full((slots,), 8, dtype=torch.int32),
        "diffusion_step_index": torch.zeros((slots,), dtype=torch.int32),
        "token_ids": torch.zeros((MAX_PROMPT_TOKENS,), dtype=torch.int32),
        "query_lengths": torch.full((slots,), 8, dtype=torch.int32),
        "state_pool": torch.zeros((pool_rows, 256), dtype=torch.uint8),
        "memory_capacity": torch.tensor([pool_rows, 0], dtype=torch.int64),
        "rgb_1024x1024": torch.zeros((1, 1024, 1024, 3), dtype=torch.uint8),
        "rgb_1280x768": torch.zeros((1, 768, 1280, 3), dtype=torch.uint8),
        "rgb_768x1280": torch.zeros((1, 1280, 768, 3), dtype=torch.uint8),
    }
    graphs = {name: _FakeGraph(idx + 1) for idx, name in enumerate(signatures)}
    exec_obj = _CpuPreparedExecution(
        graphs=graphs,
        signatures=signatures,
        buffers=buffers,
        resources=(),
        device=0,
        max_active=2,
    )
    manifest = exec_obj.export_manifest()
    by_name = {g["name"]: g for g in manifest["graphs"]}
    assert by_name["decode_b1_1024x1024"]["output_bindings"] == [
        {"buffer_name": "rgb_1024x1024", "rank_zero_only": True}
    ]
    assert "output_bindings" not in by_name["denoise_b1_4096"]

    # Validate frontend + diffusion_server_config.
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8")
    template = Path(__file__).parents[2] / "hyperflare_recipes" / "recipes" / "z_image_turbo" / "assets" / "chat_template.jinja"
    fe = prepare_frontend(tok_dir, eos_token_ids=(), prompt_encoder="PROMPT_JINJA", encode_only=True)
    assert fe.get("prompt_encoder", 0) == int(PromptEncoder.PROMPT_JINJA)
    assets = frontend_assets(tok_dir, prompt_encoder="PROMPT_JINJA", chat_template=template)
    assert set(assets) == {"tokenizer", "chat_template"}
    srv = diffusion_server_config(
        model_id="Z-Image-Turbo",
        identity="a" * 64,
        model_contract=contract,
        max_sequence_tokens=MAX_PROMPT_TOKENS,
        state_rows=state_rows,
        frontend=fe,
        assets=assets,
        max_active=2,
    )
    assert srv["pages"] == 0 and srv["page_tokens"] == 0 and srv["state_rows"] == state_rows


def test_state_views_alignment_and_isolation():
    pool = torch.zeros((3, STATE_ROW_BYTES), dtype=torch.uint8)
    views = _StateViews(pool)
    idx1 = torch.tensor([1], dtype=torch.long)
    idx2 = torch.tensor([2], dtype=torch.long)
    views.latents.index_copy_(0, idx1, torch.ones((1, 4096, 64), dtype=torch.float32))
    views.cap_len.index_copy_(0, idx2, torch.tensor([64], dtype=torch.int32))
    assert views.latents[1, 0, 0].item() == 1.0
    assert views.latents[2, 0, 0].item() == 0.0
    assert views.cap_len[2].item() == 64
    assert views.cap_len[0].item() == 0


def test_patch_tokens_for_resolution_rejects_oversized_spatial_axis():
    with pytest.raises(ValueError, match="spatial axis"):
        patch_tokens_for_resolution(16384, 64)
    with pytest.raises(ValueError, match="spatial axis"):
        patch_tokens_for_resolution(64, 16384)


def test_flow_match_euler_sigmas_clamps_out_of_range_steps():
    sigma_k, sigma_next = flow_match_euler_sigmas(
        torch.tensor([12, -2, 8], dtype=torch.int32),
        torch.tensor([8, 8, 8], dtype=torch.int32),
        shift=3.0,
    )
    assert torch.isfinite(sigma_k).all()
    assert torch.isfinite(sigma_next).all()
    assert (sigma_k >= 0.0).all() and (sigma_k <= 1.0).all()
    assert (sigma_next >= 0.0).all() and (sigma_next <= 1.0).all()
    # Past final step: sigma_k == 0 and sigma_next == 0 -> zero update.
    assert sigma_k[0].item() == 0.0 and sigma_next[0].item() == 0.0
    # Negative step: clamped to s_k == 1.0 -> sigma_k == 1.0.
    assert sigma_k[1].item() == pytest.approx(1.0)


def test_denoise_step_applies_velocity_negation_sign():
    cfg = ZImageTransformerConfig(
        in_channels=16,
        patch_size=2,
        f_patch_size=1,
        dim=32,
        n_layers=1,
        n_refiner_layers=1,
        n_heads=2,
        n_kv_heads=2,
        cap_feat_dim=16,
        axes_dims=(4, 6, 6),
        axes_lens=(64, 16, 16),
        shift=3.0,
    )
    tx = ZImageTransformer(cfg).eval()
    const_out = torch.full((1, 4, 64), 2.5, dtype=torch.float32)
    tx.predict_patch_velocity = lambda *args, **kwargs: const_out  # type: ignore[method-assign]
    x0 = torch.full((1, 4, 64), 1.0, dtype=torch.float32)
    cap = torch.zeros((1, 32, 32), dtype=torch.float32)
    cap_len = torch.tensor([32], dtype=torch.int32)
    step_idx = torch.tensor([0], dtype=torch.int32)
    step_cnt = torch.tensor([8], dtype=torch.int32)
    width = torch.tensor([32], dtype=torch.int32)
    sigma_k, sigma_next = flow_match_euler_sigmas(step_idx, step_cnt, shift=cfg.shift)
    # Official ZImagePipeline negates transformer output: noise_pred = -model_out,
    # so x_{k+1} = x_k + (sigma_next - sigma_k) * (-model_out) = x_k + (sigma_k - sigma_next) * model_out.
    expected = x0 + (sigma_k - sigma_next).view(-1, 1, 1) * const_out
    got = tx.denoise_step(x0, cap, cap_len, step_idx, step_cnt, width)
    assert torch.allclose(got, expected, atol=1e-6)
    assert (got > x0).all()


def test_transformer_rejects_mismatched_kv_heads():
    cfg = ZImageTransformerConfig(dim=32, n_heads=4, n_kv_heads=2, axes_dims=(4, 6, 6), axes_lens=(64, 16, 16))
    with pytest.raises(ValueError, match="n_kv_heads == n_heads"):
        ZImageTransformer(cfg)


def test_text_encoder_clamps_oob_and_negative_token_ids():
    te_cfg = Qwen3EncoderConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    te = Qwen3TextEncoder(te_cfg, max_seq_len=16, output_layer_index=-2).eval()
    ids = torch.tensor([[-5, 0, 15, 999] + [0] * 12], dtype=torch.int32)
    qlen = torch.tensor([4], dtype=torch.int32)
    with torch.no_grad():
        out = te(ids, qlen)
        clamped = te(ids.clamp(0, te_cfg.vocab_size - 1), qlen)
    assert torch.isfinite(out).all()
    assert torch.equal(out, clamped)


def test_transformer_image_rope_clamps_degenerate_width_and_cap_len():
    cfg = ZImageTransformerConfig(
        in_channels=16,
        patch_size=2,
        f_patch_size=1,
        dim=32,
        n_layers=1,
        n_refiner_layers=1,
        n_heads=2,
        n_kv_heads=2,
        cap_feat_dim=16,
        axes_dims=(4, 6, 6),
        axes_lens=(32, 8, 8),
        shift=3.0,
    )
    tx = ZImageTransformer(cfg).eval()
    # width=0 -> w_t clamped to 1 -> h_idx up to 63, clamped to axes_lens[1]-1=7;
    # cap_len=-5 or 999 -> clamped to [0, axes_lens[0]-1].
    cos, sin = tx._image_rope(
        cap_len=torch.tensor([-5, 999], dtype=torch.int32),
        image_width=torch.tensor([0, 999999], dtype=torch.int32),
        patch_tokens=64,
    )
    assert cos.shape == (2, 64, 1, 8)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()


def test_diffusion_completion_writer_clamps_oob_frame_and_slot():
    records = torch.full((2, 4, COMPLETION_RECORD_FIELDS), -1, dtype=torch.int64)
    frame_index = torch.tensor([99], dtype=torch.int32)
    submission_seq = torch.tensor([11], dtype=torch.int64)
    writer = DiffusionCompletionWriter(records, frame_index, submission_seq, device="cpu")
    writer.write(
        row_slot_ids=torch.tensor([7, -3], dtype=torch.int32),
        row_generations=torch.tensor([5, 6], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        batch_capacity=1,
    )
    # OOB frame_index=99 clamped to 1; OOB slot=7 does not crash or mark any slot active in frame 1.
    assert (records[1, :, 5] == INACTIVE).all()
    assert (records[0] == -1).all()

    frame_index.fill_(-5)
    writer.write(
        row_slot_ids=torch.tensor([2], dtype=torch.int32),
        row_generations=torch.tensor([9], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        batch_capacity=1,
    )
    # Negative frame_index=-5 clamped to 0 (field 0=generation, 1=submission_sequence, 5=status).
    assert records[0, 2, 0].item() == 9
    assert records[0, 2, 1].item() == 11
    assert records[0, 2, 5].item() == RUNNING
    assert records[0, 2, 6].item() == 0


def test_captured_forwards_guard_inactive_and_oob_state_rows():
    from hyperflare_recipes.recipes.z_image_turbo.bootstrap import _build_forwards

    class _StubTextEncoder:
        def __call__(self, tokens, qlen):
            return torch.ones((1, tokens.shape[1], 16), dtype=torch.float32)

    class _StubTransformer:
        def encode_caption(self, cap_feat, qlen):
            return (
                torch.full((1, cap_feat.shape[1], 3840), 1.5, dtype=torch.bfloat16),
                torch.tensor([32], dtype=torch.int32),
            )

        def denoise_step(self, x_cur, cap_ref, cap_len, step_idx, step_cnt, width):
            return x_cur + 2.0

    class _StubVae:
        def decode_to_rgb_u8(self, latents):
            b, _, h, w = latents.shape
            return torch.full((b, h * 8, w * 8, 3), 200, dtype=torch.uint8)

    pool = torch.zeros((3, STATE_ROW_BYTES), dtype=torch.uint8)
    views = _StateViews(pool)
    views.latents[1].fill_(7.0)
    views.latents[2].fill_(9.0)
    views.cap_len[1] = 64
    views.cap_len[2] = 96

    # 256x256 is 256 patch tokens (multiple of 32).
    buffers = {
        "frame_index": torch.zeros((1,), dtype=torch.int32),
        "submission_sequence": torch.tensor([1], dtype=torch.int64),
        "completion_records": torch.zeros((2, 2, COMPLETION_RECORD_FIELDS), dtype=torch.int64),
        "request_state_rows": torch.tensor([[1], [2]], dtype=torch.int32),
        "row_slot_ids": torch.tensor([0, 1], dtype=torch.int32),
        "row_generations": torch.tensor([1, 2], dtype=torch.int64),
        "live_rows": torch.tensor([0], dtype=torch.int32),
        "sampling_seed": torch.tensor([42, 43], dtype=torch.int64),
        "image_width": torch.tensor([256, 256], dtype=torch.int32),
        "image_height": torch.tensor([256, 256], dtype=torch.int32),
        "diffusion_step_count": torch.tensor([8, 8], dtype=torch.int32),
        "diffusion_step_index": torch.tensor([0, 0], dtype=torch.int32),
        "token_ids": torch.ones((MAX_PROMPT_TOKENS,), dtype=torch.int32),
        "query_lengths": torch.tensor([8, 8], dtype=torch.int32),
        "state_pool": pool,
        "memory_capacity": torch.tensor([3, 0], dtype=torch.int64),
        "rgb_256x256": torch.full((1, 256, 256, 3), 42, dtype=torch.uint8),
    }
    writer = DiffusionCompletionWriter(
        buffers["completion_records"], buffers["frame_index"], buffers["submission_sequence"], device="cpu"
    )
    forwards = _build_forwards(
        text_encoder=_StubTextEncoder(),
        transformer=_StubTransformer(),
        vae=_StubVae(),
        buffers=buffers,
        state_views=views,
        completion_writer=writer,
        resolutions=((256, 256, True),),
    )

    # Case 1: live_rows == 0 -> all writes route to sentinel row 0; live rows 1 & 2, rgb untouched, completion INACTIVE.
    for key in ("encode_b1_512", "denoise_b1_256", "decode_b1_256x256"):
        forwards[key]()
        assert (buffers["completion_records"][0, :, 5] == INACTIVE).all()
        assert (buffers["completion_records"][0, :, 6] == 0).all()
    assert (views.latents[1] == 7.0).all()
    assert (views.latents[2] == 9.0).all()
    assert views.cap_len[1].item() == 64
    assert (buffers["rgb_256x256"] == 42).all()

    # Case 2a: negative and OOB request_state_rows with live_rows == 1 -> sentinel row 0 only AND ERROR completion!
    buffers["live_rows"].fill_(1)
    for bad_row in (-1, 0, 3, 99):
        buffers["request_state_rows"][0, 0] = bad_row
        for key in ("encode_b1_512", "denoise_b1_256", "decode_b1_256x256"):
            forwards[key]()
            assert buffers["completion_records"][0, 0, 5].item() == ERROR
            assert buffers["completion_records"][0, 0, 6].item() != 0
            assert buffers["completion_records"][0, 1, 5].item() == INACTIVE
        assert (views.latents[1] == 7.0).all()
        assert (views.latents[2] == 9.0).all()
        assert (buffers["rgb_256x256"] == 42).all()

    # Case 2b: live_rows == 2 exceeding batch_capacity == 1 -> sentinel row 0 only AND ERROR completion!
    buffers["request_state_rows"][0, 0] = 1
    buffers["live_rows"].fill_(2)
    for key in ("encode_b1_512", "denoise_b1_256", "decode_b1_256x256"):
        forwards[key]()
        assert buffers["completion_records"][0, 0, 5].item() == ERROR
        assert buffers["completion_records"][0, 0, 6].item() != 0
    assert (views.latents[1] == 7.0).all()
    assert (views.latents[2] == 9.0).all()
    assert (buffers["rgb_256x256"] == 42).all()

    # Case 3: valid slot 0 -> row 1 with live_rows == 1 -> updates row 1, writes rgb=200, reports RUNNING.
    buffers["live_rows"].fill_(1)
    buffers["request_state_rows"][0, 0] = 1
    forwards["denoise_b1_256"]()
    assert (views.latents[1, :256] == 9.0).all()
    assert (views.latents[2] == 9.0).all()
    assert buffers["completion_records"][0, 0, 5].item() == RUNNING
    assert buffers["completion_records"][0, 0, 6].item() == 0
    forwards["decode_b1_256x256"]()
    assert (buffers["rgb_256x256"] == 200).all()
    assert buffers["completion_records"][0, 0, 5].item() == RUNNING
    assert buffers["completion_records"][0, 0, 6].item() == 0

    # Case 4: REQUEST_ROW indexing when concurrent request occupies slot 1 (row_slot_ids[0] == 1 -> request_state_rows[1, 0] == 2).
    buffers["row_slot_ids"][0] = 1
    buffers["row_slot_ids"][1] = 0
    buffers["request_state_rows"][0, 0] = 1
    buffers["request_state_rows"][1, 0] = 2
    buffers["rgb_256x256"].fill_(42)
    forwards["denoise_b1_256"]()
    assert (views.latents[1, :256] == 9.0).all()
    assert (views.latents[2, :256] == 11.0).all()
    assert buffers["completion_records"][0, 1, 5].item() == RUNNING
    assert buffers["completion_records"][0, 1, 6].item() == 0
    assert buffers["completion_records"][0, 0, 5].item() == INACTIVE
    forwards["decode_b1_256x256"]()
    assert (buffers["rgb_256x256"] == 200).all()
    assert buffers["completion_records"][0, 1, 5].item() == RUNNING
    assert buffers["completion_records"][0, 1, 6].item() == 0


def test_recipe_identity_tracks_text_encoder_config_and_compile_decoder(tmp_path):
    from hyperflare_recipes.recipes.z_image_turbo.bootstrap import PreparationConfig, _recipe_identity
    from hyperflare_recipes.recipes.z_image_turbo.recipe import ZImageTurboParameters

    for sub in ("text_encoder", "transformer", "vae", "scheduler"):
        (tmp_path / sub).mkdir()
    (tmp_path / "text_encoder" / "config.json").write_text(json.dumps({"vocab_size": 100}), encoding="utf-8")
    (tmp_path / "transformer" / "config.json").write_text(json.dumps({"dim": 3840}), encoding="utf-8")
    (tmp_path / "vae" / "config.json").write_text(json.dumps({"latent_channels": 16}), encoding="utf-8")
    (tmp_path / "scheduler" / "scheduler_config.json").write_text(json.dumps({"shift": 3.0}), encoding="utf-8")

    cfg_base = PreparationConfig(parameters=ZImageTurboParameters(compiled_forwards=False))
    cfg_compiled = PreparationConfig(parameters=ZImageTurboParameters(compiled_forwards=True))
    id_base = _recipe_identity(tmp_path, cfg_base)
    id_compiled = _recipe_identity(tmp_path, cfg_compiled)
    assert id_base != id_compiled

    (tmp_path / "text_encoder" / "config.json").write_text(json.dumps({"vocab_size": 200}), encoding="utf-8")
    id_te_changed = _recipe_identity(tmp_path, cfg_base)
    assert id_te_changed != id_base


def test_recipe_declaration_imports_without_torch_or_safetensors():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hyperflare_recipes.recipes.z_image_turbo.recipe import RECIPE; "
            "assert RECIPE.name == 'z_image_turbo'; "
            "assert not {'torch', 'safetensors', 'transformers', 'flare_heliopause', 'huggingface_hub', 'pynvml'} & set(sys.modules)",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_load_qwen3_text_encoder_meta_streaming_load(tmp_path):
    from safetensors.torch import save_file

    from hyperflare_recipes.recipes.z_image_turbo.text_encoder import load_qwen3_text_encoder

    te_cfg = Qwen3EncoderConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    ref = Qwen3TextEncoder(te_cfg, max_seq_len=16, output_layer_index=-2).to(torch.bfloat16).eval()
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": te_cfg.vocab_size,
                "hidden_size": te_cfg.hidden_size,
                "intermediate_size": te_cfg.intermediate_size,
                "num_hidden_layers": te_cfg.num_hidden_layers,
                "num_attention_heads": te_cfg.num_attention_heads,
                "num_key_value_heads": te_cfg.num_key_value_heads,
                "head_dim": te_cfg.head_dim,
                "rms_norm_eps": te_cfg.rms_norm_eps,
                "rope_theta": te_cfg.rope_theta,
            }
        ),
        encoding="utf-8",
    )
    raw_tensors = {f"model.{k}": v.detach().cpu() for k, v in ref.state_dict().items()}
    save_file(raw_tensors, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in raw_tensors}}),
        encoding="utf-8",
    )
    loaded = load_qwen3_text_encoder(tmp_path, device="cpu", dtype=torch.bfloat16, max_seq_len=16, output_layer_index=-2)
    ids = torch.tensor([[1, 2, 3, 4] + [0] * 12], dtype=torch.int32)
    qlen = torch.tensor([4], dtype=torch.int32)
    with torch.no_grad():
        assert torch.equal(loaded(ids, qlen), ref(ids, qlen))

    # Verify missing weights raise the explicit recipe diagnostic instead of raw PyTorch strict error.
    incomplete_dir = tmp_path / "incomplete"
    incomplete_dir.mkdir()
    (incomplete_dir / "config.json").write_text((tmp_path / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    partial = {k: v for i, (k, v) in enumerate(raw_tensors.items()) if i > 0}
    save_file(partial, str(incomplete_dir / "model-00001-of-00001.safetensors"))
    (incomplete_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in partial}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Qwen3TextEncoder weight mismatch"):
        load_qwen3_text_encoder(incomplete_dir, device="cpu", dtype=torch.bfloat16, max_seq_len=16, output_layer_index=-2)
