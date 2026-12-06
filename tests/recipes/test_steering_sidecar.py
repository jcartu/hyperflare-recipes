# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, validation, and subspace-projection tests for recipe steering sidecars."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, RotaryBatchInputs
from hyperflare_recipes.components.steering import (
    bind_steering_contract,
    gather_token_steering_scale,
    project_subspace_steering,
)
from hyperflare_recipes.recipes.deepseek41 import contract as ds_contract
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer as DeepSeekPreparedLayer
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from hyperflare_recipes.recipes.deepseek41.steering import (
    SteeringSidecar as DeepSeekSteeringSidecar,
    steer_attention as ds_steer_attention,
    steer_shared_expert as ds_steer_shared,
)
from hyperflare_recipes.recipes.qwen38 import contract as qw_contract
from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs as QwenDecoderInputs
from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters
from hyperflare_recipes.recipes.qwen38.steering import (
    SUBSPACE_RANK as QW_RANK,
    SteeringSidecar as QwenSteeringSidecar,
    steer_attention as qw_steer_attention,
)

DS_HIDDEN = 5120
QW_HIDDEN = 2560

EXPECTED_TEXT_FORWARD_KINDS = (
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
)
EXPECTED_NON_STEERED_KINDS = ("init", "restore", "snapshot", "vision")


def _write_deepseek_sidecar(
    path: Path,
    *,
    layers: range = range(4, 37),
    bad_norm: bool = False,
    nonpos_alpha: bool = False,
) -> Path:
    g = torch.Generator().manual_seed(2026)
    tensors: dict[str, torch.Tensor] = {}
    for layer in layers:
        vec = torch.randn((DS_HIDDEN,), generator=g, dtype=torch.float32)
        vec = (vec / vec.norm()).to(torch.bfloat16)
        vec = (vec.float() / vec.float().norm()).to(torch.bfloat16)
        if bad_norm and layer == layers[0]:
            vec = vec * 2.0
        gain = torch.ones((DS_HIDDEN,), dtype=torch.bfloat16) + 0.02 * torch.randn(
            (DS_HIDDEN,), generator=g, dtype=torch.bfloat16
        )
        alpha = 0.0 if (nonpos_alpha and layer == layers[-1]) else (0.65 + 0.005 * layer)
        tensors[f"layers.{layer}.alpha"] = torch.tensor(alpha, dtype=torch.float32)
        tensors[f"layers.{layer}.direction"] = vec
        tensors[f"layers.{layer}.attn_row_gain"] = gain
    save_file(tensors, str(path))
    return path


def _write_qwen_sidecar(
    path: Path,
    *,
    num_layers: int = 48,
    bad_ortho: bool = False,
    neg_strength: bool = False,
    all_zero: bool = False,
    zero_basis_with_pos_strength: bool = False,
) -> Path:
    g = torch.Generator().manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(num_layers):
        raw = torch.randn((QW_RANK, QW_HIDDEN), generator=g, dtype=torch.float32)
        q, _ = torch.linalg.qr(raw.t(), mode="reduced")
        basis = q.t().contiguous()
        if bad_ortho and layer == 5:
            basis[1] = basis[0]
        if zero_basis_with_pos_strength and layer == 2:
            basis.zero_()
        if all_zero:
            strength = 0.0
        elif neg_strength and layer == 3:
            strength = -0.5
        else:
            strength = 0.0 if layer == 0 else (0.15 + 0.01 * layer)
        tensors[f"layers.{layer}.strength"] = torch.tensor(strength, dtype=torch.float32)
        tensors[f"layers.{layer}.basis"] = basis
    save_file(tensors, str(path))
    return path


def test_paged_batch_and_decoder_suffix_padding_and_live_scales() -> None:
    dev = torch.device("cpu")
    b_off = BatchInputs.allocate(16, 4, dev, capacity=4, steering=False)
    assert "steering_scales" not in b_off.buffers()
    r_off = RotaryBatchInputs.allocate(16, 4, dev, capacity=4)
    assert "prefill_positions" in r_off.buffers()
    assert "steering_scales" not in r_off.buffers()

    b_on = BatchInputs.allocate(16, 4, dev, capacity=4, steering=True)
    assert b_on.buffers()["steering_scales"].shape == (4,)
    assert b_on.buffers()["steering_scales"].dtype == torch.float32

    meta = Metadata.allocate(8, 2, 4, dev, steering=True)
    assert meta.steering_scale is not None and meta.steering_scale.shape == (8, 1)
    starts = torch.tensor([0, 10], dtype=torch.int64)
    lengths = torch.tensor([3, 2], dtype=torch.int32)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)
    pages = torch.zeros((2, 4), dtype=torch.int32)
    tokens = torch.arange(6, dtype=torch.int64).view(2, 3)
    scales = torch.tensor([0.25, 0.75], dtype=torch.float32)
    meta.set(starts, lengths, state_rows, pages, tokens, torch.tensor([2], dtype=torch.int32), steering_scales=scales)
    expected = torch.tensor([0.25, 0.25, 0.25, 0.75, 0.75, 0.0, 0.0, 0.0], dtype=torch.float32)
    assert torch.equal(meta.steering_scale.squeeze(1), expected)

    packed = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, torch.tensor([2], dtype=torch.int32),
        token_capacity=8, steering_scales=scales,
    )
    assert packed.steering_scale is not None
    assert torch.equal(packed.steering_scale.squeeze(1), expected)

    # Full suffix window (10 live tokens > window 8): all 8 suffix positions carry the request scale.
    prefill_full = Metadata.allocate(16, 1, 4, dev, steering=True)
    prefill_full.set(
        torch.tensor([0]), torch.tensor([10], dtype=torch.int32), torch.tensor([1]),
        torch.zeros((1, 4), dtype=torch.int32), torch.arange(10, dtype=torch.int64).view(1, 10),
        torch.tensor([1], dtype=torch.int32), steering_scales=torch.tensor([0.5], dtype=torch.float32),
    )
    suffix_full = PreparedDecoderSuffix(prefill_full, window=8).begin(prefill_full)
    assert suffix_full.metadata.steering_scale is not None
    assert torch.equal(suffix_full.metadata.steering_scale.squeeze(1), torch.full((8,), 0.5, dtype=torch.float32))

    # Partial suffix window (5 live tokens < window 8): positions 0..4 carry 0.5 and padded positions 5..7 are 0.0.
    prefill_short = Metadata.allocate(16, 1, 4, dev, steering=True)
    prefill_short.set(
        torch.tensor([0]), torch.tensor([5], dtype=torch.int32), torch.tensor([1]),
        torch.zeros((1, 4), dtype=torch.int32), torch.arange(5, dtype=torch.int64).view(1, 5),
        torch.tensor([1], dtype=torch.int32), steering_scales=torch.tensor([0.5], dtype=torch.float32),
    )
    suffix_short = PreparedDecoderSuffix(prefill_short, window=8).begin(prefill_short)
    assert suffix_short.metadata.steering_scale is not None
    assert torch.equal(
        suffix_short.metadata.steering_scale.squeeze(1),
        torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0], dtype=torch.float32),
    )


def test_deepseek41_sidecar_validation_layer_scale_guard_and_partial_sum_linearity(tmp_path: Path) -> None:
    syn = _write_deepseek_sidecar(tmp_path / "ds_ok.safetensors", layers=range(4, 12))
    sc = DeepSeekSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=DS_HIDDEN)
    assert set(sc.layers) == set(range(4, 12))

    bad_key_path = tmp_path / "bad_key.safetensors"
    save_file({"unexpected.tensor": torch.zeros(4)}, str(bad_key_path))
    with pytest.raises(ValueError, match="unexpected DeepSeek V4.1 steering sidecar tensor key"):
        DeepSeekSteeringSidecar.load(bad_key_path, torch.device("cpu"), hidden_size=DS_HIDDEN)
    with pytest.raises(ValueError, match="non-unit-norm"):
        DeepSeekSteeringSidecar.load(_write_deepseek_sidecar(tmp_path / "bad_n.safetensors", bad_norm=True), torch.device("cpu"), hidden_size=DS_HIDDEN)
    with pytest.raises(ValueError, match="non-positive-alpha"):
        DeepSeekSteeringSidecar.load(_write_deepseek_sidecar(tmp_path / "bad_a.safetensors", nonpos_alpha=True), torch.device("cpu"), hidden_size=DS_HIDDEN)
    layer = sc.layers[6]
    # Execute PreparedLayer.__call__ up to the steering scale check when metadata omits steering_scale.
    stub_layer = SimpleNamespace(
        row_shard_dma=False,
        row_shard_roce=False,
        engram=None,
        pipelined_ffn=False,
        pipelined_attn=None,
        pipelined_attn_hc=False,
        split_mhc=False,
        attention_hc=lambda res, pre_mix=None: (res, res, res, res),
        attention=lambda norm, meta, sel, indices=None, window_cache=None: (norm, (), sel),
        has_image_mask=False,
        steering=layer,
    )
    with pytest.raises(ValueError, match="requires per-token scale"):
        DeepSeekPreparedLayer.__call__(
            stub_layer,
            (torch.zeros((2, DS_HIDDEN), dtype=torch.bfloat16),),
            torch.zeros((2, 4), dtype=torch.float32),
            SimpleNamespace(steering_scale=None),
            None,
            None,
            boundary=((torch.zeros((2, DS_HIDDEN)),) * 4, torch.zeros((2, 4))),
        )
    g = torch.Generator().manual_seed(42)
    attn_out = torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    scales = torch.tensor([-0.0, 0.0, 0.5, 1.0], dtype=torch.float32)
    ts = gather_token_steering_scale(scales, torch.tensor([0, 1, 2, 3], dtype=torch.int32))
    steered_attn = ds_steer_attention(attn_out, layer, ts)
    assert torch.equal(steered_attn[0].view(torch.uint16), attn_out[0].view(torch.uint16))
    assert torch.equal(steered_attn[1].view(torch.uint16), attn_out[1].view(torch.uint16))
    assert not torch.equal(steered_attn[3].view(torch.uint16), attn_out[3].view(torch.uint16))

    # Compare projection before and after summing four FP32 partials within floating-point tolerance.
    partials_fp32 = [torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.float32) for _ in range(4)]
    sum_then_steer = ds_steer_shared(sum(partials_fp32), layer, ts)
    steer_then_sum = sum(ds_steer_shared(p_r, layer, ts) for p_r in partials_fp32)
    assert torch.allclose(sum_then_steer, steer_then_sum, atol=1e-4, rtol=1e-4)

    ctx = ParameterContext(gpus=(), world_size=4, checkpoint=None, root=None)
    DeepSeek41Parameters(steering_sidecar=str(syn)).validate(ctx)
    DeepSeek41Parameters(steering_sidecar=str(syn), row_shard_prefill=True).validate(ctx)
    DeepSeek41Parameters(steering_sidecar=str(syn), row_shard_prefill=True, row_shard_attention=True).validate(ctx)
    with pytest.raises(UsageError, match="does not exist"):
        DeepSeek41Parameters(steering_sidecar=str(tmp_path / "nope.safetensors")).validate(ctx)


def test_deepseek41_row_shard_dma_roce_and_ffn_gathered_steering(tmp_path: Path) -> None:
    syn = _write_deepseek_sidecar(tmp_path / "ds_rs.safetensors", layers=range(4, 8))
    sc = DeepSeekSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=DS_HIDDEN)
    layer = sc.layers[6]
    g = torch.Generator().manual_seed(777)

    # 1. _run_ffn_gathered must bypass supports_residual when steering is active so routed output is untouched.
    tokens = 8
    half = 4
    s_tok = 2
    routed_fixed = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    shared_fixed = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    ts_half = torch.tensor([[0.0], [0.5], [1.0], [0.0]], dtype=torch.float32)

    class _ResidualShared:
        supports_residual = True

        def __init__(self, out: torch.Tensor) -> None:
            self.out = out
            self.saw_residual = False

        def __call__(self, x: torch.Tensor, *, encoded_bases=None, residual=None) -> torch.Tensor:
            if residual is not None:
                self.saw_residual = True
                return self.out + residual
            return self.out

    shared_mock = _ResidualShared(shared_fixed)
    ffn_stub = SimpleNamespace(
        steering=layer,
        ffn_packed_gather=False,
        ffn_quantizer_plan=None,
        experts=lambda vals, rids, rw, **kw: routed_fixed,
        shared=shared_mock,
    )
    meta_packed = torch.zeros((half, 8), dtype=torch.bfloat16)
    vals_bf16 = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires per-token scale"):
        DeepSeekPreparedLayer._run_ffn_gathered(ffn_stub, vals_bf16, meta_packed, token_scale=None)
    out_steered, _ = DeepSeekPreparedLayer._run_ffn_gathered(ffn_stub, vals_bf16, meta_packed, token_scale=ts_half)
    assert not shared_mock.saw_residual
    expected_partial = routed_fixed + ds_steer_shared(shared_fixed, layer, ts_half)
    assert torch.equal(out_steered.view(torch.uint16), expected_partial.view(torch.uint16))

    # 2. _run_row_shard_dma (row_shard_attention=True & False): verify real gather_token_steering_scale
    #    with distinct per-request scales and a mixed live/padded trailing B shard (row 6 live, row 7 padded -> 0.0).
    req_scales = torch.tensor([0.25, 1.0, 0.5], dtype=torch.float32)
    tok_reqs = torch.tensor([0, 1, 2, 0, 1, 2, 1, 2], dtype=torch.int32)
    tok_pos = torch.tensor([0, 1, 0, 2, 3, 4, 5, -1], dtype=torch.int32)
    ts_full = gather_token_steering_scale(req_scales, tok_reqs, tok_pos >= 0)
    assert ts_full[6].item() == 1.0
    assert ts_full[7].item() == 0.0
    rank = 1
    shard_rows_a = torch.arange(rank * s_tok, (rank + 1) * s_tok, dtype=torch.int64)
    shard_rows_b = torch.arange(half + rank * s_tok, half + (rank + 1) * s_tok, dtype=torch.int64)
    raw_att_a = torch.randn((s_tok, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_att_b = torch.randn((s_tok, DS_HIDDEN), generator=g, dtype=torch.bfloat16)

    for use_row_shard_attn in (True, False):
        seen_ffn_hc_att: list[torch.Tensor] = []
        seen_ffn_scales: list[torch.Tensor] = []

        class _MockCR:
            def __init__(self, out: torch.Tensor) -> None:
                self._out = out

            def start(self, x, *, dependencies=(), copy_input=False):
                return SimpleNamespace(output=self._out)

            def finish(self, pending, dep):
                return pending.output

        def _ffn_hc(att, res, post, comb, *, pre_mix=None, pre_out=None):
            seen_ffn_hc_att.append(att)
            return res, post, comb, att

        def _run_ffn_gathered(vals, meta, *, token_scale=None):
            seen_ffn_scales.append(token_scale)
            return torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16), None

        attn_obj = SimpleNamespace(
            mode="decode",
            init_window_cache=lambda meta, dev: None,
            run_shard_qkv_q=lambda norm, **kw: (norm, norm, None),
            run_shard_mla_wo=lambda q, wv, *a, half_idx=0, **kw: raw_att_a if half_idx == 0 else raw_att_b,
            run_half=lambda src, *a, half_idx=0, **kw: raw_att_a if half_idx == 0 else raw_att_b,
        )
        dma_stub = SimpleNamespace(
            shard_tokens=s_tok,
            half_tokens=half,
            steering=layer,
            incoming_post=None,
            engram=None,
            has_image_mask=False,
            shard_rows_a=shard_rows_a,
            shard_rows_b=shard_rows_b,
            shard_offset_a=torch.tensor([rank * s_tok], dtype=torch.int32),
            shard_offset_b=torch.tensor([half + rank * s_tok], dtype=torch.int32),
            ffn_packed_gather=True,
            row_shard_attention=use_row_shard_attn,
            pipelined_attn="full",
            pipelined_attn_hc=False,
            p2p_kv_gather=False,
            defer_mlp_b=False,
            post=None,
            attention_hc=lambda src, *, pre_mix=None, pre_out=None: (src, src, src, src),
            _prepare_attn_shard=lambda x: x,
            _unpack_attn_gathered=lambda x: (x, None),
            attention=attn_obj,
            cr_kv_gather_0=_MockCR(torch.zeros((half, 512), dtype=torch.bfloat16)),
            cr_kv_gather_1=_MockCR(torch.zeros((half, 512), dtype=torch.bfloat16)),
            cr_attn_gather_0=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_attn_gather_1=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_att_0=_MockCR(raw_att_a),
            cr_att_1=_MockCR(raw_att_b),
            ffn_hc=_ffn_hc,
            _prepare_ffn_shard=lambda norm, mask, valid: norm,
            cr_ffn_packed_0=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_ffn_packed_1=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            _run_ffn_gathered=_run_ffn_gathered,
            cr_mlp_0=_MockCR(torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_mlp_1=_MockCR(torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
        )
        meta_missing = SimpleNamespace(steering_scale=None, live_counts=torch.tensor([tokens], dtype=torch.int32))
        with pytest.raises(ValueError, match="requires per-token scale"):
            DeepSeekPreparedLayer._run_row_shard_dma(
                dma_stub,
                (torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16), torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
                (torch.zeros((s_tok, 4), dtype=torch.float32), torch.zeros((s_tok, 4), dtype=torch.float32)),
                meta_missing, None, None,
            )
        meta_ok = SimpleNamespace(steering_scale=ts_full, live_counts=torch.tensor([tokens], dtype=torch.int32))
        DeepSeekPreparedLayer._run_row_shard_dma(
            dma_stub,
            (torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16), torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
            (torch.zeros((s_tok, 4), dtype=torch.float32), torch.zeros((s_tok, 4), dtype=torch.float32)),
            meta_ok, None, None,
        )
        assert len(seen_ffn_hc_att) == 2
        assert torch.equal(
            seen_ffn_hc_att[0].view(torch.uint16),
            ds_steer_attention(raw_att_a, layer, ts_full[shard_rows_a]).view(torch.uint16),
        )
        assert torch.equal(
            seen_ffn_hc_att[1].view(torch.uint16),
            ds_steer_attention(raw_att_b, layer, ts_full[shard_rows_b]).view(torch.uint16),
        )
        # Rank 1's B shard covers global row 6 (live, scale 1.0) and row 7 (padded, token_positions == -1 -> 0.0).
        assert not torch.equal(seen_ffn_hc_att[1][0].view(torch.uint16), raw_att_b[0].view(torch.uint16))
        assert torch.equal(seen_ffn_hc_att[1][1].view(torch.uint16), raw_att_b[1].view(torch.uint16))
        assert len(seen_ffn_scales) == 2
        assert torch.equal(seen_ffn_scales[0], ts_full[:half])
        assert torch.equal(seen_ffn_scales[1], ts_full[half:])

    # 3. _run_row_shard_roce (row_shard_attn=True & False): verify shard_rows attention & real 2-shard
    #    gathered FFN multiplication with full token_scale.
    roce_rows = torch.arange(2, 6, dtype=torch.int64)
    raw_roce_att = torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    roce_routed = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    roce_shared = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    for use_roce_attn in (True, False):
        seen_roce_att: list[torch.Tensor] = []
        seen_roce_mlp_in: list[torch.Tensor] = []
        roce_shared_mock = _ResidualShared(roce_shared)
        roce_stub = SimpleNamespace(
            shard_tokens=4,
            steering=layer,
            engram=None,
            row_shard_attn=use_roce_attn,
            has_image_mask=False,
            shard_rows=roce_rows,
            shard_offset=torch.tensor([2], dtype=torch.int32),
            post=None,
            ffn_packed_gather=False,
            ffn_quantizer_plan=None,
            ffn_shared_encoded=False,
            routed_meta=None,
            experts=lambda vals, *a, **kw: roce_routed,
            shared=roce_shared_mock,
            attention_hc=lambda src, *, pre_mix=None, pre_out=None: (src, src, src, src),
            attn_gather=lambda x: x,
            attention=lambda norm, *a, **kw: (raw_roce_att, (), None),
            attention_reduce=lambda x: x,
            ffn_hc=lambda att, r, p, c, *, pre_mix=None, pre_out=None: (seen_roce_att.append(att) or (r, p, c, att)),
            _prepare_ffn_shard=lambda norm, mask, valid: (norm, norm),
            ffn_vals_gather=lambda x: torch.cat([x, x], dim=0),
            ffn_meta_gather=lambda x: torch.cat([x, x], dim=0),
            mlp_reduce=lambda x: (seen_roce_mlp_in.append(x) or x[:4]),
        )
        roce_stub._run_ffn_gathered = lambda vf, mf, *, token_scale=None, _s=roce_stub: DeepSeekPreparedLayer._run_ffn_gathered(
            _s, vf, mf, token_scale=token_scale
        )
        meta_roce = SimpleNamespace(steering_scale=ts_full, live_counts=torch.tensor([tokens], dtype=torch.int32))
        DeepSeekPreparedLayer._run_row_shard_roce(
            roce_stub,
            (torch.zeros((4, DS_HIDDEN), dtype=torch.bfloat16),),
            torch.zeros((4, 4), dtype=torch.float32),
            meta_roce, None, None,
        )
        assert len(seen_roce_att) == 1
        assert torch.equal(
            seen_roce_att[0].view(torch.uint16),
            ds_steer_attention(raw_roce_att, layer, ts_full[roce_rows]).view(torch.uint16),
        )
        assert not roce_shared_mock.saw_residual
        assert len(seen_roce_mlp_in) == 1
        expected_roce_mlp = roce_routed + ds_steer_shared(roce_shared, layer, ts_full)
        assert torch.equal(seen_roce_mlp_in[0].view(torch.uint16), expected_roce_mlp.view(torch.uint16))
        # Live row 6 differs from unsteered partial; trailing padded row 7 preserves unsteered bits identically.
        assert not torch.equal(seen_roce_mlp_in[0][6].view(torch.uint16), (roce_routed + roce_shared)[6].view(torch.uint16))
        assert torch.equal(seen_roce_mlp_in[0][7:].view(torch.uint16), (roce_routed + roce_shared)[7:].view(torch.uint16))


def test_qwen38_sidecar_validation_nonzero_basis_and_rank2_projection(tmp_path: Path) -> None:
    syn = _write_qwen_sidecar(tmp_path / "qw_ok.safetensors")
    sc = QwenSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=QW_HIDDEN)
    assert len(sc.layers) == 48
    assert sc.layers[0].strength == 0.0

    with pytest.raises(ValueError, match="orthogonal"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "bad_o.safetensors", bad_ortho=True), torch.device("cpu"), hidden_size=QW_HIDDEN)
    with pytest.raises(ValueError, match="negative-strength"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "bad_s.safetensors", neg_strength=True), torch.device("cpu"), hidden_size=QW_HIDDEN)
    with pytest.raises(ValueError, match="at least one positive-strength"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "zero.safetensors", all_zero=True), torch.device("cpu"), hidden_size=QW_HIDDEN)
    with pytest.raises(ValueError, match="all-zero basis"):
        QwenSteeringSidecar.load(
            _write_qwen_sidecar(tmp_path / "zero_basis.safetensors", zero_basis_with_pos_strength=True),
            torch.device("cpu"),
            hidden_size=QW_HIDDEN,
        )

    layer = sc.layers[7]
    scales = torch.tensor([-0.0, 1.0, 0.0, 0.5], dtype=torch.float32)
    req_ids = torch.tensor([0, 3, -1, 99, 1, 1], dtype=torch.int32)
    query_pos = torch.tensor([0, 5, -1, -1, 2, -1], dtype=torch.int32)
    ts = gather_token_steering_scale(scales, req_ids, query_pos >= 0)
    # Last token has req_ids==1 (scale 1.0) but query_pos==-1 (padded), so its scale is masked to 0.0.
    assert torch.equal(ts.squeeze(1), torch.tensor([0.0, 0.5, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32))

    g = torch.Generator().manual_seed(99)
    replicated_out = torch.randn((6, QW_HIDDEN), generator=g, dtype=torch.bfloat16)
    out = qw_steer_attention(replicated_out, layer, ts)
    for r in (0, 2, 3, 5):
        assert torch.equal(out[r].view(torch.uint16), replicated_out[r].view(torch.uint16))

    q = layer.basis
    p_mat = torch.eye(QW_HIDDEN, dtype=torch.float32) - layer.strength * (q.t() @ q)
    out_fp32 = project_subspace_steering(replicated_out.float(), q, layer.strength, ts)
    assert torch.allclose(out_fp32[4], replicated_out[4].float() @ p_mat.t(), atol=1e-5, rtol=1e-5)

    ctx = ParameterContext(gpus=(), world_size=4, checkpoint=None, root=None)
    Qwen38Parameters(steering_sidecar=str(syn)).validate(ctx)
    with pytest.raises(UsageError, match="cannot accompany --shard-hyperconnections"):
        Qwen38Parameters(steering_sidecar=str(syn), shard_hyperconnections=True).validate(ctx)


def _build_deepseek_bootstrap_signatures(steering: bool) -> tuple[dict[str, SimpleNamespace], dict[str, torch.Tensor]]:
    """Construct hand-built signatures mirroring the field lists in `deepseek41/bootstrap.py`."""
    dev = torch.device("cpu")
    inp = BatchInputs.allocate(64, 8, dev, capacity=4, steering=steering)
    buffers = dict(inp.buffers())
    buffers["state_pool"] = torch.zeros((8, 64), dtype=torch.uint8)
    buffers["request_pending_token"] = torch.zeros((4, 8), dtype=torch.uint8)
    buffers["cache.layer0.kv"] = torch.zeros((4, 16), dtype=torch.uint8)
    buffers["vision_patches"] = torch.zeros((256, 64), dtype=torch.float32)

    forward_inputs = (*inp.buffers(), "sampling_grammar_mask")
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    resume_inputs = (*row_inputs, "steering_scales", "sampling_grammar_mask") if steering else (*row_inputs, "sampling_grammar_mask")
    maintenance_base = tuple(c.text_inputs("init").keys())

    sigs: dict[str, SimpleNamespace] = {}
    for k in ("prefill", "terminal_prefill", "scored_prefill", "decode", "speculative", "mixed"):
        sigs[f"ds_{k}"] = SimpleNamespace(
            name=f"ds_{k}", kind=k, batch_size=4, token_count=64,
            token_capacity=6, speculation_enabled=True,
            inputs=forward_inputs, outputs=(),
        )
    sigs["ds_resume"] = SimpleNamespace(
        name="ds_resume", kind="resume", batch_size=4, token_count=1,
        token_capacity=1, speculation_enabled=False,
        inputs=resume_inputs, outputs=(),
    )
    for k in ("init", "restore", "snapshot"):
        fields = row_inputs if k == "snapshot" else maintenance_base
        sigs[f"ds_{k}"] = SimpleNamespace(
            name=f"ds_{k}", kind=k, batch_size=4, token_count=1,
            token_capacity=1, speculation_enabled=False,
            inputs=(*fields, "page_tables"), outputs=(),
        )
    sigs["ds_vision"] = SimpleNamespace(
        name="ds_vision", kind="vision", batch_size=1, token_count=256,
        token_capacity=1, speculation_enabled=False,
        inputs=("vision_patches",), outputs=(),
    )
    return sigs, buffers


def _build_qwen_bootstrap_signatures(steering: bool) -> tuple[dict[str, SimpleNamespace], dict[str, torch.Tensor]]:
    """Construct hand-built signatures mirroring the field lists in `qwen38/bootstrap.py`."""
    dev = torch.device("cpu")
    inp = QwenDecoderInputs.allocate(dev, context=4096, tokens=64, capacity=4, steering=steering)
    buffers = dict(inp.buffers())
    buffers["state_pool"] = torch.zeros((8, 64), dtype=torch.uint8)
    buffers["request_pending_token"] = torch.zeros((4, 8), dtype=torch.uint8)
    for k in ("state_source_slots", "state_destination_slots", "state_qsa_slots", "state_accepted_tokens"):
        buffers[k] = torch.zeros(4, dtype=torch.int32)
    buffers["vision_patches"] = torch.zeros((256, 64), dtype=torch.float32)

    forward_fields = (*inp.buffers(), "sampling_grammar_mask")
    state_fields = ("state_source_slots", "state_destination_slots", "state_qsa_slots", "state_accepted_tokens")
    admission_fields = tuple(k for k in c.text_inputs("init") if k not in state_fields)
    snapshot_fields = tuple(f for f in forward_fields if f != "steering_scales")

    sigs: dict[str, SimpleNamespace] = {}
    for k in EXPECTED_TEXT_FORWARD_KINDS:
        sigs[f"qw_{k}"] = SimpleNamespace(
            name=f"qw_{k}", kind=k, batch_size=4, token_count=64,
            token_capacity=6, speculation_enabled=(k != "resume"),
            inputs=forward_fields, outputs=(),
        )
    for k in ("init", "restore", "snapshot"):
        fields = state_fields + (snapshot_fields if k == "snapshot" else ("request_state_rows", *admission_fields))
        if k == "restore":
            fields += ("page_tables",)
        sigs[f"qw_{k}"] = SimpleNamespace(
            name=f"qw_{k}", kind=k, batch_size=4, token_count=1,
            token_capacity=1, speculation_enabled=False,
            inputs=fields, outputs=(),
        )
    sigs["qw_vision"] = SimpleNamespace(
        name="qw_vision", kind="vision", batch_size=1, token_count=256,
        token_capacity=1, speculation_enabled=False,
        inputs=("vision_patches",), outputs=(),
    )
    return sigs, buffers


def test_deepseek41_and_qwen38_contracts_bind_text_forwards_and_exclude_maintenance() -> None:
    pool_qw = SimpleNamespace(
        layout=SimpleNamespace(row_bytes=64, region=lambda _n: SimpleNamespace(offset=0, nbytes=8))
    )
    sigs_qw_off, bufs_qw_off = _build_qwen_bootstrap_signatures(steering=False)
    mc_qw_off = qw_contract.prepare(sigs_qw_off, bufs_qw_off, pool_qw, page_tokens=64, draft_lag=1, steering=False)
    assert "core_parameters" not in mc_qw_off
    for g in mc_qw_off["graphs"]:
        assert all(b["buffer"] != "steering_scales" for b in g["inputs"])

    sigs_qw_on, bufs_qw_on = _build_qwen_bootstrap_signatures(steering=True)
    mc_qw_on = qw_contract.prepare(sigs_qw_on, bufs_qw_on, pool_qw, page_tokens=64, draft_lag=1, steering=True)
    assert mc_qw_on["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    ]
    by_kind_qw = {sigs_qw_on[g["graph"]].kind: g for g in mc_qw_on["graphs"]}
    for fk in EXPECTED_TEXT_FORWARD_KINDS:
        sb = [b for b in by_kind_qw[fk]["inputs"] if b["buffer"] == "steering_scales"]
        assert len(sb) == 1 and sb[0]["source"] == p.CORE_PARAMETER and sb[0]["indexing"] == p.SUBMISSION_ROW
    for mk in EXPECTED_NON_STEERED_KINDS:
        assert [b for b in by_kind_qw[mk]["inputs"] if b["buffer"] == "steering_scales"] == []

    pool_ds = SimpleNamespace(
        pages={"layer0.kv": torch.zeros((4, 16), dtype=torch.uint8)},
        config=SimpleNamespace(text={"compress_ratios": [1]}),
        layout=SimpleNamespace(row_bytes=64, region=lambda _n: SimpleNamespace(offset=0, nbytes=8)),
    )
    sigs_ds_off, bufs_ds_off = _build_deepseek_bootstrap_signatures(steering=False)
    mc_ds_off = ds_contract.prepare(sigs_ds_off, bufs_ds_off, pool_ds, page_tokens=128, draft_lag=0, steering=False)
    assert "core_parameters" not in mc_ds_off

    sigs_ds_on, bufs_ds_on = _build_deepseek_bootstrap_signatures(steering=True)
    mc_ds_on = ds_contract.prepare(sigs_ds_on, bufs_ds_on, pool_ds, page_tokens=128, draft_lag=0, steering=True)
    assert mc_ds_on["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    ]
    by_kind_ds = {sigs_ds_on[g["graph"]].kind: g for g in mc_ds_on["graphs"]}
    for fk in EXPECTED_TEXT_FORWARD_KINDS:
        sb = [b for b in by_kind_ds[fk]["inputs"] if b["buffer"] == "steering_scales"]
        assert len(sb) == 1 and sb[0]["parameter"] == "steering_scale"
    for mk in EXPECTED_NON_STEERED_KINDS:
        assert [b for b in by_kind_ds[mk]["inputs"] if b["buffer"] == "steering_scales"] == []

    assert bind_steering_contract({"prefill": {}}, enabled=False) == ()


def test_deepseek41_pre_allreduce_attention_linearity_and_split_mhc_fused_path(tmp_path: Path) -> None:
    """Verify steer_attention linearity in real arithmetic and two-layer linked ffn_fused_mhc handoff."""
    from hyperflare_recipes.components.mhc_overlap import link_fused_mhc_layers

    syn = _write_deepseek_sidecar(tmp_path / "ds_fused.safetensors")
    sc = DeepSeekSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=DS_HIDDEN)
    layer = sc.layers[4]
    g = torch.Generator().manual_seed(2026)

    # 1. Device mismatch fails loudly rather than silently launching cross-device pointers
    with pytest.raises(ValueError, match="same device"):
        project_subspace_steering(
            torch.zeros((2, DS_HIDDEN), dtype=torch.bfloat16),
            layer.direction.to("meta"),
            layer.alpha,
            torch.zeros((2, 1), dtype=torch.float32),
        )

    # 2. Pre-AllReduce algebraic linearity in real arithmetic (FP32) + BF16 -0.0/0.0 bit preservation
    partials = [torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.bfloat16) for _ in range(4)]
    partials[0][0] = torch.tensor(-0.0, dtype=torch.bfloat16)
    scales = torch.tensor([[0.0], [-0.0], [0.5], [1.0]], dtype=torch.float32)

    pre_sum_fp32 = sum(
        project_subspace_steering(
            p.float(), layer.direction, layer.alpha, scales, gain_delta=layer.attention_gain_delta
        )
        for p in partials
    )
    post_sum_fp32 = project_subspace_steering(
        sum(p.float() for p in partials),
        layer.direction,
        layer.alpha,
        scales,
        gain_delta=layer.attention_gain_delta,
    )
    assert torch.allclose(pre_sum_fp32, post_sum_fp32, atol=1e-5, rtol=1e-5)

    steered_p0 = ds_steer_attention(partials[0], layer, scales)
    assert torch.equal(steered_p0[:2].view(torch.uint16), partials[0][:2].view(torch.uint16))
    assert not torch.equal(steered_p0[3].view(torch.uint16), partials[0][3].view(torch.uint16))

    # 3. Two actually linked layers through real `link_fused_mhc_layers([layer0, layer1])`:
    #    layer0 (steered) sets `defer_mlp_reduce = True`, feeds steered `attended` into `ffn_fused_mhc`,
    #    and hands `(routed, steered_shared, residual, post, comb)` into layer1's `attn_fused_mhc`.
    tokens = 4
    raw_attended_0 = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_routed_0 = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_shared_0 = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_attended_1 = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    res_in = torch.zeros((tokens, 4, DS_HIDDEN), dtype=torch.bfloat16)
    norm_in = torch.zeros((tokens, DS_HIDDEN), dtype=torch.bfloat16)
    post_t = torch.zeros((tokens, 4), dtype=torch.float32)
    comb_t = torch.zeros((tokens, 4), dtype=torch.float32)
    mix_t = torch.zeros((tokens, 4), dtype=torch.float32)

    shared_runtime = object()
    seen_l0_fused_x: list[torch.Tensor] = []
    seen_l1_attn_sum: list[torch.Tensor] = []

    class _MockAttnFusedMhc:
        runtime = shared_runtime

        def __call__(self, prev_routed, prev_res, prev_post, prev_comb, *, pre_mix, input_addend=None):
            assert input_addend is not None
            seen_l1_attn_sum.append(prev_routed + input_addend)
            return prev_res, norm_in, None, None

    layer0 = SimpleNamespace(
        row_shard_dma=False,
        row_shard_roce=False,
        engram=None,
        carry=False,
        pipelined_ffn=False,
        pipelined_attn=None,
        pipelined_attn_hc=False,
        split_mhc=True,
        attn_fused_mhc=None,
        ffn_fused_mhc=lambda x, r, p, c, *, pre_mix, dependencies=(): (seen_l0_fused_x.append(x) or (r, norm_in, None, None)),
        fused_mhc_runtime=shared_runtime,
        defer_mlp_reduce=False,
        has_image_mask=False,
        has_valid_tokens=False,
        steering=layer,
        concurrent_shared=None,
        post=None,
        attention_hc=SimpleNamespace(
            post_y_norm=lambda *a, **kw: (res_in, norm_in, None, None),
            start_sinkhorn=lambda r, dep: "attn_tok_0",
            finish_sinkhorn=lambda tok, dep: (post_t, comb_t, mix_t),
        ),
        attention=lambda norm, meta, sel, **kw: (raw_attended_0, (), sel),
        ffn_hc=SimpleNamespace(
            start_sinkhorn=lambda r, dep: "ffn_tok_0",
            finish_sinkhorn=lambda tok, dep: (post_t, comb_t, mix_t),
        ),
        router_projection=lambda x: x,
        router=lambda logits, **kw: SimpleNamespace(ids=None, weights=None, selected_logits=None),
        experts=lambda norm, ids, w, **kw: raw_routed_0,
        shared=lambda norm: raw_shared_0,
    )
    layer1 = SimpleNamespace(
        row_shard_dma=False,
        row_shard_roce=False,
        engram=None,
        carry=True,
        pipelined_ffn=False,
        pipelined_attn=None,
        pipelined_attn_hc=False,
        split_mhc=True,
        attn_fused_mhc=_MockAttnFusedMhc(),
        ffn_fused_mhc=lambda x, r, p, c, *, pre_mix, dependencies=(): (r, norm_in, None, None),
        fused_mhc_runtime=shared_runtime,
        defer_mlp_reduce=False,
        has_image_mask=False,
        has_valid_tokens=False,
        steering=None,
        concurrent_shared=None,
        post=None,
        attention_hc=SimpleNamespace(
            start_sinkhorn=lambda r, dep: "attn_tok_1",
            finish_sinkhorn=lambda tok, dep: (post_t, comb_t, mix_t),
        ),
        attention=lambda norm, meta, sel, **kw: (raw_attended_1, (), sel),
        ffn_hc=SimpleNamespace(
            start_sinkhorn=lambda r, dep, *extra: SimpleNamespace(pre_out=None),
            finish_sinkhorn=lambda tok, dep: (post_t, comb_t, mix_t),
        ),
        router_projection=lambda x: x,
        router=lambda logits, **kw: SimpleNamespace(ids=None, weights=None, selected_logits=None),
        experts=lambda norm, ids, w, **kw: raw_routed_0,
        shared=lambda norm: raw_shared_0,
        mlp_reduce=lambda x, dependencies=(): x,
    )

    link_fused_mhc_layers([layer0, layer1])
    assert layer0.defer_mlp_reduce is True
    assert layer1.defer_mlp_reduce is False

    meta = SimpleNamespace(steering_scale=scales, token_ids=torch.zeros(tokens, dtype=torch.int64))
    incoming_01, mix_01, _, _ = DeepSeekPreparedLayer.__call__(layer0, (res_in,), mix_t, meta, None, None)
    assert len(seen_l0_fused_x) == 1
    expected_att_0 = ds_steer_attention(raw_attended_0, layer, scales)
    assert torch.equal(seen_l0_fused_x[0].view(torch.uint16), expected_att_0.view(torch.uint16))
    assert len(incoming_01) == 5

    DeepSeekPreparedLayer.__call__(layer1, incoming_01, mix_01, meta, None, None)
    assert len(seen_l1_attn_sum) == 1
    expected_l1_sum = raw_routed_0 + ds_steer_shared(raw_shared_0, layer, scales)
    assert torch.equal(seen_l1_attn_sum[0].view(torch.uint16), expected_l1_sum.view(torch.uint16))
    assert torch.equal(seen_l1_attn_sum[0][:2].view(torch.uint16), (raw_routed_0 + raw_shared_0)[:2].view(torch.uint16))
    assert not torch.equal(seen_l1_attn_sum[0][3].view(torch.uint16), (raw_routed_0 + raw_shared_0)[3].view(torch.uint16))


def test_triton_subspace_steering_sm120_offline_compile() -> None:
    """Compile all production sm_120 Triton steering specializations (including gain-only) on CPU."""
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from hyperflare_recipes.components.steering import _project_subspace_steering_kernel

    target = GPUTarget("cuda", 120, 32)
    base_sig = {
        "InPtr": "*bf16",
        "OutPtr": "*bf16",
        "BasisPtr": "*fp32",
        "GainPtr": "*fp32",
        "ScalePtr": "*fp32",
        "strength": "fp64",  # Verify FP64 scalar input under torch.compile casts cleanly to FP32
        "in_row_stride": "i32",
        "out_row_stride": "i32",
        "basis_row_stride": "i32",
        "scale_row_stride": "i32",
    }
    for hidden, rank, has_strength, has_gain in (
        (5120, 1, True, True),
        (5120, 1, True, False),
        (5120, 1, False, True),
        (2560, 2, True, False),
    ):
        src = ASTSource(
            fn=_project_subspace_steering_kernel,
            signature=base_sig,
            constexprs={
                "HIDDEN": hidden,
                "RANK": rank,
                "HAS_STRENGTH": has_strength,
                "HAS_GAIN": has_gain,
                "BLOCK_D": 1024,
            },
        )
        compiled = triton.compile(src, target=target, options={"num_warps": 8})
        assert compiled.asm.get("ptx")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity check")
def test_triton_subspace_steering_cuda_matches_torch_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    import hyperflare_recipes.components.steering as st_mod

    ref_fn = st_mod._project_subspace_steering_torch
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(777)

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("CUDA BF16 Triton test unexpectedly fell back to PyTorch reference")

    for hidden, rank, strength, has_gain in (
        (5120, 1, 1.35, True),
        (5120, 1, 1.35, False),
        (5120, 1, 0.0, True),
        (2560, 2, 1.35, False),
    ):
        # Include row-strided non-contiguous x (sliced from wider stride) and explicit BF16 NaN payload
        backing = torch.randn((34, hidden), generator=g, device=dev, dtype=torch.bfloat16)
        x = backing[::2]
        x[0] = torch.tensor(-0.0, device=dev, dtype=torch.bfloat16)
        x[1, 0] = torch.tensor(0x7FC1, device=dev, dtype=torch.uint16).view(torch.bfloat16)
        raw_b = torch.randn((rank, hidden), generator=g, device=dev, dtype=torch.float32)
        basis, _ = torch.linalg.qr(raw_b.t(), mode="reduced")
        basis = basis.t().contiguous()
        gain = torch.randn((hidden,), generator=g, device=dev, dtype=torch.float32) * 0.05 if has_gain else None
        scales = torch.tensor(
            [[0.0], [-0.0], [0.25], [0.5], [1.0]] + [[float(i % 3) * 0.5] for i in range(12)],
            device=dev,
            dtype=torch.float32,
        )
        basis_2d = basis.unsqueeze(0) if basis.ndim == 1 else basis
        out_torch = ref_fn(x, basis_2d, strength, scales, gain_delta=gain)
        with monkeypatch.context() as mp:
            mp.setattr(st_mod, "_project_subspace_steering_torch", _forbid_fallback)
            out_triton = project_subspace_steering(x, basis, strength, scales, gain_delta=gain)
        zero_rows = (scales[:, 0] == 0.0)
        nz_rows = ~zero_rows
        assert torch.equal(out_triton[zero_rows].view(torch.uint16), x[zero_rows].view(torch.uint16))
        assert not torch.equal(out_triton[nz_rows].view(torch.uint16), x[nz_rows].view(torch.uint16))
        assert torch.allclose(out_triton[nz_rows].float(), out_torch[nz_rows].float(), atol=1e-4, rtol=2 * (2**-7))

    # CUDA graph capture + replay toggling live scales in-place (0.0 <-> 1.0)
    x_g = torch.randn((4, 5120), generator=g, device=dev, dtype=torch.bfloat16)
    b_g = torch.randn((1, 5120), generator=g, device=dev, dtype=torch.float32)
    b_g = b_g / b_g.norm()
    gd_g = torch.randn((5120,), generator=g, device=dev, dtype=torch.float32) * 0.05
    s_g = torch.zeros((4, 1), device=dev, dtype=torch.float32)
    # Warmup before capture
    _ = project_subspace_steering(x_g, b_g, 1.2, s_g, gain_delta=gd_g)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g = project_subspace_steering(x_g, b_g, 1.2, s_g, gain_delta=gd_g)
    s_g.fill_(0.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g.view(torch.uint16), x_g.view(torch.uint16))
    s_g.copy_(torch.tensor([[0.0], [1.0], [0.5], [1.0]], device=dev, dtype=torch.float32))
    graph.replay()
    torch.cuda.synchronize()
    ref_g = ref_fn(x_g, b_g, 1.2, s_g, gain_delta=gd_g)
    assert torch.equal(out_g[0].view(torch.uint16), x_g[0].view(torch.uint16))
    assert not torch.equal(out_g[1].view(torch.uint16), x_g[1].view(torch.uint16))
    assert torch.allclose(out_g[1:].float(), ref_g[1:].float(), atol=1e-4, rtol=2 * (2**-7))


def test_metadata_pack_seams_fast_path_forwards_steering_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    """SM103 fused seams metadata pack must populate steering_scale for live rows and zero padded rows."""
    import hyperflare_recipes.components.sm103_inkling2_seams_kernel as seams_mod

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    calls: list[int] = []

    def _fake_launch(
        starts, lengths, state_rows, pages, tokens, live_rows, rotary_offset,
        out_token_ids, out_sample_indices, out_query_start_loc, out_state_rows,
        out_starts, out_lengths, out_requests, out_positions, out_page_table,
        out_token_page_table, out_live_counts, out_rotary_positions,
    ) -> None:
        calls.append(1)
        out_token_ids.copy_(torch.tensor([10, 11, 20, 0, 0], dtype=torch.int64))
        out_sample_indices.copy_(torch.tensor([1, 2], dtype=torch.int64))
        out_query_start_loc.copy_(torch.tensor([0, 2, 3], dtype=torch.int32))
        out_state_rows.copy_(state_rows)
        out_starts.copy_(starts)
        out_lengths.copy_(lengths.to(torch.int32))
        out_requests.copy_(torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64))
        out_positions.copy_(torch.tensor([5, 6, 9, -1, -1], dtype=torch.int64))
        out_page_table.copy_(pages)
        if out_token_page_table is not None:
            out_token_page_table.copy_(pages[out_requests])
        out_live_counts.copy_(torch.tensor([3, 2], dtype=torch.int32))

    monkeypatch.setattr(
        seams_mod,
        "loaded_if_ready",
        lambda _device: SimpleNamespace(launch_fused_metadata_pack_pdl=_fake_launch),
    )

    starts = torch.tensor([5, 9], dtype=torch.int64)
    lengths = torch.tensor([2, 1], dtype=torch.int32)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)
    pages = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    tokens = torch.tensor([[10, 11], [20, 0]], dtype=torch.int64).as_subclass(_FakeCudaTensor)
    live_rows = torch.tensor(2, dtype=torch.int32)
    scales = torch.tensor([0.25, 0.8], dtype=torch.float32)

    packed = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, live_rows,
        token_capacity=5, steering_scales=scales,
    )
    assert len(calls) == 1
    assert packed.steering_scale is not None
    assert torch.equal(
        packed.steering_scale,
        torch.tensor([[0.25], [0.25], [0.8], [0.0], [0.0]], dtype=torch.float32),
    )

    unsteered = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, live_rows,
        token_capacity=5, steering_scales=None,
    )
    assert len(calls) == 2
    assert unsteered.steering_scale is None


def test_tiered_moe_offload_and_steering_sidecar_coexist_on_preparation_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Combined --tiered-moe-offload and --steering-sidecar configs preserve properties and disjoint identity keys."""
    from dataclasses import replace
    import json

    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    from hyperflare_recipes.parameters import TieredMoeOffloadParameters
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.qwen38 import bootstrap as qw_bootstrap

    qw_sidecar = _write_qwen_sidecar(tmp_path / "qw_steer.safetensors", num_layers=4)
    ds_sidecar = _write_deepseek_sidecar(tmp_path / "ds_steer.safetensors", layers=range(4, 6))

    # 1. Qwen3.8 combined config + _identity payload verification
    qw_offload = TieredMoeOffloadParameters(
        enabled=True,
        offloaded_expert_bytes=67_947_724_800,
        default_predictor_model="qwen38",
    )
    qw_params = replace(
        Qwen38Parameters(),
        tiered_moe_offload=qw_offload,
        steering_sidecar=str(qw_sidecar),
    )
    qw_params.validate(ParameterContext(world_size=1))
    qw_cfg = qw_bootstrap.PreparationConfig(parameters=qw_params)
    assert qw_cfg.tiered_moe_offload.enabled is True
    assert qw_cfg.steering_sidecar == str(qw_sidecar)

    captured_payloads: list[dict] = []
    real_dumps = json.dumps

    def _capture_dumps(obj, *args, **kwargs):
        if isinstance(obj, dict) and "checkpoint" in obj:
            captured_payloads.append(dict(obj))
        return real_dumps(obj, *args, **kwargs)

    manifest = SimpleNamespace(
        headers_sha256="hdr-sha",
        metadata_sha256={"config.json": "cfg-sha"},
    )
    qw_hex = "ab" * 32
    with monkeypatch.context() as mp:
        mp.setattr(qw_bootstrap.json, "dumps", _capture_dumps)
        id_both = qw_bootstrap._identity(manifest, 1, config=qw_cfg, steering_sha256=qw_hex)
        id_no_steer = qw_bootstrap._identity(manifest, 1, config=qw_cfg, steering_sha256=None)
        qw_cfg_no_offload = qw_bootstrap.PreparationConfig(
            parameters=replace(qw_params, tiered_moe_offload=replace(qw_offload, enabled=False))
        )
        id_no_offload = qw_bootstrap._identity(manifest, 1, config=qw_cfg_no_offload, steering_sha256=qw_hex)

    assert id_both != id_no_steer
    assert id_both != id_no_offload
    both_payload = captured_payloads[0]
    assert both_payload["steering_sidecar_sha256"] == qw_hex
    assert both_payload["tiered_moe_offload"] == "learned"
    assert "qwen38/model.safetensors" in both_payload["tiered_moe_weights"]

    # 2. DeepSeek-V4.1 combined config (TP2 + --tiered-moe-offload + --steering-sidecar)
    ds_offload = TieredMoeOffloadParameters(
        enabled=True,
        offloaded_expert_bytes=288_777_830_400,
        default_predictor_model="deepseek41",
    )
    ds_params = replace(
        DeepSeek41Parameters(),
        tiered_moe_offload=ds_offload,
        steering_sidecar=str(ds_sidecar),
        row_shard_prefill=False,
    )
    ds_params.validate(ParameterContext(world_size=2))
    ds_cfg = ds_bootstrap.PreparationConfig(devices=(0, 1), parameters=ds_params)
    assert ds_cfg.tiered_moe_offload.enabled is True
    assert ds_cfg.steering_sidecar == str(ds_sidecar)

    ds_tiered_fields = TieredMoeAttachment.identity_fields_for(ds_cfg.tiered_moe_offload)
    assert set(ds_tiered_fields) == {"tiered_moe_offload", "tiered_moe_weights"}
    assert "steering_sidecar_sha256" not in ds_tiered_fields
    assert ds_tiered_fields["tiered_moe_offload"] == "learned"
    assert "deepseek41/model.safetensors" in ds_tiered_fields["tiered_moe_weights"]
    ds_identity_payload = {
        "contract": "deepseek41.graph-inputs.v1",
        **ds_tiered_fields,
        "steering_sidecar_sha256": "cd" * 32,
    }
    assert set(ds_identity_payload) == {
        "contract",
        "tiered_moe_offload",
        "tiered_moe_weights",
        "steering_sidecar_sha256",
    }


def test_deepseek41_sm103_reference_rejects_steering_sidecar(tmp_path: Path) -> None:
    """DeepSeek V4.1 SM103 TP1 reference preparation must explicitly reject --steering-sidecar."""
    from dataclasses import replace

    from hyperflare_recipes.components.expert_placement import ExpertPlacement
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.deepseek41.sm103 import SM103Config

    syn = _write_deepseek_sidecar(tmp_path / "ds_sm103.safetensors")
    sm103_gpu = SimpleNamespace(capability=(10, 3))
    with pytest.raises(UsageError, match="reference SM103 preparation does not support --steering-sidecar"):
        DeepSeek41Parameters(steering_sidecar=str(syn)).validate(
            ParameterContext(gpus=(sm103_gpu,), world_size=1, checkpoint=None, root=None)
        )

    target = ExpertPlacement(384, tuple(range(160, 384)), tuple(range(256)))
    draft = ExpertPlacement(128, (), tuple(range(128)))
    placements = tuple((f"layers.{i}.ffn", target) for i in range(40)) + tuple(
        (f"mtp.{i}.ffn", draft) for i in range(3)
    )
    sm103_cfg = SM103Config(placements)

    # Without steering_sidecar, SM103 TP1 reference PreparationConfig constructs cleanly.
    ok_cfg = ds_bootstrap.PreparationConfig(
        devices=(0,),
        kernel_cache=tmp_path,
        sm103=sm103_cfg,
        parameters=replace(DeepSeek41Parameters(), row_shard_prefill=False, expert_scale_compression=replace(DeepSeek41Parameters().expert_scale_compression, encoding=None)),
    )
    assert ok_cfg.steering_sidecar is None

    # With steering_sidecar, PreparationConfig must fail closed instead of silently dropping it.
    with pytest.raises(ValueError, match="reference SM103 preparation does not support --steering-sidecar"):
        ds_bootstrap.PreparationConfig(
            devices=(0,),
            kernel_cache=tmp_path,
            sm103=sm103_cfg,
            parameters=replace(
                DeepSeek41Parameters(),
                row_shard_prefill=False,
                expert_scale_compression=replace(DeepSeek41Parameters().expert_scale_compression, encoding=None),
                steering_sidecar=str(syn),
            ),
        )


def test_prepared_batch_begin_skips_steering_gather_for_validator_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PreparedBatch.begin skips steering_scale gather when Metadata was allocated without steering, even after functional()."""
    import hyperflare_recipes.components.paged_batch as pb

    device = torch.device("cpu")
    capacity = 4
    tokens = 4
    blocks = 2
    inputs = BatchInputs.allocate(tokens, blocks, device, capacity=capacity, steering=True)
    inputs.steering_scales.copy_(torch.tensor([0.25, 0.75, 0.0, 0.5], dtype=torch.float32))
    inputs.live_rows.fill_(2)
    inputs.row_slot_ids[:2].copy_(torch.tensor([0, 1], dtype=torch.int32))
    inputs.row_generations[:2].copy_(torch.tensor([1, 1], dtype=torch.int32))
    inputs.page_tables[0, 0] = 0
    inputs.page_tables[1, 0] = 1
    requests = SimpleNamespace(
        capacity=capacity,
        vocab_size=32,
        generation=torch.tensor([1, 1, 0, 0], dtype=torch.int32),
        status=torch.zeros(capacity, dtype=torch.int32),
        error_code=torch.zeros(capacity, dtype=torch.int32),
    )
    pool = SimpleNamespace(
        capacity=capacity,
        state_rows=capacity,
        backing=SimpleNamespace(nbytes=0),
    )
    shard = SimpleNamespace(world_size=1)
    monkeypatch.setattr(
        pb,
        "PreparedTokenState",
        lambda *a, **kw: SimpleNamespace(
            prepare=lambda: None,
            functional=lambda: None,
            consume=lambda *x: None,
            gather=lambda: (
                torch.tensor([5, 6], dtype=torch.int64),
                torch.tensor([0, 0], dtype=torch.int64),
                torch.tensor([1, 1], dtype=torch.int32),
                torch.tensor([1, 1], dtype=torch.int32),
            ),
        ),
    )

    validator_meta = Metadata.allocate(tokens, 2, blocks, device, steering=False)
    steered_meta = Metadata.allocate(tokens, 2, blocks, device, steering=True)
    validator_batch = pb.PreparedBatch(inputs, requests, validator_meta, pool=pool, mode="decode", shard=shard).functional()
    steered_batch = pb.PreparedBatch(inputs, requests, steered_meta, pool=pool, mode="decode", shard=shard).functional()
    assert validator_batch.metadata is None
    assert steered_batch.metadata is None

    gather_calls = 0
    orig_gather = pb.gather_token_steering_scale

    def spy_gather(*args, **kwargs):
        nonlocal gather_calls
        gather_calls += 1
        return orig_gather(*args, **kwargs)

    monkeypatch.setattr(pb, "gather_token_steering_scale", spy_gather)

    totals = torch.zeros((1, 2 * capacity), dtype=torch.bfloat16)
    totals[0, capacity : capacity + 2] = 1.0
    present = torch.tensor([True, True, False, False])

    out_validator = validator_batch.begin(totals, present=present)
    assert out_validator.steering_scale is None
    assert gather_calls == 0

    out_steered = steered_batch.begin(totals, present=present)
    assert gather_calls == 1
    assert out_steered.steering_scale is not None
    assert out_steered.steering_scale.shape == (tokens, 1)
    assert torch.allclose(out_steered.steering_scale[:2, 0], torch.tensor([0.25, 0.75]))
    assert torch.all(out_steered.steering_scale[2:, 0] == 0.0)


def test_sidecar_loaders_require_hidden_size_and_check_layer_count_before_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sidecar loaders require explicit hidden_size, check layer_count before allocating buffers, and support Qwen4 hidden_size=2048."""
    import hyperflare_recipes.recipes.deepseek41.steering as ds_steering_mod
    import hyperflare_recipes.recipes.qwen38.steering as qw_steering_mod

    ds_path = _write_deepseek_sidecar(tmp_path / "ds_req.safetensors")
    qw_path = _write_qwen_sidecar(tmp_path / "qw_req.safetensors")

    with pytest.raises(TypeError):
        DeepSeekSteeringSidecar.load(ds_path, torch.device("cpu"))
    with pytest.raises(TypeError):
        QwenSteeringSidecar.load(qw_path, torch.device("cpu"))

    def fail_alloc(*_args, **_kwargs):
        raise AssertionError("persistent_copy should not run when layer_count validation fails")

    monkeypatch.setattr(ds_steering_mod, "persistent_copy", fail_alloc)
    monkeypatch.setattr(qw_steering_mod, "persistent_copy", fail_alloc)

    with pytest.raises(ValueError, match="layer outside the DeepSeek V4.1 decoder"):
        DeepSeekSteeringSidecar.load(ds_path, torch.device("cpu"), hidden_size=DS_HIDDEN, layer_count=6)
    with pytest.raises(ValueError, match="layer outside the Qwen decoder"):
        QwenSteeringSidecar.load(qw_path, torch.device("cpu"), hidden_size=QW_HIDDEN, layer_count=3)

    monkeypatch.undo()
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY

    qw4_hidden = QWEN4_35B_GEOMETRY.hidden_size
    assert qw4_hidden == 2048
    g = torch.Generator().manual_seed(77)
    b0 = torch.randn(qw4_hidden, generator=g, dtype=torch.float32)
    b0 = b0 / b0.norm()
    basis = torch.stack((b0, torch.zeros(qw4_hidden, dtype=torch.float32)), dim=0).to(torch.bfloat16)
    qw4_path = tmp_path / "qw4_sidecar.safetensors"
    save_file(
        {
            "layers.5.strength": torch.tensor(0.8, dtype=torch.float32),
            "layers.5.basis": basis,
        },
        str(qw4_path),
    )
    sc_qw4 = QwenSteeringSidecar.load(qw4_path, torch.device("cpu"), hidden_size=qw4_hidden, layer_count=40)
    assert list(sc_qw4.layers) == [5]
    assert sc_qw4.layers[5].basis.shape == (QW_RANK, qw4_hidden)
