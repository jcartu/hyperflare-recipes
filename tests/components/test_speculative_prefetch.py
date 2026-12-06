# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and numerical tests for speculative hidden-state MoE offload prefetch."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components import tiered_moe_offload
from hyperflare_recipes.components.speculative_prefetch import (
    AcceptanceRateGate,
    HiddenStateTap,
    SpeculativePrefetchConfig,
    SpeculativePrefetchHook,
)
from hyperflare_recipes.components.tiered_moe_offload import TieredMoeRuntime


def test_config_rejects_invalid_bounds():
    with pytest.raises(ValueError, match="max_tokens"):
        SpeculativePrefetchConfig(max_tokens=9)
    with pytest.raises(ValueError, match="min_acceptance_rate"):
        SpeculativePrefetchConfig(min_acceptance_rate=1.5)
    with pytest.raises(ValueError, match="ema_alpha"):
        SpeculativePrefetchConfig(ema_alpha=0.0)
    with pytest.raises(ValueError, match="initial_acceptance_rate"):
        SpeculativePrefetchConfig(initial_acceptance_rate=-0.1)
    with pytest.raises(ValueError, match="survival_threshold"):
        SpeculativePrefetchConfig(survival_threshold=1.1)
    with pytest.raises(ValueError, match="confidence_power"):
        SpeculativePrefetchConfig(confidence_power=0.0)
    with pytest.raises(ValueError, match="hidden_blend_alpha"):
        SpeculativePrefetchConfig(hidden_blend_alpha=-0.1)
    with pytest.raises(ValueError, match="num_streams"):
        SpeculativePrefetchConfig(num_streams=0)
    with pytest.raises(ValueError, match="eps"):
        SpeculativePrefetchConfig(eps=0.0)
    with pytest.raises(ValueError, match="finite"):
        SpeculativePrefetchConfig(min_acceptance_rate=float("nan"))


def test_acceptance_gate_suppresses_drafts_on_low_acceptance_and_recovers():
    cfg = SpeculativePrefetchConfig(
        min_acceptance_rate=0.30,
        ema_alpha=0.50,
        initial_acceptance_rate=1.0,
        survival_threshold=0.20,
    )
    gate = AcceptanceRateGate(cfg, device="cpu")
    active = torch.tensor([True, True])
    conf = torch.full((2, 5), 0.9, dtype=torch.float32)

    assert bool(gate.is_open().item())
    w_open = gate.position_survival_weights(active=active, draft_width=6, draft_confidence=conf)
    assert torch.allclose(w_open[:, 0], torch.ones(2))
    assert (w_open[:, 1:] > 0.5).all()

    # Two zero-acceptance rounds: EMA 1.0 -> 0.5 -> 0.25 (< 0.30) closes gate in-place.
    ema_ptr = gate.ema_acceptance.data_ptr()
    gate.update(torch.tensor([1, 1]), active, draft_width=6)
    assert gate.ema_acceptance.data_ptr() == ema_ptr
    assert pytest.approx(gate.ema_acceptance.item(), rel=1e-6) == 0.5
    assert bool(gate.is_open().item())

    gate.update(torch.tensor([1, 1]), active, draft_width=6)
    assert gate.ema_acceptance.data_ptr() == ema_ptr
    assert pytest.approx(gate.ema_acceptance.item(), rel=1e-6) == 0.25
    assert not bool(gate.is_open().item())

    w_closed = gate.position_survival_weights(active=active, draft_width=6, draft_confidence=conf)
    assert torch.allclose(w_closed[:, 0], torch.ones(2))
    assert torch.all(w_closed[:, 1:] == 0.0)

    # All-inactive round leaves EMA unchanged without NaNs.
    gate.update(torch.tensor([6, 6]), torch.tensor([False, False]), draft_width=6)
    assert pytest.approx(gate.ema_acceptance.item(), rel=1e-6) == 0.25

    # Full-acceptance round re-opens gate (EMA 0.25 -> 0.625 >= 0.30).
    gate.update(torch.tensor([6, 6]), active, draft_width=6)
    assert pytest.approx(gate.ema_acceptance.item(), rel=1e-6) == 0.625
    assert bool(gate.is_open().item())


def test_survival_threshold_zero_never_leaks_closed_gate_or_inactive_drafts():
    cfg = SpeculativePrefetchConfig(
        min_acceptance_rate=0.50,
        initial_acceptance_rate=0.10,  # Gate starts closed.
        survival_threshold=0.0,
    )
    gate = AcceptanceRateGate(cfg, device="cpu")
    active = torch.tensor([True, False])
    conf = torch.full((2, 3), 0.99, dtype=torch.float32)
    feats = torch.ones((2, 4, 16), dtype=torch.bfloat16)

    weights = gate.position_survival_weights(active=active, draft_width=4, draft_confidence=conf)
    packed_feat, packed_w, num_valid = gate.pack_surviving_rows(feats, weights)
    # Only row 0 slot-0 is eligible; closed-gate drafts and inactive row 1 must not leak.
    assert num_valid.item() == 1
    assert packed_w[0].item() == 1.0
    assert torch.all(packed_w[1:] == 0.0)
    assert torch.all(packed_feat[1:] == 0)

    # All-inactive batch produces num_valid == 0 even at survival_threshold == 0.0.
    all_inactive = torch.tensor([False, False])
    w_zero = gate.position_survival_weights(active=all_inactive, draft_width=4, draft_confidence=conf)
    _, _, num_valid_zero = gate.pack_surviving_rows(feats, w_zero)
    assert num_valid_zero.item() == 0


def test_pack_surviving_rows_prioritizes_slot0_and_supports_confidence_power():
    cfg = SpeculativePrefetchConfig(max_tokens=8, survival_threshold=0.25, confidence_power=2.0)
    gate = AcceptanceRateGate(cfg, device="cpu")
    active = torch.tensor([True, True, False])
    conf = torch.tensor(
        [
            [0.95, 0.90, 0.85],  # squared cumprod: 0.9025, 0.7310, 0.5282 (all >= 0.25)
            [0.80, 0.60, 0.50],  # squared cumprod: 0.64, 0.2304 (< 0.25), 0.0576
            [0.99, 0.99, 0.99],  # inactive
        ],
        dtype=torch.float32,
    )
    feats = torch.arange(3 * 4 * 16, dtype=torch.bfloat16).reshape(3, 4, 16)
    weights = gate.position_survival_weights(active=active, draft_width=4, draft_confidence=conf)
    packed_feat, packed_w, num_valid = gate.pack_surviving_rows(feats, weights)

    assert packed_feat.shape == (8, 16) and packed_feat.dtype == torch.bfloat16
    assert num_valid.shape == (1,) and num_valid.dtype == torch.int32
    # 2 active slot-0 + 3 drafts from row 0 + 1 draft from row 1 = 6 valid rows.
    assert num_valid.item() == 6
    assert torch.equal(packed_feat[0], feats[0, 0])
    assert torch.equal(packed_feat[1], feats[1, 0])
    assert packed_w[0].item() == 1.0 and packed_w[1].item() == 1.0
    assert packed_w[2:6].tolist() == sorted(packed_w[2:6].tolist(), reverse=True)
    assert torch.all(packed_w[6:] == 0.0)
    assert torch.all(packed_feat[6:] == 0)


def test_hidden_state_tap_explicit_streams_and_rms_matching():
    tap = HiddenStateTap(SpeculativePrefetchConfig(hidden_blend_alpha=0.5, num_streams=4))
    gen = torch.Generator().manual_seed(42)
    emb = torch.randn((2, 64), generator=gen, dtype=torch.bfloat16) * 0.5
    hc_flat = torch.randn((2, 4 * 64), generator=gen, dtype=torch.bfloat16) * 5.0
    hc_3d = hc_flat.view(2, 4, 64)

    blended_flat = tap.blend_with_embedding(emb, hc_flat)
    blended_3d = tap.blend_with_embedding(emb, hc_3d)
    assert blended_flat.shape == (2, 64) and blended_flat.dtype == torch.bfloat16
    assert torch.equal(blended_flat, blended_3d)

    # Multi-step [B, W, S, H] collapses cleanly across the S axis to [B, W, H].
    hc_4d = torch.randn((2, 3, 4, 64), generator=gen, dtype=torch.bfloat16)
    collapsed_4d = HiddenStateTap.collapse_hidden(hc_4d, 64, num_streams=4)
    assert collapsed_4d.shape == (2, 3, 64)
    assert torch.allclose(collapsed_4d.float(), hc_4d.float().mean(dim=-2), atol=1e-2)

    # With num_streams=1, [B, W, H] is never silently averaged across W.
    seq_3d = torch.randn((2, 3, 64), generator=gen, dtype=torch.bfloat16)
    assert torch.equal(HiddenStateTap.collapse_hidden(seq_3d, 64, num_streams=1), seq_3d)
    with pytest.raises(ValueError, match="incompatible"):
        HiddenStateTap.collapse_hidden(hc_flat, 64, num_streams=2)

    # Pure embedding (alpha=0) is exact identity; pure tapped (alpha=1) matches embedding RMS.
    assert torch.equal(tap.blend_with_embedding(emb, hc_flat, alpha=0.0), emb)
    pure_tap = tap.blend_with_embedding(emb, hc_flat, alpha=1.0)
    emb_rms = emb.float().square().mean(dim=-1).sqrt()
    tap_rms = pure_tap.float().square().mean(dim=-1).sqrt()
    assert torch.allclose(tap_rms, emb_rms, rtol=5e-2, atol=1e-2)

    # Zero-norm tapped row falls back to embedding cleanly without NaN or Inf.
    fallback = tap.blend_with_embedding(emb, torch.zeros_like(hc_flat), alpha=0.5)
    assert torch.isfinite(fallback).all() and torch.equal(fallback, emb)


def test_dispatch_against_real_tiered_moe_runtime_embed_prefetch_abi(monkeypatch):
    """Verify SpeculativePrefetchHook composes with the real TieredMoeRuntime.embed_prefetch."""
    sig = inspect.signature(TieredMoeRuntime.embed_prefetch)
    assert list(sig.parameters) == ["self", "embedding", "num_valid_tokens", "spec_width"]

    captured: list[tuple[tuple[int, ...], int, int, int]] = []

    def _fake_op_embed_prefetch(
        dir_meta, state_reads, feat_scratch, pred_reads,
        embedding, num_valid_tokens,
        fc1_w, fc1_b, fc2_w, fc2_b,
        router_w, router_b,
        el, m_dma_el, m_nvme_el, width, router_score_code,
        max_bg_inflight, gamma_e, cal_a, cal_b, use_cal, top_k_m, cache_dir,
    ):
        assert embedding.dtype == torch.bfloat16
        assert num_valid_tokens.dtype == torch.int32 and num_valid_tokens.shape == (1,)
        captured.append((tuple(embedding.shape), int(num_valid_tokens.item()), el, width))

    monkeypatch.setattr(tiered_moe_offload, "_op_embed_prefetch", _fake_op_embed_prefetch)

    rt = object.__new__(TieredMoeRuntime)
    rt.device = torch.device("cpu")
    rt.config = SimpleNamespace(
        predictor_mode="learned",
        num_experts=64,
        top_k=8,
        router_score_code=0,
        max_bg_inflight=4,
    )
    rt.k_dma = 4
    rt.k_nvme = 4
    rt.dir_meta = torch.zeros(1)
    rt._state_reads = ()
    rt.feat_scratch = torch.zeros(1)
    rt._pred_reads = ()
    rt.cache_dir = ""
    dummy = torch.zeros((8, 64), dtype=torch.bfloat16)
    rt.embed_pred_weights = {layer: (dummy, dummy, dummy, dummy) for layer in range(4)}
    rt.embed_pred_meta = {}
    rt.router_weights = {layer: dummy for layer in range(4)}
    rt.router_biases = {layer: None for layer in range(4)}

    cfg = SpeculativePrefetchConfig(
        min_acceptance_rate=0.30,
        ema_alpha=0.50,
        survival_threshold=0.20,
        hidden_blend_alpha=0.5,
        num_streams=4,
    )
    hook = SpeculativePrefetchHook(rt, config=cfg, device="cpu")
    gen = torch.Generator().manual_seed(11)
    pos0_emb = torch.randn((2, 64), generator=gen, dtype=torch.bfloat16)
    draft_embs = torch.randn((2, 3, 64), generator=gen, dtype=torch.bfloat16)
    active = torch.tensor([True, True])

    # Round 1 (B=2, W=4, warm start): all 8 tokens valid across real Layers 0..3.
    for step in range(3):
        hook.on_draft_step(
            step,
            draft_hidden=torch.randn((2, 4 * 64), generator=gen, dtype=torch.bfloat16),
            draft_confidence=torch.tensor([0.95, 0.90], dtype=torch.float32),
        )
    assert hook.dispatch_prefetch(
        position0_embedding=pos0_emb,
        active=active,
        draft_width=4,
        draft_embeddings=draft_embs,
    )
    assert captured == [((8, 64), 8, layer, 8) for layer in range(4)]

    # dispatch_prefetch must clear step state so stale steps do not leak into next round.
    assert not hook._draft_hiddens and not hook._draft_confidences

    # Two rejected rounds close the gate -> only 2 active slot-0 tokens dispatched.
    captured.clear()
    hook.on_verification_commit(torch.tensor([1, 1]), active, draft_width=4)
    hook.on_verification_commit(torch.tensor([1, 1]), active, draft_width=4)
    for step in range(3):
        hook.on_draft_step(
            step,
            draft_hidden=torch.randn((2, 4 * 64), generator=gen, dtype=torch.bfloat16),
            draft_confidence=torch.tensor([0.95, 0.95], dtype=torch.float32),
        )
    assert hook.dispatch_prefetch(
        position0_embedding=pos0_emb,
        active=active,
        draft_width=4,
        draft_embeddings=draft_embs,
    )
    assert captured == [((8, 64), 2, layer, 8) for layer in range(4)]


def test_hook_edge_cases_partial_steps_width1_large_batch_and_errors():
    class _RecRT:
        device = torch.device("cpu")

        def __init__(self):
            self.calls: list[tuple[tuple[int, ...], int, int | None]] = []

        def embed_prefetch(self, embedding, num_valid_tokens, *, spec_width=None):
            assert num_valid_tokens.dtype == torch.int32
            self.calls.append((tuple(embedding.shape), int(num_valid_tokens.item()), spec_width))

    rt = _RecRT()
    hook = SpeculativePrefetchHook(rt, device="cpu")
    pos0_emb = torch.randn((1, 32), dtype=torch.bfloat16)
    active = torch.tensor([True])

    # Default hidden_blend_alpha=0.0 leaves tapped-only steps absent (no distribution shift).
    for step in range(2):
        hook.on_draft_step(step, draft_hidden=torch.randn((1, 32), dtype=torch.bfloat16) * 8.0)
    assert hook.dispatch_prefetch(position0_embedding=pos0_emb, active=active, draft_width=6)
    assert rt.calls[-1] == ((8, 32), 1, 6)

    # With hidden_blend_alpha > 0, tapped-only steps RMS-match to pos0 and mask missing steps.
    opt_cfg = SpeculativePrefetchConfig(hidden_blend_alpha=0.5)
    opt_hook = SpeculativePrefetchHook(rt, config=opt_cfg, device="cpu")
    for step in range(2):
        opt_hook.on_draft_step(step, draft_hidden=torch.randn((1, 32), dtype=torch.bfloat16) * 8.0)
    assert opt_hook.dispatch_prefetch(position0_embedding=pos0_emb, active=active, draft_width=6)
    assert rt.calls[-1] == ((8, 32), 3, 6)

    # Non-speculative draft_width == 1 dispatches slot-0 cleanly.
    assert hook.dispatch_prefetch(position0_embedding=pos0_emb, active=active, draft_width=1)
    assert rt.calls[-1] == ((8, 32), 1, 1)

    # B > max_tokens returns False without dispatching so callers do not drop slot-0 rows.
    prev_calls = len(rt.calls)
    big_emb = torch.randn((12, 32), dtype=torch.bfloat16)
    big_active = torch.ones((12,), dtype=torch.bool)
    assert not hook.dispatch_prefetch(position0_embedding=big_emb, active=big_active, draft_width=2)
    assert len(rt.calls) == prev_calls

    # [B, 1] step confidences are accepted; mismatched batch dim raises ValueError.
    pos0_b2 = torch.randn((2, 32), dtype=torch.bfloat16)
    draft_b2 = torch.randn((2, 1, 32), dtype=torch.bfloat16)
    active_b2 = torch.tensor([True, True])
    hook.on_draft_step(
        0,
        draft_hidden=torch.randn((2, 32), dtype=torch.bfloat16),
        draft_confidence=torch.tensor([[0.9], [0.8]], dtype=torch.float32),
    )
    assert hook.dispatch_prefetch(
        position0_embedding=pos0_b2, active=active_b2, draft_width=2, draft_embeddings=draft_b2,
    )
    assert rt.calls[-1] == ((8, 32), 4, 4)
    hook.on_draft_step(
        0,
        draft_hidden=torch.randn((2, 32), dtype=torch.bfloat16),
        draft_confidence=torch.tensor([[0.9]], dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="draft_confidence"):
        hook.dispatch_prefetch(
            position0_embedding=pos0_b2, active=active_b2, draft_width=2, draft_embeddings=draft_b2,
        )

    # Device checks: missing device, runtime.device mismatch, and gate tensor device mismatch.
    with pytest.raises(ValueError, match="device"):
        SpeculativePrefetchHook(None)
    with pytest.raises(ValueError, match="does not match runtime.device"):
        SpeculativePrefetchHook(rt, device="meta")
    with pytest.raises(ValueError, match="on device"):
        hook.gate.update(torch.tensor([2], device="meta"), active, draft_width=2)

    # Miswired runtime raises TypeError; runtime=None and enabled=False are clean no-ops.
    bad_hook = SpeculativePrefetchHook(SimpleNamespace(device="cpu"))
    with pytest.raises(TypeError, match="embed_prefetch"):
        bad_hook.dispatch_prefetch(position0_embedding=pos0_emb, active=active, draft_width=2)
    noop = SpeculativePrefetchHook(None, device="cpu")
    assert not noop.dispatch_prefetch(position0_embedding=pos0_emb, active=active, draft_width=2)
    disabled = SpeculativePrefetchHook(rt, config=SpeculativePrefetchConfig(enabled=False), device="cpu")
    assert not disabled.dispatch_prefetch(position0_embedding=pos0_emb, active=active, draft_width=2)


def test_extract_step_confidence_clamps_sentinels_and_rejects_empty_vocab():
    probs = torch.tensor([[[0.1, 0.7, 0.2]], [[0.6, 0.3, 0.1]]], dtype=torch.float32)
    # Includes sentinel -1 and out-of-range id 99 -> clamped to 0 and V-1.
    conf = SpeculativePrefetchHook.extract_step_confidence(probs, torch.tensor([-1, 99]))
    assert conf.shape == (2,) and conf.dtype == torch.float32
    assert torch.allclose(conf, torch.tensor([0.1, 0.1]))

    with pytest.raises(ValueError, match="vocabulary"):
        SpeculativePrefetchHook.extract_step_confidence(
            torch.empty((2, 0), dtype=torch.float32), torch.zeros((2,), dtype=torch.int64),
        )


def test_hook_hot_path_traces_cleanly_under_fake_tensor_mode():
    """Verify zero data-dependent .item() reads in gate, tap, and hook under FakeTensorMode."""
    with FakeTensorMode():
        cfg = SpeculativePrefetchConfig(hidden_blend_alpha=0.5, num_streams=4)
        recorded: list[tuple[tuple[int, ...], tuple[int, ...], torch.dtype]] = []

        class _FakeRT:
            device = torch.device("cpu")

            def embed_prefetch(self, embedding, num_valid_tokens, *, spec_width=None):
                recorded.append((tuple(embedding.shape), tuple(num_valid_tokens.shape), num_valid_tokens.dtype))

        hook = SpeculativePrefetchHook(_FakeRT(), config=cfg, device="cpu")
        active = torch.ones((2,), dtype=torch.bool)
        pos0_emb = torch.empty((2, 64), dtype=torch.bfloat16)
        draft_embs = torch.empty((2, 3, 64), dtype=torch.bfloat16)
        for step in range(3):
            hook.on_draft_step(
                step,
                draft_hidden=torch.empty((2, 4 * 64), dtype=torch.bfloat16),
                draft_confidence=torch.full((2,), 0.8, dtype=torch.float32),
            )
        assert hook.dispatch_prefetch(
            position0_embedding=pos0_emb,
            active=active,
            draft_width=4,
            draft_embeddings=draft_embs,
        )
        hook.on_verification_commit(torch.tensor([4, 3]), active, draft_width=4)
        assert recorded == [((8, 64), (1,), torch.int32)]
