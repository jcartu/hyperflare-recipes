# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layer-1 CPU unit tests for signature-probed inline steering in PreparedDS41TrellisMXLayerMegakernel."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import ds41_trellismx_megakernel as tmx_mega
from hyperflare_recipes.recipes.deepseek41 import staged
from hyperflare_recipes.recipes.deepseek41.steering import LayerSteering


def _make_steering(*, hidden: int = 5120, alpha: float = 3.26, device: torch.device | None = None) -> LayerSteering:
    dev = torch.device("cpu") if device is None else device
    direction = torch.zeros((hidden,), dtype=torch.float32, device=dev)
    direction[0] = 1.0
    gain_delta = torch.zeros((hidden,), dtype=torch.float32, device=dev)
    gain_delta[0] = 0.5
    return LayerSteering(
        alpha_tensor=torch.tensor([alpha], dtype=torch.float32, device=dev),
        direction=direction,
        attention_gain_delta=gain_delta,
    )


def _make_fake_trellis_backend(*, launch_accepts_steer_enabled: bool = True):
    compile_pre_calls: list[dict[str, object]] = []
    launch_pre_calls: list[dict[str, object]] = []
    launch_post_calls: list[dict[str, object]] = []

    def compile_pre(
        *,
        mode: str = "full_tail",
        num_experts: int = 384,
        top_k: int = 6,
        hidden: int = 5120,
        intermediate: int = 1152,
        oa: int | None = None,
        max_rows: int = 96,
        ctas_per_sm: int = 2,
        sm_count: int | None = None,
        use_pdl: bool = True,
        score_func: str = "sqrtsoftplus",
        world_size: int = 1,
        p8_input_mode: str = "1plane",
        two_shot_w0_min: int = 1,
        inbox_max_rows: int | None = None,
        steer_enabled: bool = False,
        device=None,
    ):
        compile_pre_calls.append({"steer_enabled": steer_enabled, "max_rows": max_rows})
        return ("compiled_tmx_pre", max_rows, steer_enabled)

    if launch_accepts_steer_enabled:

        def launch_pre(
            *,
            o_attn=None,
            cos_sin=None,
            wo_a_vals=None,
            wo_a_scale_mma=None,
            wo_b_vals=None,
            wo_b_scale_mma=None,
            resid0=None,
            attn_post=None,
            attn_comb=None,
            attn_pre=None,
            fn=None,
            hc_scale=None,
            hc_base=None,
            ffn_norm=None,
            resid1=None,
            ffn_pre=None,
            ffn_post=None,
            ffn_comb=None,
            y_norm=None,
            y_norm_out=None,
            w_router=None,
            correction_bias=None,
            sh_gu_vals=None,
            sh_gu_scale_mma=None,
            sh_dn_vals=None,
            sh_dn_scale_mma=None,
            gate_up_suh=None,
            p8_packed_a=None,
            p8_scale_flat=None,
            topk_ids_out=None,
            topk_weights_out=None,
            shared_out=None,
            ws=None,
            vision_correction_bias=None,
            image_mask=None,
            num_valid_tokens=None,
            positions=None,
            mode="full_tail",
            num_experts=None,
            top_k=None,
            intermediate=None,
            oa=None,
            max_rows=None,
            o_stride=None,
            ctas_per_sm=2,
            sm_count=None,
            use_pdl=True,
            score_func="sqrtsoftplus",
            p8_input_mode="1plane",
            p8_rp2_stride=192,
            routed_scaling_factor=1.0,
            swiglu_limit=10.0,
            norm_eps=1e-6,
            hc_eps=1e-6,
            allreduce_peer_ptrs=None,
            rank=0,
            world_size=1,
            two_shot_w0_min=1,
            inbox_max_rows=None,
            steer_scale=None,
            steer_alpha=None,
            steer_dir=None,
            steer_gain_delta=None,
            steer_enabled=None,
            compiled=None,
        ):
            launch_pre_calls.append(
                {
                    "steer_scale": steer_scale,
                    "steer_alpha": steer_alpha,
                    "steer_dir": steer_dir,
                    "steer_gain_delta": steer_gain_delta,
                    "steer_enabled": steer_enabled,
                    "compiled": compiled,
                }
            )
            return topk_ids_out, topk_weights_out, shared_out

    else:

        def launch_pre(
            *,
            o_attn=None,
            cos_sin=None,
            wo_a_vals=None,
            wo_a_scale_mma=None,
            wo_b_vals=None,
            wo_b_scale_mma=None,
            resid0=None,
            attn_post=None,
            attn_comb=None,
            attn_pre=None,
            fn=None,
            hc_scale=None,
            hc_base=None,
            ffn_norm=None,
            resid1=None,
            ffn_pre=None,
            ffn_post=None,
            ffn_comb=None,
            y_norm=None,
            y_norm_out=None,
            w_router=None,
            correction_bias=None,
            sh_gu_vals=None,
            sh_gu_scale_mma=None,
            sh_dn_vals=None,
            sh_dn_scale_mma=None,
            gate_up_suh=None,
            p8_packed_a=None,
            p8_scale_flat=None,
            topk_ids_out=None,
            topk_weights_out=None,
            shared_out=None,
            ws=None,
            vision_correction_bias=None,
            image_mask=None,
            num_valid_tokens=None,
            positions=None,
            mode="full_tail",
            num_experts=None,
            top_k=None,
            intermediate=None,
            oa=None,
            max_rows=None,
            o_stride=None,
            ctas_per_sm=2,
            sm_count=None,
            use_pdl=True,
            score_func="sqrtsoftplus",
            p8_input_mode="1plane",
            p8_rp2_stride=192,
            routed_scaling_factor=1.0,
            swiglu_limit=10.0,
            norm_eps=1e-6,
            hc_eps=1e-6,
            allreduce_peer_ptrs=None,
            rank=0,
            world_size=1,
            two_shot_w0_min=1,
            inbox_max_rows=None,
            steer_scale=None,
            steer_alpha=None,
            steer_dir=None,
            steer_gain_delta=None,
            compiled=None,
        ):
            launch_pre_calls.append(
                {
                    "steer_scale": steer_scale,
                    "steer_alpha": steer_alpha,
                    "steer_dir": steer_dir,
                    "steer_gain_delta": steer_gain_delta,
                    "compiled": compiled,
                }
            )
            return topk_ids_out, topk_weights_out, shared_out

    def launch_post(**kwargs):
        launch_post_calls.append(kwargs)
        return kwargs["combined_out"]

    return compile_pre, launch_pre, launch_post, compile_pre_calls, launch_pre_calls, launch_post_calls


def _make_stub_trellis_owner(*, steering=None, hidden: int = 5120, tokens: int = 4):
    owner = object.__new__(tmx_mega.PreparedDS41TrellisMXLayerMegakernel)
    owner.device = torch.device("cpu")
    owner.tokens = tokens
    owner.hidden = hidden
    owner.max_rows = 8
    owner.rank = 0
    owner.world_size = 2
    owner.norm_eps = 1e-6
    owner.hc_eps = 1e-6
    owner.score_func = "sqrtsoftplus"
    owner.routed_scaling_factor = 1.0
    owner.swiglu_limit = 10.0
    owner.has_image_mask = False
    owner.has_valid_tokens = False
    owner.use_pdl = True
    owner.experts = 384
    owner.top_k = 6
    owner.intermediate = 1152
    owner.oa = 4096
    owner.csf_inline = False
    owner.sh_dn_k_stride = 1152
    owner.fuse_post_mhc = False
    owner.allreduce_peer_ptrs = None
    owner.cps = 2

    owner.wo_a_vals = torch.zeros((8,), dtype=torch.uint8)
    owner.wo_a_scale_mma = torch.zeros((8,), dtype=torch.uint8)
    owner.wo_b_vals = torch.zeros((8,), dtype=torch.uint8)
    owner.wo_b_scale_mma = torch.zeros((8,), dtype=torch.uint8)
    owner.fn = torch.zeros((8,), dtype=torch.float32)
    owner.hc_scale = torch.zeros((8,), dtype=torch.float32)
    owner.hc_base = torch.zeros((8,), dtype=torch.float32)
    owner.ffn_norm = torch.ones((hidden,), dtype=torch.bfloat16)
    owner.w_router = torch.zeros((384, hidden), dtype=torch.bfloat16)
    owner.correction_bias = torch.zeros((384,), dtype=torch.float32)
    owner.vision_correction_bias = None
    owner.sh_gu_vals = torch.zeros((8,), dtype=torch.uint8)
    owner.sh_gu_scale_mma = torch.zeros((8,), dtype=torch.uint8)
    owner.sh_dn_vals = torch.zeros((8,), dtype=torch.uint8)
    owner.sh_dn_scale_mma = torch.zeros((8,), dtype=torch.uint8)
    owner.workspace = torch.zeros((128,), dtype=torch.uint8)

    class _FakeP8Runtime:
        def scratch_views(self, m: int, scratch: torch.Tensor, config=None):
            return {
                "gate_up_suh": torch.zeros((hidden,), dtype=torch.float16),
                "packed_a": torch.zeros((m, hidden), dtype=torch.uint8),
                "scale_flat": torch.zeros((m, hidden // 32), dtype=torch.uint8),
                "down_svh": torch.zeros((hidden,), dtype=torch.float16),
                "p8_input_mode": "1plane",
                "rp2_stride": 192,
                "fp16_route_output": False,
                "supports_prepacked_input": True,
            }

        def run_routed_fc1_fc2(self, topk_w, topk_ids, *, scratch, x, config, reserve_sms, prepacked_input):
            return torch.zeros((topk_ids.shape[0], 6, hidden), dtype=torch.float32), False

    owner._p8_runtime = _FakeP8Runtime()
    owner._p8_config = None
    owner._p8_reserve_sms = 0
    owner.p8_scratch_nbytes = 128
    owner._p8_input_mode = "1plane"
    owner._p8_rp2_stride = 192
    owner._p8_fp16_route_output = False
    owner._p8_supports_prepacked = True
    owner._compiled_pre = None
    owner._compiled_post = None
    owner._compiled_fuse_post_mhc = False
    owner._compiled_steer_enabled = False

    owner.steer_enabled = steering is not None
    if owner.steer_enabled:
        owner.steer_alpha = steering.alpha_tensor
        owner.steer_dir = steering.direction
        owner.steer_gain_delta = steering.attention_gain_delta
    else:
        owner.steer_alpha = None
        owner.steer_dir = None
        owner.steer_gain_delta = None

    owner.handle = next(tmx_mega._HANDLES)
    tmx_mega._OWNERS[owner.handle] = owner
    return owner


def test_trellismx_steering_capability_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Signature probe returns True on explicit steer_* signatures and False on legacy or **kwargs wrappers."""
    monkeypatch.setattr(tmx_mega, "_HAS_TRELLISMX_PERSISTENT_LAYER", True)

    # Explicit inline-steering contract -> True
    monkeypatch.setattr(
        tmx_mega,
        "compile_trellismx_pre_ffn",
        lambda *, mode="full_tail", steer_enabled=False: None,
    )
    monkeypatch.setattr(
        tmx_mega,
        "launch_trellismx_pre_ffn",
        lambda *, mode="full_tail", steer_scale=None, steer_alpha=None, steer_dir=None, steer_gain_delta=None: None,
    )
    assert tmx_mega.trellismx_layer_megakernel_supports_steering() is True

    # Legacy functions without steer_* -> False
    monkeypatch.setattr(tmx_mega, "compile_trellismx_pre_ffn", lambda *, mode="full_tail": None)
    monkeypatch.setattr(tmx_mega, "launch_trellismx_pre_ffn", lambda *, mode="full_tail": None)
    assert tmx_mega.trellismx_layer_megakernel_supports_steering() is False

    # **kwargs wrappers must NOT falsely advertise steering support
    monkeypatch.setattr(tmx_mega, "compile_trellismx_pre_ffn", lambda **kwargs: None)
    monkeypatch.setattr(tmx_mega, "launch_trellismx_pre_ffn", lambda **kwargs: None)
    assert tmx_mega.trellismx_layer_megakernel_supports_steering() is False


def test_trellismx_fits_rejects_legacy_backend_and_rank_gt1(monkeypatch: pytest.MonkeyPatch) -> None:
    """fits() fails closed when backend lacks steering or when steering tensors are rank > 1."""
    source = torch.zeros((4, 5120), dtype=torch.bfloat16)
    good_steer = _make_steering(hidden=5120, alpha=2.5)
    weights = SimpleNamespace(experts=SimpleNamespace())

    with monkeypatch.context() as mp:
        mp.setattr(tmx_mega, "trellismx_layer_megakernel_supports_steering", lambda: False)
        assert (
            tmx_mega.PreparedDS41TrellisMXLayerMegakernel.fits(
                source,
                weights,
                top_k=6,
                score_func="sqrtsoftplus",
                renormalize=True,
                swiglu_limit=7.0,
                world_size=2,
                allreduce_peer_ptrs=object(),
                steering=good_steer,
            )
            is False
        )

    # Rank > 1 direction rejected fail-closed in _validate_steering_tensors
    rank2_steer = SimpleNamespace(
        alpha_tensor=torch.tensor([2.5], dtype=torch.float32),
        direction=torch.zeros((2, 5120), dtype=torch.float32),
        attention_gain_delta=torch.zeros((5120,), dtype=torch.float32),
    )
    ok, reason = tmx_mega._validate_steering_tensors(
        rank2_steer, hidden=5120, device=torch.device("cpu"), require_gain_delta=True
    )
    assert ok is False and "direction" in reason


@pytest.mark.parametrize("launch_accepts_steer_enabled", [False, True])
def test_trellismx_custom_op_dispatch_compile_launch_and_staged_sig(
    monkeypatch: pytest.MonkeyPatch,
    launch_accepts_steer_enabled: bool,
) -> None:
    """Verify compile/launch steering kwargs across all 3 custom ops, [M,1] canonicalization, and staged sig."""
    c_pre, l_pre, l_post, c_calls, l_calls, _ = _make_fake_trellis_backend(
        launch_accepts_steer_enabled=launch_accepts_steer_enabled
    )
    monkeypatch.setattr(tmx_mega, "_HAS_TRELLISMX_PERSISTENT_LAYER", True)
    monkeypatch.setattr(tmx_mega, "compile_trellismx_pre_ffn", c_pre)
    monkeypatch.setattr(tmx_mega, "launch_trellismx_pre_ffn", l_pre)
    monkeypatch.setattr(tmx_mega, "launch_trellismx_post_ffn", l_post)

    tokens, hidden = 4, 5120
    steering = _make_steering(hidden=hidden, alpha=3.26)
    o_attn = torch.zeros((tokens, 4096), dtype=torch.bfloat16)
    angles = torch.zeros((tokens, 64), dtype=torch.float32)
    resid = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    post = torch.zeros((tokens, 4), dtype=torch.float32)
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32)
    attn_mix = torch.zeros((tokens, 4), dtype=torch.float32)
    next_norm = torch.ones((hidden,), dtype=torch.bfloat16)
    scale_buf = torch.tensor([[0.0, 9.0], [0.7, 9.0], [1.0, 9.0], [0.0, 9.0]], dtype=torch.float32)
    scale_2d = scale_buf[:, :1]
    assert not scale_2d.is_contiguous()
    qkv_bases = (
        torch.zeros((tokens, hidden), dtype=torch.uint8),
        torch.zeros((tokens, hidden // 32), dtype=torch.uint8),
        torch.zeros((tokens, hidden // 32), dtype=torch.uint8),
    )

    unsteered = _make_stub_trellis_owner(steering=None, hidden=hidden, tokens=tokens)
    steered = _make_stub_trellis_owner(steering=steering, hidden=hidden, tokens=tokens)

    # staged.py signature MUST distinguish steered vs unsteered TrellisMX layers
    sig_u = staged._cute_megakernel_sig(SimpleNamespace(cute_megakernel=unsteered))
    sig_s = staged._cute_megakernel_sig(SimpleNamespace(cute_megakernel=steered))
    assert sig_u != sig_s

    # Compile passes steer_enabled=False (omitted) vs steer_enabled=True
    assert unsteered._compile_pre() == ("compiled_tmx_pre", 8, False)
    assert steered._compile_pre() == ("compiled_tmx_pre", 8, True)
    assert [c["steer_enabled"] for c in c_calls] == [False, True]

    # Unsteered rejects non-None token_scale; steered rejects None token_scale
    with pytest.raises(ValueError, match="does not support non-None token_scale"):
        unsteered.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, token_scale=scale_2d)
    with pytest.raises(ValueError, match="requires non-None token_scale"):
        steered.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, token_scale=None)

    # All 3 custom ops execute cleanly with canonicalized contiguous FP32[M] steer_scale
    steered.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, token_scale=scale_2d)
    steered.run_post_norm(o_attn, resid, post, comb, attn_mix, None, next_norm, angles=angles, token_scale=scale_2d)
    steered.run_post_norm(
        o_attn,
        resid,
        post,
        comb,
        attn_mix,
        None,
        next_norm,
        angles=angles,
        out_qkv_bases=qkv_bases,
        token_scale=scale_2d,
    )
    assert len(l_calls) == 3
    for call in l_calls:
        sc = call["steer_scale"]
        assert isinstance(sc, torch.Tensor) and sc.is_contiguous() and tuple(sc.shape) == (tokens,)
        assert torch.equal(sc, torch.tensor([0.0, 0.7, 1.0, 0.0], dtype=torch.float32))
        assert call["steer_alpha"] is steering.alpha_tensor
        assert call["steer_dir"] is steering.direction
        assert call["steer_gain_delta"] is steering.attention_gain_delta
        if launch_accepts_steer_enabled:
            assert call["steer_enabled"] is True
        else:
            assert "steer_enabled" not in call


def test_trellismx_fake_tensor_tracing_and_alpha_rebind(monkeypatch: pytest.MonkeyPatch) -> None:
    """FakeTensorMode traces all 3 TrellisMX steered ops and passes distinct layer alpha tensors."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    c_pre, l_pre, l_post, _, l_calls, _ = _make_fake_trellis_backend()
    monkeypatch.setattr(tmx_mega, "_HAS_TRELLISMX_PERSISTENT_LAYER", True)
    monkeypatch.setattr(tmx_mega, "compile_trellismx_pre_ffn", c_pre)
    monkeypatch.setattr(tmx_mega, "launch_trellismx_pre_ffn", l_pre)
    monkeypatch.setattr(tmx_mega, "launch_trellismx_post_ffn", l_post)

    tokens, hidden = 4, 5120
    s_l4 = _make_steering(hidden=hidden, alpha=3.26)
    s_l5 = _make_steering(hidden=hidden, alpha=1.75)
    o_l4 = _make_stub_trellis_owner(steering=s_l4, hidden=hidden, tokens=tokens)
    o_l5 = _make_stub_trellis_owner(steering=s_l5, hidden=hidden, tokens=tokens)

    o_attn = torch.zeros((tokens, 4096), dtype=torch.bfloat16)
    angles = torch.zeros((tokens, 64), dtype=torch.float32)
    resid = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    post = torch.zeros((tokens, 4), dtype=torch.float32)
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32)
    attn_mix = torch.zeros((tokens, 4), dtype=torch.float32)
    next_norm = torch.ones((hidden,), dtype=torch.bfloat16)
    scale = torch.tensor([[0.0], [0.7], [1.0], [0.0]], dtype=torch.float32)
    qkv_bases = (
        torch.zeros((tokens, hidden), dtype=torch.uint8),
        torch.zeros((tokens, hidden // 32), dtype=torch.uint8),
        torch.zeros((tokens, hidden // 32), dtype=torch.uint8),
    )

    with FakeTensorMode(allow_non_fake_inputs=True):
        out, _, _ = o_l4.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, token_scale=scale)
        assert tuple(out.shape) == (tokens, hidden)
        (nr1, nn1, pq1), _ = o_l4.run_post_norm(
            o_attn, resid, post, comb, attn_mix, None, next_norm, angles=angles, token_scale=scale
        )
        assert tuple(nr1.shape) == (tokens, 4, hidden) and tuple(nn1.shape) == (tokens, hidden) and pq1 is None
        (nr2, nn2, pq2), _ = o_l5.run_post_norm(
            o_attn,
            resid,
            post,
            comb,
            attn_mix,
            None,
            next_norm,
            angles=angles,
            out_qkv_bases=qkv_bases,
            token_scale=scale,
        )
        assert tuple(nr2.shape) == (tokens, 4, hidden) and tuple(nn2.shape) == (tokens, hidden) and pq2 is not None

    # Concrete execution verifies distinct layer alpha tensors are forwarded
    o_l4.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, token_scale=scale)
    o_l5.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, token_scale=scale)
    assert len(l_calls) == 2
    assert float(l_calls[0]["steer_alpha"].item()) == pytest.approx(3.26)
    assert float(l_calls[1]["steer_alpha"].item()) == pytest.approx(1.75)


def test_trellismx_workspace_kwarg_and_full_layer_signature_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_post_norm / run_full_layer accept workspace= matching PreparedDS41FullLayerMegakernel."""
    import inspect
    from hyperflare_recipes.components.ds41_mxfp4_megakernel import PreparedDS41FullLayerMegakernel

    for method_name in ("run_post_norm", "run_full_layer"):
        tmx_params = inspect.signature(getattr(tmx_mega.PreparedDS41TrellisMXLayerMegakernel, method_name)).parameters
        full_params = inspect.signature(getattr(PreparedDS41FullLayerMegakernel, method_name)).parameters
        assert "workspace" in tmx_params and "workspace" in full_params
        assert "token_scale" in tmx_params and "token_scale" in full_params
        assert tmx_params["workspace"].default is None

    seen_ws: list[torch.Tensor] = []

    def _c_pre(**kw):
        return object()

    def _l_pre(**kw):
        seen_ws.append(kw["ws"])

    def _l_post(**kw):
        pass

    monkeypatch.setattr(tmx_mega, "_HAS_TRELLISMX_PERSISTENT_LAYER", True)
    monkeypatch.setattr(tmx_mega, "compile_trellismx_pre_ffn", _c_pre)
    monkeypatch.setattr(tmx_mega, "launch_trellismx_pre_ffn", _l_pre)
    monkeypatch.setattr(tmx_mega, "launch_trellismx_post_ffn", _l_post)

    tokens, hidden = 4, 5120
    owner = _make_stub_trellis_owner(steering=None, hidden=hidden, tokens=tokens)
    custom_ws = torch.ones((256,), dtype=torch.uint8)
    o_attn = torch.zeros((tokens, 4096), dtype=torch.bfloat16)
    angles = torch.zeros((tokens, 64), dtype=torch.float32)
    resid = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    post = torch.zeros((tokens, 4), dtype=torch.float32)
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32)
    attn_mix = torch.zeros((tokens, 4), dtype=torch.float32)
    next_norm = torch.ones((hidden,), dtype=torch.bfloat16)
    qkv_bases = (
        torch.zeros((tokens, hidden), dtype=torch.uint8),
        torch.zeros((tokens, hidden // 32), dtype=torch.uint8),
        torch.zeros((tokens, hidden // 32), dtype=torch.uint8),
    )

    owner.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, workspace=None)
    owner.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, workspace=custom_ws)
    owner.run_post_norm(o_attn, resid, post, comb, attn_mix, None, next_norm, angles=angles, workspace=None)
    owner.run_post_norm(
        o_attn, resid, post, comb, attn_mix, None, next_norm, angles=angles, out_qkv_bases=qkv_bases, workspace=custom_ws
    )
    assert len(seen_ws) == 4
    assert seen_ws[0] is owner.workspace
    assert seen_ws[1] is custom_ws
    assert seen_ws[2] is owner.workspace
    assert seen_ws[3] is custom_ws

