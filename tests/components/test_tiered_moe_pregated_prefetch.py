# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU numerical, storage, wiring, and held-out recall checks for pre-gated expert scores."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.tiered_moe.packer import horizons_for_layer, quantize_rowwise_int8_packed
from hyperflare_recipes.components.tiered_moe.pregated_prefetch import PreGatedRoutingPredictor
from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime
from ignition.preparation.tensor_metadata import NumericStorage


def _model(experts=64, width=64, seed=17):
    gen = torch.Generator().manual_seed(seed)
    # Expert directions share a component across layers. Gains vary by channel.
    base = torch.randn(experts, width, generator=gen)
    routers = (base + 0.5 * torch.randn(6, experts, width, generator=gen)) / (1.25 * width) ** 0.5
    gains = (0.4 * torch.randn(6, width, generator=gen)).exp()
    return routers, gains


def _trace(routers, gains, n, seed):
    width = routers.shape[-1]
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(len(routers), n, width, generator=gen)
    for layer in range(1, len(routers)):
        hidden[layer].mul_(0.35).add_(hidden[layer - 1], alpha=(1 - 0.35**2) ** 0.5)
    normalized = F.rms_norm(hidden, (width,), eps=1e-6) * gains[:, None, :]
    logits = normalized @ routers.transpose(1, 2)
    values, ids = logits.topk(4)
    return hidden, ids.int(), values.softmax(-1)


def _predictor(routers, gains, **options):
    args = dict(top_k=4, top_m=8, k_dma=1, k_nvme=2, alpha=1.0)
    return PreGatedRoutingPredictor(routers, gains, **(args | options))


def _hits(scores, truth):
    # Recall denominator is the number of true routes, not the candidate budget.
    ranked = scores.topk(2 * truth.shape[1]).indices
    match = (ranked[:, :, None] == truth[:, None, :]).any(-1)
    return torch.stack((match[:, : truth.shape[1]].sum(), match.sum()))


@pytest.mark.parametrize("experts", [64, 128, 256])
def test_held_out_cross_layer_recall(experts):
    # Each column counts the same target routes for direct, RMS-only, prior and calibrated scores.
    hits = torch.zeros(3, 4, 2, dtype=torch.long)
    totals = [0, 0, 0]
    for seed in (17, 29):
        routers, gains = _model(experts, 64, seed)
        _, calibration, _ = _trace(routers, gains, 192, 1000 + seed)
        hidden, routes, weights = _trace(routers, gains, 64, 2000 + seed)
        for nvme, planes in ((2, (0, 1)), (3, (1,))):
            prior = _predictor(routers, gains, k_nvme=nvme)
            calibrated = _predictor(routers, gains, k_nvme=nvme, calibration_ids=calibration)
            work = prior.workspace(8)
            for layer in range(len(routers) - 1):
                for plane in planes:
                    distance = (1, nvme)[plane]
                    target = layer + distance
                    if target >= len(routers):
                        continue
                    truth = routes[target]
                    h = hidden[layer]
                    direct = h @ routers[target].T
                    rms = F.rms_norm(h, (64,), gains[target], 1e-6) @ routers[target].T
                    counts = hits[distance - 1]
                    totals[distance - 1] += truth.numel()
                    counts[0] += _hits(direct, truth)
                    counts[1] += _hits(rms, truth)
                    for column, predictor in enumerate((prior, calibrated), 2):
                        for start in range(0, len(h), 8):
                            rows = slice(start, start + 8)
                            scores = predictor(layer, h[rows], routes[layer, rows], weights[layer, rows], work)
                            counts[column] += _hits(scores[plane], truth[rows])

    for distance, (counts, total) in enumerate(zip(hits, totals, strict=True), 1):
        assert total == 2 * (6 - distance) * 64 * 4
        assert torch.all(counts[:, 0] <= counts[:, 1]) and torch.all(counts[:, 1] <= total)
        # A correlated residual should carry more information than uniform selection.
        assert torch.all(counts > total * torch.tensor([4, 8]) / experts)
        # Target RMSNorm gain folding and pre-gated scoring must beat raw direct pre-norm projection.
        assert torch.all(counts[1] > counts[0])
        assert torch.all(counts[2] > counts[0])
        assert torch.all(counts[3] > counts[0])
        fields = []
        for name, (small, large) in zip(("direct", "rms", "prior", "calibrated"), counts.tolist(), strict=True):
            fields.append(f"{name}={small}/{large} ({small / total:.4f}/{large / total:.4f})")
        print(f"E={experts} distance={distance} routes={total} hits@4/8", *fields)


@pytest.mark.parametrize("mode", ["softmax", "sigmoid", "sqrtsoftplus"])
def test_scores_match_dense_cosine_reference(mode):
    routers, gains = (t.bfloat16() for t in _model())
    bias = torch.linspace(-0.2, 0.2, 64).repeat(6, 1)
    predictor = _predictor(routers, gains, alpha=2.5, eps=0.01, router_biases=bias, router_score_mode=mode)
    assert predictor.transition_ids.shape == predictor.transition_probs.shape == (2, 6, 64, 8)
    assert predictor.projections.dtype == torch.int8
    assert predictor.projections.shape == (5, 64, 64 + 16)
    h = torch.stack((torch.zeros(64), torch.linspace(-0.5, 0.2, 64))).bfloat16()
    ids = torch.tensor([[5, 5, 12, 3], [2, -1, 64, 51]], dtype=torch.int32)
    weights = torch.tensor([[0.3, 0.1, 0.4, 0.2], [0.8, float("nan"), 2.0, 0.2]])
    scores = predictor(2, h, ids, weights, predictor.workspace(2))
    folded = [routers[i].float() * gains[i].float() for i in range(6)]
    for plane, target in enumerate((3, 4)):
        cosine = F.cosine_similarity(folded[2][:, None], folded[target][None], dim=-1)
        cutoff = cosine.sort(descending=True).values[:, 7:8]
        dense = cosine.masked_fill(cosine < cutoff, -torch.inf).softmax(1)
        x_bf16 = F.rms_norm(h.float(), (64,), None, 0.01).to(torch.bfloat16)
        packed = quantize_rowwise_int8_packed(folded[target])
        expected = (x_bf16 @ packed[:, :64].to(torch.bfloat16).T).float() * packed[:, 64:68].view(torch.float32).T
        if mode == "sigmoid":
            expected = expected.sigmoid() + bias[target]
        elif mode == "sqrtsoftplus":
            expected = F.softplus(expected).sqrt() + bias[target]
        mu = expected.mean(dim=1, keepdim=True)
        sd = (expected.square().mean(dim=1, keepdim=True) - mu.square()).clamp(min=1e-4).sqrt()
        for row in range(2):
            valid_pairs = [
                (int(expert), float(weight))
                for expert, weight in zip(ids[row], weights[row], strict=True)
                if 0 <= expert < 64
            ]
            w_sum = sum(weight for _, weight in valid_pairs)
            for expert, weight in valid_pairs:
                norm_w = weight / w_sum if w_sum > 0 else 0.0
                expected[row] += 2.5 * sd[row, 0] * norm_w * dense[expert]
        torch.testing.assert_close(scores[plane, :2], expected)
    assert scores[:, 2:].isneginf().all()


def test_gain_folded_cosine_prior_and_scaling_invariance_and_sigmoid_non_inversion():
    routers, gains = _model()
    # 1. Verify norm_weights[0] directly affects layer-0 transition cosine prior.
    gains_alt = gains.clone()
    gains_alt[0, :32] = 5.0
    gains_alt[0, 32:] = 0.05
    p_base = _predictor(routers, gains)
    p_alt = _predictor(routers, gains_alt)
    assert not torch.equal(p_base.transition_ids[:, 0], p_alt.transition_ids[:, 0])

    # 2. Verify routed_scaling_factor invariance (weights * c gives identical scores).
    h, ids, weights = _trace(routers, gains, 4, 313)
    for mode in ("softmax", "sigmoid", "sqrtsoftplus"):
        pred = _predictor(routers, gains, alpha=1.0, router_score_mode=mode)
        w = pred.workspace(4)
        base_scores = pred(1, h[1], ids[1], weights[1], w).clone()
        for factor in (1.5, 2.5, 10.0):
            scaled_scores = pred(1, h[1], ids[1], weights[1] * factor, w).clone()
            torch.testing.assert_close(scaled_scores, base_scores, atol=1e-6, rtol=1e-6)

    # 3. Verify unambiguous sigmoid residual ranking (A ~ 0.9, B ~ 0.1) is not inverted at alpha=1.0.
    r_sig = torch.zeros(2, 16, 16)
    r_sig[0, 0, 0] = 1.0
    # x = [1, 0, ...] => rms_norm(x)[0] = 4.0 => logit +/-2.2 => sigmoid(2.2) ~ 0.90, sigmoid(-2.2) ~ 0.10.
    r_sig[1, 0, 0] = 0.55
    r_sig[1, 1, 0] = -0.55
    g_sig = torch.ones(2, 16)
    # Calibrate route 0 -> 1 so transition concentrates mass on expert 1.
    cal_ids = torch.tensor([[[0], [0], [0], [0]], [[1], [1], [1], [1]]], dtype=torch.int32)
    sig_pred = PreGatedRoutingPredictor(
        r_sig,
        g_sig,
        top_k=1,
        top_m=2,
        k_dma=1,
        k_nvme=2,
        alpha=1.0,
        router_score_mode="sigmoid",
        calibration_ids=cal_ids,
    )
    x = torch.zeros(1, 16)
    x[0, 0] = 1.0
    out = sig_pred(
        0,
        x,
        torch.tensor([[0]], dtype=torch.int32),
        torch.tensor([[2.5]], dtype=torch.float32),
        sig_pred.workspace(1),
    )
    assert out[0, 0, 0] > out[0, 0, 1]


def test_persistent_storage_sliding_window_and_numeric_tensor_registration():
    # 1. H % 16 == 0 uses packed INT8 (4x smaller than FP32), BF16 dequant scratch,
    #    bounded sliding-window prep, and registers all persistent tensors.
    routers, gains = _model(experts=64, width=64)
    # Use 12 layers with k_dma=2, k_nvme=4 to prove sliding window stays <= max(k_dma, k_nvme) + 1.
    routers12 = torch.cat([routers, routers], dim=0)
    gains12 = torch.cat([gains, gains], dim=0)
    with NumericStorage() as numeric:
        pred_i8 = _predictor(routers12, gains12, k_dma=2, k_nvme=4)
    assert pred_i8.projections.dtype == torch.int8
    assert pred_i8.projections.shape == (11, 64, 64 + 16)
    assert pred_i8._max_prep_window_layers <= 5
    w_i8 = pred_i8.workspace(4)
    assert w_i8.dequant_proj is not None and w_i8.dequant_proj.dtype == torch.bfloat16
    assert w_i8.dequant_proj.shape == (64, 64)
    fp32_proj_bytes = 11 * 64 * 64 * 4
    proj_bytes = pred_i8.projections.numel() * pred_i8.projections.element_size()
    assert proj_bytes == 11 * 64 * (64 + 16)
    assert proj_bytes < fp32_proj_bytes // 3
    expected_total = (
        proj_bytes
        + pred_i8.transition_ids.numel() * pred_i8.transition_ids.element_size()
        + pred_i8.transition_probs.numel() * pred_i8.transition_probs.element_size()
        + 7 * 4
        + 8 * 4
    )
    assert pred_i8.persistent_nbytes == expected_total

    recorded_ranges = numeric.ranges()
    for tensor in (
        pred_i8.projections,
        pred_i8.transition_ids,
        pred_i8.transition_probs,
        pred_i8.inv_width,
        pred_i8.inv_experts,
        pred_i8.eps,
        pred_i8.alpha,
        pred_i8.zero,
        pred_i8.one,
        pred_i8.var_floor,
        pred_i8.rows,
    ):
        start = tensor.data_ptr()
        end = start + tensor.numel() * tensor.element_size()
        assert any(lo <= start and end <= hi for lo, hi in recorded_ranges), (
            f"persistent tensor {tuple(tensor.shape)} ({tensor.dtype}) missing from NumericStorage"
        )

    # 2. H % 16 != 0 falls back to BF16 (2x smaller than FP32) with NO dequant_proj staging buffer.
    routers_narrow, gains_narrow = _model(experts=16, width=8)
    with NumericStorage() as numeric_bf16:
        pred_bf16 = _predictor(routers_narrow, gains_narrow)
    assert pred_bf16.projections.dtype == torch.bfloat16
    assert pred_bf16.projections.shape == (5, 16, 8)
    assert pred_bf16.workspace(2).dequant_proj is None
    ranges_bf16 = numeric_bf16.ranges()
    start = pred_bf16.projections.data_ptr()
    end = start + pred_bf16.projections.numel() * pred_bf16.projections.element_size()
    assert any(lo <= start and end <= hi for lo, hi in ranges_bf16)


def test_runtime_builder_handles_unpacked_packed_int8_and_unbound_routers():
    routers, gains = _model(experts=32, width=32)
    biases = tuple(torch.linspace(-0.1, 0.1, 32, dtype=torch.float32) for _ in range(6))

    # 1. Unpacked BF16 routers + explicit eps=1e-5 (e.g. Kimi K3.1 Pro config).
    unpacked_stub = SimpleNamespace(
        config=SimpleNamespace(num_layers=6, top_k=4, router_score_mode="sigmoid"),
        k_dma=2,
        k_nvme=4,
        router_weights=tuple(r.bfloat16() for r in routers),
        router_biases=biases,
    )
    for layer in range(6):
        assert TieredMoeRuntime.horizons_for_layer(unpacked_stub, layer) == horizons_for_layer(layer, 6, 2, 4)

    pred_bf16 = TieredMoeRuntime.build_pregated_predictor(unpacked_stub, gains, top_m=6, alpha=0.5, eps=1e-5)
    assert isinstance(pred_bf16, PreGatedRoutingPredictor)
    assert pred_bf16.top_k == 4 and pred_bf16.top_m == 6 and pred_bf16.mode == "sigmoid"
    assert pred_bf16.targets == tuple(horizons_for_layer(i, 6, 2, 4) for i in range(6))
    torch.testing.assert_close(pred_bf16.eps, torch.tensor([1e-5]))

    # 2. Packed-INT8 [E, H + 16] routers (Kimi K3/K3.1 TieredMoeRuntime layout) match unpacked dequantized routers.
    packed_routers = tuple(quantize_rowwise_int8_packed(r) for r in routers)
    dequant_routers = tuple(p[:, :32].float() * p[:, 32:36].view(torch.float32) for p in packed_routers)
    kimi_stub = SimpleNamespace(
        config=SimpleNamespace(num_layers=6, top_k=4, router_score_mode="sigmoid"),
        k_dma=2,
        k_nvme=4,
        router_weights=packed_routers,
        router_biases=biases,
    )
    h, ids, weights = _trace(routers, gains, 3, 99)
    pred_packed = TieredMoeRuntime.build_pregated_predictor(
        kimi_stub, gains, top_m=6, alpha=0.5, eps=1e-5, calibration_hidden=h
    )
    pred_dequant = PreGatedRoutingPredictor(
        dequant_routers,
        gains,
        top_k=4,
        top_m=6,
        k_dma=2,
        k_nvme=4,
        alpha=0.5,
        eps=1e-5,
        router_score_mode="sigmoid",
        router_biases=biases,
        calibration_hidden=h,
    )
    assert torch.equal(pred_packed.projections, pred_dequant.projections)
    assert torch.equal(pred_packed.transition_ids, pred_dequant.transition_ids)
    torch.testing.assert_close(pred_packed.transition_probs, pred_dequant.transition_probs)
    out_packed = pred_packed(1, h[1], ids[1], weights[1], pred_packed.workspace(3))
    out_dequant = pred_dequant(1, h[1], ids[1], weights[1], pred_dequant.workspace(3))
    torch.testing.assert_close(out_packed, out_dequant)

    # 3. Unbound routers (predictor_mode == "none") fail closed with a clear message.
    unbound_stub = SimpleNamespace(
        config=SimpleNamespace(num_layers=6, top_k=4, router_score_mode="sigmoid"),
        k_dma=2,
        k_nvme=4,
        router_weights=(),
        router_biases=(),
    )
    with pytest.raises(ValueError, match="bound router weights"):
        TieredMoeRuntime.build_pregated_predictor(unbound_stub, gains)


def test_calibration_replaces_prior_support_and_preserves_unseen_rows():
    routers = torch.eye(8).repeat(3, 1, 1)
    # Both observed destinations have negative affinity and start outside the prior.
    routers[1:, 5:7, 0] = -0.25
    gains = torch.ones(3, 8)
    ids = torch.tensor([[[0], [0]], [[5], [5]], [[6], [6]]], dtype=torch.int32)
    hidden = routers[0][ids.squeeze(-1)]
    for trace in ({"calibration_ids": ids}, {"calibration_hidden": hidden}):
        predictor = _predictor(routers, gains, top_k=1, top_m=2, **trace)
        probs = predictor.transition_probs[:, 0]
        dense = torch.zeros(2, 8, 8).scatter_(2, predictor.transition_ids[:, 0], probs)
        prior_max = torch.sigmoid(torch.tensor(1.0))
        for plane, future in enumerate((5, 6)):
            torch.testing.assert_close(dense[plane, 0, future], 2 / (2 + prior_max))
            torch.testing.assert_close(dense[plane, 0, 0], prior_max / (2 + prior_max))
            torch.testing.assert_close(dense[plane, 1, 1], prior_max)
        torch.testing.assert_close(probs.sum(-1), torch.ones(2, 8))


def test_scalar_normalization_alone_cannot_improve_ranking():
    routers, gains = _model(experts=64, width=8)
    gains.fill_(1)
    h, ids, weights = _trace(routers, gains, 8, 719)
    # Scale each row to exact RMS = 2.0 (power of two) so dividing by RMS shifts
    # only the BF16 exponent without introducing mantissa tie-breaks.
    h = h / h.square().mean(dim=-1, keepdim=True).sqrt() * 2.0
    predictor = _predictor(routers.bfloat16(), gains.bfloat16(), alpha=0, eps=1e-12, k_dma=3, k_nvme=4)
    w = predictor.workspace(8)
    for layer, targets in enumerate(((3, 4), (4, 5), (5, -1), (4, -1), (5, -1), (-1, -1))):
        scores = predictor(layer, h[layer].bfloat16(), ids[layer], weights[layer], w)
        for plane, target in enumerate(targets):
            if target < 0:
                assert scores[plane].isneginf().all()
            else:
                direct = (h[layer].bfloat16() @ routers[target].bfloat16().T).float()
                assert torch.equal(scores[plane].topk(8).indices, direct.topk(8).indices)


def test_static_full_graph_reuses_workspace_with_device_count():
    routers, gains = _model()
    predictor = _predictor(routers, gains)
    h, ids, weights = _trace(routers, gains, 3, 231)
    w = predictor.workspace(3)
    valid = torch.tensor([3], dtype=torch.int32)

    @torch.compile(backend="eager", fullgraph=True, dynamic=False)
    def predict(x, routes, mass, count):
        return predictor(1, x, routes, mass, w, num_valid_tokens=count)

    for i, count in enumerate((3, 0, 1, 2, 3)):
        # Poison all disposable buffers and change data without changing input addresses.
        for buf in vars(w).values():
            if isinstance(buf, torch.Tensor):
                buf.fill_(torch.nan if buf.is_floating_point() else 1)
        valid.fill_(count)
        h[0].copy_(h[i + 1])
        ids[0].copy_(ids[i + 1])
        weights[0].copy_(weights[i + 1])
        ids[0, count:].fill_(2**30)
        expected = predictor(1, h[0], ids[0], weights[0], predictor.workspace(3))
        result = predict(h[0], ids[0], weights[0], valid)
        assert result.data_ptr() == w.logits.data_ptr()
        torch.testing.assert_close(result[:, :count], expected[:, :count])
        assert result[:, count:].isneginf().all()


@pytest.mark.parametrize(
    "tokens,experts,width,mode",
    [(1, 64, 64, "softmax"), (3, 128, 64, "sigmoid"), (8, 256, 64, "sqrtsoftplus"), (2, 32, 8, "softmax")],
)
def test_warm_scoring_has_no_cpu_tensor_allocations(tokens, experts, width, mode):
    routers, gains = _model(experts, width)
    predictor = _predictor(routers.bfloat16(), gains, router_score_mode=mode, router_biases=torch.ones(6, experts))
    h, ids, weights = _trace(routers, gains, tokens, 719)
    h = h.bfloat16()
    w = predictor.workspace(tokens)
    count = torch.tensor(tokens, dtype=torch.int32)

    def addresses():
        buffers = [
            *(x for x in vars(w).values() if isinstance(x, torch.Tensor)),
            *predictor.biases,
            *(x for x in vars(predictor).values() if isinstance(x, torch.Tensor)),
        ]
        return [x.data_ptr() for x in buffers]

    before = addresses()
    for layer in (0, 4, 5):
        predictor(layer, h[layer], ids[layer], weights[layer], w, num_valid_tokens=count)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        for layer in (0, 4, 5, 1):
            scores = predictor(layer, h[layer], ids[layer], weights[layer], w, num_valid_tokens=count)
            assert scores is w.logits
        # Positive control: allocate and free in the same scope. Net bytes alone miss this.
        torch.empty(37, dtype=torch.uint8)
    events = profile.profiler.kineto_results.events()
    allocated = [e.nbytes() for e in events if e.name() == "[memory]" and e.nbytes() > 0]
    assert allocated == [37], [(e.name, e.cpu_memory_usage) for e in profile.events() if e.cpu_memory_usage > 0]
    assert not {"aten::item", "aten::_local_scalar_dense"}.intersection(e.name() for e in events)
    assert addresses() == before
    print(f"T={tokens} E={experts} H={width} {mode}: {len(before)} stable buffers; positive CPU allocation bytes={allocated}")


@pytest.mark.parametrize(
    "options,match",
    [
        ({"k_dma": 0}, "lookahead"),
        ({"k_nvme": 1}, "lookahead"),
        ({"top_m": 65}, "top_k and top_m"),
        ({"top_k": 0}, "top_k and top_m"),
        ({"alpha": float("nan")}, "alpha"),
        ({"eps": 0}, "eps"),
        ({"calibration_ids": torch.full((6, 1, 4), 64)}, "calibration_ids"),
        ({"calibration_hidden": torch.zeros(6, 1, 8)}, "calibration_hidden"),
        ({"calibration_hidden": torch.zeros(6, 0, 64)}, "calibration_hidden"),
    ],
)
def test_reject_invalid_preparation(options, match):
    with pytest.raises(ValueError, match=match):
        _predictor(*_model(), **options)


def test_reject_bad_capacity_and_inputs_before_overwriting_scores():
    routers, gains = _model()
    predictor = _predictor(routers, gains)
    for tokens in (0, 9):
        with pytest.raises(ValueError, match="token slots"):
            predictor.workspace(tokens)
    h, ids, weights = _trace(routers, gains, 2, 71)
    w = predictor.workspace(2)
    w.logits.fill_(42)
    for bad_layer in (True, 1.0, -1, 6):
        with pytest.raises(ValueError, match="layer"):
            predictor(bad_layer, h[0], ids[0], weights[0], w)
    with pytest.raises(ValueError, match="route IDs"):
        predictor(1, h[0], ids[0].long(), weights[0], w)
    with pytest.raises(ValueError, match="num_valid_tokens"):
        predictor(1, h[0], ids[0], weights[0], w, num_valid_tokens=torch.ones(2, dtype=torch.int32))
    with pytest.raises(ValueError, match="hidden"):
        predictor(1, h[0, :1], ids[0], weights[0], w)
    assert (w.logits == 42).all()
