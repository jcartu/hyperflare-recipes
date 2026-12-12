# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Live SM120 CUDA-graph validation for Step-5 and Muse Spark functional temporary paths (MiMo V2 landed in #260)."""

from __future__ import annotations

import os
from dataclasses import fields, is_dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from b12x.moe import fused_moe
from ignition import runtime_patches
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.mlp import MLPScratch
from hyperflare_recipes.components.moe import RouterScratch
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.muse_spark.decoder import (
    PreparedFeedForward as MusePreparedFeedForward,
    Scratch as MuseScratch,
)
from hyperflare_recipes.recipes.muse_spark.weights import BF16Experts
from hyperflare_recipes.recipes.step5.decoder import PreparedFeedForward as Step5PreparedFeedForward
from hyperflare_recipes.recipes.step5.vision import (
    MAX_VIEWS,
    PreparedVision as Step5PreparedVision,
    VisionInputs as Step5VisionInputs,
    VisionScratch as Step5VisionScratch,
)

runtime_patches.apply()

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not fused_moe.is_supported(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and fused_moe CUDA support",
)


def _poison_tensors(obj, seen=None) -> None:
    """Poison every writable tensor nested in preparation scratch containers before graph replay."""
    if seen is None:
        seen = set()
    if obj is None or id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 0:
            return
        if obj.is_floating_point():
            obj.fill_(float("nan"))
        elif obj.dtype == torch.bool:
            obj.fill_(True)
        elif obj.dtype == torch.uint8:
            obj.fill_(0xA5)
        else:
            obj.fill_(999)
    elif is_dataclass(obj) and not isinstance(obj, type):
        for field in fields(obj):
            _poison_tensors(getattr(obj, field.name), seen)
    elif isinstance(obj, SimpleNamespace):
        for value in vars(obj).values():
            _poison_tensors(value, seen)
    elif isinstance(obj, dict):
        for value in obj.values():
            _poison_tensors(value, seen)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _poison_tensors(value, seen)


def _assert_replay_alloc_invariant(device: torch.device, replay_fn) -> None:
    """Assert repeated CUDA-graph replay performs zero new CUDA allocations."""
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    replay_fn()
    torch.cuda.synchronize(device)
    after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    assert after == before, f"graph replay allocated new CUDA blocks: before={before} after={after}"


def _make_mxfp4_experts(num_experts: int, hidden: int, intermediate: int, device: torch.device, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(0, 256, (num_experts, 2 * intermediate, hidden // 2), generator=gen, dtype=torch.uint8).to(device)
    w2 = torch.randint(0, 256, (num_experts, hidden, intermediate // 2), generator=gen, dtype=torch.uint8).to(device)
    s13 = torch.randint(118, 122, (num_experts, 2 * intermediate, hidden // 32), generator=gen, dtype=torch.uint8).to(device)
    s2 = torch.randint(118, 122, (num_experts, hidden, intermediate // 32), generator=gen, dtype=torch.uint8).to(device)
    plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=fused_moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=10.0),
        geometry=fused_moe.MoEGeometry(num_experts=num_experts, hidden_size=hidden, intermediate_size=intermediate),
    )
    packed = fused_moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=s13,
        w2_block_scales=s2,
        w13_global_scales=torch.ones(num_experts, dtype=torch.float32, device=device),
        w2_global_scales=torch.ones(num_experts, dtype=torch.float32, device=device),
    )
    return fused_moe.prepare_weights(plan=plan, weights=packed)


@torch.no_grad()
def test_step5_feedforward_overlap_and_observe_router_cuda_graph():
    """Verify migrated step5 PreparedFeedForward (overlap=True, observe_router **kwargs, mutated inputs, eager parity)."""
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    tokens, hidden, intermediate, num_experts, top_k = 32, 512, 128, 32, 8
    gen = torch.Generator(device="cpu").manual_seed(22211)
    experts_w = _make_mxfp4_experts(num_experts, hidden, intermediate, device, seed=22212)
    w_up = (torch.randn((2 * intermediate, hidden), generator=gen) * 0.02).to(torch.bfloat16).to(device)
    w_down = (torch.randn((hidden, intermediate), generator=gen) * 0.02).to(torch.bfloat16).to(device)
    shared_w = MLPWeights(w_up, w_down)
    router_w = (torch.randn((num_experts, hidden), generator=gen) * 0.05).to(torch.bfloat16).to(device)
    correction = (torch.randn((num_experts,), generator=gen, dtype=torch.float32) * 0.1).to(device)
    weights = SimpleNamespace(mlp=shared_w, router=router_w, experts=experts_w, correction=correction)
    config = SimpleNamespace(
        text={
            "swiglu_limits_shared": [10.0],
            "swiglu_limits": [10.0],
            "moe_router_scaling_factor": 2.5,
        }
    )

    x_cases = [
        (torch.randn((tokens, hidden), generator=gen) * 0.25).to(torch.bfloat16).to(device),
        (torch.randn((tokens, hidden), generator=gen) * 0.30).to(torch.bfloat16).to(device),
    ]
    x_buf = x_cases[0].clone()
    out_buf = torch.empty((tokens, hidden), dtype=torch.float32, device=device)
    obs_ids = torch.empty((tokens, top_k), dtype=torch.int32, device=device)
    obs_weights = torch.empty((tokens, top_k), dtype=torch.float32, device=device)
    live_counts = torch.tensor([tokens], dtype=torch.int32, device=device)
    metadata = SimpleNamespace(live_counts=live_counts)

    # Independent PyTorch shared-expert reference (used to verify inactive rows equal shared-only output, routed == 0).
    def _ref_shared(inp: torch.Tensor) -> torch.Tensor:
        gu = F.linear(inp, w_up)
        gate, up = gu.chunk(2, dim=-1)
        act = (F.silu(gate.float()).clamp(max=10.0) * up.float().clamp(-10.0, 10.0)).to(torch.bfloat16)
        return F.linear(act, w_down).float()

    arena = ScratchArena(device, overlap=True)
    graph = None
    with RecordedPreparationSession(
        device=device,
        checkpoint="step5-functional-moe",
        workload_schema="step5-moe-overlap-32",
        numerical_policy="default",
    ) as session:
        session.register_scratch(arena)
        scratch = SimpleNamespace(
            normalized=torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device),
            shared=MLPScratch.allocate(tokens, hidden, intermediate, device),
            dense=MLPScratch.allocate(tokens, hidden, intermediate, device),
            router_logits=torch.empty((tokens, num_experts), dtype=torch.float32, device=device),
            router=RouterScratch.allocate(tokens, device, experts=num_experts, top_k=top_k),
            experts=torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device),
            partial=torch.empty((tokens, hidden), dtype=torch.float32, device=device),
            reduced=torch.empty((tokens, hidden), dtype=torch.float32, device=device),
        )
        ffn = Step5PreparedFeedForward(
            0,
            weights,
            config,
            scratch,
            runtime=None,
            coordinator=None,
            session=session,
            name="step5.ffn",
            workspace=arena,
            overlap=True,
            reduce_output=False,
            num_valid_tokens=live_counts[:1],
        )
        session.tune(show_progress=False)
        arena.release_preparation()
        assert arena.nbytes == 0

        # Mirrors test_step5_moe_overlap_cuda.py observe_router(**kwargs) wrapper contract.
        base_router = ffn.router

        def observe_router(logits, **kwargs):
            routes = base_router(logits, **kwargs)
            obs_ids.copy_(routes.ids)
            obs_weights.copy_(routes.weights)
            return routes

        ffn.router = observe_router

        def forward():
            out_buf.copy_(ffn(x_buf, metadata=metadata))

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        try:
            case_full_outs = []
            for xc in x_cases:
                x_buf.copy_(xc)
                live_counts.fill_(tokens)
                out_buf.fill_(float("nan"))
                obs_ids.fill_(999)
                obs_weights.fill_(float("nan"))
                _poison_tensors(scratch)
                _assert_replay_alloc_invariant(device, graph.replay)
                full_out = out_buf.clone()
                full_ids = obs_ids.clone()
                full_weights = obs_weights.clone()
                assert torch.isfinite(full_out).all()
                assert float(full_out.abs().max().item()) > 0.0
                case_full_outs.append(full_out)

                ref_shared_out = _ref_shared(xc)
                for live in (0, 1, 7, 16, 31, 32):
                    live_counts.fill_(live)
                    out_buf.fill_(float("nan"))
                    obs_ids.fill_(999)
                    obs_weights.fill_(float("nan"))
                    _poison_tensors(scratch)
                    _assert_replay_alloc_invariant(device, graph.replay)
                    if live < tokens:
                        assert bool((obs_ids[live:] == -1).all())
                        assert bool((obs_weights[live:] == 0.0).all())
                        # Inactive suffix routed contribution is 0, so output matches independent shared-expert reference.
                        torch.testing.assert_close(out_buf[live:], ref_shared_out[live:], rtol=2e-2, atol=2e-2)
                    if live > 0:
                        assert torch.equal(obs_ids[:live], full_ids[:live])
                        assert torch.equal(obs_weights[:live], full_weights[:live])
                        assert torch.isfinite(out_buf[:live]).all()
                        torch.testing.assert_close(out_buf[:live], full_out[:live], rtol=1e-2, atol=2e-2)
            # Mutating input activations must change graph output (proves invocation-local dataflow, no stale cache).
            assert not torch.allclose(case_full_outs[0], case_full_outs[1])
        finally:
            if graph is not None:
                graph.reset()


@torch.no_grad()
def test_step5_vision_functional_cuda_graph_and_static_layout():
    """Verify migrated step5 PreparedVision static input_layout, release_outputs, arena.nbytes == 0, and CUDA-graph parity."""
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    patches = 2704
    gen = torch.Generator(device="cpu").manual_seed(22231)

    def _w(*shape):
        return (torch.randn(shape, generator=gen) * 0.02).to(torch.bfloat16).to(device)

    def _ln(dim: int):
        return (torch.ones((dim,), dtype=torch.bfloat16, device=device), torch.zeros((dim,), dtype=torch.bfloat16, device=device))

    layer0 = {
        "norm1": _ln(1536),
        "norm2": _ln(1536),
        "scale1": torch.ones((1536,), dtype=torch.bfloat16, device=device),
        "scale2": torch.ones((1536,), dtype=torch.bfloat16, device=device),
        "qkv": (_w(3 * 1536, 1536), _w(3 * 1536)),
        "output": (_w(1536, 1536), _w(1536)),
        "up": (_w(8960, 1536), _w(8960)),
        "down": (_w(1536, 8960), _w(1536)),
    }
    weights = SimpleNamespace(
        patch=_w(1536, 588),
        position=_w(256, 1536),
        norm=_ln(1536),
        layers=(layer0,),
        first=(_w(3072, 1536 * 9), _w(3072)),
        second=(_w(6144, 3072 * 9), _w(6144)),
        projector=_w(4096, 6144),
    )

    shard = TensorParallelShard(0, 1)
    arena = ScratchArena(device, overlap=False)
    graph = None
    with RecordedPreparationSession(
        device=device,
        checkpoint="step5-functional-vision",
        workload_schema="step5-vision-64",
        numerical_policy="default",
    ) as session:
        session.register_scratch(arena)
        scratch = Step5VisionScratch.allocate(patches, shard, device)
        vis_inputs = Step5VisionInputs.allocate(device)
        encoder = Step5PreparedVision(
            weights,
            scratch,
            vis_inputs,
            runtime=None,
            coordinator=None,
            session=session,
            workspace=arena,
            name="step5.vision",
        )
        assert set(encoder.input_layout.keys()) == {
            "positions",
            "interpolation_indices",
            "interpolation_weights",
            "first_indices",
            "second_indices",
            "cu",
            "num_patches",
            "num_features",
            "patches",
        }
        session.tune(show_progress=False)
        arena.release_preparation()
        encoder.release_outputs()
        assert arena.nbytes == 0
        assert encoder.scratch is None and encoder.cu is None

        inputs = encoder.allocate_inputs()
        inputs["positions"].zero_()
        inputs["interpolation_indices"].zero_()
        inputs["interpolation_weights"].fill_(0.25)
        inputs["first_indices"].copy_(torch.arange(patches, dtype=torch.int32, device=device).view(patches // 4, 4).repeat(1, 3)[:, :9])
        inputs["second_indices"].copy_(torch.arange(patches // 4, dtype=torch.int32, device=device).view(patches // 16, 4).repeat(1, 3)[:, :9])
        inputs["cu"].fill_(patches)
        inputs["cu"][0] = 0
        inputs["num_patches"].fill_(patches)
        inputs["num_features"].fill_(patches // 16)
        assert inputs["cu"].shape == (MAX_VIEWS + 1,)

        patch_cases = [
            (torch.randn((patches, 588), generator=gen) * 0.25).to(torch.bfloat16).to(device),
            (torch.randn((patches, 588), generator=gen) * 0.30).to(torch.bfloat16).to(device),
        ]
        # Compute eager reference outputs before capture/freeze for both input cases.
        eager_refs = []
        for pc in patch_cases:
            inputs["patches"].copy_(pc)
            eager_refs.append(encoder(inputs).clone())
        torch.cuda.synchronize()

        out_buf = torch.empty((patches // 16, 4096), dtype=torch.bfloat16, device=device)

        def forward():
            out_buf.copy_(encoder(inputs))

        inputs["patches"].copy_(patch_cases[0])
        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        try:
            graph_outs = []
            for pc, ref in zip(patch_cases, eager_refs, strict=True):
                inputs["patches"].copy_(pc)
                out_buf.fill_(float("nan"))
                _poison_tensors(scratch)
                _assert_replay_alloc_invariant(device, graph.replay)
                assert torch.isfinite(out_buf).all()
                assert float(out_buf.abs().max().item()) > 0.0
                torch.testing.assert_close(out_buf, ref, rtol=2e-2, atol=2e-2)
                graph_outs.append(out_buf.clone())
            assert not torch.allclose(graph_outs[0], graph_outs[1])
        finally:
            if graph is not None:
                graph.reset()


@torch.no_grad()
def test_muse_spark_feedforward_functional_cuda_graph_and_valid_tokens():
    """Verify migrated muse_spark PreparedFeedForward against independent PyTorch BF16 reference with mutated inputs."""
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    tokens, hidden, moe_hidden, intermediate, num_experts, top_k = 16, 256, 128, 64, 16, 4
    gen = torch.Generator(device="cpu").manual_seed(22221)
    w_router = (torch.randn((num_experts, hidden), generator=gen, dtype=torch.float32) * 0.05).to(device)
    w_corr = (torch.randn((num_experts,), generator=gen, dtype=torch.float32) * 0.1).to(device)
    w_pre = (torch.randn((moe_hidden, hidden), generator=gen) * 0.05).to(torch.bfloat16).to(device)
    w_pre_norm = torch.ones((moe_hidden,), dtype=torch.bfloat16, device=device)
    w_gu = (torch.randn((num_experts, 2 * intermediate, moe_hidden), generator=gen) * 0.05).to(torch.bfloat16).to(device)
    w_down = (torch.randn((num_experts, moe_hidden, intermediate), generator=gen) * 0.05).to(torch.bfloat16).to(device)
    w_post_norm = torch.ones((moe_hidden,), dtype=torch.bfloat16, device=device)
    w_post = (torch.randn((hidden, moe_hidden), generator=gen) * 0.05).to(torch.bfloat16).to(device)

    weights = SimpleNamespace(
        router=w_router,
        correction=w_corr,
        pre_expert=w_pre,
        pre_expert_norm=w_pre_norm,
        experts=BF16Experts(gate_up=w_gu, down=w_down),
        post_expert_norm=w_post_norm,
        post_expert=w_post,
    )
    config = SimpleNamespace(
        text={
            "hidden_size": hidden,
            "moe_hidden_size": moe_hidden,
            "moe_intermediate_size": intermediate,
            "num_local_experts": num_experts,
            "num_experts_per_tok": top_k,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 256,
            "output_multiplier": 1.0,
            "routed_scaling_factor": 2.0,
            "rms_norm_eps": 1e-6,
            "post_norm_eps": 1e-6,
        },
        hidden=hidden,
        vocabulary=256,
        vocabulary_partition=lambda sh: (0, 256 // sh.world_size, 256 // sh.world_size),
        layers=1,
        attention=lambda _i: SimpleNamespace(
            heads=4,
            kv_heads=2,
            key_dim=64,
            value_dim=64,
            window=128,
            local=lambda sh: (4 // sh.world_size, 2 // sh.world_size),
        ),
        bf16_experts=True,
    )

    def _ref_muse_ffn(inp: torch.Tensor, live: int) -> torch.Tensor:
        out = torch.zeros_like(inp)
        if live <= 0:
            return out
        scores = torch.sigmoid(F.linear(inp[:live].float(), w_router))
        ids = torch.topk(scores + w_corr, k=top_k, dim=-1, sorted=False).indices
        wts = scores.gather(1, ids)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-15) * 2.0
        pre = F.linear(inp[:live], w_pre)
        pre = (pre.float() * torch.rsqrt(pre.float().square().mean(-1, keepdim=True) + 1e-6) * (1.0 + w_pre_norm.float())).to(torch.bfloat16)
        acc = torch.zeros((live, moe_hidden), dtype=torch.bfloat16, device=device)
        for t in range(live):
            order = ids[t].argsort()
            for slot in order.tolist():
                e = int(ids[t, slot].item())
                gate, up = F.linear(pre[t], w_gu[e]).chunk(2, dim=-1)
                routed = F.linear(F.silu(gate) * up, w_down[e])
                normed = (routed.float() * torch.rsqrt(routed.float().square().mean(-1, keepdim=True) + 1e-6) * w_post_norm.float()).to(torch.bfloat16)
                acc[t] = acc[t] + (normed * wts[t, slot]).to(torch.bfloat16)
        out[:live] = F.linear(acc, w_post)
        return out

    x_cases = [
        (torch.randn((tokens, hidden), generator=gen) * 0.25).to(torch.bfloat16).to(device),
        (torch.randn((tokens, hidden), generator=gen) * 0.30).to(torch.bfloat16).to(device),
    ]
    x_buf = x_cases[0].clone()
    out_buf = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    live_counts = torch.tensor([tokens], dtype=torch.int32, device=device)
    metadata = SimpleNamespace(live_counts=live_counts)

    arena = ScratchArena(device, overlap=False)
    graph = None
    with RecordedPreparationSession(
        device=device,
        checkpoint="muse-spark-functional-moe",
        workload_schema="muse-moe-16",
        numerical_policy="default",
    ) as session:
        session.register_scratch(arena)
        scratch = MuseScratch.allocate(config, TensorParallelShard(0, 1), tokens, 1, device)
        ffn = MusePreparedFeedForward(
            weights,
            config,
            scratch,
            metadata,
            runtime=None,
            embedding_runtime=None,
            preexpert_runtime=None,
            coordinator=None,
            session=session,
            name="muse.ffn",
            workspace=arena,
        )
        session.tune(show_progress=False)
        arena.release_preparation()
        assert arena.nbytes == 0

        def forward():
            out_buf.copy_(ffn(x_buf, metadata=metadata))

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        try:
            case_full_outs = []
            for xc in x_cases:
                x_buf.copy_(xc)
                for live in (0, 1, 5, 15, 16):
                    live_counts.fill_(live)
                    out_buf.fill_(float("nan"))
                    _poison_tensors(scratch)
                    _assert_replay_alloc_invariant(device, graph.replay)
                    ref = _ref_muse_ffn(xc, live)
                    if live < tokens:
                        assert bool((out_buf[live:] == 0).all())
                    if live > 0:
                        assert torch.isfinite(out_buf[:live]).all()
                        assert float(out_buf[:live].abs().max().item()) > 0.0
                        torch.testing.assert_close(out_buf[:live], ref[:live], rtol=2e-2, atol=2e-2)
                case_full_outs.append(out_buf.clone())
            assert not torch.allclose(case_full_outs[0], case_full_outs[1])
        finally:
            if graph is not None:
                graph.reset()


@torch.no_grad()
def test_step5_attention_decoder_and_mtp_functional_cuda_graph():
    """Verify migrated step5 PreparedAttention, PreparedDecoderLayer/PreparedDecoder, and MTP classes under CUDA-graph replay."""
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.step5.config import ModelConfig
    from hyperflare_recipes.recipes.step5.decoder import PreparedDecoder, Scratch as Step5Scratch
    from hyperflare_recipes.recipes.step5.mtp import PreparedFeedback, PreparedProposals
    from hyperflare_recipes.recipes.step5.pool import ContinuationPool
    from hyperflare_recipes.recipes.step5.weights import LayerWeights, ModelWeights

    torch._dynamo.reset()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    hidden = 512
    intermediate = 256
    vocab = 256
    heads = 4
    kv_heads = 2
    head_dim = 256
    sliding_window = 128
    tokens = 8
    shard = TensorParallelShard(0, 1)

    config = ModelConfig(
        text={
            "model_type": "step5",
            "att_impl_type": "GQA",
            "torch_dtype": "bfloat16",
            "norm_dtype": "float32",
            "fp32_residual_connection": True,
            "use_head_wise_attn_gate": True,
            "need_fp32_gate": True,
            "use_moe_router_bias": True,
            "norm_expert_weight": True,
            "num_hidden_layers": 1,
            "num_nextn_predict_layers": 2,
            "hidden_size": hidden,
            "vocab_size": vocab,
            "intermediate_size": intermediate,
            "moe_intermediate_size": intermediate,
            "share_expert_dim": intermediate,
            "moe_num_experts": 8,
            "moe_top_k": 2,
            "moe_router_scaling_factor": 1.0,
            "rms_norm_eps": 1e-5,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention"],
            "num_sliding_attention_heads": heads,
            "num_attention_heads": heads,
            "num_attention_groups_sliding_attention": kv_heads,
            "num_attention_groups_full_attention": kv_heads,
            "head_dim_sliding_attention": head_dim,
            "head_dim_full_attention": head_dim,
            "sliding_window": sliding_window,
            "partial_rotary_factors": [0.5, 0.5, 0.5],
            "rope_theta": [10000.0, 10000.0, 10000.0],
            "swiglu_limits": [10.0, 10.0, 10.0],
            "swiglu_limits_shared": [10.0, 10.0, 10.0],
            "sparse_config": {
                "enabled": True,
                "proxy_dim": 256,
                "sparse_indexer_rope_dim": 32,
                "sparse_indexer_use_rope": True,
                "sparse_indexer_num_k_heads": 1,
                "sparse_indexer_num_heads": kv_heads,
                "num_provider_groups": kv_heads,
                "sparse_indexer_q_norm_type": "rmsnorm",
                "sparse_indexer_k_norm_type": "layernorm",
                "sparse_indexer_csa_z_norm_type": "none",
                "compression_method": "csa_block_compress",
                "attention_impl": "sparse_gqa",
                "apply_to_layer_types": ["full_attention"],
                "region_block_size": 8,
                "topk": 512,
            },
        },
        quantization={
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": None,
            "ignore": ["*"],
        },
        vision={},
    )

    gen = torch.Generator(device="cpu").manual_seed(5505)

    def _bf16(*shape, scale=0.02):
        return (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16).to(device)

    def _norm(dim):
        return (torch.randn(dim, generator=gen) * 0.05).to(torch.float32).to(device)

    def _make_layer():
        qkvg_rows = (heads + 2 * kv_heads) * head_dim + heads
        return LayerWeights(
            qkvg=_bf16(qkvg_rows, hidden),
            output=_bf16(hidden, heads * head_dim),
            q_norm=_norm(head_dim),
            k_norm=_norm(head_dim),
            input_norm=_norm(hidden),
            post_attention_norm=_norm(hidden),
            mlp=MLPWeights(_bf16(2 * intermediate, hidden), _bf16(hidden, intermediate)),
            router=None,
            correction=None,
            experts=None,
            indexer=None,
        )

    def _make_predictor():
        return {
            "layer": _make_layer(),
            "enorm": _norm(hidden),
            "hnorm": _norm(hidden),
            "projection": _bf16(hidden, 2 * hidden),
            "norm": _norm(hidden),
            "head": _bf16(vocab, hidden),
        }

    weights = ModelWeights(
        config=config,
        shard=shard,
        embedding=_bf16(vocab, hidden, scale=0.1),
        norm=_norm(hidden),
        head=_bf16(vocab, hidden),
        layers=(_make_layer(),),
        allocated_bytes=0,
        draft=(_make_predictor(), _make_predictor()),
    )

    pool = ContinuationPool.for_model(config, shard, 2, 1, device, mtp=True)
    scratch = Step5Scratch.allocate(config, shard, tokens, 1, sliding_window, device)
    metadata = Metadata.allocate(tokens, 1, 1, device)
    counts = torch.tensor([tokens], dtype=torch.int32, device=device)
    token_cases = [
        torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.int64, device=device),
        torch.tensor([[9, 10, 11, 12, 13, 14, 15, 16]], dtype=torch.int64, device=device),
    ]

    arena = ScratchArena(device, overlap=False)
    graph = None
    with RecordedPreparationSession(
        device=device,
        checkpoint="step5-decoder-mtp-functional",
        workload_schema="step5-sliding-8",
        numerical_policy="default",
    ) as session:
        session.register_scratch(arena)
        common = {
            "runtime": None,
            "embedding_runtime": None,
            "vocabulary_runtime": None,
            "coordinator": None,
            "session": session,
            "workspace": arena,
        }
        decoder = PreparedDecoder(
            weights, scratch, metadata, pool, mode="prefill", name="step5.dec", overlap=False, **common
        )
        feedback = PreparedFeedback(
            weights, decoder.auxiliary, metadata, pool, scratch=scratch, name="step5.fb", **common
        )
        proposals = PreparedProposals(weights, pool, scratch, 1, 2, name="step5.prop", **common)
        decoder.release_outputs()
        feedback.functional()
        proposals.release_outputs()
        assert decoder.scratch is None and decoder.auxiliary is None
        assert feedback.scratch is None if hasattr(feedback, "scratch") else feedback.output is None
        assert proposals.scratch is None
        session.tune(show_progress=False)
        arena.release_preparation()
        assert arena.nbytes == 0

        hidden_out = torch.empty((1, hidden), dtype=torch.bfloat16, device=device)
        logits_out = torch.empty((1, vocab), dtype=torch.bfloat16, device=device)

        def _set_case(toks: torch.Tensor):
            pool.backing.zero_()
            metadata.set(
                torch.zeros(1, dtype=torch.int64, device=device),
                torch.tensor([tokens], dtype=torch.int64, device=device),
                torch.ones(1, dtype=torch.int64, device=device),
                metadata.page_table,
                toks,
                torch.ones(1, dtype=torch.int32, device=device),
            )
            counts.fill_(tokens)

        eager_refs = []
        for toks in token_cases:
            _set_case(toks)
            h, lg, aux, _ = decoder(metadata)
            feedback(aux, counts, metadata)
            eager_refs.append((h.clone(), lg.clone(), pool.backing.clone()))
        torch.cuda.synchronize()

        def forward():
            h, lg, aux, _ = decoder(metadata)
            feedback(aux, counts, metadata)
            hidden_out.copy_(h)
            logits_out.copy_(lg)

        _set_case(token_cases[0])
        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        try:
            graph_logits = []
            for toks, (ref_h, ref_lg, ref_backing) in zip(token_cases, eager_refs, strict=True):
                _set_case(toks)
                hidden_out.fill_(float("nan"))
                logits_out.fill_(float("nan"))
                _poison_tensors(scratch)
                _assert_replay_alloc_invariant(device, graph.replay)
                assert torch.isfinite(hidden_out).all() and torch.isfinite(logits_out).all()
                torch.testing.assert_close(hidden_out, ref_h, rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(logits_out, ref_lg, rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(pool.backing, ref_backing, rtol=0, atol=0)
                graph_logits.append(logits_out.clone())
            assert not torch.allclose(graph_logits[0], graph_logits[1])
        finally:
            if graph is not None:
                graph.reset()
