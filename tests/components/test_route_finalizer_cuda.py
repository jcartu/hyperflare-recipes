# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA route finalization with poisoned padding, alignment guards, and changing live counts during graph replay."""

import os

import pytest
import torch

from tests.components.test_route_finalizer import (
    EPS, EXPERTS, FINALIZERS, exact_routes, invalid_runtime_operands, operands, route_reference,
)


pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                               reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA GPU")


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA GPU")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize("finalizer", FINALIZERS)
def test_duplicate_expert_rounding(device, finalizer):
    args = exact_routes(finalizer, 5)
    expected = route_reference(*args[:5]).to(device)
    routes, norm, weights, ids, count, output = (arg.to(device) for arg in args)
    op = finalizer(routes, norm, weights, ids, count, output, eps=EPS, num_experts=EXPERTS)
    assert op() is output
    assert torch.equal(output, expected)
    assert torch.equal(op.run(routes, weights, ids, count), expected)
    assert torch.equal(op.functional()(routes, weights, ids, count), expected)


def _random_routes(finalizer, shape, device):
    gen = torch.Generator(device=device).manual_seed(1753)
    args = operands(finalizer, shape, device=device)
    routes, norm, weights, ids, count, output = args
    routes.normal_(generator=gen)
    norm.normal_(mean=0.0 if norm.ndim == 1 else 1.0, std=0.2, generator=gen)
    weights.normal_(generator=gen)
    weights.copy_(weights.softmax(dim=-1))
    ids.random_(EXPERTS, generator=gen)
    ids[0, :4] = torch.tensor([2, -1, 2, EXPERTS], dtype=ids.dtype, device=device)
    routes[0, 1] = float("nan")
    weights[0, 1] = -float("inf")
    routes[0, 3] = float("inf")
    weights[0, 3] = float("nan")
    count.fill_(shape[0])
    output.fill_(float("nan"))
    return args


@pytest.mark.parametrize("finalizer", FINALIZERS)
@pytest.mark.parametrize("shape", [(1, 4, 4096), (17, 4, 97), (4096, 4, 96)])
def test_bound_and_functional_graph_replay(device, finalizer, shape):
    routes, norm, weights, ids, count, output = _random_routes(finalizer, shape, device)
    op = finalizer(routes, norm, weights, ids, count, output, eps=EPS, num_experts=EXPERTS)
    runtime = (routes, weights, ids, count)
    assert op() is output
    assert torch.equal(op(*runtime), output)
    bound_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(bound_graph):
        op()
    op.functional().functional()
    assert torch.equal(op.run(*runtime), output)
    functional_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(functional_graph):
        captured = op(*runtime)

    # Decreasing live counts let each replay poison more rows without replacing any storage.
    tokens = shape[0]
    for valid in (tokens + 9, tokens // 2, 0, -7):
        count.fill_(valid)
        inactive = max(valid, 0)
        routes[inactive:, ::2] = float("inf")
        routes[inactive:, 1::2] = float("nan")
        weights[inactive:, ::2] = float("nan")
        weights[inactive:, 1::2] = -float("inf")
        expected = route_reference(routes, norm, weights, ids, count)
        output.fill_(float("nan"))
        captured.fill_(float("nan"))
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        bound_graph.replay()
        functional_graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
        assert torch.equal(captured, output)
        assert torch.equal(op.run(*runtime), output)
        assert torch.equal(op(*runtime), output)
        assert not output[inactive:].count_nonzero()
        # Reciprocal square root approximations can straddle a BF16 rounding boundary.
        error = (output.float() - expected.float()).abs()
        assert error.max().item() <= 0.015625
        assert (error.norm() / expected.float().norm().clamp_min(1e-6)).item() < 0.001


@pytest.mark.parametrize("finalizer", FINALIZERS)
def test_runtime_rejection_preserves_output_and_allocation_count(device, finalizer):
    args = _random_routes(finalizer, (5, 4, 96), device)
    op = finalizer(*args, eps=EPS, num_experts=EXPERTS)
    saved = op().clone()
    for functional in (False, True):
        if functional:
            op.functional()
            with pytest.raises(ValueError, match="requires runtime route operands"):
                op()
        with pytest.raises(TypeError, match="all four runtime operands"):
            op(args[0], args[2], args[3])
        for invalid in invalid_runtime_operands(args):
            before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            for invoke in (op.run, op):
                with pytest.raises(ValueError):
                    invoke(*invalid)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
        assert torch.equal(args[-1], saved)
        assert torch.equal(op.run(args[0], *args[2:5]), saved)


@pytest.mark.parametrize("finalizer", FINALIZERS)
def test_runtime_rejects_misaligned_cuda_views(device, finalizer):
    from hyperflare_recipes.components import route_finalizer as rf

    routes, norm, weights, ids, count, output = _random_routes(finalizer, (5, 4, 96), device)
    assert isinstance(rf._launch_device_context(routes), torch.cuda.device)
    op = finalizer(routes, norm, weights, ids, count, output, eps=EPS, num_experts=EXPERTS).functional()
    misaligned_count = torch.tensor([0, 5], dtype=torch.int32, device=device)[1:2]
    assert misaligned_count.is_contiguous() and misaligned_count.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte alignment"):
        op.run(routes, weights, ids, misaligned_count)
    # Shifted contiguous routes, weights, and ids views (shape (5, 2, 96) / (5, 2)).
    r2, n2, w2, i2, c2, o2 = operands(finalizer, (5, 2, 96), device=device)
    r2.zero_()
    n2.zero_()
    w2.fill_(0.5)
    i2.zero_()
    c2.fill_(5)
    op2 = finalizer(r2, n2, w2, i2, c2, o2, eps=EPS, num_experts=EXPERTS).functional()
    w2_buf = torch.empty((6, 2), dtype=torch.float32, device=device)
    w2_buf[1:].copy_(w2)
    misaligned_weights = w2_buf[1:]
    assert misaligned_weights.is_contiguous() and misaligned_weights.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte alignment"):
        op2.run(r2, misaligned_weights, i2, c2)
    i2_buf = torch.empty((6, 2), dtype=torch.int32, device=device)
    i2_buf[1:].copy_(i2)
    misaligned_ids = i2_buf[1:]
    assert misaligned_ids.is_contiguous() and misaligned_ids.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte alignment"):
        op2.run(r2, w2, misaligned_ids, c2)
    r2_buf = torch.empty(r2.numel() + 2, dtype=torch.bfloat16, device=device)
    r2_buf[2:].view_as(r2).copy_(r2)
    misaligned_routes = r2_buf[2:].view_as(r2)
    assert misaligned_routes.is_contiguous() and misaligned_routes.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte alignment"):
        op2.run(misaligned_routes, w2, i2, c2)
