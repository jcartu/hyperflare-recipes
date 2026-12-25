# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, allocation and mutation checks for gated compression."""

import os

import pytest
import torch

from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay, traced_mutated_tensors
from tests.components.test_gated_compression import (
    commit,
    commit_case,
    guard_case,
    int64_boundary_case,
    launch_commit,
    launch_pool,
    missing_local_case,
    operands,
    pool,
    pool_case,
)
from tests.components.test_gated_compression_ptx import assert_evict_first

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host",
)


@pytest.mark.parametrize("ratio", [4, 128])
@pytest.mark.parametrize("shared", [False, True])
def test_pool_history_and_local_rows(ratio, shared):
    x, output, expected = pool_case("cuda", ratio, shared=shared)
    history = x.state_values.clone(), x.state_scores.clone()
    pool(x)
    torch.testing.assert_close(output, expected, rtol=2e-5, atol=1e-6)
    torch.testing.assert_close((x.state_values, x.state_scores), history, rtol=0, atol=0)
    assert x.output[[0, 2, 3, 5]].count_nonzero() == 0


@pytest.mark.parametrize("history,expected", [(3, 4.0), (0, 0.0)])
def test_missing_local_rows(history, expected):
    x = missing_local_case("cuda", history)
    pool(x)
    assert (x.output == expected).all()


def test_int64_boundary():
    x, expected, state = int64_boundary_case("cuda")
    pool(x)
    assert torch.equal(x.output, expected)
    commit(x)
    assert torch.equal(x.state_values, state)


@pytest.mark.parametrize("heads,dtype", [(None, torch.float32), (3, torch.bfloat16), (1, torch.float16)])
def test_commit_padded_partial_prefixes(heads, dtype):
    x, actual, expected = commit_case("cuda", heads=heads, dtype=dtype)
    commit(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_step5_bf16_to_fp8_cache():
    x, actual, expected = commit_case("cuda", heads=3, dtype=torch.bfloat16)
    actual = [t.to(torch.float8_e4m3fn) for t in actual]
    x.state_values, x.state_scores = (t[1:-1, :5, 2:272].view(4, 5, 3, 90) for t in actual)
    commit(x)
    for result, wanted in zip(actual, expected, strict=True):
        assert torch.equal(result.view(torch.uint8), wanted.to(result.dtype).view(torch.uint8))


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_commit_rejects_fp32_conversion(state_dtype):
    x = operands("cuda")
    x.state_values = x.state_values.to(state_dtype)
    x.state_scores = x.state_scores.to(state_dtype)
    with pytest.raises(ValueError, match="dtype"):
        commit(x)


def test_invalid_device_indices_preserve_guards():
    x, states, output, expected = guard_case("cuda")
    pool(x)
    commit(x)
    assert torch.equal(output, expected)
    assert all((state == -19).all() for state in states)
    x.metadata.query_start_loc[7] = len(x.values) - 1
    expected[10, 3:11] = 8
    pool(x)
    assert torch.equal(output, expected)


@pytest.mark.parametrize("tokens", [0, 3])
def test_empty_token_or_count_vectors(tokens):
    x = operands("cuda", tokens=tokens)
    x.state_values.fill_(4)
    x.state_scores.fill_(-7)
    if tokens == 0:
        pool(x)
    else:
        x.counts = x.counts[:0]
    commit(x)
    assert (x.state_values == 4).all() and (x.state_scores == -7).all()


@pytest.mark.parametrize("ratio", [4, 128])
def test_kernel_spills_and_eviction(ratio):
    x, _, _ = pool_case("cuda", ratio, head=512)
    x.output = torch.empty_strided(x.output.shape, x.output.stride(), device="cuda", dtype=torch.bfloat16)
    assert launch_pool(x).n_spills == 0
    x.counts.fill_(2)
    _assert_commit_spills_and_eviction(x)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_bf16_commit_spills_and_eviction(state_dtype):
    x, _, _ = commit_case("cuda", heads=3, dtype=torch.bfloat16)
    x.state_values = x.state_values.to(state_dtype)
    x.state_scores = x.state_scores.to(state_dtype)
    _assert_commit_spills_and_eviction(x)


def _assert_commit_spills_and_eviction(x):
    compiled = launch_commit(x)
    assert compiled.n_spills == 0
    assert_evict_first(compiled.asm["ptx"])


@pytest.mark.parametrize("run", [pool, commit])
def test_inductor_mutates_in_place_without_clones_and_replays(run):
    if run is pool:
        x, actual, expected = pool_case("cuda", 4, shared=True, head=128)
        targets, mutations = (x.output,), {"Output"}
        tolerance = dict(rtol=2e-5, atol=1e-6)
    else:
        x, actual, expected = commit_case("cuda", heads=3, dtype=torch.bfloat16)
        targets, mutations = (x.state_values, x.state_scores), {"StateValues", "StateScores"}
        tolerance = dict(rtol=0, atol=0)

    def step():
        run(x)

    def reset():
        for target in targets:
            target.fill_(-71 if run is pool else -99)

    assert traced_mutated_tensors(step) == [mutations]
    compiled = torch.compile(step, backend="inductor", fullgraph=True, dynamic=False)
    compiled()
    torch.testing.assert_close(actual, expected, **tolerance)
    reset()
    torch.cuda.synchronize()
    # Count allocation events, not just live bytes: even a temporary destination clone must fail.
    allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
    compiled()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
    torch.testing.assert_close(actual, expected, **tolerance)
    assert_cuda_graph_zero_alloc_replay(compiled, outputs=targets, reset=reset, check_determinism=True)
    torch.testing.assert_close(actual, expected, **tolerance)
