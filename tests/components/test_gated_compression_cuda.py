# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, allocation and mutation checks for gated compression."""

import os

import pytest
import torch

from hyperflare_recipes.components.gated_compression import commit_gated
from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay, traced_mutated_tensors
from tests.components.test_gated_compression import (
    commit,
    commit_case,
    guard_case,
    int64_boundary_case,
    int64_wrap_and_negative_begin_case,
    launch_commit,
    launch_pool,
    missing_local_case,
    operands,
    pool,
    pool_case,
    shared_backing_commit_case,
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


def test_int64_wrap_and_negative_begin():
    x, expected_output, expected_state = int64_wrap_and_negative_begin_case("cuda")
    pool(x)
    assert torch.equal(x.output, expected_output)
    commit(x)
    assert torch.equal(x.state_values, expected_state)
    assert torch.equal(x.state_scores, expected_state)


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


def test_inductor_and_compile_forward_commit_shared_backing_replays():
    from ignition.preparation.compilation import compile_forward

    x, actual, expected = shared_backing_commit_case("cuda", heads=3, dtype=torch.bfloat16)
    targets = (x.state_values, x.state_scores)

    def step():
        commit(x)

    def reset():
        actual.fill_(-99)

    assert traced_mutated_tensors(step) == [{"StateValues", "StateScores"}]
    reset()
    compiled = torch.compile(step, backend="inductor", fullgraph=True, dynamic=False)
    compiled()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert_cuda_graph_zero_alloc_replay(compiled, outputs=targets, reset=reset, check_determinism=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    reset()
    lowered = compile_forward(step)
    lowered()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert_cuda_graph_zero_alloc_replay(lowered, outputs=targets, reset=reset, check_determinism=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Verify compiled Inductor commit_gated keeps caller pointers, runs without recompiling,
    # rejects overlaps against both anchor (state_values) and non-anchor (state_scores) before writing.
    x_rt, backing_rt, _ = shared_backing_commit_case("cuda", heads=3, dtype=torch.bfloat16)
    backing_rt_clean = torch.zeros_like(backing_rt)
    vals_clean = backing_rt_clean[1:5, 0, 2:272]
    scs_clean = backing_rt_clean[1:5, 6, 2:272]
    vals_clean.copy_(x_rt.values[:4])
    scs_clean.copy_(x_rt.scores[:4])
    alias_sv_only = backing_rt[1:5, 0, 2:272]
    alias_ss_only = backing_rt[1:5, 6, 2:272]
    overlap_scores = backing_rt[1:-1, 1:6, 2:272].view(4, 5, 3, 90)
    assert alias_sv_only.shape == vals_clean.shape and alias_sv_only.stride() == vals_clean.stride()
    assert alias_ss_only.shape == scs_clean.shape and alias_ss_only.stride() == scs_clean.stride()
    assert alias_sv_only.untyped_storage().data_ptr() == backing_rt.untyped_storage().data_ptr()
    assert alias_ss_only.untyped_storage().data_ptr() == backing_rt.untyped_storage().data_ptr()

    m_rt = operands("cuda", tokens=4, requests=1, ratio=8, head=270).metadata
    m_rt.starts.fill_(0)
    m_rt.query_start_loc.copy_(torch.tensor([0, 4], device="cuda", dtype=m_rt.query_start_loc.dtype))
    m_rt.state_rows.fill_(1)
    counts_rt = torch.tensor([4], device="cuda", dtype=torch.int32)

    compiled_shared = torch.compile(
        lambda sv, ss, vals, scs: commit_gated(vals, scs, sv, ss, m_rt, counts_rt),
        backend="inductor",
        fullgraph=True,
        dynamic=False,
    )
    backing_rt.fill_(-99)
    compiled_shared(x_rt.state_values, x_rt.state_scores, vals_clean, scs_clean)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for bad_vals, bad_scs in ((alias_sv_only, scs_clean), (vals_clean, alias_ss_only)):
            backing_rt.fill_(-99)
            snapshot = backing_rt.clone()
            with pytest.raises(ValueError, match="overlap"):
                compiled_shared(x_rt.state_values, x_rt.state_scores, bad_vals, bad_scs)
            assert torch.equal(backing_rt, snapshot)

    compiled_sep = torch.compile(
        lambda sv, ss, vals, scs: commit_gated(vals, scs, sv, ss, m_rt, counts_rt),
        backend="inductor",
        fullgraph=True,
        dynamic=False,
    )
    sep_backing_v = torch.full_like(backing_rt, -99)
    sep_backing_s = torch.full_like(backing_rt, -99)
    sep_sv = sep_backing_v[1:-1, 0:5, 2:272].view(4, 5, 3, 90)
    sep_ss = sep_backing_s[1:-1, 6:11, 2:272].view(4, 5, 3, 90)
    compiled_sep(sep_sv, sep_ss, vals_clean, scs_clean)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for bad_ss, bad_vals, bad_scs in (
            (overlap_scores, vals_clean, scs_clean),
            (x_rt.state_scores, alias_sv_only, scs_clean),
            (x_rt.state_scores, vals_clean, alias_ss_only),
        ):
            backing_rt.fill_(-99)
            snapshot = backing_rt.clone()
            with pytest.raises(ValueError, match="overlap"):
                compiled_sep(x_rt.state_values, bad_ss, bad_vals, bad_scs)
            assert torch.equal(backing_rt, snapshot)
