# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 spill and cache policy checks for gated compression."""

import os

import pytest
import triton.compiler
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.components.gated_compression import _commit, _pool

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="requires Triton JIT")


def assert_evict_first(ptx):
    for instruction in ("ld.global", "st.global"):
        count = sum(instruction in line and "evict_first" in line for line in ptx.splitlines())
        assert count >= 2, f"expected two evict_first {instruction} instructions, got {count}"


def _compile(kernel, signature, constants):
    signature.update(NUM_TOKENS="i64", NUM_REQUESTS="i64", STATE_SLOTS="i64")
    # n_spills requires a loaded CUDA module. Make the assembler enforce it offline.
    compiled = triton.compiler.compile(
        ASTSource(fn=kernel, signature=signature, constexprs=constants),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4, "enable_fp_fusion": kernel is not _pool,
                 "ptx_options": "--warn-on-spills --warning-as-error"},
    )
    assert compiled.asm["cubin"]
    return compiled.asm["ptx"]


def _strides(width, extent):
    return dict(SV_SLOT_STRIDE=(width + 5) * (extent + 1), SV_ROW_STRIDE=width + 5,
                SS_SLOT_STRIDE=(width + 11) * (extent + 2), SS_ROW_STRIDE=width + 11,
                V_STRIDE=width + 3, S_STRIDE=width + 7)


@pytest.mark.parametrize("width,extent", [(1024, 8), (512, 128), (1536, 1024)])
@pytest.mark.parametrize("src,state", [("*bf16", "*bf16"), ("*fp32", "*fp32"), ("*bf16", "*fp8e4nv")])
def test_commit_sm120_no_spills_and_evict_first(width, extent, src, state):
    signature = dict(Values=src, Scores=src, StateValues=state, StateScores=state,
                     Starts="*i64", Begins="*i32", Counts="*i32", StateRows="*i64")
    constants = dict(**_strides(width, extent), WIDTH=width, EXTENT=extent, BLOCK=256)
    assert_evict_first(_compile(_commit, signature, constants))


@pytest.mark.parametrize("ratio,head", [(4, 128), (4, 512), (128, 512)])
def test_pool_sm120_no_spills(ratio, head):
    signature = dict(Values="*fp32", Scores="*fp32", Ape="*fp32", StateValues="*fp32", StateScores="*fp32",
                     Requests="*i64", Positions="*i64", Starts="*i64", Begins="*i32", StateRows="*i64", Output="*bf16")
    factor = 2 if ratio == 4 else 1
    width = head * factor
    constants = dict(**_strides(width, ratio * factor), APE_STRIDE=width + 13, OUT_STRIDE=head + 9,
                     HEAD=head, RATIO=ratio, OVERLAP=ratio == 4, BLOCK=32)
    _compile(_pool, signature, constants)
