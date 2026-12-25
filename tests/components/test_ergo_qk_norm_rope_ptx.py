# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX/TTIR, contract, overlap, device-scoping, and compile tests for ergo_qk_norm_rope."""

from __future__ import annotations

import contextlib
import os
import pathlib
import random
import re
import subprocess
import tempfile

import pytest
import torch
import triton
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from hyperflare_recipes.components import ergo_qk_norm_rope as eq

_I32_ADDPTR_RE = re.compile(
    r"tt\.addptr\b[^\n]*:\s*(?:tensor<[^>]*!tt\.ptr<[^>]+>>|!tt\.ptr<[^>]+>),\s*(?:tensor<[^>]*i32>|i32\b)"
)


def _ptxas_blackwell() -> pathlib.Path:
    return pathlib.Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "ptxas-blackwell"


def _kernel_specs(stride_ty: str, *, use_inv_freq: bool, block_t: int, cache_ty: str):
    cs_ty = "*fp64" if use_inv_freq else "*fp32"
    return [
        (
            eq._ergo_qk_norm_rope_kernel,
            {
                "qkv_ptr": "*bf16", "qkv_stride": stride_ty, "positions_ptr": "*i64",
                "q_weight_ptr": "*fp32", "k_weight_ptr": "*fp32",
                "cos_sin_ptr": cs_ty, "cos_sin_stride": stride_ty, "cos_sin_rows": stride_ty,
                "q_out_ptr": "*bf16", "q_out_stride": stride_ty,
                "k_out_ptr": "*bf16", "k_out_stride": stride_ty,
                "v_out_ptr": "*bf16", "v_out_stride": stride_ty, "num_tokens": stride_ty,
            },
            {
                "eps": 1e-6, "NUM_Q_HEADS": 32, "NUM_KV_HEADS": 4, "HEAD_DIM": 128,
                "APPLY_ROPE": True, "USE_INV_FREQ": use_inv_freq, "BLOCK_T": block_t,
            },
            {"num_warps": 4, "enable_fp_fusion": False},
            4,
        ),
        (
            eq._ergo_qk_norm_rope_scatter_kernel,
            {
                "qkv_ptr": "*bf16", "qkv_stride": stride_ty, "positions_ptr": "*i64",
                "q_weight_ptr": "*fp32", "k_weight_ptr": "*fp32",
                "cos_sin_ptr": cs_ty, "cos_sin_stride": stride_ty, "cos_sin_rows": stride_ty,
                "q_out_ptr": "*bf16", "q_out_stride": stride_ty,
                "k_cache_ptr": cache_ty, "k_cache_s0": stride_ty, "k_cache_s1": stride_ty, "k_cache_s2": stride_ty,
                "v_cache_ptr": cache_ty, "v_cache_s0": stride_ty, "v_cache_s1": stride_ty, "v_cache_s2": stride_ty,
                "cache_slots_ptr": "*i64", "cache_capacity": stride_ty, "num_tokens": stride_ty,
            },
            {
                "eps": 1e-6, "NUM_Q_HEADS": 32, "NUM_KV_HEADS": 4, "HEAD_DIM": 128,
                "APPLY_ROPE": True, "USE_INV_FREQ": use_inv_freq, "CACHE_PAGE_SIZE": 64, "BLOCK_T": block_t,
            },
            {"num_warps": 4, "enable_fp_fusion": False},
            4,
        ),
        (
            eq._ergo_qk_norm_rope_scatter_out_kernel,
            {
                "qkv_ptr": "*bf16", "qkv_stride": stride_ty, "positions_ptr": "*i64",
                "q_weight_ptr": "*fp32", "k_weight_ptr": "*fp32",
                "cos_sin_ptr": cs_ty, "cos_sin_stride": stride_ty, "cos_sin_rows": stride_ty,
                "q_out_ptr": "*bf16", "q_out_stride": stride_ty,
                "k_out_ptr": "*bf16", "k_out_stride": stride_ty,
                "v_out_ptr": "*bf16", "v_out_stride": stride_ty,
                "k_cache_ptr": cache_ty, "k_cache_s0": stride_ty, "k_cache_s1": stride_ty, "k_cache_s2": stride_ty,
                "v_cache_ptr": cache_ty, "v_cache_s0": stride_ty, "v_cache_s1": stride_ty, "v_cache_s2": stride_ty,
                "cache_slots_ptr": "*i64", "cache_capacity": stride_ty, "num_tokens": stride_ty,
            },
            {
                "eps": 1e-6, "NUM_Q_HEADS": 32, "NUM_KV_HEADS": 4, "HEAD_DIM": 128,
                "APPLY_ROPE": True, "USE_INV_FREQ": use_inv_freq, "CACHE_PAGE_SIZE": 64,
                "WRITE_K_OUT": True, "WRITE_V_OUT": True, "BLOCK_T": block_t,
            },
            {"num_warps": 4, "enable_fp_fusion": False},
            4,
        ),
        (
            eq._dspark_rms_norm_kernel,
            {
                "x_ptr": "*bf16", "x_stride": stride_ty, "w_ptr": "*bf16",
                "out_ptr": "*bf16", "out_stride": stride_ty, "num_rows": stride_ty,
            },
            {"eps": 1e-6, "HIDDEN": 4096, "BLOCK_H": 2048},
            {"num_warps": 8},
            0,
        ),
        (
            eq._dspark_qk_norm_neox_rope_kernel,
            {
                "qkv_ptr": "*bf16", "qkv_stride": stride_ty, "positions_ptr": "*i64",
                "q_weight_ptr": "*bf16", "k_weight_ptr": "*bf16", "inv_freq_ptr": "*fp64",
                "q_out_ptr": "*bf16", "q_out_stride": stride_ty,
                "k_out_ptr": "*bf16", "k_out_stride": stride_ty,
                "v_out_ptr": "*bf16", "v_out_stride": stride_ty, "num_tokens": stride_ty,
            },
            {"eps": 1e-6, "NUM_Q_HEADS": 32, "NUM_KV_HEADS": 4, "HEAD_DIM": 128, "BLOCK_T": block_t},
            {"num_warps": 4, "enable_fp_fusion": False},
            4,
        ),
        (
            eq._dspark_context_kv_norm_rope_write_5l_kernel,
            {
                "kv_ptr": "*bf16", "kv_tok_stride": stride_ty, "kv_layer_stride": stride_ty,
                "key_norms_ptr": "*bf16", "key_norms_stride": stride_ty, "inv_freq_ptr": "*fp64",
                "positions_ptr": "*i64", "slots_ptr": "*i64",
                "k0_ptr": "*bf16", "v0_ptr": "*bf16", "k1_ptr": "*bf16", "v1_ptr": "*bf16",
                "k2_ptr": "*bf16", "v2_ptr": "*bf16", "k3_ptr": "*bf16", "v3_ptr": "*bf16",
                "k4_ptr": "*bf16", "v4_ptr": "*bf16",
                "cache_slot_stride": stride_ty, "cache_capacity": stride_ty, "num_tokens": stride_ty,
            },
            {"eps": 1e-6, "NUM_KV_HEADS": 4, "HEAD_DIM": 128, "BLOCK_T": block_t},
            {"num_warps": 4, "enable_fp_fusion": False},
            4,
        ),
    ]


def test_i32_addptr_regex_positive_controls():
    scalar_ir = "%0 = tt.addptr %ptr, %off : !tt.ptr<bf16>, i32"
    tensor_ir = "%1 = tt.addptr %ptrs, %offs : tensor<4x64x!tt.ptr<bf16>>, tensor<4x64xi32>"
    ok_scalar = "%2 = tt.addptr %ptr, %off : !tt.ptr<bf16>, i64"
    ok_tensor = "%3 = tt.addptr %ptrs, %offs : tensor<4x64x!tt.ptr<bf16>>, tensor<4x64xi64>"
    assert _I32_ADDPTR_RE.search(scalar_ir) is not None
    assert _I32_ADDPTR_RE.search(tensor_ir) is not None
    assert _I32_ADDPTR_RE.search(ok_scalar) is None
    assert _I32_ADDPTR_RE.search(ok_tensor) is None


@pytest.mark.parametrize(
    ("stride_ty", "use_inv_freq", "block_t", "cache_ty"),
    [
        ("i32", False, 4, "*bf16"),
        ("i64", False, 16, "*fp8e4nv"),
        ("i32", True, 16, "*fp8e4nv"),
        ("i64", True, 4, "*bf16"),
    ],
)
def test_ergo_qk_norm_rope_kernels_sm120_ptx_emit_evict_first(
    stride_ty: str, use_inv_freq: bool, block_t: int, cache_ty: str
):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    target = GPUTarget("cuda", 120, 32)
    ptxas = _ptxas_blackwell()
    assert ptxas.exists(), f"expected Triton bundled ptxas-blackwell at {ptxas}"
    for fn, sig, consts, opts, min_evict_loads in _kernel_specs(
        stride_ty, use_inv_freq=use_inv_freq, block_t=block_t, cache_ty=cache_ty
    ):
        compiled = triton_compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts),
            target=target,
            options=opts,
        )
        ttir = compiled.asm["ttir"]
        ptx = compiled.asm["ptx"]
        assert "tt.addptr" in ttir, fn.__name__
        assert _I32_ADDPTR_RE.search(ttir) is None, f"{fn.__name__} emitted 32-bit tt.addptr"
        evict_loads = [line for line in ptx.splitlines() if "evict_first" in line and "ld.global" in line]
        assert len(evict_loads) >= min_evict_loads, f"{fn.__name__}: expected >={min_evict_loads} evict_first loads, got {len(evict_loads)}"
        assert not any("evict_first" in line and "st.global" in line for line in ptx.splitlines()), fn.__name__
        with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as fp:
            fp.write(ptx)
            fp.flush()
            cubin = fp.name + ".cubin"
            try:
                res = subprocess.run(
                    [str(ptxas), "-arch=sm_120a", "--warn-on-spills", "--warning-as-error", fp.name, "-o", cubin],
                    capture_output=True,
                    text=True,
                )
                assert res.returncode == 0, f"{fn.__name__} ptxas error:\n{res.stdout}\n{res.stderr}"
            finally:
                pathlib.Path(cubin).unlink(missing_ok=True)


def test_precompute_ergo_contracts():
    inv = eq.precompute_ergo_inv_freq(head_dim=128, rope_theta=1_000_000.0, device="cpu")
    assert inv.shape == (64,) and inv.dtype == torch.float64 and inv.is_contiguous()
    cs = eq.precompute_ergo_cos_sin(0, head_dim=128, rope_theta=1_000_000.0, device="cpu")
    assert cs.shape == (0, 128) and cs.dtype == torch.float32
    cs8 = eq.precompute_ergo_cos_sin(8, head_dim=128, rope_theta=1_000_000.0, device="cpu")
    assert cs8.shape == (8, 128) and cs8.dtype == torch.float32 and cs8.is_contiguous()

    for bad_hd in (True, False, 0, -2, 3, 127):
        with pytest.raises(ValueError):
            eq.precompute_ergo_inv_freq(head_dim=bad_hd, device="cpu")
    for bad_theta in (True, 0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            eq.precompute_ergo_inv_freq(head_dim=128, rope_theta=bad_theta, device="cpu")
    for bad_mp in (True, -1):
        with pytest.raises(ValueError):
            eq.precompute_ergo_cos_sin(bad_mp, head_dim=128, device="cpu")


def test_exact_strided_overlap_solver_fuzz_and_multi_dim_layouts():
    rng = random.Random(2026)
    for _ in range(1500):
        m = rng.randint(2, 50)
        a = rng.randint(0, m - 1)
        lo = rng.randint(0, m - 1)
        hi = rng.randint(lo, m - 1)
        n = rng.randint(0, 60)
        expected = any(lo <= (a * x) % m <= hi for x in range(n + 1))
        assert eq._exists_mod_in_range(a, m, lo, hi, n) == expected

    for _ in range(1500):
        s0 = rng.randint(1, 20)
        s1 = rng.randint(1, 20)
        lo0 = rng.randint(-8, 4)
        hi0 = lo0 + rng.randint(0, 12)
        lo1 = rng.randint(-8, 4)
        hi1 = lo1 + rng.randint(0, 12)
        t_lo = rng.randint(-120, 120)
        t_hi = t_lo + rng.randint(0, 25)
        expected = any(
            t_lo <= s0 * x0 + s1 * x1 <= t_hi
            for x0 in range(lo0, hi0 + 1)
            for x1 in range(lo1, hi1 + 1)
        )
        assert eq._exists_2term_in_range(s0, lo0, hi0, s1, lo1, hi1, t_lo, t_hi) == expected

    # Interleaved K/V in shared reserved_backing (1 outer dim)
    slots, window, hkv, d = 8, 16, 2, 128
    region_bytes = window * hkv * d
    row_bytes = 4 * region_bytes
    backing = torch.empty((slots, row_bytes), dtype=torch.uint8)
    k_cache = backing[:, 0:region_bytes].view(torch.float8_e4m3fn).view(slots, window, hkv, d)
    v_cache = backing[:, region_bytes : 2 * region_bytes].view(torch.float8_e4m3fn).view(slots, window, hkv, d)
    assert not eq._tensors_overlap(k_cache, v_cache)
    v_overlap = backing[:, region_bytes - 1 : 2 * region_bytes - 1].view(torch.float8_e4m3fn).view(slots, window, hkv, d)
    assert eq._tensors_overlap(k_cache, v_overlap)

    # Disjoint 2-outer-dim K/V layout: shape (2, 2, 1, 128), strides (640, 256, 128, 1), offsets 0 vs 128
    buf = torch.empty((4096,), dtype=torch.bfloat16)
    k_2d_outer = buf.as_strided((2, 2, 1, 128), (640, 256, 128, 1), storage_offset=0)
    v_2d_outer = buf.as_strided((2, 2, 1, 128), (640, 256, 128, 1), storage_offset=128)
    assert not eq._tensors_overlap(k_2d_outer, v_2d_outer)
    v_2d_overlap = buf.as_strided((2, 2, 1, 128), (640, 256, 128, 1), storage_offset=127)
    assert eq._tensors_overlap(k_2d_outer, v_2d_overlap)

    # Direct brute-force differential fuzzing of _linear_range_feasible() across 2-, 3-, and 4-term systems
    for n_terms in (2, 3, 4):
        for _ in range(400):
            terms = []
            for _ in range(n_terms):
                s = rng.randint(1, 15)
                lo = rng.randint(-4, 2)
                hi = lo + rng.randint(0, 4)
                terms.append((s, lo, hi))
            t_lo = rng.randint(-50, 50)
            t_hi = t_lo + rng.randint(0, 15)

            def _bf(idx: int, acc: int) -> bool:
                if idx == len(terms):
                    return t_lo <= acc <= t_hi
                s_i, l_i, h_i = terms[idx]
                return any(_bf(idx + 1, acc + s_i * v) for v in range(l_i, h_i + 1))

            assert eq._linear_range_feasible(terms, t_lo, t_hi) == _bf(0, 0)

    # Exact self-overlap: (2, 3, 1, 128) strides (384, 256, 128, 1) has 6 disjoint 128-element blocks
    disjoint_self = buf.as_strided((2, 3, 1, 128), (384, 256, 128, 1), storage_offset=0)
    eq._has_self_overlap_concrete(disjoint_self, "disjoint_self")
    bad_self = buf.as_strided((2, 3, 1, 128), (256, 256, 128, 1), storage_offset=0)
    with pytest.raises(ValueError, match="self-overlapping"):
        eq._has_self_overlap_concrete(bad_self, "bad_self")
    # Partial 64-element self-overlap when tightening fixes first term: (2, 3, 1, 128) strides (320, 256, 128, 1)
    partial_bad_self = buf.as_strided((2, 3, 1, 128), (320, 256, 128, 1), storage_offset=0)
    with pytest.raises(ValueError, match="self-overlapping"):
        eq._has_self_overlap_concrete(partial_bad_self, "partial_bad_self")
    # Cross-output 3-term alias: q_out[1, 0] and k_cache[2, 2, 0] both occupy [1792, 1919]
    q_alias = buf.as_strided((2, 1, 128), (640, 128, 1), storage_offset=1152)
    k_alias = buf.as_strided((3, 3, 1, 128), (512, 384, 128, 1), storage_offset=0)
    assert eq._tensors_overlap(q_alias, k_alias)

    # Real FunctionalTensor wrapper around overlapping concrete storage is still detected
    base_real = torch.empty((1024,), dtype=torch.bfloat16)
    a_real = base_real[:512].view(2, 2, 128)
    b_real = base_real[256:768].view(2, 2, 128)
    with FunctionalTensorMode():
        a_func = FunctionalTensor.to_functional(a_real)
        b_func = FunctionalTensor.to_functional(b_real)
        assert eq._tensors_overlap(a_func, b_func)


def test_ergo_qk_norm_rope_contracts_under_fake_cuda():
    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        t, hq, hkv, d = 4, 4, 2, 128
        cols = (hq + 2 * hkv) * d
        qkv = torch.empty((t, cols), dtype=torch.bfloat16, device=dev)
        qw = torch.empty((d,), dtype=torch.float32, device=dev)
        kw = torch.empty((d,), dtype=torch.float32, device=dev)
        pos = torch.empty((t,), dtype=torch.int64, device=dev)
        cs = torch.empty((16, d), dtype=torch.float32, device=dev)
        inv = torch.empty((d // 2,), dtype=torch.float64, device=dev)

        with pytest.raises(TypeError):
            eq.ergo_qk_norm_rope("not_a_tensor", q_weight=qw, k_weight=kw, num_q_heads=hq, num_kv_heads=hkv)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="CUDA"):
            eq.ergo_qk_norm_rope(
                torch.empty((t, cols), dtype=torch.bfloat16, device="cpu"),
                q_weight=qw.cpu(),
                k_weight=kw.cpu(),
                num_q_heads=hq,
                num_kv_heads=hkv,
            )
        with pytest.raises(ValueError, match="num_q_heads"):
            eq.ergo_qk_norm_rope(qkv, q_weight=qw, k_weight=kw, num_q_heads=True, num_kv_heads=hkv)
        with pytest.raises(ValueError, match="eps"):
            eq.ergo_qk_norm_rope(qkv, q_weight=qw, k_weight=kw, num_q_heads=hq, num_kv_heads=hkv, eps=0.0)
        with pytest.raises(ValueError, match="eps"):
            eq.ergo_qk_norm_rope(qkv, q_weight=qw, k_weight=kw, num_q_heads=hq, num_kv_heads=hkv, eps=float("nan"))
        with pytest.raises(ValueError, match="head_dim"):
            eq.ergo_qk_norm_rope(
                torch.empty((t, hq + 2 * hkv), dtype=torch.bfloat16, device=dev),
                q_weight=torch.empty((1,), dtype=torch.float32, device=dev),
                k_weight=torch.empty((1,), dtype=torch.float32, device=dev),
                num_q_heads=hq,
                num_kv_heads=hkv,
            )

        with pytest.raises(ValueError, match="unit stride"):
            eq.ergo_qk_norm_rope(
                qkv,
                q_weight=torch.empty((2 * d,), dtype=torch.float32, device=dev)[::2],
                k_weight=kw,
                num_q_heads=hq,
                num_kv_heads=hkv,
            )
        with pytest.raises(ValueError, match="unit stride"):
            eq.ergo_qk_norm_rope(
                qkv,
                q_weight=qw,
                k_weight=kw,
                num_q_heads=hq,
                num_kv_heads=hkv,
                positions=torch.empty((2 * t,), dtype=torch.int64, device=dev)[::2],
                cos_sin_cache=cs,
            )
        with pytest.raises(ValueError, match="int64 or int32"):
            eq.ergo_qk_norm_rope(
                qkv,
                q_weight=qw,
                k_weight=kw,
                num_q_heads=hq,
                num_kv_heads=hkv,
                positions=torch.empty((t,), dtype=torch.float32, device=dev),
                cos_sin_cache=cs,
            )
        with pytest.raises(ValueError, match="unit stride"):
            eq.ergo_qk_norm_rope(
                qkv,
                q_weight=qw,
                k_weight=kw,
                num_q_heads=hq,
                num_kv_heads=hkv,
                positions=pos,
                cos_sin_cache=torch.empty((d,), dtype=torch.float64, device=dev)[::2],
            )
        with pytest.raises(ValueError, match="at least 1 row"):
            eq.ergo_qk_norm_rope(
                qkv,
                q_weight=qw,
                k_weight=kw,
                num_q_heads=hq,
                num_kv_heads=hkv,
                positions=pos,
                cos_sin_cache=torch.empty((0, d), dtype=torch.float32, device=dev),
            )
        with pytest.raises(ValueError, match="unit inner stride"):
            eq.ergo_qk_norm_rope(
                qkv,
                q_weight=qw,
                k_weight=kw,
                num_q_heads=hq,
                num_kv_heads=hkv,
                positions=pos,
                cos_sin_cache=torch.empty((16, 2 * d), dtype=torch.float32, device=dev)[:, ::2],
            )

        with pytest.raises(ValueError, match="dtype"):
            eq.ergo_qk_norm_rope(
                qkv,
                q_weight=qw,
                k_weight=kw,
                num_q_heads=hq,
                num_kv_heads=hkv,
                q_out=torch.empty((t, hq, d), dtype=torch.float32, device=dev),
            )
        with pytest.raises(ValueError, match="contiguous"):
            eq.ergo_qk_norm_rope(
                qkv,
                q_weight=qw,
                k_weight=kw,
                num_q_heads=hq,
                num_kv_heads=hkv,
                q_out=torch.empty((t, hq, 2 * d), dtype=torch.bfloat16, device=dev)[:, :, ::2],
            )
        with pytest.raises(ValueError, match="row self-overlap|broadcast"):
            eq.ergo_qk_norm_rope(
                qkv,
                q_weight=qw,
                k_weight=kw,
                num_q_heads=hq,
                num_kv_heads=hkv,
                q_out=torch.empty((1, hq, d), dtype=torch.bfloat16, device=dev).expand(t, hq, d),
            )
        with pytest.raises(ValueError, match="row self-overlap|self-overlapping"):
            eq.ergo_qk_norm_rope(
                qkv,
                q_weight=qw,
                k_weight=kw,
                num_q_heads=hq,
                num_kv_heads=hkv,
                q_out=torch.empty((t * hq * d,), dtype=torch.bfloat16, device=dev).as_strided(
                    (t, hq, d), (d, d, 1)
                ),
            )
        with pytest.raises(ValueError, match="gridDim.y"):
            eq.ergo_qk_norm_rope(
                torch.empty((1, 70_000 * d), dtype=torch.bfloat16, device=dev),
                q_weight=qw,
                k_weight=kw,
                num_q_heads=60_000,
                num_kv_heads=5_000,
            )
        with pytest.raises(ValueError, match="grid_x"):
            eq.ergo_qk_norm_rope(
                torch.empty((16 * (2**31), cols), dtype=torch.bfloat16, device=dev),
                q_weight=qw,
                k_weight=kw,
                num_q_heads=hq,
                num_kv_heads=hkv,
            )
        with pytest.raises(ValueError, match="lazy negated"):
            eq.ergo_qk_norm_rope(torch._neg_view(qkv), q_weight=qw, k_weight=kw, num_q_heads=hq, num_kv_heads=hkv)

        q0, k0, v0 = eq.ergo_qk_norm_rope(
            torch.empty((0, cols), dtype=torch.bfloat16, device=dev),
            q_weight=qw,
            k_weight=kw,
            num_q_heads=hq,
            num_kv_heads=hkv,
            positions=torch.empty((0,), dtype=torch.int64, device=dev),
            cos_sin_cache=inv,
        )
        assert q0.shape == (0, hq, d) and k0 is not None and v0 is not None
        assert k0.shape == (0, hkv, d) and v0.shape == (0, hkv, d)


def test_dspark_contracts_under_fake_cuda():
    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        t, hidden, hq, hkv, d = 4, 256, 4, 2, 128

        x = torch.empty((t, hidden), dtype=torch.bfloat16, device=dev)
        w_bf16 = torch.empty((hidden,), dtype=torch.bfloat16, device=dev)
        with pytest.raises(ValueError, match="CUDA"):
            eq.dspark_rms_norm(torch.empty((t, hidden), dtype=torch.bfloat16), torch.empty((hidden,), dtype=torch.bfloat16), 1e-6)
        with pytest.raises(ValueError, match="unit inner stride"):
            eq.dspark_rms_norm(torch.empty((hidden, t), dtype=torch.bfloat16, device=dev).t(), w_bf16, 1e-6)
        with pytest.raises(ValueError, match="hidden"):
            eq.dspark_rms_norm(torch.empty((t, 0), dtype=torch.bfloat16, device=dev), torch.empty((0,), dtype=torch.bfloat16, device=dev), 1e-6)
        with pytest.raises(ValueError, match="eps"):
            eq.dspark_rms_norm(x, w_bf16, 0.0)
        with pytest.raises(ValueError, match="grid_x"):
            eq.dspark_rms_norm(torch.empty((2**31, hidden), dtype=torch.bfloat16, device=dev), w_bf16, 1e-6)
        out0 = eq.dspark_rms_norm(torch.empty((0, hidden), dtype=torch.bfloat16, device=dev), w_bf16, 1e-6)
        assert out0.shape == (0, hidden) and out0.dtype == torch.bfloat16

        cols = (hq + 2 * hkv) * d
        qkv = torch.empty((t, cols), dtype=torch.bfloat16, device=dev)
        qw_bf16 = torch.empty((d,), dtype=torch.bfloat16, device=dev)
        kw_fp32 = torch.empty((d,), dtype=torch.float32, device=dev)
        inv = torch.empty((d // 2,), dtype=torch.float64, device=dev)
        pos = torch.empty((t,), dtype=torch.int64, device=dev)
        with pytest.raises(ValueError, match="share dtype"):
            eq.dspark_qk_norm_neox_rope(
                qkv, q_weight=qw_bf16, k_weight=kw_fp32, inv_freq=inv, positions=pos,
                num_q_heads=hq, num_kv_heads=hkv, eps=1e-6,
            )
        with pytest.raises(ValueError, match="power of two"):
            eq.dspark_qk_norm_neox_rope(
                torch.empty((t, (hq + 2 * hkv) * 96), dtype=torch.bfloat16, device=dev),
                q_weight=torch.empty((96,), dtype=torch.bfloat16, device=dev),
                k_weight=torch.empty((96,), dtype=torch.bfloat16, device=dev),
                inv_freq=torch.empty((48,), dtype=torch.float64, device=dev),
                positions=pos,
                num_q_heads=hq,
                num_kv_heads=hkv,
                eps=1e-6,
            )

        width = hkv * d
        kv = torch.empty((t, 5 * 2 * width), dtype=torch.bfloat16, device=dev)
        key_norms = torch.empty((5, d), dtype=torch.bfloat16, device=dev)
        slots = torch.empty((t,), dtype=torch.int64, device=dev)
        ks = tuple(torch.empty((2, 16, hkv, d), dtype=torch.bfloat16, device=dev) for _ in range(5))
        vs = tuple(torch.empty((2, 16, hkv, d), dtype=torch.bfloat16, device=dev) for _ in range(5))
        with pytest.raises(ValueError, match="gridDim.y"):
            eq.dspark_context_kv_norm_rope_write_5l(
                torch.empty((t, 5 * 2 * 7000 * d), dtype=torch.bfloat16, device=dev),
                key_norms=key_norms, inv_freq=inv, positions=pos, slots=slots,
                k_caches=ks, v_caches=vs, num_kv_heads=7000, head_dim=d,
            )
        bad_vs_cap = (*vs[:4], torch.empty((3, 16, hkv, d), dtype=torch.bfloat16, device=dev))
        with pytest.raises(ValueError, match="slot capacity"):
            eq.dspark_context_kv_norm_rope_write_5l(
                kv, key_norms=key_norms, inv_freq=inv, positions=pos, slots=slots,
                k_caches=ks, v_caches=bad_vs_cap, num_kv_heads=hkv, head_dim=d,
            )
        padded_v4 = torch.empty((32, width + 64), dtype=torch.bfloat16, device=dev)[:, :width]
        bad_vs_stride = (*vs[:4], padded_v4)
        with pytest.raises(ValueError, match="slot stride"):
            eq.dspark_context_kv_norm_rope_write_5l(
                kv, key_norms=key_norms, inv_freq=inv, positions=pos, slots=slots,
                k_caches=ks, v_caches=bad_vs_stride, num_kv_heads=hkv, head_dim=d,
            )
        bad_ks_dtype = (*ks[:4], torch.empty((2, 16, hkv, d), dtype=torch.float8_e4m3fn, device=dev))
        with pytest.raises(ValueError, match="BF16"):
            eq.dspark_context_kv_norm_rope_write_5l(
                kv, key_norms=key_norms, inv_freq=inv, positions=pos, slots=slots,
                k_caches=bad_ks_dtype, v_caches=vs, num_kv_heads=hkv, head_dim=d,
            )
        # Singleton page_size=1 layout with stride(0)=320 != stride(1)=256 is accepted with slot_stride=320
        cap1, stride1 = eq._validate_dspark_5l_cache(
            torch.empty((8 * 320,), dtype=torch.bfloat16, device=dev).as_strided((8, 1, hkv, d), (320, 256, d, 1)),
            name="k_singleton",
            num_kv_heads=hkv,
            head_dim=d,
            device=dev,
        )
        assert cap1 == 8 and stride1 == 320

        eq.dspark_context_kv_norm_rope_write_5l(
            torch.empty((0, 5 * 2 * width), dtype=torch.bfloat16, device=dev),
            key_norms=key_norms, inv_freq=inv, positions=torch.empty((0,), dtype=torch.int64, device=dev),
            slots=torch.empty((0,), dtype=torch.int64, device=dev),
            k_caches=ks, v_caches=vs, num_kv_heads=hkv, head_dim=d,
        )


def test_heterogeneous_fake_mode_rejected():
    m1 = FakeTensorMode()
    m2 = FakeTensorMode()
    with m1:
        qkv = torch.empty((2, 8 * 128), dtype=torch.bfloat16, device="cuda")
        qw = torch.empty((128,), dtype=torch.float32, device="cuda")
    with m2:
        kw = torch.empty((128,), dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="FakeTensorMode"):
        eq.ergo_qk_norm_rope(qkv, q_weight=qw, k_weight=kw, num_q_heads=4, num_kv_heads=2)


def test_launch_device_context_fake_functional_and_unavailable_cuda(monkeypatch):
    with FakeTensorMode():
        fake_c1 = torch.empty((2, 128), dtype=torch.bfloat16, device=torch.device("cuda", 1))
    with FunctionalTensorMode():
        func_c1 = FunctionalTensor.to_functional(fake_c1)

    entered: list[torch.device] = []
    monkeypatch.setattr(eq, "_cuda_is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "device",
        lambda d: (entered.append(d) or contextlib.nullcontext()),
    )

    with eq._launch_device_context(torch.device("cuda", 1), fake_c1):
        pass
    with eq._launch_device_context(torch.device("cuda", 1), func_c1):
        pass
    assert entered == []

    with eq._launch_device_context(torch.device("cuda", 5)):
        pass
    assert entered == []

    real_cpu = torch.empty((2, 128), dtype=torch.bfloat16)
    with eq._launch_device_context(torch.device("cuda", 1), real_cpu):
        pass
    assert entered == [torch.device("cuda", 1)]

    entered.clear()
    monkeypatch.setattr(eq, "_cuda_is_available", lambda: False)
    with eq._launch_device_context(torch.device("cuda", 0), real_cpu):
        pass
    assert entered == []


def test_make_fx_unbacked_symint_storage_guard_and_escaped_fake_cuda(monkeypatch):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("FakeTensor wrap_triton tracing requires Triton JIT mode")
    monkeypatch.setattr(eq, "_cuda_is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)

    def _forbid_cuda_device(_d):
        raise AssertionError("torch.cuda.device must not be entered on unavailable or fake CUDA")

    monkeypatch.setattr(torch.cuda, "device", _forbid_cuda_device)

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env) as fm:
        dev = torch.device("cuda", 1)
        u0 = shape_env.create_unbacked_symint()
        torch._check(u0 >= 0)
        torch._check(u0 <= 1024)
        hq, hkv, d, hidden = 4, 2, 128, 256
        qkv = torch.empty((u0, (hq + 2 * hkv) * d), dtype=torch.bfloat16, device=dev)
        qw = torch.empty((d,), dtype=torch.float32, device=dev)
        kw = torch.empty((d,), dtype=torch.float32, device=dev)
        pos = torch.empty((u0,), dtype=torch.int64, device=dev)
        inv = torch.empty((d // 2,), dtype=torch.float64, device=dev)
        slots = torch.empty((u0,), dtype=torch.int64, device=dev)
        k_cache = torch.empty((2, 16, hkv, d), dtype=torch.float8_e4m3fn, device=dev)
        v_cache = torch.empty((2, 16, hkv, d), dtype=torch.float8_e4m3fn, device=dev)

        q, k, v = eq.ergo_qk_norm_rope(
            qkv, q_weight=qw, k_weight=kw, num_q_heads=hq, num_kv_heads=hkv,
            eps=1e-6, positions=pos, cos_sin_cache=inv,
        )
        assert isinstance(q, FakeTensor) and q.fake_mode is fm and q.shape == (u0, hq, d)
        assert k is not None and v is not None and k.shape == (u0, hkv, d) and v.shape == (u0, hkv, d)

        qs, ks, vs = eq.ergo_qk_norm_rope(
            qkv, q_weight=qw, k_weight=kw, num_q_heads=hq, num_kv_heads=hkv,
            eps=1e-6, positions=pos, cos_sin_cache=inv,
            k_cache=k_cache, v_cache=v_cache, cache_slots=slots,
        )
        assert qs.shape == (u0, hq, d) and ks is None and vs is None

        x = torch.empty((u0, hidden), dtype=torch.bfloat16, device=dev)
        w = torch.empty((hidden,), dtype=torch.bfloat16, device=dev)
        n = eq.dspark_rms_norm(x, w, 1e-6)
        assert n.shape == (u0, hidden)

        dq, dk, dv = eq.dspark_qk_norm_neox_rope(
            qkv, q_weight=qw.to(torch.bfloat16), k_weight=kw.to(torch.bfloat16),
            inv_freq=inv, positions=pos, num_q_heads=hq, num_kv_heads=hkv, eps=1e-6,
        )
        assert dq.shape == (u0, hq, d) and dk.shape == (u0, hkv, d) and dv.shape == (u0, hkv, d)

        width = hkv * d
        kv5 = torch.empty((u0, 5 * 2 * width), dtype=torch.bfloat16, device=dev)
        kn5 = torch.empty((5, d), dtype=torch.bfloat16, device=dev)
        k5 = tuple(torch.empty((2, 16, hkv, d), dtype=torch.bfloat16, device=dev) for _ in range(5))
        v5 = tuple(torch.empty((2, 16, hkv, d), dtype=torch.bfloat16, device=dev) for _ in range(5))
        eq.dspark_context_kv_norm_rope_write_5l(
            kv5, key_norms=kn5, inv_freq=inv, positions=pos, slots=slots,
            k_caches=k5, v_caches=v5, num_kv_heads=hkv, head_dim=d, eps=1e-6,
        )

    # make_fx emits flare::ergo_qk_norm_rope_guard_storage BEFORE Triton launch across all 4 kernel wrappers
    # and scatter_kv variants, with BLOCK_T=1 for concrete decode (t=1), BLOCK_T=16 for unbacked SymInt u0,
    # non-aliasing read-only qkv placeholder pointers for partial scatter_kv, and check_outputs=False on fresh-only wrappers
    with FakeTensorMode():
        dev = torch.device("cuda", 1)
        t, hq, hkv, d, hidden = 8, 4, 2, 128, 256
        qkv_s = torch.empty((t, (hq + 2 * hkv) * d), dtype=torch.bfloat16, device=dev)
        qw_s = torch.empty((d,), dtype=torch.float32, device=dev)
        kw_s = torch.empty((d,), dtype=torch.float32, device=dev)
        pos_s = torch.empty((t,), dtype=torch.int64, device=dev)
        inv_s = torch.empty((d // 2,), dtype=torch.float64, device=dev)
        qo_s = torch.empty((t, hq, d), dtype=torch.bfloat16, device=dev)
        ko_s = torch.empty((t, hkv, d), dtype=torch.bfloat16, device=dev)
        vo_s = torch.empty((t, hkv, d), dtype=torch.bfloat16, device=dev)
        kc_s = torch.empty((2, 16, hkv, d), dtype=torch.bfloat16, device=dev)
        vc_s = torch.empty((2, 16, hkv, d), dtype=torch.bfloat16, device=dev)
        slots_s = torch.empty((t,), dtype=torch.int32, device=dev)
        x_s = torch.empty((t, hidden), dtype=torch.bfloat16, device=dev)
        w_s = torch.empty((hidden,), dtype=torch.bfloat16, device=dev)
        width_s = hkv * d
        kv5_s = torch.empty((t, 5 * 2 * width_s), dtype=torch.bfloat16, device=dev)
        kn5_s = torch.empty((5, d), dtype=torch.bfloat16, device=dev)
        k5_s = tuple(torch.empty((2, 16, hkv, d), dtype=torch.bfloat16, device=dev) for _ in range(5))
        v5_s = tuple(torch.empty((2, 16, hkv, d), dtype=torch.bfloat16, device=dev) for _ in range(5))
        for fn_tr, args_tr, exp_check_outputs, exp_out_count in (
            (
                lambda a, b, c, p, f, qo: eq.ergo_qk_norm_rope(
                    a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv,
                    eps=1e-6, positions=p, cos_sin_cache=f, q_out=qo,
                ),
                (qkv_s, qw_s, kw_s, pos_s, inv_s, qo_s),
                True,
                3,
            ),
            (
                lambda a, b, c, p, f, qo, kc, vc, sl: eq.ergo_qk_norm_rope(
                    a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv,
                    eps=1e-6, positions=p, cos_sin_cache=f, q_out=qo,
                    k_cache=kc, v_cache=vc, cache_slots=sl,
                ),
                (qkv_s, qw_s, kw_s, pos_s, inv_s, qo_s, kc_s, vc_s, slots_s),
                True,
                3,
            ),
            (
                lambda a, b, c, p, f, qo, ko, kc, vc, sl: eq.ergo_qk_norm_rope(
                    a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv,
                    eps=1e-6, positions=p, cos_sin_cache=f, q_out=qo, k_out=ko,
                    k_cache=kc, v_cache=vc, cache_slots=sl,
                ),
                (qkv_s, qw_s, kw_s, pos_s, inv_s, qo_s, ko_s, kc_s, vc_s, slots_s),
                True,
                4,
            ),
            (
                lambda a, b, c, p, f, qo, vo, kc, vc, sl: eq.ergo_qk_norm_rope(
                    a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv,
                    eps=1e-6, positions=p, cos_sin_cache=f, q_out=qo, v_out=vo,
                    k_cache=kc, v_cache=vc, cache_slots=sl,
                ),
                (qkv_s, qw_s, kw_s, pos_s, inv_s, qo_s, vo_s, kc_s, vc_s, slots_s),
                True,
                4,
            ),
            (
                lambda a, b, c, p, f, qo, ko, vo, kc, vc, sl: eq.ergo_qk_norm_rope(
                    a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv,
                    eps=1e-6, positions=p, cos_sin_cache=f, q_out=qo, k_out=ko, v_out=vo,
                    k_cache=kc, v_cache=vc, cache_slots=sl,
                ),
                (qkv_s, qw_s, kw_s, pos_s, inv_s, qo_s, ko_s, vo_s, kc_s, vc_s, slots_s),
                True,
                5,
            ),
            (
                lambda a, b: eq.dspark_rms_norm(a, b, 1e-6),
                (x_s, w_s),
                False,
                1,
            ),
            (
                lambda a, b, c, f, p: eq.dspark_qk_norm_neox_rope(
                    a, q_weight=b, k_weight=c, inv_freq=f, positions=p,
                    num_q_heads=hq, num_kv_heads=hkv, eps=1e-6,
                ),
                (qkv_s, qw_s.to(torch.bfloat16), kw_s.to(torch.bfloat16), inv_s, pos_s),
                False,
                3,
            ),
            (
                lambda kv, kn, inv, pos, sl, *caches: eq.dspark_context_kv_norm_rope_write_5l(
                    kv, key_norms=kn, inv_freq=inv, positions=pos, slots=sl,
                    k_caches=caches[:5], v_caches=caches[5:],
                    num_kv_heads=hkv, head_dim=d, eps=1e-6,
                ),
                (kv5_s, kn5_s, inv_s, pos_s, slots_s, *k5_s, *v5_s),
                True,
                10,
            ),
        ):
            gm = make_fx(fn_tr, tracing_mode="fake")(*args_tr)
            nodes = list(gm.graph.nodes)
            targets = [node.target for node in nodes]
            guard_idx = targets.index(torch.ops.flare.ergo_qk_norm_rope_guard_storage.default)
            triton_idx = targets.index(torch.ops.higher_order.triton_kernel_wrapper_mutation)
            assert guard_idx < triton_idx
            guard_node = nodes[guard_idx]
            assert len(guard_node.args[0]) == exp_out_count
            got_check_outputs = guard_node.args[2] if len(guard_node.args) > 2 else True
            assert got_check_outputs is exp_check_outputs

        # Partial scatter_kv under make_fx must pass read-only qkv (never mutated q_out) for the unused pointer
        gm_k_only = make_fx(
            lambda a, b, c, p, f, qo, ko, kc, vc, sl: eq.ergo_qk_norm_rope(
                a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv,
                eps=1e-6, positions=p, cos_sin_cache=f, q_out=qo, k_out=ko,
                k_cache=kc, v_cache=vc, cache_slots=sl,
            ),
            tracing_mode="fake",
        )(qkv_s, qw_s, kw_s, pos_s, inv_s, qo_s, ko_s, kc_s, vc_s, slots_s)
        triton_k = next(n for n in gm_k_only.graph.nodes if n.target == torch.ops.higher_order.triton_kernel_wrapper_mutation)
        tk_kwargs = triton_k.kwargs["kwargs"]
        assert tk_kwargs["v_out_ptr"] is not tk_kwargs["q_out_ptr"]
        assert tk_kwargs["v_out_ptr"] is tk_kwargs["qkv_ptr"]

        gm_v_only = make_fx(
            lambda a, b, c, p, f, qo, vo, kc, vc, sl: eq.ergo_qk_norm_rope(
                a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv,
                eps=1e-6, positions=p, cos_sin_cache=f, q_out=qo, v_out=vo,
                k_cache=kc, v_cache=vc, cache_slots=sl,
            ),
            tracing_mode="fake",
        )(qkv_s, qw_s, kw_s, pos_s, inv_s, qo_s, vo_s, kc_s, vc_s, slots_s)
        triton_v = next(n for n in gm_v_only.graph.nodes if n.target == torch.ops.higher_order.triton_kernel_wrapper_mutation)
        tv_kwargs = triton_v.kwargs["kwargs"]
        assert tv_kwargs["k_out_ptr"] is not tv_kwargs["q_out_ptr"]
        assert tv_kwargs["k_out_ptr"] is tv_kwargs["qkv_ptr"]

        # Concrete static-shape decode (t=1 and t=3) under make_fx selects BLOCK_T=1 and BLOCK_T=4 (not 16)
        for dec_t, exp_bt in ((1, 1), (3, 4)):
            qkv_d = torch.empty((dec_t, (hq + 2 * hkv) * d), dtype=torch.bfloat16, device=dev)
            pos_d = torch.empty((dec_t,), dtype=torch.int64, device=dev)
            sl_d = torch.empty((dec_t,), dtype=torch.int32, device=dev)
            kv5_d = torch.empty((dec_t, 5 * 2 * width_s), dtype=torch.bfloat16, device=dev)
            for fn_d, args_d in (
                (
                    lambda a, b, c, p, f: eq.ergo_qk_norm_rope(
                        a, q_weight=b, k_weight=c, num_q_heads=hq, num_kv_heads=hkv,
                        eps=1e-6, positions=p, cos_sin_cache=f,
                    ),
                    (qkv_d, qw_s, kw_s, pos_d, inv_s),
                ),
                (
                    lambda a, b, c, f, p: eq.dspark_qk_norm_neox_rope(
                        a, q_weight=b, k_weight=c, inv_freq=f, positions=p,
                        num_q_heads=hq, num_kv_heads=hkv, eps=1e-6,
                    ),
                    (qkv_d, qw_s.to(torch.bfloat16), kw_s.to(torch.bfloat16), inv_s, pos_d),
                ),
                (
                    lambda kv, kn, inv, pos, sl, *caches: eq.dspark_context_kv_norm_rope_write_5l(
                        kv, key_norms=kn, inv_freq=inv, positions=pos, slots=sl,
                        k_caches=caches[:5], v_caches=caches[5:],
                        num_kv_heads=hkv, head_dim=d, eps=1e-6,
                    ),
                    (kv5_d, kn5_s, inv_s, pos_d, sl_d, *k5_s, *v5_s),
                ),
            ):
                gm_d = make_fx(fn_d, tracing_mode="fake")(*args_d)
                tn_d = next(n for n in gm_d.graph.nodes if n.target == torch.ops.higher_order.triton_kernel_wrapper_mutation)
                assert tn_d.kwargs["kwargs"]["BLOCK_T"] == exp_bt

    # Helper unit checks on concrete ints and unbacked SymInt u0 under FakeTensorMode
    env_bt = ShapeEnv()
    with FakeTensorMode(shape_env=env_bt):
        u_bt = env_bt.create_unbacked_symint()
        assert eq._select_block_t(u_bt) == 16
        assert eq._select_block_t(0) == 1
        assert eq._select_block_t(1) == 1
        assert eq._select_block_t(2) == 2
        assert eq._select_block_t(3) == 4
        assert eq._select_block_t(4) == 4
        assert eq._select_block_t(5) == 8
        assert eq._select_block_t(8) == 8
        assert eq._select_block_t(9) == 16
        assert eq._select_block_t(16) == 16

    # Runtime storage guard rejects odd-byte misaligned BF16 input pointers directly (both check_outputs=True and False)
    raw_bytes = bytearray(8 * 128 * 2 + 4)
    odd_bf16 = torch.frombuffer(raw_bytes, dtype=torch.bfloat16, count=8 * 128, offset=1).view(8, 128)
    ok_out = torch.empty((8, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="naturally aligned"):
        eq._ergo_qk_norm_rope_guard_storage([ok_out], [odd_bf16])
    with pytest.raises(ValueError, match="naturally aligned"):
        eq._ergo_qk_norm_rope_guard_storage([ok_out], [odd_bf16], False)

    escaped_mode = FakeTensorMode()
    with escaped_mode:
        dev = torch.device("cuda", 1)
        x_esc = torch.empty((0, 256), dtype=torch.bfloat16, device=dev)
        w_esc = torch.empty((256,), dtype=torch.bfloat16, device=dev)
    out_esc = eq.dspark_rms_norm(x_esc, w_esc, 1e-6)
    assert isinstance(out_esc, FakeTensor) and out_esc.fake_mode is escaped_mode and out_esc.device == dev


def test_dynamo_select_block_t_static_and_dynamic():
    # TorchDynamo fullgraph dynamic=True keeps BLOCK_T=16 in a single symbolic graph across small token counts (3, 5)
    # without specializing num_tokens, whereas dynamic=False selects BLOCK_T=1 for t=1 and BLOCK_T=4 for t=3
    captured_dyn: list[int] = []
    captured_static: list[int] = []

    def _capture_bt_backend(store: list[int]):
        def _backend(gm, example_inputs):
            add_node = next(n for n in gm.graph.nodes if n.op == "call_function")
            store.append(int(add_node.args[1]))
            return gm.forward

        return _backend

    try:
        torch._dynamo.reset()

        @torch.compile(backend=_capture_bt_backend(captured_dyn), fullgraph=True, dynamic=True)
        def _dyn_bt(x_t):
            return x_t + eq._select_block_t(x_t.shape[0])

        _dyn_bt(torch.zeros(3))
        with torch._dynamo.config.patch(error_on_recompile=True):
            _dyn_bt(torch.zeros(5))
        assert captured_dyn == [16]

        torch._dynamo.reset()

        @torch.compile(backend=_capture_bt_backend(captured_static), fullgraph=True, dynamic=False)
        def _static_bt(x_t):
            return x_t + eq._select_block_t(x_t.shape[0])

        _static_bt(torch.zeros(1))
        _static_bt(torch.zeros(3))
        assert captured_static == [1, 4]
    finally:
        torch._dynamo.reset()


def test_triton_interpret_numerical_parity_and_rope_table_bounds():
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires TRITON_INTERPRET=1")

    torch.manual_seed(734)
    rows, hidden, eps = 5, 128, 1e-6
    x = torch.randn((rows, hidden), dtype=torch.bfloat16)
    w = torch.randn((hidden,), dtype=torch.bfloat16)
    out = torch.empty_like(x)
    eq._dspark_rms_norm_kernel[(rows,)](
        x, x.stride(0), w, out, out.stride(0), rows,
        eps=eps, HIDDEN=hidden, BLOCK_H=128,
    )
    f32 = x.float()
    ref = (f32 * torch.rsqrt(f32.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)

    # Interleaved table RoPE bounds: negative, 0, max_position - 1, max_position, and INT64_MAX
    max_pos = 16
    t, hq, hkv, d = 5, 2, 1, 64
    qkv = torch.randn((t, (hq + 2 * hkv) * d), dtype=torch.bfloat16)
    qw = torch.randn((d,), dtype=torch.float32)
    kw = torch.randn((d,), dtype=torch.float32)
    positions = torch.tensor([-3, 0, max_pos - 1, max_pos, (1 << 63) - 1], dtype=torch.int64)
    cos_sin = eq.precompute_ergo_cos_sin(max_pos, head_dim=d, device="cpu")
    q_out = torch.empty((t, hq, d), dtype=torch.bfloat16)
    k_out = torch.empty((t, hkv, d), dtype=torch.bfloat16)
    v_out = torch.empty((t, hkv, d), dtype=torch.bfloat16)
    eq._ergo_qk_norm_rope_kernel[(2, hq + 2 * hkv)](
        qkv, qkv.stride(0), positions, qw, kw, cos_sin, cos_sin.stride(0), max_pos,
        q_out, q_out.stride(0), k_out, k_out.stride(0), v_out, v_out.stride(0),
        t, eps=eps, NUM_Q_HEADS=hq, NUM_KV_HEADS=hkv, HEAD_DIM=d,
        APPLY_ROPE=True, USE_INV_FREQ=False, BLOCK_T=4,
    )
    q_raw, k_raw, v_raw = qkv.view(t, hq + 2 * hkv, d).split((hq, hkv, hkv), dim=1)
    assert torch.equal(v_out, v_raw)
    in_bounds = (positions >= 0) & (positions < max_pos)
    safe_pos = torch.where(in_bounds, positions, torch.zeros_like(positions))
    cos = torch.where(in_bounds[:, None], cos_sin[safe_pos, : d // 2], torch.ones((t, d // 2)))[:, None, :]
    sin = torch.where(in_bounds[:, None], cos_sin[safe_pos, d // 2 :], torch.zeros((t, d // 2)))[:, None, :]
    for got, raw, wt in ((q_out, q_raw, qw), (k_out, k_raw, kw)):
        rf = raw.float()
        norm = (rf * torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps) * wt).to(torch.bfloat16).float()
        e, o = norm[..., 0::2], norm[..., 1::2]
        exp = torch.stack((e * cos - o * sin, o * cos + e * sin), dim=-1).flatten(-2).to(torch.bfloat16)
        torch.testing.assert_close(got, exp, rtol=2e-2, atol=2e-2)
