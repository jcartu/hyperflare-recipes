# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Triton RoPE bounds, PreparedRotaryAngles sizing, and route_finalizer int64."""

from __future__ import annotations

import ast
import pathlib

import pytest
import torch

from hyperflare_recipes.components.ergo_qk_norm_rope import ergo_qk_norm_rope
from hyperflare_recipes.components.rotary import PreparedRotaryAngles
from hyperflare_recipes.components.route_finalizer import _normalize_weight_sum

_COMP_DIR = (
    pathlib.Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "components"
)


def test_route_finalizer_normalize_weight_sum_widens_token_to_int64() -> None:
    """Pure-CPU AST check that _normalize_weight_sum widens program_id(0) to tl.int64."""
    path = _COMP_DIR / "route_finalizer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_normalize_weight_sum"
    )
    token_assigns = [
        ast.unparse(stmt.value)
        for stmt in fn.body
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == "token"
    ]
    assert token_assigns == ["tl.program_id(0).to(tl.int64)"]


def test_ergo_qk_norm_rope_validates_positions_and_cos_sin_cache_contract() -> None:
    """Pure-CPU validation rejects bad position dtype/stride, strided inv_freq, and strided tables."""
    qkv = torch.zeros((4, 3 * 128), dtype=torch.bfloat16)
    qw = torch.ones((128,), dtype=torch.float32)
    kw = torch.ones((128,), dtype=torch.float32)
    table = torch.zeros((8, 128), dtype=torch.float32)

    with pytest.raises(ValueError, match="contiguous 1D int32/int64 positions"):
        ergo_qk_norm_rope(
            qkv,
            q_weight=qw,
            k_weight=kw,
            num_q_heads=1,
            num_kv_heads=1,
            positions=torch.zeros((4,), dtype=torch.float32),
            cos_sin_cache=table,
        )
    with pytest.raises(ValueError, match="contiguous 1D int32/int64 positions"):
        ergo_qk_norm_rope(
            qkv,
            q_weight=qw,
            k_weight=kw,
            num_q_heads=1,
            num_kv_heads=1,
            positions=torch.arange(8, dtype=torch.int64)[::2],
            cos_sin_cache=table,
        )
    with pytest.raises(ValueError, match="contiguous FP64/FP32"):
        ergo_qk_norm_rope(
            qkv,
            q_weight=qw,
            k_weight=kw,
            num_q_heads=1,
            num_kv_heads=1,
            positions=torch.arange(4, dtype=torch.int64),
            cos_sin_cache=torch.arange(128, dtype=torch.float32)[::2],
        )
    with pytest.raises(ValueError, match="row-contiguous FP32"):
        ergo_qk_norm_rope(
            qkv,
            q_weight=qw,
            k_weight=kw,
            num_q_heads=1,
            num_kv_heads=1,
            positions=torch.arange(4, dtype=torch.int64),
            cos_sin_cache=torch.zeros((8, 256), dtype=torch.float32)[:, ::2],
        )


def test_prepared_rotary_angles_rejects_mismatched_length_noncontiguous_and_device() -> (
    None
):
    """PreparedRotaryAngles rejects length mismatches, strided positions, and device mismatches."""
    freqs = torch.ones((32,), dtype=torch.float32)
    angles = PreparedRotaryAngles(torch.arange(8, dtype=torch.int32), freqs, split=True)
    with pytest.raises(ValueError, match="does not match allocated angles rows"):
        angles(torch.arange(16, dtype=torch.int32))
    with pytest.raises(ValueError, match="does not match allocated angles rows"):
        angles(torch.arange(4, dtype=torch.int32))
    with pytest.raises(ValueError, match="contiguous 1D positions"):
        angles(torch.arange(16, dtype=torch.int32)[::2])
    with pytest.raises(ValueError, match="same device"):
        angles(torch.empty((8,), dtype=torch.int32, device="meta"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device")
def test_ergo_qk_norm_rope_table_guards_negative_and_oob_positions_cuda() -> None:
    """2D cos_sin_cache guards negative, >=max_pos, and >2**32 positions across all 3 kernels."""
    device = torch.device("cuda", 0)
    torch.manual_seed(11)
    num_tokens, nq, nkv, head_dim = 8, 2, 1, 128
    max_pos = 4
    qkv = (
        torch.randn(
            (num_tokens, (nq + 2 * nkv) * head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    qw = torch.ones((head_dim,), dtype=torch.float32, device=device)
    kw = torch.ones((head_dim,), dtype=torch.float32, device=device)
    # Non-identity row 0 (angle offset +0.7) distinguishes identity fallback from row-0 clamping.
    angles = (torch.arange(max_pos, dtype=torch.float32, device=device) + 0.7)[
        :, None
    ] * torch.linspace(0.05, 0.35, head_dim // 2, device=device)[None, :]
    table = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).contiguous()
    # Mix valid (0, 2, 3), negative (-1, -(1<<32)), and >= max_pos (4, (1<<32)+1) positions.
    positions = torch.tensor(
        [0, -1, 2, max_pos, 3, -(1 << 32), (1 << 32) + 1, 1],
        dtype=torch.int64,
        device=device,
    )

    # Device mismatch guard on CUDA vs CPU.
    with pytest.raises(ValueError, match="contiguous 1D int32/int64 positions"):
        ergo_qk_norm_rope(
            qkv,
            q_weight=qw,
            k_weight=kw,
            num_q_heads=nq,
            num_kv_heads=nkv,
            positions=positions.cpu(),
            cos_sin_cache=table,
        )
    with pytest.raises(ValueError, match="same device"):
        ergo_qk_norm_rope(
            qkv,
            q_weight=qw,
            k_weight=kw,
            num_q_heads=nq,
            num_kv_heads=nkv,
            positions=positions,
            cos_sin_cache=table.cpu(),
        )

    q_nope, k_nope, v_nope = ergo_qk_norm_rope(
        qkv,
        q_weight=qw,
        k_weight=kw,
        num_q_heads=nq,
        num_kv_heads=nkv,
    )

    # Independent numerical reference for valid rows using exact table cos/sin.
    def _ref_rotate(normed_bf16: torch.Tensor, row: int, pos_i: int) -> torch.Tensor:
        x = normed_bf16[row].float()
        x0, x1 = x[..., 0::2], x[..., 1::2]
        c = table[pos_i, : head_dim // 2]
        s = table[pos_i, head_dim // 2 :]
        r0 = x0 * c - x1 * s
        r1 = x1 * c + x0 * s
        return torch.stack((r0, r1), dim=-1).flatten(-2).to(torch.bfloat16)

    # 1. Standard output kernel
    q_std, k_std, v_std = ergo_qk_norm_rope(
        qkv,
        q_weight=qw,
        k_weight=kw,
        num_q_heads=nq,
        num_kv_heads=nkv,
        positions=positions,
        cos_sin_cache=table,
    )
    # 2. Scatter-only kernel (give invalid positions VALID cache slots too!)
    k_cache_1 = torch.zeros((2, 8, nkv, head_dim), dtype=torch.bfloat16, device=device)
    v_cache_1 = torch.zeros((2, 8, nkv, head_dim), dtype=torch.bfloat16, device=device)
    slots = torch.arange(num_tokens, dtype=torch.int64, device=device)
    q_sc, _, _ = ergo_qk_norm_rope(
        qkv,
        q_weight=qw,
        k_weight=kw,
        num_q_heads=nq,
        num_kv_heads=nkv,
        positions=positions,
        cos_sin_cache=table,
        k_cache=k_cache_1,
        v_cache=v_cache_1,
        cache_slots=slots,
    )
    # 3. Scatter + out kernel
    k_cache_2 = torch.zeros_like(k_cache_1)
    v_cache_2 = torch.zeros_like(v_cache_1)
    k_out_2 = torch.empty_like(k_std)
    v_out_2 = torch.empty_like(v_std)
    q_so, k_so, v_so = ergo_qk_norm_rope(
        qkv,
        q_weight=qw,
        k_weight=kw,
        num_q_heads=nq,
        num_kv_heads=nkv,
        positions=positions,
        cos_sin_cache=table,
        k_out=k_out_2,
        v_out=v_out_2,
        k_cache=k_cache_2,
        v_cache=v_cache_2,
        cache_slots=slots,
    )
    torch.cuda.synchronize()

    assert torch.equal(q_std, q_sc) and torch.equal(q_std, q_so)
    assert torch.equal(k_std, k_so) and torch.equal(v_std, v_so)
    assert torch.equal(v_std, v_nope)
    assert torch.equal(k_cache_1, k_cache_2) and torch.equal(v_cache_1, v_cache_2)

    # Out-of-range / negative / >2**32 rows receive identity rotation (not row 0!).
    for oob_row in (1, 3, 5, 6):
        assert torch.equal(q_std[oob_row], q_nope[oob_row])
        assert torch.equal(k_std[oob_row], k_nope[oob_row])
        assert torch.equal(k_cache_1[0, oob_row], k_nope[oob_row])
    # Valid rows (including row 0 with non-identity angle) match reference rotation.
    for valid_row, pos_i in ((0, 0), (2, 2), (4, 3), (7, 1)):
        assert torch.allclose(
            q_std[valid_row].float(),
            _ref_rotate(q_nope, valid_row, pos_i).float(),
            atol=2e-2,
        )
        assert torch.allclose(
            k_std[valid_row].float(),
            _ref_rotate(k_nope, valid_row, pos_i).float(),
            atol=2e-2,
        )
        assert torch.equal(k_cache_1[0, valid_row], k_std[valid_row])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device")
@pytest.mark.parametrize("split", [True, False])
def test_prepared_rotary_angles_functional_dynamic_length_and_apply_cuda(
    split: bool,
) -> None:
    """Functional PreparedRotaryAngles sizes to runtime positions across larger/smaller/empty inputs."""
    device = torch.device("cuda", 0)
    freqs = torch.linspace(0.01, 0.5, 32, dtype=torch.float32, device=device)
    rot = PreparedRotaryAngles(
        torch.arange(8, dtype=torch.int32, device=device), freqs, split=split
    ).functional()

    for n in (64, 4, 1, 0):
        pos = torch.arange(n, dtype=torch.int32, device=device)
        out = rot(pos)
        expected_shape = (n, 64) if split else (n, 32, 2)
        assert out.shape == expected_shape
        if n > 0:
            ref_angles = pos.float()[:, None] * freqs[None, :]
            if split:
                assert torch.allclose(out[:, :32], torch.cos(ref_angles), atol=1e-5)
                assert torch.allclose(out[:, 32:], torch.sin(ref_angles), atol=1e-5)
            else:
                assert torch.allclose(out[:, :, 0], torch.cos(ref_angles), atol=1e-5)
                assert torch.allclose(out[:, :, 1], torch.sin(ref_angles), atol=1e-5)
            # Downstream apply() consumes runtime-sized angles cleanly.
            x = torch.randn((n, 4, 128), dtype=torch.bfloat16, device=device)
            rot.apply(x, out)
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device")
def test_route_finalizer_normalize_weight_sum_int64_above_2_pow_31_cuda() -> None:
    """_normalize_weight_sum indexes tokens cleanly past the signed int32 2**31 element boundary."""
    device = torch.device("cuda", 0)
    free_bytes, _ = torch.cuda.mem_get_info(device)
    # 65537 * 8 * 4096 BF16 elements = 4.000 GiB -> token 65536 starts at element 2**31.
    tokens, top_k, hidden, experts = 65537, 8, 4096, 16
    if free_bytes < 8 * (1 << 30):
        pytest.skip("requires >= 8 GiB free VRAM for 2**31 element-offset test")

    routes = torch.zeros((tokens, top_k, hidden), dtype=torch.bfloat16, device=device)
    torch.manual_seed(7)
    sample_row = torch.randn((top_k, hidden), dtype=torch.bfloat16, device=device) * 0.5
    routes[0].copy_(sample_row)
    routes[tokens - 1].copy_(sample_row)
    gain = torch.randn((hidden,), dtype=torch.bfloat16, device=device) * 0.1
    weights = torch.zeros((tokens, top_k), dtype=torch.float32, device=device)
    sample_w = torch.linspace(0.1, 0.8, top_k, dtype=torch.float32, device=device)
    weights[0].copy_(sample_w)
    weights[tokens - 1].copy_(sample_w)
    ids = torch.full((tokens, top_k), -1, dtype=torch.int32, device=device)
    sample_ids = torch.tensor(
        [0, 3, 1, 7, 2, 5, 4, 6], dtype=torch.int32, device=device
    )
    ids[0].copy_(sample_ids)
    ids[tokens - 1].copy_(sample_ids)
    valid_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)
    output = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

    _normalize_weight_sum[(tokens, 1, 1)](
        routes,
        gain,
        weights,
        ids,
        valid_tokens,
        output,
        HIDDEN=hidden,
        TOP_K=top_k,
        EXPERTS=experts,
        EPS=1e-6,
        BLOCK=4096,
        num_warps=8,
        enable_fp_fusion=False,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(output[tokens - 1]).all()
    assert output[tokens - 1].abs().sum().item() > 0
    # Token 65536 (element offset 2**31) must match token 0 bit-for-bit.
    assert torch.equal(output[tokens - 1], output[0])
