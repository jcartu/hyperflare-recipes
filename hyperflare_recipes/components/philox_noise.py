# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic, CUDA-graph-capturable Philox4x32-10 Gaussian noise generator."""

from __future__ import annotations

import math

import torch

_MASK32 = 0xFFFFFFFF
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_TWO_PI = 2.0 * math.pi


def _philox4x32_10(
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
    k0: torch.Tensor,
    k1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run 10 rounds of Philox4x32 in int64 with explicit unsigned 32-bit masking."""
    for _ in range(10):
        p0 = c0 * _PHILOX_M0
        p1 = c2 * _PHILOX_M1
        hi0 = (p0 >> 32) & _MASK32
        lo0 = p0 & _MASK32
        hi1 = (p1 >> 32) & _MASK32
        lo1 = p1 & _MASK32
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 = (k0 + _PHILOX_W0) & _MASK32
        k1 = (k1 + _PHILOX_W1) & _MASK32
    return c0, c1, c2, c3


def _uint32_to_unit_open(r: torch.Tensor) -> torch.Tensor:
    """Map uint32-in-int64 values strictly into open FP32 interval (0, 1) = [2^-24, 1 - 2^-24]."""
    # Top 23 bits + half-LSB offset is exact in IEEE-754 float32 (max = 1 - 2^-24 < 1.0).
    return (r >> 9).to(torch.float32) * (1.0 / 8388608.0) + (0.5 / 8388608.0)


def philox_randn(
    seeds: torch.Tensor,
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype = torch.float32,
    stream_id: int = 0,
) -> torch.Tensor:
    """Generate standard normal N(0, 1) noise of shape (B, *shape) from device int64 seeds.

    Uses Philox4x32-10 + Box-Muller with zero host synchronization so CUDA graphs can
    capture dynamic per-request seeds directly from device buffers.
    """
    if seeds.ndim != 1:
        raise ValueError(f"seeds must be 1D (batch,), got {tuple(seeds.shape)}")
    batch = int(seeds.shape[0])
    elements_per_row = 1
    for dim in shape:
        if dim <= 0:
            raise ValueError(f"noise shape dimensions must be positive, got {shape}")
        elements_per_row *= int(dim)
    quads = (elements_per_row + 3) // 4
    device = seeds.device

    seeds_i64 = seeds.to(torch.int64)
    k0 = (seeds_i64 & _MASK32).unsqueeze(1)
    k1 = ((seeds_i64 >> 32) & _MASK32).unsqueeze(1)

    c0 = torch.arange(quads, device=device, dtype=torch.int64).unsqueeze(0).expand(batch, quads)
    c1 = torch.zeros((batch, quads), device=device, dtype=torch.int64)
    c2 = torch.full((batch, quads), int(stream_id) & _MASK32, device=device, dtype=torch.int64)
    c3 = torch.zeros((batch, quads), device=device, dtype=torch.int64)

    r0, r1, r2, r3 = _philox4x32_10(c0, c1, c2, c3, k0, k1)

    u0 = _uint32_to_unit_open(r0)
    u1 = _uint32_to_unit_open(r1)
    u2 = _uint32_to_unit_open(r2)
    u3 = _uint32_to_unit_open(r3)

    rad0 = torch.sqrt(-2.0 * torch.log(u0))
    ang0 = _TWO_PI * u1
    z0 = rad0 * torch.cos(ang0)
    z1 = rad0 * torch.sin(ang0)

    rad1 = torch.sqrt(-2.0 * torch.log(u2))
    ang1 = _TWO_PI * u3
    z2 = rad1 * torch.cos(ang1)
    z3 = rad1 * torch.sin(ang1)

    flat = torch.stack((z0, z1, z2, z3), dim=-1).reshape(batch, quads * 4)
    return flat[:, :elements_per_row].reshape(batch, *shape).to(dtype)
