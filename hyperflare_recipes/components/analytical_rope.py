# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Default RoPE for operators that consume per-token angles rather than lookup tables."""

import torch


def inverse_frequencies(width: int, theta: float, device) -> torch.Tensor:
    if width <= 0 or width % 2 or theta <= 0:
        raise ValueError("RoPE requires a positive even width and positive base")
    return 1.0 / theta ** (torch.arange(0, width, 2, dtype=torch.float32, device=device) / width)


def cos_sin(positions, inverse, *, dtype=torch.bfloat16, axes=None):
    """Return split-half rotation factors. Inactive rows use position zero."""
    if axes is not None:
        rows = positions.index_select(1, axes)
    else:
        # Single-axis drafts use only the temporal coordinate of multimodal inputs.
        rows = positions[:, :1] if positions.ndim == 2 else positions[:, None]
    angles = rows.clamp_min(0).float() * inverse
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
    return torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
