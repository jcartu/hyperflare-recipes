# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stock Helios CoreParameter bindings and per-token LoRA parameter resolution."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any

import torch
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.steering import TEXT_FORWARD_GRAPH_KINDS

LORA_ADAPTER_PARAM = "lora_adapter"
LORA_SCALE_PARAM = "lora_scale"
LORA_ADAPTER_BUFFER = "lora_adapters"
LORA_SCALE_BUFFER = "lora_scales"
LORA_SCALE_MAX = 2.0


def bind_lora_contract(
    inputs: Mapping[str, MutableMapping[str, Any]],
    *,
    num_adapters: int,
) -> list[dict[str, Any]]:
    """Attach per-request lora_adapter and lora_scale CoreParameters to text forward graphs."""
    if type(num_adapters) is not int or num_adapters < 0:
        raise ValueError("num_adapters must be a non-negative integer")
    if num_adapters == 0:
        return []
    for kind, values in inputs.items():
        if kind in TEXT_FORWARD_GRAPH_KINDS:
            values[LORA_ADAPTER_BUFFER] = c.binding(
                LORA_ADAPTER_BUFFER,
                p.CORE_PARAMETER,
                p.SUBMISSION_ROW,
                parameter=LORA_ADAPTER_PARAM,
            )
            values[LORA_SCALE_BUFFER] = c.binding(
                LORA_SCALE_BUFFER,
                p.CORE_PARAMETER,
                p.SUBMISSION_ROW,
                parameter=LORA_SCALE_PARAM,
            )
    return [
        c.core_parameter(
            LORA_ADAPTER_PARAM,
            default=0.0,
            minimum=0.0,
            maximum=float(num_adapters),
        ),
        c.core_parameter(
            LORA_SCALE_PARAM,
            default=1.0,
            minimum=0.0,
            maximum=LORA_SCALE_MAX,
        ),
    ]


def resolve_token_lora(
    lora_adapters: torch.Tensor,
    lora_scales: torch.Tensor,
    request_ids: torch.Tensor,
    live_mask: torch.Tensor,
    *,
    num_adapters: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather per-token integer adapter IDs (0=base, 1..N) and FP32 scales from submission rows.

    Only exact integral adapter IDs in 1..N activate a LoRA adapter; fractional values (e.g. 1.5),
    out-of-range IDs, non-positive scales, or padded/inactive tokens resolve to adapter_id=0 and
    scale=0.0 so base weights run untouched and no spurious adapter swap is triggered.
    """
    if lora_adapters.ndim != 1 or lora_adapters.dtype != torch.float32:
        raise ValueError("lora_adapters must be a 1D FP32 submission-row tensor")
    if lora_scales.ndim != 1 or lora_scales.dtype != torch.float32:
        raise ValueError("lora_scales must be a 1D FP32 submission-row tensor")
    if lora_adapters.shape != lora_scales.shape:
        raise ValueError("lora_adapters and lora_scales must have identical shapes")
    if request_ids.ndim != 1 or live_mask.ndim != 1 or request_ids.shape != live_mask.shape:
        raise ValueError("request_ids and live_mask must be matching 1D per-token tensors")

    valid = live_mask.to(torch.bool) & (request_ids >= 0) & (request_ids < lora_adapters.shape[0])
    safe_rows = request_ids.to(torch.int64).clamp(0, lora_adapters.shape[0] - 1)
    raw_adapter = lora_adapters.index_select(0, safe_rows)
    raw_scale = lora_scales.index_select(0, safe_rows)

    is_finite = torch.isfinite(raw_adapter) & torch.isfinite(raw_scale)
    truncated = torch.trunc(raw_adapter)
    is_integral = is_finite & (raw_adapter == truncated)
    in_range = is_integral & (truncated >= 1.0) & (truncated <= float(int(num_adapters)))
    adapter_int = torch.where(in_range, truncated, torch.zeros_like(truncated)).to(torch.int32)
    active = valid & in_range & (raw_scale > 0.0)

    token_adapters = torch.where(active, adapter_int, torch.zeros_like(adapter_int))
    token_scales = torch.where(active, raw_scale, torch.zeros_like(raw_scale))
    return token_adapters, token_scales
