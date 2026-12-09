# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stock Helios CoreParameter bindings and per-token LoRA parameter resolution."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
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
MAX_LORA_BLEND_SLOTS = 4


def lora_adapter_param_name(slot_index: int) -> str:
    """Return CoreParameter name for blend slot index 0..K-1 (0 stays 'lora_adapter')."""
    if type(slot_index) is not int or slot_index < 0 or slot_index >= MAX_LORA_BLEND_SLOTS:
        raise ValueError(f"slot_index must be in 0..{MAX_LORA_BLEND_SLOTS - 1}, got {slot_index!r}")
    return LORA_ADAPTER_PARAM if slot_index == 0 else f"{LORA_ADAPTER_PARAM}_{slot_index + 1}"


def lora_scale_param_name(slot_index: int) -> str:
    """Return CoreParameter scale name for blend slot index 0..K-1 (0 stays 'lora_scale')."""
    if type(slot_index) is not int or slot_index < 0 or slot_index >= MAX_LORA_BLEND_SLOTS:
        raise ValueError(f"slot_index must be in 0..{MAX_LORA_BLEND_SLOTS - 1}, got {slot_index!r}")
    return LORA_SCALE_PARAM if slot_index == 0 else f"{LORA_SCALE_PARAM}_{slot_index + 1}"


def lora_adapter_buffer_name(slot_index: int) -> str:
    """Return submission-row buffer name for blend slot index 0..K-1 (0 stays 'lora_adapters')."""
    if type(slot_index) is not int or slot_index < 0 or slot_index >= MAX_LORA_BLEND_SLOTS:
        raise ValueError(f"slot_index must be in 0..{MAX_LORA_BLEND_SLOTS - 1}, got {slot_index!r}")
    return LORA_ADAPTER_BUFFER if slot_index == 0 else f"{LORA_ADAPTER_BUFFER}_{slot_index + 1}"


def lora_scale_buffer_name(slot_index: int) -> str:
    """Return submission-row scale buffer name for blend slot index 0..K-1 (0 stays 'lora_scales')."""
    if type(slot_index) is not int or slot_index < 0 or slot_index >= MAX_LORA_BLEND_SLOTS:
        raise ValueError(f"slot_index must be in 0..{MAX_LORA_BLEND_SLOTS - 1}, got {slot_index!r}")
    return LORA_SCALE_BUFFER if slot_index == 0 else f"{LORA_SCALE_BUFFER}_{slot_index + 1}"


def bind_lora_contract(
    inputs: Mapping[str, MutableMapping[str, Any]],
    *,
    num_adapters: int,
    blend_slots: int = 1,
    allow_negative_scale: bool = False,
) -> list[dict[str, Any]]:
    """Attach per-request lora_adapter(_k) and lora_scale(_k) CoreParameters to text forward graphs."""
    if type(num_adapters) is not int or num_adapters < 0:
        raise ValueError("num_adapters must be a non-negative integer")
    if type(blend_slots) is not int or blend_slots < 1 or blend_slots > MAX_LORA_BLEND_SLOTS:
        raise ValueError(f"blend_slots must be an integer in 1..{MAX_LORA_BLEND_SLOTS}, got {blend_slots!r}")
    if num_adapters == 0:
        return []
    scale_min = -LORA_SCALE_MAX if allow_negative_scale else 0.0
    params: list[dict[str, Any]] = []
    for slot_idx in range(blend_slots):
        adapter_param = lora_adapter_param_name(slot_idx)
        scale_param = lora_scale_param_name(slot_idx)
        adapter_buf = lora_adapter_buffer_name(slot_idx)
        scale_buf = lora_scale_buffer_name(slot_idx)
        for kind, values in inputs.items():
            if kind in TEXT_FORWARD_GRAPH_KINDS:
                values[adapter_buf] = c.binding(
                    adapter_buf,
                    p.CORE_PARAMETER,
                    p.SUBMISSION_ROW,
                    parameter=adapter_param,
                )
                values[scale_buf] = c.binding(
                    scale_buf,
                    p.CORE_PARAMETER,
                    p.SUBMISSION_ROW,
                    parameter=scale_param,
                )
        params.append(
            c.core_parameter(
                adapter_param,
                default=0.0,
                minimum=0.0,
                maximum=float(num_adapters),
            )
        )
        params.append(
            c.core_parameter(
                scale_param,
                default=1.0,
                minimum=scale_min,
                maximum=LORA_SCALE_MAX,
            )
        )
    return params


def resolve_token_lora(
    lora_adapters: torch.Tensor,
    lora_scales: torch.Tensor,
    request_ids: torch.Tensor,
    live_mask: torch.Tensor,
    *,
    num_adapters: int,
    allow_negative_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather per-token integer adapter IDs (0=base, 1..N) and FP32 scales from submission rows.

    Only exact integral adapter IDs in 1..N activate a LoRA adapter; fractional values (e.g. 1.5),
    out-of-range IDs, inactive scales (<= 0 by default, or == 0 / out of [-LORA_SCALE_MAX, LORA_SCALE_MAX]
    when allow_negative_scale=True), or padded/inactive tokens resolve to adapter_id=0 and scale=0.0
    so base weights run untouched and no spurious adapter swap is triggered.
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
    adapter_int = torch.where(is_integral, truncated, torch.zeros_like(truncated)).to(torch.int32)
    in_range = (adapter_int >= 1) & (adapter_int <= int(num_adapters))
    scale_active = (raw_scale != 0.0) if allow_negative_scale else (raw_scale > 0.0)
    active = valid & is_integral & in_range & scale_active

    token_adapters = torch.where(active, adapter_int, torch.zeros_like(adapter_int))
    token_scales = torch.where(active, raw_scale, torch.zeros_like(raw_scale))
    return token_adapters, token_scales


def resolve_token_lora_blend(
    lora_adapters_seq: Sequence[torch.Tensor],
    lora_scales_seq: Sequence[torch.Tensor],
    request_ids: torch.Tensor,
    live_mask: torch.Tensor,
    *,
    num_adapters: int,
    allow_negative_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather K per-token adapter IDs [K, T] (0=base, 1..N) and FP32 scales [K, T] (row-contiguous per lane)."""
    k_blend = len(lora_adapters_seq)
    if k_blend < 1 or k_blend > MAX_LORA_BLEND_SLOTS:
        raise ValueError(
            f"resolve_token_lora_blend requires 1..{MAX_LORA_BLEND_SLOTS} blend slots, got {k_blend}"
        )
    if len(lora_scales_seq) != k_blend:
        raise ValueError(
            f"mismatched lora_adapters_seq ({k_blend}) and lora_scales_seq ({len(lora_scales_seq)}) lengths"
        )
    resolved_adapters: list[torch.Tensor] = []
    resolved_scales: list[torch.Tensor] = []
    for adapters_k, scales_k in zip(lora_adapters_seq, lora_scales_seq, strict=True):
        tok_a, tok_s = resolve_token_lora(
            adapters_k,
            scales_k,
            request_ids,
            live_mask,
            num_adapters=num_adapters,
            allow_negative_scale=allow_negative_scale,
        )
        resolved_adapters.append(tok_a)
        resolved_scales.append(tok_s)
    return torch.stack(resolved_adapters, dim=0).contiguous(), torch.stack(resolved_scales, dim=0).contiguous()
