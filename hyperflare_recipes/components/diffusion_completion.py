# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-capturable completion record writer for iterative diffusion graphs.

Diffusion graphs emit no sampled vocabulary tokens and run under zero-KV
``DIFFUSION_*`` operations without ``DeviceRequestState`` or ``PreparedSampling``.
This writer reuses the canonical ``ignition.components`` completion ABI constants
and populates ``completion_records`` using static-shape PyTorch ops with zero host
synchronization so every diffusion graph captures cleanly.
"""

from __future__ import annotations

from ignition.components.capacity import DEFAULT_COMPLETION_TOKEN_CAPACITY
from ignition.components.completion import (
    COMPLETION_FRAMES,
    TOKEN_FIELD,
    VECTOR_TOKENS_FIELD,
    completion_record_capacity,
)
from ignition.components.sampling import ERROR, INACTIVE, RUNNING
import torch

# Helios CompletionRecord int64 field offsets matching ignition.components.sampling:
# 0=generation, 1=submission_sequence, 5=status, 6=error_code,
# 12=model_reserved, 13=draft_cache_consumed, 15=verification_width.
COMPLETION_RECORD_FIELDS = VECTOR_TOKENS_FIELD + DEFAULT_COMPLETION_TOKEN_CAPACITY
_GENERATION_FIELD = 0
_SUBMISSION_SEQUENCE_FIELD = 1
_STATUS_FIELD = 5
_ERROR_CODE_FIELD = 6
_MODEL_RESERVED_FIELD = 12
_DRAFT_CACHE_CONSUMED_FIELD = 13
_VERIFICATION_WIDTH_FIELD = 15


class DiffusionCompletionWriter:
    """Writes valid Helios CompletionRecord rows for active diffusion lanes without host sync."""

    def __init__(
        self,
        records: torch.Tensor,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        *,
        device: torch.device | str | int,
    ) -> None:
        completion_record_capacity(records)
        self.records = records
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.slots = int(records.shape[1])
        self.fields = int(records.shape[2])
        self.device = torch.device(device)

        idle = torch.zeros((self.fields,), dtype=torch.int64, device=self.device)
        idle[TOKEN_FIELD] = -1
        idle[_STATUS_FIELD] = INACTIVE
        idle[_MODEL_RESERVED_FIELD] = -1
        idle[_DRAFT_CACHE_CONSUMED_FIELD] = -1
        idle[_VERIFICATION_WIDTH_FIELD] = 1
        idle[VECTOR_TOKENS_FIELD:] = -1
        self._idle_row = idle
        self._idle_table = idle.unsqueeze(0).expand(self.slots + 1, self.fields).contiguous()

    def write(
        self,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        live_rows: torch.Tensor,
        *,
        batch_capacity: int,
        row_valid: torch.Tensor | None = None,
    ) -> None:
        """Populate completion_records[frame_index[0]] for 0..live_rows[0] active lanes."""
        if batch_capacity <= 0 or batch_capacity > int(row_slot_ids.shape[0]):
            raise ValueError(
                f"batch_capacity {batch_capacity} must lie in [1, {int(row_slot_ids.shape[0])}]"
            )
        if batch_capacity > int(row_generations.shape[0]):
            raise ValueError(
                f"batch_capacity {batch_capacity} exceeds row_generations length {int(row_generations.shape[0])}"
            )
        rows = torch.arange(batch_capacity, device=self.device, dtype=torch.int64)
        live = live_rows.reshape(1).to(torch.int64)
        slot_ids = row_slot_ids[:batch_capacity].to(torch.int64)
        generations = row_generations[:batch_capacity].to(torch.int64)
        valid = (rows < live) & (slot_ids >= 0) & (slot_ids < self.slots)
        if batch_capacity > 1:
            earlier = rows.unsqueeze(1) < rows.unsqueeze(0)
            same_slot = (slot_ids.unsqueeze(1) == slot_ids.unsqueeze(0)) & valid.unsqueeze(1)
            valid = valid & ~(earlier & same_slot).any(dim=0)
        safe_slots = torch.where(valid, slot_ids, torch.full_like(slot_ids, self.slots))

        active_rows = self._idle_row.unsqueeze(0).repeat(batch_capacity, 1)
        active_rows[:, _GENERATION_FIELD] = generations
        active_rows[:, _SUBMISSION_SEQUENCE_FIELD] = (
            self.submission_sequence.reshape(1).to(torch.int64).expand(batch_capacity)
        )
        if row_valid is None:
            active_rows[:, _STATUS_FIELD] = RUNNING
            active_rows[:, _ERROR_CODE_FIELD] = 0
        else:
            ok = row_valid[:batch_capacity].to(torch.bool)
            active_rows[:, _STATUS_FIELD] = torch.where(
                ok,
                torch.full((batch_capacity,), RUNNING, dtype=torch.int64, device=self.device),
                torch.full((batch_capacity,), ERROR, dtype=torch.int64, device=self.device),
            )
            active_rows[:, _ERROR_CODE_FIELD] = torch.where(
                ok,
                torch.zeros((batch_capacity,), dtype=torch.int64, device=self.device),
                torch.ones((batch_capacity,), dtype=torch.int64, device=self.device),
            )

        staged = self._idle_table.clone()
        staged.index_copy_(0, safe_slots, active_rows)
        frame = self.frame_index.reshape(1).to(torch.int64).clamp(0, COMPLETION_FRAMES - 1)
        self.records.index_copy_(0, frame, staged[: self.slots].unsqueeze(0))
