# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-position speculative grammar mask buffer container and bitmask helpers."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def grammar_mask_words(vocab_size: int) -> int:
    """Return the number of 32-bit bitmask words required for ``vocab_size`` tokens."""
    if type(vocab_size) is not int or vocab_size < 1:
        raise ValueError("vocab_size must be a positive integer")
    return (vocab_size + 31) // 32


@dataclass(frozen=True)
class SpeculativeGrammarBuffers:
    """Device-resident per-slot, per-position grammar masks and valid row counts.

    ``mask`` has shape ``[capacity, positions, ceil(vocab_size / 32)]`` (int32),
    initialized to ``-1`` (all bits set). ``count`` has shape ``[capacity]`` (int32),
    initialized to ``0`` (fail-closed until valid per-slot counts are written).
    Rows at ``position >= count[slot]`` are undefined when grammar is enabled and
    must not be read by device kernels.
    """

    mask: torch.Tensor
    count: torch.Tensor

    @classmethod
    def allocate(cls, capacity: int, positions: int, vocab_size: int, device) -> SpeculativeGrammarBuffers:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("speculative grammar capacity must be a positive integer")
        if type(positions) is not int or not 1 <= positions < (1 << 31):
            raise ValueError("speculative grammar positions must be a positive Int32 count")
        words = grammar_mask_words(vocab_size)
        mask = torch.full((capacity, positions, words), -1, dtype=torch.int32, device=device)
        count = torch.zeros((capacity,), dtype=torch.int32, device=device)
        return cls(mask=mask, count=count)

    @property
    def positions(self) -> int:
        return int(self.mask.shape[1])

    def target_kwargs(self) -> dict[str, torch.Tensor]:
        return {
            "grammar_masks": self.mask,
            "grammar_mask_count": self.count,
        }
