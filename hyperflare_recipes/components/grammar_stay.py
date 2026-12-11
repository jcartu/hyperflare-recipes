# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-side two-mask grammar self-loop (`allow` + `stay`) speculative helpers.

Pairs with Helios `GRAMMAR_STAY_MASK` (ValueSource 48, `REQUEST_ROW`, Int32
`[request_capacity, ceil(vocab / 32)]`) and `GRAMMAR_STAY_ACTIVE` (ValueSource
49, `SUBMISSION_ROW`, Int32 `[batch_capacity]`).

Invariant:
- When `grammar_enabled[slot] == 0`, the lane is unconstrained and runs at full
  speculative width.
- When `grammar_enabled[slot] == 1` and `sampling_grammar_stay_active[row] == 0`,
  the lane preserves legacy width-1 grammar decoding.
- When `grammar_enabled[slot] == 1` and `sampling_grammar_stay_active[row] != 0`,
  multi-token speculation is allowed while every preceding token has its bit set
  in `sampling_grammar_stay_mask[slot]`. The first non-stay token is accepted as
  the final token of the round and all subsequent positions in the burst are
  truncated.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

GRAMMAR_STAY_MASK_FIELD = "sampling_grammar_stay_mask"
GRAMMAR_STAY_ACTIVE_FIELD = "sampling_grammar_stay_active"
GRAMMAR_STAY_FIELDS = (GRAMMAR_STAY_MASK_FIELD, GRAMMAR_STAY_ACTIVE_FIELD)


def stay_mask_words(vocab_size: int) -> int:
    if type(vocab_size) is not int or vocab_size < 1:
        raise ValueError("vocab_size must be a positive integer")
    return (vocab_size + 31) // 32


@triton.jit(
    do_not_specialize=(
        "draft_row_stride",
        "draft_col_stride",
        "slots_stride",
        "stay_row_stride",
        "stay_active_stride",
    )
)
def _grammar_stay_limits_kernel(
    BaseLimits,
    Drafts,
    Slots,
    GrammarEnabled,
    StayMask,
    StayActive,
    Out,
    draft_row_stride,
    draft_col_stride,
    slots_stride,
    stay_row_stride,
    stay_active_stride,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    HAS_BASE_LIMITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if HAS_BASE_LIMITS:
        base = tl.load(BaseLimits + row).to(tl.int32)
    else:
        base = tl.full((), WIDTH, tl.int32)
    slot = tl.load(Slots + row * slots_stride).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    # Fast path: unconstrained rows skip all stay-mask and draft reads.
    if tl.load(GrammarEnabled + safe) == 0:
        tl.store(Out + row, base)
        return
    if WIDTH == 1:
        tl.store(Out + row, tl.minimum(base, 1))
        return
    if tl.load(StayActive + row * stay_active_stride) == 0:
        tl.store(Out + row, tl.minimum(base, 1))
        return
    prefix = tl.full((), 0, tl.int32)
    keep = tl.full((), 1, tl.int32)
    for j in tl.static_range(0, WIDTH - 1):
        tok = tl.load(Drafts + row * draft_row_stride + j * draft_col_stride).to(tl.int64)
        in_vocab = (tok >= 0) & (tok < VOCAB_SIZE)
        safe_tok = tl.minimum(tl.maximum(tok, 0), VOCAB_SIZE - 1)
        word = tl.load(StayMask + safe * stay_row_stride + (safe_tok >> 5))
        shift = (safe_tok & 31).to(tl.int32)
        bit = ((word >> shift) & 1) != 0
        keep = tl.where(in_vocab & bit, keep, 0)
        prefix += keep
    stay_cap = tl.minimum(2 + prefix, WIDTH)
    tl.store(Out + row, tl.minimum(base, stay_cap))


@triton.jit(
    do_not_specialize=(
        "tok_row_stride",
        "tok_col_stride",
        "prop_stride",
        "acc_stride",
        "valid_stride",
        "slots_stride",
        "stay_row_stride",
        "stay_active_stride",
    )
)
def _grammar_stay_truncate_kernel(
    TokenIds,
    ProposedCount,
    AcceptedDrafts,
    Valid,
    Slots,
    GrammarEnabled,
    StayMask,
    StayActive,
    tok_row_stride,
    tok_col_stride,
    prop_stride,
    acc_stride,
    valid_stride,
    slots_stride,
    stay_row_stride,
    stay_active_stride,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(Valid + row * valid_stride) == 0:
        return
    slot = tl.load(Slots + row * slots_stride).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    # Fast path: unconstrained rows perform zero stay reads and zero writes.
    if tl.load(GrammarEnabled + safe) == 0:
        return
    proposed = tl.load(ProposedCount + row * prop_stride).to(tl.int32)
    grammar_cap = tl.full((), 1, tl.int32)
    if WIDTH > 1:
        if tl.load(StayActive + row * stay_active_stride) != 0:
            prefix = tl.full((), 0, tl.int32)
            keep = tl.full((), 1, tl.int32)
            for j in tl.static_range(0, WIDTH - 1):
                tok = tl.load(TokenIds + row * tok_row_stride + j * tok_col_stride).to(tl.int64)
                in_vocab = (tok >= 0) & (tok < VOCAB_SIZE)
                safe_tok = tl.minimum(tl.maximum(tok, 0), VOCAB_SIZE - 1)
                word = tl.load(StayMask + safe * stay_row_stride + (safe_tok >> 5))
                shift = (safe_tok & 31).to(tl.int32)
                bit = ((word >> shift) & 1) != 0
                keep = tl.where(in_vocab & bit, keep, 0)
                prefix += keep
            grammar_cap = 1 + prefix
    new_proposed = tl.minimum(proposed, grammar_cap)
    accepted = tl.load(AcceptedDrafts + row * acc_stride).to(tl.int32)
    max_accepted = tl.maximum(new_proposed - 1, 0)
    # Fast path: when no draft column is dropped and accepted stays within bounds, skip redundant stores.
    if (new_proposed == proposed) & (accepted <= max_accepted):
        return
    new_accepted = tl.minimum(accepted, max_accepted)
    tl.store(ProposedCount + row * prop_stride, new_proposed)
    tl.store(AcceptedDrafts + row * acc_stride, new_accepted)
    for col in tl.static_range(0, WIDTH):
        if col >= new_proposed:
            tl.store(TokenIds + row * tok_row_stride + col * tok_col_stride, -1)


@dataclass
class GrammarStayBuffers:
    """Device buffers for the Helios `GRAMMAR_STAY_MASK` + `GRAMMAR_STAY_ACTIVE` pair."""

    stay_mask: torch.Tensor
    stay_active: torch.Tensor
    vocab_size: int

    @classmethod
    def allocate(
        cls,
        *,
        request_capacity: int,
        batch_capacity: int,
        vocab_size: int,
        device: torch.device | str,
    ) -> GrammarStayBuffers:
        if type(request_capacity) is not int or request_capacity < 1:
            raise ValueError("request_capacity must be a positive integer")
        if type(batch_capacity) is not int or batch_capacity < 1:
            raise ValueError("batch_capacity must be a positive integer")
        words = stay_mask_words(vocab_size)
        stay_mask = torch.zeros((request_capacity, words), dtype=torch.int32, device=device)
        stay_active = torch.zeros((batch_capacity,), dtype=torch.int32, device=device)
        return cls(stay_mask=stay_mask, stay_active=stay_active, vocab_size=vocab_size)

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            GRAMMAR_STAY_MASK_FIELD: self.stay_mask,
            GRAMMAR_STAY_ACTIVE_FIELD: self.stay_active,
        }

    def active_for_batch(self, batch: int) -> torch.Tensor:
        if batch < 1 or batch > self.stay_active.shape[0]:
            raise ValueError(
                f"batch {batch} exceeds stay_active capacity {self.stay_active.shape[0]}"
            )
        return self.stay_active[:batch]

    def distribution_kwargs(self, batch: int) -> dict[str, torch.Tensor]:
        """Return keyword arguments wiring this stay pair into target distributions."""
        return {
            "grammar_stay_mask": self.stay_mask,
            "grammar_stay_active": self.active_for_batch(batch),
        }

    def effective_limits(
        self,
        token_limits: torch.Tensor | None,
        drafts: torch.Tensor,
        slots: torch.Tensor,
        grammar_enabled: torch.Tensor,
        *,
        max_width: int | None = None,
    ) -> torch.Tensor | None:
        """Compute per-row verification limits, statically skipping width-1 rounds."""
        width = drafts.shape[1] + 1 if max_width is None else int(max_width)
        if width == 1:
            return token_limits
        return effective_grammar_stay_limits(
            token_limits,
            drafts,
            slots,
            grammar_enabled,
            self.stay_mask,
            self.active_for_batch(slots.shape[0]),
            self.vocab_size,
            max_width=width,
        )

    def truncate(
        self,
        acceptance,
        slots: torch.Tensor,
        grammar_enabled: torch.Tensor,
    ):
        """Truncate an acceptance burst at the first non-stay exit, statically skipping width-1."""
        if acceptance.token_ids.shape[1] == 1:
            return acceptance
        return truncate_acceptance_by_grammar_stay(
            acceptance,
            slots,
            grammar_enabled,
            self.stay_mask,
            self.active_for_batch(slots.shape[0]),
            self.vocab_size,
        )

    def validate(
        self,
        *,
        request_capacity: int,
        batch_capacity: int,
        vocab_size: int,
        device: torch.device | str,
    ) -> None:
        dev = torch.device(device)
        words = stay_mask_words(vocab_size)
        if (
            self.stay_mask.shape != torch.Size((request_capacity, words))
            or self.stay_mask.dtype != torch.int32
            or self.stay_mask.device != dev
            or not self.stay_mask.is_contiguous()
        ):
            raise ValueError(
                f"{GRAMMAR_STAY_MASK_FIELD} requires contiguous Int32 "
                f"{(request_capacity, words)} on {dev}"
            )
        if (
            self.stay_active.ndim != 1
            or self.stay_active.shape[0] < batch_capacity
            or self.stay_active.dtype != torch.int32
            or self.stay_active.device != dev
            or not self.stay_active.is_contiguous()
        ):
            raise ValueError(
                f"{GRAMMAR_STAY_ACTIVE_FIELD} requires contiguous rank-1 Int32 "
                f"with at least {batch_capacity} rows on {dev}"
            )


def active_grammar_stay(owner, width: int) -> GrammarStayBuffers | None:
    """Return `owner.grammar_stay` only when wired and speculative `width > 1`."""
    grammar_stay = getattr(owner, "grammar_stay", None)
    return grammar_stay if (grammar_stay is not None and width > 1) else None


def grammar_stay_distribution_kwargs(owner, batch: int, width: int) -> dict[str, torch.Tensor]:
    """Return target-distribution stay kwargs when `owner` has active stay (`width > 1`), else `{}`."""
    grammar_stay = active_grammar_stay(owner, width)
    return grammar_stay.distribution_kwargs(batch) if grammar_stay is not None else {}


def _tokens_in_stay(
    token_ids: torch.Tensor,
    safe_slots: torch.Tensor,
    stay_mask: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """Return bool [B, K] indicating which tokens have their bit set in stay_mask[slot]."""
    in_vocab = (token_ids >= 0) & (token_ids < vocab_size)
    safe_tok = token_ids.long().clamp(0, vocab_size - 1)
    words = stay_mask[safe_slots[:, None], safe_tok >> 5]
    bit_set = ((words >> (safe_tok & 31)) & 1) != 0
    return in_vocab & bit_set


def effective_grammar_stay_limits(
    token_limits: torch.Tensor | None,
    drafts: torch.Tensor,
    slots: torch.Tensor,
    grammar_enabled: torch.Tensor,
    stay_mask: torch.Tensor,
    stay_active: torch.Tensor,
    vocab_size: int,
    *,
    max_width: int | None = None,
) -> torch.Tensor:
    """Compute per-row verification token limits under two-mask grammar stay.

    For each grammar-constrained row:
    - If `stay_active[row] == 0`, cap at 1 (legacy width-1 decoding).
    - If `stay_active[row] != 0`, allow `min(width, 2 + leading_stay_drafts)`
      columns so the first non-stay draft is verified normally without biasing
      the emitted distribution (dependent only on strictly preceding drafts).
      `truncate_acceptance_by_grammar_stay` then discards any bonus column past
      that first non-stay token.
    - Unconstrained rows (`grammar_enabled[slot] == 0`) keep `token_limits` intact.
    """
    if slots.ndim != 1:
        raise ValueError("slots must be rank-1 [B]")
    batch = slots.shape[0]
    width = drafts.shape[1] + 1 if max_width is None else int(max_width)
    if width < 1:
        raise ValueError("max_width must be positive")
    if drafts.ndim != 2 or drafts.shape[0] != batch or drafts.shape[1] != width - 1:
        raise ValueError(f"drafts must have shape ({batch}, {width - 1})")
    words = stay_mask_words(vocab_size)
    capacity = grammar_enabled.shape[0]
    if stay_mask.shape != torch.Size((capacity, words)) or stay_mask.dtype != torch.int32:
        raise ValueError(f"stay_mask must be Int32 {(capacity, words)}")
    if stay_active.ndim != 1 or stay_active.shape[0] < batch or stay_active.dtype != torch.int32:
        raise ValueError(f"stay_active must be rank-1 Int32 with at least {batch} rows")

    device = slots.device
    if device.type == "cuda":
        out = torch.empty((batch,), dtype=torch.int32, device=device)
        if batch == 0:
            return out
        has_base = token_limits is not None
        base_arg = token_limits.to(torch.int32).contiguous() if has_base else slots
        stay_mask_c = stay_mask.contiguous()
        torch.library.wrap_triton(_grammar_stay_limits_kernel)[(batch,)](
            base_arg,
            drafts,
            slots,
            grammar_enabled.contiguous(),
            stay_mask_c,
            stay_active,
            out,
            drafts.stride(0),
            drafts.stride(1) if drafts.shape[1] > 0 else 1,
            slots.stride(0),
            stay_mask_c.stride(0),
            stay_active.stride(0),
            CAPACITY=capacity,
            WIDTH=width,
            VOCAB_SIZE=vocab_size,
            HAS_BASE_LIMITS=has_base,
            num_warps=1,
        )
        return out

    base = (
        torch.full((batch,), width, dtype=torch.int32, device=device)
        if token_limits is None
        else token_limits.to(torch.int32)
    )
    safe = slots.long().clamp(0, capacity - 1)
    gram_en = grammar_enabled[safe].bool()
    stay_on = stay_active[:batch] != 0

    if width == 1:
        stay_cap = torch.ones((batch,), dtype=torch.int32, device=device)
    else:
        in_stay = _tokens_in_stay(drafts, safe, stay_mask, vocab_size)
        prefix_stay = torch.cumprod(in_stay.to(torch.int32), dim=1)
        stay_cap = (2 + prefix_stay.sum(dim=1, dtype=torch.int32)).clamp_max(width)

    grammar_cap = torch.where(stay_on, stay_cap, torch.ones_like(stay_cap))
    return torch.where(gram_en, torch.minimum(base, grammar_cap), base)


def truncate_acceptance_by_grammar_stay(
    acceptance,
    slots: torch.Tensor,
    grammar_enabled: torch.Tensor,
    stay_mask: torch.Tensor,
    stay_active: torch.Tensor,
    vocab_size: int,
):
    """Defense-in-depth in-place truncation of a SpeculativeAcceptance burst.

    Ensures that for any valid, grammar-constrained row:
    - When `stay_active[row] == 0`, at most 1 token is emitted.
    - When `stay_active[row] != 0`, the burst stops immediately at the first
      emitted token whose bit is 0 in `stay_mask[slot]` (accepting that exit
      token as the final token of the round and masking all later columns to -1).
    """
    token_ids = acceptance.token_ids
    batch, width = token_ids.shape
    capacity = grammar_enabled.shape[0]
    words = stay_mask_words(vocab_size)
    if stay_mask.shape != torch.Size((capacity, words)) or stay_mask.dtype != torch.int32:
        raise ValueError(f"stay_mask must be Int32 {(capacity, words)}")
    if stay_active.ndim != 1 or stay_active.shape[0] < batch or stay_active.dtype != torch.int32:
        raise ValueError(f"stay_active must be rank-1 Int32 with at least {batch} rows")

    if token_ids.device.type == "cuda":
        if batch == 0:
            return acceptance
        stay_mask_c = stay_mask.contiguous()
        torch.library.wrap_triton(_grammar_stay_truncate_kernel)[(batch,)](
            token_ids,
            acceptance.proposed_count,
            acceptance.accepted_drafts,
            acceptance.valid,
            slots,
            grammar_enabled.contiguous(),
            stay_mask_c,
            stay_active,
            token_ids.stride(0),
            token_ids.stride(1),
            acceptance.proposed_count.stride(0),
            acceptance.accepted_drafts.stride(0),
            acceptance.valid.stride(0),
            slots.stride(0),
            stay_mask_c.stride(0),
            stay_active.stride(0),
            CAPACITY=capacity,
            WIDTH=width,
            VOCAB_SIZE=vocab_size,
            num_warps=1,
        )
        return acceptance

    safe = slots.long().clamp(0, capacity - 1)
    gram_en = grammar_enabled[safe].bool()
    stay_on = stay_active[:batch] != 0
    valid = acceptance.valid.bool()

    if width == 1:
        stay_cap = torch.ones((batch,), dtype=torch.int32, device=token_ids.device)
    else:
        in_stay = _tokens_in_stay(token_ids[:, :-1], safe, stay_mask, vocab_size)
        prefix_stay = torch.cumprod(in_stay.to(torch.int32), dim=1)
        stay_cap = 1 + prefix_stay.sum(dim=1, dtype=torch.int32)

    grammar_cap = torch.where(stay_on, stay_cap, torch.ones_like(stay_cap))
    proposed = acceptance.proposed_count
    capped_proposed = torch.where(gram_en, torch.minimum(proposed, grammar_cap), proposed)
    new_proposed = torch.where(valid, capped_proposed, proposed)
    new_accepted = torch.where(
        valid & gram_en,
        torch.minimum(acceptance.accepted_drafts, (new_proposed - 1).clamp_min(0)),
        acceptance.accepted_drafts,
    )
    columns = torch.arange(width, device=token_ids.device, dtype=torch.int32)[None, :]
    drop_mask = valid[:, None] & gram_en[:, None] & (columns >= new_proposed[:, None])
    acceptance.token_ids.masked_fill_(drop_mask, -1)
    acceptance.proposed_count.copy_(new_proposed)
    acceptance.accepted_drafts.copy_(new_accepted)
    return acceptance
