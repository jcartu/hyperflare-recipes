# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState, RUNNING
from ignition.preparation import contract as contract_mod
from ignition.preparation import runtime_core_pb2 as pb

from hyperflare_recipes.components.grammar_stay import (
    GRAMMAR_STAY_ACTIVE_FIELD,
    GRAMMAR_STAY_FIELDS,
    GRAMMAR_STAY_MASK_FIELD,
    GrammarStayBuffers,
    active_grammar_stay,
    effective_grammar_stay_limits,
    grammar_stay_distribution_kwargs,
    truncate_acceptance_by_grammar_stay,
)
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeDistributions,
    PreparedSpeculativeStateCommit,
    SpeculativeAcceptance,
)


def _set_bits(mask: torch.Tensor, slot: int, token_ids: list[int]) -> None:
    for tid in token_ids:
        mask[slot, tid >> 5] |= 1 << (tid & 31)


def _make_request_state(*, capacity: int = 4, vocab_size: int = 64) -> DeviceRequestState:
    state = DeviceRequestState.allocate(torch.device("cpu"), capacity=capacity, vocab_size=vocab_size)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    state.max_new_tokens.fill_(64)
    state.pending_token.fill_(1)
    state.parameters[:, 0] = 1.0  # temperature
    state.parameters[:, 1] = 1.0  # top_p
    state.parameters[:, 2] = 0.0  # min_p
    state.parameters[:, 3] = 1.0  # repetition
    state.parameters[:, 4] = 0.0  # presence
    state.parameters[:, 5] = 0.0  # frequency
    state.top_k.fill_(0)
    return state


def test_grammar_stay_buffers_layout_and_validation():
    bufs = GrammarStayBuffers.allocate(
        request_capacity=8, batch_capacity=4, vocab_size=100, device="cpu"
    )
    assert bufs.stay_mask.shape == (8, 4)
    assert bufs.stay_mask.dtype == torch.int32
    assert bufs.stay_active.shape == (4,)
    assert bufs.stay_active.dtype == torch.int32
    assert GRAMMAR_STAY_FIELDS == (GRAMMAR_STAY_MASK_FIELD, GRAMMAR_STAY_ACTIVE_FIELD)
    assert set(bufs.buffers().keys()) == set(GRAMMAR_STAY_FIELDS)
    dkw = bufs.distribution_kwargs(2)
    assert dkw["grammar_stay_mask"] is bufs.stay_mask
    assert dkw["grammar_stay_active"].shape == (2,)
    bufs.validate(request_capacity=8, batch_capacity=4, vocab_size=100, device="cpu")
    assert bufs.active_for_batch(2).shape == (2,)
    with pytest.raises(ValueError):
        bufs.active_for_batch(5)
    with pytest.raises(ValueError):
        bufs.validate(request_capacity=8, batch_capacity=5, vocab_size=100, device="cpu")


def test_effective_grammar_stay_limits_mixed_batch():
    # Batch of 4 lanes, width=5 (4 drafts):
    # lane 0: unconstrained (grammar_enabled=0) -> keeps base limit 5
    # lane 1: constrained, legacy (stay_active=0) -> capped to 1
    # lane 2: constrained, stay_active=1, drafts=[10, 11, 40(exit), 12] -> verify cap 4 (verifies 10, 11, 40 unbiased; truncates after 40)
    # lane 3: constrained, stay_active=1, drafts=[40(exit), 10, 11, 12] -> verify cap 2 (verifies 40 unbiased; truncates after 40)
    capacity, vocab_size, width = 8, 64, 5
    bufs = GrammarStayBuffers.allocate(
        request_capacity=capacity, batch_capacity=4, vocab_size=vocab_size, device="cpu"
    )
    grammar_enabled = torch.zeros(capacity, dtype=torch.int32)
    grammar_enabled[1] = 1
    grammar_enabled[2] = 1
    grammar_enabled[3] = 1
    for slot in (1, 2, 3):
        _set_bits(bufs.stay_mask, slot, [10, 11, 12, 13])

    bufs.stay_active.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32))
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    drafts = torch.tensor(
        [
            [40, 41, 42, 43],
            [10, 11, 12, 13],
            [10, 11, 40, 12],
            [40, 10, 11, 12],
        ],
        dtype=torch.int64,
    )
    base_limits = torch.tensor([5, 5, 5, 5], dtype=torch.int32)
    eff = effective_grammar_stay_limits(
        base_limits, drafts, slots, grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size
    )
    assert eff.tolist() == [5, 1, 4, 2]

    # All-stay drafts allow full width (5) and respect tighter base_limits (including 0).
    all_stay_drafts = torch.tensor(
        [
            [10, 11, 12, 13],
            [10, 11, 12, 13],
            [10, 11, 12, 13],
            [10, 11, 12, 13],
        ],
        dtype=torch.int64,
    )
    tighter = torch.tensor([4, 5, 5, 0], dtype=torch.int32)
    eff2 = effective_grammar_stay_limits(
        tighter, all_stay_drafts, slots, grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size
    )
    assert eff2.tolist() == [4, 1, 5, 0]

    # Out-of-range / negative draft IDs act as non-stay exit boundaries without crashing.
    bad_drafts = torch.tensor(
        [
            [10, 11, 12, 13],
            [10, 11, 12, 13],
            [10, -1, 11, 12],
            [10, 999, 11, 12],
        ],
        dtype=torch.int64,
    )
    eff3 = effective_grammar_stay_limits(
        None, bad_drafts, slots, grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size
    )
    assert eff3.tolist() == [5, 1, 3, 3]


def test_truncate_acceptance_by_grammar_stay_stops_on_first_exit():
    capacity, vocab_size, batch, width = 4, 64, 4, 4
    bufs = GrammarStayBuffers.allocate(
        request_capacity=capacity, batch_capacity=batch, vocab_size=vocab_size, device="cpu"
    )
    grammar_enabled = torch.tensor([0, 1, 1, 1], dtype=torch.int32)
    for slot in (1, 2, 3):
        _set_bits(bufs.stay_mask, slot, [5, 6, 7, 8])
    # lane 0: unconstrained -> unchanged (4 tokens)
    # lane 1: constrained, stay_active=1, [5, 6, 40(exit), 7] -> truncated to [5, 6, 40, -1] (count=3)
    # lane 2: constrained, stay_active=1, [40(exit), 5, 6, 7] -> truncated to [40, -1, -1, -1] (count=1)
    # lane 3: constrained, stay_active=1, [5, 6, 7, 40(exit)] -> all 4 valid (exit at bonus pos!)
    bufs.stay_active.copy_(torch.tensor([0, 1, 1, 1], dtype=torch.int32))
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    acc = SpeculativeAcceptance.allocate(batch, width, torch.device("cpu"))
    acc.token_ids.copy_(
        torch.tensor(
            [
                [40, 41, 42, 43],
                [5, 6, 40, 7],
                [40, 5, 6, 7],
                [5, 6, 7, 40],
            ],
            dtype=torch.int64,
        )
    )
    acc.proposed_count.fill_(4)
    acc.accepted_drafts.fill_(3)
    acc.offered_drafts.fill_(3)
    acc.valid.fill_(True)

    truncate_acceptance_by_grammar_stay(
        acc, slots, grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size
    )
    assert acc.proposed_count.tolist() == [4, 3, 1, 4]
    assert acc.accepted_drafts.tolist() == [3, 2, 0, 3]
    assert acc.offered_drafts.tolist() == [3, 3, 3, 3]
    assert acc.token_ids.tolist() == [
        [40, 41, 42, 43],
        [5, 6, 40, -1],
        [40, -1, -1, -1],
        [5, 6, 7, 40],
    ]

    # Legacy stay_active=0 caps constrained rows to 1 while leaving invalid rows untouched.
    acc2 = SpeculativeAcceptance.allocate(batch, width, torch.device("cpu"))
    acc2.token_ids.copy_(torch.tensor([[5, 6, 7, 8], [5, 6, 7, 8], [-1, -1, -1, -1], [5, 6, 7, 8]], dtype=torch.int64))
    acc2.proposed_count.copy_(torch.tensor([4, 4, 0, 4], dtype=torch.int32))
    acc2.accepted_drafts.copy_(torch.tensor([3, 3, 0, 3], dtype=torch.int32))
    acc2.offered_drafts.copy_(torch.tensor([3, 3, 0, 3], dtype=torch.int32))
    acc2.valid.copy_(torch.tensor([True, True, False, True], dtype=torch.bool))
    bufs.stay_active.zero_()
    truncate_acceptance_by_grammar_stay(
        acc2, slots, grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size
    )
    assert acc2.proposed_count.tolist() == [4, 1, 0, 1]
    assert acc2.accepted_drafts.tolist() == [3, 0, 0, 0]
    assert acc2.token_ids[1].tolist() == [5, -1, -1, -1]
    assert acc2.token_ids[2].tolist() == [-1, -1, -1, -1]


def test_prepared_speculative_distributions_cpu_stay_validation_and_commit():
    batch, width, vocab_size = 4, 4, 64
    state = _make_request_state(capacity=4, vocab_size=vocab_size)
    state.grammar_enabled.copy_(torch.tensor([0, 1, 1, 1], dtype=torch.int32))
    # Allow tokens {5, 6, 7, 40} for constrained slots; stay subset is {5, 6, 7} (40 is exit).
    bufs = GrammarStayBuffers.allocate(
        request_capacity=4, batch_capacity=batch, vocab_size=vocab_size, device="cpu"
    )
    state.grammar_mask.zero_()
    for slot in (1, 2, 3):
        _set_bits(state.grammar_mask, slot, [5, 6, 7, 40])
        _set_bits(bufs.stay_mask, slot, [5, 6, 7])
    # lane 0: unconstrained
    # lane 1: constrained, legacy (stay_active=0) -> only col 0 valid
    # lane 2: constrained, stay_active=1, drafts=[5, 40(exit), 6] -> cols 0,1,2 valid (verifies 5 & 40 unbiased); col 3 invalid!
    # lane 3: constrained, stay_active=1, drafts=[5, 6, 7] -> cols 0,1,2,3 all valid!
    bufs.stay_active.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32))

    logits = torch.zeros((batch, width, vocab_size), dtype=torch.float32)
    logits[:, :, 5] = 2.0
    logits[:, :, 40] = 1.0
    logits[:, :, 50] = 10.0  # disallowed by allow mask for constrained lanes!
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    generations = torch.ones((batch,), dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    drafts = torch.tensor(
        [
            [50, 50, 50],
            [5, 6, 7],
            [5, 40, 6],
            [5, 6, 7],
        ],
        dtype=torch.int64,
    )

    dist = PreparedSpeculativeDistributions(
        logits,
        state,
        slots,
        generations,
        live_rows,
        drafts,
        grammar_stay_mask=bufs.stay_mask,
        grammar_stay_active=bufs.stay_active,
    )
    dist.prepare_scores()

    assert dist.valid[0].tolist() == [True, True, True, True]
    assert dist.valid[1].tolist() == [True, False, False, False]
    assert dist.valid[2].tolist() == [True, True, True, False]
    assert dist.valid[3].tolist() == [True, True, True, True]

    # Disallowed token 50 is masked to -inf on constrained lanes, untouched on unconstrained lane 0.
    assert torch.isfinite(dist.scores[0, 0, 50])
    assert torch.isneginf(dist.scores[2, 0, 50])
    assert torch.isneginf(dist.scores[2, 1, 50])
    assert torch.isfinite(dist.scores[2, 1, 40])

    # Pair with effective limits + PreparedSpeculativeStateCommit end-to-end.
    eff_limits = effective_grammar_stay_limits(
        torch.full((batch,), width, dtype=torch.int32),
        drafts,
        slots,
        state.grammar_enabled,
        bufs.stay_mask,
        bufs.stay_active,
        vocab_size,
    )
    assert eff_limits.tolist() == [4, 1, 3, 4]

    inputs = torch.zeros((batch, width), dtype=torch.int64)
    inputs[:, 0] = state.pending_token[:batch]
    inputs[:, 1:] = drafts

    acc = SpeculativeAcceptance.allocate(batch, width, torch.device("cpu"))
    acc.token_ids.copy_(
        torch.tensor(
            [
                [50, 50, 50, 50],
                [5, -1, -1, -1],
                [5, 40, -1, -1],
                [5, 6, 7, 40],
            ],
            dtype=torch.int64,
        )
    )
    acc.proposed_count.copy_(torch.tensor([4, 1, 2, 4], dtype=torch.int32))
    acc.accepted_drafts.copy_(torch.tensor([3, 0, 1, 3], dtype=torch.int32))
    acc.offered_drafts.copy_(torch.tensor([3, 0, 1, 3], dtype=torch.int32))
    acc.valid.fill_(True)

    truncate_acceptance_by_grammar_stay(
        acc, slots, state.grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size
    )

    completion = CompletionOutputs.allocate((2, 4, VECTOR_TOKENS_FIELD + width), device=torch.device("cpu"))
    frame = torch.zeros((1,), dtype=torch.int32)
    seq = torch.ones((1,), dtype=torch.int64)
    commit = PreparedSpeculativeStateCommit(
        state, acc, inputs, slots, generations, live_rows, completion, frame, seq,
        logits=logits, token_limits=eff_limits
    )
    out = commit()
    assert out.emitted_count.tolist() == [4, 1, 2, 4]
    assert state.pending_token[:batch].tolist() == [50, 5, 40, 40]
    assert state.generated_tokens[:batch].tolist() == [4, 1, 2, 4]


def test_prepared_speculative_distributions_rejects_mismatched_stay_args():
    state = _make_request_state(capacity=2, vocab_size=32)
    bufs = GrammarStayBuffers.allocate(request_capacity=2, batch_capacity=2, vocab_size=32, device="cpu")
    logits = torch.zeros((2, 2, 32), dtype=torch.float32)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    generations = torch.ones((2,), dtype=torch.int64)
    live_rows = torch.tensor([2], dtype=torch.int32)
    drafts = torch.zeros((2, 1), dtype=torch.int64)

    with pytest.raises(ValueError, match="provided together"):
        PreparedSpeculativeDistributions(
            logits, state, slots, generations, live_rows, drafts, grammar_stay_mask=bufs.stay_mask
        )
    with pytest.raises(ValueError, match="provided together"):
        PreparedSpeculativeDistributions(
            logits, state, slots, generations, live_rows, drafts, grammar_stay_active=bufs.stay_active
        )
    with pytest.raises(ValueError, match="cannot combine 3D"):
        PreparedSpeculativeDistributions(
            logits,
            state,
            slots,
            generations,
            live_rows,
            drafts,
            grammar_masks=torch.zeros((2, 2, 1), dtype=torch.int32),
            grammar_mask_count=torch.ones((2,), dtype=torch.int32),
            grammar_stay_mask=bufs.stay_mask,
            grammar_stay_active=bufs.stay_active,
        )


def test_graph_contracts_binds_grammar_stay_pair():
    from types import SimpleNamespace

    text = contract_mod.text_inputs(8)
    inputs = {
        "speculative": dict(text),
        "mixed": dict(text),
    }
    stay_fields = list(GRAMMAR_STAY_FIELDS)
    sigs = {
        "spec4x4": SimpleNamespace(
            kind="speculative",
            inputs=["row_slot_ids", "sampling_grammar_mask", *stay_fields],
            outputs=[],
            speculation_enabled=True,
            token_capacity=4,
        ),
        "mixed4x4p64": SimpleNamespace(
            kind="mixed",
            inputs=["row_slot_ids", "sampling_grammar_mask", *stay_fields],
            outputs=[],
            speculation_enabled=True,
            token_capacity=4,
        ),
    }
    contracts = {
        entry["graph"]: entry
        for entry in contract_mod.graph_contracts(sigs, inputs, continuation="state_pool", pending=None)
    }
    for gname in ("spec4x4", "mixed4x4p64"):
        by_buf = {b["buffer"]: b for b in contracts[gname]["inputs"]}
        assert by_buf[GRAMMAR_STAY_MASK_FIELD]["source"] == pb.GRAMMAR_STAY_MASK
        assert by_buf[GRAMMAR_STAY_MASK_FIELD]["indexing"] == pb.REQUEST_ROW
        assert by_buf[GRAMMAR_STAY_ACTIVE_FIELD]["source"] == pb.GRAMMAR_STAY_ACTIVE
        assert by_buf[GRAMMAR_STAY_ACTIVE_FIELD]["indexing"] == pb.SUBMISSION_ROW


def test_grammar_stay_verification_preserves_exact_unbiased_exit_distribution():
    """Width-2 counterexample: allow={A,B}, stay={A}, p=q=(0.5, 0.5) must emit P(t0=A)=0.5."""
    vocab_size, width = 32, 2
    token_a, token_b = 5, 6
    bufs = GrammarStayBuffers.allocate(
        request_capacity=2, batch_capacity=2, vocab_size=vocab_size, device="cpu"
    )
    _set_bits(bufs.stay_mask, 0, [token_a])
    bufs.stay_active.copy_(torch.tensor([1, 1], dtype=torch.int32))
    grammar_enabled = torch.tensor([1, 0], dtype=torch.int32)
    slots = torch.tensor([0, 0], dtype=torch.int32)

    # Row 0 drafts A (stay), Row 1 drafts B (exit): BOTH get verify limit 2 (offer 1 draft).
    drafts = torch.tensor([[token_a], [token_b]], dtype=torch.int64)
    limits = effective_grammar_stay_limits(
        torch.tensor([width, width], dtype=torch.int32),
        drafts,
        slots,
        grammar_enabled,
        bufs.stay_mask,
        bufs.stay_active,
        vocab_size,
    )
    assert limits.tolist() == [2, 2]

    # Exact rejection-sampling outcome for p = q = (0.5, 0.5):
    # Both drafts A and B have p/q = 1.0, so verify_chain accepts both drafts with prob 1.
    # Truncating after exit token B yields [A, bonus] (len 2) for draft A and [B] (len 1) for draft B,
    # giving exact marginal P(first_emitted == A) = 0.5 and P(first_emitted == B) = 0.5!
    acc = SpeculativeAcceptance.allocate(2, width, torch.device("cpu"))
    acc.token_ids.copy_(torch.tensor([[token_a, token_b], [token_b, token_a]], dtype=torch.int64))
    acc.proposed_count.copy_(torch.tensor([2, 2], dtype=torch.int32))
    acc.accepted_drafts.copy_(torch.tensor([1, 1], dtype=torch.int32))
    acc.offered_drafts.copy_(torch.tensor([1, 1], dtype=torch.int32))
    acc.valid.fill_(True)

    truncate_acceptance_by_grammar_stay(
        acc, slots, grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size
    )
    assert acc.proposed_count.tolist() == [2, 1]
    assert acc.accepted_drafts.tolist() == [1, 0]
    assert acc.token_ids.tolist() == [[token_a, token_b], [token_b, -1]]
    # Marginal P(first emitted == A) = 0.5 * 1{row0[0]==A} + 0.5 * 1{row1[0]==A} == 0.5
    p_first_a = 0.5 * float(acc.token_ids[0, 0] == token_a) + 0.5 * float(acc.token_ids[1, 0] == token_a)
    assert p_first_a == 0.5


def test_qwen38_identity_unconditionally_tracks_grammar_stay_contract_for_mtp(monkeypatch):
    import json as real_json
    from dataclasses import replace
    from types import SimpleNamespace
    from ignition.parameters import SpeculationParameters
    from hyperflare_recipes.recipes.qwen38 import bootstrap as qwen38_bootstrap

    manifest = SimpleNamespace(
        headers_sha256="a" * 64,
        metadata_sha256={"config.json": "b" * 64},
    )
    cfg_no_mtp = qwen38_bootstrap.PreparationConfig()
    cfg_mtp = qwen38_bootstrap.PreparationConfig(
        parameters=replace(cfg_no_mtp.parameters, speculation=SpeculationParameters(draft_tokens=5))
    )

    captured = []
    orig_dumps = real_json.dumps

    def spy_dumps(obj, *args, **kwargs):
        captured.append(obj)
        return orig_dumps(obj, *args, **kwargs)

    monkeypatch.setattr(qwen38_bootstrap.json, "dumps", spy_dumps)
    id_no_mtp = qwen38_bootstrap._identity(manifest, world_size=1, config=cfg_no_mtp)
    id_mtp = qwen38_bootstrap._identity(manifest, world_size=1, config=cfg_mtp)

    assert id_mtp != id_no_mtp
    assert captured[0]["draft"] is None
    assert captured[1]["draft"]["grammar_stay_contract"] is True


def test_truncate_acceptance_preserves_unconstrained_and_never_inflates_accepted_drafts():
    capacity, vocab_size, batch, width = 4, 64, 4, 4
    bufs = GrammarStayBuffers.allocate(
        request_capacity=capacity, batch_capacity=batch, vocab_size=vocab_size, device="cpu"
    )
    # lane 0: unconstrained (gram_en=0) with accepted_drafts=1, proposed_count=4 -> untouched
    # lane 1: constrained (gram_en=1), stay_active=1, all-stay tokens, accepted_drafts=1 < proposed-1=3 -> stays 1 (never inflated to 3!)
    # lane 2: constrained (gram_en=1), stay_active=1, exit at col 1 -> proposed capped to 2, accepted_drafts=0 < 1 -> stays 0!
    # lane 3: constrained (gram_en=1), stay_active=1, exit at col 1 -> proposed capped to 2, accepted_drafts=3 > 1 -> clamped to 1!
    grammar_enabled = torch.tensor([0, 1, 1, 1], dtype=torch.int32)
    for slot in (1, 2, 3):
        _set_bits(bufs.stay_mask, slot, [5, 6, 7, 8])
    bufs.stay_active.copy_(torch.tensor([1, 1, 1, 1], dtype=torch.int32))
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    acc = SpeculativeAcceptance.allocate(batch, width, torch.device("cpu"))
    acc.token_ids.copy_(
        torch.tensor(
            [
                [40, 41, 42, 43],
                [5, 6, 7, 8],
                [5, 40, 6, 7],
                [5, 40, 6, 7],
            ],
            dtype=torch.int64,
        )
    )
    acc.proposed_count.copy_(torch.tensor([4, 4, 4, 4], dtype=torch.int32))
    acc.accepted_drafts.copy_(torch.tensor([1, 1, 0, 3], dtype=torch.int32))
    acc.offered_drafts.fill_(3)
    acc.valid.fill_(True)

    truncate_acceptance_by_grammar_stay(
        acc, slots, grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size
    )
    assert acc.proposed_count.tolist() == [4, 4, 2, 2]
    assert acc.accepted_drafts.tolist() == [1, 1, 0, 1]
    assert acc.token_ids.tolist() == [
        [40, 41, 42, 43],
        [5, 6, 7, 8],
        [5, 40, -1, -1],
        [5, 40, -1, -1],
    ]


def test_grammar_stay_buffers_width_one_static_skip():
    bufs = GrammarStayBuffers.allocate(request_capacity=4, batch_capacity=2, vocab_size=64, device="cpu")
    grammar_enabled = torch.tensor([1, 1, 0, 0], dtype=torch.int32)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    base_limits = torch.tensor([1, 1], dtype=torch.int32)
    empty_drafts = torch.empty((2, 0), dtype=torch.int64)

    eff = bufs.effective_limits(base_limits, empty_drafts, slots, grammar_enabled, max_width=1)
    assert eff is base_limits

    acc = SpeculativeAcceptance.allocate(2, 1, torch.device("cpu"))
    acc.token_ids.copy_(torch.tensor([[40], [41]], dtype=torch.int64))
    acc.proposed_count.copy_(torch.tensor([1, 1], dtype=torch.int32))
    acc.accepted_drafts.copy_(torch.tensor([0, 0], dtype=torch.int32))
    acc.valid.fill_(True)

    ret = bufs.truncate(acc, slots, grammar_enabled)
    assert ret is acc
    assert acc.proposed_count.tolist() == [1, 1]
    assert acc.token_ids.tolist() == [[40], [41]]


def test_width_one_direct_helpers_and_round_wiring_helpers():
    bufs = GrammarStayBuffers.allocate(request_capacity=4, batch_capacity=2, vocab_size=64, device="cpu")
    grammar_enabled = torch.tensor([1, 0, 0, 0], dtype=torch.int32)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    empty_drafts = torch.empty((2, 0), dtype=torch.int64)

    eff = effective_grammar_stay_limits(
        torch.tensor([2, 3], dtype=torch.int32),
        empty_drafts,
        slots,
        grammar_enabled,
        bufs.stay_mask,
        bufs.stay_active,
        64,
        max_width=1,
    )
    assert eff.tolist() == [1, 3]

    acc = SpeculativeAcceptance.allocate(2, 1, torch.device("cpu"))
    acc.token_ids.copy_(torch.tensor([[40], [41]], dtype=torch.int64))
    acc.proposed_count.copy_(torch.tensor([1, 1], dtype=torch.int32))
    acc.accepted_drafts.copy_(torch.tensor([0, 0], dtype=torch.int32))
    acc.valid.fill_(True)
    truncate_acceptance_by_grammar_stay(
        acc, slots, grammar_enabled, bufs.stay_mask, bufs.stay_active, 64
    )
    assert acc.proposed_count.tolist() == [1, 1]
    assert acc.accepted_drafts.tolist() == [0, 0]
    assert acc.token_ids.tolist() == [[40], [41]]

    from types import SimpleNamespace

    owner_with = SimpleNamespace(grammar_stay=bufs)
    owner_without = SimpleNamespace()
    assert active_grammar_stay(owner_with, 4) is bufs
    assert active_grammar_stay(owner_with, 1) is None
    assert active_grammar_stay(owner_without, 4) is None
    kwargs = grammar_stay_distribution_kwargs(owner_with, 2, 4)
    assert kwargs["grammar_stay_mask"] is bufs.stay_mask
    assert kwargs["grammar_stay_active"].shape == (2,)
    assert grammar_stay_distribution_kwargs(owner_with, 2, 1) == {}
    assert grammar_stay_distribution_kwargs(owner_without, 2, 4) == {}


def test_qwen38_graph_fields_and_contracts_for_speculative_and_mixed():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.qwen38 import bootstrap as qwen38_bootstrap

    bufs = GrammarStayBuffers.allocate(request_capacity=4, batch_capacity=4, vocab_size=64, device="cpu")
    base_fields = ("row_slot_ids",)
    spec_fields = qwen38_bootstrap._speculative_graph_fields(
        base_fields,
        grammar_stay=bufs,
        include_grammar_stay=True,
        extra_fields=("draft_page_tables",),
    )
    mixed_mtp_fields = qwen38_bootstrap._speculative_graph_fields(
        base_fields,
        grammar_stay=bufs,
        include_grammar_stay=True,
        extra_fields=(),
    )
    mixed_no_mtp_fields = qwen38_bootstrap._speculative_graph_fields(
        base_fields,
        grammar_stay=bufs,
        include_grammar_stay=False,
        extra_fields=(),
    )

    assert GRAMMAR_STAY_MASK_FIELD in spec_fields
    assert GRAMMAR_STAY_ACTIVE_FIELD in spec_fields
    assert GRAMMAR_STAY_MASK_FIELD in mixed_mtp_fields
    assert GRAMMAR_STAY_ACTIVE_FIELD in mixed_mtp_fields
    assert "sampling_grammar_mask" in mixed_no_mtp_fields
    assert GRAMMAR_STAY_MASK_FIELD not in mixed_no_mtp_fields
    assert GRAMMAR_STAY_ACTIVE_FIELD not in mixed_no_mtp_fields

    text = contract_mod.text_inputs(8)
    inputs = {"speculative": dict(text), "mixed": dict(text)}
    sigs = {
        "spec4x4": SimpleNamespace(
            kind="speculative",
            inputs=list(spec_fields),
            outputs=[],
            speculation_enabled=True,
            token_capacity=4,
        ),
        "mixed4x4p64": SimpleNamespace(
            kind="mixed",
            inputs=list(mixed_mtp_fields),
            outputs=[],
            speculation_enabled=True,
            token_capacity=4,
        ),
        "mixed4x1p64-no-mtp": SimpleNamespace(
            kind="mixed",
            inputs=list(mixed_no_mtp_fields),
            outputs=[],
            speculation_enabled=False,
            token_capacity=4,
        ),
    }
    contracts = {
        entry["graph"]: entry
        for entry in contract_mod.graph_contracts(sigs, inputs, continuation="state_pool", pending=None)
    }
    for gname in ("spec4x4", "mixed4x4p64"):
        by_buf = {b["buffer"]: b for b in contracts[gname]["inputs"]}
        assert by_buf[GRAMMAR_STAY_MASK_FIELD]["source"] == pb.GRAMMAR_STAY_MASK
        assert by_buf[GRAMMAR_STAY_MASK_FIELD]["indexing"] == pb.REQUEST_ROW
        assert by_buf[GRAMMAR_STAY_ACTIVE_FIELD]["source"] == pb.GRAMMAR_STAY_ACTIVE
        assert by_buf[GRAMMAR_STAY_ACTIVE_FIELD]["indexing"] == pb.SUBMISSION_ROW
    no_mtp_bufs = {b["buffer"] for b in contracts["mixed4x1p64-no-mtp"]["inputs"]}
    assert "row_slot_ids" in no_mtp_bufs
    assert GRAMMAR_STAY_MASK_FIELD not in no_mtp_bufs
    assert GRAMMAR_STAY_ACTIVE_FIELD not in no_mtp_bufs


def test_qwen38_build_speculative_stages_reads_owner_grammar_stay(monkeypatch):
    """Regression for staged.py:1589 where grammar_stay lives on spec_round.owner, not spec_round."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.qwen38 import staged as qwen38_staged
    from hyperflare_recipes.recipes.qwen38.draft_state import DRAFT_RAW_FIELDS

    bufs = GrammarStayBuffers.allocate(request_capacity=4, batch_capacity=4, vocab_size=64, device="cpu")
    device = torch.device("cpu")

    def _build_for(owner_grammar_stay, width: int):
        mtp_cache = SimpleNamespace(
            **{name: torch.zeros((2,), dtype=torch.int32, device=device) for name in DRAFT_RAW_FIELDS}
        )
        owner = SimpleNamespace(
            grammar_stay=owner_grammar_stay,
            mtp_layer_idx=48,
            residual_width=16,
            inputs=SimpleNamespace(
                token_ids=torch.zeros((8,), dtype=torch.int64, device=device),
                page_tables=torch.zeros((4, 2), dtype=torch.int32, device=device),
            ),
            requests=SimpleNamespace(
                consumed_tokens=torch.zeros((4,), dtype=torch.int64, device=device),
                vocab_size=64,
                grammar_enabled=torch.zeros((4,), dtype=torch.int32, device=device),
            ),
            pool=SimpleNamespace(
                region=lambda _name: torch.zeros((4, 16), dtype=torch.bfloat16, device=device),
                rope_delta=torch.zeros((4,), dtype=torch.int64, device=device),
            ),
            cache={48: mtp_cache},
            draft_tables=None,
            draft_rng_generation=None,
            draft_rng_offset=None,
        )
        decoder = SimpleNamespace(
            _functional_requested=True,
            row_shard_dma=False,
            pipelined_prefill=False,
            layer_outputs=None,
            context_capture=None,
            state=SimpleNamespace(
                gdn_partitions=None,
                ple_partitions=None,
                inputs=SimpleNamespace(),
            ),
            weights=SimpleNamespace(steering=None),
            geometry=SimpleNamespace(
                hidden_size=16,
                residual_width=16,
                num_experts_per_tok=2,
            ),
            tokens=8,
            record_layout=None,
            layers=[(None, None, None, None)] * 4,
            reductions=[],
            _tiered_moe=None,
            sample=None,
            _single_row_final_mixer=None,
            final_mixer=None,
            lm_head=None,
        )
        # Intentionally has NO `.grammar_stay` attribute, matching PreparedSpeculativeRound.
        spec_round = SimpleNamespace(
            name=f"spec2x{width}",
            owner=owner,
            decoder=decoder,
            batch=2,
            width=width,
            effective_width=width,
            use_compact_logits=False,
            state=SimpleNamespace(inputs=SimpleNamespace()),
            operations=(None, (), None, None),
            draft=None,
            draft_metadata=None,
            gdn_commit=None,
            absorb=None,
            absorb_metadata=None,
        )
        assert not hasattr(spec_round, "grammar_stay")
        monkeypatch.setattr(
            qwen38_staged,
            "_build_body_stages",
            lambda *args, **kwargs: ([], "norm", False),
        )
        stages = qwen38_staged.build_speculative_stages(spec_round)
        assert stages is not None and len(stages) == 2
        return stages[-1]

    tail_on = _build_for(bufs, width=4)
    tail_off = _build_for(None, width=4)
    tail_w1 = _build_for(bufs, width=1)
    assert tail_on.signature[-1] is True
    assert tail_off.signature[-1] is False
    assert tail_on.signature != tail_off.signature
    assert tail_on.forward.grammar_stay is bufs
    assert tail_off.forward.grammar_stay is None
    assert tail_w1.forward.grammar_stay is None
