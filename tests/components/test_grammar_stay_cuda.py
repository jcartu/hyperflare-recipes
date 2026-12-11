# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA Triton, FlashInfer verify_chain, and CUDA-graph verification for two-mask grammar stay."""

from __future__ import annotations

import os

import pytest
import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState, RUNNING

from hyperflare_recipes.components.grammar_stay import (
    GrammarStayBuffers,
    effective_grammar_stay_limits,
    truncate_acceptance_by_grammar_stay,
)
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeDistributions,
    PreparedSpeculativeStateCommit,
    PreparedStochasticVerification,
    SpeculativeAcceptance,
    SpeculativeRngState,
)
from hyperflare_recipes.components.vocabulary_topk import (
    PreparedSparseChainVerification,
    PreparedVocabularyTopKDistributions,
)

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host",
)


def _set_bits(mask: torch.Tensor, slot: int, token_ids: list[int]) -> None:
    cpu = mask[slot].cpu()
    for tid in token_ids:
        cpu[tid >> 5] |= 1 << (tid & 31)
    mask[slot].copy_(cpu)


def _make_cuda_state(*, capacity: int = 4, vocab_size: int = 256, top_k: int = 0) -> DeviceRequestState:
    dev = torch.device("cuda:0")
    state = DeviceRequestState.allocate(dev, capacity=capacity, vocab_size=vocab_size)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    state.max_new_tokens.fill_(64)
    state.pending_token.fill_(1)
    state.parameters[:, 0] = 1.0
    state.parameters[:, 1] = 1.0
    state.parameters[:, 2] = 0.0
    state.parameters[:, 3] = 1.0
    state.parameters[:, 4] = 0.0
    state.parameters[:, 5] = 0.0
    state.top_k.fill_(top_k)
    state.seed.copy_(torch.arange(1, capacity + 1, dtype=torch.int64, device=dev))
    return state


def test_cuda_dense_speculative_stay_triton_flashinfer_and_commit():
    dev = torch.device("cuda:0")
    batch, width, vocab_size = 4, 4, 256
    state = _make_cuda_state(capacity=4, vocab_size=vocab_size)
    state.grammar_enabled.copy_(torch.tensor([0, 1, 1, 1], dtype=torch.int32, device=dev))
    state.grammar_mask.zero_()
    bufs = GrammarStayBuffers.allocate(
        request_capacity=4, batch_capacity=batch, vocab_size=vocab_size, device=dev
    )
    for slot in (1, 2, 3):
        _set_bits(state.grammar_mask, slot, [5, 6, 7, 40])
        _set_bits(bufs.stay_mask, slot, [5, 6, 7])
    bufs.stay_active.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=dev))

    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    generations = torch.ones((batch,), dtype=torch.int64, device=dev)
    live_rows = torch.tensor([batch], dtype=torch.int32, device=dev)
    drafts = torch.tensor(
        [
            [50, 50, 50],  # lane 0: unconstrained -> full width 4
            [5, 6, 7],     # lane 1: constrained legacy (stay_active=0) -> width 1
            [5, 40, 6],    # lane 2: stay_active=1, exit at draft_1=40 -> verify 3 cols, emit 2 ([5, 40])
            [5, 6, 7],     # lane 3: stay_active=1, all stay -> full width 4 ([5, 6, 7, 40])
        ],
        dtype=torch.int64,
        device=dev,
    )
    eff_limits = effective_grammar_stay_limits(
        torch.full((batch,), width, dtype=torch.int32, device=dev),
        drafts,
        slots,
        state.grammar_enabled,
        bufs.stay_mask,
        bufs.stay_active,
        vocab_size,
    )
    assert eff_limits.cpu().tolist() == [4, 1, 3, 4]

    # Sharp target logits matching drafts on accepted positions, with bonus 40 on lane 3.
    logits = torch.full((batch, width, vocab_size), -30.0, dtype=torch.float32, device=dev)
    logits[0, :, 50] = 20.0
    logits[1, :, 5] = 20.0
    logits[1, :, 50] = 40.0  # disallowed by allow mask -> must be masked out!
    logits[2, 0, 5] = 20.0
    logits[2, 1, 40] = 20.0
    logits[2, 2, 6] = 20.0
    logits[2, :, 50] = 40.0  # disallowed by allow mask!
    logits[3, 0, 5] = 20.0
    logits[3, 1, 6] = 20.0
    logits[3, 2, 7] = 20.0
    logits[3, 3, 40] = 20.0
    logits[3, :, 50] = 40.0

    dist = PreparedSpeculativeDistributions(
        logits,
        state,
        slots,
        generations,
        live_rows,
        drafts,
        grammar_stay_mask=bufs.stay_mask,
        grammar_stay_active=bufs.stay_active,
        token_limits=eff_limits,
    )
    dist.prepare()
    target_probs = dist()
    torch.cuda.synchronize()

    assert dist.valid[0].cpu().tolist() == [True, True, True, True]
    assert dist.valid[1].cpu().tolist() == [True, False, False, False]
    assert dist.valid[2].cpu().tolist() == [True, True, True, False]
    assert dist.valid[3].cpu().tolist() == [True, True, True, True]
    assert float(target_probs[2, 0, 50]) == 0.0
    assert float(target_probs[2, 1, 40]) > 0.99

    draft_probs = torch.zeros((batch, width - 1, vocab_size), dtype=torch.float32, device=dev)
    for r in range(batch):
        for c in range(width - 1):
            draft_probs[r, c, drafts[r, c]] = 1.0
    rng = SpeculativeRngState.allocate(dev, capacity=4)
    verify = PreparedStochasticVerification(
        draft_probs,
        drafts,
        target_probs,
        state,
        slots,
        generations,
        live_rows,
        rng=rng,
        target_valid=dist.valid,
        token_limits=eff_limits,
    )
    verify.prepare()
    acc = verify()
    truncate_acceptance_by_grammar_stay(
        acc, slots, state.grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size
    )
    torch.cuda.synchronize()

    assert acc.valid.cpu().tolist() == [True, True, True, True]
    assert acc.proposed_count.cpu().tolist() == [4, 1, 2, 4]
    assert acc.accepted_drafts.cpu().tolist() == [3, 0, 1, 3]
    assert acc.token_ids[0].cpu().tolist() == [50, 50, 50, 50]
    assert acc.token_ids[1].cpu().tolist() == [5, -1, -1, -1]
    assert acc.token_ids[2].cpu().tolist() == [5, 40, -1, -1]
    assert acc.token_ids[3].cpu().tolist() == [5, 6, 7, 40]

    inputs = torch.zeros((batch, width), dtype=torch.int64, device=dev)
    inputs[:, 0] = state.pending_token[:batch]
    inputs[:, 1:] = drafts
    completion = CompletionOutputs.allocate((2, 4, VECTOR_TOKENS_FIELD + width), device=dev)
    frame = torch.zeros((1,), dtype=torch.int32, device=dev)
    seq = torch.ones((1,), dtype=torch.int64, device=dev)
    commit = PreparedSpeculativeStateCommit(
        state, acc, inputs, slots, generations, live_rows, completion, frame, seq,
        logits=logits, rng=rng, token_limits=eff_limits,
    )
    commit.prepare()
    out = commit()
    torch.cuda.synchronize()
    assert out.emitted_count.cpu().tolist() == [4, 1, 2, 4]
    assert state.pending_token[:batch].cpu().tolist() == [50, 5, 40, 40]
    assert state.generated_tokens[:batch].cpu().tolist() == [4, 1, 2, 4]


def test_cuda_vocabulary_topk_and_sparse_chain_stay():
    dev = torch.device("cuda:0")
    batch, width, vocab_size = 4, 4, 256
    state = _make_cuda_state(capacity=4, vocab_size=vocab_size, top_k=16)
    state.grammar_enabled.copy_(torch.tensor([0, 1, 1, 1], dtype=torch.int32, device=dev))
    state.grammar_mask.zero_()
    bufs = GrammarStayBuffers.allocate(
        request_capacity=4, batch_capacity=batch, vocab_size=vocab_size, device=dev
    )
    for slot in (1, 2, 3):
        _set_bits(state.grammar_mask, slot, [5, 6, 7, 40])
        _set_bits(bufs.stay_mask, slot, [5, 6, 7])
    bufs.stay_active.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=dev))

    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    generations = torch.ones((batch,), dtype=torch.int64, device=dev)
    live_rows = torch.tensor([batch], dtype=torch.int32, device=dev)
    drafts = torch.tensor(
        [
            [50, 50, 50],
            [5, 6, 7],
            [5, 40, 6],
            [5, 6, 7],
        ],
        dtype=torch.int64,
        device=dev,
    )
    eff_limits = effective_grammar_stay_limits(
        torch.full((batch,), width, dtype=torch.int32, device=dev),
        drafts,
        slots,
        state.grammar_enabled,
        bufs.stay_mask,
        bufs.stay_active,
        vocab_size,
    )
    logits = torch.full((batch, width, vocab_size), -30.0, dtype=torch.float32, device=dev)
    logits[0, :, 50] = 20.0
    logits[1, :, 5] = 20.0
    logits[2, 0, 5] = 20.0
    logits[2, 1, 40] = 20.0
    logits[2, 2, 6] = 20.0
    logits[3, 0, 5] = 20.0
    logits[3, 1, 6] = 20.0
    logits[3, 2, 7] = 20.0
    logits[3, 3, 40] = 20.0

    topk = PreparedVocabularyTopKDistributions(
        logits,
        state,
        slots,
        generations,
        live_rows,
        drafts,
        start=0,
        runtime=None,
        session=None,
        coordinator=None,
        name="topk.stay_test",
        max_top_k=16,
        grammar_stay_mask=bufs.stay_mask,
        grammar_stay_active=bufs.stay_active,
        token_limits=eff_limits,
    )
    topk.prepare()
    target_ids, target_probs, target_valid = topk()
    torch.cuda.synchronize()

    assert target_valid[0].cpu().tolist() == [True, True, True, True]
    assert target_valid[1].cpu().tolist() == [True, False, False, False]
    assert target_valid[2].cpu().tolist() == [True, True, True, False]
    assert target_valid[3].cpu().tolist() == [True, True, True, True]

    draft_support_ids = drafts.unsqueeze(-1).contiguous()
    draft_support_probs = torch.ones((batch, width - 1, 1), dtype=torch.float32, device=dev)
    rng = SpeculativeRngState.allocate(dev, capacity=4)
    sparse_verify = PreparedSparseChainVerification(
        draft_support_ids,
        draft_support_probs,
        drafts,
        target_ids,
        target_probs,
        state,
        slots,
        generations,
        live_rows,
        rng=rng,
        target_valid=target_valid,
        token_limits=eff_limits,
    )
    sparse_verify.prepare()
    acc = sparse_verify()
    truncate_acceptance_by_grammar_stay(
        acc, slots, state.grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size
    )
    torch.cuda.synchronize()

    assert acc.valid.cpu().tolist() == [True, True, True, True]
    assert acc.proposed_count.cpu().tolist() == [4, 1, 2, 4]
    assert acc.token_ids[2].cpu().tolist() == [5, 40, -1, -1]
    assert acc.token_ids[3].cpu().tolist() == [5, 6, 7, 40]


def test_cuda_graph_capture_and_replay_with_dynamic_stay_active():
    dev = torch.device("cuda:0")
    batch, width, vocab_size = 2, 4, 256
    state = _make_cuda_state(capacity=2, vocab_size=vocab_size)
    state.grammar_enabled.fill_(1)
    state.grammar_mask.zero_()
    bufs = GrammarStayBuffers.allocate(
        request_capacity=2, batch_capacity=batch, vocab_size=vocab_size, device=dev
    )
    for slot in (0, 1):
        _set_bits(state.grammar_mask, slot, [5, 6, 7, 40])
        _set_bits(bufs.stay_mask, slot, [5, 6, 7])
    bufs.stay_active.copy_(torch.tensor([1, 1], dtype=torch.int32, device=dev))

    slots = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    generations = torch.ones((batch,), dtype=torch.int64, device=dev)
    live_rows = torch.tensor([batch], dtype=torch.int32, device=dev)
    drafts = torch.tensor([[5, 6, 7], [5, 40, 6]], dtype=torch.int64, device=dev)
    base_limits = torch.full((batch,), width, dtype=torch.int32, device=dev)
    eff_limits = torch.full((batch,), width, dtype=torch.int32, device=dev)

    logits = torch.full((batch, width, vocab_size), -30.0, dtype=torch.float32, device=dev)
    logits[0, 0, 5] = 20.0
    logits[0, 1, 6] = 20.0
    logits[0, 2, 7] = 20.0
    logits[0, 3, 40] = 20.0
    logits[1, 0, 5] = 20.0
    logits[1, 1, 40] = 20.0
    logits[1, 2, 6] = 20.0

    draft_probs = torch.zeros((batch, width - 1, vocab_size), dtype=torch.float32, device=dev)
    for r in range(batch):
        for c in range(width - 1):
            draft_probs[r, c, drafts[r, c]] = 1.0

    dist = PreparedSpeculativeDistributions(
        logits, state, slots, generations, live_rows, drafts,
        grammar_stay_mask=bufs.stay_mask, grammar_stay_active=bufs.stay_active,
        token_limits=eff_limits,
    )
    dist.prepare()
    rng = SpeculativeRngState.allocate(dev, capacity=2)
    verify = PreparedStochasticVerification(
        draft_probs, drafts, dist.probabilities, state, slots, generations, live_rows,
        rng=rng, target_valid=dist.valid, token_limits=eff_limits,
    )
    verify.prepare()

    def step():
        eff_limits.copy_(
            effective_grammar_stay_limits(
                base_limits, drafts, slots, state.grammar_enabled,
                bufs.stay_mask, bufs.stay_active, vocab_size,
            )
        )
        dist()
        verify()
        truncate_acceptance_by_grammar_stay(
            verify.output, slots, state.grammar_enabled,
            bufs.stay_mask, bufs.stay_active, vocab_size,
        )

    # Warmup then capture in a CUDA graph!
    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()

    # Replay 1: stay_active = [1, 1] -> full burst on lane 0 (4), stop-on-exit on lane 1 (2)
    bufs.stay_active.copy_(torch.tensor([1, 1], dtype=torch.int32, device=dev))
    graph.replay()
    torch.cuda.synchronize()
    assert verify.output.proposed_count.cpu().tolist() == [4, 2]
    assert verify.output.token_ids[1].cpu().tolist() == [5, 40, -1, -1]

    # Replay 2: toggle stay_active = [0, 0] in-place without re-capturing -> legacy width 1 on both!
    bufs.stay_active.copy_(torch.tensor([0, 0], dtype=torch.int32, device=dev))
    graph.replay()
    torch.cuda.synchronize()
    assert verify.output.proposed_count.cpu().tolist() == [1, 1]
    assert verify.output.token_ids[0].cpu().tolist() == [5, -1, -1, -1]
    assert verify.output.token_ids[1].cpu().tolist() == [5, -1, -1, -1]


def test_cuda_monte_carlo_unbiased_exit_distribution_4096_trials():
    """Real FlashInfer verify_chain Monte Carlo on CUDA: allow={A,B}, stay={A}, p=q=(0.5, 0.5).

    Verifies empirically across 4096 independent GPU trials that P(first_emitted == A) ~ 0.50
    (not 0.75!) and that ZERO trials ever emit a token after exit token B.
    """
    dev = torch.device("cuda:0")
    batch, width, vocab_size = 64, 2, 128
    trials = 64  # 64 * 64 = 4096 independent trials!
    token_a, token_b = 5, 6

    state = _make_cuda_state(capacity=batch, vocab_size=vocab_size)
    state.grammar_enabled.fill_(1)
    state.grammar_mask.zero_()
    bufs = GrammarStayBuffers.allocate(
        request_capacity=batch, batch_capacity=batch, vocab_size=vocab_size, device=dev
    )
    for s in range(batch):
        _set_bits(state.grammar_mask, s, [token_a, token_b])
        _set_bits(bufs.stay_mask, s, [token_a])
    bufs.stay_active.fill_(1)

    slots = torch.arange(batch, dtype=torch.int32, device=dev)
    generations = torch.ones((batch,), dtype=torch.int64, device=dev)
    live_rows = torch.tensor([batch], dtype=torch.int32, device=dev)

    # Exact uniform target & draft distribution over {A, B}: p = q = (0.5, 0.5).
    target_probs = torch.zeros((batch, width, vocab_size), dtype=torch.float32, device=dev)
    target_probs[:, :, token_a] = 0.5
    target_probs[:, :, token_b] = 0.5
    draft_probs = torch.zeros((batch, width - 1, vocab_size), dtype=torch.float32, device=dev)
    draft_probs[:, :, token_a] = 0.5
    draft_probs[:, :, token_b] = 0.5

    rng = SpeculativeRngState.allocate(dev, capacity=batch)
    drafts = torch.full((batch, width - 1), token_a, dtype=torch.int64, device=dev)
    eff_limits = torch.full((batch,), width, dtype=torch.int32, device=dev)
    verify = PreparedStochasticVerification(
        draft_probs, drafts, target_probs, state, slots, generations, live_rows,
        rng=rng, token_limits=eff_limits,
    )
    verify.prepare()

    gen = torch.Generator(device=dev).manual_seed(20261208)
    count_a = 0
    total = 0
    for step_idx in range(trials):
        # Fresh i.i.d. uniform drafts from q = (0.5, 0.5) over {A, B}.
        coin = torch.randint(0, 2, (batch, 1), generator=gen, device=dev)
        drafts.copy_(torch.where(coin == 0, token_a, token_b))
        eff_limits.copy_(
            effective_grammar_stay_limits(
                torch.full((batch,), width, dtype=torch.int32, device=dev),
                drafts, slots, state.grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size,
            )
        )
        rng.target_offset.fill_(step_idx * 8)
        rng.generation.fill_(1)
        acc = verify()
        truncate_acceptance_by_grammar_stay(
            acc, slots, state.grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size
        )
        t0 = acc.token_ids[:, 0]
        cnt = acc.proposed_count
        # Invariant: whenever t0 == B (exit), proposed_count MUST be 1 (NEVER emit past B)!
        assert bool((cnt[t0 == token_b] == 1).all()), "emitted past non-stay exit token!"
        # Whenever t0 == A (stay), proposed_count MUST be 2 (full burst accepted since p == q)!
        assert bool((cnt[t0 == token_a] == 2).all()), "stay token failed to keep full burst!"
        count_a += int((t0 == token_a).sum().item())
        total += batch

    freq_a = count_a / total
    assert 0.46 <= freq_a <= 0.54, f"biased first-token distribution: P(A)={freq_a:.4f} (expected ~0.50)"


def test_cuda_monte_carlo_unbiased_exit_distribution_rejection_resampling_4096_trials():
    """Real FlashInfer verify_chain Monte Carlo on CUDA with p != q:
    allow={A,B}, stay={A}, q=(0.9 A, 0.1 B), p=(0.3 A, 0.7 B).

    Draft A is accepted with prob p(A)/q(A) = 1/3 and rejected with prob 2/3,
    resampling from residual normalize(max(p - q, 0)) = (0, 1) -> B.
    Draft B is accepted with prob min(1, p(B)/q(B)) = 1.0 -> B.
    Across 4096 independent GPU trials:
      - P(first_emitted == A) = 0.9 * (1/3) = 0.30
      - P(first_emitted == B) = 0.1 * 1.0 + 0.9 * (2/3) = 0.70
      - Whenever first_emitted == B (whether accepted directly OR resampled on rejection),
        proposed_count MUST be 1 (never emit past non-stay exit token B).
      - Whenever first_emitted == A, proposed_count MUST be 2 (stay token keeps bonus).
    """
    dev = torch.device("cuda:0")
    batch, width, vocab_size = 64, 2, 128
    trials = 64  # 64 * 64 = 4096 independent trials
    token_a, token_b = 5, 6

    state = _make_cuda_state(capacity=batch, vocab_size=vocab_size)
    state.grammar_enabled.fill_(1)
    state.grammar_mask.zero_()
    bufs = GrammarStayBuffers.allocate(
        request_capacity=batch, batch_capacity=batch, vocab_size=vocab_size, device=dev
    )
    for s in range(batch):
        _set_bits(state.grammar_mask, s, [token_a, token_b])
        _set_bits(bufs.stay_mask, s, [token_a])
    bufs.stay_active.fill_(1)

    slots = torch.arange(batch, dtype=torch.int32, device=dev)
    generations = torch.ones((batch,), dtype=torch.int64, device=dev)
    live_rows = torch.tensor([batch], dtype=torch.int32, device=dev)

    target_probs = torch.zeros((batch, width, vocab_size), dtype=torch.float32, device=dev)
    target_probs[:, :, token_a] = 0.3
    target_probs[:, :, token_b] = 0.7
    draft_probs = torch.zeros((batch, width - 1, vocab_size), dtype=torch.float32, device=dev)
    draft_probs[:, :, token_a] = 0.9
    draft_probs[:, :, token_b] = 0.1

    rng = SpeculativeRngState.allocate(dev, capacity=batch)
    drafts = torch.full((batch, width - 1), token_a, dtype=torch.int64, device=dev)
    eff_limits = torch.full((batch,), width, dtype=torch.int32, device=dev)
    verify = PreparedStochasticVerification(
        draft_probs, drafts, target_probs, state, slots, generations, live_rows,
        rng=rng, token_limits=eff_limits,
    )
    verify.prepare()

    gen = torch.Generator(device=dev).manual_seed(20261211)
    count_a = 0
    count_b = 0
    total = 0
    for step_idx in range(trials):
        u = torch.rand((batch, 1), generator=gen, device=dev)
        drafts.copy_(torch.where(u < 0.9, token_a, token_b))
        eff_limits.copy_(
            effective_grammar_stay_limits(
                torch.full((batch,), width, dtype=torch.int32, device=dev),
                drafts, slots, state.grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size,
            )
        )
        rng.target_offset.fill_(step_idx * 8)
        rng.generation.fill_(1)
        acc = verify()
        truncate_acceptance_by_grammar_stay(
            acc, slots, state.grammar_enabled, bufs.stay_mask, bufs.stay_active, vocab_size
        )
        t0 = acc.token_ids[:, 0]
        cnt = acc.proposed_count
        assert bool(((t0 == token_a) | (t0 == token_b)).all()), "emitted token outside allow mask!"
        assert bool((cnt[t0 == token_b] == 1).all()), "emitted past non-stay exit token on p != q!"
        assert bool((cnt[t0 == token_a] == 2).all()), "accepted stay token failed to keep bonus!"
        count_a += int((t0 == token_a).sum().item())
        count_b += int((t0 == token_b).sum().item())
        total += batch

    freq_a = count_a / total
    freq_b = count_b / total
    assert 0.26 <= freq_a <= 0.34, f"biased first-token distribution: P(A)={freq_a:.4f} (expected ~0.30)"
    assert 0.66 <= freq_b <= 0.74, f"biased first-token distribution: P(B)={freq_b:.4f} (expected ~0.70)"


def test_cuda_fused_triton_stay_limits_and_truncate_bit_exact_and_graph_replay():
    """Verify fused Triton stay-limits and truncate kernels match CPU reference bit-exact
    across unconstrained fast-path, legacy grammar, active stay, edge slots/tokens, and
    CUDA-Graph dynamic replay."""
    device = torch.device("cuda")
    vocab_size, capacity, batch, width = 96, 8, 6, 4

    bufs_cpu = GrammarStayBuffers.allocate(
        request_capacity=capacity, batch_capacity=batch, vocab_size=vocab_size, device="cpu"
    )
    for tok in (5, 7, 11, 33, 65):
        bufs_cpu.stay_mask[2, tok >> 5] |= 1 << (tok & 31)
        bufs_cpu.stay_mask[3, tok >> 5] |= 1 << (tok & 31)
        bufs_cpu.stay_mask[4, tok >> 5] |= 1 << (tok & 31)
    bufs_cpu.stay_active.copy_(torch.tensor([0, 0, 1, 1, 1, 1], dtype=torch.int32))

    grammar_enabled_cpu = torch.tensor([0, 1, 1, 1, 1, 1, 0, 0], dtype=torch.int32)
    slots_cpu = torch.tensor([0, 1, 2, 3, 4, 99], dtype=torch.int32)
    drafts_cpu = torch.tensor(
        [
            [40, 41, 42],
            [5, 7, 11],
            [5, 7, 40],
            [40, 5, 7],
            [-1, 5, 7],
            [5, 7, 11],
        ],
        dtype=torch.int64,
    )
    base_limits_cpu = torch.tensor([4, 4, 4, 4, 0, 4], dtype=torch.int32)

    bufs_gpu = GrammarStayBuffers(
        stay_mask=bufs_cpu.stay_mask.to(device),
        stay_active=bufs_cpu.stay_active.to(device),
        vocab_size=vocab_size,
    )
    grammar_enabled_gpu = grammar_enabled_cpu.to(device)
    slots_gpu = slots_cpu.to(device)
    drafts_gpu = drafts_cpu.to(device)
    base_limits_gpu = base_limits_cpu.to(device)

    for lim_cpu, lim_gpu in ((base_limits_cpu, base_limits_gpu), (None, None)):
        ref = effective_grammar_stay_limits(
            lim_cpu,
            drafts_cpu,
            slots_cpu,
            grammar_enabled_cpu,
            bufs_cpu.stay_mask,
            bufs_cpu.stay_active,
            vocab_size,
            max_width=width,
        )
        got = effective_grammar_stay_limits(
            lim_gpu,
            drafts_gpu,
            slots_gpu,
            grammar_enabled_gpu,
            bufs_gpu.stay_mask,
            bufs_gpu.stay_active,
            vocab_size,
            max_width=width,
        )
        assert torch.equal(got.cpu(), ref), f"limits mismatch: {got.cpu().tolist()} vs {ref.tolist()}"

    def _make_acc(dev):
        acc = SpeculativeAcceptance.allocate(batch, width, dev)
        acc.token_ids.copy_(
            torch.tensor(
                [
                    [40, 41, 42, 43],
                    [5, 7, 11, 33],
                    [5, 7, 40, 65],
                    [40, 5, 7, 11],
                    [5, 40, 7, 11],
                    [40, 41, 42, 43],
                ],
                dtype=torch.int64,
                device=dev,
            )
        )
        acc.proposed_count.copy_(torch.tensor([4, 4, 4, 4, 4, 4], dtype=torch.int32, device=dev))
        acc.accepted_drafts.copy_(torch.tensor([3, 3, 3, 3, 0, 2], dtype=torch.int32, device=dev))
        acc.valid.copy_(torch.tensor([True, True, True, True, True, False], dtype=torch.bool, device=dev))
        return acc

    acc_cpu = _make_acc(torch.device("cpu"))
    acc_gpu = _make_acc(device)
    truncate_acceptance_by_grammar_stay(
        acc_cpu, slots_cpu, grammar_enabled_cpu, bufs_cpu.stay_mask, bufs_cpu.stay_active, vocab_size
    )
    truncate_acceptance_by_grammar_stay(
        acc_gpu, slots_gpu, grammar_enabled_gpu, bufs_gpu.stay_mask, bufs_gpu.stay_active, vocab_size
    )
    assert torch.equal(acc_gpu.token_ids.cpu(), acc_cpu.token_ids)
    assert torch.equal(acc_gpu.proposed_count.cpu(), acc_cpu.proposed_count)
    assert torch.equal(acc_gpu.accepted_drafts.cpu(), acc_cpu.accepted_drafts)

    acc_g = _make_acc(device)
    lim_out = torch.empty((batch,), dtype=torch.int32, device=device)

    lim_out.copy_(
        bufs_gpu.effective_limits(base_limits_gpu, drafts_gpu, slots_gpu, grammar_enabled_gpu, max_width=width)
    )
    bufs_gpu.truncate(acc_g, slots_gpu, grammar_enabled_gpu)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        lim_out.copy_(
            bufs_gpu.effective_limits(
                base_limits_gpu, drafts_gpu, slots_gpu, grammar_enabled_gpu, max_width=width
            )
        )
        bufs_gpu.truncate(acc_g, slots_gpu, grammar_enabled_gpu)

    # Replay 1: all unconstrained (fast path)
    grammar_enabled_gpu.zero_()
    acc_g.token_ids.fill_(40)
    acc_g.proposed_count.fill_(4)
    acc_g.accepted_drafts.fill_(3)
    acc_g.valid.fill_(True)
    base_limits_gpu.fill_(4)
    graph.replay()
    torch.cuda.synchronize(device)
    assert lim_out.cpu().tolist() == [4, 4, 4, 4, 4, 4]
    assert acc_g.proposed_count.cpu().tolist() == [4, 4, 4, 4, 4, 4]
    assert (acc_g.token_ids.cpu() == 40).all()

    # Replay 2: all constrained, stay_active=[0, 0, 1, 1, 1, 0]
    grammar_enabled_gpu.fill_(1)
    bufs_gpu.stay_active.copy_(torch.tensor([0, 0, 1, 1, 1, 0], dtype=torch.int32, device=device))
    acc_g.token_ids.copy_(
        torch.tensor(
            [
                [5, 7, 11, 33],
                [5, 7, 11, 33],
                [5, 7, 40, 65],
                [40, 5, 7, 11],
                [5, 40, 7, 11],
                [5, 7, 11, 33],
            ],
            dtype=torch.int64,
            device=device,
        )
    )
    acc_g.proposed_count.fill_(4)
    acc_g.accepted_drafts.fill_(3)
    acc_g.valid.fill_(True)
    graph.replay()
    torch.cuda.synchronize(device)
    assert lim_out.cpu().tolist() == [1, 1, 4, 2, 2, 1]
    assert acc_g.proposed_count.cpu().tolist() == [1, 1, 3, 1, 2, 1]
    assert acc_g.accepted_drafts.cpu().tolist() == [0, 0, 2, 0, 1, 0]
    graph.reset()
