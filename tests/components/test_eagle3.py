# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for EAGLE-3 feedback, private KV, and target-space proposals."""

from dataclasses import replace

import pytest
import torch

from hyperflare_recipes.components.eagle3 import Eagle3Config, Eagle3Weights, PreparedEagle3Draft
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions
from ignition.components.sampling import DeviceRequestState, RequestAdmission
from ignition.preparation.rebuild_manifest import declare_weights, declared_views


@pytest.fixture
def operands():
    rng = torch.Generator().manual_seed(731)
    c = Eagle3Config(hidden_size=16, intermediate_size=23, num_heads=4, num_kv_heads=2,
                     vocab_size=29, draft_vocab_size=5, capacity=4, theta=37., rms_norm_eps=1e-4)

    def matrix(rows, cols):
        return torch.randn(rows, cols, generator=rng) / cols**0.5

    def scale():
        return torch.rand(16, generator=rng) + 0.5

    w = Eagle3Weights(fc=matrix(16, 48), embedding=matrix(29, 16), input_norm=scale(),
                      hidden_norm=scale(), qkv=matrix(32, 32), output=matrix(16, 16),
                      post_attention_norm=scale(), gate_up=matrix(46, 16), down=matrix(16, 23),
                      norm=scale(), lm_head=matrix(5, 16), d2t=torch.tensor([28, 6, 0, 19, 11]))
    features = tuple(matrix(2, 16).bfloat16() for _ in range(3))
    return c, w, Metadata.allocate(2, 2, 1, "cpu"), features


def _reference(c, w, features, first_token):
    """Decode a single unpadded sequence with separate projections and complex RoPE."""
    def norm(x, scale):
        return x / (x.square().mean() + c.rms_norm_eps).sqrt() * scale

    hidden = sum(weight @ layer.double() for weight, layer in zip(w.fc.double().chunk(3, 1), features))
    token = first_token
    width = c.hidden_size // c.num_heads
    q, k, v = w.qkv.double().split((c.hidden_size, c.num_kv_heads * width, c.num_kv_heads * width))
    gate, up = w.gate_up.double().chunk(2)
    history = []
    for position in range(c.capacity):
        angles = position / c.theta ** (torch.arange(0, width, 2, dtype=torch.float64) / width)

        def rotate(x):
            real, imag = x.reshape(-1, width).chunk(2, dim=1)
            rotated = torch.complex(real, imag) * torch.exp(1j * angles)
            return torch.cat((rotated.real, rotated.imag), dim=1)

        source = torch.cat((norm(w.embedding[token].double(), w.input_norm), norm(hidden, w.hidden_norm)))
        query = rotate(q @ source)
        history.append(torch.stack((rotate(k @ source), (v @ source).reshape(-1, width))))
        keys, values = torch.stack(history).unbind(1)
        heads = []
        for head, vector in enumerate(query):
            group = head // (c.num_heads // c.num_kv_heads)
            scores = keys[:, group] @ vector / width**0.5
            heads.append(scores.softmax(0) @ values[:, group])
        residual = hidden + w.output.double() @ torch.cat(heads)
        x = norm(residual, w.post_attention_norm)
        g = gate @ x
        hidden = residual + w.down.double() @ (g * g.sigmoid() * (up @ x))
        logits = w.lm_head.double() @ norm(hidden, w.norm)
        index = logits.argmax()
        token = index if w.d2t is None else w.d2t[index]
        yield hidden.float(), torch.stack(history).float(), logits.float(), token


@pytest.mark.parametrize("compact", [True, False])
def test_rollout_matches_independent_prefixes(operands, compact):
    c, w, metadata, features = operands
    if not compact:
        c = replace(c, draft_vocab_size=c.vocab_size)
        w = replace(w, d2t=None, lm_head=w.embedding)
    draft = PreparedEagle3Draft(c, w, metadata)
    state = draft.begin(*features)
    tokens = torch.tensor([27, 4])  # Valid target embeddings outside the compact support.
    refs = [_reference(c, w, rows, token) for rows, token in zip(zip(*features), tokens)]
    storage = [state.kv.data_ptr(), state.hidden.data_ptr(), state.lengths.data_ptr()]
    state.kv.fill_(123.)
    for length in range(1, c.capacity + 1):
        logits = draft.step(state, tokens, torch.tensor([True, True]))
        tokens = draft.greedy(logits)
        for row, reference in enumerate(refs):
            hidden, kv, scores, token = next(reference)
            torch.testing.assert_close(state.hidden[row], hidden, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(state.kv[row, :length], kv, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(logits[row], scores, atol=1e-5, rtol=1e-5)
            assert tokens[row] == token
        assert (state.lengths == length).all()
        assert (state.kv[:, length:] == 123.).all()
        assert storage == [state.kv.data_ptr(), state.hidden.data_ptr(), state.lengths.data_ptr()]


def test_fixed_graph_handles_divergent_rows_invalid_ids_and_full_cache(operands):
    c, w, metadata, features = operands
    draft = PreparedEagle3Draft(c, w, metadata)
    state = draft.begin(*features)
    reference = draft.begin(*features)

    @torch.compile(fullgraph=True, dynamic=False, backend="eager")
    def advance(tokens, active):
        scores = draft.step(state, tokens, active)
        return draft.greedy(scores), draft.target_logits(scores)

    cases = [([0, 28], [True, False]), ([-1, 29], [True, True]),
             ([3, 27], [True, True]), ([4, 5], [True, False]),
             ([1, 6], [True, True]), ([2, 7], [True, True])]
    for ids, mask in cases:
        tokens, active = torch.tensor(ids), torch.tensor(mask)
        previous = (state.hidden.clone(), state.kv.clone(), state.lengths.clone())
        selected, dense = advance(tokens, active)
        expected = draft.step(reference, tokens, active)
        assert torch.equal(selected, draft.greedy(expected))
        assert torch.equal(dense, draft.target_logits(expected))
        for row, token in enumerate(ids):
            if mask[row] and 0 <= token < c.vocab_size and previous[2][row] < c.capacity:
                assert state.lengths[row] == previous[2][row] + 1
                assert selected[row] in w.d2t
            else:
                assert selected[row] == -1 and dense[row].isneginf().all()
                for before, after in zip(previous, (state.hidden, state.kv, state.lengths)):
                    assert torch.equal(before[row], after[row])
    assert state.lengths.tolist() == [4, 3]


def test_bf16_feedback_and_ties_are_repeatable(operands):
    c, w, metadata, features = operands
    w = Eagle3Weights(**{k: v.bfloat16() if v.is_floating_point() else v for k, v in vars(w).items()})
    draft = PreparedEagle3Draft(c, w, metadata)
    states = [draft.begin(*features) for _ in range(2)]
    tokens = torch.tensor([10, 22])
    for _ in range(c.capacity):
        left, right = (draft.step(s, tokens, torch.tensor([True, True])) for s in states)
        assert torch.equal(left, right) and torch.isfinite(left).all()
        tokens = draft.greedy(left)
    assert states[0].kv.dtype == torch.bfloat16
    assert torch.equal(states[0].kv, states[1].kv)
    tied = torch.tensor([[1., 0., 1., -1., 1.], [0., 3., 3., 2., 1.]])
    assert draft.greedy(tied).tolist() == [28, 6]
    assert draft.target_ids(torch.tensor([-1, 5])).tolist() == [-1, -1]


def test_target_distribution_preserves_support_and_prefix_penalties(operands):
    c, w, metadata, _ = operands
    draft = PreparedEagle3Draft(c, w, metadata)
    requests = DeviceRequestState.allocate("cpu", vocab_size=c.vocab_size, capacity=2)
    for row in range(2):
        requests.admit(row, RequestAdmission(generation=1, seed=7, frequency_penalty=0.5), [28])
    policy = (requests, torch.arange(2, dtype=torch.int32), torch.ones(2, dtype=torch.int64),
              torch.tensor([2], dtype=torch.int32), torch.tensor([[6], [28]]))
    logits = torch.tensor([[3., 2., 1., 0., -1.], [1., 2., 3., 4., 5.]])
    proposal = draft.distribution(logits, *policy, prefix_offset=1, seed=torch.tensor([7, 8]),
                                  offset=torch.tensor([0, 0]), sampled=torch.empty(2, dtype=torch.int64))
    # Draft sampling runs on CUDA. The ordinary CPU scoring path accepts the same target IDs.
    scoring = PreparedSpeculativeDistributions(proposal.logits, *policy, prefix_offset=proposal.prefix_offset)
    scoring.prepare_scores()
    expected = torch.full((2, 1, 29), -torch.inf)
    expected[:, 0, [28, 6, 0, 19, 11]] = torch.tensor([[2.5, 1.5, 1., 0., -1.], [0., 2., 3., 4., 5.]])
    assert scoring.valid.all()
    assert torch.equal(scoring.scores, expected)
    assert proposal.probabilities.shape == expected.shape


def test_large_compact_head_maps_last_id_without_truncating_support(operands):
    c, w, metadata, features = operands
    c = replace(c, draft_vocab_size=32000, vocab_size=154000)
    w = replace(w, embedding=w.embedding[0].expand(c.vocab_size, -1),
                lm_head=w.lm_head[0].expand(c.draft_vocab_size, -1), d2t=torch.arange(122000, 154000))
    draft = PreparedEagle3Draft(c, w, metadata)
    scores = draft.step(draft.begin(*features), torch.tensor([0, 153999]), torch.tensor([True, True]))
    assert scores.shape == (2, 32000)
    dense = draft.target_logits(scores)
    assert dense[:, :, :122000].isneginf().all()
    assert torch.equal(dense[:, 0, 122000:], scores)
    assert draft.target_ids(torch.tensor([31999, 32000])).tolist() == [153999, -1]


@pytest.mark.parametrize("mapping", [None, [-1, 0, 1, 2, 3], [0, 1, 2, 3, 29], [1, 1, 2, 3, 4],
                                      [1, 2], [0., 1., 2., 3., 4.]])
def test_invalid_mapping_rejected_before_decode(operands, mapping):
    c, w, metadata, _ = operands
    with pytest.raises(ValueError, match="d2t"):
        PreparedEagle3Draft(c, replace(w, d2t=None if mapping is None else torch.tensor(mapping)), metadata)


@pytest.mark.parametrize("change", [dict(capacity=0), dict(num_heads=0), dict(hidden_size=12),
                                    dict(num_kv_heads=3), dict(draft_vocab_size=30),
                                    dict(theta=float("inf")), dict(rms_norm_eps=0.)])
def test_invalid_geometry(operands, change):
    with pytest.raises(ValueError):
        replace(operands[0], **change)


def test_static_contract_rejects_mismatches_before_mutation(operands):
    c, w, metadata, features = operands
    for name in ("fc", "qkv", "embedding", "lm_head", "gate_up", "norm"):
        with pytest.raises(ValueError, match=name):
            PreparedEagle3Draft(c, replace(w, **{name: getattr(w, name)[:-1]}), metadata)
    with pytest.raises(ValueError, match="row per sequence"):
        PreparedEagle3Draft(c, w, Metadata.allocate(4, 2, 1, "cpu"))
    draft = PreparedEagle3Draft(c, w, metadata)
    with pytest.raises(ValueError, match="target feature"):
        draft.begin(features[0][:1], *features[1:])
    state = draft.begin(*features)
    before = state.hidden.clone()
    tokens, active = torch.tensor([2, 3]), torch.tensor([True, False])
    with pytest.raises(ValueError, match="tokens"):
        draft.step(state, tokens.int(), active)
    with pytest.raises(ValueError, match="active"):
        draft.step(state, tokens, active[:1])
    with pytest.raises(ValueError, match="kv"):
        draft.step(replace(state, kv=state.kv[:, :-1]), tokens, active)
    assert torch.equal(before, state.hidden) and not state.kv.any() and not state.lengths.any()
    declaration = declare_weights(w, components=("weights",))
    stored = {id(tensor) for _, _, tensor, _, _ in declared_views(declaration)}
    assert stored == {id(tensor) for tensor in vars(w).values()}
