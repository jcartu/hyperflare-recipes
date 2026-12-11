# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Step-5 round preparation and accepted-context writes with deterministic CPU model outputs."""

from types import SimpleNamespace

import pytest
import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.logprobs import PreparedLogprobs
from ignition.components.sampling import DeviceRequestState, RUNNING
from ignition.preparation.scratch import GraphBufferPool
from hyperflare_recipes.components import causal_draft
from hyperflare_recipes.components.grammar_stay import GrammarStayBuffers
from hyperflare_recipes.components.paged_batch import BatchInputs
from hyperflare_recipes.components.speculation import SpeculativeAcceptance, SpeculativeRngState
from hyperflare_recipes.recipes.step5 import mtp, speculative


@pytest.mark.parametrize("stay,verify_width,emitted", [(None, 3, 3), (False, 1, 1), (True, 2, 1)])
def test_causal_round_saves_only_committed_inputs(monkeypatch, stay, verify_width, emitted):
    width, vocab, hidden = 3, 32, 2
    inputs = BatchInputs.allocate(width, 1, "cpu", capacity=2)
    inputs.row_slot_ids[0], inputs.row_generations[0], inputs.live_rows[0] = 1, 1, 1
    inputs.query_lengths[0], inputs.request_state_rows[1, 0] = width, 2
    state = DeviceRequestState.allocate("cpu", capacity=2, vocab_size=vocab)
    state.generation[1], state.status[1], state.pending_token[1] = 1, RUNNING, 4
    state.max_new_tokens[1] = 10
    state.parameters[1, :4] = torch.tensor([1., 1., 0., 1.])
    regions = {"draft.pending_" + name: torch.full((3, *shape), -1, dtype=dtype)
               for name, shape, dtype in (("count", (1,), torch.int32), ("tokens", (4,), torch.int64),
                                          ("hidden", (4, hidden), torch.float32),
                                          ("embedding", (4, hidden), torch.float32))}
    regions["draft.pending_count"][2] = 0
    for name in ("draft.target_hidden", "draft0.hidden", "draft1.hidden"):
        regions[name] = torch.zeros(3, hidden, dtype=torch.bfloat16)
    pool = SimpleNamespace(backing=torch.empty(0), last_hidden=torch.full((3, hidden), -1.),
                           reserved_region=regions.__getitem__)
    owner = SimpleNamespace(inputs=inputs, requests=state, pool=pool,
        weights=SimpleNamespace(config=SimpleNamespace(hidden=hidden, vocabulary=vocab),
            shard=SimpleNamespace(world_size=1), embedding=torch.empty(vocab, hidden), draft=range(3)),
        collectives=dict(runtime=None, coordinator=None, embedding_runtime=None, vocabulary_runtime=None), session=None,
        completion=CompletionOutputs.allocate((2, 2, VECTOR_TOKENS_FIELD + width), device="cpu"),
        frame=torch.zeros(1, dtype=torch.int32), sequence=torch.ones(1, dtype=torch.int64),
        rng=SpeculativeRngState.allocate("cpu", capacity=2), offset=torch.zeros(2, dtype=torch.int64),
        generation=torch.zeros(2, dtype=torch.int64), workspace=None, overlap=False,
        scratch=SimpleNamespace(rows=lambda tokens, samples: None),
        draft_scratch=SimpleNamespace(embedding=torch.empty(6, hidden), rows=lambda tokens, samples: None))
    if stay is not None:
        owner.grammar_stay = GrammarStayBuffers.allocate(request_capacity=2, batch_capacity=2,
                                                         vocab_size=vocab, device="cpu")
        state.grammar_enabled[1], state.grammar_mask[1, 0] = 1, (1 << 5) | (1 << 6) | (1 << 7)
        owner.grammar_stay.stay_active[0] = int(stay)
        owner.grammar_stay.stay_mask[1, 0] = 1 << 6  # draft 5 exits the grammar state

    validator = SimpleNamespace(validation_input=torch.ones(1), validation_sum=torch.ones(1),
        validate=lambda: (torch.ones(1), torch.ones(1)), functional=lambda: None,
        begin=lambda totals, *, present: SimpleNamespace(lengths=inputs.query_lengths[:1]))
    monkeypatch.setattr(causal_draft, "PreparedBatch", lambda *a, **kw: validator)

    class Decoder:
        def __init__(self, weights, scratch, metadata, pool, **kwargs):
            self.metadata = metadata
            self.scratch = SimpleNamespace(hidden=torch.empty(width, hidden), embedding=torch.empty(width, hidden),
                                           logits=torch.full((width, vocab), -torch.inf))

        def __call__(self):
            tokens = self.metadata.token_ids
            self.scratch.embedding.copy_(tokens[:, None])
            self.auxiliary = self.scratch.embedding + 10
            self.scratch.hidden.copy_(self.auxiliary + 10)
            self.scratch.logits.scatter_(1, tokens[:, None] + 1, 0.)

        def commit(self, counts):
            assert counts.tolist() == [emitted]

    def embedding(weight, ids, local, output, **kwargs):
        return SimpleNamespace(lookup=lambda: local.copy_(ids[:, None]), gather=output.copy_)

    class Predictor:
        def __init__(self, index, weights, scratch, metadata, pool, output, *, cache_only, logits, **kwargs):
            self.cache_only, self.logits, self.metadata = cache_only, logits, metadata
            self.layer = SimpleNamespace(attention=SimpleNamespace(commit=lambda count: None))

        def __call__(self, previous):
            if self.logits is not None:
                ids = self.metadata.token_ids[self.metadata.sample_indices]
                self.logits.fill_(-torch.inf).scatter_(1, ids[:, None] + 1, 0.)

    monkeypatch.setattr(speculative, "PreparedDecoder", Decoder)
    monkeypatch.setattr(mtp, "PreparedShardedEmbedding", embedding)
    monkeypatch.setattr(mtp, "PreparedPredictor", Predictor)

    # Exercise target scoring and state commit with point-mass proposal and target distributions.
    target = causal_draft.PreparedSpeculativeDistributions
    monkeypatch.setattr(target, "prepare", target.prepare_scores)

    def filter_target(self, scratch, logits, **kwargs):
        self._prepare_scores(scratch, logits, **kwargs)
        assert scratch["valid"].tolist() == [[i < verify_width for i in range(width)]]
        return scratch["scores"].softmax(-1)

    def propose(self, scratch, logits, *, sampled, **kwargs):
        sampled.copy_(logits[:, 0].argmax(-1))
        scratch["probabilities"].copy_(logits.softmax(-1))
        scratch["valid"].fill_(True)

    def verify(self, scratch, q, p, valid, *, drafts, token_limits=None, **kwargs):
        limit = self.token_limits if token_limits is None else token_limits
        assert limit.tolist() == [verify_width]
        torch.testing.assert_close(q[:, :verify_width-1], p[:, :verify_width-1])
        out = SpeculativeAcceptance.allocate(1, width, "cpu")
        out.token_ids.copy_(p.argmax(-1))
        out.offered_drafts.fill_(verify_width - 1)
        out.accepted_drafts.copy_(out.offered_drafts)
        out.proposed_count.fill_(verify_width)
        out.valid.fill_(True)
        return out

    monkeypatch.setattr(target, "run", filter_target)
    proposal = causal_draft.PreparedDraftDistribution
    monkeypatch.setattr(proposal, "prepare", lambda self: None)
    monkeypatch.setattr(proposal, "functional", lambda self, *, session: None)
    monkeypatch.setattr(proposal, "run", propose)
    chain = causal_draft.PreparedStochasticVerification
    monkeypatch.setattr(chain, "prepare", lambda self: None)
    monkeypatch.setattr(chain, "run", verify)
    monkeypatch.setattr(PreparedLogprobs, "prepare", lambda self: None)

    round_ = speculative.PreparedRound(owner, 1, width, "speculative1x3",
                                       buffers=GraphBufferPool("cpu", chunk_bytes=1024).cursor())
    round_.prepare()
    _, acceptance, committed = round_()
    assert committed.emitted_count.tolist() == [emitted]
    assert acceptance.token_ids[0, :emitted].tolist() == list(range(5, 5 + emitted))
    assert state.pending_token[1].item() == 4 + emitted
    assert state.generated_tokens.tolist() == [0, emitted]
    assert regions["draft.pending_count"].flatten().tolist() == [-1, -1, emitted]
    expected = list(range(4, 4 + emitted))
    assert regions["draft.pending_tokens"][2].tolist() == expected + [0] * (4 - emitted)
    for field, offset in (("embedding", 0), ("hidden", 10)):
        assert regions["draft.pending_" + field][2, :, 0].tolist() == [x + offset for x in expected] + [0] * (4 - emitted)
    assert pool.last_hidden[:, 0].tolist() == [-1, -1, expected[-1] + 20]
