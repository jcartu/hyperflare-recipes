# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Speculative round orchestration for Step-5 causal MTP."""

from dataclasses import dataclass

from hyperflare_recipes.components.causal_draft import PreparedCausalDraftRound

from .decoder import PreparedDecoder
from .mtp import PreparedAcceptedContext, PreparedProposals


@dataclass
class SpeculativePreparation:
    """Shared preparation state for Step-5 speculative rounds."""

    weights: object
    pool: object
    inputs: object
    requests: object
    scratch: object
    draft_scratch: object
    session: object
    workspace: object
    collectives: dict
    overlap: bool
    completion: object
    frame: object
    sequence: object
    rng: object
    offset: object
    generation: object
    sampling_scratch: object = None

    def release_examples(self):
        self.scratch = self.draft_scratch = None


class PreparedRound(PreparedCausalDraftRound):
    def __init__(self, owner, batch, width, name):
        def context(weights, metadata, pool, **kwargs):
            return PreparedAcceptedContext(weights, metadata, pool)

        super().__init__(owner, batch, width, name, decoder_factory=PreparedDecoder,
            context_factory=context, proposal_factory=PreparedProposals)
