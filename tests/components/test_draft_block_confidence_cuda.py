# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block proposal synchronization reconstructs exact conditional confidence inputs."""

import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                               reason="requires an explicitly assigned CUDA device")


@pytest.mark.parametrize("batch,depth", [(1, 1), (1, 7), (8, 7), (32, 7)])
@torch.no_grad()
def test_canonical_predecessors_replace_divergent_local_chain_under_native_replay(batch, depth):
    from hyperflare_recipes.components.linear import UnquantizedProjection
    from hyperflare_recipes.components.split_draft import PreparedDraftConfidence
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.graphs import PreparedGraphBundle
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    generator = torch.Generator().manual_seed(9824 + batch + depth)
    table = torch.randn((257, 32), generator=generator).to(device, torch.bfloat16)
    hidden = torch.randn((batch, depth, 128), generator=generator).to(device, torch.bfloat16)
    weight = torch.randn((1, 160), generator=generator).to(device)
    pending = torch.arange(batch, device=device, dtype=torch.int64)
    drafts = torch.zeros((batch, depth), dtype=torch.int64, device=device)
    active = torch.ones(batch, dtype=torch.bool, device=device)
    candidates = torch.zeros((batch, depth + 1), dtype=torch.int64, device=device)
    candidates[:, 0].copy_(pending)
    outputs = [torch.empty((batch, depth), device=device) for _ in range(2)]
    graphs, worker = {}, None
    with RecordedPreparationSession(device=device, checkpoint="canonical-proposal-confidence",
            workload_schema="canonical-proposal-confidence-v1", numerical_policy="default") as session:
        owner = SimpleNamespace(block_size=depth, logit_offset=0, session=session)
        source = SimpleNamespace(owner=owner, batch=batch, width=depth + 1,
            draft=SimpleNamespace(head_hidden_shape=tuple(hidden.shape)),
            markov=SimpleNamespace(embed=SimpleNamespace(weight=table)))
        proposal = SimpleNamespace(features={"head_hidden": hidden},
            candidates=candidates, drafts=drafts, active=active)
        serial_features = torch.empty((batch * depth, weight.shape[1]), dtype=weight.dtype, device=device)
        serial_logits = torch.empty((batch * depth, 1), dtype=torch.float32, device=device)
        serial_projection = UnquantizedProjection(serial_features, weight, serial_logits,
            session=session, name="serial").functional(session=session)
        block = PreparedDraftConfidence(source, weight, outputs[1], name="block")
        session.tune(show_progress=False)

        def serial_forward():
            embeddings = [table[torch.where(active, candidates[:, 0], 0)]]
            for position in range(1, depth):
                embeddings.append(table[drafts[:, position - 1]])
            features = torch.cat((hidden, torch.stack(embeddings, dim=1)), dim=-1).to(weight.dtype)
            outputs[0].copy_(serial_projection(features.view(batch * depth, -1)).view(batch, depth).sigmoid())

        def block_forward():
            outputs[1].copy_(block(proposal))

        calls = (compile_forward(serial_forward), compile_forward(block_forward))
        for index, call in enumerate(calls):
            call()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                call()
            graphs[str(index)] = graph
        session.freeze()
        bundle = PreparedGraphBundle(device=0, graphs=graphs, buffers={},
            resources=(session, serial_projection, block, source, proposal, table, hidden, weight, calls))
        worker = bundle.start_worker()
        try:
            for round_id in range(12):
                candidates[:, 0].copy_((pending + 17 * round_id) % 257)
                drafts.copy_((torch.arange(batch * depth, device=device).view(batch, depth) + 11 * round_id) % 257)
                active.copy_((pending + round_id) % 3 != 0)
                outputs[0].fill_(float("nan"))
                outputs[1].fill_(float("nan"))
                torch.cuda.synchronize()
                allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
                for index in range(2):
                    ticket = worker.submit(index)
                    completion = worker.poll(10000)
                    assert completion is not None and completion.ticket == ticket and completion.error is None
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
                assert torch.equal(outputs[0].view(torch.int32), outputs[1].view(torch.int32))
        finally:
            worker.close()
            for graph in graphs.values():
                graph.reset()
