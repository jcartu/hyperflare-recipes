# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shard index constants survive disposable-storage clearing and AOT rebinding."""

import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                              reason="requires an assigned CUDA device")


class _ColumnForward:
    def __init__(self, rank):
        from hyperflare_recipes.components.parallel import TensorParallelShard
        from hyperflare_recipes.recipes.kimi3.decoder import DecoderStorage

        config = SimpleNamespace(hidden=7168, text={"routed_expert_hidden_size": 3584})
        self.storage = DecoderStorage.allocate(config, TensorParallelShard(rank, 16), "cuda:0")
        self.hidden = torch.arange(4 * 7168, dtype=torch.float32, device="cuda:0").view(4, 7168)
        self.latent = torch.arange(4 * 3584, dtype=torch.float32, device="cuda:0").view(4, 3584)
        self.output = dict(hidden=torch.empty((4, 448), device="cuda:0"),
                           latent=torch.empty((4, 224), device="cuda:0"))

    def __call__(self):
        self.output["hidden"].copy_(self.hidden.index_select(1, self.storage.hidden_columns))
        self.output["latent"].copy_(self.latent.index_select(1, torch.arange(224, device=self.latent.device) + self.storage.latent_begin))


@torch.no_grad()
def test_shard_columns_survive_export_scratch_clearing(tmp_path):
    from ignition.preparation.aot import aot_forward
    from qualify.disposable_verify import verify_graph_catalog_export_zeroing
    from ignition.preparation.disposable import storage_ranges

    torch.cuda.set_device(0)
    first = _ColumnForward(0)
    artifact = tmp_path / "columns.bin"
    aot_forward(first).save_compiled_function(str(artifact))
    for rank in (0, 15):
        forward = _ColumnForward(rank)
        with artifact.open("rb") as source:
            compiled = torch.compiler.load_compiled_function(source)
        compiled(forward)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                compiled(forward)
            torch.cuda.synchronize()
            verify_graph_catalog_export_zeroing(
                {f"rank-{rank}": graph},
                storage_ranges(forward.output),
                read_outputs=lambda _name, fwd=forward: {
                    "hidden": fwd.output["hidden"],
                    "latent": fwd.output["latent"],
                },
                reference_fn=lambda _name, fwd=forward, r=rank: {
                    "hidden": fwd.hidden[:, r * 448:(r + 1) * 448],
                    "latent": fwd.latent[:, r * 224:(r + 1) * 224],
                },
                device=0,
                check_zero_allocations=True,
            )
        finally:
            graph.reset()
