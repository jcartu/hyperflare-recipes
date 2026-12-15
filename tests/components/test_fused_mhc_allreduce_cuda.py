# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Live PCIe oneshot channels retain fused mHC preparation and launch support."""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires assigned CUDA devices and FLARE_RUN_TP_CUDA_TESTS=1",
)


def _rank(rank, world, rendezvous):
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.collectives import create_all_reduce_runtime
    from hyperflare_recipes.components.mhc import MHCWeights
    from hyperflare_recipes.components.mhc_overlap import (
        PreparedFusedMhcAllReducePostYNorm,
        _channel_sentinel_capacity_bytes,
        supports_fused_mhc_allreduce,
    )

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=10),
    )
    runtime = None
    try:
        with CoreStorage(rank=rank, world=world, device=rank) as storage:
            coordinator = CollectivePreparation(dist.group.WORLD)
            runtime = create_all_reduce_runtime(
                dist.group.WORLD,
                device,
                max_tokens=8,
                hidden_size=4096,
                ipc=storage.peer_storage,
                algorithm_override="oneshot",
            )
            channel = runtime.for_stream()
            assert _channel_sentinel_capacity_bytes(channel) == 8 * 4096 * 2
            assert supports_fused_mhc_allreduce(
                runtime, 8, 4096, torch.bfloat16, device=device
            )

            weights = MHCWeights(
                fn=torch.zeros((24, 4 * 4096), dtype=torch.float32, device=device),
                scale=torch.zeros((3,), dtype=torch.float32, device=device),
                base=torch.zeros((24,), dtype=torch.float32, device=device),
                norm=torch.ones((4096,), dtype=torch.bfloat16, device=device),
            )
            x = torch.full((8, 4096), rank + 1, dtype=torch.bfloat16, device=device)
            residual = torch.zeros((8, 4, 4096), dtype=torch.bfloat16, device=device)
            prev_post = torch.ones((8, 4), dtype=torch.float32, device=device)
            prev_comb = torch.eye(4, dtype=torch.float32, device=device).expand(8, -1, -1).contiguous()
            pre_mix = torch.ones((8, 4), dtype=torch.float32, device=device)
            with RecordedPreparationSession(
                device=device,
                checkpoint="fused-mhc-live-channel",
                workload_schema="bf16-pcie-oneshot",
                numerical_policy="source-dtype",
                coordinator=coordinator,
            ) as session:
                operation = PreparedFusedMhcAllReducePostYNorm(
                    (x, residual, prev_post, prev_comb),
                    weights,
                    runtime=runtime,
                    session=session,
                    norm_eps=1e-6,
                )
                session.tune(show_progress=False)
                dist.barrier()
                outputs = operation(x, residual, prev_post, prev_comb, pre_mix=pre_mix)
                torch.cuda.synchronize(device)
                assert all(output is None or torch.isfinite(output).all() for output in outputs)
                session.freeze()
    finally:
        if runtime is not None:
            runtime.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_live_pcie_channel_prepares_and_launches_fused_mhc(tmp_path, world):
    if torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} assigned GPUs")
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("fused mHC all-reduce requires SM120 or newer")
    mp.spawn(
        _rank,
        args=(world, (tmp_path / "rendezvous").as_uri()),
        nprocs=world,
        join=True,
    )
