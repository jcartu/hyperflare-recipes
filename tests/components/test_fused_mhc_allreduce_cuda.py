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
    from b12x.preparation import PreparationSession
    from ignition.preparation.core_storage import CoreStorage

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
    graph = None
    try:
        with CoreStorage(rank=rank, world=world, device=rank) as storage:
            runtime = create_all_reduce_runtime(
                dist.group.WORLD,
                device,
                max_tokens=8,
                hidden_size=4096,
                ipc=storage.peer_storage,
            )
            try:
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
                prev_comb = (
                    torch.eye(4, dtype=torch.float32, device=device)
                    .expand(8, -1, -1)
                    .contiguous()
                )
                pre_mix = torch.ones((8, 4), dtype=torch.float32, device=device)

                def assert_outputs(outputs, iteration):
                    out, y, a_values, a_scales = outputs
                    reduction = world * (world + 1) // 2 + world * iteration
                    expected_reduction = torch.full_like(x, reduction)
                    torch.testing.assert_close(
                        out,
                        expected_reduction.unsqueeze(1).expand_as(out),
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(y, torch.ones_like(y), rtol=0, atol=0)
                    assert a_values is None
                    assert a_scales is None

                with PreparationSession(
                    device=device, compile_workers=0, autotune=False
                ) as session:
                    operation = PreparedFusedMhcAllReducePostYNorm(
                        (x, residual, prev_post, prev_comb),
                        weights,
                        runtime=runtime,
                        session=session,
                        norm_eps=1e-6,
                    )
                    assert set(operation._runners) == {
                        (False, 0),
                        (True, 0),
                        (True, 1),
                    }
                    dist.barrier()

                    state = channel._ext._state(channel._ptr)
                    assert state.device_slot_selection is False
                    outputs = operation(
                        x, residual, prev_post, prev_comb, pre_mix=pre_mix
                    )
                    torch.cuda.synchronize(device)
                    assert state.device_slot_selection is False
                    assert_outputs(outputs, 0)

                    stream = torch.cuda.Stream(device=device)
                    stream.wait_stream(torch.cuda.current_stream(device))
                    graph = torch.cuda.CUDAGraph()
                    with runtime.capture(stream=stream), torch.cuda.graph(
                        graph, stream=stream
                    ):
                        graph_outputs = operation(
                            x, residual, prev_post, prev_comb, pre_mix=pre_mix
                        )
                    torch.cuda.synchronize(device)
                    assert state.device_slot_selection is True
                    session.freeze()

                    for iteration in (1, 2):
                        x.fill_(rank + 1 + iteration)
                        graph_outputs[0].fill_(float("nan"))
                        graph_outputs[1].fill_(float("nan"))
                        graph.replay()
                        torch.cuda.synchronize(device)
                        assert_outputs(graph_outputs, iteration)
                    dist.barrier()
            finally:
                if graph is not None:
                    graph.reset()
                runtime.close()
    finally:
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
