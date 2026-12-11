# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live CUDA graph-catalog export-disposable zeroing and poisoning verification tests."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from qualify.disposable_verify import (
    fill_disposable_ranges,
    verify_graph_catalog_export_zeroing,
    verify_prepared_model_export_zeroing,
    zero_export_disposable_ranges,
)
from ignition.components.completion import CompletionOutputs
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.graphs import PreparedGraphBundle
from ignition.preparation.scratch import ScratchArena

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


@torch.no_grad()
def test_cuda_memset_sync_and_stream_preserve_guard_bytes():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    backing = torch.full((4096,), 0x3C, dtype=torch.uint8, device=device)
    base = backing.untyped_storage().data_ptr()
    ranges = [(base + 256, 1024), (base + 2048, 512)]

    zero_export_disposable_ranges(ranges, device=device)
    assert torch.all(backing[:256] == 0x3C)
    assert torch.all(backing[256:1280] == 0x00)
    assert torch.all(backing[1280:2048] == 0x3C)
    assert torch.all(backing[2048:2560] == 0x00)
    assert torch.all(backing[2560:] == 0x3C)

    stream = torch.cuda.Stream(device=device)
    fill_disposable_ranges(ranges, fill_byte=0xA5, device=device, stream=stream)
    assert torch.all(backing[:256] == 0x3C)
    assert torch.all(backing[256:1280] == 0xA5)
    assert torch.all(backing[1280:2048] == 0x3C)
    assert torch.all(backing[2048:2560] == 0xA5)
    assert torch.all(backing[2560:] == 0x3C)


@pytest.mark.parametrize("raw_handle", [False, True], ids=["torch-stream", "driver-handle"])
def test_injected_fill_returns_with_stream_writes_complete(raw_handle):
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    completed = torch.cuda.Event()
    with torch.cuda.stream(stream):
        backing = torch.zeros(64, dtype=torch.uint8, device=device)
    base = backing.data_ptr()

    def enqueue(address, byte, size):
        with torch.cuda.stream(stream):
            backing.narrow(0, address - base, size).fill_(byte)
            completed.record(stream)

    fill_disposable_ranges(
        [(base + 16, 32)], fill_byte=0xA5, memset_fn=enqueue,
        device=device if raw_handle else None, stream=stream.cuda_stream if raw_handle else stream,
    )
    assert completed.query()
    assert backing.tolist() == [0] * 16 + [0xA5] * 32 + [0] * 16


@torch.no_grad()
def test_cuda_multi_graph_catalog_passes_zero_and_poison_with_zero_allocations():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    arena = ScratchArena(device)
    completion = CompletionOutputs.allocate((2, 2, 20), device=device)
    hidden_scratch, logits_scratch = arena.views(
        ((16, 128), torch.bfloat16),
        ((16, 64), torch.float32),
    )

    x = torch.randn((16, 128), dtype=torch.bfloat16, device=device)
    w = torch.randn((128, 64), dtype=torch.bfloat16, device=device)
    state = torch.zeros((2, 64), dtype=torch.float32, device=device)
    out = torch.empty((16, 64), dtype=torch.float32, device=device)

    def _run_decode():
        hidden_scratch[:2].copy_(x[:2] * 1.5)
        logits_scratch[:2].copy_(torch.mm(hidden_scratch[:2], w).float())
        state.add_(logits_scratch[:2] * 0.25)
        out[:2].copy_(logits_scratch[:2] + state)
        completion.records[0, 0, :4].copy_(out[0, :4].to(torch.int32))

    def _run_prefill():
        hidden_scratch.copy_(x * 0.5)
        logits_scratch.copy_(torch.mm(hidden_scratch, w).float())
        state[0].add_(logits_scratch[0] * 0.1)
        out.copy_(logits_scratch + state[0:1])
        completion.records[0, 1, :4].copy_(out[1, :4].to(torch.int32))

    def _capture(fn):
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            fn()
        stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            fn()
        torch.cuda.synchronize(device)
        return g

    g_decode = _capture(_run_decode)
    g_prefill = _capture(_run_prefill)
    try:
        zero_ranges = (*storage_ranges([arena.tensor]), *completion.zero_ranges())
        prepared = SimpleNamespace(
            serving_graphs={"decode-b2": g_decode, "prefill-16": g_prefill},
            export_zero_ranges=zero_ranges,
            buffers={
                "inputs": x,
                "weights": w,
                "state": state,
                "out": out,
                "completion_records": completion.records,
            },
            device=device,
        )
        report = verify_prepared_model_export_zeroing(
            prepared,
            read_outputs=lambda name: {
                "out": out[:2] if name == "decode-b2" else out,
                "state": state,
                "completion": completion.records[0, 0, :4]
                if name == "decode-b2"
                else completion.records[0, 1, :4],
            },
            exclude_dynamic=False,
            persistent_buffers={"inputs": x, "weights": w, "state": state, "out": out},
            graph_order=("decode-b2", "prefill-16", "decode-b2"),
            snapshot_state=lambda _name: state.clone(),
            restore_state=lambda _name, saved: state.copy_(saved),
            fill_bytes=(0x00, 0xA5, 0x5A),
            check_zero_allocations=True,
        )
        assert report.graph_names == ("decode-b2", "prefill-16", "decode-b2")
        assert report.total_bytes_cleared_per_replay >= arena.tensor.nbytes
    finally:
        g_decode.reset()
        g_prefill.reset()


@torch.no_grad()
def test_cuda_graph_poisoning_catches_zero_reliant_scratch_bug():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    inp = torch.arange(32, dtype=torch.int32, device=device)
    scratch = torch.zeros(32, dtype=torch.int32, device=device)
    out = torch.zeros(32, dtype=torch.int32, device=device)

    def _buggy():
        # Relies on scratch starting at zero without writing it first!
        scratch.add_(inp)
        out.copy_(scratch)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        _buggy()
    stream.synchronize()
    scratch.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _buggy()
    torch.cuda.synchronize(device)
    try:
        scratch.zero_()
        with pytest.raises(AssertionError, match="fill 0xa5"):
            verify_graph_catalog_export_zeroing(
                {"buggy-decode": graph},
                storage_ranges(scratch),
                read_outputs=lambda _name: out,
                fill_bytes=(0x00, 0xA5),
                device=device,
                check_zero_allocations=True,
            )
    finally:
        graph.reset()


@torch.no_grad()
def test_cuda_non_blocking_stream_custom_replay_fenced_and_stream_inferred_device():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    inp = torch.arange(64, dtype=torch.float32, device=device)
    scratch = torch.empty(64, dtype=torch.float32, device=device)
    out = torch.empty(64, dtype=torch.float32, device=device)
    replay_stream = torch.cuda.Stream(device=device)

    def _fn():
        scratch.copy_(inp * 2.5)
        out.copy_(scratch - 1.25)

    with torch.cuda.stream(replay_stream):
        _fn()
    replay_stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=replay_stream):
        _fn()
    torch.cuda.synchronize(device)
    try:
        # Custom replay_fn launches asynchronously on a non-blocking stream without syncing;
        # the verifier must fence completion before reading outputs and checking allocator stats.
        def _async_replay(_name, g):
            with torch.cuda.stream(replay_stream):
                g.replay()

        report = verify_graph_catalog_export_zeroing(
            {"async-stream-graph": graph},
            storage_ranges(scratch),
            read_outputs=lambda _name: out,
            replay_fn=_async_replay,
            fill_bytes=(0x00, 0xA5),
            device=None,
            stream=replay_stream,
            check_zero_allocations=True,
        )
        assert report.graph_names == ("async-stream-graph",)
        assert report.total_bytes_cleared_per_replay >= scratch.nbytes
    finally:
        graph.reset()


@torch.no_grad()
def test_cuda_native_graph_executor_catalog_verification():
    import flare_heliopause

    if not hasattr(flare_heliopause, "GraphReplayWorker"):
        pytest.skip("flare_heliopause built without native qualification feature (GraphReplayWorker)")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    inp = torch.arange(64, dtype=torch.float32, device=device)
    scratch = torch.empty(64, dtype=torch.float32, device=device)
    out = torch.empty(64, dtype=torch.float32, device=device)

    def _fn0():
        scratch.copy_(inp * 2.0)
        out.copy_(scratch + 1.0)

    def _fn1():
        scratch.copy_(inp * 3.0)
        out.copy_(scratch - 2.0)

    def _capture(fn):
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            fn()
        stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            fn()
        torch.cuda.synchronize(device)
        return g

    g0 = _capture(_fn0)
    g1 = _capture(_fn1)
    worker = None
    try:
        bundle = PreparedGraphBundle(
            device=device.index,
            graphs={"g0": g0, "g1": g1},
            buffers={"inp": inp, "out": out},
            resources=(scratch,),
        )
        worker = bundle.start_worker()
        name_to_idx = bundle.graph_indices

        def _replay_native(name, _graph):
            ticket = worker.submit(name_to_idx[name])
            completion = worker.poll(timeout_ms=30000)
            assert completion is not None and completion.ticket == ticket and completion.error is None

        report = verify_graph_catalog_export_zeroing(
            {"g0": g0, "g1": g1},
            storage_ranges(scratch),
            read_outputs=lambda _name: out,
            reference_fn=lambda name: inp * 2.0 + 1.0 if name == "g0" else inp * 3.0 - 2.0,
            replay_fn=_replay_native,
            graph_order=("g0", "g1", "g0"),
            fill_bytes=(0x00, 0xA5),
            device=device,
            check_zero_allocations=True,
        )
        assert report.graph_names == ("g0", "g1", "g0")
    finally:
        if worker is not None:
            worker.close()
        g0.reset()
        g1.reset()


@torch.no_grad()
def test_cuda_real_core_storage_excludes_dynamic_vmm_and_preserves_export_zeroed_inputs():
    """Live CoreStorage dynamic VMM unmapped-tail exclusion, pool collection, and pre-prepare_inputs fill."""
    from pathlib import Path
    import subprocess
    import sys

    script = """
from types import SimpleNamespace
import torch
from ignition.components.completion import CompletionOutputs
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.scratch import ScratchArena
from qualify.disposable_verify import (
    collect_export_zero_ranges,
    verify_prepared_model_export_zeroing,
)

device = torch.device("cuda:0")
torch.cuda.set_device(device)
torch.empty(1, device=device)

with CoreStorage(device=0) as storage:
    # Real dynamic VMM region: 1 backed unit, 8 maximum virtual units -> 7 units of unmapped VMM tail!
    kv_cache = storage.device_allocate(
        "kv_cache", (8, 512, 1024), torch.bfloat16, group="kv_pages", maximum=8, units=1
    )
    kv_cache[0].fill_(7.0)

    arena = ScratchArena(device)
    completion = CompletionOutputs.allocate((2, 1, 20), device=device)
    (scratch_buf,) = arena.views(((16, 64), torch.float32))
    # Export-zeroed input buffer (models prompt_target_tokens / external tables written by prepare_inputs)
    step_input = torch.zeros((16, 64), dtype=torch.float32, device=device)
    out = torch.empty((16, 64), dtype=torch.float32, device=device)
    expected_step = torch.arange(16 * 64, dtype=torch.float32, device=device).view(16, 64)

    def _step():
        tmp = step_input + kv_cache[0, :16, :64].float()
        scratch_buf.copy_(tmp)
        out.copy_(scratch_buf * 2.0)
        completion.records[0, 0, :4].copy_(out[0, :4].to(torch.int32))

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        step_input.copy_(expected_step)
        _step()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=storage.graph_pool.id, stream=stream):
        _step()
    torch.cuda.synchronize(device)
    try:
        # Include the full dynamic kv_cache (with its unmapped VMM tail!) in export_zero_ranges,
        # matching qwen38/bootstrap.py:1184,1195.
        raw_ranges = (
            *storage_ranges([arena.tensor, step_input, kv_cache]),
            *completion.zero_ranges(),
        )
        collected = collect_export_zero_ranges(raw_ranges, storage=storage)
        dyn = storage.dynamic_regions[0]
        # Verify real VMM unbacked tail exists and raw_ranges actually reached past backed nbytes!
        assert dyn.nbytes < dyn.extent, (dyn.nbytes, dyn.extent)
        kv_ranges = storage_ranges([kv_cache])
        assert any(a + s > dyn.address + dyn.nbytes for a, s in kv_ranges), (kv_ranges, dyn.address, dyn.nbytes)
        for addr, size in collected:
            assert addr + size <= dyn.address or addr >= dyn.address + dyn.extent
        # Verify real graph_pool segments (if allocated during capture) are covered by collected ranges.
        gp_segs = [seg for seg in storage.graph_pool.snapshot(include_traces=False) if seg["total_size"] > 0]
        assert gp_segs, "expected at least one non-empty CoreStorage.graph_pool segment from graph capture"
        for seg in gp_segs:
            seg_start, seg_end = seg["address"], seg["address"] + seg["total_size"]
            if seg["total_size"] > 0:
                assert any(a <= seg_start and a + s >= seg_end for a, s in collected), (seg, collected)

        prepared = SimpleNamespace(
            serving_graphs={"step": graph},
            export_zero_ranges=raw_ranges,
            buffers={
                "kv_cache": kv_cache,
                "step_input": step_input,
                "out": out,
                "completion_records": completion.records,
            },
            device=device,
        )
        # Default verify_prepared_model_export_zeroing works out of the box with real CoreStorage!
        report = verify_prepared_model_export_zeroing(
            prepared,
            storage=storage,
            read_outputs=lambda _n: {
                "out": out,
                "completion": completion.records[0, 0, :4],
            },
            prepare_inputs=lambda _n: step_input.copy_(expected_step),
            persistent_buffers={"kv_cache": kv_cache, "out": out},
            fill_bytes=(0x00, 0xA5, 0x5A),
        )
        assert report.graph_names == ("step",)
        assert report.total_bytes_cleared_per_replay >= arena.tensor.nbytes + step_input.nbytes
        assert torch.all(kv_cache[0] == 7.0)
    finally:
        graph.reset()
print("REAL_CORE_STORAGE_DYNAMIC_VMM_OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    assert "REAL_CORE_STORAGE_DYNAMIC_VMM_OK" in result.stdout
