# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared trigonometric tables preserve rotary arithmetic and replay lifetimes."""

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.rotary import (
    CompressedRotary,
    PreparedRotaryAngles,
    apply_cached_rotary,
)
from ignition.preparation.compile_pool import CompilePool
from ignition.preparation.graphs import PreparedGraphBundle
from tests.tensor_examples import TensorExamples
from hyperflare_recipes.recipes.deepseek4.attention import normalize_rotate

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                              reason="requires an assigned CUDA device")


class RotaryForward:
    def __init__(self, seed, rotated, normalized, angles, inverse):
        self.seed, self.rotated, self.normalized = seed, rotated, normalized
        self.angles, self.inverse = angles, inverse

    def __call__(self):
        self.rotated.copy_(self.seed)
        self.normalized.copy_(self.seed)
        self.angles()
        self.angles.apply(self.rotated, inverse=self.inverse)
        normalize_rotate(self.normalized, self.angles.positions, self.angles.frequencies, 1e-6,
                         angles=self.angles.values)
        self.angles.values.fill_(float("nan"))


@pytest.mark.parametrize("rows,start,heads,width,inverse", [
    (1, 0, 1, 512, False), (4, 123000, 32, 512, False), (8, 1048560, 32, 512, True),
    (4096, 0, 64, 128, False), (4096, 123000, 32, 512, False), (4, 1048560, 64, 128, True),
])
@torch.no_grad()
def test_shared_angles_are_exact_through_metadata_compilation_and_native_replay(
        rows, start, heads, width, inverse, tmp_path):
    device = torch.device("cuda", 0)
    torch.manual_seed(4919)
    seed = torch.randn((rows, heads, width), device=device, dtype=torch.bfloat16)
    rotated, normalized = torch.empty_like(seed), torch.empty_like(seed)
    positions = torch.arange(start, start + rows, device=device)
    positions[0] = -1
    config = SimpleNamespace(text={"rope_theta":10000., "compress_rope_theta":160000.,
        "rope_scaling":{"original_max_position_embeddings":4096, "beta_fast":32.,
                        "beta_slow":1., "factor":16.}})
    rotary = CompressedRotary(config, device)
    buffers = TensorExamples(device)
    angles = PreparedRotaryAngles(positions, rotary.frequencies[True], buffers=buffers)
    forward = RotaryForward(seed, rotated, normalized, angles, inverse)
    path = tmp_path / "rotary.bin"
    with CompilePool(device) as compiler:
        compiler.submit(forward, path).result()
    with path.open("rb") as file:
        compiled = torch.compiler.load_compiled_function(file)
    compiled(forward)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(forward)
    bundle = PreparedGraphBundle(device=0, graphs={"rotary":graph},
        buffers={"seed":seed, "rotated":rotated, "normalized":normalized, "positions":positions},
        resources=(forward, compiled, buffers, angles))
    worker = bundle.start_worker()
    try:
        for offset in (0, 128, -64):
            positions.add_(offset)
            seed.mul_(-.5)
            expected_rotated, expected_normalized = seed.clone(), seed.clone()
            rotary.apply(expected_rotated, positions.clamp_min(0), compressed=True, inverse=inverse)
            normalize_rotate(expected_normalized, positions.clamp_min(0), rotary.frequencies[True], 1e-6)
            rotated.fill_(float("nan"))
            normalized.fill_(float("nan"))
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()
            ticket = worker.submit(0, repetitions=3)
            completion = worker.poll(timeout_ms=30000)
            assert completion is not None and completion.ticket == ticket and completion.error is None
            after = torch.cuda.memory_stats()
            for key in ("allocation.all.allocated", "allocation.all.freed",
                        "segment.all.allocated", "segment.all.freed"):
                assert before[key] == after[key]
            torch.testing.assert_close(rotated, expected_rotated, rtol=0, atol=0)
            torch.testing.assert_close(normalized, expected_normalized, rtol=0, atol=0)
            assert angles.values.isnan().all()
    finally:
        worker.close()
        graph.reset()


@torch.no_grad()
def test_rotary_device_scoping_inductor_dlpack_overlap_and_dynamic_functional_cuda(monkeypatch):
    device = torch.device("cuda", 0)
    torch.manual_seed(777)
    config = SimpleNamespace(
        text={
            "rope_theta": 10000.0,
            "compress_rope_theta": 160000.0,
            "rope_scaling": {
                "original_max_position_embeddings": 4096,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "factor": 16.0,
            },
        }
    )
    rotary = CompressedRotary(config, device)
    freqs = rotary.frequencies[True]
    positions = torch.arange(12, device=device, dtype=torch.int64) - 2

    # 1. Verify balanced torch.cuda.device scoping across __call__, apply (grouped & ungrouped), and CompressedRotary.
    real_device_ctx = torch.cuda.device
    events = []

    class _SpyDevice(real_device_ctx):
        def __init__(self, dev):
            self._spy_dev = torch.device(dev)
            super().__init__(dev)

        def __enter__(self):
            events.append(("enter", self._spy_dev))
            return super().__enter__()

        def __exit__(self, exc_type, exc_val, exc_tb):
            res = super().__exit__(exc_type, exc_val, exc_tb)
            events.append(("exit", self._spy_dev))
            return res

    monkeypatch.setattr(torch.cuda, "device", _SpyDevice)
    angles_op = PreparedRotaryAngles(positions, freqs, split=True)
    vals = angles_op()
    x_grouped = torch.randn((12, 8, 128), device=device, dtype=torch.bfloat16)
    x_small = torch.randn((12, 2, 128), device=device, dtype=torch.bfloat16)
    angles_op.apply(x_grouped)
    angles_op.apply(x_small)
    rotary.apply(x_small, positions.clamp_min(0), compressed=True)

    assert len(events) == 8
    assert all(ev[1] == device for ev in events)
    assert [ev[0] for ev in events] == ["enter", "exit"] * 4
    monkeypatch.setattr(torch.cuda, "device", real_device_ctx)

    # 2. Functional dynamic row counts produce exact outputs without writing past allocation.
    func = angles_op.functional()
    for n in (3, 12, 19):
        dyn_pos = torch.arange(n, device=device, dtype=torch.int64) - 1
        dyn_vals = func(dyn_pos)
        assert dyn_vals.shape == (n, 64)
        x_dyn = torch.randn((n, 5, 128), device=device, dtype=torch.bfloat16)
        ref_dyn = x_dyn.clone()
        func.apply(x_dyn, dyn_vals, inverse=True)
        rotary.apply(ref_dyn, dyn_pos.clamp_min(0), compressed=True, inverse=True)
        torch.testing.assert_close(x_dyn, ref_dyn, rtol=0, atol=0)

    # 3. Warmed Inductor fullgraph compiled apply rejects DLPack 16-byte-shifted overlap without recompiling.
    def _compiled_apply(t, v):
        func.apply(t, v, inverse=False)
        return t

    compiled = torch.compile(_compiled_apply, backend="inductor", fullgraph=True)
    x_in = torch.randn((12, 1, 128), device=device, dtype=torch.bfloat16)
    ref_in = x_in.clone()
    func.apply(ref_in, vals, inverse=False)
    got_in = compiled(x_in, vals)
    torch.testing.assert_close(got_in, ref_in, rtol=0, atol=0)

    with torch._dynamo.config.patch(error_on_recompile=True):
        # Independent DLPack alias overlapping the rotated tail (16-byte aligned shift into bytes [128..256)).
        raw = torch.zeros((4096,), device=device, dtype=torch.uint8)
        t_raw = raw[: 12 * 128 * 2].view(torch.bfloat16).view(12, 1, 128)
        v_raw = raw[128 : 128 + 12 * 64 * 4].view(torch.float32).view(12, 64)
        v_dlpack = torch.from_dlpack(v_raw.__dlpack__())
        with pytest.raises(ValueError, match="must not alias"):
            compiled(t_raw, v_dlpack)

        # Disjoint DLPack view passes without recompilation.
        raw_disjoint = torch.zeros((8192,), device=device, dtype=torch.uint8)
        t_ok = raw_disjoint[: 12 * 128 * 2].view(torch.bfloat16).view(12, 1, 128)
        v_ok = torch.from_dlpack(
            raw_disjoint[4096 : 4096 + 12 * 64 * 4].view(torch.float32).view(12, 64).__dlpack__()
        )
        compiled(t_ok, v_ok)


@torch.no_grad()
@pytest.mark.parametrize("interleave", [False, True])
def test_apply_cached_rotary_cuda_inplace_qkv_parity_and_guards(interleave, monkeypatch):
    device = torch.device("cuda", 0)
    torch.manual_seed(999)
    nnz, heads, head_dim = 16, 8, 64
    qkv = torch.randn((nnz, 3, heads, head_dim), device=device, dtype=torch.bfloat16)
    qkv_ref = qkv.clone()
    cache = torch.randn((32, head_dim), device=device, dtype=torch.float32)
    positions = torch.arange(nnz, device=device, dtype=torch.int32)

    q, k, v = qkv.unbind(1)
    v_before = v.clone()
    q_ref, k_ref, _ = qkv_ref.unbind(1)
    q_out = torch.empty_like(q_ref)
    k_out = torch.empty_like(k_ref)

    real_device_ctx = torch.cuda.device
    entered = []

    class _SpyDevice(real_device_ctx):
        def __init__(self, dev):
            self._spy_dev = torch.device(dev)
            super().__init__(dev)

        def __enter__(self):
            entered.append(self._spy_dev)
            return super().__enter__()

    monkeypatch.setattr(torch.cuda, "device", _SpyDevice)
    apply_cached_rotary(q, k, cache, positions, q, k, interleave)
    assert entered == [device]
    monkeypatch.setattr(torch.cuda, "device", real_device_ctx)

    apply_cached_rotary(q_ref, k_ref, cache, positions, q_out, k_out, interleave)
    torch.testing.assert_close(q, q_out, rtol=0, atol=0)
    torch.testing.assert_close(k, k_out, rtol=0, atol=0)
    torch.testing.assert_close(v, v_before, rtol=0, atol=0)

    # Shifted overlapping view on qkv rejected on live CUDA before launch.
    qkv_flat = qkv.view(nnz, 3 * heads, head_dim)
    with pytest.raises(ValueError, match="alias"):
        apply_cached_rotary(
            qkv_flat[:, :heads],
            qkv_flat[:, heads : 2 * heads],
            cache,
            positions,
            qkv_flat[:, :heads],
            qkv_flat[:, heads // 2 : heads // 2 + heads],
            interleave,
        )

    # Padded output/input violating FlashInfer's 16-byte vector alignment rejected before launch.
    q_pad_out = torch.empty((2, 1, head_dim + 1), device=device, dtype=torch.bfloat16)[..., :head_dim]
    k_small = torch.empty((2, 1, head_dim), device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="16-byte aligned"):
        apply_cached_rotary(
            q_ref[:2, :1], k_ref[:2, :1], cache, positions[:2], q_pad_out, k_small, interleave
        )
    q_misaligned_base = torch.empty(
        (2, 1, head_dim + 8), device=device, dtype=torch.bfloat16
    )[..., 1 : head_dim + 1]
    with pytest.raises(ValueError, match="16-byte aligned"):
        apply_cached_rotary(
            q_misaligned_base, k_ref[:2, :1], cache, positions[:2], q_out[:2, :1], k_small, interleave
        )

    # Cached position index bounds: last valid index passes, OOB/negative/oversized int64 fail.
    cache_len = cache.shape[0]
    pos_last_valid = torch.full((nnz,), cache_len - 1, device=device, dtype=torch.int32)
    q_last = q_ref.clone()
    k_last = k_ref.clone()
    apply_cached_rotary(q_last, k_last, cache, pos_last_valid, q_last, k_last, interleave)

    for bad_pos in (
        torch.full((nnz,), cache_len, device=device, dtype=torch.int32),
        torch.full((nnz,), -1, device=device, dtype=torch.int32),
        torch.full((nnz,), 1 << 40, device=device, dtype=torch.int64),
        torch.full((nnz,), -(1 << 40), device=device, dtype=torch.int64),
    ):
        with pytest.raises(ValueError, match="positions values must be in"):
            apply_cached_rotary(q_ref, k_ref, cache, bad_pos, q_out, k_out, interleave)

    # Capture-compatible path: CUDA graph capture and replay run with zero host sync.
    q_graph = q_ref.clone()
    k_graph = k_ref.clone()
    q_graph_out = torch.empty_like(q_ref)
    k_graph_out = torch.empty_like(k_ref)
    pos_graph = positions.clone()
    # Warm up Triton capture-guard kernel and FlashInfer rope kernel before graph capture.
    from hyperflare_recipes.components.rotary import _check_cached_positions_bounds
    import triton

    _check_cached_positions_bounds[(triton.cdiv(nnz, 256),)](
        pos_graph, nnz, cache_len, BLOCK=256, debug=True
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        apply_cached_rotary(q_graph, k_graph, cache, pos_graph, q_graph_out, k_graph_out, interleave)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(q_graph_out, q_out, rtol=0, atol=0)
    torch.testing.assert_close(k_graph_out, k_out, rtol=0, atol=0)
