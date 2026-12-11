# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA tests for batched multi-LoRA kernels, CUDA graph capture, and AsyncTransfer LRU swapping."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import struct
import threading
import time

import pytest
from safetensors.torch import save_file
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA LoRA kernel tests", allow_module_level=True)

from hyperflare_recipes.components.lora import (
    LoRARuntime,
    LoRASiteSpec,
    load_lora_bank,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

from ignition.components.async_transfer import (
    ABI_VERSION, BOUNCE_HOST_OFFSET, COMMAND_BYTES, FLAG_DEVICE_COMPLETIONS, HEADER_BYTES, MIN_ALIGNMENT,
    OPCODE_DISK_TO_DEV, OPCODE_HOST_TO_DEV, STATE_DRAINING, STATE_FAILED_DRAIN, STATE_RUNNING, STATE_STOPPED,
)


class _MockHeliosAsyncWorker:
    """Host-side thread implementing Helios AsyncTransfer ABI v1 over CU_STREAM_NON_BLOCKING + cuMemcpyHtoDAsync."""

    def __init__(
        self,
        runtime: LoRARuntime,
        *,
        host_pool_slots: int = 0,
        use_device_completions: bool = False,
    ) -> None:
        self.rt = runtime
        self.host_pool_slots = host_pool_slots
        self.use_device_completions = use_device_completions
        self.host_pool = bytearray(host_pool_slots * runtime.slab_bytes)
        assert runtime.dir_path is not None and len(runtime.seg_paths) == 1
        self.dir_entries = list(struct.iter_unpack("<IIQQ", runtime.dir_path.read_bytes()))
        self.seg_bytes = runtime.seg_paths[0].read_bytes()
        self.stop_event = threading.Event()
        self.cmds_seen: list[tuple[int, int, int, int]] = []
        self.worker_error: BaseException | None = None
        self._pinned = torch.empty((runtime.slab_bytes,), dtype=torch.uint8, pin_memory=True)
        self._comp_pinned = torch.empty((1,), dtype=torch.int64, pin_memory=True)
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        ctrl = self.rt.control_region.host_view.numpy()
        flags = FLAG_DEVICE_COMPLETIONS if self.use_device_completions else 0
        dev_comp_base = int(self.rt.device_completions.data_ptr()) if self.use_device_completions else 0
        struct.pack_into(
            "<IIIIIIQQQQQ",
            ctrl,
            0,
            ABI_VERSION,
            flags,                                           # flags (bit 0 = device completions)
            self.rt.ring_capacity,                           # ring_capacity
            self.rt.completion_slots,                        # completion_slots
            len(self.dir_entries),                           # extent_count
            MIN_ALIGNMENT,
            int(self.rt.device_pool.data_ptr()),             # device_pool_base
            int(self.rt.device_slots * self.rt.slab_bytes),  # device_pool_bytes
            int(self.host_pool_slots * self.rt.slab_bytes),  # host_pool_bytes
            dev_comp_base,                                   # device_completions_base
            0,                                               # _pad0
        )
        struct.pack_into("<QII", ctrl, 128, 0, STATE_RUNNING, 0)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        from cuda.bindings import driver as cu

        torch.cuda.set_device(self.rt.device)
        st, dma_stream = cu.cuStreamCreate(cu.CUstream_flags.CU_STREAM_NON_BLOCKING)
        assert st == cu.CUresult.CUDA_SUCCESS
        ctrl = self.rt.control_region.host_view.numpy()
        ring_cap = self.rt.ring_capacity
        comp_base_off = HEADER_BYTES + ring_cap * COMMAND_BYTES
        dev_pool_base = int(self.rt.device_pool.data_ptr())
        head = 0

        try:
            while not self.stop_event.is_set():
                tail = struct.unpack_from("<Q", ctrl, 64)[0]
                if head == tail:
                    time.sleep(0.00005)
                    continue
                while head < tail:
                    slot = head & (ring_cap - 1)
                    off = HEADER_BYTES + slot * COMMAND_BYTES
                    opcode, _prio, extent_id, comp_slot, host_off, dev_off, nbytes, _epoch, sig_val, _res = (
                        struct.unpack_from("<IIIIQQQQQQ", ctrl, off)
                    )
                    self.cmds_seen.append((opcode, extent_id, host_off, dev_off))
                    if opcode == OPCODE_DISK_TO_DEV:
                        _seg, _pad, rel_off, ext_len = self.dir_entries[extent_id]
                        assert nbytes == ext_len
                        payload = self.seg_bytes[rel_off : rel_off + nbytes]
                        if host_off != BOUNCE_HOST_OFFSET:
                            self.host_pool[host_off : host_off + nbytes] = payload
                    elif opcode == OPCODE_HOST_TO_DEV:
                        payload = self.host_pool[host_off : host_off + nbytes]
                    else:
                        raise AssertionError(f"unexpected opcode {opcode}")

                    ctypes.memmove(int(self._pinned.data_ptr()), bytes(payload), nbytes)
                    (err,) = cu.cuMemcpyHtoDAsync(
                        dev_pool_base + dev_off,
                        int(self._pinned.data_ptr()),
                        nbytes,
                        dma_stream,
                    )
                    assert err == cu.CUresult.CUDA_SUCCESS
                    (err,) = cu.cuStreamSynchronize(dma_stream)
                    assert err == cu.CUresult.CUDA_SUCCESS
                    if self.use_device_completions:
                        self._comp_pinned[0] = sig_val
                        dev_comp_va = int(self.rt.device_completions.data_ptr()) + comp_slot * 8
                        (err,) = cu.cuMemcpyHtoDAsync(
                            dev_comp_va,
                            int(self._comp_pinned.data_ptr()),
                            8,
                            dma_stream,
                        )
                        assert err == cu.CUresult.CUDA_SUCCESS
                        (err,) = cu.cuStreamSynchronize(dma_stream)
                        assert err == cu.CUresult.CUDA_SUCCESS
                    else:
                        struct.pack_into("<Q", ctrl, comp_base_off + comp_slot * 8, sig_val)
                    head += 1
                    struct.pack_into("<Q", ctrl, 192, head)   # submitted_cmds
                    struct.pack_into("<Q", ctrl, 200, head)   # completed_cmds
                    struct.pack_into("<Q", ctrl, 248, 0)      # active_inflight
                    struct.pack_into("<Q", ctrl, 128, head)
        except BaseException as exc:
            self.worker_error = exc
            struct.pack_into("<I", ctrl, 136, STATE_FAILED_DRAIN)
        finally:
            cu.cuStreamDestroy(dma_stream)

    def stop(self) -> None:
        self.stop_event.set()
        ctrl = self.rt.control_region.host_view.numpy()
        struct.pack_into("<I", ctrl, 136, STATE_DRAINING)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            assert not self._thread.is_alive()
        struct.pack_into("<I", ctrl, 136, STATE_STOPPED)


def _make_adapters(tmp_path: Path, n_adapters: int = 4):
    torch.manual_seed(123)
    paths, raw_weights, scalings = [], [], []
    ranks = [8, 16, 12, 24]
    for i in range(n_adapters):
        r = ranks[i % len(ranks)]
        alpha = float(r * (i + 1) * 0.5)
        w = {
            "layers.0.self_attn.q_proj.lora_A.weight": (torch.randn(r, 256) * 0.1).bfloat16(),
            "layers.0.self_attn.q_proj.lora_B.weight": (torch.randn(512, r) * 0.1).bfloat16(),
            "layers.0.self_attn.k_proj.lora_A.weight": (torch.randn(r, 256) * 0.1).bfloat16(),
            "layers.0.self_attn.k_proj.lora_B.weight": (torch.randn(128, r) * 0.1).bfloat16(),
            "layers.0.self_attn.o_proj.lora_A.weight": (torch.randn(r, 256) * 0.1).bfloat16(),
            "layers.0.self_attn.o_proj.lora_B.weight": (torch.randn(256, r) * 0.1).bfloat16(),
        }
        d = tmp_path / f"adapter_{i + 1}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": alpha}), encoding="utf-8"
        )
        save_file(w, str(d / "adapter_model.safetensors"))
        paths.append(d)
        raw_weights.append(w)
        scalings.append(alpha / r)
    return paths, raw_weights, scalings


def _sites() -> tuple[LoRASiteSpec, ...]:
    return (
        LoRASiteSpec(0, "self_attn.q_proj", 256, 512, 256, 512, "column"),
        LoRASiteSpec(0, "self_attn.k_proj", 256, 128, 256, 128, "column"),
        LoRASiteSpec(0, "self_attn.o_proj", 256, 256, 256, 256, "row"),
    )


def _eager_ref(x, y_base, raw_weights, scalings, tok_adapters, tok_scales, mod: str, col_off: int, out_dim: int):
    out = y_base.clone()
    for t in range(x.shape[0]):
        a = int(tok_adapters[t].item())
        sc = float(tok_scales[t].item())
        if a <= 0 or sc <= 0.0:
            continue
        w = raw_weights[a - 1]
        la = w[f"layers.0.{mod}.lora_A.weight"].to(x.device, torch.float32)
        lb = w[f"layers.0.{mod}.lora_B.weight"].to(x.device, torch.float32)
        delta = (x[t : t + 1].float() @ la.T) @ (lb * scalings[a - 1]).T * sc
        out[t : t + 1, col_off : col_off + out_dim] = (
            out[t : t + 1, col_off : col_off + out_dim].float() + delta
        ).bfloat16()
    return out


@pytest.fixture(scope="module")
def lora_kernel_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("lora-kcache")


def test_heterogeneous_batch_kernel_exactness_and_graph_capture(tmp_path: Path, lora_kernel_cache: Path) -> None:
    device = torch.device("cuda:0")
    paths, raw_weights, scalings = _make_adapters(tmp_path, 4)
    bank = load_lora_bank(paths, _sites())
    rt = LoRARuntime(
        bank,
        device=device,
        device_slots=0,
        max_tokens=64,
        kernel_cache=lora_kernel_cache,
    )
    try:
        assert not rt.tiered
        assert int(rt.dir_meta[0].item()) == 0
        T = 10
        x = torch.randn(T, 256, dtype=torch.bfloat16, device=device)
        y_qkv_base = torch.randn(T, 512 + 128, dtype=torch.bfloat16, device=device)
        row_adapters = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 2.0], dtype=torch.float32, device=device)
        row_scales = torch.tensor([1.0, 1.0, 0.5, 1.5, 0.0, 1.0], dtype=torch.float32, device=device)
        req_ids = torch.tensor([0, 1, 2, 3, 4, 5, 1, 3, -1, 2], dtype=torch.int32, device=device)
        live = torch.tensor([True, True, True, True, True, True, True, True, True, False], device=device)

        y = y_qkv_base.clone()
        ctx = rt.prepare_step(row_adapters, row_scales, req_ids, live)
        rt.apply_projection(ctx, 0, "self_attn.q_proj", x, y, out_col_offset=0)
        rt.apply_projection(ctx, 0, "self_attn.k_proj", x, y, out_col_offset=512)
        torch.cuda.synchronize()

        expected_a = torch.tensor([0, 1, 2, 3, 0, 2, 1, 3, 0, 0])
        expected_s = torch.tensor([0.0, 1.0, 0.5, 1.5, 0.0, 1.0, 1.0, 1.5, 0.0, 0.0])
        ref = _eager_ref(x, y_qkv_base, raw_weights, scalings, expected_a, expected_s, "self_attn.q_proj", 0, 512)
        ref = _eager_ref(x, ref, raw_weights, scalings, expected_a, expected_s, "self_attn.k_proj", 512, 128)

        torch.testing.assert_close(y, ref, atol=2e-2, rtol=2e-2)
        for idx in (0, 4, 8, 9):
            assert torch.equal(y[idx], y_qkv_base[idx]), f"token {idx} modified despite inactive LoRA"

        # CUDA Graph capture + replay with mutated adapters/scales:
        y_buf = y_qkv_base.clone()
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            c0 = rt.prepare_step(row_adapters, row_scales, req_ids, live)
            rt.apply_projection(c0, 0, "self_attn.q_proj", x, y_buf, out_col_offset=0)
        stream.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            y_buf.copy_(y_qkv_base)
            c1 = rt.prepare_step(row_adapters, row_scales, req_ids, live)
            rt.apply_projection(c1, 0, "self_attn.q_proj", x, y_buf, out_col_offset=0)
        stream.synchronize()

        row_adapters.copy_(torch.tensor([4.0, 3.0, 0.0, 1.0, 2.0, 4.0], dtype=torch.float32, device=device))
        row_scales.copy_(torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=device))
        g.replay()
        torch.cuda.synchronize()
        new_a = torch.tensor([4, 3, 0, 1, 2, 4, 3, 1, 0, 0])
        new_s = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        ref2 = _eager_ref(x, y_qkv_base, raw_weights, scalings, new_a, new_s, "self_attn.q_proj", 0, 512)
        torch.testing.assert_close(y_buf, ref2, atol=2e-2, rtol=2e-2)
    finally:
        rt.close()


def test_tiered_async_transfer_lru_eviction_and_3tier_ram_promotion(tmp_path: Path, lora_kernel_cache: Path) -> None:
    device = torch.device("cuda:0")
    paths, raw_weights, scalings = _make_adapters(tmp_path, 4)
    bank = load_lora_bank(paths, _sites())
    rt = LoRARuntime(
        bank,
        device=device,
        device_slots=2,
        max_tokens=32,
        kernel_cache=lora_kernel_cache,
        max_batch_adapters=2,
        extents_dir=tmp_path / "extents",
    )
    assert rt.tiered and rt.device_slots == 2
    host_page = 2 << 20
    host_bytes = rt.async_transfer_channel().max_host_pool_bytes // host_page * host_page
    worker = _MockHeliosAsyncWorker(rt, host_pool_slots=min(rt.num_adapters, host_bytes // rt.slab_bytes))
    compute_stream = torch.cuda.Stream(device=device)
    try:
        worker.start()
        # Non-quiescent channel (active_inflight > 0) must fail startup closed.
        ctrl_host = rt.control_region.host_view.numpy()
        struct.pack_into("<Q", ctrl_host, 248, 1)  # active_inflight = 1
        compute_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(compute_stream):
            rt.mod.lora_init(
                rt.control_tensor, rt.device_completions, rt.dir_meta, rt.device_pool,
                rt.vram_slot, rt.vram_owner, rt.vram_last_use, rt.vram_pin_step,
                rt.ram_slot, rt.ram_owner, rt.ram_last_use, rt.ram_pin_step, rt.comp_expected, rt.init_status,
                rt.num_adapters, rt.slab_bytes, rt.device_slots, rt.num_adapters,
            )
        compute_stream.synchronize()
        assert int(rt.init_status.item()) == 1

        struct.pack_into("<Q", ctrl_host, 248, 0)  # quiescent channel
        compute_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(compute_stream):
            rt.mod.lora_init(
                rt.control_tensor, rt.device_completions, rt.dir_meta, rt.device_pool,
                rt.vram_slot, rt.vram_owner, rt.vram_last_use, rt.vram_pin_step,
                rt.ram_slot, rt.ram_owner, rt.ram_last_use, rt.ram_pin_step, rt.comp_expected, rt.init_status,
                rt.num_adapters, rt.slab_bytes, rt.device_slots, rt.num_adapters,
            )
        compute_stream.synchronize()
        assert int(rt.init_status.item()) == 0
        assert int(rt.dir_meta[1].item()) == 2   # META_VRAM_SLOTS
        assert int(rt.dir_meta[2].item()) == 4   # META_RAM_SLOTS
        assert int(rt.dir_meta[5].item()) == 1   # META_ASYNC_ACTIVE

        x = torch.randn(4, 256, dtype=torch.bfloat16, device=device)
        y_base = torch.randn(4, 512, dtype=torch.bfloat16, device=device)
        req_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
        live = torch.tensor([True, True, True, True], device=device)
        scales = torch.ones(4, dtype=torch.float32, device=device)

        def run_batch(adapters_list: list[float]) -> torch.Tensor:
            row_a = torch.tensor(adapters_list, dtype=torch.float32, device=device)
            y = y_base.clone()
            compute_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(compute_stream):
                ctx = rt.prepare_step(row_a, scales, req_ids, live)
                rt.apply_projection(ctx, 0, "self_attn.q_proj", x, y, out_col_offset=0)
            compute_stream.synchronize()
            ref = _eager_ref(
                x, y_base, raw_weights, scalings,
                torch.tensor([int(v) for v in adapters_list]),
                torch.tensor([1.0 if v > 0 else 0.0 for v in adapters_list]),
                "self_attn.q_proj", 0, 512,
            )
            torch.testing.assert_close(y, ref, atol=2e-2, rtol=2e-2)
            return y

        # Step 1: Load adapters 1 and 2 from DISK (2 cold DISK_TO_DEV misses, dual-written to RAM).
        run_batch([1.0, 2.0, 1.0, 0.0])
        assert int(rt.dir_meta[11].item()) == 2  # META_STAT_MISSES
        assert int(rt.dir_meta[13].item()) == 2  # META_STAT_DISK_LOADS
        assert int(rt.dir_meta[14].item()) == 0  # META_STAT_EVICTIONS

        # Step 2: Reuse adapters 1 and 2 -> pure VRAM HIT (0 DMA!).
        run_batch([2.0, 1.0, 0.0, 2.0])
        assert int(rt.dir_meta[10].item()) == 1  # META_STAT_HITS
        assert int(rt.dir_meta[11].item()) == 2  # still 2 misses!

        # Step 3: Load adapters 3 and 4 -> evicts BOTH 1 and 2 from VRAM, loads 3 & 4 from DISK.
        run_batch([3.0, 4.0, 3.0, 4.0])
        assert int(rt.dir_meta[14].item()) == 2  # 2 evictions!
        assert int(rt.dir_meta[13].item()) == 4  # 4 total disk loads!

        # Step 4: Reload adapter 1 -> served from Tier-2 pinned Host RAM (OPCODE_HOST_TO_DEV, NOT disk!).
        run_batch([1.0, 4.0, 1.0, 0.0])
        assert int(rt.dir_meta[12].item()) == 1  # META_STAT_RAM_HITS == 1!
        assert int(rt.dir_meta[13].item()) == 4  # disk loads unchanged!
        assert int(rt.dir_meta[14].item()) == 3  # evicted adapter 3 (LRU, since 4 was pinned in step 4)!
        assert any(cmd[0] == OPCODE_HOST_TO_DEV and cmd[1] == 0 for cmd in worker.cmds_seen)

        # Failed re-init (busy active_inflight or exhausted 63-bit cookie) must preserve active directory state.
        saved_meta = rt.dir_meta.clone()
        saved_vram_owner = rt.vram_owner.clone()
        struct.pack_into("<Q", ctrl_host, 248, 1)  # active_inflight = 1
        compute_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(compute_stream):
            rt.mod.lora_init(
                rt.control_tensor, rt.device_completions, rt.dir_meta, rt.device_pool,
                rt.vram_slot, rt.vram_owner, rt.vram_last_use, rt.vram_pin_step,
                rt.ram_slot, rt.ram_owner, rt.ram_last_use, rt.ram_pin_step, rt.comp_expected, rt.init_status,
                rt.num_adapters, rt.slab_bytes, rt.device_slots, rt.num_adapters,
            )
        compute_stream.synchronize()
        assert int(rt.init_status.item()) == 1
        assert torch.equal(rt.dir_meta, saved_meta)
        assert torch.equal(rt.vram_owner, saved_vram_owner)
        struct.pack_into("<Q", ctrl_host, 248, 0)

        comp_off = HEADER_BYTES + rt.ring_capacity * COMMAND_BYTES
        saved_comp0 = struct.unpack_from("<Q", ctrl_host, comp_off)[0]
        struct.pack_into("<Q", ctrl_host, comp_off, (1 << 63) - 1)
        compute_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(compute_stream):
            rt.mod.lora_init(
                rt.control_tensor, rt.device_completions, rt.dir_meta, rt.device_pool,
                rt.vram_slot, rt.vram_owner, rt.vram_last_use, rt.vram_pin_step,
                rt.ram_slot, rt.ram_owner, rt.ram_last_use, rt.ram_pin_step, rt.comp_expected, rt.init_status,
                rt.num_adapters, rt.slab_bytes, rt.device_slots, rt.num_adapters,
            )
        compute_stream.synchronize()
        assert int(rt.init_status.item()) == 1
        assert torch.equal(rt.dir_meta, saved_meta)
        assert torch.equal(rt.vram_owner, saved_vram_owner)
        struct.pack_into("<Q", ctrl_host, comp_off, saved_comp0)

        # Cross-stream ordering: step A on compute_stream followed immediately by evicting step B on stream_b.
        stream_b = torch.cuda.Stream(device=device)
        row_a = torch.tensor([1.0, 2.0, 0.0, 1.0], dtype=torch.float32, device=device)
        row_b = torch.tensor([3.0, 4.0, 3.0, 4.0], dtype=torch.float32, device=device)
        y_a = y_base.clone()
        y_b = y_base.clone()
        compute_stream.wait_stream(torch.cuda.current_stream(device))
        stream_b.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(compute_stream):
            ctx_a = rt.prepare_step(row_a, scales, req_ids, live)
            rt.apply_projection(ctx_a, 0, "self_attn.q_proj", x, y_a, out_col_offset=0)
        with torch.cuda.stream(stream_b):
            ctx_b = rt.prepare_step(row_b, scales, req_ids, live)
            rt.apply_projection(ctx_b, 0, "self_attn.q_proj", x, y_b, out_col_offset=0)
        compute_stream.synchronize()
        stream_b.synchronize()
        ref_a = _eager_ref(x, y_base, raw_weights, scalings, torch.tensor([1, 2, 0, 1]), torch.tensor([1.0, 1.0, 0.0, 1.0]), "self_attn.q_proj", 0, 512)
        ref_b = _eager_ref(x, y_base, raw_weights, scalings, torch.tensor([3, 4, 3, 4]), torch.tensor([1.0, 1.0, 1.0, 1.0]), "self_attn.q_proj", 0, 512)
        torch.testing.assert_close(y_a, ref_a, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(y_b, ref_b, atol=2e-2, rtol=2e-2)
    finally:
        worker.stop()
        rt.close()


def test_tiered_device_completions_small_ram_and_chunked_drain(tmp_path: Path, lora_kernel_cache: Path) -> None:
    """Exercise production device completions, small host RAM pool pinning, and chunked flush/drain."""
    device = torch.device("cuda:0")
    paths, raw_weights, scalings = _make_adapters(tmp_path, n_adapters=6)
    sites = _sites()
    bank = load_lora_bank(paths, sites)
    # 5 VRAM slots, 6 adapters, only 4 completion slots and 1 host RAM slot -> forces chunked drain!
    rt = LoRARuntime(
        bank,
        device=device,
        device_slots=5,
        max_tokens=16,
        kernel_cache=lora_kernel_cache,
        max_batch_adapters=5,
        extents_dir=tmp_path / "ext_dev",
        ring_capacity=16,
        completion_slots=4,
    )
    assert rt.tiered
    worker = _MockHeliosAsyncWorker(rt, host_pool_slots=1, use_device_completions=True)
    compute_stream = torch.cuda.Stream(device=device)
    worker.start()
    try:
        compute_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(compute_stream):
            rt.mod.lora_init(
                rt.control_tensor,
                rt.device_completions,
                rt.dir_meta,
                rt.device_pool,
                rt.vram_slot,
                rt.vram_owner,
                rt.vram_last_use,
                rt.vram_pin_step,
                rt.ram_slot,
                rt.ram_owner,
                rt.ram_last_use,
                rt.ram_pin_step,
                rt.comp_expected,
                rt.init_status,
                rt.num_adapters,
                rt.slab_bytes,
                rt.device_slots,
                rt.num_adapters,
            )
        compute_stream.synchronize()
        assert int(rt.init_status.item()) == 0
        assert int(rt.dir_meta[2].item()) == 1  # host RAM slots == 1

        # 5 distinct cold misses in one step with comp_slots=4 and ram_slots=1
        x = torch.randn(5, 256, dtype=torch.bfloat16, device=device)
        y_base = torch.randn(5, 512, dtype=torch.bfloat16, device=device)
        y = y_base.clone()
        la = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32, device=device)
        ls = torch.ones(5, dtype=torch.float32, device=device)
        rids = torch.arange(5, dtype=torch.int32, device=device)
        live = torch.ones(5, dtype=torch.bool, device=device)

        compute_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(compute_stream):
            ctx = rt.prepare_step(la, ls, rids, live)
            rt.apply_projection(ctx, 0, "self_attn.q_proj", x, y)
        compute_stream.synchronize()
        assert worker.worker_error is None
        assert int(rt.dir_meta[15].item()) == 0  # META_STICKY_ERROR == 0

        for idx in range(5):
            adapter = bank.adapters[idx]
            a_t, b_t = adapter.weights[(0, "self_attn.q_proj")]
            ref = (
                y_base[idx : idx + 1].float()
                + ((x[idx : idx + 1].float() @ a_t.to(device).float().T) * adapter.scaling)
                @ b_t.to(device).float()
            )
            assert torch.allclose(y[idx : idx + 1].float(), ref, atol=2e-2, rtol=2e-2)
    finally:
        worker.stop()
        rt.close()


@pytest.mark.parametrize("selectors", [(1, 2), (2, 1)])
def test_disk_fill_preserves_same_step_host_source(tmp_path, lora_kernel_cache, selectors):
    device = torch.device("cuda:0")
    paths, _, _ = _make_adapters(tmp_path, 4)
    rt = LoRARuntime(load_lora_bank(paths, _sites()), device=device, device_slots=2, max_tokens=2,
                     kernel_cache=lora_kernel_cache, extents_dir=tmp_path / "extents")
    worker = _MockHeliosAsyncWorker(rt, host_pool_slots=3)
    compute_stream = torch.cuda.Stream(device=device)
    try:
        worker.start()
        rt.mod.lora_init(rt.control_tensor, rt.device_completions, rt.dir_meta, rt.device_pool,
                         rt.vram_slot, rt.vram_owner, rt.vram_last_use, rt.vram_pin_step,
                         rt.ram_slot, rt.ram_owner, rt.ram_last_use, rt.ram_pin_step, rt.comp_expected,
                         rt.init_status, rt.num_adapters, rt.slab_bytes, rt.device_slots, rt.num_adapters)
        assert rt.init_status.item() == 0
        req = torch.arange(2, device=device, dtype=torch.int32)
        live = torch.ones(2, device=device, dtype=torch.bool)
        scales = torch.ones(2, device=device)

        def step(ids):
            adapters = torch.tensor(ids, device=device, dtype=torch.float32)
            compute_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(compute_stream):
                ctx = rt.prepare_step(adapters, scales, req, live)
            compute_stream.synchronize()
            for adapter, slot in zip(ids, ctx.token_slots.tolist(), strict=True):
                if adapter:
                    assert 0 <= slot < rt.device_slots
                    start = (adapter - 1) * rt.slab_bytes
                    assert rt.device_pool[slot].cpu().numpy().tobytes() == worker.seg_bytes[start:start + rt.slab_bytes]
                else:
                    assert slot == -1

        step((2, 0))
        step((3, 4))
        assert rt.vram_slot[1].item() == -1 and rt.ram_slot[1].item() >= 0
        mark = len(worker.cmds_seen)
        step(selectors)
        assert [(op, ext) for op, ext, _, _ in worker.cmds_seen[mark:]] == [
            (OPCODE_DISK_TO_DEV, 0), (OPCODE_HOST_TO_DEV, 1),
        ]
        mark = len(worker.cmds_seen)
        step(selectors[::-1])
        assert len(worker.cmds_seen) == mark
        assert not rt.ram_pin_step.any().item()
    finally:
        worker.stop()
        rt.close()


def test_lora_custom_ops_torch_compile_aot_exactness(tmp_path: Path, lora_kernel_cache: Path) -> None:
    """Verify flare_lora custom ops trace and execute accurately through torch.compile (Inductor/AOT)."""
    device = torch.device("cuda:0")
    paths, raw_weights, scalings = _make_adapters(tmp_path, 2)
    bank = load_lora_bank(paths, _sites())
    rt = LoRARuntime(
        bank,
        device=device,
        device_slots=0,
        max_tokens=32,
        kernel_cache=lora_kernel_cache,
        max_batch_adapters=2,
    )
    try:
        x = torch.randn(6, 256, dtype=torch.bfloat16, device=device)
        y_base = torch.randn(6, 512, dtype=torch.bfloat16, device=device)
        row_a = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32, device=device)
        row_s = torch.tensor([1.0, 1.5, 0.5], dtype=torch.float32, device=device)
        req_ids = torch.tensor([0, 1, 2, 1, 2, -1], dtype=torch.int32, device=device)
        live = torch.tensor([True, True, True, True, True, True], device=device)

        def step_fn(inp_x: torch.Tensor, inp_y: torch.Tensor) -> torch.Tensor:
            out = inp_y.clone()
            ctx = rt.prepare_step(row_a, row_s, req_ids, live)
            rt.apply_projection(ctx, 0, "self_attn.q_proj", inp_x, out, out_col_offset=0)
            return out

        compiled_fn = torch.compile(step_fn, fullgraph=True)
        y_out = compiled_fn(x, y_base)
        torch.cuda.synchronize()

        expected_a = torch.tensor([0, 1, 2, 1, 2, 0])
        expected_s = torch.tensor([0.0, 1.5, 0.5, 1.5, 0.5, 0.0])
        ref = _eager_ref(x, y_base, raw_weights, scalings, expected_a, expected_s, "self_attn.q_proj", 0, 512)
        torch.testing.assert_close(y_out, ref, atol=2e-2, rtol=2e-2)
        assert torch.equal(y_out[0], y_base[0])
        assert torch.equal(y_out[5], y_base[5])
    finally:
        rt.close()



def test_lora_runtime_cuda_pickle_and_compile_pool_transport(tmp_path: Path, lora_kernel_cache: Path) -> None:
    """Verify a live CUDA-initialized LoRARuntime pickles cleanly across CompilePool workers."""
    import pickle

    device = torch.device("cuda:0")
    paths, _, _ = _make_adapters(tmp_path, 2)
    bank = load_lora_bank(paths, _sites())
    rt = LoRARuntime(
        bank,
        device=device,
        device_slots=0,
        max_tokens=16,
        kernel_cache=lora_kernel_cache,
        max_batch_adapters=2,
    )
    try:
        assert rt.mod is not None
        assert rt._step_event is not None
        payload = pickle.dumps(rt)
        restored = pickle.loads(payload)
        assert restored.mod is None
        assert restored._step_event is None
        assert restored._has_step_event is False
        assert restored._step_stream is None
        assert restored._init_graph is None
        assert restored.control_region is None
        assert restored._owns_control_region is False
        assert restored._ephemeral_extents_dir is None
        assert restored._state_lock is not None
    finally:
        rt.close()
