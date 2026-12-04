# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA integration tests for the 3-tier MoE offload and ShadowRecurDepthAttn kernels."""

from __future__ import annotations

import os
import struct
import threading
import time

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA tiered MoE kernel tests", allow_module_level=True)

from b12x.sequence import MappedHostAllocation
from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel

ABI_VERSION = 1
OPCODE_DISK_TO_HOST = 1
OPCODE_HOST_TO_DEV = 2
OPCODE_DISK_TO_DEV = 3
STATE_RUNNING = 1
STATE_STOPPED = 2
FLAG_DEVICE_COMPLETIONS = 1 << 0
BOUNCE_HOST_OFFSET = (1 << 64) - 1

HEADER_FMT = "<IIIIIIQQQQQ"  # Cache line 0 (0..64)
CMD_FMT = "<IIIIQQQQQQ"  # 64 bytes


class _HostTransferWorker:
    """In-process host worker implementing Helios AsyncTransfer ABI v1 for CUDA kernel tests."""

    def __init__(
        self,
        *,
        control: MappedHostAllocation,
        device_pool: torch.Tensor,
        device_completions: torch.Tensor,
        disk_slabs: torch.Tensor,
        host_pool_bytes: int,
        ring_capacity: int,
        completion_slots: int,
        use_device_completions: bool,
    ) -> None:
        self.control = control
        self.host_buf = control.host_view.numpy()
        self.device_pool = device_pool
        self.device_completions = device_completions
        self.disk_slabs = disk_slabs.contiguous().cpu().pin_memory()
        self.host_pool = torch.zeros((max(host_pool_bytes, 4096),), dtype=torch.uint8, pin_memory=True)
        self._signal_buf = torch.zeros((1,), dtype=torch.int64, pin_memory=True)
        self.ring_capacity = ring_capacity
        self.completion_slots = completion_slots
        self.use_device_completions = use_device_completions
        self.device = device_pool.device
        self.commands_seen: list[tuple[int, int, int, int]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        flags = FLAG_DEVICE_COMPLETIONS if use_device_completions else 0
        struct.pack_into(
            HEADER_FMT,
            self.host_buf,
            0,
            ABI_VERSION,
            flags,
            ring_capacity,
            completion_slots,
            int(disk_slabs.shape[0]),
            4096,
            device_pool.data_ptr(),
            device_pool.numel() * device_pool.element_size(),
            host_pool_bytes,
            device_completions.data_ptr() if use_device_completions else 0,
            0,
        )
        struct.pack_into("<Q", self.host_buf, 64, 0)  # cmd_tail
        struct.pack_into("<Q", self.host_buf, 72, 1)  # active_epoch
        struct.pack_into("<QII", self.host_buf, 128, 0, STATE_RUNNING, 0)  # cmd_head, worker_state, last_error

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        struct.pack_into("<I", self.host_buf, 136, STATE_STOPPED)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def wait_idle(self, timeout_s: float = 2.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            (tail,) = struct.unpack_from("<Q", self.host_buf, 64)
            (head,) = struct.unpack_from("<Q", self.host_buf, 128)
            if head >= tail:
                return
            time.sleep(0.0005)
        raise TimeoutError("host worker did not drain queued commands in time")

    def _run(self) -> None:
        torch.cuda.set_device(self.device)
        copy_stream = torch.cuda.Stream(device=self.device)
        head = 0
        mask = self.ring_capacity - 1
        comp_offset = 256 + self.ring_capacity * 64
        flat_dev = self.device_pool.view(-1)

        while not self._stop.is_set():
            (tail,) = struct.unpack_from("<Q", self.host_buf, 64)
            if head == tail:
                time.sleep(0.0001)
                continue
            while head < tail:
                slot_off = 256 + (head & mask) * 64
                (
                    opcode,
                    _prio,
                    extent_id,
                    comp_slot,
                    host_off,
                    dev_off,
                    nbytes,
                    _epoch,
                    signal_value,
                    _res,
                ) = struct.unpack_from(CMD_FMT, self.host_buf, slot_off)
                self.commands_seen.append((opcode, extent_id, host_off, dev_off))

                if opcode == OPCODE_DISK_TO_HOST:
                    self.host_pool[host_off : host_off + nbytes].copy_(self.disk_slabs[extent_id, :nbytes])
                elif opcode == OPCODE_HOST_TO_DEV:
                    with torch.cuda.stream(copy_stream):
                        flat_dev[dev_off : dev_off + nbytes].copy_(
                            self.host_pool[host_off : host_off + nbytes], non_blocking=True,
                        )
                    copy_stream.synchronize()
                elif opcode == OPCODE_DISK_TO_DEV:
                    src = self.disk_slabs[extent_id, :nbytes]
                    if host_off != BOUNCE_HOST_OFFSET:
                        self.host_pool[host_off : host_off + nbytes].copy_(src)
                    with torch.cuda.stream(copy_stream):
                        flat_dev[dev_off : dev_off + nbytes].copy_(src, non_blocking=True)
                    copy_stream.synchronize()

                if self.use_device_completions:
                    self._signal_buf[0] = signal_value
                    with torch.cuda.stream(copy_stream):
                        self.device_completions[comp_slot : comp_slot + 1].copy_(self._signal_buf, non_blocking=True)
                    copy_stream.synchronize()
                else:
                    struct.pack_into("<Q", self.host_buf, comp_offset + comp_slot * 8, signal_value)

                head += 1
                struct.pack_into("<Q", self.host_buf, 128, head)


def _alloc_harness(
    *,
    device: torch.device,
    L: int,
    E: int,
    slab_bytes: int,
    vram_slots: int,
    s_active: int,
    ring_capacity: int = 64,
    completion_slots: int = 256,
):
    total_exp = L * E
    control_bytes = 256 + ring_capacity * 64 + completion_slots * 8
    control = MappedHostAllocation((control_bytes,), torch.uint8, device)
    control.host_view.zero_()
    device_pool = torch.zeros((vram_slots, slab_bytes), dtype=torch.uint8, device=device)
    dev_comp = torch.zeros((completion_slots,), dtype=torch.int64, device=device)
    dir_meta = torch.zeros((16 + 4 * L,), dtype=torch.int64, device=device)
    status_out = torch.full((1,), -1, dtype=torch.int32, device=device)

    layer_weights = torch.full((L,), 1.0 / L, dtype=torch.float32, device=device)
    priority_order = torch.arange(E, dtype=torch.int32, device=device).unsqueeze(0).expand(L, E).contiguous()

    state = [
        control.device_view,
        dev_comp,
        dir_meta,
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # vram_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # inflight_slot
        torch.zeros((total_exp,), dtype=torch.int32, device=device),      # inflight_is_bypass
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # inflight_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # inflight_cookie
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_inflight_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_inflight_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # ram_inflight_cookie
        torch.zeros((total_exp,), dtype=torch.int32, device=device),      # admit_score
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # vram_owner
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # vram_last_use
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # vram_pin_step
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # vram_slot_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # vram_slot_cookie
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_owner
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # ram_last_use
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_slot_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # ram_slot_cookie
    ]
    active = [
        torch.zeros((1,), dtype=torch.int32, device=device),
        torch.zeros((s_active,), dtype=torch.int32, device=device),
        torch.zeros((s_active,), dtype=torch.int32, device=device),
        torch.full((s_active,), -1, dtype=torch.int32, device=device),
        torch.zeros((s_active,), dtype=torch.int64, device=device),
    ]
    return control, device_pool, status_out, layer_weights, priority_order, state, active


def _assert_gathered_matches(
    *,
    layer: int,
    E: int,
    active_count: int,
    active_ids: list[int],
    disk_slabs: torch.Tensor,
    layer_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    staging: list[torch.Tensor],
    b_w1: int,
    b_w2: int,
    b_w1s: int,
    b_w2s: int,
) -> None:
    stg_w1, stg_w2, stg_w1s, stg_w2s, stg_a1g, stg_w1a, stg_a2g, stg_w2a = [t.cpu() for t in staging]
    a1g, w1a, a2g, w2a = [t.cpu() for t in layer_scales]
    for u in range(active_count):
        e = active_ids[u]
        slab = disk_slabs[layer * E + e]
        assert torch.equal(stg_w1[u].reshape(-1), slab[0:b_w1])
        assert torch.equal(stg_w2[u].reshape(-1), slab[b_w1 : b_w1 + b_w2])
        assert torch.equal(stg_w1s[u].reshape(-1), slab[b_w1 + b_w2 : b_w1 + b_w2 + b_w1s])
        assert torch.equal(stg_w2s[u].reshape(-1), slab[b_w1 + b_w2 + b_w1s : b_w1 + b_w2 + b_w1s + b_w2s])
        assert stg_a1g[u].item() == a1g[e].item()
        assert stg_w1a[u].item() == w1a[e].item()
        assert stg_a2g[u].item() == a2g[e].item()
        assert stg_w2a[u].item() == w2a[e].item()


@pytest.fixture(scope="module")
def kernel_cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("tiered_moe_kernel_cache")


@pytest.fixture(scope="module")
def kernel_mod(kernel_cache_dir):
    return init_tiered_kernel(kernel_cache_dir)


def test_tiered_moe_cuda_non_live_noop_and_undersized_pool_rejection(kernel_mod):
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, slab_bytes, s_active = 2, 8, 4096, 4
    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=2, s_active=s_active,
    )
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        assert state[2][0].item() == 0

        # Non-zero control headers with non-running worker states or incompatible ABI must fail
        # startup instead of being masked as the zeroed warmup no-op.
        for abi_val, worker_state in (
            (ABI_VERSION, 0),                  # Live Idle header before the host worker reaches Running.
            (ABI_VERSION, STATE_STOPPED),      # Live header after the host worker stops.
            (ABI_VERSION + 1, STATE_RUNNING),  # Incompatible ABI version.
            (0, STATE_RUNNING),                # Malformed zero ABI with non-zero state.
        ):
            status_out.fill_(-1)
            struct.pack_into(
                HEADER_FMT, control.host_view.numpy(), 0,
                abi_val, 0, 64, 256, L * E, 4096,
                device_pool.data_ptr(), L * E * slab_bytes, 0, 0, 0,
            )
            struct.pack_into("<QII", control.host_view.numpy(), 128, 0, worker_state, 0)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_init(
                    state[0], state[1], state[2], layer_weights, priority_order,
                    *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
                )
            compute_stream.synchronize()
            assert status_out.item() == 1
            assert state[2][0].item() == 0

        status_out.fill_(-1)
        struct.pack_into(
            HEADER_FMT, control.host_view.numpy(), 0,
            ABI_VERSION, 0, 64, 256, L * E, 4096,
            device_pool.data_ptr(), 2 * slab_bytes, 0, 0, 0,
        )
        struct.pack_into("<QII", control.host_view.numpy(), 128, 0, STATE_RUNNING, 0)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 1
    finally:
        control.close()


@pytest.mark.parametrize("use_device_completions", [True, False])
def test_tiered_moe_cuda_end_to_end_3tier_decode_eviction_and_tiled_prefill(kernel_mod, use_device_completions):
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 8
    b_w1, b_w2, b_w1s, b_w2s = 1024, 1024, 512, 512
    slab_bytes = 4096
    s_active = 4
    vram_slots = 8   # bypass_cap=4, persist_vram=4 -> vcap=[2, 2]
    ram_slots = 10   # inclusive partial -> rcap=[5, 5], experts [5..7] stay disk-only

    gen = torch.Generator().manual_seed(2026)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    layer_scales = [
        tuple(torch.arange(E, dtype=torch.float32, device=device) + 100.0 * l + 10.0 * k for k in range(4))
        for l in range(L)
    ]

    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
    )
    staging = [
        torch.zeros((s_active, b_w1), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w1s), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2s), dtype=torch.uint8, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
    ]
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=64,
        completion_slots=256,
        use_device_completions=use_device_completions,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        meta = state[2].cpu().tolist()
        assert meta[3] == vram_slots and meta[4] == ram_slots and meta[6] == 4 and meta[12] == 0
        assert (meta[17], meta[21]) == (2, 2)
        assert (meta[19], meta[23]) == (5, 5)
        vram_slot_l0 = state[3][:E].cpu().tolist()
        ram_slot_l0 = state[4][:E].cpu().tolist()
        assert all(s >= 0 for s in vram_slot_l0[:2]) and all(s == -1 for s in vram_slot_l0[2:])
        assert all(s >= 0 for s in ram_slot_l0[:5]) and all(s == -1 for s in ram_slot_l0[5:])

        def run_step(
            layer: int, route_ids_list: list[list[int]], valid_tokens: int | None,
            tile_start: int = -1, tile_end: int = -1,
        ):
            r_ids = torch.tensor(route_ids_list, dtype=torch.int32, device=device)
            r_wts = torch.full(r_ids.shape, 0.5, dtype=torch.float32, device=device)
            nv = None if valid_tokens is None else torch.tensor([valid_tokens], dtype=torch.int32, device=device)
            out_ids = torch.full_like(r_ids, -1)
            out_wts = torch.full_like(r_wts, -1.0)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state, r_ids, r_wts, nv, out_ids, out_wts, *active,
                    layer, E, s_active, tile_start, tile_end,
                )
                mod.tiered_moe_wait_and_gather(
                    state[0], state[1], state[2], device_pool,
                    state[3], state[4], state[5], state[6],
                    state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    *active, *staging, *layer_scales[layer],
                    layer, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
                )
            compute_stream.synchronize()
            u = active[0].item()
            e_ids = active[1][:u].cpu().tolist()
            _assert_gathered_matches(
                layer=layer, E=E, active_count=u, active_ids=e_ids,
                disk_slabs=disk_slabs, layer_scales=layer_scales[layer],
                staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
            )
            return out_ids.cpu(), out_wts.cpu(), u, e_ids

        cmds_before = len(worker.commands_seen)
        out_ids, out_wts, u, e_ids = run_step(0, [[0, 1], [6, 7]], valid_tokens=1)
        assert len(worker.commands_seen) == cmds_before
        assert u == 2 and e_ids == [0, 1]
        assert out_ids[0].tolist() == [0, 1]
        assert out_wts[0].tolist() == [0.5, 0.5]
        assert out_wts[1].tolist() == [0.0, 0.0]

        cmds_before = len(worker.commands_seen)
        _, _, u, e_ids = run_step(0, [[2, 0]], valid_tokens=1)
        assert u == 2 and set(e_ids) == {2, 0}
        new_cmds = worker.commands_seen[cmds_before:]
        assert len(new_cmds) == 1 and new_cmds[0][0] == OPCODE_HOST_TO_DEV and new_cmds[0][1] == 2
        assert state[3][2].item() == -1

        cmds_before = len(worker.commands_seen)
        run_step(0, [[2, 0]], valid_tokens=1)
        new_cmds = worker.commands_seen[cmds_before:]
        assert len(new_cmds) == 1 and new_cmds[0][0] == OPCODE_HOST_TO_DEV and new_cmds[0][1] == 2
        assert state[3][2].item() >= 0
        assert state[3][0].item() >= 0 and state[3][1].item() == -1

        cmds_before = len(worker.commands_seen)
        run_step(0, [[2, 0]], valid_tokens=1)
        assert len(worker.commands_seen) == cmds_before

        cmds_before = len(worker.commands_seen)
        run_step(0, [[6, 7]], valid_tokens=1)
        new_cmds = worker.commands_seen[cmds_before:]
        assert len(new_cmds) == 2
        assert all(op == OPCODE_DISK_TO_DEV and h_off != BOUNCE_HOST_OFFSET for op, _, h_off, _ in new_cmds)
        assert state[4][6].item() >= 0 and state[4][7].item() >= 0

        vram_before = state[3][:E].cpu().tolist()
        ram_before = state[4][:E].cpu().tolist()
        prefill_routes = [[(t * 2) % E, (t * 2 + 1) % E] for t in range(16)]
        for tile_start in range(0, E, s_active):
            tile_end = min(E, tile_start + s_active)
            out_ids, out_wts, u, e_ids = run_step(
                0, prefill_routes, valid_tokens=16, tile_start=tile_start, tile_end=tile_end,
            )
            assert u == s_active and e_ids == list(range(tile_start, tile_end))
        assert state[3][:E].cpu().tolist() == vram_before
        assert state[4][:E].cpu().tolist() == ram_before
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_full_resident_fast_path(kernel_mod):
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 4
    b_w1, b_w2, b_w1s, b_w2s = 1024, 1024, 512, 512
    slab_bytes = 4096
    s_active = 4

    gen = torch.Generator().manual_seed(99)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    layer_scales = tuple(torch.arange(E, dtype=torch.float32, device=device) + 5.0 * k for k in range(4))

    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=L * E, s_active=s_active,
    )
    staging = [
        torch.zeros((s_active, b_w1), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w1s), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2s), dtype=torch.uint8, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
    ]
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=0,
        ring_capacity=64,
        completion_slots=256,
        use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        assert state[2][12].item() == 1

        cmds_after_init = len(worker.commands_seen)
        r_ids = torch.tensor([[3, 1], [0, 2]], dtype=torch.int32, device=device)
        r_wts = torch.full_like(r_ids, 0.5, dtype=torch.float32)
        out_ids = torch.zeros_like(r_ids)
        out_wts = torch.zeros_like(r_wts)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state, r_ids, r_wts, None, out_ids, out_wts, *active, 1, E, s_active, -1, -1,
            )
            mod.tiered_moe_wait_and_gather(
                state[0], state[1], state[2], device_pool,
                state[3], state[4], state[5], state[6],
                state[9], state[10],
                state[13], state[16], state[18], state[20],
                *active, *staging, *layer_scales,
                1, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
            )
        compute_stream.synchronize()
        assert len(worker.commands_seen) == cmds_after_init
        u = active[0].item()
        assert u == 4
        _assert_gathered_matches(
            layer=1, E=E, active_count=u, active_ids=active[1][:u].cpu().tolist(),
            disk_slabs=disk_slabs, layer_scales=layer_scales,
            staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
        )
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_shadow_recur_embed_and_direct_prefetch(kernel_mod):
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, D, R_in, E_dim, D_attn = 6, 16, 32, 32, 16, 16, 256
    slab_bytes = 4096
    s_active = 4
    vram_slots = 4 + L * 2   # bypass=4, persist vcap=2 per layer (experts 0, 1 in VRAM)
    ram_slots = L * 6        # inclusive RAM rcap=6 per layer (experts 0..5 in RAM, 6..15 disk-only)

    gen = torch.Generator().manual_seed(777)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128,
        completion_slots=512,
        use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        feat_scratch = torch.zeros((2, 8, D), dtype=torch.bfloat16, device=device)
        logits_scratch = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
        shadow_state = torch.zeros((8, D), dtype=torch.float32, device=device)
        shadow_kv_cache = torch.zeros((L, 2, 8, D_attn), dtype=torch.float32, device=device)

        h_in = torch.ones((2, H), dtype=torch.bfloat16, device=device)
        route_ids = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32, device=device)
        route_weights = torch.full((2, 2), 0.5, dtype=torch.float32, device=device)
        nv = torch.tensor([2], dtype=torch.int32, device=device)

        # Build 44 shared ShadowRecurDepthAttn tensors on GPU.
        shared_w = [
            torch.zeros((D, H), dtype=torch.bfloat16, device=device),         # 0: p_in
            torch.zeros((D, E_dim), dtype=torch.bfloat16, device=device),     # 1: e_up
            torch.ones((D,), dtype=torch.bfloat16, device=device),            # 2: gru_ns
            torch.ones((D,), dtype=torch.bfloat16, device=device),            # 3: gru_nu
            torch.zeros((D, 2 * D), dtype=torch.bfloat16, device=device),     # 4: gru_gz_w
            torch.zeros((D,), dtype=torch.bfloat16, device=device),           # 5: gru_gz_b
            torch.zeros((D, 2 * D), dtype=torch.bfloat16, device=device),     # 6: gru_gr_w
            torch.zeros((D,), dtype=torch.bfloat16, device=device),           # 7: gru_gr_b
            torch.zeros((D, 2 * D), dtype=torch.bfloat16, device=device),     # 8: gru_gc_w
            torch.zeros((D,), dtype=torch.bfloat16, device=device),           # 9: gru_gc_b
            torch.ones((D,), dtype=torch.bfloat16, device=device),            # 10: da_nw
            torch.zeros((D_attn, D), dtype=torch.bfloat16, device=device),    # 11: da_qw
            torch.zeros((2 * D_attn, D), dtype=torch.bfloat16, device=device),  # 12: da_kvw
            torch.zeros((D, D_attn), dtype=torch.bfloat16, device=device),    # 13: da_ow
        ]
        for _ in range(5):  # b0..b3 + nv
            shared_w.extend([
                torch.ones((D,), dtype=torch.bfloat16, device=device),        # nw
                torch.zeros((D, D), dtype=torch.bfloat16, device=device),     # gw
                torch.zeros((D,), dtype=torch.bfloat16, device=device),       # gb
                torch.zeros((D, D), dtype=torch.bfloat16, device=device),     # uw
                torch.zeros((D,), dtype=torch.bfloat16, device=device),       # ub
                torch.zeros((D, D), dtype=torch.bfloat16, device=device),     # dw
            ])
        assert len(shared_w) == 44

        lora_a = torch.zeros((R_in, H), dtype=torch.bfloat16, device=device)
        lora_b = torch.zeros((D, R_in), dtype=torch.bfloat16, device=device)
        p_in_b = torch.ones((D,), dtype=torch.bfloat16, device=device)
        e_emb = torch.zeros((E, E_dim), dtype=torch.bfloat16, device=device)
        film_g = torch.zeros((4, D), dtype=torch.bfloat16, device=device)
        film_b = torch.zeros((4, D), dtype=torch.bfloat16, device=device)
        nv_film_g = torch.zeros((D,), dtype=torch.bfloat16, device=device)
        nv_film_b = torch.zeros((D,), dtype=torch.bfloat16, device=device)

        # 1. Embed-Reshaper prefetches expert 3 (RAM->VRAM) and expert 8 (NVMe->RAM) for layer 0.
        fc1_w = torch.zeros((D, H), dtype=torch.bfloat16, device=device)
        fc1_b = torch.zeros((D,), dtype=torch.bfloat16, device=device)
        fc2_w = torch.zeros((E, D), dtype=torch.bfloat16, device=device)
        fc2_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        fc2_b[3] = 8.0
        fc2_b[8] = 8.0
        w_router_zero = torch.zeros((E, H), dtype=torch.bfloat16, device=device)

        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, feat_scratch, logits_scratch,
                fc1_w, fc1_b, fc2_w, fc2_b,
                w_router_zero, None,
                0, 4, 4, 2, 0, 48, 1.0, 2.0, 0.0, 1, 2,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        embed_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 3 for op, ext, _, _ in embed_cmds)
        assert any(op == OPCODE_DISK_TO_HOST and ext == 8 for op, ext, _, _ in embed_cmds)

        # 2. ShadowRecurDepthAttn runs layer 0 (init shadow_state + kv_cache[0]) and layer 1
        #    (cross-layer GRU update + causal depth attention over layers 0..1) and issues
        #    both DMA prefetch (RAM->VRAM at l+2) and NVMe warm (NVMe->RAM at l+4).
        q_dma_w = torch.zeros((E, D), dtype=torch.bfloat16, device=device)
        q_dma_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        q_dma_b[0] = 8.0  # already in VRAM; pairs with expert 4 so top_k_margin=2 threshold is +1.5
        q_dma_b[4] = 8.0  # in RAM -> triggers HOST_TO_DEV at target layer
        q_nvme_w = torch.zeros((E, D), dtype=torch.bfloat16, device=device)
        q_nvme_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        q_nvme_b[0] = 8.0
        q_nvme_b[10] = 8.0  # disk-only -> triggers DISK_TO_HOST at target layer

        for layer in (0, 1):
            tl_dma = layer + 2
            tl_nvme = layer + 4
            cmds_before = len(worker.commands_seen)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_predict_shadow_recur_and_issue(
                    state[0], state[1], state[2],
                    state[3], state[4],
                    state[5], state[6], state[7], state[8],
                    state[9], state[10], state[11],
                    state[13], state[14], state[15], state[16], state[17],
                    state[18], state[19], state[20], state[21],
                    h_in, route_ids, route_weights, nv,
                    feat_scratch, logits_scratch, shadow_state, shadow_kv_cache,
                    shared_w, lora_a, lora_b, p_in_b, e_emb, film_g, film_b,
                    w_router_zero, None, q_dma_w, q_dma_b,
                    layer, tl_dma, 4,
                    nv_film_g, nv_film_b, w_router_zero, None, q_nvme_w, q_nvme_b,
                    tl_nvme, 4,
                    2, 0, 48, 1.0, 1.0, 1.0, 2.0, 0.0, 2.0, 0.0, 1, 2,
                )
            compute_stream.synchronize()
            worker.wait_idle()
            step_cmds = worker.commands_seen[cmds_before:]
            assert any(op == OPCODE_HOST_TO_DEV and ext == tl_dma * E + 4 for op, ext, _, _ in step_cmds)
            assert any(op == OPCODE_DISK_TO_HOST and ext == tl_nvme * E + 10 for op, ext, _, _ in step_cmds)

        # 3. Direct zero-weight router projection issues DMA prefetch for layer 1 expert 5.
        w_router_direct = torch.full((E, H), -1.0, dtype=torch.bfloat16, device=device)
        w_router_direct[5, :] = 10.0
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, logits_scratch,
                w_router_direct, None, 1, 4,
                None, None, -1, 0,
                2, 0, 48,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        direct_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 1 * E + 5 for op, ext, _, _ in direct_cmds)

        # 4. sqrtsoftplus router scoring (mode=2, DeepSeek V4.1 Flash) computes sqrt(softplus(x)) + bias
        #    and issues DMA prefetch for RAM-resident expert 3 on layer 4.
        w_router_sp = torch.zeros((E, H), dtype=torch.bfloat16, device=device)
        bias_sp = torch.full((E,), -2.0, dtype=torch.float32, device=device)
        bias_sp[3] = 6.0  # in RAM -> triggers HOST_TO_DEV at layer 4
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, logits_scratch,
                w_router_sp, bias_sp, 4, 4,
                None, None, -1, 0,
                2, 2, 48,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        import math
        expected_sp_3 = math.sqrt(math.log(2.0)) + 6.0
        assert abs(float(logits_scratch[3].item()) - expected_sp_3) < 1e-4
        sp_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 4 * E + 3 for op, ext, _, _ in sp_cmds)
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_mxfp4_packer_and_b12x_exact_parity(tmp_path, kernel_cache_dir):
    """Pack real b12x MXFP4 QMMA_REPACKED experts (DeepSeek V4.1 Flash layout) and verify exact numerical parity."""
    from b12x.moe import fused_moe as moe
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TieredMoeRuntime,
    )

    device = torch.device("cuda:0")
    L, E, H, I_local, top_k = 2, 16, 512, 256, 4
    T = 4
    torch.manual_seed(42)

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=10.0,
        ),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
    )

    ref_experts = []
    for _ in range(L):
        packed = moe.PackedWeights(
            w13=torch.randint(0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device),
            w2=torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device),
            w13_block_scales=torch.randint(120, 132, (E, 2 * I_local, H // 32), dtype=torch.uint8, device=device),
            w2_block_scales=torch.randint(120, 132, (E, H, I_local // 32), dtype=torch.uint8, device=device),
            w13_global_scales=torch.ones(E, dtype=torch.float32, device=device),
            w2_global_scales=torch.ones(E, dtype=torch.float32, device=device),
        )
        ref_experts.append(moe.prepare_weights(plan=plan, weights=packed))

    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=top_k,
        extents_dir=tmp_path / "mxfp4_ext", predictor_mode="none",
        s_active_decode=16, s_active_prefill=16, router_score_mode="sqrtsoftplus",
        rank=1, world_size=2,
    )
    packer = TieredExpertExtentPacker(cfg)
    scales = [packer.ingest_layer(l, ref_experts[l], device=device) for l in range(L)]

    routers = tuple(torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05 for _ in range(L))
    biases = tuple(torch.zeros((E,), dtype=torch.float32, device=device) for _ in range(L))
    rt = TieredMoeRuntime(
        cfg, packer, router_weights=routers, router_biases=biases,
        device=device, kernel_cache=kernel_cache_dir, core_storage=None,
    )
    # Build backing slab tensor from the serialized segments so _HostTransferWorker serves real packed slabs.
    slab_bytes = rt.layout.slab_bytes
    seg_raw = [p.read_bytes() for p in rt.seg_paths]
    dir_raw = rt.dir_path.read_bytes()
    disk_slabs = torch.empty((L * E, slab_bytes), dtype=torch.uint8)
    for idx in range(L * E):
        seg_idx, _rsv, off, nb = struct.unpack_from("<IIQQ", dir_raw, idx * 24)
        disk_slabs[idx, :nb].copy_(torch.frombuffer(bytearray(seg_raw[seg_idx][off : off + nb]), dtype=torch.uint8))

    # Populate control header for a 3-tier split (bypass=16 + 8 persistent VRAM slots, 16 RAM slots -> forces misses!).
    vram_slots = min(rt.device_pool.shape[0], 24)
    ram_slots = 16
    worker = _HostTransferWorker(
        control=rt.control_region,
        device_pool=rt.device_pool[:vram_slots],
        device_completions=rt.device_completions,
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=cfg.ring_capacity,
        completion_slots=cfg.completion_slots,
        use_device_completions=True,
    )
    compute_stream = torch.cuda.Stream(device=device)
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            rt.mod.tiered_moe_init(
                rt.control_tensor, rt.device_completions, rt.dir_meta,
                rt.layer_weights, rt.priority_order,
                rt.vram_slot, rt.ram_slot,
                rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                rt.admit_score,
                rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                rt.init_status,
                L, E, slab_bytes, rt.max_vram_slots, rt.max_ram_slots, 16, 16,
            )
        compute_stream.synchronize()
        assert int(rt.init_status.item()) == 0

        x = torch.randn((T, H), dtype=torch.bfloat16, device=device)
        ids = torch.tensor([[0, 3, 9, 15], [1, 4, 10, 14], [2, 5, 11, 13], [0, 7, 12, 15]], dtype=torch.int32, device=device)
        wts = torch.full((T, top_k), 1.5 / top_k, dtype=torch.float32, device=device)
        out_ref = torch.empty((T, H), dtype=torch.bfloat16, device=device)
        out_off = torch.empty((T, H), dtype=torch.bfloat16, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="mxfp4-offload-parity",
            workload_schema="mxfp4-offload",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            ref_ops = [
                PreparedRoutedExperts(
                    x, ref_experts[l], ids, wts, out_ref, session=session, name=f"ref_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            off_ops = [
                PreparedRoutedExperts(
                    x, scales[l], ids, wts, out_off, session=session, name=f"off_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            session.tune(show_progress=False)
            session.freeze()

            for l in range(L):
                with torch.cuda.stream(compute_stream):
                    y_ref = ref_ops[l](x, ids, wts)
                    y_off = off_ops[l](x, ids, wts)
                compute_stream.synchronize()
                u = int(rt.active_count.item())
                eids = rt.active_expert_ids[:u].cpu().tolist()
                impl = ref_experts[l]._impl
                # Verify bit-exact 3-tier slab gathering across VRAM, RAM, and Disk tiers.
                for i, e in enumerate(eids):
                    assert torch.equal(rt.stg_w1[i], impl.w1_fp4[e])
                    assert torch.equal(rt.stg_w2[i], impl.w2_fp4[e])
                    assert torch.equal(rt.stg_w1s[i], impl.w1_blockscale[e])
                    assert torch.equal(rt.stg_w2s[i], impl.w2_blockscale[e])
                # Single-slot routing isolates cross-expert atomicAdd order -> exact 0.0 bit-parity on all 4 slots.
                for k in range(top_k):
                    wts_single = torch.zeros_like(wts)
                    wts_single[:, k] = wts[:, k]
                    with torch.cuda.stream(compute_stream):
                        y_ref_1 = ref_ops[l](x, ids, wts_single)
                        y_off_1 = off_ops[l](x, ids, wts_single)
                    compute_stream.synchronize()
                    assert torch.equal(y_off_1, y_ref_1), f"layer {l} slot {k} single-expert MXFP4 mismatch"
                # Full top_k=4 routing matches within BF16 cross-expert atomicAdd reduction order.
                rel_l2 = (y_off.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
                assert float(rel_l2.item()) < 5e-3, f"layer {l} MXFP4 rel_l2={rel_l2.item():.6f}"
                assert off_ops[l].accepts_prequant_mxfp8 == ref_ops[l].accepts_prequant_mxfp8
    finally:
        worker.stop()
        rt.close()


def _ref_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return xf * r * w.float()


def _ref_shadow_init_ctx(
    ctx_in: torch.Tensor | None,
    *,
    ctx_norm_w: torch.Tensor,
    ctx_fc1_w: torch.Tensor,
    ctx_fc1_b: torch.Tensor,
    ctx_fc2_w: torch.Tensor,
    ctx_fc2_b: torch.Tensor,
    ctx_h0_gate: torch.Tensor | None,
    ctx_h0_null: torch.Tensor | None,
    da_nw: torch.Tensor,
    da_kvw: torch.Tensor,
    ctx_mode: int,
    t_count: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Pure-PyTorch FP32 reference for tiered_moe_shadow_init_ctx."""
    if ctx_in is not None:
        xn = _ref_rms_norm(ctx_in, ctx_norm_w)
        a = torch.nn.functional.silu(xn @ ctx_fc1_w.float().T + ctx_fc1_b.float())
        s_ctx = a @ ctx_fc2_w.float().T + ctx_fc2_b.float()
        x_da = _ref_rms_norm(s_ctx, da_nw)
        d_attn = da_kvw.shape[0] // 2
        k0 = x_da @ da_kvw[:d_attn].float().T
        v0 = x_da @ da_kvw[d_attn:].float().T
        if ctx_mode == 1:
            s_state = s_ctx.clone()
        elif ctx_mode == 2:
            g = ctx_h0_gate.float() if ctx_h0_gate is not None else torch.ones_like(s_ctx[0])
            s_state = s_ctx * g[None, :]
        else:
            s_state = None
        return k0, v0, s_state
    if ctx_mode == 1 and ctx_h0_null is not None:
        return None, None, ctx_h0_null.float()[None, :].expand(t_count, -1).clone()
    return None, None, None


def _ref_shadow_recur_step(
    h_in: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    *,
    shared_w: list[torch.Tensor],
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    p_in_b: torch.Tensor,
    e_emb: torch.Tensor,
    film_g: torch.Tensor,
    film_b: torch.Tensor,
    w_router_dma: torch.Tensor,
    q_dma_w: torch.Tensor,
    q_dma_b: torch.Tensor,
    s_prev: torch.Tensor | None,
    kv_slots: dict[int, tuple[torch.Tensor, torch.Tensor]],
    layer: int,
    kv_slot_offset: int,
    start_slot: int,
    run_l0_gru: int,
    l0_add_ctx: int,
    inv_h_scale: float = 1.0,
    gamma_dma: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP32 reference for one ShadowRecurDepthAttn layer step."""
    t_cnt = h_in.shape[0]
    hf = h_in.float()
    a_in = hf @ lora_a.float().T
    e_in = (route_weights.float().unsqueeze(-1) * e_emb[route_ids.long()].float()).sum(dim=1)
    u = (
        inv_h_scale * (hf @ shared_w[0].float().T)
        + a_in @ lora_b.float().T
        + e_in @ shared_w[1].float().T
        + p_in_b.float()
    )

    do_gru = (layer > 0) or (run_l0_gru != 0)
    do_l0_add = (layer == 0) and (not do_gru) and (l0_add_ctx != 0)
    if do_gru:
        assert s_prev is not None
        sn = _ref_rms_norm(s_prev, shared_w[2])
        un = _ref_rms_norm(u, shared_w[3])
        cat_su = torch.cat([sn, un], dim=-1)
        z = torch.sigmoid(cat_su @ shared_w[4].float().T + shared_w[5].float())
        r = torch.sigmoid(cat_su @ shared_w[6].float().T + shared_w[7].float())
        cand = torch.nn.functional.silu(
            torch.cat([r * sn, un], dim=-1) @ shared_w[8].float().T + shared_w[9].float()
        )
        s = (1.0 - z) * s_prev + z * cand
    elif do_l0_add:
        assert s_prev is not None
        s = s_prev + u
    else:
        s = u

    kv_slot = layer + kv_slot_offset
    x_da = _ref_rms_norm(s, shared_w[10])
    d_attn = shared_w[11].shape[0]
    q = x_da @ shared_w[11].float().T
    k = x_da @ shared_w[12][:d_attn].float().T
    v = x_da @ shared_w[12][d_attn:].float().T
    kv_slots[kv_slot] = (k, v)

    qh = q.view(t_cnt, 4, 64)
    ks = torch.stack([kv_slots[j][0].view(t_cnt, 4, 64) for j in range(start_slot, kv_slot + 1)], dim=0)
    vs = torch.stack([kv_slots[j][1].view(t_cnt, 4, 64) for j in range(start_slot, kv_slot + 1)], dim=0)
    scores = torch.einsum("thd,jthd->thj", qh, ks) * 0.125
    probs = torch.softmax(scores, dim=-1)
    attn = torch.einsum("thj,jthd->thd", probs, vs).reshape(t_cnt, d_attn)
    cur = s + attn @ shared_w[13].float().T

    for bi in range(4):
        wi = 14 + bi * 6
        xn = _ref_rms_norm(cur, shared_w[wi + 0])
        xm = xn * (1.0 + film_g[bi].float()) + film_b[bi].float()
        gate = torch.nn.functional.silu(xm @ shared_w[wi + 1].float().T + shared_w[wi + 2].float())
        up = xm @ shared_w[wi + 3].float().T + shared_w[wi + 4].float()
        cur = cur + (gate * up) @ shared_w[wi + 5].float().T

    feat_dma = cur.to(torch.bfloat16)
    logits_dma = gamma_dma * (hf @ w_router_dma.float().T) + feat_dma.float() @ q_dma_w.float().T + q_dma_b.float()
    return s, feat_dma, logits_dma


def test_tiered_moe_cuda_shadow_slot0_and_ctx_modes_parity(kernel_mod):
    """Numerical parity for tiered_moe_shadow_init_ctx + Slot-0 depth attention across v1, has_ctx=0, and ctx_modes 0/1/2."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, D, R_in, E_dim, D_attn, R_ctx, T = 6, 16, 64, 32, 16, 16, 256, 32, 3
    slab_bytes = 4096
    s_active = 4
    vram_slots = 4 + L * 2
    ram_slots = L * 6

    gen_cpu = torch.Generator().manual_seed(2026)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen_cpu)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128,
        completion_slots=512,
        use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        torch.manual_seed(1337)

        def _rand_bf16(shape, scale: float = 0.2) -> torch.Tensor:
            return (torch.randn(shape, device=device) * scale).to(torch.bfloat16).contiguous()

        shared_w = [
            _rand_bf16((D, H), 0.15),         # 0: p_in
            _rand_bf16((D, E_dim), 0.2),      # 1: e_up
            _rand_bf16((D,), 0.2) + 1.0,      # 2: gru_ns
            _rand_bf16((D,), 0.2) + 1.0,      # 3: gru_nu
            _rand_bf16((D, 2 * D), 0.15),     # 4: gru_gz_w
            _rand_bf16((D,), 0.1),            # 5: gru_gz_b
            _rand_bf16((D, 2 * D), 0.15),     # 6: gru_gr_w
            _rand_bf16((D,), 0.1),            # 7: gru_gr_b
            _rand_bf16((D, 2 * D), 0.15),     # 8: gru_gc_w
            _rand_bf16((D,), 0.1),            # 9: gru_gc_b
            _rand_bf16((D,), 0.2) + 1.0,      # 10: da_nw
            _rand_bf16((D_attn, D), 0.2),     # 11: da_qw
            _rand_bf16((2 * D_attn, D), 0.2), # 12: da_kvw
            _rand_bf16((D, D_attn), 0.15),    # 13: da_ow
        ]
        for _ in range(5):
            shared_w.extend([
                _rand_bf16((D,), 0.1) + 1.0,
                _rand_bf16((D, D), 0.15), _rand_bf16((D,), 0.1),
                _rand_bf16((D, D), 0.15), _rand_bf16((D,), 0.1),
                _rand_bf16((D, D), 0.15),
            ])
        assert len(shared_w) == 44

        layer_params = []
        for _ in range(2):
            layer_params.append(dict(
                lora_a=_rand_bf16((R_in, H), 0.15),
                lora_b=_rand_bf16((D, R_in), 0.2),
                p_in_b=_rand_bf16((D,), 0.1),
                e_emb=_rand_bf16((E, E_dim), 0.25),
                film_g=_rand_bf16((4, D), 0.2),
                film_b=_rand_bf16((4, D), 0.1),
                w_router_dma=_rand_bf16((E, H), 0.15),
                q_dma_w=_rand_bf16((E, D), 0.2),
                q_dma_b=_rand_bf16((E,), 0.1),
                h_in=_rand_bf16((T, H), 0.5),
            ))

        route_ids = torch.tensor([[0, 3], [2, 5], [1, 7]], dtype=torch.int32, device=device)
        route_weights = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], dtype=torch.float32, device=device)
        nv = torch.tensor([T], dtype=torch.int32, device=device)

        ctx_in = _rand_bf16((T, H), 0.6)
        ctx_norm_w = (_rand_bf16((H,), 0.2) + 1.0).to(torch.bfloat16)
        ctx_fc1_w = _rand_bf16((R_ctx, H), 0.15)
        ctx_fc1_b = _rand_bf16((R_ctx,), 0.1)
        ctx_fc2_w = _rand_bf16((D, R_ctx), 0.2)
        ctx_fc2_b = _rand_bf16((D,), 0.1)
        ctx_h0_gate = _rand_bf16((D,), 0.4)
        ctx_h0_null = _rand_bf16((D,), 0.3)

        def _run_cuda_2layers(
            *,
            init_ctx: bool,
            ctx_tensor: torch.Tensor | None,
            ctx_mode: int,
            h0_gate: torch.Tensor | None,
            h0_null: torch.Tensor | None,
            kv_slot_offset: int,
            start_slot: int,
            run_l0_gru: int,
            l0_add_ctx: int,
            poison_slot0: bool = False,
        ):
            feat_scratch = torch.zeros((2, 8, D), dtype=torch.bfloat16, device=device)
            logits_scratch = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
            shadow_state = torch.zeros((8, D), dtype=torch.float32, device=device)
            shadow_kv_cache = torch.zeros((L + 1, 2, 8, D_attn), dtype=torch.float32, device=device)
            if poison_slot0:
                shadow_kv_cache[0, 0].fill_(1e4)
                shadow_kv_cache[0, 1].fill_(-1e4)

            if init_ctx:
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_shadow_init_ctx(
                        state[0], state[2], ctx_tensor, nv,
                        logits_scratch, shadow_state, shadow_kv_cache,
                        ctx_norm_w, ctx_fc1_w, ctx_fc1_b, ctx_fc2_w, ctx_fc2_b,
                        h0_gate, h0_null,
                        shared_w[10], shared_w[12],
                        ctx_mode, T,
                    )
                compute_stream.synchronize()

            slot0_k = shadow_kv_cache[0, 0, :T].clone()
            slot0_v = shadow_kv_cache[0, 1, :T].clone()
            states_out, feats_out, logits_out = [], [], []
            for l in (0, 1):
                lp = layer_params[l]
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_predict_shadow_recur_and_issue(
                        state[0], state[1], state[2],
                        state[3], state[4],
                        state[5], state[6], state[7], state[8],
                        state[9], state[10], state[11],
                        state[13], state[14], state[15], state[16], state[17],
                        state[18], state[19], state[20], state[21],
                        lp["h_in"], route_ids, route_weights, nv,
                        feat_scratch, logits_scratch, shadow_state, shadow_kv_cache,
                        shared_w,
                        lp["lora_a"], lp["lora_b"], lp["p_in_b"], lp["e_emb"],
                        lp["film_g"], lp["film_b"],
                        lp["w_router_dma"], None, lp["q_dma_w"], lp["q_dma_b"],
                        l, l + 2, 4,
                        None, None, None, None, None, None,
                        -1, 0,
                        T, 0, 48, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 2,
                        kv_slot_offset, start_slot,
                        run_l0_gru if l == 0 else 0,
                        l0_add_ctx if l == 0 else 0,
                    )
                compute_stream.synchronize()
                worker.wait_idle()
                states_out.append(shadow_state[:T].clone())
                feats_out.append(feat_scratch[0, :T, :D].clone())
                logits_out.append(logits_scratch[: T * E].view(T, E).clone())
            return slot0_k, slot0_v, states_out, feats_out, logits_out

        def _assert_matches_ref(
            *,
            init_ctx: bool,
            ctx_tensor: torch.Tensor | None,
            ctx_mode: int,
            h0_gate: torch.Tensor | None,
            h0_null: torch.Tensor | None,
            kv_slot_offset: int,
            start_slot: int,
            run_l0_gru: int,
            l0_add_ctx: int,
            poison_slot0: bool = False,
        ):
            slot0_k, slot0_v, states, feats, logits = _run_cuda_2layers(
                init_ctx=init_ctx, ctx_tensor=ctx_tensor, ctx_mode=ctx_mode,
                h0_gate=h0_gate, h0_null=h0_null,
                kv_slot_offset=kv_slot_offset, start_slot=start_slot,
                run_l0_gru=run_l0_gru, l0_add_ctx=l0_add_ctx,
                poison_slot0=poison_slot0,
            )
            kv_ref: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            s_ref = None
            if init_ctx:
                k0_ref, v0_ref, s_ref = _ref_shadow_init_ctx(
                    ctx_tensor,
                    ctx_norm_w=ctx_norm_w, ctx_fc1_w=ctx_fc1_w, ctx_fc1_b=ctx_fc1_b,
                    ctx_fc2_w=ctx_fc2_w, ctx_fc2_b=ctx_fc2_b,
                    ctx_h0_gate=h0_gate, ctx_h0_null=h0_null,
                    da_nw=shared_w[10], da_kvw=shared_w[12],
                    ctx_mode=ctx_mode, t_count=T,
                )
                if k0_ref is not None and v0_ref is not None:
                    kv_ref[0] = (k0_ref, v0_ref)
                    torch.testing.assert_close(slot0_k, k0_ref, atol=2e-3, rtol=2e-3)
                    torch.testing.assert_close(slot0_v, v0_ref, atol=2e-3, rtol=2e-3)

            for l in (0, 1):
                lp = layer_params[l]
                s_ref, feat_ref, logit_ref = _ref_shadow_recur_step(
                    lp["h_in"], route_ids, route_weights,
                    shared_w=shared_w,
                    lora_a=lp["lora_a"], lora_b=lp["lora_b"], p_in_b=lp["p_in_b"], e_emb=lp["e_emb"],
                    film_g=lp["film_g"], film_b=lp["film_b"],
                    w_router_dma=lp["w_router_dma"], q_dma_w=lp["q_dma_w"], q_dma_b=lp["q_dma_b"],
                    s_prev=s_ref, kv_slots=kv_ref,
                    layer=l, kv_slot_offset=kv_slot_offset, start_slot=start_slot,
                    run_l0_gru=run_l0_gru if l == 0 else 0,
                    l0_add_ctx=l0_add_ctx if l == 0 else 0,
                )
                torch.testing.assert_close(states[l], s_ref, atol=3e-3, rtol=3e-3)
                torch.testing.assert_close(feats[l].float(), feat_ref.float(), atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(logits[l], logit_ref, atol=2e-2, rtol=2e-2)
            return states, feats, logits

        # 1. v1 mode (kv_slot_offset=0, start_slot=0)
        v1_states, v1_feats, v1_logits = _assert_matches_ref(
            init_ctx=False, ctx_tensor=None, ctx_mode=0, h0_gate=None, h0_null=None,
            kv_slot_offset=0, start_slot=0, run_l0_gru=0, l0_add_ctx=0,
        )

        # 2. has_ctx=0 with poisoned Slot 0 (kv_slot_offset=1, start_slot=1) -> bit-exact v1 parity, ZERO sink bleed!
        noctx_states, noctx_feats, noctx_logits = _assert_matches_ref(
            init_ctx=False, ctx_tensor=None, ctx_mode=0, h0_gate=None, h0_null=None,
            kv_slot_offset=1, start_slot=1, run_l0_gru=0, l0_add_ctx=0, poison_slot0=True,
        )
        for l in (0, 1):
            assert torch.equal(noctx_states[l], v1_states[l])
            assert torch.equal(noctx_feats[l], v1_feats[l])
            assert torch.equal(noctx_logits[l], v1_logits[l])

        # 3a. has_ctx=1, ctx_mode=0 (Slot-0 KV only)
        m0_states, _, m0_logits = _assert_matches_ref(
            init_ctx=True, ctx_tensor=ctx_in, ctx_mode=0, h0_gate=None, h0_null=None,
            kv_slot_offset=1, start_slot=0, run_l0_gru=0, l0_add_ctx=0,
        )
        assert not torch.allclose(m0_logits[0], v1_logits[0], atol=1e-3)

        # 3b. has_ctx=1, ctx_mode=1 (GRU at l=0 initialized from s_ctx)
        _assert_matches_ref(
            init_ctx=True, ctx_tensor=ctx_in, ctx_mode=1, h0_gate=None, h0_null=ctx_h0_null,
            kv_slot_offset=1, start_slot=0, run_l0_gru=1, l0_add_ctx=0,
        )

        # 3b-fallback. has_ctx=0, ctx_mode=1 with h0_null fallback + Slot 0 poisoned & masked out!
        _assert_matches_ref(
            init_ctx=True, ctx_tensor=None, ctx_mode=1, h0_gate=None, h0_null=ctx_h0_null,
            kv_slot_offset=1, start_slot=1, run_l0_gru=1, l0_add_ctx=0, poison_slot0=True,
        )

        # 3c. has_ctx=1, ctx_mode=2 (Slot-0 KV + gated residual s_0 = u_0 + g * s_ctx)
        _assert_matches_ref(
            init_ctx=True, ctx_tensor=ctx_in, ctx_mode=2, h0_gate=ctx_h0_gate, h0_null=None,
            kv_slot_offset=1, start_slot=0, run_l0_gru=0, l0_add_ctx=1,
        )

        # 3c-warmstart. ctx_mode=2 with h0_gate=0 keeps s_0 bit-identical to u_0 while still attending Slot 0!
        zero_gate = torch.zeros((D,), dtype=torch.bfloat16, device=device)
        ws_states, _, _ = _assert_matches_ref(
            init_ctx=True, ctx_tensor=ctx_in, ctx_mode=2, h0_gate=zero_gate, h0_null=None,
            kv_slot_offset=1, start_slot=0, run_l0_gru=0, l0_add_ctx=1,
        )
        assert torch.equal(ws_states[0], v1_states[0])

        # 4. v2 embed_prefetch with fc1_ctx_w + gamma_ctx numerical parity
        emb_in = _rand_bf16((T, H), 0.4)
        fc1_w = _rand_bf16((R_ctx, H), 0.15)
        fc1_ctx_w = _rand_bf16((R_ctx, H), 0.15)
        fc1_b = _rand_bf16((R_ctx,), 0.1)
        fc2_w = _rand_bf16((E, R_ctx), 0.2)
        fc2_b = _rand_bf16((E,), 0.1)
        w_router_e = _rand_bf16((E, H), 0.15)
        gamma_e, gamma_ctx = 0.8, 0.35
        feat_s = torch.zeros((2, 8, R_ctx), dtype=torch.bfloat16, device=device)
        logits_s = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                emb_in, nv, feat_s, logits_s,
                fc1_w, fc1_b, fc2_w, fc2_b,
                w_router_e, None,
                0, 0, 0, T, 0, 48,
                gamma_e, 0.0, 0.0, 0, 2,
                ctx_in, fc1_ctx_w, gamma_ctx,
            )
        compute_stream.synchronize()
        feat_ref = torch.nn.functional.silu(
            emb_in.float() @ fc1_w.float().T + ctx_in.float() @ fc1_ctx_w.float().T + fc1_b.float()
        ).to(torch.bfloat16)
        logits_ref = (
            gamma_e * (emb_in.float() @ w_router_e.float().T)
            + gamma_ctx * (ctx_in.float() @ w_router_e.float().T)
            + feat_ref.float() @ fc2_w.float().T
            + fc2_b.float()
        )
        torch.testing.assert_close(feat_s[0, :T, :R_ctx].float(), feat_ref.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(logits_s[: T * E].view(T, E), logits_ref, atol=2e-2, rtol=2e-2)
    finally:
        worker.stop()
        control.close()
