// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Shared Helios AsyncTransfer ABI v1 definitions and PTX memory-order helpers
// for tiered GPU-resident multi-LoRA swapping.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>

namespace flare_lora {

constexpr uint32_t ABI_VERSION = 1u;
constexpr uint32_t STATE_RUNNING = 1u;
constexpr uint32_t STATE_STOPPED = 2u;
constexpr uint32_t STATE_ERROR = 3u;

constexpr uint32_t OPCODE_DISK_TO_HOST = 1u;
constexpr uint32_t OPCODE_HOST_TO_DEV = 2u;
constexpr uint32_t OPCODE_DISK_TO_DEV = 3u;

constexpr uint32_t PRIO_DEMAND = 0u;
constexpr uint32_t PRIO_PREFETCH = 1u;

constexpr uint32_t FLAG_DEVICE_COMPLETIONS = 1u << 0;
constexpr uint64_t BOUNCE_HOST_OFFSET = ~0ULL;
constexpr uint64_t COMPLETION_ERROR_BIT = 1ULL << 63;

constexpr int32_t MAX_ADAPTERS = 256;
constexpr int32_t MAX_PAD_RANK = 2048;
constexpr int32_t DIR_META_LEN = 16;

// dir_meta int64[16] layout
constexpr int META_POOL_BASE = 0;        // uint64 device VA of DEVICE_POOL (0 in resident mode -> use tensor ptr)
constexpr int META_VRAM_SLOTS = 1;       // active VRAM slot capacity M
constexpr int META_RAM_SLOTS = 2;        // active host RAM slot capacity R (0 when engine host pool is disabled)
constexpr int META_NUM_ADAPTERS = 3;     // total adapters N
constexpr int META_SLAB_BYTES = 4;       // bytes per adapter slab (4 KiB aligned)
constexpr int META_ASYNC_ACTIVE = 5;     // 1 when live Helios AsyncTransfer worker active, 0 otherwise
constexpr int META_RING_TAIL = 6;        // producer tail cursor
constexpr int META_NEXT_COOKIE = 7;      // monotonic completion cookie counter (lower 63 bits)
constexpr int META_NEXT_COMP_SLOT = 8;   // round-robin completion slot index
constexpr int META_STEP_COUNTER = 9;     // monotonic step counter for LRU & pinning
constexpr int META_STAT_HITS = 10;       // step-level all-resident hits
constexpr int META_STAT_MISSES = 11;     // total adapter misses queued
constexpr int META_STAT_RAM_HITS = 12;   // misses satisfied via HOST_TO_DEV
constexpr int META_STAT_DISK_LOADS = 13; // misses satisfied via DISK_TO_DEV
constexpr int META_STAT_EVICTIONS = 14;  // VRAM slot evictions
constexpr int META_STICKY_ERROR = 15;    // non-zero on fatal worker/DMA/overflow error (fail-closed)

// Exact Helios AsyncTransfer ABI v1 ControlHeader (helios/src/async_transfer/ring.rs).
struct alignas(64) ControlHeader {
    // Cache line 0 (bytes 0..64): immutable startup geometry.
    uint32_t abi_version;             // 0
    uint32_t flags;                   // 4
    uint32_t ring_capacity;           // 8
    uint32_t completion_slots;        // 12
    uint32_t extent_count;            // 16
    uint32_t alignment;               // 20
    uint64_t device_pool_base;        // 24
    uint64_t device_pool_bytes;       // 32
    uint64_t host_pool_bytes;         // 40
    uint64_t device_completions_base; // 48
    uint64_t _pad0;                   // 56

    // Cache line 1 (bytes 64..128): producer doorbells (GPU -> host).
    uint64_t cmd_tail;                // 64
    uint64_t active_epoch;            // 72
    uint64_t _pad1[6];                // 80..127

    // Cache line 2 (bytes 128..192): consumer state (host -> GPU).
    uint64_t cmd_head;                // 128
    uint32_t worker_state;            // 136
    uint32_t last_error;              // 140
    uint64_t _pad2[6];                // 144..191

    // Cache line 3 (bytes 192..256): host telemetry counters.
    uint64_t submitted_cmds;          // 192
    uint64_t completed_cmds;          // 200
    uint64_t canceled_cmds;           // 208
    uint64_t rejected_cmds;           // 216
    uint64_t bytes_disk_to_host;      // 224
    uint64_t bytes_host_to_dev;       // 232
    uint64_t bytes_disk_to_dev;       // 240
    uint64_t active_inflight;         // 248
};

static_assert(sizeof(ControlHeader) == 256, "ControlHeader must be 256 bytes");

// Exact Helios AsyncTransfer ABI v1 TransferCommand (helios/src/async_transfer/ring.rs).
struct alignas(64) TransferCommand {
    uint32_t opcode;          // 0
    uint32_t priority;        // 4
    uint32_t extent_id;       // 8
    uint32_t completion_slot; // 12
    uint64_t host_offset;     // 16
    uint64_t device_offset;   // 24
    uint64_t nbytes;          // 32
    uint64_t epoch;           // 40
    uint64_t signal_value;    // 48
    uint64_t _reserved;       // 56
};

static_assert(sizeof(TransferCommand) == 64, "TransferCommand must be 64 bytes");

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_relaxed_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ TransferCommand* ring_ptr(ControlHeader* hdr) {
    return reinterpret_cast<TransferCommand*>(reinterpret_cast<uint8_t*>(hdr) + 256);
}

__device__ __forceinline__ bool is_dev_completions(const ControlHeader* hdr, const uint64_t* dev_comp) {
    return ((hdr->flags & FLAG_DEVICE_COMPLETIONS) != 0u)
        && (hdr->device_completions_base != 0ULL || dev_comp != nullptr);
}

__device__ __forceinline__ uint64_t* completions_ptr(ControlHeader* hdr, uint64_t* dev_comp) {
    if (is_dev_completions(hdr, dev_comp)) {
        return (hdr->device_completions_base != 0ULL)
            ? reinterpret_cast<uint64_t*>(hdr->device_completions_base)
            : dev_comp;
    }
    const size_t comp_off = 256u + static_cast<size_t>(hdr->ring_capacity) * sizeof(TransferCommand);
    return reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(hdr) + comp_off);
}

__device__ __forceinline__ uint64_t ld_comp_u64(const uint64_t* ptr, bool is_dev) {
    return is_dev ? ld_acquire_gpu_u64(ptr) : ld_acquire_sys_u64(ptr);
}

__device__ __forceinline__ void store_cmd_sys(TransferCommand* dst, const TransferCommand& src) {
    const auto* s = reinterpret_cast<const uint64_t*>(&src);
    auto* d = reinterpret_cast<uint64_t*>(dst);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        st_relaxed_sys_u64(d + i, s[i]);
    }
}

#ifdef __CUDACC__
__device__ __forceinline__ void commit_ring_tail(
    ControlHeader* hdr,
    uint64_t ring_cap,
    uint64_t new_tail
) {
    __threadfence_system();
    if (new_tail > 0ULL && ring_cap > 0ULL) {
        const uint64_t mask = ring_cap - 1ULL;
        const TransferCommand* last = ring_ptr(hdr) + ((new_tail - 1ULL) & mask);
        // Mandatory PCIe Non-Posted Read-Back Flush (PCIe Base Spec 2.4.1):
        // Under NVreg_EnablePCIERelaxedOrderingMode=1, Posted Writes to ring[..new_tail-1]
        // can be overtaken by cmd_tail unless a Non-Posted Read (MRd) completes before
        // publishing cmd_tail. Consuming flush_val via a scoreboard-dependent check forces
        // wait for CplD, guaranteeing all staged TransferCommands landed in host RAM.
        const uint64_t flush_val = ld_acquire_sys_u64(&last->signal_value);
        if (flush_val == ~0ULL) {
            __trap();
        }
    }
    st_release_sys_u64(&hdr->cmd_tail, new_tail);
}
#endif

__device__ __forceinline__ bool wait_cookie(
    ControlHeader* hdr,
    uint64_t* comp,
    uint32_t cslot,
    uint64_t expected,
    bool is_dev
) {
    uint32_t spins = 0;
    while (true) {
        const uint64_t observed = ld_comp_u64(comp + cslot, is_dev);
        if ((observed & COMPLETION_ERROR_BIT) != 0ULL) {
            return false;
        }
        if (observed >= expected) {
            return true;
        }
        if ((++spins & 63u) == 0u) {
            if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING) {
                const uint64_t final_obs = ld_comp_u64(comp + cslot, is_dev);
                return ((final_obs & COMPLETION_ERROR_BIT) == 0ULL) && (final_obs >= expected);
            }
            #if __CUDA_ARCH__ >= 700
            __nanosleep(256);
            #endif
        }
    }
}

__device__ __forceinline__ bool ring_ensure_space(
    ControlHeader* hdr,
    uint64_t ring_cap,
    uint64_t tail,
    uint64_t& cached_head,
    uint64_t needed
) {
    if (tail - cached_head + needed <= ring_cap) {
        return true;
    }
    uint32_t spins = 0;
    while (true) {
        cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
        if (tail - cached_head + needed <= ring_cap) {
            return true;
        }
        if ((++spins & 63u) == 0u) {
            if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING) {
                return false;
            }
            #if __CUDA_ARCH__ >= 700
            __nanosleep(256);
            #endif
        }
    }
}

void lora_init_launch(
    torch::Tensor control,
    torch::Tensor dev_comp,
    torch::Tensor dir_meta,
    torch::Tensor device_pool,
    torch::Tensor vram_slot,
    torch::Tensor vram_owner,
    torch::Tensor vram_last_use,
    torch::Tensor vram_pin_step,
    torch::Tensor ram_slot,
    torch::Tensor ram_owner,
    torch::Tensor ram_last_use,
    torch::Tensor ram_pin_step,
    torch::Tensor comp_expected,
    torch::Tensor status_out,
    int64_t num_adapters,
    int64_t slab_bytes,
    int64_t configured_vram_slots,
    int64_t max_ram_slots
);

void lora_ensure_resident_launch(
    torch::Tensor control,
    torch::Tensor dev_comp,
    torch::Tensor dir_meta,
    torch::Tensor device_pool,
    torch::Tensor vram_slot,
    torch::Tensor vram_owner,
    torch::Tensor vram_last_use,
    torch::Tensor vram_pin_step,
    torch::Tensor ram_slot,
    torch::Tensor ram_owner,
    torch::Tensor ram_last_use,
    torch::Tensor ram_pin_step,
    torch::Tensor comp_expected,
    torch::Tensor token_adapter_ids,
    torch::Tensor token_scales,
    torch::Tensor out_token_slots,
    int64_t num_adapters,
    int64_t slab_bytes,
    int64_t resident_mode
);

void lora_apply_add_launch(
    torch::Tensor x,
    torch::Tensor y,
    torch::Tensor mid_scratch,
    torch::Tensor device_pool,
    torch::Tensor dir_meta,
    torch::Tensor token_slots,
    torch::Tensor token_scales,
    int64_t off_a,
    int64_t off_b,
    int64_t slab_bytes,
    int64_t pad_rank,
    int64_t in_features,
    int64_t out_features,
    int64_t out_col_offset
);

}  // namespace flare_lora
