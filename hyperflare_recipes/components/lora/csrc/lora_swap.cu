// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// GPU-resident startup TuningGraph initializer and per-step LRU AsyncTransfer swap manager.

#include "lora_common.cuh"

namespace flare_lora {

__global__ void lora_init_kernel(
    uint8_t* control_raw,
    int64_t control_bytes,
    uint64_t* dev_comp,
    int64_t dev_comp_len,
    int64_t* dir_meta,
    uint64_t device_pool_fallback_va,
    int32_t* vram_slot,
    int32_t* vram_owner,
    int64_t* vram_last_use,
    int64_t* vram_pin_step,
    int32_t* ram_slot,
    int32_t* ram_owner,
    int64_t* ram_last_use,
    int64_t* ram_pin_step,
    uint64_t* comp_expected,
    int64_t comp_expected_len,
    int32_t* status_out,
    int64_t num_adapters,
    int64_t slab_bytes,
    int64_t configured_vram_slots,
    int64_t max_ram_slots
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    // Perform ALL geometry, ABI, cookie-headroom, and quiescence checks BEFORE mutating
    // any directory state so a refused handoff alters only *status_out.
    if (num_adapters <= 0 || num_adapters > MAX_ADAPTERS
        || slab_bytes <= 0 || (slab_bytes & 4095LL) != 0
        || configured_vram_slots <= 0 || max_ram_slots < 0
        || control_bytes < static_cast<int64_t>(sizeof(ControlHeader)) || comp_expected_len < 4) {
        *status_out = 1;
        return;
    }

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const uint32_t abi = ld_acquire_sys_u32(&hdr->abi_version);
    const uint32_t state = ld_acquire_sys_u32(&hdr->worker_state);

    // Fail closed unless a live Helios AsyncTransfer worker is running.
    if (abi != ABI_VERSION || state != STATE_RUNNING) {
        *status_out = 1;
        return;
    }

    const uint32_t ring_cap = hdr->ring_capacity;
    const bool ring_pow2 = (ring_cap >= 16u) && ((ring_cap & (ring_cap - 1u)) == 0u);
    if (!ring_pow2
        || hdr->completion_slots < 4u
        || comp_expected_len < static_cast<int64_t>(hdr->completion_slots)
        || hdr->extent_count < static_cast<uint32_t>(num_adapters)) {
        *status_out = 1;
        return;
    }

    // Validate full ABI backing footprint BEFORE deriving ring or completion pointers.
    const bool is_dev = is_dev_completions(hdr, dev_comp);
    const int64_t ring_bytes = static_cast<int64_t>(ring_cap) * static_cast<int64_t>(sizeof(TransferCommand));
    const int64_t host_comp_bytes = is_dev ? 0LL : (static_cast<int64_t>(hdr->completion_slots) * 8LL);
    if (control_bytes < static_cast<int64_t>(sizeof(ControlHeader)) + ring_bytes + host_comp_bytes) {
        *status_out = 1;
        return;
    }
    if (is_dev && hdr->device_completions_base == 0ULL
        && dev_comp_len < static_cast<int64_t>(hdr->completion_slots)) {
        *status_out = 1;
        return;
    }

    int64_t actual_vram = static_cast<int64_t>(hdr->device_pool_bytes / static_cast<uint64_t>(slab_bytes));
    if (actual_vram < configured_vram_slots) {
        // Fail startup closed if the runtime pool is smaller than the guaranteed batch slot count.
        *status_out = 1;
        return;
    }
    actual_vram = configured_vram_slots;

    int64_t actual_ram = static_cast<int64_t>(hdr->host_pool_bytes / static_cast<uint64_t>(slab_bytes));
    if (actual_ram > max_ram_slots) {
        actual_ram = max_ram_slots;
    }
    if (actual_ram < 0) {
        actual_ram = 0;
    }

    const uint64_t init_tail = ld_acquire_sys_u64(&hdr->cmd_tail);
    const uint64_t init_head = ld_acquire_sys_u64(&hdr->cmd_head);
    const uint64_t init_inflight = ld_acquire_sys_u64(&hdr->active_inflight);
    const uint64_t init_submitted = ld_acquire_sys_u64(&hdr->submitted_cmds);
    const uint64_t init_retired =
        ld_acquire_sys_u64(&hdr->completed_cmds)
        + ld_acquire_sys_u64(&hdr->canceled_cmds)
        + ld_acquire_sys_u64(&hdr->rejected_cmds);
    if (init_tail != init_head || init_inflight != 0ULL || init_submitted != init_retired) {
        // Require a worker-confirmed quiescent channel (no queued or in-flight DMA) before
        // resetting slot ownership or seeding the completion cookie counter.
        *status_out = 1;
        return;
    }

    // Seed cookie counter strictly above any existing completion words so re-init
    // can never mistake a prior completion for a fresh transfer. Also require strictly
    // positive 63-bit headroom (< ~COMPLETION_ERROR_BIT) so the next cookie cannot wrap to 0.
    constexpr uint64_t MAX_VALID_COOKIE = ~COMPLETION_ERROR_BIT;
    uint64_t* comp = completions_ptr(hdr, dev_comp);
    uint64_t max_cookie = 0;
    for (uint32_t c = 0; c < hdr->completion_slots; ++c) {
        const uint64_t v = ld_comp_u64(comp + c, is_dev);
        if ((v & COMPLETION_ERROR_BIT) != 0ULL || v >= MAX_VALID_COOKIE) {
            *status_out = 1;
            return;
        }
        if (v > max_cookie) {
            max_cookie = v;
        }
    }

    // Re-confirm quiescence after scanning completions so a concurrent submission or
    // late-retiring DMA cannot slip in during handoff.
    if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING
        || ld_acquire_sys_u64(&hdr->cmd_tail) != init_tail
        || ld_acquire_sys_u64(&hdr->cmd_head) != init_head
        || ld_acquire_sys_u64(&hdr->active_inflight) != 0ULL
        || ld_acquire_sys_u64(&hdr->submitted_cmds) != init_submitted) {
        *status_out = 1;
        return;
    }

    // Handoff validated: now reset and initialize directory state.
    for (int i = 0; i < DIR_META_LEN; ++i) {
        dir_meta[i] = 0;
    }
    for (int64_t a = 0; a < num_adapters; ++a) {
        vram_slot[a] = -1;
        ram_slot[a] = -1;
    }
    for (int64_t s = 0; s < configured_vram_slots; ++s) {
        vram_owner[s] = -1;
        vram_last_use[s] = 0;
        vram_pin_step[s] = 0;
    }
    for (int64_t r = 0; r < max_ram_slots; ++r) {
        ram_owner[r] = -1;
        ram_last_use[r] = 0;
        ram_pin_step[r] = 0;
    }
    for (int64_t c = 0; c < comp_expected_len; ++c) {
        comp_expected[c] = 0;
    }

    const uint64_t pool_va = (hdr->device_pool_base != 0) ? hdr->device_pool_base : device_pool_fallback_va;
    dir_meta[META_NUM_ADAPTERS] = num_adapters;
    dir_meta[META_SLAB_BYTES] = slab_bytes;
    dir_meta[META_POOL_BASE] = static_cast<int64_t>(pool_va);
    dir_meta[META_VRAM_SLOTS] = actual_vram;
    dir_meta[META_RAM_SLOTS] = actual_ram;
    dir_meta[META_ASYNC_ACTIVE] = 1;
    dir_meta[META_RING_TAIL] = static_cast<int64_t>(init_tail);
    dir_meta[META_NEXT_COOKIE] = static_cast<int64_t>(max_cookie);
    dir_meta[META_NEXT_COMP_SLOT] = 0;
    dir_meta[META_STEP_COUNTER] = 0;
    dir_meta[META_STICKY_ERROR] = 0;
    *status_out = 0;
}

__global__ void lora_ensure_resident_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    int32_t* vram_slot,
    int32_t* vram_owner,
    int64_t* vram_last_use,
    int64_t* vram_pin_step,
    int32_t* ram_slot,
    int32_t* ram_owner,
    int64_t* ram_last_use,
    int64_t* ram_pin_step,
    uint64_t* comp_expected,
    const int32_t* __restrict__ token_adapter_ids,
    const float* __restrict__ token_scales,
    int32_t* __restrict__ out_token_slots,
    int32_t num_tokens,
    int32_t num_adapters,
    int64_t slab_bytes,
    int32_t resident_mode
) {
    const int tid = threadIdx.x;

    if (resident_mode != 0) {
        for (int t = tid; t < num_tokens; t += blockDim.x) {
            const int32_t a = token_adapter_ids[t];
            const float sc = token_scales[t];
            out_token_slots[t] = (a >= 1 && a <= num_adapters && sc > 0.0f) ? (a - 1) : -1;
        }
        return;
    }

    constexpr int BITMAP_WORDS = MAX_ADAPTERS / 32;
    __shared__ uint32_t s_needed_mask[BITMAP_WORDS];
    __shared__ int64_t s_step;
    __shared__ int64_t s_vram_cap;
    __shared__ int32_t s_async_active;
    __shared__ int32_t s_needed_list[MAX_ADAPTERS];
    __shared__ int32_t s_missing_list[MAX_ADAPTERS];
    __shared__ int32_t s_pend_a[MAX_ADAPTERS];
    __shared__ int32_t s_pend_vram[MAX_ADAPTERS];
    __shared__ int32_t s_pend_ram[MAX_ADAPTERS];
    __shared__ uint8_t s_pend_ram_write[MAX_ADAPTERS];
    __shared__ uint32_t s_pend_cslot[MAX_ADAPTERS];
    __shared__ uint64_t s_pend_cookie[MAX_ADAPTERS];

    if (tid < BITMAP_WORDS) {
        s_needed_mask[tid] = 0u;
    }
    __syncthreads();

    for (int t = tid; t < num_tokens; t += blockDim.x) {
        const int32_t a = token_adapter_ids[t];
        const float sc = token_scales[t];
        if (a >= 1 && a <= num_adapters && sc > 0.0f) {
            const uint32_t idx = static_cast<uint32_t>(a - 1);
            atomicOr(&s_needed_mask[idx >> 5], 1u << (idx & 31u));
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t n_needed = 0;
        for (int32_t a = 0; a < num_adapters; ++a) {
            if ((s_needed_mask[a >> 5] & (1u << (a & 31))) != 0u) {
                s_needed_list[n_needed++] = a;
            }
        }

        const int32_t async_active = static_cast<int32_t>(dir_meta[META_ASYNC_ACTIVE]);
        const int64_t vram_cap = dir_meta[META_VRAM_SLOTS];
        const int64_t ram_cap = dir_meta[META_RAM_SLOTS];
        s_async_active = async_active;
        s_vram_cap = vram_cap;

        int64_t step = dir_meta[META_STEP_COUNTER];
        if (n_needed > 0) {
            // Fail closed on sticky error, uninitialized tiered runtime, or batch slot overflow.
            if (dir_meta[META_STICKY_ERROR] != 0 || async_active == 0 || vram_cap <= 0 || n_needed > vram_cap) {
                dir_meta[META_STICKY_ERROR] = 1;
                __threadfence_system();
                __trap();
            }

            step += 1;
            dir_meta[META_STEP_COUNTER] = step;

            int32_t missing_count = 0;

            // Pass 1: pin already-resident hits first so we never evict an adapter needed in this step.
            for (int32_t i = 0; i < n_needed; ++i) {
                const int32_t a = s_needed_list[i];
                const int32_t slot = vram_slot[a];
                if (slot >= 0 && slot < vram_cap && vram_owner[slot] == a) {
                    vram_pin_step[slot] = step;
                    vram_last_use[slot] = step;
                } else {
                    s_missing_list[missing_count++] = a;
                    // Reserve valid H2D sources before any disk fill can choose a host victim.
                    const int32_t r = ram_cap > 0 ? ram_slot[a] : -1;
                    if (r >= 0 && r < ram_cap && ram_owner[r] == a) {
                        ram_pin_step[r] = step;
                    }
                }
            }

            if (missing_count == 0) {
                dir_meta[META_STAT_HITS] += 1;
            } else {
                auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
                const bool is_dev = is_dev_completions(hdr, dev_comp);
                uint64_t* comp = completions_ptr(hdr, dev_comp);
                const uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
                const uint32_t comp_slots = hdr->completion_slots;
                uint64_t tail = static_cast<uint64_t>(dir_meta[META_RING_TAIL]);
                uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);

                if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING) {
                    dir_meta[META_STICKY_ERROR] = 1;
                    __threadfence_system();
                    __trap();
                }

                // Pending in-flight transfers in the current published chunk.
                // Ownership is committed ONLY after wait_cookie succeeds with zero error bit.
                int32_t pend_count = 0;

                auto flush_and_drain = [&]() {
                    if (pend_count == 0) return;
                    commit_ring_tail(hdr, ring_cap, tail);
                    dir_meta[META_RING_TAIL] = static_cast<int64_t>(tail);

                    bool all_ok = true;
                    for (int32_t w = 0; w < pend_count; ++w) {
                        const bool ok = wait_cookie(hdr, comp, s_pend_cslot[w], s_pend_cookie[w], is_dev);
                        const int32_t a = s_pend_a[w];
                        const int32_t v = s_pend_vram[w];
                        const int32_t r = s_pend_ram[w];
                        if (ok) {
                            vram_owner[v] = a;
                            vram_slot[a] = v;
                            vram_last_use[v] = step;
                            vram_pin_step[v] = step;
                            if (r >= 0) {
                                if (s_pend_ram_write[w] != 0u) {
                                    ram_owner[r] = a;
                                    ram_slot[a] = r;
                                    ram_last_use[r] = step;
                                }
                                // Transfer retired: host slot is no longer in flight.
                                ram_pin_step[r] = 0;
                            }
                        } else {
                            all_ok = false;
                            vram_owner[v] = -1;
                            vram_pin_step[v] = 0;
                            if (vram_slot[a] == v) vram_slot[a] = -1;
                            if (r >= 0) {
                                if (s_pend_ram_write[w] != 0u) {
                                    ram_owner[r] = -1;
                                    if (ram_slot[a] == r) ram_slot[a] = -1;
                                }
                                ram_pin_step[r] = 0;
                            }
                        }
                    }
                    pend_count = 0;
                    cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
                    if (!all_ok) {
                        dir_meta[META_STICKY_ERROR] = 1;
                        __threadfence_system();
                        __trap();
                    }
                };

                for (int32_t m = 0; m < missing_count; ++m) {
                    const int32_t a = s_missing_list[m];

                    // Pick empty VRAM slot first, else unpinned LRU slot.
                    int32_t dst_vram = -1;
                    int64_t best_lru = INT64_MAX;
                    for (int32_t s = 0; s < static_cast<int32_t>(vram_cap); ++s) {
                        if (vram_pin_step[s] == step) continue;
                        if (vram_owner[s] < 0) {
                            dst_vram = s;
                            break;
                        }
                        if (vram_last_use[s] < best_lru) {
                            best_lru = vram_last_use[s];
                            dst_vram = s;
                        }
                    }
                    if (dst_vram < 0) {
                        flush_and_drain();
                        dir_meta[META_STICKY_ERROR] = 1;
                        __threadfence_system();
                        __trap();
                    }

                    // If we would exhaust ring space or completion slots, publish & drain
                    // pending commands first so we NEVER deadlock waiting on unpublished work.
                    if (pend_count > 0
                        && ((tail - cached_head) >= ring_cap
                            || static_cast<uint32_t>(pend_count) >= comp_slots)) {
                        flush_and_drain();
                    }
                    if (!ring_ensure_space(hdr, ring_cap, tail, cached_head, 1)) {
                        dir_meta[META_STICKY_ERROR] = 1;
                        __threadfence_system();
                        __trap();
                    }

                    // Acquire completion slot; if it belongs to an in-flight chunk command,
                    // flush_and_drain() above already retired it.
                    const uint32_t cslot = static_cast<uint32_t>(
                        static_cast<uint64_t>(dir_meta[META_NEXT_COMP_SLOT]) % static_cast<uint64_t>(comp_slots));
                    const uint64_t prev_exp = comp_expected[cslot];
                    if (prev_exp > 0) {
                        // Ensure any previously published command on this slot retired cleanly.
                        if (!wait_cookie(hdr, comp, cslot, prev_exp, is_dev)) {
                            dir_meta[META_STICKY_ERROR] = 1;
                            __threadfence_system();
                            __trap();
                        }
                    }

                    // Resolve host staging slot (with in-flight pinning so no two outstanding
                    // commands can alias the same host RAM slot).
                    TransferCommand cmd{};
                    int32_t chosen_ram = -1;
                    uint8_t ram_is_write = 0u;
                    const int32_t rslot = ram_slot[a];
                    if (ram_cap > 0 && rslot >= 0 && rslot < ram_cap && ram_owner[rslot] == a) {
                        cmd.opcode = OPCODE_HOST_TO_DEV;
                        cmd.host_offset = static_cast<uint64_t>(rslot) * static_cast<uint64_t>(slab_bytes);
                        ram_last_use[rslot] = step;
                        chosen_ram = rslot;
                        ram_is_write = 0u;
                        dir_meta[META_STAT_RAM_HITS] += 1;
                    } else {
                        cmd.opcode = OPCODE_DISK_TO_DEV;
                        if (ram_cap > 0) {
                            auto find_free_ram = [&]() -> int32_t {
                                int32_t best = -1;
                                int64_t best_ram_lru = INT64_MAX;
                                for (int32_t r = 0; r < static_cast<int32_t>(ram_cap); ++r) {
                                    if (ram_pin_step[r] == step) continue;
                                    if (ram_owner[r] < 0) return r;
                                    if (ram_last_use[r] < best_ram_lru) {
                                        best_ram_lru = ram_last_use[r];
                                        best = r;
                                    }
                                }
                                return best;
                            };
                            int32_t dst_ram = find_free_ram();
                            if (dst_ram < 0 && pend_count > 0) {
                                // Drain in-flight commands to unpin host RAM slots before reuse.
                                flush_and_drain();
                                dst_ram = find_free_ram();
                            }
                            if (dst_ram >= 0) {
                                const int32_t old_ram_owner = ram_owner[dst_ram];
                                if (old_ram_owner >= 0 && old_ram_owner < num_adapters) {
                                    ram_slot[old_ram_owner] = -1;
                                }
                                ram_owner[dst_ram] = -1;
                                ram_pin_step[dst_ram] = step;
                                chosen_ram = dst_ram;
                                ram_is_write = 1u;
                                cmd.host_offset = static_cast<uint64_t>(dst_ram) * static_cast<uint64_t>(slab_bytes);
                            } else {
                                cmd.host_offset = BOUNCE_HOST_OFFSET;
                            }
                        } else {
                            cmd.host_offset = BOUNCE_HOST_OFFSET;
                        }
                        dir_meta[META_STAT_DISK_LOADS] += 1;
                    }

                    // Fail closed if no strictly greater 63-bit cookie remains (never wrap to 0).
                    const uint64_t prev_cookie = static_cast<uint64_t>(dir_meta[META_NEXT_COOKIE]);
                    if (prev_cookie >= (~COMPLETION_ERROR_BIT)) {
                        flush_and_drain();
                        dir_meta[META_STICKY_ERROR] = 1;
                        __threadfence_system();
                        __trap();
                    }
                    // Advance completion slot & cookie only after all pre-checks succeed.
                    dir_meta[META_NEXT_COMP_SLOT] += 1;
                    const uint64_t cookie = prev_cookie + 1ULL;
                    dir_meta[META_NEXT_COOKIE] = static_cast<int64_t>(cookie);
                    comp_expected[cslot] = cookie;

                    // Evict old VRAM owner immediately and reserve slot (do NOT commit new owner yet).
                    const int32_t old_owner = vram_owner[dst_vram];
                    if (old_owner >= 0 && old_owner < num_adapters) {
                        vram_slot[old_owner] = -1;
                        dir_meta[META_STAT_EVICTIONS] += 1;
                    }
                    vram_owner[dst_vram] = -1;
                    vram_pin_step[dst_vram] = step;

                    cmd.priority = PRIO_DEMAND;
                    cmd.extent_id = static_cast<uint32_t>(a);
                    cmd.completion_slot = cslot;
                    cmd.device_offset = static_cast<uint64_t>(dst_vram) * static_cast<uint64_t>(slab_bytes);
                    cmd.nbytes = static_cast<uint64_t>(slab_bytes);
                    cmd.epoch = 0;
                    cmd.signal_value = cookie;
                    cmd._reserved = 0;

                    TransferCommand* ring = ring_ptr(hdr);
                    store_cmd_sys(ring + (tail & (ring_cap - 1)), cmd);
                    tail += 1;
                    dir_meta[META_STAT_MISSES] += 1;

                    s_pend_a[pend_count] = a;
                    s_pend_vram[pend_count] = dst_vram;
                    s_pend_ram[pend_count] = chosen_ram;
                    s_pend_ram_write[pend_count] = ram_is_write;
                    s_pend_cslot[pend_count] = cslot;
                    s_pend_cookie[pend_count] = cookie;
                    pend_count += 1;
                }

                flush_and_drain();
            }
        }
        s_step = step;
    }
    __syncthreads();

    const int32_t async_active = s_async_active;
    const int64_t vram_cap = s_vram_cap;
    const int64_t step = s_step;
    for (int t = tid; t < num_tokens; t += blockDim.x) {
        const int32_t a = token_adapter_ids[t];
        const float sc = token_scales[t];
        if (a < 1 || a > num_adapters || sc <= 0.0f) {
            out_token_slots[t] = -1;
        } else if (async_active == 0 || vram_cap <= 0) {
            out_token_slots[t] = -1;
        } else {
            const int32_t s = vram_slot[a - 1];
            out_token_slots[t] = (s >= 0 && s < vram_cap && vram_owner[s] == (a - 1) && vram_pin_step[s] == step)
                ? s
                : -1;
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
) {
    TORCH_CHECK(dir_meta.is_cuda(), "lora_init requires CUDA dir_meta");
    c10::cuda::CUDAGuard device_guard(dir_meta.device());
    const auto dev = dir_meta.device();
    TORCH_CHECK(control.is_cuda() && control.device() == dev && control.scalar_type() == torch::kUInt8
                && control.is_contiguous() && control.numel() >= static_cast<int64_t>(sizeof(ControlHeader)),
                "lora_init control must be contiguous CUDA uint8[>=sizeof(ControlHeader)] on the runtime device");
    TORCH_CHECK(dev_comp.is_cuda() && dev_comp.device() == dev && dev_comp.scalar_type() == torch::kInt64 && dev_comp.is_contiguous(),
                "lora_init dev_comp must be contiguous CUDA int64");
    TORCH_CHECK(dir_meta.scalar_type() == torch::kInt64 && dir_meta.is_contiguous() && dir_meta.numel() >= DIR_META_LEN,
                "lora_init dir_meta must be contiguous CUDA int64[>=16]");
    TORCH_CHECK(device_pool.is_cuda() && device_pool.device() == dev && device_pool.scalar_type() == torch::kUInt8 && device_pool.is_contiguous(),
                "lora_init device_pool must be contiguous CUDA uint8");
    TORCH_CHECK(num_adapters >= 1 && num_adapters <= MAX_ADAPTERS, "lora_init num_adapters out of range");
    TORCH_CHECK(slab_bytes > 0 && (slab_bytes & 4095LL) == 0, "lora_init slab_bytes must be positive 4KiB-aligned");
    TORCH_CHECK(configured_vram_slots >= 1 && max_ram_slots >= 0, "lora_init slot counts invalid");
    TORCH_CHECK(vram_slot.is_cuda() && vram_slot.device() == dev && vram_slot.scalar_type() == torch::kInt32
                && vram_slot.is_contiguous() && vram_slot.numel() >= num_adapters, "lora_init vram_slot invalid");
    TORCH_CHECK(vram_owner.is_cuda() && vram_owner.device() == dev && vram_owner.scalar_type() == torch::kInt32
                && vram_owner.is_contiguous() && vram_owner.numel() >= configured_vram_slots, "lora_init vram_owner invalid");
    TORCH_CHECK(vram_last_use.is_cuda() && vram_last_use.device() == dev && vram_last_use.scalar_type() == torch::kInt64
                && vram_last_use.is_contiguous() && vram_last_use.numel() >= configured_vram_slots, "lora_init vram_last_use invalid");
    TORCH_CHECK(vram_pin_step.is_cuda() && vram_pin_step.device() == dev && vram_pin_step.scalar_type() == torch::kInt64
                && vram_pin_step.is_contiguous() && vram_pin_step.numel() >= configured_vram_slots, "lora_init vram_pin_step invalid");
    TORCH_CHECK(ram_slot.is_cuda() && ram_slot.device() == dev && ram_slot.scalar_type() == torch::kInt32
                && ram_slot.is_contiguous() && ram_slot.numel() >= num_adapters, "lora_init ram_slot invalid");
    TORCH_CHECK(ram_owner.is_cuda() && ram_owner.device() == dev && ram_owner.scalar_type() == torch::kInt32
                && ram_owner.is_contiguous() && ram_owner.numel() >= max_ram_slots, "lora_init ram_owner invalid");
    TORCH_CHECK(ram_last_use.is_cuda() && ram_last_use.device() == dev && ram_last_use.scalar_type() == torch::kInt64
                && ram_last_use.is_contiguous() && ram_last_use.numel() >= max_ram_slots, "lora_init ram_last_use invalid");
    TORCH_CHECK(ram_pin_step.is_cuda() && ram_pin_step.device() == dev && ram_pin_step.scalar_type() == torch::kInt64
                && ram_pin_step.is_contiguous() && ram_pin_step.numel() >= max_ram_slots, "lora_init ram_pin_step invalid");
    TORCH_CHECK(comp_expected.is_cuda() && comp_expected.device() == dev && comp_expected.scalar_type() == torch::kInt64
                && comp_expected.is_contiguous() && comp_expected.numel() >= 4, "lora_init comp_expected invalid");
    TORCH_CHECK(status_out.is_cuda() && status_out.device() == dev && status_out.scalar_type() == torch::kInt32
                && status_out.is_contiguous() && status_out.numel() >= 1, "lora_init status_out invalid");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(device_pool.numel() >= configured_vram_slots * slab_bytes,
                "lora_init device_pool smaller than configured_vram_slots * slab_bytes");
    lora_init_kernel<<<1, 1, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        control.numel(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dev_comp.numel(),
        dir_meta.data_ptr<int64_t>(),
        reinterpret_cast<uint64_t>(device_pool.data_ptr<uint8_t>()),
        vram_slot.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(),
        vram_last_use.data_ptr<int64_t>(),
        vram_pin_step.data_ptr<int64_t>(),
        ram_slot.data_ptr<int32_t>(),
        ram_owner.data_ptr<int32_t>(),
        ram_last_use.data_ptr<int64_t>(),
        ram_pin_step.data_ptr<int64_t>(),
        reinterpret_cast<uint64_t*>(comp_expected.data_ptr<int64_t>()),
        comp_expected.numel(),
        status_out.data_ptr<int32_t>(),
        num_adapters,
        slab_bytes,
        configured_vram_slots,
        max_ram_slots
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
) {
    (void)device_pool;
    TORCH_CHECK(token_adapter_ids.is_cuda(), "lora_ensure_resident requires CUDA tensors");
    c10::cuda::CUDAGuard device_guard(token_adapter_ids.device());
    const auto dev = token_adapter_ids.device();
    TORCH_CHECK(token_adapter_ids.dim() == 1 && token_adapter_ids.scalar_type() == torch::kInt32
                && token_adapter_ids.is_contiguous(), "token_adapter_ids must be 1D contiguous CUDA int32");
    TORCH_CHECK(token_scales.is_cuda() && token_scales.device() == dev && token_scales.dim() == 1
                && token_scales.scalar_type() == torch::kFloat32 && token_scales.is_contiguous()
                && token_scales.numel() == token_adapter_ids.numel(),
                "token_scales must match token_adapter_ids shape as contiguous CUDA float32");
    TORCH_CHECK(out_token_slots.is_cuda() && out_token_slots.device() == dev && out_token_slots.dim() == 1
                && out_token_slots.scalar_type() == torch::kInt32 && out_token_slots.is_contiguous()
                && out_token_slots.numel() == token_adapter_ids.numel(),
                "out_token_slots must match token_adapter_ids shape as contiguous CUDA int32");
    TORCH_CHECK(num_adapters >= 1 && num_adapters <= MAX_ADAPTERS, "num_adapters out of range");
    TORCH_CHECK(slab_bytes > 0 && (slab_bytes & 4095LL) == 0, "slab_bytes must be positive 4KiB-aligned");
    if (resident_mode == 0) {
        TORCH_CHECK(control.is_cuda() && control.device() == dev && control.scalar_type() == torch::kUInt8
                    && control.is_contiguous() && control.numel() >= static_cast<int64_t>(sizeof(ControlHeader)),
                    "control must be contiguous CUDA uint8[>=sizeof(ControlHeader)] on the runtime device");
        TORCH_CHECK(dev_comp.is_cuda() && dev_comp.device() == dev && dev_comp.scalar_type() == torch::kInt64
                    && dev_comp.is_contiguous(), "dev_comp invalid");
        TORCH_CHECK(dir_meta.is_cuda() && dir_meta.device() == dev && dir_meta.scalar_type() == torch::kInt64
                    && dir_meta.is_contiguous() && dir_meta.numel() >= DIR_META_LEN, "dir_meta invalid");
        TORCH_CHECK(vram_slot.is_cuda() && vram_slot.device() == dev && vram_slot.scalar_type() == torch::kInt32
                    && vram_slot.is_contiguous() && vram_slot.numel() >= num_adapters, "vram_slot invalid");
        TORCH_CHECK(vram_owner.is_cuda() && vram_owner.device() == dev && vram_owner.scalar_type() == torch::kInt32
                    && vram_owner.is_contiguous() && vram_owner.numel() >= 1, "vram_owner invalid");
        TORCH_CHECK(vram_last_use.is_cuda() && vram_last_use.device() == dev && vram_last_use.scalar_type() == torch::kInt64
                    && vram_last_use.is_contiguous() && vram_last_use.numel() == vram_owner.numel(), "vram_last_use invalid");
        TORCH_CHECK(vram_pin_step.is_cuda() && vram_pin_step.device() == dev && vram_pin_step.scalar_type() == torch::kInt64
                    && vram_pin_step.is_contiguous() && vram_pin_step.numel() == vram_owner.numel(), "vram_pin_step invalid");
        TORCH_CHECK(ram_slot.is_cuda() && ram_slot.device() == dev && ram_slot.scalar_type() == torch::kInt32
                    && ram_slot.is_contiguous() && ram_slot.numel() >= num_adapters, "ram_slot invalid");
        TORCH_CHECK(ram_owner.is_cuda() && ram_owner.device() == dev && ram_owner.scalar_type() == torch::kInt32
                    && ram_owner.is_contiguous(), "ram_owner invalid");
        TORCH_CHECK(ram_last_use.is_cuda() && ram_last_use.device() == dev && ram_last_use.scalar_type() == torch::kInt64
                    && ram_last_use.is_contiguous() && ram_last_use.numel() == ram_owner.numel(), "ram_last_use invalid");
        TORCH_CHECK(ram_pin_step.is_cuda() && ram_pin_step.device() == dev && ram_pin_step.scalar_type() == torch::kInt64
                    && ram_pin_step.is_contiguous() && ram_pin_step.numel() == ram_owner.numel(), "ram_pin_step invalid");
        TORCH_CHECK(comp_expected.is_cuda() && comp_expected.device() == dev && comp_expected.scalar_type() == torch::kInt64
                    && comp_expected.is_contiguous() && comp_expected.numel() >= 4, "comp_expected invalid");
    }

    const int32_t num_tokens = static_cast<int32_t>(token_adapter_ids.numel());
    if (num_tokens <= 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    lora_ensure_resident_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(),
        vram_last_use.data_ptr<int64_t>(),
        vram_pin_step.data_ptr<int64_t>(),
        ram_slot.data_ptr<int32_t>(),
        ram_owner.data_ptr<int32_t>(),
        ram_last_use.data_ptr<int64_t>(),
        ram_pin_step.data_ptr<int64_t>(),
        reinterpret_cast<uint64_t*>(comp_expected.data_ptr<int64_t>()),
        token_adapter_ids.data_ptr<int32_t>(),
        token_scales.data_ptr<float>(),
        out_token_slots.data_ptr<int32_t>(),
        num_tokens,
        static_cast<int32_t>(num_adapters),
        slab_bytes,
        static_cast<int32_t>(resident_mode)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace flare_lora
