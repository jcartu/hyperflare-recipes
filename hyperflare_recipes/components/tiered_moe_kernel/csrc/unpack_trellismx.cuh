// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Canonical multi-atom TrellisMX P8 GDDR7 de-interleaver.
// Transforms C contiguous per-shard TrellisMX atoms:
//   [g_0, u_0, d_0 | g_1, u_1, d_1 | ... | g_{C-1}, u_{C-1}, d_{C-1}]
// into canonical P8 direct-pool layout:
//   [G_interleaved | U_interleaved | D_concat]
// where G and U interleave N_tiles_atom * tile_bytes rows across C atoms for each
// of K_tiles = hidden_size / 16 rows, and D concatenates d_0 .. d_{C-1}.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace tiered_moe {

__device__ __forceinline__ void unpack_canonical_trellismx_slot_range(
    const uint8_t* __restrict__ raw_slot_ptr,
    uint8_t* __restrict__ dst_slot_ptr,
    int64_t start,
    int64_t stride,
    int32_t atoms_per_expert,
    int32_t hidden_size,
    int64_t nbytes
) {
    if (atoms_per_expert <= 1 || hidden_size <= 0 || nbytes <= 0) return;

    const int64_t C = static_cast<int64_t>(atoms_per_expert);
    const int64_t half_local_bytes = nbytes / 3;
    const int64_t atom_bytes = nbytes / C;
    const int64_t half_atom_bytes = atom_bytes / 3;
    const int64_t k_tiles = static_cast<int64_t>(hidden_size >> 4);
    if (k_tiles <= 0 || half_atom_bytes <= 0) return;
    const int64_t row_bytes_atom = half_atom_bytes / k_tiles;
    if (row_bytes_atom <= 0) return;

    const bool aligned16 =
        ((row_bytes_atom & 15LL) == 0LL)
        && ((half_atom_bytes & 15LL) == 0LL)
        && ((reinterpret_cast<uintptr_t>(raw_slot_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dst_slot_ptr) & 15u) == 0u);

    if (aligned16) {
        const int64_t row_u4 = row_bytes_atom >> 4;
        const int64_t half_atom_u4 = half_atom_bytes >> 4;
        const int64_t atom_u4 = atom_bytes >> 4;
        const int64_t half_local_u4 = half_local_bytes >> 4;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(raw_slot_ptr);
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_slot_ptr);

        if (half_local_u4 <= 0x7FFFFFFFLL && C <= 0x7FFFFFFFLL) {
            const uint32_t row_u4_32 = static_cast<uint32_t>(row_u4);
            const uint32_t half_atom_u4_32 = static_cast<uint32_t>(half_atom_u4);
            const uint32_t atom_u4_32 = static_cast<uint32_t>(atom_u4);
            const uint32_t half_local_u4_32 = static_cast<uint32_t>(half_local_u4);
            const uint32_t c_32 = static_cast<uint32_t>(C);
            const uint32_t stride_32 = static_cast<uint32_t>(stride);
            // Interleave Gate and Up across C atoms for each K-tile row using fast 32-bit div/mul.
            for (uint32_t idx = static_cast<uint32_t>(start); idx < half_local_u4_32; idx += stride_32) {
                const uint32_t chunk = idx / row_u4_32;
                const uint32_t in_row = idx - chunk * row_u4_32;
                const uint32_t k = chunk / c_32;
                const uint32_t j = chunk - k * c_32;
                const uint32_t src_base = j * atom_u4_32 + k * row_u4_32 + in_row;
                dst_u4[idx] = __ldg(src_u4 + src_base);
                dst_u4[half_local_u4_32 + idx] = __ldg(src_u4 + src_base + half_atom_u4_32);
            }
            // Concatenate Down atoms d_0 .. d_{C-1}.
            const uint32_t d_dst_base = 2u * half_local_u4_32;
            const uint32_t d_src_off = 2u * half_atom_u4_32;
            for (uint32_t idx = static_cast<uint32_t>(start); idx < half_local_u4_32; idx += stride_32) {
                const uint32_t j = idx / half_atom_u4_32;
                const uint32_t off = idx - j * half_atom_u4_32;
                dst_u4[d_dst_base + idx] = __ldg(src_u4 + j * atom_u4_32 + d_src_off + off);
            }
        } else {
            // Interleave Gate and Up across C atoms for each K-tile row.
            for (int64_t idx = start; idx < half_local_u4; idx += stride) {
                const int64_t chunk = idx / row_u4;
                const int64_t in_row = idx - chunk * row_u4;
                const int64_t k = chunk / C;
                const int64_t j = chunk - k * C;
                const int64_t src_base = j * atom_u4 + k * row_u4 + in_row;
                dst_u4[idx] = __ldg(src_u4 + src_base);
                dst_u4[half_local_u4 + idx] = __ldg(src_u4 + src_base + half_atom_u4);
            }

            // Concatenate Down atoms d_0 .. d_{C-1}.
            const int64_t d_dst_base = 2 * half_local_u4;
            for (int64_t idx = start; idx < half_local_u4; idx += stride) {
                const int64_t j = idx / half_atom_u4;
                const int64_t off = idx - j * half_atom_u4;
                dst_u4[d_dst_base + idx] = __ldg(src_u4 + j * atom_u4 + 2 * half_atom_u4 + off);
            }
        }
    } else {
        const int64_t row_u32 = row_bytes_atom >> 2;
        const int64_t half_atom_u32 = half_atom_bytes >> 2;
        const int64_t atom_u32 = atom_bytes >> 2;
        const int64_t half_local_u32 = half_local_bytes >> 2;
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(raw_slot_ptr);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_slot_ptr);

        for (int64_t idx = start; idx < half_local_u32; idx += stride) {
            const int64_t chunk = idx / row_u32;
            const int64_t in_row = idx - chunk * row_u32;
            const int64_t k = chunk / C;
            const int64_t j = chunk - k * C;
            const int64_t src_base = j * atom_u32 + k * row_u32 + in_row;
            dst_u32[idx] = __ldg(src_u32 + src_base);
            dst_u32[half_local_u32 + idx] = __ldg(src_u32 + src_base + half_atom_u32);
        }

        const int64_t d_dst_base = 2 * half_local_u32;
        for (int64_t idx = start; idx < half_local_u32; idx += stride) {
            const int64_t j = idx / half_atom_u32;
            const int64_t off = idx - j * half_atom_u32;
            dst_u32[d_dst_base + idx] = __ldg(src_u32 + j * atom_u32 + 2 * half_atom_u32 + off);
        }
    }
}

__device__ __forceinline__ void copy_trellismx_slot_range(
    uint8_t* __restrict__ dst_ptr,
    const uint8_t* __restrict__ src_ptr,
    int64_t nbytes,
    int64_t start,
    int64_t stride
) {
    if (nbytes <= 0) return;
    const bool aligned16 =
        ((nbytes & 15LL) == 0LL)
        && ((reinterpret_cast<uintptr_t>(dst_ptr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(src_ptr) & 15u) == 0u);
    if (aligned16) {
        const int64_t v4 = nbytes >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(dst_ptr);
        const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
        for (int64_t i = start; i < v4; i += stride) {
            d4[i] = __ldg(s4 + i);
        }
    } else if (((reinterpret_cast<uintptr_t>(dst_ptr) & 3u) == 0u)
               && ((reinterpret_cast<uintptr_t>(src_ptr) & 3u) == 0u)) {
        const int64_t v1 = nbytes >> 2;
        uint32_t* d1 = reinterpret_cast<uint32_t*>(dst_ptr);
        const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_ptr);
        for (int64_t i = start; i < v1; i += stride) {
            d1[i] = __ldg(s1 + i);
        }
        const int64_t tail_base = v1 << 2;
        for (int64_t b = tail_base + start; b < nbytes; b += stride) {
            dst_ptr[b] = src_ptr[b];
        }
    } else {
        for (int64_t b = start; b < nbytes; b += stride) {
            dst_ptr[b] = src_ptr[b];
        }
    }
}

}  // namespace tiered_moe
