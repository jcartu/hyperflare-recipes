// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Heterogeneous per-token batched multi-LoRA shrink and expand-add CUDA kernels.
// Reads A[pad_rank, in_features] and B_t[pad_rank, out_features] directly from
// DEVICE_POOL (or resident GPU slab) using per-token slot_ids with zero host sync.

#include "lora_common.cuh"

namespace flare_lora {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ void lora_shrink_kernel(
    const __nv_bfloat16* __restrict__ x,
    int64_t x_row_stride,
    const uint8_t* __restrict__ device_pool_fallback,
    const int64_t* __restrict__ dir_meta,
    const int32_t* __restrict__ token_slots,
    const float* __restrict__ token_scales,
    float* __restrict__ mid,
    int64_t mid_row_stride,
    int64_t off_a,
    int64_t slab_bytes,
    int32_t pad_rank,
    int32_t in_features
) {
    const int t = blockIdx.x;
    const int32_t slot = token_slots[t];
    const float scale = token_scales[t];
    const int64_t vram_cap = dir_meta[META_VRAM_SLOTS];
    if (slot < 0 || static_cast<int64_t>(slot) >= vram_cap || scale == 0.0f) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y * 4 + warp_id;
    if (r >= pad_rank) return;

    const int64_t meta_base = dir_meta[META_POOL_BASE];
    const uint8_t* pool_base = (meta_base != 0)
        ? reinterpret_cast<const uint8_t*>(static_cast<uint64_t>(meta_base))
        : device_pool_fallback;

    const __nv_bfloat16* x_row = x + static_cast<size_t>(t) * static_cast<size_t>(x_row_stride);
    const __nv_bfloat16* a_row =
        reinterpret_cast<const __nv_bfloat16*>(
            pool_base + static_cast<size_t>(slot) * static_cast<size_t>(slab_bytes) + static_cast<size_t>(off_a))
        + static_cast<size_t>(r) * static_cast<size_t>(in_features);

    float acc = 0.0f;
    if ((in_features & 7) == 0
        && (reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u
        && (reinterpret_cast<uintptr_t>(a_row) & 15u) == 0u) {
        const int vec_len = in_features >> 3;
        const auto* xv = reinterpret_cast<const uint4*>(x_row);
        const auto* av = reinterpret_cast<const uint4*>(a_row);
        for (int i = lane; i < vec_len; i += 32) {
            const uint4 xq = xv[i];
            const uint4 aq = av[i];
            const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xq);
            const auto* ap = reinterpret_cast<const __nv_bfloat162*>(&aq);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 xf = __bfloat1622float2(xp[k]);
                const float2 af = __bfloat1622float2(ap[k]);
                acc = fmaf(xf.x, af.x, acc);
                acc = fmaf(xf.y, af.y, acc);
            }
        }
    } else {
        for (int i = lane; i < in_features; i += 32) {
            acc = fmaf(__bfloat162float(x_row[i]), __bfloat162float(a_row[i]), acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        mid[static_cast<size_t>(t) * static_cast<size_t>(mid_row_stride) + static_cast<size_t>(r)] = acc * scale;
    }
}

__global__ void lora_expand_add_vec8_kernel(
    const float* __restrict__ mid,
    int64_t mid_row_stride,
    __nv_bfloat16* __restrict__ y,
    int64_t y_row_stride,
    const uint8_t* __restrict__ device_pool_fallback,
    const int64_t* __restrict__ dir_meta,
    const int32_t* __restrict__ token_slots,
    const float* __restrict__ token_scales,
    int64_t off_b,
    int64_t slab_bytes,
    int32_t pad_rank,
    int32_t out_features,
    int32_t out_col_offset
) {
    const int t = blockIdx.x;
    const int32_t slot = token_slots[t];
    const float scale = token_scales[t];
    const int64_t vram_cap = dir_meta[META_VRAM_SLOTS];
    if (slot < 0 || static_cast<int64_t>(slot) >= vram_cap || scale == 0.0f) return;

    extern __shared__ float s_mid[];
    const float* mid_row = mid + static_cast<size_t>(t) * static_cast<size_t>(mid_row_stride);
    for (int r = threadIdx.x; r < pad_rank; r += blockDim.x) {
        s_mid[r] = mid_row[r];
    }
    __syncthreads();

    const int vec_cols = out_features >> 3;
    const int j8 = blockIdx.y * blockDim.x + threadIdx.x;
    if (j8 >= vec_cols) return;
    const int j = j8 << 3;

    const int64_t meta_base = dir_meta[META_POOL_BASE];
    const uint8_t* pool_base = (meta_base != 0)
        ? reinterpret_cast<const uint8_t*>(static_cast<uint64_t>(meta_base))
        : device_pool_fallback;

    const __nv_bfloat16* b_base = reinterpret_cast<const __nv_bfloat16*>(
        pool_base + static_cast<size_t>(slot) * static_cast<size_t>(slab_bytes) + static_cast<size_t>(off_b));

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if ((reinterpret_cast<uintptr_t>(b_base) & 15u) == 0u) {
        const auto* bv = reinterpret_cast<const uint4*>(b_base);
        for (int r = 0; r < pad_rank; ++r) {
            const float m = s_mid[r];
            const uint4 bq = bv[static_cast<size_t>(r) * static_cast<size_t>(vec_cols) + static_cast<size_t>(j8)];
            const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&bq);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 bf = __bfloat1622float2(bp[k]);
                acc[2 * k]     = fmaf(m, bf.x, acc[2 * k]);
                acc[2 * k + 1] = fmaf(m, bf.y, acc[2 * k + 1]);
            }
        }
    } else {
        for (int r = 0; r < pad_rank; ++r) {
            const float m = s_mid[r];
            const __nv_bfloat16* b_row = b_base + static_cast<size_t>(r) * static_cast<size_t>(out_features) + j;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = fmaf(m, __bfloat162float(b_row[k]), acc[k]);
            }
        }
    }

    __nv_bfloat16* y_ptr = y + static_cast<size_t>(t) * static_cast<size_t>(y_row_stride)
        + static_cast<size_t>(out_col_offset + j);
    if ((reinterpret_cast<uintptr_t>(y_ptr) & 15u) == 0u) {
        auto* yv = reinterpret_cast<uint4*>(y_ptr);
        uint4 yq = *yv;
        auto* yp = reinterpret_cast<__nv_bfloat162*>(&yq);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 yf = __bfloat1622float2(yp[k]);
            yp[k] = __floats2bfloat162_rn(yf.x + acc[2 * k], yf.y + acc[2 * k + 1]);
        }
        *yv = yq;
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            y_ptr[k] = __float2bfloat16(__bfloat162float(y_ptr[k]) + acc[k]);
        }
    }
}

__global__ void lora_expand_add_kernel(
    const float* __restrict__ mid,
    int64_t mid_row_stride,
    __nv_bfloat16* __restrict__ y,
    int64_t y_row_stride,
    const uint8_t* __restrict__ device_pool_fallback,
    const int64_t* __restrict__ dir_meta,
    const int32_t* __restrict__ token_slots,
    const float* __restrict__ token_scales,
    int64_t off_b,
    int64_t slab_bytes,
    int32_t pad_rank,
    int32_t out_features,
    int32_t out_col_offset
) {
    const int t = blockIdx.x;
    const int32_t slot = token_slots[t];
    const float scale = token_scales[t];
    const int64_t vram_cap = dir_meta[META_VRAM_SLOTS];
    if (slot < 0 || static_cast<int64_t>(slot) >= vram_cap || scale == 0.0f) return;

    extern __shared__ float s_mid[];
    const float* mid_row = mid + static_cast<size_t>(t) * static_cast<size_t>(mid_row_stride);
    for (int r = threadIdx.x; r < pad_rank; r += blockDim.x) {
        s_mid[r] = mid_row[r];
    }
    __syncthreads();

    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= out_features) return;

    const int64_t meta_base = dir_meta[META_POOL_BASE];
    const uint8_t* pool_base = (meta_base != 0)
        ? reinterpret_cast<const uint8_t*>(static_cast<uint64_t>(meta_base))
        : device_pool_fallback;

    const __nv_bfloat16* b_base = reinterpret_cast<const __nv_bfloat16*>(
        pool_base + static_cast<size_t>(slot) * static_cast<size_t>(slab_bytes) + static_cast<size_t>(off_b));

    float acc = 0.0f;
    for (int r = 0; r < pad_rank; ++r) {
        const float b_val = __bfloat162float(
            b_base[static_cast<size_t>(r) * static_cast<size_t>(out_features) + static_cast<size_t>(j)]);
        acc = fmaf(s_mid[r], b_val, acc);
    }

    __nv_bfloat16* y_ptr = y + static_cast<size_t>(t) * static_cast<size_t>(y_row_stride)
        + static_cast<size_t>(out_col_offset + j);
    *y_ptr = __float2bfloat16(__bfloat162float(*y_ptr) + acc);
}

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
) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "lora_apply_add requires CUDA tensors");
    c10::cuda::CUDAGuard device_guard(x.device());
    const auto dev = x.device();
    TORCH_CHECK(y.device() == dev && mid_scratch.is_cuda() && mid_scratch.device() == dev
                && device_pool.is_cuda() && device_pool.device() == dev
                && dir_meta.is_cuda() && dir_meta.device() == dev
                && token_slots.is_cuda() && token_slots.device() == dev
                && token_scales.is_cuda() && token_scales.device() == dev,
                "lora_apply_add requires all tensors on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && y.scalar_type() == torch::kBFloat16,
                "lora_apply_add requires BF16 x and y");
    TORCH_CHECK(x.dim() == 2 && y.dim() == 2, "lora_apply_add requires 2D x and y");
    TORCH_CHECK(x.stride(1) == 1 && y.stride(1) == 1, "lora_apply_add requires inner-contiguous x and y");
    TORCH_CHECK(x.size(0) == y.size(0), "lora_apply_add token count mismatch");
    TORCH_CHECK(in_features > 0 && out_features > 0, "lora_apply_add feature dimensions must be positive");
    TORCH_CHECK(x.size(1) == in_features, "lora_apply_add x.size(1) != in_features");
    TORCH_CHECK(out_col_offset >= 0 && out_col_offset + out_features <= y.size(1),
                "lora_apply_add output column slice out of bounds");
    TORCH_CHECK(pad_rank > 0 && pad_rank <= MAX_PAD_RANK,
                "lora_apply_add pad_rank must be in [1, 2048]");
    TORCH_CHECK(slab_bytes > 0, "lora_apply_add slab_bytes must be positive");
    const int64_t a_bytes = pad_rank * in_features * 2;
    const int64_t b_bytes = pad_rank * out_features * 2;
    TORCH_CHECK(off_a >= 0 && off_a + a_bytes <= slab_bytes,
                "lora_apply_add off_a exceeds slab_bytes");
    TORCH_CHECK(off_b >= 0 && off_b + b_bytes <= slab_bytes,
                "lora_apply_add off_b exceeds slab_bytes");
    TORCH_CHECK(mid_scratch.dim() == 2 && mid_scratch.scalar_type() == torch::kFloat32
                && mid_scratch.is_contiguous()
                && mid_scratch.size(0) >= x.size(0) && mid_scratch.size(1) >= pad_rank,
                "lora_apply_add mid_scratch must be contiguous FP32 [>=tokens, >=pad_rank]");
    TORCH_CHECK(device_pool.scalar_type() == torch::kUInt8 && device_pool.is_contiguous(),
                "lora_apply_add device_pool must be contiguous uint8");
    TORCH_CHECK(dir_meta.scalar_type() == torch::kInt64 && dir_meta.is_contiguous()
                && dir_meta.numel() >= DIR_META_LEN,
                "lora_apply_add dir_meta must be contiguous int64[>=16]");
    TORCH_CHECK(token_slots.dim() == 1 && token_slots.scalar_type() == torch::kInt32
                && token_slots.is_contiguous() && token_slots.numel() == x.size(0),
                "lora_apply_add token_slots must be contiguous int32[tokens]");
    TORCH_CHECK(token_scales.dim() == 1 && token_scales.scalar_type() == torch::kFloat32
                && token_scales.is_contiguous() && token_scales.numel() == x.size(0),
                "lora_apply_add token_scales must be contiguous float32[tokens]");

    const int32_t num_tokens = static_cast<int32_t>(x.size(0));
    if (num_tokens <= 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t mid_row_stride = mid_scratch.stride(0);
    const dim3 shrink_grid(num_tokens, static_cast<unsigned int>((pad_rank + 3) / 4));
    lora_shrink_kernel<<<shrink_grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        x.stride(0),
        device_pool.data_ptr<uint8_t>(),
        dir_meta.data_ptr<int64_t>(),
        token_slots.data_ptr<int32_t>(),
        token_scales.data_ptr<float>(),
        mid_scratch.data_ptr<float>(),
        mid_row_stride,
        off_a,
        slab_bytes,
        static_cast<int32_t>(pad_rank),
        static_cast<int32_t>(in_features)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const size_t smem_bytes = static_cast<size_t>(pad_rank) * sizeof(float);
    if ((out_features & 7) == 0) {
        const int64_t vec_cols = out_features >> 3;
        const dim3 expand_grid(num_tokens, static_cast<unsigned int>((vec_cols + 127) / 128));
        lora_expand_add_vec8_kernel<<<expand_grid, 128, smem_bytes, stream>>>(
            mid_scratch.data_ptr<float>(),
            mid_row_stride,
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            y.stride(0),
            device_pool.data_ptr<uint8_t>(),
            dir_meta.data_ptr<int64_t>(),
            token_slots.data_ptr<int32_t>(),
            token_scales.data_ptr<float>(),
            off_b,
            slab_bytes,
            static_cast<int32_t>(pad_rank),
            static_cast<int32_t>(out_features),
            static_cast<int32_t>(out_col_offset)
        );
    } else {
        const dim3 expand_grid(num_tokens, static_cast<unsigned int>((out_features + 127) / 128));
        lora_expand_add_kernel<<<expand_grid, 128, smem_bytes, stream>>>(
            mid_scratch.data_ptr<float>(),
            mid_row_stride,
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            y.stride(0),
            device_pool.data_ptr<uint8_t>(),
            dir_meta.data_ptr<int64_t>(),
            token_slots.data_ptr<int32_t>(),
            token_scales.data_ptr<float>(),
            off_b,
            slab_bytes,
            static_cast<int32_t>(pad_rank),
            static_cast<int32_t>(out_features),
            static_cast<int32_t>(out_col_offset)
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace flare_lora
