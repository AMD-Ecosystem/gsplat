/*
 * SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "Config.h"

#if GSPLAT_BUILD_3DGS

#    include <ATen/Dispatch.h>
#    include <ATen/core/Tensor.h>
#    include "ATenAtomic.cuh"
#    include <c10/cuda/CUDAStream.h>
#    include <cooperative_groups.h>

#    include "Common.h"
#    include "Rasterization.h"
#    include "RasterizeToPixels3DGSDevice.cuh"
#    include "Utils.cuh"
#    include "Dispatch.h"

namespace gsplat
{
using SupportedChannels = dispatch::IntParam<GSPLAT_NUM_CHANNELS>;

namespace cg = cooperative_groups;

// The wave64 kernel below relies on one 64-thread block being exactly one
// wavefront and on the CDNA cross-row DPP modes (row_bcast15/31), neither of
// which holds on wave32 hardware (gfx1250 / MI455X). There, 64-thread tiles use
// the generic kernel: two wave32 waves per block.
#    if USE_ROCM && GSPLAT_WARP_SIZE == 64
#        define GSPLAT_ROCM_BS64_BWD 1
#    else
#        define GSPLAT_ROCM_BS64_BWD 0
#    endif

#    if GSPLAT_ROCM_BS64_BWD
// ---------------------------------------------------------------------------
// MI300-class (wave64, gfx9) optimized backward for 64-thread tiles
// (tile_size == 8). One block is exactly one wavefront, so:
//   * the per-gaussian data (id / xy+opacity / conic) is held in registers and
//     broadcast to the wave with __shfl instead of staging it in shared memory
//     (only the per-channel colors still use LDS),
//   * the per-gaussian gradient reductions use DPP row/bcast ops
//     (v_mov_b32_dpp), which fold into the consuming add and need no LDS,
//   * the CDIM-wide v_colors reduction leaves element e in lane e % 64, so the
//     final atomics are wave-coalesced instead of serialized on one lane.
// ---------------------------------------------------------------------------
template<int CTRL>
__device__ __forceinline__ float dpp_mov(float v)
{
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xf, 0xf, true));
}

template<int CTRL>
__device__ __forceinline__ int32_t dpp_mov(int32_t v)
{
    return __builtin_amdgcn_mov_dpp(v, CTRL, 0xf, 0xf, true);
}

// DPP controls: ROW_SHR(n) = 0x110 + n, ROW_BCAST15 = 0x142, ROW_BCAST31 = 0x143.
// After the last step lane 63 holds the reduction of the whole wave.
__device__ __forceinline__ float dpp_wave64_sum(float val)
{
    float tmp = val + dpp_mov<0x118>(val);
    tmp       = tmp + dpp_mov<0x114>(tmp);
    tmp       = tmp + dpp_mov<0x112>(tmp);
    tmp       = tmp + dpp_mov<0x111>(tmp);
    tmp       = tmp + dpp_mov<0x142>(tmp);
    tmp       = tmp + dpp_mov<0x143>(tmp);
    return tmp;
}

__device__ __forceinline__ int32_t dpp_wave64_max(int32_t val)
{
    int32_t tmp = max(val, dpp_mov<0x118>(val));
    tmp         = max(tmp, dpp_mov<0x114>(tmp));
    tmp         = max(tmp, dpp_mov<0x112>(tmp));
    tmp         = max(tmp, dpp_mov<0x111>(tmp));
    tmp         = max(tmp, dpp_mov<0x142>(tmp));
    tmp         = max(tmp, dpp_mov<0x143>(tmp));
    return __shfl(tmp, 63);
}

// Wave sum, result broadcast to every lane.
__device__ __forceinline__ void dpp_sum_all(float &val)
{
    val = __shfl(dpp_wave64_sum(val), 63);
}

__device__ __forceinline__ void dpp_sum_all(vec2 &val)
{
    dpp_sum_all(val.x);
    dpp_sum_all(val.y);
}

__device__ __forceinline__ void dpp_sum_all(vec3 &val)
{
    dpp_sum_all(val.x);
    dpp_sum_all(val.y);
    dpp_sum_all(val.z);
}

// Wave sum of each of the `numel` elements of `val`; the reduced element e ends
// up in val[e / 64] of lane (e % 64), ready for a wave-coalesced store.
template<uint32_t numel>
__device__ __forceinline__ void dpp_sum_spread(float (&val)[numel], const uint32_t lane)
{
#        pragma unroll
    for(uint32_t e = 0; e < numel; ++e)
    {
        const float sum = __shfl(dpp_wave64_sum(val[e]), 63);
        if(lane == e % 64)
        {
            val[e / 64] = sum;
        }
    }
}

template<uint32_t CDIM, typename scalar_t>
__launch_bounds__(64) __global__ void rasterize_bs64_to_pixels_3dgs_bwd_kernel(
    const uint32_t I,
    const uint32_t N,
    const int64_t n_isects,
    const bool packed,
    // fwd inputs
    const vec2 *__restrict__ means2d,         // [..., N, 2] or [nnz, 2]
    const vec3 *__restrict__ conics,          // [..., N, 3] or [nnz, 3]
    const scalar_t *__restrict__ colors,      // [..., N, CDIM] or [nnz, CDIM]
    const scalar_t *__restrict__ opacities,   // [..., N] or [nnz]
    const scalar_t *__restrict__ backgrounds, // [..., CDIM] or [nnz, CDIM]
    const bool *__restrict__ masks,           // [..., tile_height, tile_width]
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const uint32_t block_offset,
    const int64_t *__restrict__ tile_offsets, // [..., tile_height, tile_width]
    const int32_t *__restrict__ flatten_ids,  // [n_isects]
    // fwd outputs
    const scalar_t *__restrict__ render_alphas, // [..., image_height, image_width, 1]
    const int32_t *__restrict__ last_ids,       // [..., image_height, image_width]
    // grad outputs
    const scalar_t *__restrict__ v_render_colors, // [..., image_height,
                                                  // image_width, CDIM]
    const scalar_t *__restrict__ v_render_alphas, // [..., image_height, image_width, 1]
    // grad inputs
    vec2 *__restrict__ v_means2d_abs,   // [..., N, 2] or [nnz, 2]
    vec2 *__restrict__ v_means2d,       // [..., N, 2] or [nnz, 2]
    vec3 *__restrict__ v_conics,        // [..., N, 3] or [nnz, 3]
    scalar_t *__restrict__ v_colors,    // [..., N, CDIM] or [nnz, CDIM]
    scalar_t *__restrict__ v_opacities, // [..., N] or [nnz]
    const uint32_t max_batch_size
)
{
    auto block              = cg::this_thread_block();
    auto linear_block_index = block.group_index().x + block_offset;
    dim3 block_index(
        linear_block_index / (tile_width * tile_height),
        (linear_block_index / tile_width) % tile_height,
        linear_block_index % tile_width
    );

    uint32_t image_id = block_index.x;
    uint32_t tile_id  = block_index.y * tile_width + block_index.z;
    uint32_t i        = block_index.y * tile_size + block.thread_index().y;
    uint32_t j        = block_index.z * tile_size + block.thread_index().x;

    tile_offsets    += image_id * tile_height * tile_width;
    render_alphas   += image_id * image_height * image_width;
    last_ids        += image_id * image_height * image_width;
    v_render_colors += image_id * image_height * image_width * CDIM;
    v_render_alphas += image_id * image_height * image_width;
    if(backgrounds != nullptr)
    {
        backgrounds += image_id * CDIM;
    }
    if(masks != nullptr)
    {
        masks += image_id * tile_height * tile_width;
    }

    // when the mask is provided, do nothing and return if
    // this tile is labeled as False
    if(masks != nullptr && !masks[tile_id])
    {
        return;
    }

    const float px       = (float)j + 0.5f;
    const float py       = (float)i + 0.5f;
    // clamp this value to the last pixel
    const int32_t pix_id = min(i * image_width + j, image_width * image_height - 1);

    // keep not rasterizing threads around for reading data
    bool inside = (i < image_height && j < image_width);

    const int64_t range_start = tile_offsets[tile_id];
    const int64_t range_end
        = (image_id == I - 1) && (tile_id == tile_width * tile_height - 1) ? n_isects : tile_offsets[tile_id + 1];
    const int64_t num_intersections = range_end - range_start;
    const int64_t num_batches       = (num_intersections + max_batch_size - 1) / max_batch_size;

    // Only the per-channel colors live in shared memory: [max_batch_size * CDIM]
    extern __shared__ int s[];
    float *rgbs_batch = (float *)s;

    // this is the T AFTER the last gaussian in this pixel
    float T_final           = 1.0f - render_alphas[pix_id];
    float T                 = T_final;
    // the contribution from gaussians behind the current one
    float buffer[CDIM]      = {0.f};
    // index of last gaussian to contribute to this pixel
    const int32_t bin_final = inside ? last_ids[pix_id] : 0;

    // df/d_out for this pixel
    float v_render_c[CDIM];
#        pragma unroll
    for(uint32_t k = 0; k < CDIM; ++k)
    {
        v_render_c[k] = v_render_colors[pix_id * CDIM + k];
    }
    const float v_render_a = v_render_alphas[pix_id];

    // each thread loads one gaussian at a time before rasterizing
    const uint32_t tr              = block.thread_rank();
    cg::thread_block_tile<64> warp = cg::tiled_partition<64>(block);

    const int32_t warp_bin_final = dpp_wave64_max(bin_final);

    // this thread's gaussian of the current batch (broadcast to the wave via __shfl)
    int32_t g_reg = 0;
    vec3 xy_opacity_reg;
    vec3 conic_reg;
    for(int64_t b = 0; b < num_batches; ++b)
    {
        // resync all threads before writing next batch of shared mem
        block.sync();

        // each thread fetch 1 gaussian from back to front
        // 0 index will be furthest back in batch
        // batch_end_offset is relative to this tile's first intersection.
        const int64_t batch_end_offset = num_intersections - 1 - (int64_t)max_batch_size * b;
        const int64_t remaining        = batch_end_offset + 1;
        const uint32_t batch_size      = static_cast<uint32_t>(remaining < max_batch_size ? remaining : max_batch_size);
        const int64_t idx              = range_start + batch_end_offset - tr;
        if(tr < batch_size)
        {
            const int32_t g = flatten_ids[idx]; // flatten index in [I * N] or [nnz]
            g_reg           = g;
            const vec2 xy   = means2d[g];
            const float opac = opacities[g];
            xy_opacity_reg   = {xy.x, xy.y, opac};
            conic_reg        = conics[g];
#        pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                rgbs_batch[tr * CDIM + k] = colors[g * CDIM + k];
            }
        }
        // wait for other threads to collect the gaussians in batch
        block.sync();
        // process gaussians in the current batch for this pixel
        // 0 index is the furthest back gaussian in the batch
        const int64_t first_t64 = batch_end_offset > warp_bin_final ? batch_end_offset - warp_bin_final : 0;
        const uint32_t first_t  = first_t64 < batch_size ? static_cast<uint32_t>(first_t64) : batch_size;
        for(uint32_t t = first_t; t < batch_size; ++t)
        {
            bool valid = inside;
            if(batch_end_offset - t > bin_final)
            {
                valid = 0;
            }
            float alpha;
            float opac;
            vec2 delta;
            vec3 conic;
            float vis;
            conic.x = __shfl(conic_reg.x, t);
            conic.y = __shfl(conic_reg.y, t);
            conic.z = __shfl(conic_reg.z, t);
            vec3 xy_opac;
            xy_opac.x = __shfl(xy_opacity_reg.x, t);
            xy_opac.y = __shfl(xy_opacity_reg.y, t);
            xy_opac.z = __shfl(xy_opacity_reg.z, t);

            if(valid)
            {
                opac                    = xy_opac.z;
                delta                   = {xy_opac.x - px, xy_opac.y - py};
                const GaussianWeight gw = eval_gaussian_weight(conic, delta.x, delta.y, opac);
                vis                     = gw.vis;
                alpha                   = gw.alpha;
                if(!gw.valid)
                {
                    valid = false;
                }
            }

            // if all threads are inactive in this warp, skip this loop
            if(!warp.any(valid))
            {
                continue;
            }
            float v_rgb_local[CDIM] = {0.f};
            vec3 v_conic_local      = {0.f, 0.f, 0.f};
            vec2 v_xy_local         = {0.f, 0.f};
            vec2 v_xy_abs_local     = {0.f, 0.f};
            float v_opacity_local   = 0.f;
            // initialize everything to 0, only set if the lane is valid
            if(valid)
            {
                // compute the current T for this gaussian
                float ra         = 1.0f / fmaxf(MIN_ONE_MINUS_ALPHA, 1.0f - alpha);
                T               *= ra;
                // update v_rgb for this gaussian
                const float fac  = alpha * T;
#        pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    v_rgb_local[k] = fac * v_render_c[k];
                }
                // contribution from this pixel
                float v_alpha = 0.f;
#        pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    v_alpha += (rgbs_batch[t * CDIM + k] * T - buffer[k] * ra) * v_render_c[k];
                }

                v_alpha += T_final * ra * v_render_a;
                // contribution from background pixel
                if(backgrounds != nullptr)
                {
                    float accum = 0.f;
#        pragma unroll
                    for(uint32_t k = 0; k < CDIM; ++k)
                    {
                        accum += backgrounds[k] * v_render_c[k];
                    }
                    v_alpha += -T_final * ra * accum;
                }

                if(opac * vis <= MAX_ALPHA)
                {
                    const float v_sigma = -opac * vis * v_alpha;
                    v_conic_local
                        = {0.5f * v_sigma * delta.x * delta.x,
                           v_sigma * delta.x * delta.y,
                           0.5f * v_sigma * delta.y * delta.y};
                    v_xy_local
                        = {v_sigma * (conic.x * delta.x + conic.y * delta.y),
                           v_sigma * (conic.y * delta.x + conic.z * delta.y)};
                    if(v_means2d_abs != nullptr)
                    {
                        v_xy_abs_local = {abs(v_xy_local.x), abs(v_xy_local.y)};
                    }
                    v_opacity_local = vis * v_alpha;
                }

#        pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    buffer[k] += rgbs_batch[t * CDIM + k] * fac;
                }
            }
            dpp_sum_spread<CDIM>(v_rgb_local, tr); // element e is left in lane e % 64
            dpp_sum_all(v_conic_local);
            dpp_sum_all(v_xy_local);
            if(v_means2d_abs != nullptr)
            {
                dpp_sum_all(v_xy_abs_local);
            }
            dpp_sum_all(v_opacity_local);

            const int32_t g = __shfl(g_reg, t); // flatten index in [I * N] or [nnz]

            // wave-coalesced: lane l updates channel k + l
            float *v_rgb_ptr = (float *)(v_colors) + CDIM * g;
#        pragma unroll
            for(uint32_t k = 0; k < CDIM; k += 64)
            {
                if(k + tr < CDIM)
                {
                    unsafeAtomicAdd(v_rgb_ptr + k + tr, v_rgb_local[k / 64]);
                }
            }

            if(tr == 0)
            {
                float *v_conic_ptr = (float *)(v_conics) + 3 * g;
                unsafeAtomicAdd(v_conic_ptr, v_conic_local.x);
                unsafeAtomicAdd(v_conic_ptr + 1, v_conic_local.y);
                unsafeAtomicAdd(v_conic_ptr + 2, v_conic_local.z);

                float *v_xy_ptr = (float *)(v_means2d) + 2 * g;
                unsafeAtomicAdd(v_xy_ptr, v_xy_local.x);
                unsafeAtomicAdd(v_xy_ptr + 1, v_xy_local.y);

                if(v_means2d_abs != nullptr)
                {
                    float *v_xy_abs_ptr = (float *)(v_means2d_abs) + 2 * g;
                    unsafeAtomicAdd(v_xy_abs_ptr, v_xy_abs_local.x);
                    unsafeAtomicAdd(v_xy_abs_ptr + 1, v_xy_abs_local.y);
                }

                unsafeAtomicAdd(v_opacities + g, v_opacity_local);
            }
        }
    }
}

// Use the wave64-optimized kernel for 64-thread tiles when its (color-only)
// shared memory fits in the 64 KB LDS. Fills in the launch configuration.
template<uint32_t CDIM>
inline bool rocm_use_bs64_bwd(const uint32_t tile_size, uint32_t &max_batch_size, int64_t &shmem_size)
{
    if(tile_size * tile_size != 64)
    {
        return false;
    }
    const uint32_t batch = CDIM <= 32 ? 64u : 32u;
    const int64_t bytes  = static_cast<int64_t>(batch) * CDIM * sizeof(float);
    if(bytes > 64 * 1024)
    {
        return false;
    }
    max_batch_size = batch;
    shmem_size     = bytes;
    return true;
}
#    endif

// The wave32 counterpart (gfx1250 / MI455X), again for 64-pixel tiles
// (tile_size == 8), up to GSPLAT_BS32_MULTITILE_MAXCDIM channels.
#    if USE_ROCM && GSPLAT_WARP_SIZE == 32 && GSPLAT_BS32_MULTITILE_MAXCDIM > 0
#        define GSPLAT_ROCM_BS32_MULTITILE_BWD 1
#    else
#        define GSPLAT_ROCM_BS32_MULTITILE_BWD 0
#    endif

#    if GSPLAT_ROCM_BS32_MULTITILE_BWD
// ---------------------------------------------------------------------------
// MI455X-class (wave32, gfx12) optimized backward for 64-pixel tiles
// (tile_size == 8).
//
// MULTI-TILE: a GSPLAT_BS32_MULTITILE_THREADS-thread block is MT_WARPS wave32
// waves, and every wave rasterizes its own 8x8 tile with two pixels per lane.
// The tiles of a block are disjoint, so the waves never talk to each other:
// there is no block-wide barrier and no shared batch, and all state (the
// per-pixel accumulators as well as the current batch of gaussians, which is
// broadcast with __shfl) lives in registers. The kernel uses no LDS at all,
// which lets the register budget alone decide how many waves are resident.
//
//   * reductions are the VALU-only DPP ladder (dpp_permlane_warpSum32 /
//     dpp_permlane_warpMax32) and leave the result in every lane,
//   * so the epilogue can put one gradient component in each of the first
//     NGRAD lanes and issue a single wave-wide atomic add instead of NGRAD
//     serialized ones,
//   * the CDIM-wide "colour behind this gaussian" accumulator is only ever
//     consumed dotted with the per-pixel constant v_render_c, so it is kept as
//     that one scalar (r_sdot). This reassociates the sum, so results match
//     the generic kernel to rounding rather than bit for bit.
//
// ABSGRAD selects the v_means2d_abs path at compile time; when false its
// accumulator, reduction and atomics are gone entirely.
// ---------------------------------------------------------------------------
template<uint32_t CDIM, typename scalar_t, bool ABSGRAD>
__launch_bounds__(GSPLAT_BS32_MULTITILE_THREADS) __global__ void rasterize_bs32_multitile_to_pixels_3dgs_bwd_kernel(
    const uint32_t I,
    const uint32_t N,
    const int64_t n_isects,
    const bool packed,
    // fwd inputs
    const vec2 *__restrict__ means2d,         // [..., N, 2] or [nnz, 2]
    const vec3 *__restrict__ conics,          // [..., N, 3] or [nnz, 3]
    const scalar_t *__restrict__ colors,      // [..., N, CDIM] or [nnz, CDIM]
    const scalar_t *__restrict__ opacities,   // [..., N] or [nnz]
    const scalar_t *__restrict__ backgrounds, // [..., CDIM] or [nnz, CDIM]
    const bool *__restrict__ masks,           // [..., tile_height, tile_width]
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const uint32_t block_offset,              // first linear tile of this launch
    const uint32_t block_count,               // number of linear tiles in this launch
    const int64_t *__restrict__ tile_offsets, // [..., tile_height, tile_width]
    const int32_t *__restrict__ flatten_ids,  // [n_isects]
    // fwd outputs
    const scalar_t *__restrict__ render_alphas, // [..., image_height, image_width, 1]
    const int32_t *__restrict__ last_ids,       // [..., image_height, image_width]
    // grad outputs
    const scalar_t *__restrict__ v_render_colors, // [..., image_height,
                                                  // image_width, CDIM]
    const scalar_t *__restrict__ v_render_alphas, // [..., image_height, image_width, 1]
    // grad inputs
    vec2 *__restrict__ v_means2d_abs,  // [..., N, 2] or [nnz, 2]
    vec2 *__restrict__ v_means2d,      // [..., N, 2] or [nnz, 2]
    vec3 *__restrict__ v_conics,       // [..., N, 3] or [nnz, 3]
    scalar_t *__restrict__ v_colors,   // [..., N, CDIM] or [nnz, CDIM]
    scalar_t *__restrict__ v_opacities // [..., N] or [nnz]
)
{
    constexpr uint32_t WAVE       = GSPLAT_WARP_SIZE;
    constexpr uint32_t TILE_SIZE  = 8;
    constexpr uint32_t BATCH_SIZE = WAVE; // one gaussian per lane
    constexpr uint32_t MT_WARPS   = GSPLAT_BS32_MULTITILE_THREADS / WAVE;
    constexpr uint32_t PPL        = TILE_SIZE * TILE_SIZE / WAVE; // pixels per lane
    static_assert(GSPLAT_BS32_MULTITILE_THREADS % WAVE == 0, "the block must be a whole number of waves");

    cg::thread_block_tile<GSPLAT_WARP_SIZE> warp = cg::tiled_partition<GSPLAT_WARP_SIZE>(cg::this_thread_block());
    const uint32_t lane                          = threadIdx.x % WAVE;
    const uint32_t warp_id                       = threadIdx.x / WAVE; // 0..MT_WARPS-1

    // This wave's tile. A wave mapped past the end of the launch does nothing;
    // that is safe because the kernel has no block-wide barrier, and the test
    // is uniform across the wave (like the mask test below), so a wave is
    // either entirely alive or entirely gone.
    const uint32_t launch_tile = blockIdx.x * MT_WARPS + warp_id;
    if(launch_tile >= block_count)
    {
        return;
    }
    const uint32_t linear_tile     = launch_tile + block_offset;
    const uint32_t tiles_per_image = tile_width * tile_height;
    const uint32_t image_id        = linear_tile / tiles_per_image;
    const uint32_t tile_id         = linear_tile % tiles_per_image;
    const uint32_t tile_y          = tile_id / tile_width;
    const uint32_t tile_x          = tile_id % tile_width;

    tile_offsets    += image_id * tile_height * tile_width;
    render_alphas   += image_id * image_height * image_width;
    last_ids        += image_id * image_height * image_width;
    v_render_colors += image_id * image_height * image_width * CDIM;
    v_render_alphas += image_id * image_height * image_width;
    if(backgrounds != nullptr)
    {
        backgrounds += image_id * CDIM;
    }
    if(masks != nullptr)
    {
        masks += image_id * tile_height * tile_width;
    }

    // when the mask is provided, do nothing and return if
    // this tile is labeled as False
    if(masks != nullptr && !masks[tile_id])
    {
        return;
    }

    // Each lane owns PPL pixels of this wave's tile: p = lane + WAVE * s.
    float px[PPL], py[PPL];
    float T[PPL];                // running transmittance
    float r_tf[PPL];             // T AFTER the last gaussian in this pixel
    float r_va[PPL];             // v_render_alphas
    float r_vrc[PPL][CDIM];      // v_render_colors
    float r_bg[PPL];             // dot(backgrounds, v_render_colors)
    float r_sdot[PPL];           // dot(colour behind the current gaussian, v_render_colors)
    int32_t bin_final[PPL];      // tile-relative offset of the last contributing gaussian
#        pragma unroll
    for(uint32_t s = 0; s < PPL; ++s)
    {
        const uint32_t p     = lane + WAVE * s; // 0..63 within the tile
        const uint32_t i     = tile_y * TILE_SIZE + p / TILE_SIZE;
        const uint32_t j     = tile_x * TILE_SIZE + p % TILE_SIZE;
        px[s]                = (float)j + 0.5f;
        py[s]                = (float)i + 0.5f;
        // clamp this value to the last pixel
        const int32_t pix_id = min(i * image_width + j, image_width * image_height - 1);
        const bool inside    = (i < image_height && j < image_width);
        r_tf[s]              = 1.0f - render_alphas[pix_id];
        T[s]                 = r_tf[s];
        // Pixels outside the image get -1, so the inner-loop range test
        // (offset <= bin_final) never passes for them.
        bin_final[s]         = inside ? last_ids[pix_id] : -1;
        r_va[s]              = v_render_alphas[pix_id];
        r_bg[s]              = 0.f;
        r_sdot[s]            = 0.f;
#        pragma unroll
        for(uint32_t k = 0; k < CDIM; ++k)
        {
            r_vrc[s][k] = v_render_colors[pix_id * CDIM + k];
            if(backgrounds != nullptr)
            {
                r_bg[s] += backgrounds[k] * r_vrc[s][k];
            }
        }
    }

    // which gaussians to look through in this tile
    const int64_t range_start = tile_offsets[tile_id];
    const int64_t range_end
        = (image_id == I - 1) && (tile_id == tile_width * tile_height - 1) ? n_isects : tile_offsets[tile_id + 1];
    const int64_t num_intersections = range_end - range_start;
    const int64_t num_batches       = (num_intersections + BATCH_SIZE - 1) / BATCH_SIZE;

    // furthest gaussian any of this wave's 64 pixels needs
    const int32_t warp_bin_final = dpp_permlane_warpMax32(max(bin_final[0], bin_final[1]));

    // this lane's gaussian of the current batch (broadcast to the wave via __shfl)
    int32_t g_reg = 0;
    vec3 xy_opacity_reg;
    vec3 conic_reg;
    float rgb_reg[CDIM];
    for(int64_t b = 0; b < num_batches; ++b)
    {
        // each lane fetches 1 gaussian from back to front
        // 0 index will be furthest back in batch
        // batch_end_offset is relative to this tile's first intersection.
        const int64_t batch_end_offset = num_intersections - 1 - (int64_t)BATCH_SIZE * b;
        const int64_t remaining        = batch_end_offset + 1;
        const uint32_t batch_size      = static_cast<uint32_t>(remaining < BATCH_SIZE ? remaining : BATCH_SIZE);
        if(lane < batch_size)
        {
            const int32_t g  = flatten_ids[range_start + batch_end_offset - lane]; // flatten index in [I * N] or [nnz]
            g_reg            = g;
            const vec2 xy    = means2d[g];
            const float opac = opacities[g];
            xy_opacity_reg   = {xy.x, xy.y, opac};
            conic_reg        = conics[g];
#        pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                rgb_reg[k] = colors[g * CDIM + k];
            }
        }

        // process gaussians in the current batch for this wave's pixels
        // 0 index is the furthest back gaussian in the batch
        const int64_t first_t64 = batch_end_offset > warp_bin_final ? batch_end_offset - warp_bin_final : 0;
        const uint32_t first_t  = first_t64 < batch_size ? static_cast<uint32_t>(first_t64) : batch_size;
        for(uint32_t t = first_t; t < batch_size; ++t)
        {
            // broadcast gaussian t (held by lane t) to every lane in the wave
            vec3 conic;
            conic.x = __shfl(conic_reg.x, t);
            conic.y = __shfl(conic_reg.y, t);
            conic.z = __shfl(conic_reg.z, t);
            vec3 xy_opac;
            xy_opac.x = __shfl(xy_opacity_reg.x, t);
            xy_opac.y = __shfl(xy_opacity_reg.y, t);
            xy_opac.z = __shfl(xy_opacity_reg.z, t);
            float rgb[CDIM];
#        pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                rgb[k] = __shfl(rgb_reg[k], t);
            }
            const float opac             = xy_opac.z;
            const int32_t isect_offset_t = static_cast<int32_t>(batch_end_offset - t);

            // Phase 1: evaluate both of this lane's pixels in one basic block.
            // Everything here is arithmetic on finite values, so it is safe to
            // run for lanes that turn out invalid. Keeping the two pixels in
            // one EXEC region lets their exp chains interleave; a per-pixel
            // `if` would write EXEC in between and serialize them.
            bool valid_s[PPL];
            float alpha_s[PPL];
            float vis_s[PPL];
            vec2 delta_s[PPL];
            bool any_valid = false;
#        pragma unroll
            for(uint32_t s = 0; s < PPL; ++s)
            {
                delta_s[s]              = {xy_opac.x - px[s], xy_opac.y - py[s]};
                const GaussianWeight gw = eval_gaussian_weight(conic, delta_s[s].x, delta_s[s].y, opac);
                vis_s[s]                = gw.vis;
                alpha_s[s]              = gw.alpha;
                // Bitwise & on purpose: && would short-circuit into an EXEC write.
                valid_s[s]              = (isect_offset_t <= bin_final[s]) & gw.valid;
                any_valid              |= valid_s[s];
            }

            // if all lanes are inactive in this wave, skip the gradient bodies
            // and the reductions alike
            if(!warp.any(any_valid))
            {
                continue;
            }

            float v_rgb_local[CDIM] = {0.f};
            vec3 v_conic_local      = {0.f, 0.f, 0.f};
            vec2 v_xy_local         = {0.f, 0.f};
            vec2 v_xy_abs_local     = {0.f, 0.f};
            float v_opacity_local   = 0.f;

            // Phase 2: the gradient bodies. They read and write per-pixel
            // state (T, r_sdot), so each keeps its own EXEC region.
#        pragma unroll
            for(uint32_t s = 0; s < PPL; ++s)
            {
                if(valid_s[s])
                {
                    const float alpha = alpha_s[s];
                    const float vis   = vis_s[s];
                    const vec2 delta  = delta_s[s];
                    // compute the current T for this gaussian
                    const float ra    = 1.0f / fmaxf(MIN_ONE_MINUS_ALPHA, 1.0f - alpha);
                    T[s]             *= ra;
                    // update v_rgb for this gaussian
                    const float fac   = alpha * T[s];
                    float rgb_dot     = 0.f; // dot(colour of this gaussian, v_render_c)
#        pragma unroll
                    for(uint32_t k = 0; k < CDIM; ++k)
                    {
                        v_rgb_local[k] += fac * r_vrc[s][k];
                        rgb_dot        += rgb[k] * r_vrc[s][k];
                    }
                    // contribution from this pixel
                    float v_alpha  = rgb_dot * T[s] - r_sdot[s] * ra;
                    v_alpha       += r_tf[s] * ra * r_va[s];
                    // contribution from background pixel
                    if(backgrounds != nullptr)
                    {
                        v_alpha += -r_tf[s] * ra * r_bg[s];
                    }

                    if(opac * vis <= MAX_ALPHA)
                    {
                        const float v_sigma  = -opac * vis * v_alpha;
                        v_conic_local.x     += 0.5f * v_sigma * delta.x * delta.x;
                        v_conic_local.y     += v_sigma * delta.x * delta.y;
                        v_conic_local.z     += 0.5f * v_sigma * delta.y * delta.y;
                        const float v_x      = v_sigma * (conic.x * delta.x + conic.y * delta.y);
                        const float v_y      = v_sigma * (conic.y * delta.x + conic.z * delta.y);
                        v_xy_local.x        += v_x;
                        v_xy_local.y        += v_y;
                        if constexpr(ABSGRAD)
                        {
                            v_xy_abs_local.x += abs(v_x);
                            v_xy_abs_local.y += abs(v_y);
                        }
                        v_opacity_local += vis * v_alpha;
                    }

                    r_sdot[s] += rgb_dot * fac;
                }
            }

            // one VALU-only reduction across the wave; every lane gets the sum
#        pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                v_rgb_local[k] = dpp_permlane_warpSum32(v_rgb_local[k]);
            }
            v_conic_local.x = dpp_permlane_warpSum32(v_conic_local.x);
            v_conic_local.y = dpp_permlane_warpSum32(v_conic_local.y);
            v_conic_local.z = dpp_permlane_warpSum32(v_conic_local.z);
            v_xy_local.x    = dpp_permlane_warpSum32(v_xy_local.x);
            v_xy_local.y    = dpp_permlane_warpSum32(v_xy_local.y);
            if constexpr(ABSGRAD)
            {
                v_xy_abs_local.x = dpp_permlane_warpSum32(v_xy_abs_local.x);
                v_xy_abs_local.y = dpp_permlane_warpSum32(v_xy_abs_local.y);
            }
            v_opacity_local = dpp_permlane_warpSum32(v_opacity_local);

            const int32_t g = __shfl(g_reg, t); // flatten index in [I * N] or [nnz]

            // Lane-scatter epilogue: lane l < NGRAD holds gradient component l
            // and its destination, so the wave issues ONE atomic add with
            // NGRAD lanes active instead of NGRAD serialized ones on lane 0.
            //   [0, CDIM)          -> v_colors     [CDIM * g + k]
            //   CDIM + 0 .. 2      -> v_conics     [3 * g + 0..2]
            //   CDIM + 3 .. 4      -> v_means2d    [2 * g + 0..1]
            //   CDIM + 5           -> v_opacities  [g]
            //   CDIM + 6 .. 7      -> v_means2d_abs[2 * g + 0..1]   (ABSGRAD only)
            constexpr uint32_t NGRAD = CDIM + 6u + (ABSGRAD ? 2u : 0u);
            static_assert(NGRAD <= WAVE, "lane-scatter needs one lane per gradient component");

            float *ls_ptr = nullptr;
            float ls_val  = 0.f;
            // The comparisons are against compile-time constants, so each one
            // becomes a lane-mask select and the arrays stay in registers.
#        pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                if(lane == k)
                {
                    ls_ptr = (float *)(v_colors) + CDIM * g + k;
                    ls_val = v_rgb_local[k];
                }
            }
            if(lane == CDIM + 0u)
            {
                ls_ptr = (float *)(v_conics) + 3 * g + 0;
                ls_val = v_conic_local.x;
            }
            if(lane == CDIM + 1u)
            {
                ls_ptr = (float *)(v_conics) + 3 * g + 1;
                ls_val = v_conic_local.y;
            }
            if(lane == CDIM + 2u)
            {
                ls_ptr = (float *)(v_conics) + 3 * g + 2;
                ls_val = v_conic_local.z;
            }
            if(lane == CDIM + 3u)
            {
                ls_ptr = (float *)(v_means2d) + 2 * g + 0;
                ls_val = v_xy_local.x;
            }
            if(lane == CDIM + 4u)
            {
                ls_ptr = (float *)(v_means2d) + 2 * g + 1;
                ls_val = v_xy_local.y;
            }
            if(lane == CDIM + 5u)
            {
                ls_ptr = (float *)(v_opacities) + g;
                ls_val = v_opacity_local;
            }
            if constexpr(ABSGRAD)
            {
                if(lane == CDIM + 6u)
                {
                    ls_ptr = (float *)(v_means2d_abs) + 2 * g + 0;
                    ls_val = v_xy_abs_local.x;
                }
                if(lane == CDIM + 7u)
                {
                    ls_ptr = (float *)(v_means2d_abs) + 2 * g + 1;
                    ls_val = v_xy_abs_local.y;
                }
            }
            if(ls_ptr != nullptr)
            {
                unsafeAtomicAdd(ls_ptr, ls_val);
            }
        }
    }
}

// Launch the wave32 multi-tile kernel over the linear tiles
// [block_offset, block_offset + block_count) on `stream`.
template<uint32_t CDIM>
inline void launch_bs32_multitile_3dgs_bwd(
    const uint32_t I,
    const uint32_t N,
    const int64_t n_isects,
    const bool packed,
    const at::Tensor &means2d,
    const at::Tensor &conics,
    const at::Tensor &colors,
    const at::Tensor &opacities,
    const at::optional<at::Tensor> &backgrounds,
    const at::optional<at::Tensor> &masks,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const uint32_t block_offset,
    const uint32_t block_count,
    const at::Tensor &tile_offsets,
    const at::Tensor &flatten_ids,
    const at::Tensor &render_alphas,
    const at::Tensor &last_ids,
    const at::Tensor &v_render_colors,
    const at::Tensor &v_render_alphas,
    at::optional<at::Tensor> &v_means2d_abs,
    at::Tensor &v_means2d,
    at::Tensor &v_conics,
    at::Tensor &v_colors,
    at::Tensor &v_opacities,
    decltype(GET_CURRENT_STREAM()) stream
)
{
    constexpr uint32_t MT_WARPS = GSPLAT_BS32_MULTITILE_THREADS / GSPLAT_WARP_SIZE;
    const dim3 threads          = {GSPLAT_BS32_MULTITILE_THREADS, 1, 1};
    const dim3 grid             = {(block_count + MT_WARPS - 1) / MT_WARPS, 1, 1};

    auto launch = [&]<bool ABSGRAD>()
    {
        rasterize_bs32_multitile_to_pixels_3dgs_bwd_kernel<CDIM, float, ABSGRAD><<<grid, threads, 0, stream>>>(
            I,
            N,
            n_isects,
            packed,
            reinterpret_cast<const vec2 *>(means2d.const_data_ptr<float>()),
            reinterpret_cast<const vec3 *>(conics.const_data_ptr<float>()),
            colors.const_data_ptr<float>(),
            opacities.const_data_ptr<float>(),
            backgrounds.has_value() ? backgrounds.value().const_data_ptr<float>() : nullptr,
            masks.has_value() ? masks.value().const_data_ptr<bool>() : nullptr,
            image_width,
            image_height,
            tile_width,
            tile_height,
            block_offset,
            block_count,
            tile_offsets.const_data_ptr<int64_t>(),
            flatten_ids.const_data_ptr<int32_t>(),
            render_alphas.const_data_ptr<float>(),
            last_ids.const_data_ptr<int32_t>(),
            v_render_colors.const_data_ptr<float>(),
            v_render_alphas.const_data_ptr<float>(),
            v_means2d_abs.has_value() ? reinterpret_cast<vec2 *>(v_means2d_abs.value().data_ptr<float>()) : nullptr,
            reinterpret_cast<vec2 *>(v_means2d.data_ptr<float>()),
            reinterpret_cast<vec3 *>(v_conics.data_ptr<float>()),
            v_colors.data_ptr<float>(),
            v_opacities.data_ptr<float>()
        );
    };
    if(v_means2d_abs.has_value())
    {
        launch.template operator()<true>();
    }
    else
    {
        launch.template operator()<false>();
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#    endif

template<uint32_t CDIM, typename scalar_t>
__global__ void rasterize_to_pixels_3dgs_bwd_kernel(
    const uint32_t I,
    const uint32_t N,
    const int64_t n_isects,
    const bool packed,
    // fwd inputs
    const vec2 *__restrict__ means2d,         // [..., N, 2] or [nnz, 2]
    const vec3 *__restrict__ conics,          // [..., N, 3] or [nnz, 3]
    const scalar_t *__restrict__ colors,      // [..., N, CDIM] or [nnz, CDIM]
    const scalar_t *__restrict__ opacities,   // [..., N] or [nnz]
    const scalar_t *__restrict__ backgrounds, // [..., CDIM] or [nnz, CDIM]
    const bool *__restrict__ masks,           // [..., tile_height, tile_width]
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const uint32_t block_offset,
    const int64_t *__restrict__ tile_offsets, // [..., tile_height, tile_width]
    const int32_t *__restrict__ flatten_ids,  // [n_isects]
    // fwd outputs
    const scalar_t *__restrict__ render_alphas, // [..., image_height, image_width, 1]
    const int32_t *__restrict__ last_ids,       // [..., image_height, image_width]
    // grad outputs
    const scalar_t *__restrict__ v_render_colors, // [..., image_height,
                                                  // image_width, CDIM]
    const scalar_t *__restrict__ v_render_alphas, // [..., image_height, image_width, 1]
    // grad inputs
    vec2 *__restrict__ v_means2d_abs,  // [..., N, 2] or [nnz, 2]
    vec2 *__restrict__ v_means2d,      // [..., N, 2] or [nnz, 2]
    vec3 *__restrict__ v_conics,       // [..., N, 3] or [nnz, 3]
    scalar_t *__restrict__ v_colors,   // [..., N, CDIM] or [nnz, CDIM]
    scalar_t *__restrict__ v_opacities // [..., N] or [nnz]
)
{
    auto block              = cg::this_thread_block();
    auto linear_block_index = block.group_index().x + block_offset;
    dim3 block_index(
        linear_block_index / (tile_width * tile_height),
        (linear_block_index / tile_width) % tile_height,
        linear_block_index % tile_width
    );

    uint32_t image_id = block_index.x;
    uint32_t tile_id  = block_index.y * tile_width + block_index.z;
    uint32_t i        = block_index.y * tile_size + block.thread_index().y;
    uint32_t j        = block_index.z * tile_size + block.thread_index().x;

    tile_offsets    += image_id * tile_height * tile_width;
    render_alphas   += image_id * image_height * image_width;
    last_ids        += image_id * image_height * image_width;
    v_render_colors += image_id * image_height * image_width * CDIM;
    v_render_alphas += image_id * image_height * image_width;
    if(backgrounds != nullptr)
    {
        backgrounds += image_id * CDIM;
    }
    if(masks != nullptr)
    {
        masks += image_id * tile_height * tile_width;
    }

    // when the mask is provided, do nothing and return if
    // this tile is labeled as False
    if(masks != nullptr && !masks[tile_id])
    {
        return;
    }

    const float px       = (float)j + 0.5f;
    const float py       = (float)i + 0.5f;
    // clamp this value to the last pixel
    const int32_t pix_id = min(i * image_width + j, image_width * image_height - 1);

    // keep not rasterizing threads around for reading data
    bool inside = (i < image_height && j < image_width);

    // have all threads in tile process the same gaussians in batches
    // first collect gaussians between range.x and range.y in batches
    // which gaussians to look through in this tile
    const int64_t range_start = tile_offsets[tile_id];
    const int64_t range_end
        = (image_id == I - 1) && (tile_id == tile_width * tile_height - 1) ? n_isects : tile_offsets[tile_id + 1];
    const uint32_t block_size       = block.size();
    const int64_t num_intersections = range_end - range_start;
    const int64_t num_batches       = (num_intersections + block_size - 1) / block_size;

    extern __shared__ int s[];
    int32_t *id_batch      = (int32_t *)s;                                            // [block_size]
    vec3 *xy_opacity_batch = reinterpret_cast<vec3 *>(&id_batch[block_size]);         // [block_size]
    vec3 *conic_batch      = reinterpret_cast<vec3 *>(&xy_opacity_batch[block_size]); // [block_size]
    float *rgbs_batch      = (float *)&conic_batch[block_size];                       // [block_size * CDIM]
#    if USE_ROCM
    using warp_reduce_float_t = rocprim::warp_reduce<float, GSPLAT_WARP_SIZE>;
    auto *warp_storage_base   = (typename warp_reduce_float_t::storage_type *)(rgbs_batch + block_size * CDIM);
#    endif

    // this is the T AFTER the last gaussian in this pixel
    float T_final           = 1.0f - render_alphas[pix_id];
    float T                 = T_final;
    // the contribution from gaussians behind the current one
    float buffer[CDIM]      = {0.f};
    // index of last gaussian to contribute to this pixel
    const int32_t bin_final = inside ? last_ids[pix_id] : 0;

    // df/d_out for this pixel
    float v_render_c[CDIM];
#    pragma unroll
    for(uint32_t k = 0; k < CDIM; ++k)
    {
        v_render_c[k] = v_render_colors[pix_id * CDIM + k];
    }
    const float v_render_a = v_render_alphas[pix_id];

    // collect and process batches of gaussians
    // each thread loads one gaussian at a time before rasterizing
    const uint32_t tr = block.thread_rank();
#    if USE_ROCM
    cg::thread_block_tile<GSPLAT_WARP_SIZE> warp = cg::tiled_partition<GSPLAT_WARP_SIZE>(block);
#    else
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
#    endif
#    if USE_ROCM
    const int32_t warp_bin_final = reduce_max_shuffle(bin_final);
#    else
    const int32_t warp_bin_final = cg::reduce(warp, bin_final, cg::greater<int>());
#    endif
    for(int64_t b = 0; b < num_batches; ++b)
    {
        // resync all threads before writing next batch of shared mem
        block.sync();

        // each thread fetch 1 gaussian from back to front
        // 0 index will be furthest back in batch
        // index of gaussian to load
        // batch_end_offset is relative to this tile's first intersection.
        const int64_t batch_end_offset = num_intersections - 1 - block_size * b;
        const int64_t remaining        = batch_end_offset + 1;
        const uint32_t batch_size      = static_cast<uint32_t>(remaining < block_size ? remaining : block_size);
        const int64_t idx              = range_start + batch_end_offset - tr;
        if(idx >= range_start)
        {
            int32_t g            = flatten_ids[idx]; // flatten index in [I * N] or [nnz]
            id_batch[tr]         = g;
            const vec2 xy        = means2d[g];
            const float opac     = opacities[g];
            xy_opacity_batch[tr] = {xy.x, xy.y, opac};
            conic_batch[tr]      = conics[g];
#    pragma unroll
            for(uint32_t k = 0; k < CDIM; ++k)
            {
                rgbs_batch[tr * CDIM + k] = colors[g * CDIM + k];
            }
        }
        // wait for other threads to collect the gaussians in batch
        block.sync();
        // process gaussians in the current batch for this pixel
        // 0 index is the furthest back gaussian in the batch
        const int64_t first_t64 = batch_end_offset > warp_bin_final ? batch_end_offset - warp_bin_final : 0;
        const uint32_t first_t  = first_t64 < batch_size ? static_cast<uint32_t>(first_t64) : batch_size;
        for(uint32_t t = first_t; t < batch_size; ++t)
        {
            bool valid = inside;
            if(batch_end_offset - t > bin_final)
            {
                valid = 0;
            }
            float alpha;
            float opac;
            vec2 delta;
            vec3 conic;
            float vis;

            if(valid)
            {
                conic                   = conic_batch[t];
                vec3 xy_opac            = xy_opacity_batch[t];
                opac                    = xy_opac.z;
                delta                   = {xy_opac.x - px, xy_opac.y - py};
                const GaussianWeight gw = eval_gaussian_weight(conic, delta.x, delta.y, opac);
                vis                     = gw.vis;
                alpha                   = gw.alpha;
                if(!gw.valid)
                {
                    valid = false;
                }
            }

            // if all threads are inactive in this warp, skip this loop
            if(!warp.any(valid))
            {
                continue;
            }
            float v_rgb_local[CDIM] = {0.f};
            vec3 v_conic_local      = {0.f, 0.f, 0.f};
            vec2 v_xy_local         = {0.f, 0.f};
            vec2 v_xy_abs_local     = {0.f, 0.f};
            float v_opacity_local   = 0.f;
            // initialize everything to 0, only set if the lane is valid
            if(valid)
            {
                // compute the current T for this gaussian
                float ra         = 1.0f / fmaxf(MIN_ONE_MINUS_ALPHA, 1.0f - alpha);
                T               *= ra;
                // update v_rgb for this gaussian
                const float fac  = alpha * T;
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    v_rgb_local[k] = fac * v_render_c[k];
                }
                // contribution from this pixel
                float v_alpha = 0.f;
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    v_alpha += (rgbs_batch[t * CDIM + k] * T - buffer[k] * ra) * v_render_c[k];
                }

                v_alpha += T_final * ra * v_render_a;
                // contribution from background pixel
                if(backgrounds != nullptr)
                {
                    float accum = 0.f;
#    pragma unroll
                    for(uint32_t k = 0; k < CDIM; ++k)
                    {
                        accum += backgrounds[k] * v_render_c[k];
                    }
                    v_alpha += -T_final * ra * accum;
                }

                if(opac * vis <= MAX_ALPHA)
                {
                    const float v_sigma = -opac * vis * v_alpha;
                    v_conic_local
                        = {0.5f * v_sigma * delta.x * delta.x,
                           v_sigma * delta.x * delta.y,
                           0.5f * v_sigma * delta.y * delta.y};
                    v_xy_local
                        = {v_sigma * (conic.x * delta.x + conic.y * delta.y),
                           v_sigma * (conic.y * delta.x + conic.z * delta.y)};
                    if(v_means2d_abs != nullptr)
                    {
                        v_xy_abs_local = {abs(v_xy_local.x), abs(v_xy_local.y)};
                    }
                    v_opacity_local = vis * v_alpha;
                }

#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    buffer[k] += rgbs_batch[t * CDIM + k] * fac;
                }
            }
#    if USE_ROCM
            rocprim_warpSum<CDIM, GSPLAT_WARP_SIZE>(v_rgb_local, warp_storage_base);
            rocprim_warpSum<GSPLAT_WARP_SIZE>(v_conic_local, warp_storage_base);
            rocprim_warpSum<GSPLAT_WARP_SIZE>(v_xy_local, warp_storage_base);
            if(v_means2d_abs != nullptr)
            {
                rocprim_warpSum<GSPLAT_WARP_SIZE>(v_xy_abs_local, warp_storage_base);
            }
            rocprim_warpSum<GSPLAT_WARP_SIZE>(v_opacity_local, warp_storage_base);
#    else
            warpSum<CDIM>(v_rgb_local, warp);
            warpSum(v_conic_local, warp);
            warpSum(v_xy_local, warp);
            if(v_means2d_abs != nullptr)
            {
                warpSum(v_xy_abs_local, warp);
            }
            warpSum(v_opacity_local, warp);
#    endif
            if(warp.thread_rank() == 0)
            {
                int32_t g        = id_batch[t]; // flatten index in [I * N] or [nnz]
                float *v_rgb_ptr = (float *)(v_colors) + CDIM * g;
#    if USE_ROCM
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    unsafeAtomicAdd(v_rgb_ptr + k, v_rgb_local[k]);
                }

                float *v_conic_ptr = (float *)(v_conics) + 3 * g;
                unsafeAtomicAdd(v_conic_ptr, v_conic_local.x);
                unsafeAtomicAdd(v_conic_ptr + 1, v_conic_local.y);
                unsafeAtomicAdd(v_conic_ptr + 2, v_conic_local.z);

                float *v_xy_ptr = (float *)(v_means2d) + 2 * g;
                unsafeAtomicAdd(v_xy_ptr, v_xy_local.x);
                unsafeAtomicAdd(v_xy_ptr + 1, v_xy_local.y);

                if(v_means2d_abs != nullptr)
                {
                    float *v_xy_abs_ptr = (float *)(v_means2d_abs) + 2 * g;
                    unsafeAtomicAdd(v_xy_abs_ptr, v_xy_abs_local.x);
                    unsafeAtomicAdd(v_xy_abs_ptr + 1, v_xy_abs_local.y);
                }

                unsafeAtomicAdd(v_opacities + g, v_opacity_local);
#    else
#    pragma unroll
                for(uint32_t k = 0; k < CDIM; ++k)
                {
                    atomicAdd_system(v_rgb_ptr + k, v_rgb_local[k]);
                }

                float *v_conic_ptr = (float *)(v_conics) + 3 * g;
                atomicAdd_system(v_conic_ptr, v_conic_local.x);
                atomicAdd_system(v_conic_ptr + 1, v_conic_local.y);
                atomicAdd_system(v_conic_ptr + 2, v_conic_local.z);

                float *v_xy_ptr = (float *)(v_means2d) + 2 * g;
                atomicAdd_system(v_xy_ptr, v_xy_local.x);
                atomicAdd_system(v_xy_ptr + 1, v_xy_local.y);

                if(v_means2d_abs != nullptr)
                {
                    float *v_xy_abs_ptr = (float *)(v_means2d_abs) + 2 * g;
                    atomicAdd_system(v_xy_abs_ptr, v_xy_abs_local.x);
                    atomicAdd_system(v_xy_abs_ptr + 1, v_xy_abs_local.y);
                }

                atomicAdd_system(v_opacities + g, v_opacity_local);
#    endif
            }
        }
    }
}

void launch_rasterize_to_pixels_3dgs_bwd_kernel(
    // Gaussian parameters
    const at::Tensor means2d,                   // [..., N, 2] or [nnz, 2]
    const at::Tensor conics,                    // [..., N, 3] or [nnz, 3]
    const at::Tensor colors,                    // [..., N, 3] or [nnz, 3]
    const at::Tensor opacities,                 // [..., N] or [nnz]
    const at::optional<at::Tensor> backgrounds, // [..., 3]
    const at::optional<at::Tensor> masks,       // [..., tile_height, tile_width]
    // image size
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    // intersections
    const at::Tensor tile_offsets, // [..., tile_height, tile_width]
    const at::Tensor flatten_ids,  // [n_isects]
    // forward outputs
    const at::Tensor render_alphas, // [..., image_height, image_width, 1]
    const at::Tensor last_ids,      // [..., image_height, image_width]
    // gradients of outputs
    const at::Tensor v_render_colors, // [..., image_height, image_width, 3]
    const at::Tensor v_render_alphas, // [..., image_height, image_width, 1]
    // outputs
    at::optional<at::Tensor> v_means2d_abs, // [..., N, 2] or [nnz, 2]
    at::Tensor v_means2d,                   // [..., N, 2] or [nnz, 2]
    at::Tensor v_conics,                    // [..., N, 3] or [nnz, 3]
    at::Tensor v_colors,                    // [..., N, 3] or [nnz, 3]
    at::Tensor v_opacities                  // [..., N] or [nnz]
)
{
    bool packed = means2d.dim() == 2;

    uint32_t N           = packed ? 0 : means2d.size(-2);                        // number of gaussians
    uint32_t I           = render_alphas.numel() / (image_height * image_width); // number of images
    uint32_t tile_height = tile_offsets.size(-2);
    uint32_t tile_width  = tile_offsets.size(-1);
    int64_t n_isects     = flatten_ids.size(0);

    // Each block covers a tile on the image. In total there are
    // I * tile_height * tile_width blocks.
    dim3 threads     = {tile_size, tile_size, 1};
    uint32_t n_tiles = I * tile_height * tile_width;
    dim3 grid        = {n_tiles, 1, 1};

    if(n_isects == 0)
    {
        // skip the kernel launch if there are no elements
        return;
    }

    const int32_t channels = colors.size(-1);
    TORCH_CHECK_VALUE(
        SupportedChannels::contains(channels),
        "Unsupported number of color channels: ",
        channels,
        ". To add support, rebuild gsplat with this channel count included "
        "in -DGSPLAT_NUM_CHANNELS=... (see gsplat/cuda/csrc/Config.h)."
    );

    auto launch_kernel = [&]<typename ChannelsT>()
    {
        constexpr uint32_t CDIM = ChannelsT::value;

#    if USE_ROCM
        const uint32_t block_size = tile_size * tile_size;
        const uint32_t warps_per_block = (block_size + GSPLAT_WARP_SIZE - 1) / GSPLAT_WARP_SIZE;
        std::size_t warp_scratch_bytes
            = warps_per_block * sizeof(typename rocprim::warp_reduce<float, GSPLAT_WARP_SIZE>::storage_type);
        int64_t shmem_size = tile_size
                           * tile_size
                           * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3) + sizeof(float) * CDIM)
                           + warp_scratch_bytes;
#    else
        int64_t shmem_size
            = tile_size * tile_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3) + sizeof(float) * CDIM);
#    endif

#    if GSPLAT_ROCM_BS64_BWD
        uint32_t bs64_max_batch_size = 0;
        if(rocm_use_bs64_bwd<CDIM>(tile_size, bs64_max_batch_size, shmem_size))
        {
            hipError_t bs64_err = hipFuncSetAttribute(
                reinterpret_cast<void *>(rasterize_bs64_to_pixels_3dgs_bwd_kernel<CDIM, float>),
                hipFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(shmem_size)
            );
            if(bs64_err != hipSuccess)
            {
                AT_ERROR(
                    "Failed to set maximum shared memory size (requested ",
                    shmem_size,
                    " bytes), try lowering tile_size. HIP Error: ",
                    hipGetErrorString(bs64_err)
                );
            }
            rasterize_bs64_to_pixels_3dgs_bwd_kernel<CDIM, float>
                <<<grid, threads, shmem_size, GET_CURRENT_STREAM()>>>(
                    I,
                    N,
                    n_isects,
                    packed,
                    reinterpret_cast<const vec2 *>(means2d.const_data_ptr<float>()),
                    reinterpret_cast<const vec3 *>(conics.const_data_ptr<float>()),
                    colors.const_data_ptr<float>(),
                    opacities.const_data_ptr<float>(),
                    backgrounds.has_value() ? backgrounds.value().const_data_ptr<float>() : nullptr,
                    masks.has_value() ? masks.value().const_data_ptr<bool>() : nullptr,
                    image_width,
                    image_height,
                    tile_size,
                    tile_width,
                    tile_height,
                    0,
                    tile_offsets.const_data_ptr<int64_t>(),
                    flatten_ids.const_data_ptr<int32_t>(),
                    render_alphas.const_data_ptr<float>(),
                    last_ids.const_data_ptr<int32_t>(),
                    v_render_colors.const_data_ptr<float>(),
                    v_render_alphas.const_data_ptr<float>(),
                    v_means2d_abs.has_value() ? reinterpret_cast<vec2 *>(v_means2d_abs.value().data_ptr<float>())
                                              : nullptr,
                    reinterpret_cast<vec2 *>(v_means2d.data_ptr<float>()),
                    reinterpret_cast<vec3 *>(v_conics.data_ptr<float>()),
                    v_colors.data_ptr<float>(),
                    v_opacities.data_ptr<float>(),
                    bs64_max_batch_size
                );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
#    endif

#    if GSPLAT_ROCM_BS32_MULTITILE_BWD
        if constexpr(CDIM <= GSPLAT_BS32_MULTITILE_MAXCDIM)
        {
            if(tile_size == 8)
            {
                launch_bs32_multitile_3dgs_bwd<CDIM>(
                    I,
                    N,
                    n_isects,
                    packed,
                    means2d,
                    conics,
                    colors,
                    opacities,
                    backgrounds,
                    masks,
                    image_width,
                    image_height,
                    tile_width,
                    tile_height,
                    0,
                    n_tiles,
                    tile_offsets,
                    flatten_ids,
                    render_alphas,
                    last_ids,
                    v_render_colors,
                    v_render_alphas,
                    v_means2d_abs,
                    v_means2d,
                    v_conics,
                    v_colors,
                    v_opacities,
                    GET_CURRENT_STREAM()
                );
                return;
            }
        }
#    endif

#    ifndef USE_ROCM
        if(cudaFuncSetAttribute(
               rasterize_to_pixels_3dgs_bwd_kernel<CDIM, float>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size
           )
           != cudaSuccess)
        {
            AT_ERROR(
                "Failed to set maximum shared memory size (requested ", shmem_size, " bytes), try lowering tile_size."
            );
        }
#    else
        hipError_t err = hipFuncSetAttribute(
            reinterpret_cast<void *>(rasterize_to_pixels_3dgs_bwd_kernel<CDIM, float>),
            hipFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shmem_size)
        );
        if(err != hipSuccess)
        {
            AT_ERROR(
                "Failed to set maximum shared memory size (requested ",
                shmem_size,
                " bytes), try lowering tile_size. HIP Error: ",
                hipGetErrorString(err)
            );
        }
#    endif

        rasterize_to_pixels_3dgs_bwd_kernel<CDIM, float>
            <<<grid, threads, shmem_size, GET_CURRENT_STREAM()>>>(
                I,
                N,
                n_isects,
                packed,
                reinterpret_cast<const vec2 *>(means2d.const_data_ptr<float>()),
                reinterpret_cast<const vec3 *>(conics.const_data_ptr<float>()),
                colors.const_data_ptr<float>(),
                opacities.const_data_ptr<float>(),
                backgrounds.has_value() ? backgrounds.value().const_data_ptr<float>() : nullptr,
                masks.has_value() ? masks.value().const_data_ptr<bool>() : nullptr,
                image_width,
                image_height,
                tile_size,
                tile_width,
                tile_height,
                0,
                tile_offsets.const_data_ptr<int64_t>(),
                flatten_ids.const_data_ptr<int32_t>(),
                render_alphas.const_data_ptr<float>(),
                last_ids.const_data_ptr<int32_t>(),
                v_render_colors.const_data_ptr<float>(),
                v_render_alphas.const_data_ptr<float>(),
                v_means2d_abs.has_value() ? reinterpret_cast<vec2 *>(v_means2d_abs.value().data_ptr<float>()) : nullptr,
                reinterpret_cast<vec2 *>(v_means2d.data_ptr<float>()),
                reinterpret_cast<vec3 *>(v_conics.data_ptr<float>()),
                v_colors.data_ptr<float>(),
                v_opacities.data_ptr<float>()
            );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    const bool dispatched = dispatch::dispatch(SupportedChannels{channels}, std::move(launch_kernel));
    TORCH_CHECK(dispatched, "dispatch failed: no matching compile-time instantiation for runtime parameters");
}

void launch_rasterize_to_pixels_3dgs_bwd_kernels(
    // Gaussian parameters
    const at::Tensor means2d,                   // [..., N, 2] or [nnz, 2]
    const at::Tensor conics,                    // [..., N, 3] or [nnz, 3]
    const at::Tensor colors,                    // [..., N, 3] or [nnz, 3]
    const at::Tensor opacities,                 // [..., N] or [nnz]
    const at::optional<at::Tensor> backgrounds, // [..., 3]
    const at::optional<at::Tensor> masks,       // [..., tile_height, tile_width]
    // image size
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    // intersections
    const at::Tensor tile_offsets, // [..., tile_height, tile_width]
    const at::Tensor flatten_ids,  // [n_isects]
    // forward outputs
    const at::Tensor render_alphas, // [..., image_height, image_width, 1]
    const at::Tensor last_ids,      // [..., image_height, image_width]
    // gradients of outputs
    const at::Tensor v_render_colors, // [..., image_height, image_width, 3]
    const at::Tensor v_render_alphas, // [..., image_height, image_width, 1]
    // outputs
    at::optional<at::Tensor> v_means2d_abs, // [..., N, 2] or [nnz, 2]
    at::Tensor v_means2d,                   // [..., N, 2] or [nnz, 2]
    at::Tensor v_conics,                    // [..., N, 3] or [nnz, 3]
    at::Tensor v_colors,                    // [..., N, 3] or [nnz, 3]
    at::Tensor v_opacities                  // [..., N] or [nnz]
)
{
    bool packed = means2d.dim() == 2;

    uint32_t N           = packed ? 0 : means2d.size(-2);
    uint32_t I           = render_alphas.numel() / (image_height * image_width);
    uint32_t tile_height = tile_offsets.size(-2);
    uint32_t tile_width  = tile_offsets.size(-1);
    int64_t n_isects     = flatten_ids.size(0);
    uint32_t n_tiles     = I * tile_height * tile_width;

    dim3 threads = {tile_size, tile_size, 1};

    if(n_isects == 0)
    {
        return;
    }

    const int32_t channels = colors.size(-1);
    TORCH_CHECK_VALUE(
        SupportedChannels::contains(channels),
        "Unsupported number of color channels: ",
        channels,
        ". To add support, rebuild gsplat with this channel count included "
        "in -DGSPLAT_NUM_CHANNELS=... (see gsplat/cuda/csrc/Config.h)."
    );

    auto launch_kernels = [&]<typename ChannelsT>()
    {
        constexpr uint32_t CDIM = ChannelsT::value;

#    if USE_ROCM
        const uint32_t block_size = tile_size * tile_size;
        const uint32_t warps_per_block = (block_size + GSPLAT_WARP_SIZE - 1) / GSPLAT_WARP_SIZE;
        std::size_t warp_scratch_bytes
            = warps_per_block * sizeof(typename rocprim::warp_reduce<float, GSPLAT_WARP_SIZE>::storage_type);
        int64_t shmem_size = tile_size
                           * tile_size
                           * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3) + sizeof(float) * CDIM)
                           + warp_scratch_bytes;
#    else
        int64_t shmem_size
            = tile_size * tile_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3) + sizeof(float) * CDIM);
#    endif
#    if GSPLAT_ROCM_BS64_BWD
        uint32_t bs64_max_batch_size = 0;
        const bool use_bs64          = rocm_use_bs64_bwd<CDIM>(tile_size, bs64_max_batch_size, shmem_size);
#    endif

        for(const auto device_id: c10::irange(c10::cuda::device_count()))
        {
            C10_CUDA_CHECK(cudaSetDevice(device_id));
#    ifndef USE_ROCM
            if(cudaFuncSetAttribute(
                   rasterize_to_pixels_3dgs_bwd_kernel<CDIM, float>,
                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                   shmem_size
               )
               != cudaSuccess)
            {
                AT_ERROR(
                    "Failed to set maximum shared memory size (requested ",
                    shmem_size,
                    " bytes), try lowering tile_size."
                );
            }
#    else
            hipError_t err = hipFuncSetAttribute(
#        if GSPLAT_ROCM_BS64_BWD
                use_bs64 ? reinterpret_cast<void *>(rasterize_bs64_to_pixels_3dgs_bwd_kernel<CDIM, float>)
                         : reinterpret_cast<void *>(rasterize_to_pixels_3dgs_bwd_kernel<CDIM, float>),
#        else
                reinterpret_cast<void *>(rasterize_to_pixels_3dgs_bwd_kernel<CDIM, float>),
#        endif
                hipFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(shmem_size)
            );
            if(err != hipSuccess)
            {
                AT_ERROR(
                    "Failed to set maximum shared memory size (requested ",
                    shmem_size,
                    " bytes), try lowering tile_size. HIP Error: ",
                    hipGetErrorString(err)
                );
            }
#    endif
            auto stream = GET_CURRENT_STREAM();

            int64_t block_offset, block_count;
            std::tie(block_offset, block_count) = chunk(n_tiles, device_id);
            if(block_count > 0)
            {
                dim3 grid = {static_cast<uint32_t>(block_count), 1, 1};
#    if GSPLAT_ROCM_BS64_BWD
                if(use_bs64)
                {
                    rasterize_bs64_to_pixels_3dgs_bwd_kernel<CDIM, float><<<grid, threads, shmem_size, stream>>>(
                        I,
                        N,
                        n_isects,
                        packed,
                        reinterpret_cast<const vec2 *>(means2d.const_data_ptr<float>()),
                        reinterpret_cast<const vec3 *>(conics.const_data_ptr<float>()),
                        colors.const_data_ptr<float>(),
                        opacities.const_data_ptr<float>(),
                        backgrounds.has_value() ? backgrounds.value().const_data_ptr<float>() : nullptr,
                        masks.has_value() ? masks.value().const_data_ptr<bool>() : nullptr,
                        image_width,
                        image_height,
                        tile_size,
                        tile_width,
                        tile_height,
                        block_offset,
                        tile_offsets.const_data_ptr<int64_t>(),
                        flatten_ids.const_data_ptr<int32_t>(),
                        render_alphas.const_data_ptr<float>(),
                        last_ids.const_data_ptr<int32_t>(),
                        v_render_colors.const_data_ptr<float>(),
                        v_render_alphas.const_data_ptr<float>(),
                        v_means2d_abs.has_value() ? reinterpret_cast<vec2 *>(v_means2d_abs.value().data_ptr<float>())
                                                  : nullptr,
                        reinterpret_cast<vec2 *>(v_means2d.data_ptr<float>()),
                        reinterpret_cast<vec3 *>(v_conics.data_ptr<float>()),
                        v_colors.data_ptr<float>(),
                        v_opacities.data_ptr<float>(),
                        bs64_max_batch_size
                    );
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    continue;
                }
#    endif
#    if GSPLAT_ROCM_BS32_MULTITILE_BWD
                if constexpr(CDIM <= GSPLAT_BS32_MULTITILE_MAXCDIM)
                {
                    if(tile_size == 8)
                    {
                        launch_bs32_multitile_3dgs_bwd<CDIM>(
                            I,
                            N,
                            n_isects,
                            packed,
                            means2d,
                            conics,
                            colors,
                            opacities,
                            backgrounds,
                            masks,
                            image_width,
                            image_height,
                            tile_width,
                            tile_height,
                            static_cast<uint32_t>(block_offset),
                            static_cast<uint32_t>(block_count),
                            tile_offsets,
                            flatten_ids,
                            render_alphas,
                            last_ids,
                            v_render_colors,
                            v_render_alphas,
                            v_means2d_abs,
                            v_means2d,
                            v_conics,
                            v_colors,
                            v_opacities,
                            stream
                        );
                        continue;
                    }
                }
#    endif
                rasterize_to_pixels_3dgs_bwd_kernel<CDIM, float><<<grid, threads, shmem_size, stream>>>(
                    I,
                    N,
                    n_isects,
                    packed,
                    reinterpret_cast<const vec2 *>(means2d.const_data_ptr<float>()),
                    reinterpret_cast<const vec3 *>(conics.const_data_ptr<float>()),
                    colors.const_data_ptr<float>(),
                    opacities.const_data_ptr<float>(),
                    backgrounds.has_value() ? backgrounds.value().const_data_ptr<float>() : nullptr,
                    masks.has_value() ? masks.value().const_data_ptr<bool>() : nullptr,
                    image_width,
                    image_height,
                    tile_size,
                    tile_width,
                    tile_height,
                    block_offset,
                    tile_offsets.const_data_ptr<int64_t>(),
                    flatten_ids.const_data_ptr<int32_t>(),
                    render_alphas.const_data_ptr<float>(),
                    last_ids.const_data_ptr<int32_t>(),
                    v_render_colors.const_data_ptr<float>(),
                    v_render_alphas.const_data_ptr<float>(),
                    v_means2d_abs.has_value() ? reinterpret_cast<vec2 *>(v_means2d_abs.value().data_ptr<float>())
                                              : nullptr,
                    reinterpret_cast<vec2 *>(v_means2d.data_ptr<float>()),
                    reinterpret_cast<vec3 *>(v_conics.data_ptr<float>()),
                    v_colors.data_ptr<float>(),
                    v_opacities.data_ptr<float>()
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        }
    };
    const bool dispatched = dispatch::dispatch(SupportedChannels{channels}, std::move(launch_kernels));
    TORCH_CHECK(
        dispatched,
        "dispatch failed: no matching compile-time instantiation for runtime "
        "parameters"
    );

    merge_streams();
}
} // namespace gsplat

#endif
