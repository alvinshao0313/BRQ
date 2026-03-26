/*
 * Copyright (C) 2025 Roberto L. Castro (Roberto.LopezCastro@ist.ac.at). All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#ifndef QUTLASS_DISABLE_PYBIND
#include <torch/extension.h>
#endif

#include "fused_quantize_host.h"

namespace QUTLASS {
namespace {

__device__ inline uint32_t fp32_vec_to_e2m1(float* array) {
    uint32_t val;
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        ".reg .b8 byte1;\n"
        ".reg .b8 byte2;\n"
        ".reg .b8 byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
        "}"
        : "=r"(val)
        : "f"(array[0]), "f"(array[1]), "f"(array[2]), "f"(array[3]),
          "f"(array[4]), "f"(array[5]), "f"(array[6]), "f"(array[7]));
    return val;
}

__global__ void fused_quantize_mx_no_transform_absmax_kernel(
    const __nv_bfloat16* __restrict__ a_ptr,
    uint32_t* __restrict__ out_q_ptr,
    uint8_t* __restrict__ out_sf_ptr,
    int rows,
    int cols,
    int padded_rows,
    int padded_cols
) {
    constexpr int group_size = 32;
    constexpr int threads_per_group = 4;
    constexpr int groups_per_iteration = 64;
    constexpr int groups_per_block = 128;
    constexpr int smem_stride = 40;

    __shared__ float tile[groups_per_iteration * smem_stride];

    const int subgroup_id = threadIdx.x / threads_per_group;
    const int lane_in_group = threadIdx.x % threads_per_group;
    const int valid_col_tiles = cols / group_size;

    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int work_idx = blockIdx.x * groups_per_block + iter * groups_per_iteration + subgroup_id;
        const int row = work_idx / padded_cols;
        const int tile_col = work_idx % padded_cols;
        const bool valid = row < rows && tile_col < valid_col_tiles;
        float* smem_row = tile + subgroup_id * smem_stride;

        float4 frag0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 frag1 = make_float4(0.f, 0.f, 0.f, 0.f);

        if (valid) {
            const int col_base = row * cols + tile_col * group_size + lane_in_group * 8;
            const __nv_bfloat162* pair_ptr = reinterpret_cast<const __nv_bfloat162*>(a_ptr + col_base);
            const __nv_bfloat162 pair0 = pair_ptr[0];
            const __nv_bfloat162 pair1 = pair_ptr[1];
            const __nv_bfloat162 pair2 = pair_ptr[2];
            const __nv_bfloat162 pair3 = pair_ptr[3];
            frag0 = make_float4(
                __low2float(pair0),
                __high2float(pair0),
                __low2float(pair1),
                __high2float(pair1)
            );
            frag1 = make_float4(
                __low2float(pair2),
                __high2float(pair2),
                __low2float(pair3),
                __high2float(pair3)
            );
        }

        reinterpret_cast<float4*>(smem_row)[lane_in_group * 2] = frag0;
        reinterpret_cast<float4*>(smem_row)[lane_in_group * 2 + 1] = frag1;
        __syncthreads();

        if (lane_in_group == 0 && row < padded_rows) {
            uint8_t scale_byte = 0;
            if (valid) {
                float abs_max = 0.f;
                #pragma unroll
                for (int i = 0; i < 32; ++i) {
                    const float abs_val = fabsf(smem_row[i]);
                    if (abs_val > abs_max) {
                        abs_max = abs_val;
                    }
                }

                float scale = abs_max + 1e-8f;
                reinterpret_cast<uint32_t&>(scale) = reinterpret_cast<uint32_t&>(scale) & 0x7f800000u;
                scale_byte = static_cast<uint8_t>(reinterpret_cast<uint32_t&>(scale) >> 23);
                const float inv_scale = scale > 0.0f ? (3.0f / scale) : 0.0f;

                uint32_t result_reg[4];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float pack_vals[8];
                    #pragma unroll
                    for (int z = 0; z < 8; ++z) {
                        pack_vals[z] = smem_row[w * 8 + z] * inv_scale;
                    }
                    result_reg[w] = fp32_vec_to_e2m1(pack_vals);
                }

                uint32_t* out_q_row = out_q_ptr + row * (cols / 8) + tile_col * 4;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    out_q_row[w] = result_reg[w];
                }
            }

            out_sf_ptr[row * padded_cols + tile_col] = scale_byte;
        }

        __syncthreads();
    }
}

}  // namespace

void fusedQuantizeMxNoTransformAbsMax_host(torch::Tensor& D,
                                           torch::Tensor& D_sf,
                                           torch::Tensor const& A) {
    const int rows = A.size(0);
    const int cols = A.size(1);
    const int padded_rows = D_sf.size(0);
    const int padded_cols = D_sf.size(1);

    const at::cuda::OptionalCUDAGuard device_guard(device_of(A));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(A.device().index());

    dim3 block(256);
    dim3 grid((padded_rows * padded_cols + 128 - 1) / 128);

    fused_quantize_mx_no_transform_absmax_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(A.data_ptr()),
        reinterpret_cast<uint32_t*>(D.data_ptr()),
        reinterpret_cast<uint8_t*>(D_sf.data_ptr()),
        rows,
        cols,
        padded_rows,
        padded_cols
    );
}

}  // namespace QUTLASS
