// SPDX-License-Identifier: Apache-2.0
// Strict-IEEE H256 signed FWHT + `I8-H256-B256F` activation quantizer (SM75+ / Blackwell).
//
// Rotates `[M, K]` activations (F32 or BF16) by `H256` (`splitmix64` sign flip,
// 8 radix-2 butterfly stages, `0x3D800000` `1/16` scale) and quantizes every 256-value
// block to symmetric `int8_t` in `[-127, 127]` with exact `max(amax / 127.0f, 1e-20f)`,
// IEEE `1.0f / s` (`__fdiv_rn`), and round-to-nearest-even (`__float2int_rn`).
//
// Writes:
//   - `x_q`    : `int8_t [M, K]` row-major
//   - `x_s_bm` : optional `float [K/256, M]` block-major scales (pass `nullptr` to skip)
//   - `x_s_rm` : optional `float [M, K/256]` row-major scales   (pass `nullptr` to skip)

#ifndef QWEN4_CUDA_HINT_FWHT256_QUANT_CU_INCLUDED
#define QWEN4_CUDA_HINT_FWHT256_QUANT_CU_INCLUDED

#include "hint_v2_decode.cuh"

namespace qwen4_hint {

constexpr int kFwhtWarpsPerCta = 4;

template <typename InT>
__device__ __forceinline__ float load_act_f32(const InT* ptr, size_t idx);

template <>
__device__ __forceinline__ float load_act_f32<float>(const float* ptr, size_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_act_f32<__nv_bfloat16>(const __nv_bfloat16* ptr, size_t idx) {
    const uint16_t* u = reinterpret_cast<const uint16_t*>(ptr);
    return bf16_bits_to_f32(u[idx]);
}

template <typename InT>
__device__ __forceinline__ void hint_fwht256_quant_impl(
    const InT* __restrict__ x_in,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_s_bm,
    float* __restrict__ x_s_rm,
    int M,
    int K
) {
    const int nb = K >> 8;
    const int blk = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const uint32_t lane = threadIdx.x;
    const int m = static_cast<int>(blockIdx.y) * kFwhtWarpsPerCta + warp_id;

    if (blk >= nb || m >= M) return;

    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(blk_k0) + lane * 8u;

    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        v[r] = load_act_f32<InT>(x_in, row_off + static_cast<size_t>(r));
    }

    // Exact H256 signed Walsh-Hadamard rotation (`hint8.md`).
    fwht_h256_warp(v, blk_k0, lane);

    // Block amax across all 256 values (32 lanes x 8 values).
    float amax = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        amax = fmaxf(amax, fabsf(v[r]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    // Exact IEEE scale + reciprocal (`hint8.md`: precise::divide + 0x1E3CE508 floor).
    const float floor_s = uint_bits_to_f32(kScaleFloorBits);
    const float s = fmaxf(ieee_div_rn(amax, 127.0f), floor_s);
    const float inv = ieee_div_rn(1.0f, s);

    int8_t q[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int32_t qi = __float2int_rn(ieee_mul_rn(v[r], inv));
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        q[r] = static_cast<int8_t>(qi);
    }

    int2 packed;
    packed.x = pack_i8x4(q[0], q[1], q[2], q[3]);
    packed.y = pack_i8x4(q[4], q[5], q[6], q[7]);
    *reinterpret_cast<int2*>(x_q + row_off) = packed;

    if (lane == 0u) {
        if (x_s_bm != nullptr) {
            x_s_bm[static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(m)] = s;
        }
        if (x_s_rm != nullptr) {
            x_s_rm[static_cast<size_t>(m) * static_cast<size_t>(nb) + static_cast<size_t>(blk)] = s;
        }
    }
}

}  // namespace qwen4_hint

extern "C" __global__ void hint_fwht256_quant_f32_kernel(
    const float* __restrict__ x_in,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_s_bm,
    float* __restrict__ x_s_rm,
    int M,
    int K
) {
    qwen4_hint::hint_fwht256_quant_impl<float>(x_in, x_q, x_s_bm, x_s_rm, M, K);
}

extern "C" __global__ void hint_fwht256_quant_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_s_bm,
    float* __restrict__ x_s_rm,
    int M,
    int K
) {
    qwen4_hint::hint_fwht256_quant_impl<__nv_bfloat16>(x_in, x_q, x_s_bm, x_s_rm, M, K);
}

#endif  // QWEN4_CUDA_HINT_FWHT256_QUANT_CU_INCLUDED
