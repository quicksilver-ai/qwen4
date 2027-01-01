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
__device__ __forceinline__ void load_act_8_f32(const InT* ptr, size_t off, float v[8]);

template <>
__device__ __forceinline__ void load_act_8_f32<float>(const float* ptr, size_t off, float v[8]) {
    const float4 a = *reinterpret_cast<const float4*>(ptr + off);
    const float4 b = *reinterpret_cast<const float4*>(ptr + off + 4u);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

template <>
__device__ __forceinline__ void load_act_8_f32<__nv_bfloat16>(const __nv_bfloat16* ptr, size_t off, float v[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(ptr) + off);
    v[0] = bf16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
    v[1] = bf16_bits_to_f32(static_cast<uint16_t>(u.x >> 16));
    v[2] = bf16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
    v[3] = bf16_bits_to_f32(static_cast<uint16_t>(u.y >> 16));
    v[4] = bf16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
    v[5] = bf16_bits_to_f32(static_cast<uint16_t>(u.z >> 16));
    v[6] = bf16_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
    v[7] = bf16_bits_to_f32(static_cast<uint16_t>(u.w >> 16));
}

template <>
__device__ __forceinline__ void load_act_8_f32<__half>(const __half* ptr, size_t off, float v[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(ptr) + off);
    v[0] = half_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
    v[1] = half_bits_to_f32(static_cast<uint16_t>(u.x >> 16));
    v[2] = half_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
    v[3] = half_bits_to_f32(static_cast<uint16_t>(u.y >> 16));
    v[4] = half_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
    v[5] = half_bits_to_f32(static_cast<uint16_t>(u.z >> 16));
    v[6] = half_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
    v[7] = half_bits_to_f32(static_cast<uint16_t>(u.w >> 16));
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
    pdl_wait();

    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(blk_k0) + lane * 8u;

    float v[8];
    load_act_8_f32<InT>(x_in, row_off, v);

    // Single-owner strict-IEEE H256 signed FWHT + NaN-propagating INT8 quantizer (#358 B8/N2).
    pdl_trigger();
    float* s_bm_ptr = (x_s_bm != nullptr) ? (x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(m)) : nullptr;
    float* s_rm_ptr = (x_s_rm != nullptr) ? (x_s_rm + static_cast<size_t>(m) * static_cast<size_t>(nb) + static_cast<size_t>(blk)) : nullptr;
    fwht256_quant_warp_store(v, blk_k0, lane, x_q + row_off, s_bm_ptr, s_rm_ptr);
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

extern "C" __global__ void hint_fwht256_quant_f16_kernel(
    const __half* __restrict__ x_in,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_s_bm,
    float* __restrict__ x_s_rm,
    int M,
    int K
) {
    qwen4_hint::hint_fwht256_quant_impl<__half>(x_in, x_q, x_s_bm, x_s_rm, M, K);
}

#endif  // QWEN4_CUDA_HINT_FWHT256_QUANT_CU_INCLUDED
