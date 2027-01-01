// SPDX-License-Identifier: Apache-2.0
// Zero-LUT `L4G16M8-B128F-V2` (76 B/row) PLE n-gram gather + F32/BF16 decode kernel.
//
// Matches `davidtai/turbonax` `tools/quantize/quantize_ple_ngram.py` (`hint4v2`) and
// `quicksilver-ai/qwen4#327` `PleDecodeHint4v2S16D16Store` bit-for-bit (0-ULP).
//
// Launch: grid = ((num_rows + 3) / 4, 1, 1), block = (128, 1, 1) (4 warps/CTA, 1 warp/row).

#ifndef QWEN4_CUDA_HINT_PLE_V2_CU_INCLUDED
#define QWEN4_CUDA_HINT_PLE_V2_CU_INCLUDED

#include "hint_v2_decode.cuh"

namespace qwen4_hint {

template <typename OutT>
__device__ __forceinline__ void store_ple_4(OutT* dst, const float v[4]);

template <>
__device__ __forceinline__ void store_ple_4<float>(float* dst, const float v[4]) {
    *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
}

template <>
__device__ __forceinline__ void store_ple_4<__nv_bfloat16>(__nv_bfloat16* dst, const float v[4]) {
    const uint64_t b0 = static_cast<uint64_t>(f32_to_bf16_bits_rne(v[0]));
    const uint64_t b1 = static_cast<uint64_t>(f32_to_bf16_bits_rne(v[1]));
    const uint64_t b2 = static_cast<uint64_t>(f32_to_bf16_bits_rne(v[2]));
    const uint64_t b3 = static_cast<uint64_t>(f32_to_bf16_bits_rne(v[3]));
    *reinterpret_cast<uint64_t*>(dst) = b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);
}

template <typename OutT>
__device__ __forceinline__ void hint_ple_v2_gather_impl(
    const uint8_t* __restrict__ table_u8,
    const int64_t* __restrict__ row_ids,
    OutT* __restrict__ out,
    int num_rows
) {
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int r = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (r >= num_rows) return;

    const int64_t rid = row_ids[r];
    OutT* out_row = out + static_cast<size_t>(r) * kPleV2RowValues + lane * 4u;

    if (rid < 0) {
        const float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        store_ple_4<OutT>(out_row, z);
        return;
    }

    const uint8_t* row_ptr = table_u8 + static_cast<size_t>(rid) * kPleV2RowBytes;
    float row_scale = 0.0f;
    if (lane == 0u) {
        row_scale = load_f32_unaligned_le(row_ptr + 72u);
    }
    row_scale = __shfl_sync(0xFFFFFFFFu, row_scale, 0);

    float v[4];
    decode_ple_v2_4(row_ptr, lane, row_scale, v);
    store_ple_4<OutT>(out_row, v);
}

}  // namespace qwen4_hint

extern "C" __global__ void hint_ple_v2_gather_bf16_kernel(
    const uint8_t* __restrict__ table_u8,
    const int64_t* __restrict__ row_ids,
    __nv_bfloat16* __restrict__ out,
    int num_rows
) {
    qwen4_hint::hint_ple_v2_gather_impl<__nv_bfloat16>(table_u8, row_ids, out, num_rows);
}

extern "C" __global__ void hint_ple_v2_gather_f32_kernel(
    const uint8_t* __restrict__ table_u8,
    const int64_t* __restrict__ row_ids,
    float* __restrict__ out,
    int num_rows
) {
    qwen4_hint::hint_ple_v2_gather_impl<float>(table_u8, row_ids, out, num_rows);
}

// Decode packed 76-byte `L4G16M8-B128F-V2` rows already gathered on host (`num_rows = M * 16`)
// directly into BF16 `[M, 2048]`. Zeroes output when `row_scale == 0.0f` (matches `rid < 0`).
extern "C" __global__ void hint_ple_v2_decode_packed_bf16_kernel(
    const uint8_t* __restrict__ raw_rows,
    __nv_bfloat16* __restrict__ out,
    int num_rows
) {
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int r = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (r >= num_rows) return;

    const uint8_t* row_ptr = raw_rows + static_cast<size_t>(r) * qwen4_hint::kPleV2RowBytes;
    __nv_bfloat16* out_row = out + static_cast<size_t>(r) * qwen4_hint::kPleV2RowValues + lane * 4u;

    float row_scale = 0.0f;
    if (lane == 0u) {
        row_scale = qwen4_hint::load_f32_unaligned_le(row_ptr + 72u);
    }
    row_scale = __shfl_sync(0xFFFFFFFFu, row_scale, 0);
    if (row_scale == 0.0f) {
        const float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        qwen4_hint::store_ple_4<__nv_bfloat16>(out_row, z);
        return;
    }

    float v[4];
    qwen4_hint::decode_ple_v2_4(row_ptr, lane, row_scale, v);
    qwen4_hint::store_ple_4<__nv_bfloat16>(out_row, v);
}

#endif  // QWEN4_CUDA_HINT_PLE_V2_CU_INCLUDED
