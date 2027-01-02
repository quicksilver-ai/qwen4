// SPDX-License-Identifier: Apache-2.0
// Width-parameterized HINT2–HINT8 v2 grouped MoE expert kernels (SM75+ universal WMMA INT8,
// SM80+/Blackwell `mma.sync.m16n8k32` INT8, and CUDA-Graph-capturable `__dp4a` GEMV).
//
// Supports uniform AND mixed `--down-bits` packs (e.g. HINT4 gate_up + HINT2 down, or
// HINT5 gate_up + HINT3 down) via explicit width instantiations for Bits in {2, 3, 4, 5, 6, 8}.
//
// ONE parameterized core per job (`template<int Bits, typename OutT>`):
//   1. `hint_moe_gemv_impl`     : M = 1..16 decode/verify grouped MoE (`__dp4a`, exact B256F fold)
//   2. `hint_moe_gemm_wmma_impl`: M >= 16 universal SM75+ `nvcuda::wmma` INT8 16x16x16 grouped MoE
//   3. `hint_moe_gemm_tc_impl`  : M >= 16 SM80+/Blackwell `mma.sync.m16n8k32` INT8 grouped MoE
//                                 (delegates to universal WMMA on SM75)
//
// Routed expert bank tensor layouts (`hint-v2.md`, SSD-streaming aligned):
//   - `w_codes`  : `uint8_t [E, N, (K/256) * code_bytes_per_block]` (or `int8_t [E, N, K]` for Bits==8)
//   - `w_mscales`: `uint8_t [E, N, (K/256) * mscales_bytes_per_block]` (row-major, null for Bits==8)
//   - `w_scales` : `float   [E, N, K/256]` (row-major per expert & row)
//   - `x_q`      : `int8_t  [num_x_rows, K]`
//   - `x_s`      : `float` indexed as `x_s[xr * x_s_stride_row + g * x_s_stride_blk]`
//                  (supports BOTH block-major `[nb, M]` with `(1, M)` and row-major `[M, nb]` with `(nb, 1)`)

#ifndef QWEN4_CUDA_HINT_MOE_CU_INCLUDED
#define QWEN4_CUDA_HINT_MOE_CU_INCLUDED

#include <mma.h>
#include "hint_v2_decode.cuh"

namespace qwen4_hint {

// ----------------------------------------------------------------------------
// 1. Decode/Verify Grouped MoE GEMV core (M = 1..16, CUDA Graph capturable).
// ----------------------------------------------------------------------------
// Launch: grid = ((N + 3) / 4, num_pairs, 1), block = (128, 1, 1).
// `x_row_ids`: optional `[num_pairs]` mapping pair `p -> activation row` (nullptr => identity `p`).

template <int Bits, typename OutT>
__device__ __forceinline__ void hint_moe_gemv_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ x_row_ids,
    OutT* __restrict__ y,
    int num_pairs,
    int N,
    int K,
    int x_s_stride_row,
    int x_s_stride_blk
) {
    using P = HintV2Params<Bits>;
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int n = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int p = static_cast<int>(blockIdx.y);
    if (p >= num_pairs || n >= N) return;

    const uint32_t lut2_reg = (Bits == 2)
        ? static_cast<uint32_t>(pack_i8x4(
              decode_level<2>(0u, lane), decode_level<2>(1u, lane),
              decode_level<2>(2u, lane), decode_level<2>(3u, lane)))
        : 0u;

    const int e = expert_ids[p];
    if (e < 0) {
        if (lane == 0u) {
            y[static_cast<size_t>(p) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                convert_out_rn<OutT>(0.0f);
        }
        return;
    }

    const int xr = (x_row_ids != nullptr) ? x_row_ids[p] : p;
    const int nb = K >> 8;

    const size_t row_idx = static_cast<size_t>(e) * static_cast<size_t>(N) + static_cast<size_t>(n);
    const size_t w_code_row_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_ms_row_stride   = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const uint8_t* w_codes_row = w_codes + row_idx * w_code_row_stride;
    const uint8_t* w_ms_row = (Bits == 8) ? nullptr : (w_mscales + row_idx * w_ms_row_stride);
    const float* w_sc_row = w_scales + row_idx * static_cast<size_t>(nb);
    const int8_t* x_row = x_q + static_cast<size_t>(xr) * static_cast<size_t>(K);

    float acc = 0.0f;
    for (int g = 0; g < nb; ++g) {
        int32_t w0, w1;
        if constexpr (Bits == 4) {
            const uint8_t* cb = w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block;
            const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
            const uint32_t sel = static_cast<uint32_t>(mb[lane >> 1]);
            const uint32_t pk = *reinterpret_cast<const uint32_t*>(cb + lane * 4u);
            const uint4 tbl = kHint4Lut[sel];
            w0 = dec4_prmt_asm(tbl, pk & 0xFFFFu);
            w1 = dec4_prmt_asm(tbl, pk >> 16);
        } else if constexpr (Bits == 2) {
            const uint8_t* cb = w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block;
            const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
            const uint32_t g16 = lane >> 1;
            const uint32_t lo_byte = static_cast<uint32_t>(mb[g16]);
            const uint32_t hi_byte = static_cast<uint32_t>(mb[16u + (g16 >> 2)]);
            const uint32_t sh = (g16 & 3u) * 2u;
            const uint32_t sel = ((lane & 1u) == 0u)
                ? ((lo_byte & 0xFu) | (((hi_byte >> sh) & 1u) << 4))
                : ((lo_byte >> 4)   | (((hi_byte >> (sh + 1u)) & 1u) << 4));
            const uint32_t tbl = __shfl_sync(0xFFFFFFFFu, lut2_reg, sel);
            const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(cb + 4u * g16);
            const uint32_t b0 = ((lane & 1u) == 0u) ? ((raw4 >>  0) & 0xFFu) : ((raw4 >>  8) & 0xFFu);
            const uint32_t b1 = ((lane & 1u) == 0u) ? ((raw4 >> 16) & 0xFFu) : ((raw4 >> 24) & 0xFFu);
            auto dec4 = [](uint32_t t, uint32_t b) -> int32_t {
                const uint32_t s = ((b >> 0) & 3u) | (((b >> 2) & 3u) << 4) | (((b >> 4) & 3u) << 8) | (((b >> 6) & 3u) << 12);
                return static_cast<int32_t>(__byte_perm(t, 0u, s));
            };
            w0 = dec4(tbl, b0);
            w1 = dec4(tbl, b1);
        } else {
            unpack_group8_i32x2<Bits>(
                w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block,
                (Bits == 8) ? nullptr : (w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block),
                lane,
                w0,
                w1
            );
        }

        const int2 xv = *reinterpret_cast<const int2*>(x_row + (static_cast<size_t>(g) << 8) + lane * 8u);
        int32_t dot = __dp4a(xv.x, w0, 0);
        dot = __dp4a(xv.y, w1, dot);

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        if (lane == 0u) {
            const float xs = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) +
                                 static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)];
            const float ws = w_sc_row[g];
            acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs, ws), acc);
        }
    }

    if (lane == 0u) {
        y[static_cast<size_t>(p) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
            convert_out_rn<OutT>(acc);
    }
}

// ----------------------------------------------------------------------------
// 1b. Expert-Deduplicating Grouped Decode/Verify MoE GEMV (M = 1..8, CUDA Graph).
// ----------------------------------------------------------------------------
// Groups the `num_pairs = T * 8 <= 64` (token, topk) pairs by unique expert ID so each
// unique expert's weights are loaded ONCE per verify round (saving 25–35% MoE DRAM BW
// at T = 4..8) while staying 0-ULP bit-exact with `hint_moe_gemv_impl`.
// Launch: grid = ((N + 3) / 4, max_groups, 1), block = (128, 1, 1), max_groups = T * 8 <= 64.

template <int Bits, typename OutT>
__device__ __forceinline__ void hint_moe_gemv_grouped_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ u_exp,
    const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_pair,
    const int32_t* __restrict__ u_count,
    OutT* __restrict__ y,
    int N,
    int K,
    int pair_shift,       // 3 for gate_up (xr = pair >> 3), 0 for down (xr = pair)
    int x_s_stride_row,
    int x_s_stride_blk
) {
    using P = HintV2Params<Bits>;
    __shared__ uint4 sLut4_buf[Bits == 4 ? 256 : 1];
    const bool use_slut4 = (Bits == 4 && K >= 1024);
    if constexpr (Bits == 4) {
        if (use_slut4) {
            for (int i = static_cast<int>(threadIdx.x); i < 256; i += static_cast<int>(blockDim.x)) {
                sLut4_buf[i] = kHint4Lut[i];
            }
        }
    }
    pdl_wait();
    if constexpr (Bits == 4) {
        if (use_slut4) __syncthreads();
    }
    const int grp = static_cast<int>(blockIdx.y);
    if (grp >= u_count[0]) return;

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int n = static_cast<int>(blockIdx.x) * n_warps + warp_id;
    if (n >= N) return;

    const int e = u_exp[grp];
    const int p0 = u_off[grp];
    const int p1 = u_off[grp + 1];
    const int cnt = p1 - p0;
    if (cnt <= 0) return;

    const uint32_t lut2_reg = (Bits == 2)
        ? static_cast<uint32_t>(pack_i8x4(
              decode_level<2>(0u, lane), decode_level<2>(1u, lane),
              decode_level<2>(2u, lane), decode_level<2>(3u, lane)))
        : 0u;

    const int nb = K >> 8;
    const size_t row_idx = static_cast<size_t>(e) * static_cast<size_t>(N) + static_cast<size_t>(n);
    const size_t w_code_row_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_ms_row_stride   = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const uint8_t* w_codes_row = w_codes + row_idx * w_code_row_stride;
    const uint8_t* w_ms_row = (Bits == 8) ? nullptr : (w_mscales + row_idx * w_ms_row_stride);
    const float* w_sc_row = w_scales + row_idx * static_cast<size_t>(nb);

    // Fast 16-lane 2-blocks-per-warp path for Bits in {2, 4, 8} when `nb` is even (`K=512` or `K=2048`):
    //   - `Bits == 8`: 128-bit `int4` (`LDG.E.128`) weight & activation loads!
    //   - `Bits == 4`: 64-bit `uint2` (`LDG.E.64`) + zero-conflict SMEM `s_lut4[sel]` (no `__constant__` serialization!)
    //   - `Bits == 2`: 32-bit `uint32_t` + register `lut2_reg` SWAR decode + 128-bit `int4` activation loads!
    if constexpr (Bits == 8 || Bits == 4 || Bits == 2) {
        if ((nb & 1) == 0) {
            const uint32_t sub_blk = lane >> 4;
            const uint32_t sub_lane = lane & 15u;

            auto load_w16 = [&](int g, int32_t& w0, int32_t& w1, int32_t& w2, int32_t& w3) __attribute__((always_inline)) {
                const uint8_t* cb = w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block;
                if constexpr (Bits == 8) {
                    const int4 wv = *reinterpret_cast<const int4*>(cb + sub_lane * 16u);
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                } else if constexpr (Bits == 4) {
                    const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
                    const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                    const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                    const uint2 pk = *reinterpret_cast<const uint2*>(cb + sub_lane * 8u);
                    const uint4 tbl = use_slut4 ? sLut4_buf[sel] : __ldg(&kHint4Lut[sel]);
                    w0 = dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                    w1 = dec4_prmt_asm(tbl, pk.x >> 16);
                    w2 = dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                    w3 = dec4_prmt_asm(tbl, pk.y >> 16);
                } else {
                    const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
                    const uint32_t lo4 = *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                    const uint32_t lo_byte = (lo4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                    const uint32_t hi4 = *reinterpret_cast<const uint32_t*>(mb + 16u);
                    const uint32_t hi_byte = (hi4 >> ((sub_lane >> 2) * 8u)) & 0xFFu;
                    const uint32_t sh = (sub_lane & 3u) * 2u;
                    const uint32_t sel0 = (lo_byte & 0xFu) | (((hi_byte >> sh) & 1u) << 4);
                    const uint32_t sel1 = (lo_byte >> 4)   | (((hi_byte >> (sh + 1u)) & 1u) << 4);
                    const uint32_t tbl0 = __shfl_sync(0xFFFFFFFFu, lut2_reg, sel0);
                    const uint32_t tbl1 = __shfl_sync(0xFFFFFFFFu, lut2_reg, sel1);
                    const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(cb + sub_lane * 4u);
                    // 12-op SWAR 2-byte-at-a-time bit scatter (0-ULP exact)
                    const uint32_t p0 = raw4 & 0x00FF00FFu;
                    const uint32_t t0 = (p0 & 0x000F000Fu) | ((p0 & 0x00F000F0u) << 4);
                    const uint32_t s0 = (t0 & 0x03030303u) | ((t0 & 0x0C0C0C0Cu) << 2);
                    const uint32_t p1 = (raw4 >> 8) & 0x00FF00FFu;
                    const uint32_t t1 = (p1 & 0x000F000Fu) | ((p1 & 0x00F000F0u) << 4);
                    const uint32_t s1 = (t1 & 0x03030303u) | ((t1 & 0x0C0C0C0Cu) << 2);
                    w0 = static_cast<int32_t>(__byte_perm(tbl0, 0u, s0));
                    w1 = static_cast<int32_t>(__byte_perm(tbl0, 0u, s0 >> 16));
                    w2 = static_cast<int32_t>(__byte_perm(tbl1, 0u, s1));
                    w3 = static_cast<int32_t>(__byte_perm(tbl1, 0u, s1 >> 16));
                }
            };

            if (cnt == 1) {
                const int pair = u_pair[p0];
                const int xr = pair >> pair_shift;
                const int8_t* x_row = x_q + static_cast<size_t>(xr) * static_cast<size_t>(K);
                float acc = 0.0f;
                for (int g = 0; g < nb; g += 2) {
                    const int gb = g + static_cast<int>(sub_blk);
                    int32_t w0, w1, w2, w3;
                    load_w16(gb, w0, w1, w2, w3);
                    const int4 xv = *reinterpret_cast<const int4*>(
                        x_row + (static_cast<size_t>(gb) << 8) + sub_lane * 16u
                    );
                    int32_t dot = __dp4a(xv.x, w0, 0);
                    dot = __dp4a(xv.y, w1, dot);
                    dot = __dp4a(xv.z, w2, dot);
                    dot = __dp4a(xv.w, w3, dot);
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                    }
                    const int32_t dot1 = __shfl_sync(0xFFFFFFFFu, dot, 16);
                    if (lane == 0u) {
                        const size_t xsb = static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row);
                        const float xs0 = x_s[xsb + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)];
                        acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs0, w_sc_row[g]), acc);
                        const float xs1 = x_s[xsb + static_cast<size_t>(g + 1) * static_cast<size_t>(x_s_stride_blk)];
                        acc = fmaf(static_cast<float>(dot1), ieee_mul_rn(xs1, w_sc_row[g + 1]), acc);
                    }
                }
                if (lane == 0u) {
                    y[static_cast<size_t>(pair) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                        convert_out_rn<OutT>(acc);
                }
                pdl_trigger();
                return;
            }

            if (cnt <= 8) {
                // Zero-stack-frame register-only pair/xrow broadcast via `__shfl_sync` (eliminates 64B stack frame!)
                const bool active_lane = (lane < static_cast<uint32_t>(cnt));
                const int my_pair = active_lane ? u_pair[p0 + static_cast<int>(lane)] : 0;
                const int my_xrow = my_pair >> pair_shift;
                const int xr0 = __shfl_sync(0xFFFFFFFFu, my_xrow, 0);
                const int xr1 = __shfl_sync(0xFFFFFFFFu, my_xrow, 1);
                const int xr2 = __shfl_sync(0xFFFFFFFFu, my_xrow, 2);
                const int xr3 = __shfl_sync(0xFFFFFFFFu, my_xrow, 3);
                const int xr4 = __shfl_sync(0xFFFFFFFFu, my_xrow, 4);
                const int xr5 = __shfl_sync(0xFFFFFFFFu, my_xrow, 5);
                const int xr6 = __shfl_sync(0xFFFFFFFFu, my_xrow, 6);
                const int xr7 = __shfl_sync(0xFFFFFFFFu, my_xrow, 7);
                const size_t my_xsb = active_lane
                    ? (static_cast<size_t>(my_xrow) * static_cast<size_t>(x_s_stride_row))
                    : 0u;
                float my_acc = 0.0f;

                if (cnt <= 4) {
                    const int xrs4[4] = { xr0, xr1, xr2, xr3 };
                    for (int g = 0; g < nb; g += 2) {
                        const int gb = g + static_cast<int>(sub_blk);
                        int32_t w0, w1, w2, w3;
                        load_w16(gb, w0, w1, w2, w3);
                        const size_t k_off = (static_cast<size_t>(gb) << 8) + sub_lane * 16u;

                        int32_t d[4] = { 0, 0, 0, 0 };
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (j < cnt) {
                                const int4 xv = *reinterpret_cast<const int4*>(
                                    x_q + static_cast<size_t>(xrs4[j]) * static_cast<size_t>(K) + k_off
                                );
                                int32_t dot = __dp4a(xv.x, w0, 0);
                                dot = __dp4a(xv.y, w1, dot);
                                dot = __dp4a(xv.z, w2, dot);
                                dot = __dp4a(xv.w, w3, dot);
                                d[j] = dot;
                            }
                        }
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) {
                            d[0] += __shfl_xor_sync(0xFFFFFFFFu, d[0], off);
                            d[1] += __shfl_xor_sync(0xFFFFFFFFu, d[1], off);
                            d[2] += __shfl_xor_sync(0xFFFFFFFFu, d[2], off);
                            d[3] += __shfl_xor_sync(0xFFFFFFFFu, d[3], off);
                        }
                        const int32_t sel_d = (sub_lane == 0u) ? d[0]
                                            : (sub_lane == 1u) ? d[1]
                                            : (sub_lane == 2u) ? d[2] : d[3];
                        const int32_t d1 = __shfl_sync(0xFFFFFFFFu, sel_d, lane | 16u);
                        if (active_lane) {
                            const float ws0 = w_sc_row[g];
                            const float ws1 = w_sc_row[g + 1];
                            const float xs0 = x_s[my_xsb + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)];
                            const float xs1 = x_s[my_xsb + static_cast<size_t>(g + 1) * static_cast<size_t>(x_s_stride_blk)];
                            my_acc = fmaf(static_cast<float>(sel_d), ieee_mul_rn(xs0, ws0), my_acc);
                            my_acc = fmaf(static_cast<float>(d1),    ieee_mul_rn(xs1, ws1), my_acc);
                        }
                    }
                } else {
                    const int xrs_lo[4] = { xr0, xr1, xr2, xr3 };
                    const int xrs_hi[4] = { xr4, xr5, xr6, xr7 };
                    for (int g = 0; g < nb; g += 2) {
                        const int gb = g + static_cast<int>(sub_blk);
                        int32_t w0, w1, w2, w3;
                        load_w16(gb, w0, w1, w2, w3);
                        const size_t k_off = (static_cast<size_t>(gb) << 8) + sub_lane * 16u;

                        int32_t d0[4], d1b[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int4 xv = *reinterpret_cast<const int4*>(
                                x_q + static_cast<size_t>(xrs_lo[j]) * static_cast<size_t>(K) + k_off
                            );
                            int32_t dot = __dp4a(xv.x, w0, 0);
                            dot = __dp4a(xv.y, w1, dot);
                            dot = __dp4a(xv.z, w2, dot);
                            dot = __dp4a(xv.w, w3, dot);
                            d0[j] = dot;
                        }
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (4 + j < cnt) {
                                const int4 xv = *reinterpret_cast<const int4*>(
                                    x_q + static_cast<size_t>(xrs_hi[j]) * static_cast<size_t>(K) + k_off
                                );
                                int32_t dot = __dp4a(xv.x, w0, 0);
                                dot = __dp4a(xv.y, w1, dot);
                                dot = __dp4a(xv.z, w2, dot);
                                dot = __dp4a(xv.w, w3, dot);
                                d1b[j] = dot;
                            } else {
                                d1b[j] = 0;
                            }
                        }
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) {
                            d0[0]  += __shfl_xor_sync(0xFFFFFFFFu, d0[0],  off);
                            d0[1]  += __shfl_xor_sync(0xFFFFFFFFu, d0[1],  off);
                            d0[2]  += __shfl_xor_sync(0xFFFFFFFFu, d0[2],  off);
                            d0[3]  += __shfl_xor_sync(0xFFFFFFFFu, d0[3],  off);
                            d1b[0] += __shfl_xor_sync(0xFFFFFFFFu, d1b[0], off);
                            d1b[1] += __shfl_xor_sync(0xFFFFFFFFu, d1b[1], off);
                            d1b[2] += __shfl_xor_sync(0xFFFFFFFFu, d1b[2], off);
                            d1b[3] += __shfl_xor_sync(0xFFFFFFFFu, d1b[3], off);
                        }
                        const int32_t sel_lo = (sub_lane == 0u) ? d0[0]
                                             : (sub_lane == 1u) ? d0[1]
                                             : (sub_lane == 2u) ? d0[2] : d0[3];
                        const int32_t sel_hi = (sub_lane == 4u) ? d1b[0]
                                             : (sub_lane == 5u) ? d1b[1]
                                             : (sub_lane == 6u) ? d1b[2] : d1b[3];
                        const int32_t sel_d = (sub_lane < 4u) ? sel_lo : sel_hi;
                        const int32_t d_hi = __shfl_sync(0xFFFFFFFFu, sel_d, lane | 16u);
                        if (active_lane) {
                            const float ws0 = w_sc_row[g];
                            const float ws1 = w_sc_row[g + 1];
                            const float xs0 = x_s[my_xsb + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)];
                            const float xs1 = x_s[my_xsb + static_cast<size_t>(g + 1) * static_cast<size_t>(x_s_stride_blk)];
                            my_acc = fmaf(static_cast<float>(sel_d), ieee_mul_rn(xs0, ws0), my_acc);
                            my_acc = fmaf(static_cast<float>(d_hi),  ieee_mul_rn(xs1, ws1), my_acc);
                        }
                    }
                }
                if (active_lane) {
                    y[static_cast<size_t>(my_pair) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                        convert_out_rn<OutT>(my_acc);
                }
                pdl_trigger();
                return;
            }
        }
    }

    auto load_w_block = [&](int g, int32_t& w0, int32_t& w1) __attribute__((always_inline)) {
        if constexpr (Bits == 4) {
            const uint8_t* cb = w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block;
            const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
            const uint32_t sel = static_cast<uint32_t>(mb[lane >> 1]);
            const uint32_t pk = *reinterpret_cast<const uint32_t*>(cb + lane * 4u);
            const uint4 tbl = __ldg(&kHint4Lut[sel]);
            w0 = dec4_prmt_asm(tbl, pk & 0xFFFFu);
            w1 = dec4_prmt_asm(tbl, pk >> 16);
        } else if constexpr (Bits == 2) {
            const uint8_t* cb = w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block;
            const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
            const uint32_t g16 = lane >> 1;
            const uint32_t lo_byte = static_cast<uint32_t>(mb[g16]);
            const uint32_t hi_byte = static_cast<uint32_t>(mb[16u + (g16 >> 2)]);
            const uint32_t sh = (g16 & 3u) * 2u;
            const uint32_t sel = ((lane & 1u) == 0u)
                ? ((lo_byte & 0xFu) | (((hi_byte >> sh) & 1u) << 4))
                : ((lo_byte >> 4)   | (((hi_byte >> (sh + 1u)) & 1u) << 4));
            const uint32_t tbl = __shfl_sync(0xFFFFFFFFu, lut2_reg, sel);
            const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(cb + 4u * g16);
            const uint32_t b0 = ((lane & 1u) == 0u) ? ((raw4 >>  0) & 0xFFu) : ((raw4 >>  8) & 0xFFu);
            const uint32_t b1 = ((lane & 1u) == 0u) ? ((raw4 >> 16) & 0xFFu) : ((raw4 >> 24) & 0xFFu);
            auto dec4 = [](uint32_t t, uint32_t b) -> int32_t {
                const uint32_t s = ((b >> 0) & 3u) | (((b >> 2) & 3u) << 4) | (((b >> 4) & 3u) << 8) | (((b >> 6) & 3u) << 12);
                return static_cast<int32_t>(__byte_perm(t, 0u, s));
            };
            w0 = dec4(tbl, b0);
            w1 = dec4(tbl, b1);
        } else {
            unpack_group8_i32x2<Bits>(
                w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block,
                (Bits == 8) ? nullptr : (w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block),
                lane,
                w0,
                w1
            );
        }
    };

    if (cnt == 1) {
        const int pair = u_pair[p0];
        const int xr = pair >> pair_shift;
        const int8_t* x_row = x_q + static_cast<size_t>(xr) * static_cast<size_t>(K);
        float acc = 0.0f;
        for (int g = 0; g < nb; ++g) {
            int32_t w0, w1;
            load_w_block(g, w0, w1);
            const int2 xv = *reinterpret_cast<const int2*>(x_row + (static_cast<size_t>(g) << 8) + lane * 8u);
            int32_t dot = __dp4a(xv.x, w0, 0);
            dot = __dp4a(xv.y, w1, dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            if (lane == 0u) {
                const float xs = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) +
                                     static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)];
                acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs, w_sc_row[g]), acc);
            }
        }
        if (lane == 0u) {
            y[static_cast<size_t>(pair) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                convert_out_rn<OutT>(acc);
        }
        pdl_trigger();
        return;
    }

    int pairs[8];
    int xrows[8];
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j] = 0.0f;
        if (j < cnt) {
            const int pr = u_pair[p0 + j];
            pairs[j] = pr;
            xrows[j] = pr >> pair_shift;
        } else {
            pairs[j] = 0;
            xrows[j] = 0;
        }
    }

    for (int g = 0; g < nb; ++g) {
        int32_t w0, w1;
        load_w_block(g, w0, w1);
        const float ws = (lane == 0u) ? w_sc_row[g] : 0.0f;
        const size_t k_off = (static_cast<size_t>(g) << 8) + lane * 8u;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < cnt) {
                const int xr = xrows[j];
                const int2 xv = *reinterpret_cast<const int2*>(
                    x_q + static_cast<size_t>(xr) * static_cast<size_t>(K) + k_off
                );
                int32_t dot = __dp4a(xv.x, w0, 0);
                dot = __dp4a(xv.y, w1, dot);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                if (lane == 0u) {
                    const float xs = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) +
                                         static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)];
                    acc[j] = fmaf(static_cast<float>(dot), ieee_mul_rn(xs, ws), acc[j]);
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < cnt) {
                y[static_cast<size_t>(pairs[j]) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                    convert_out_rn<OutT>(acc[j]);
            }
        }
    }
    pdl_trigger();
}

// ----------------------------------------------------------------------------
// 1c. SM80+/Blackwell INT8 Tensor Core Grouped Verify MoE (`cnt = 1..8+`, `mma.sync.m16n8k32`).
// ----------------------------------------------------------------------------
// High-occupancy coalesced load into tiny per-warp swizzled SMEM:
//   - W8/W4: `sW[2][1024]` (1 KiB/warp, 64 K-cols, ZERO `sLut4`, `__ldg(&kHint4Lut[sel])`!)
//   - W2:    `sW[2][2048]` (2 KiB/warp, 128 K-cols, 32B-sector coalesced!)
//   - W3/5/6: `sW[2][4096]` (4 KiB/warp, 256 K-cols)
// -> `ldmatrix.x4` -> `mma.sync.m16n8k32` with 0-ULP ascending B256F FMA fold!
// Launch: grid = ((N + 31) / 32, max_groups, 1), block = (64, 1, 1).

__device__ __forceinline__ int moe_vtc_swz64(int r, int col16) {
    return (r << 6) | ((col16 ^ ((r >> 1) & 3)) << 4);
}
__device__ __forceinline__ int moe_vtc_swz128(int r, int col16) {
    return (r << 7) | ((col16 ^ (r & 7)) << 4);
}
__device__ __forceinline__ int moe_vtc_swz256(int r, int col16) {
    return (r << 8) | ((col16 ^ (r & 7)) << 4);
}
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void moe_vtc_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
}
#endif

template <int Bits, typename OutT>
__device__ __forceinline__ void hint_moe_verify_tc_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ u_exp,
    const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_pair,
    const int32_t* __restrict__ u_count,
    OutT* __restrict__ y,
    int N,
    int K,
    int pair_shift,
    int x_s_stride_row,
    int x_s_stride_blk
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_mscales; (void)w_scales;
    (void)u_exp; (void)u_off; (void)u_pair; (void)u_count; (void)y;
    (void)N; (void)K; (void)pair_shift; (void)x_s_stride_row; (void)x_s_stride_blk;
#else
    using P = HintV2Params<Bits>;
    constexpr int SW_BYTES = (Bits == 8 || Bits == 4) ? 1024 : ((Bits == 2) ? 2048 : 4096);
    __shared__ alignas(16) int8_t sW[2][SW_BYTES];
    __shared__ int32_t s_pair[8];
    __shared__ int32_t s_xrow[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int grp_id = static_cast<int>(lane >> 2); // 0..7
    const int tig = static_cast<int>(lane & 3u);    // 0..3
    const int ld_r = static_cast<int>(lane & 15u);
    const int ld_c16 = static_cast<int>(lane >> 4);

    const uint32_t lut2_reg = (Bits == 2)
        ? static_cast<uint32_t>(pack_i8x4(
              decode_level<2>(0u, lane), decode_level<2>(1u, lane),
              decode_level<2>(2u, lane), decode_level<2>(3u, lane)))
        : 0u;

    pdl_wait();
    const int grp = static_cast<int>(blockIdx.y);
    if (grp >= u_count[0]) return;

    const int e = u_exp[grp];
    const int p0 = u_off[grp];
    const int p1 = u_off[grp + 1];
    const int cnt = p1 - p0;
    if (cnt <= 0) return;

    const int n_base = static_cast<int>(blockIdx.x) * 32 + warp_id * 16;
    const int n0_r = n_base + grp_id;
    const int n1_r = n0_r + 8;
    const bool ok0 = (n0_r < N);
    const bool ok1 = (n1_r < N);

    const int nb = K >> 8;
    const size_t exp_row_base = static_cast<size_t>(e) * static_cast<size_t>(N);
    const size_t w_c_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_m_stride = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const size_t ridx0 = exp_row_base + static_cast<size_t>(ok0 ? n0_r : 0);
    const size_t ridx1 = exp_row_base + static_cast<size_t>(ok1 ? n1_r : 0);
    const float* w_sc0 = w_scales + ridx0 * static_cast<size_t>(nb);
    const float* w_sc1 = w_scales + ridx1 * static_cast<size_t>(nb);
    int8_t* sW_warp = &sW[warp_id][0];

    const int m0 = 2 * tig;
    const int m1 = m0 + 1;

    for (int c0 = 0; c0 < cnt; c0 += 8) {
        const int c_cnt = (cnt - c0 < 8) ? (cnt - c0) : 8;
        if (tid < 8) {
            const int pr = (tid < c_cnt) ? u_pair[p0 + c0 + tid] : 0;
            s_pair[tid] = pr;
            s_xrow[tid] = pr >> pair_shift;
        }
        __syncthreads();

        const int xr0 = (m0 < c_cnt) ? s_xrow[m0] : 0;
        const int xr1 = (m1 < c_cnt) ? s_xrow[m1] : 0;
        const bool m_b_ok = (grp_id < c_cnt);
        const int8_t* x_b_row = x_q + (m_b_ok ? static_cast<size_t>(s_xrow[grp_id]) * static_cast<size_t>(K) : 0u);

        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int g = 0; g < nb; ++g) {
            int32_t c_blk[4] = { 0, 0, 0, 0 };
            const size_t k_blk = static_cast<size_t>(g) << 8;
            const size_t g_c_off = static_cast<size_t>(g) * P::code_bytes_per_block;
            const size_t g_m_off = static_cast<size_t>(g) * P::mscales_bytes_per_block;

            if constexpr (Bits == 8 || Bits == 4) {
                const uint8_t* cb0 = ok0 ? (w_codes + ridx0 * w_c_stride + g_c_off) : nullptr;
                const uint8_t* cb1 = ok1 ? (w_codes + ridx1 * w_c_stride + g_c_off) : nullptr;
                const uint8_t* mb0 = (Bits == 4 && ok0) ? (w_mscales + ridx0 * w_m_stride + g_m_off) : nullptr;
                const uint8_t* mb1 = (Bits == 4 && ok1) ? (w_mscales + ridx1 * w_m_stride + g_m_off) : nullptr;

                #pragma unroll
                for (int q64 = 0; q64 < 4; ++q64) {
                    int4 wv0 = make_int4(0, 0, 0, 0);
                    int4 wv1 = make_int4(0, 0, 0, 0);
                    if constexpr (Bits == 8) {
                        if (ok0) wv0 = *reinterpret_cast<const int4*>(cb0 + q64 * 64 + tig * 16);
                        if (ok1) wv1 = *reinterpret_cast<const int4*>(cb1 + q64 * 64 + tig * 16);
                    } else {
                        if (ok0) {
                            const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb0 + q64 * 4);
                            const uint32_t sel = (ms4 >> (tig * 8)) & 0xFFu;
                            const uint2 pk = *reinterpret_cast<const uint2*>(cb0 + q64 * 32 + tig * 8);
                            const uint4 tbl = __ldg(&kHint4Lut[sel]);
                            wv0.x = dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                            wv0.y = dec4_prmt_asm(tbl, pk.x >> 16);
                            wv0.z = dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                            wv0.w = dec4_prmt_asm(tbl, pk.y >> 16);
                        }
                        if (ok1) {
                            const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb1 + q64 * 4);
                            const uint32_t sel = (ms4 >> (tig * 8)) & 0xFFu;
                            const uint2 pk = *reinterpret_cast<const uint2*>(cb1 + q64 * 32 + tig * 8);
                            const uint4 tbl = __ldg(&kHint4Lut[sel]);
                            wv1.x = dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                            wv1.y = dec4_prmt_asm(tbl, pk.x >> 16);
                            wv1.z = dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                            wv1.w = dec4_prmt_asm(tbl, pk.y >> 16);
                        }
                    }
                    *reinterpret_cast<int4*>(sW_warp + moe_vtc_swz64(grp_id, tig)) = wv0;
                    *reinterpret_cast<int4*>(sW_warp + moe_vtc_swz64(grp_id + 8, tig)) = wv1;
                    __syncwarp();

                    #pragma unroll
                    for (int s32 = 0; s32 < 2; ++s32) {
                        const int kk = q64 * 64 + s32 * 32;
                        uint32_t a0, a1, a2, a3;
                        moe_vtc_ldsm4(a0, a1, a2, a3, sW_warp + moe_vtc_swz64(ld_r, s32 * 2 + ld_c16));
                        uint32_t b0 = 0u, b1 = 0u;
                        if (m_b_ok) {
                            b0 = *reinterpret_cast<const uint32_t*>(x_b_row + k_blk + kk + tig * 4);
                            b1 = *reinterpret_cast<const uint32_t*>(x_b_row + k_blk + kk + 16 + tig * 4);
                        }
                        mma_s8_m16n8k32(c_blk, a0, a1, a2, a3, b0, b1, c_blk);
                    }
                    __syncwarp();
                }
            } else if constexpr (Bits == 2) {
                // 128 K-cols at a time (2 iterations = 256 cols):
                // 32 lanes = 4 rows (r_in4 = lane>>3) x 8 lanes (c16 = lane&7) -> 8 x 4B = 32B sector coalesced!
                const int r_in4 = static_cast<int>(lane >> 3);
                const int c16 = static_cast<int>(lane & 7u);
                #pragma unroll
                for (int h128 = 0; h128 < 2; ++h128) {
                    const int g16 = h128 * 8 + c16;
                    #pragma unroll
                    for (int r0 = 0; r0 < 16; r0 += 4) {
                        const int r = r0 + r_in4;
                        const int gn = n_base + r;
                        uint32_t sel0 = 0u, sel1 = 0u, raw4 = 0u;
                        if (gn < N) {
                            const size_t ridx = exp_row_base + static_cast<size_t>(gn);
                            const uint8_t* cb = w_codes + ridx * w_c_stride + g_c_off;
                            const uint8_t* mb = w_mscales + ridx * w_m_stride + g_m_off;
                            const uint32_t lo_b = static_cast<uint32_t>(mb[g16]);
                            const uint32_t hi_b = static_cast<uint32_t>(mb[16 + (g16 >> 2)]);
                            const uint32_t sh = static_cast<uint32_t>((g16 & 3) * 2);
                            sel0 = (lo_b & 0xFu) | (((hi_b >> sh) & 1u) << 4);
                            sel1 = (lo_b >> 4)   | (((hi_b >> (sh + 1u)) & 1u) << 4);
                            raw4 = *reinterpret_cast<const uint32_t*>(cb + static_cast<size_t>(g16) * 4u);
                        }
                        const uint32_t tbl0 = __shfl_sync(0xFFFFFFFFu, lut2_reg, sel0);
                        const uint32_t tbl1 = __shfl_sync(0xFFFFFFFFu, lut2_reg, sel1);
                        int4 wv = make_int4(0, 0, 0, 0);
                        if (gn < N) {
                            auto dec4 = [](uint32_t t, uint32_t b) -> int32_t {
                                const uint32_t s = ((b >> 0) & 3u) | (((b >> 2) & 3u) << 4) | (((b >> 4) & 3u) << 8) | (((b >> 6) & 3u) << 12);
                                return static_cast<int32_t>(__byte_perm(t, 0u, s));
                            };
                            wv.x = dec4(tbl0, (raw4 >>  0) & 0xFFu);
                            wv.y = dec4(tbl0, (raw4 >> 16) & 0xFFu);
                            wv.z = dec4(tbl1, (raw4 >>  8) & 0xFFu);
                            wv.w = dec4(tbl1, (raw4 >> 24) & 0xFFu);
                        }
                        *reinterpret_cast<int4*>(sW_warp + moe_vtc_swz128(r, c16)) = wv;
                    }
                    __syncwarp();
                    #pragma unroll
                    for (int s32 = 0; s32 < 4; ++s32) {
                        const int kk = h128 * 128 + s32 * 32;
                        uint32_t a0, a1, a2, a3;
                        moe_vtc_ldsm4(a0, a1, a2, a3, sW_warp + moe_vtc_swz128(ld_r, s32 * 2 + ld_c16));
                        uint32_t b0 = 0u, b1 = 0u;
                        if (m_b_ok) {
                            b0 = *reinterpret_cast<const uint32_t*>(x_b_row + k_blk + kk + tig * 4);
                            b1 = *reinterpret_cast<const uint32_t*>(x_b_row + k_blk + kk + 16 + tig * 4);
                        }
                        mma_s8_m16n8k32(c_blk, a0, a1, a2, a3, b0, b1, c_blk);
                    }
                    __syncwarp();
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const int gn = n_base + r;
                    int32_t w0 = 0, w1 = 0;
                    if (gn < N) {
                        const size_t ridx = exp_row_base + static_cast<size_t>(gn);
                        const uint8_t* cb = w_codes + ridx * w_c_stride + g_c_off;
                        const uint8_t* mb = w_mscales + ridx * w_m_stride + g_m_off;
                        unpack_group8_i32x2<Bits>(cb, mb, lane, w0, w1);
                    }
                    *reinterpret_cast<int2*>(sW_warp + moe_vtc_swz256(r, static_cast<int>(lane >> 1)) + static_cast<int>(lane & 1u) * 8) = make_int2(w0, w1);
                }
                __syncwarp();
                #pragma unroll
                for (int q32 = 0; q32 < 8; ++q32) {
                    const int kk = q32 * 32;
                    uint32_t a0, a1, a2, a3;
                    moe_vtc_ldsm4(a0, a1, a2, a3, sW_warp + moe_vtc_swz256(ld_r, q32 * 2 + ld_c16));
                    uint32_t b0 = 0u, b1 = 0u;
                    if (m_b_ok) {
                        b0 = *reinterpret_cast<const uint32_t*>(x_b_row + k_blk + kk + tig * 4);
                        b1 = *reinterpret_cast<const uint32_t*>(x_b_row + k_blk + kk + 16 + tig * 4);
                    }
                    mma_s8_m16n8k32(c_blk, a0, a1, a2, a3, b0, b1, c_blk);
                }
                __syncwarp();
            }

            const float ws0 = ok0 ? w_sc0[g] : 0.0f;
            const float ws1 = ok1 ? w_sc1[g] : 0.0f;
            const float xs0 = (m0 < c_cnt) ? x_s[static_cast<size_t>(xr0) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)] : 0.0f;
            const float xs1 = (m1 < c_cnt) ? x_s[static_cast<size_t>(xr1) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)] : 0.0f;
            acc[0] = fmaf(static_cast<float>(c_blk[0]), ieee_mul_rn(xs0, ws0), acc[0]);
            acc[1] = fmaf(static_cast<float>(c_blk[1]), ieee_mul_rn(xs1, ws0), acc[1]);
            acc[2] = fmaf(static_cast<float>(c_blk[2]), ieee_mul_rn(xs0, ws1), acc[2]);
            acc[3] = fmaf(static_cast<float>(c_blk[3]), ieee_mul_rn(xs1, ws1), acc[3]);
        }

        if (ok0 && m0 < c_cnt) y[static_cast<size_t>(s_pair[m0]) * static_cast<size_t>(N) + static_cast<size_t>(n0_r)] = convert_out_rn<OutT>(acc[0]);
        if (ok0 && m1 < c_cnt) y[static_cast<size_t>(s_pair[m1]) * static_cast<size_t>(N) + static_cast<size_t>(n0_r)] = convert_out_rn<OutT>(acc[1]);
        if (ok1 && m0 < c_cnt) y[static_cast<size_t>(s_pair[m0]) * static_cast<size_t>(N) + static_cast<size_t>(n1_r)] = convert_out_rn<OutT>(acc[2]);
        if (ok1 && m1 < c_cnt) y[static_cast<size_t>(s_pair[m1]) * static_cast<size_t>(N) + static_cast<size_t>(n1_r)] = convert_out_rn<OutT>(acc[3]);
        if (c0 + 8 < cnt) __syncthreads();
    }
    pdl_trigger();
#endif
}

// ----------------------------------------------------------------------------
// 2. Universal SM75+ `nvcuda::wmma` INT8 (16x16x16) Prefill Grouped MoE GEMM.
// ----------------------------------------------------------------------------
// Launch: grid = ((N + 63) / 64, num_m_tiles, 1), block = (256, 1, 1).
// Each `m_tile` covers `tile_count[tm]` (1..64) tokens routed to `tile_expert[tm]`,
// starting at `tile_start[tm]` inside `sorted_x_rows` / `sorted_out_rows`.

template <int Bits, typename OutT>
__device__ __forceinline__ void hint_moe_gemm_wmma_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_x_rows,
    const int32_t* __restrict__ sorted_out_rows,
    OutT* __restrict__ y,
    int num_m_tiles,
    int N,
    int K,
    int x_s_stride_row,
    int x_s_stride_blk
) {
    using namespace nvcuda;
    using P = HintV2Params<Bits>;

    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 256;
    constexpr int S_STRIDE = 288;  // 256 + 32 padding -> 32-byte aligned rows for WMMA load_matrix_sync (#358 N5)

    const int tm = static_cast<int>(blockIdx.y);
    if (tm >= num_m_tiles) return;
    const int e = tile_expert[tm];
    const int start = tile_start[tm];
    const int count = tile_count[tm];
    if (e < 0 || count <= 0) return;

    __shared__ alignas(32) int8_t sA[BM][S_STRIDE];
    __shared__ alignas(32) int8_t sB[BN][S_STRIDE];
    __shared__ alignas(32) int32_t sC[8][256];
    __shared__ float sXs[BM];
    __shared__ float sWs[BN];
    __shared__ int32_t sXRow[BM];
    __shared__ int32_t sOutRow[BM];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int nb = K >> 8;

    if (tid < BM) {
        if (tid < count) {
            sXRow[tid]   = sorted_x_rows[start + tid];
            sOutRow[tid] = (sorted_out_rows != nullptr) ? sorted_out_rows[start + tid] : (start + tid);
        } else {
            sXRow[tid]   = -1;
            sOutRow[tid] = -1;
        }
    }
    __syncthreads();

    const size_t w_code_row_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_ms_row_stride   = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const size_t exp_row_base      = static_cast<size_t>(e) * static_cast<size_t>(N);

    float acc[2][8];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ni][i] = 0.0f;
    }

    const int load_row_base = tid >> 5;
    const int load_col8     = tid & 31;

    for (int g = 0; g < nb; ++g) {
        const size_t k_blk_off = static_cast<size_t>(g) << 8;
        #pragma unroll
        for (int r = 0; r < BM; r += 8) {
            const int lr = r + load_row_base;
            const int xr = sXRow[lr];
            int2 xv = make_int2(0, 0);
            if (xr >= 0) {
                xv = *reinterpret_cast<const int2*>(
                    x_q + static_cast<size_t>(xr) * static_cast<size_t>(K) + k_blk_off + load_col8 * 8
                );
            }
            *reinterpret_cast<int2*>(&sA[lr][load_col8 * 8]) = xv;
        }

        #pragma unroll
        for (int r = 0; r < BN; r += 8) {
            const int lr = r + warp_id;
            const int gn = n0 + lr;
            int32_t w0 = 0, w1 = 0;
            if (gn < N) {
                const size_t row_idx = exp_row_base + static_cast<size_t>(gn);
                const uint8_t* codes_blk = w_codes + row_idx * w_code_row_stride +
                                           static_cast<size_t>(g) * P::code_bytes_per_block;
                const uint8_t* ms_blk = (Bits == 8) ? nullptr
                                                    : (w_mscales + row_idx * w_ms_row_stride +
                                                       static_cast<size_t>(g) * P::mscales_bytes_per_block);
                unpack_group8_i32x2<Bits>(codes_blk, ms_blk, lane, w0, w1);
            }
            *reinterpret_cast<int2*>(&sB[lr][lane * 8u]) = make_int2(w0, w1);
        }

        if (tid < BM) {
            const int xr = sXRow[tid];
            sXs[tid] = (xr >= 0)
                           ? x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) +
                                 static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)]
                           : 0.0f;
        }
        if (tid < BN) {
            const int gn = n0 + tid;
            sWs[tid] = (gn < N)
                           ? w_scales[(exp_row_base + static_cast<size_t>(gn)) * static_cast<size_t>(nb) +
                                      static_cast<size_t>(g)]
                           : 0.0f;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> c_frag[2];
        wmma::fill_fragment(c_frag[0], 0);
        wmma::fill_fragment(c_frag[1], 0);

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a_frag;
            wmma::load_matrix_sync(a_frag, reinterpret_cast<const signed char*>(&sA[warp_m * 16][kk]), S_STRIDE);

            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b_frag;
                wmma::load_matrix_sync(
                    b_frag,
                    reinterpret_cast<const signed char*>(&sB[warp_n * 32 + ni * 16][kk]),
                    S_STRIDE
                );
                wmma::mma_sync(c_frag[ni], a_frag, b_frag, c_frag[ni]);
            }
        }

        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::store_matrix_sync(&sC[warp_id][0], c_frag[ni], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = static_cast<int>(lane) + i * 32;
                const int lm = warp_m * 16 + (idx >> 4);
                const int ln = warp_n * 32 + ni * 16 + (idx & 15);
                const float p_g = ieee_mul_rn(sXs[lm], sWs[ln]);
                acc[ni][i] = fmaf(static_cast<float>(sC[warp_id][idx]), p_g, acc[ni][i]);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = static_cast<int>(lane) + i * 32;
            const int lm = warp_m * 16 + (idx >> 4);
            const int gn = n0 + warp_n * 32 + ni * 16 + (idx & 15);
            const int out_r = sOutRow[lm];
            if (out_r >= 0 && gn < N) {
                y[static_cast<size_t>(out_r) * static_cast<size_t>(N) + static_cast<size_t>(gn)] =
                    convert_out_rn<OutT>(acc[ni][i]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3. SM80+/Blackwell `mma.sync.aligned.m16n8k32` INT8 Prefill Grouped MoE GEMM.
// ----------------------------------------------------------------------------
// Delegates automatically to `hint_moe_gemm_wmma_impl` when compiled for SM75.

template <int Bits, typename OutT>
__device__ __forceinline__ void hint_moe_gemm_tc_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_x_rows,
    const int32_t* __restrict__ sorted_out_rows,
    OutT* __restrict__ y,
    int num_m_tiles,
    int N,
    int K,
    int x_s_stride_row,
    int x_s_stride_blk
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    hint_moe_gemm_wmma_impl<Bits, OutT>(
        x_q, x_s, w_codes, w_mscales, w_scales,
        tile_expert, tile_start, tile_count, sorted_x_rows, sorted_out_rows,
        y, num_m_tiles, N, K, x_s_stride_row, x_s_stride_blk
    );
#else
    using P = HintV2Params<Bits>;

    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 256;
    constexpr int S_STRIDE = 272;

    const int tm = static_cast<int>(blockIdx.y);
    if (tm >= num_m_tiles) return;
    const int e = tile_expert[tm];
    const int start = tile_start[tm];
    const int count = tile_count[tm];
    if (e < 0 || count <= 0) return;

    __shared__ alignas(16) int8_t sA[BM][S_STRIDE];
    __shared__ alignas(16) int8_t sB[BN][S_STRIDE];
    __shared__ float sXs[BM];
    __shared__ float sWs[BN];
    __shared__ int32_t sXRow[BM];
    __shared__ int32_t sOutRow[BM];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int group_id = static_cast<int>(lane >> 2);
    const int tid_in_grp = static_cast<int>(lane & 3u);
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int nb = K >> 8;

    if (tid < BM) {
        if (tid < count) {
            sXRow[tid]   = sorted_x_rows[start + tid];
            sOutRow[tid] = (sorted_out_rows != nullptr) ? sorted_out_rows[start + tid] : (start + tid);
        } else {
            sXRow[tid]   = -1;
            sOutRow[tid] = -1;
        }
    }
    __syncthreads();

    const size_t w_code_row_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_ms_row_stride   = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const size_t exp_row_base      = static_cast<size_t>(e) * static_cast<size_t>(N);

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[ni][j] = 0.0f;
    }

    const int load_row_base = tid >> 5;
    const int load_col8     = tid & 31;

    for (int g = 0; g < nb; ++g) {
        const size_t k_blk_off = static_cast<size_t>(g) << 8;
        #pragma unroll
        for (int r = 0; r < BM; r += 8) {
            const int lr = r + load_row_base;
            const int xr = sXRow[lr];
            int2 xv = make_int2(0, 0);
            if (xr >= 0) {
                xv = *reinterpret_cast<const int2*>(
                    x_q + static_cast<size_t>(xr) * static_cast<size_t>(K) + k_blk_off + load_col8 * 8
                );
            }
            *reinterpret_cast<int2*>(&sA[lr][load_col8 * 8]) = xv;
        }

        #pragma unroll
        for (int r = 0; r < BN; r += 8) {
            const int lr = r + warp_id;
            const int gn = n0 + lr;
            int32_t w0 = 0, w1 = 0;
            if (gn < N) {
                const size_t row_idx = exp_row_base + static_cast<size_t>(gn);
                const uint8_t* codes_blk = w_codes + row_idx * w_code_row_stride +
                                           static_cast<size_t>(g) * P::code_bytes_per_block;
                const uint8_t* ms_blk = (Bits == 8) ? nullptr
                                                    : (w_mscales + row_idx * w_ms_row_stride +
                                                       static_cast<size_t>(g) * P::mscales_bytes_per_block);
                unpack_group8_i32x2<Bits>(codes_blk, ms_blk, lane, w0, w1);
            }
            *reinterpret_cast<int2*>(&sB[lr][lane * 8u]) = make_int2(w0, w1);
        }

        if (tid < BM) {
            const int xr = sXRow[tid];
            sXs[tid] = (xr >= 0)
                           ? x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) +
                                 static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)]
                           : 0.0f;
        }
        if (tid < BN) {
            const int gn = n0 + tid;
            sWs[tid] = (gn < N)
                           ? w_scales[(exp_row_base + static_cast<size_t>(gn)) * static_cast<size_t>(nb) +
                                      static_cast<size_t>(g)]
                           : 0.0f;
        }
        __syncthreads();

        int32_t c_blk[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            c_blk[ni][0] = 0;
            c_blk[ni][1] = 0;
            c_blk[ni][2] = 0;
            c_blk[ni][3] = 0;
        }

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 32) {
            const int k_lo = kk + tid_in_grp * 4;
            const int k_hi = k_lo + 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[warp_m * 16 + group_id][k_lo]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[warp_m * 16 + group_id + 8][k_lo]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[warp_m * 16 + group_id][k_hi]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[warp_m * 16 + group_id + 8][k_hi]);

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int bn_row = warp_n * 32 + ni * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[bn_row][k_lo]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[bn_row][k_hi]);
                mma_s8_m16n8k32(c_blk[ni], a0, a1, a2, a3, b0, b1, c_blk[ni]);
            }
        }

        const float xs0 = sXs[warp_m * 16 + group_id];
        const float xs1 = sXs[warp_m * 16 + group_id + 8];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const float ws0 = sWs[warp_n * 32 + ni * 8 + 2 * tid_in_grp];
            const float ws1 = sWs[warp_n * 32 + ni * 8 + 2 * tid_in_grp + 1];
            acc[ni][0] = fmaf(static_cast<float>(c_blk[ni][0]), ieee_mul_rn(xs0, ws0), acc[ni][0]);
            acc[ni][1] = fmaf(static_cast<float>(c_blk[ni][1]), ieee_mul_rn(xs0, ws1), acc[ni][1]);
            acc[ni][2] = fmaf(static_cast<float>(c_blk[ni][2]), ieee_mul_rn(xs1, ws0), acc[ni][2]);
            acc[ni][3] = fmaf(static_cast<float>(c_blk[ni][3]), ieee_mul_rn(xs1, ws1), acc[ni][3]);
        }
        __syncthreads();
    }

    const int out0 = sOutRow[warp_m * 16 + group_id];
    const int out1 = sOutRow[warp_m * 16 + group_id + 8];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gn0 = n0 + warp_n * 32 + ni * 8 + 2 * tid_in_grp;
        const int gn1 = gn0 + 1;
        if (out0 >= 0 && gn0 < N) {
            y[static_cast<size_t>(out0) * static_cast<size_t>(N) + static_cast<size_t>(gn0)] = convert_out_rn<OutT>(acc[ni][0]);
        }
        if (out0 >= 0 && gn1 < N) {
            y[static_cast<size_t>(out0) * static_cast<size_t>(N) + static_cast<size_t>(gn1)] = convert_out_rn<OutT>(acc[ni][1]);
        }
        if (out1 >= 0 && gn0 < N) {
            y[static_cast<size_t>(out1) * static_cast<size_t>(N) + static_cast<size_t>(gn0)] = convert_out_rn<OutT>(acc[ni][2]);
        }
        if (out1 >= 0 && gn1 < N) {
            y[static_cast<size_t>(out1) * static_cast<size_t>(N) + static_cast<size_t>(gn1)] = convert_out_rn<OutT>(acc[ni][3]);
        }
    }
#endif
}

// ----------------------------------------------------------------------------
// 4. High-throughput SM80+/Blackwell 128x128x64 Grouped MoE TC GEMM
//    (2 CTAs/SM occupancy! 2-stage cp.async = 32 KiB + LUT4 = 38 KiB SMEM,
//    ldmatrix.x4 + zero-bank-conflict 64B swizzle + PRMT/LOP3 LUT2/LUT4, 0-ULP!).
// ----------------------------------------------------------------------------
// Launch: grid = ((N + 127) / 128, num_m_tiles, 1), block = (256, 1, 1),
//         shared = 32*1024 + (Bits == 4 ? 4096 : 0) + 2048.

__device__ __forceinline__ int moe_swz64(int row, int col16) {
    return (row << 6) | ((col16 ^ ((row >> 1) & 3)) << 4);
}
__device__ __forceinline__ int moe_swz128(int row, int col16) {
    return (row << 7) | ((col16 ^ (row & 7)) << 4);
}
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void moe_cp16_z(void* dst, const void* src, bool valid) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void moe_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void moe_cp4_z(void* dst, const void* src, bool valid) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void moe_cp8_z(void* dst, const void* src, bool valid) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(sa), "l"(src), "r"(valid ? 8 : 0));
}
#endif

template <int Bits, typename OutT>
__device__ __forceinline__ void hint_moe_gemm_tc128_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_x_rows,
    const int32_t* __restrict__ sorted_out_rows,
    OutT* __restrict__ y,
    int num_m_tiles,
    int N,
    int K,
    int x_s_stride_row,
    int x_s_stride_blk
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_mscales; (void)w_scales;
    (void)tile_expert; (void)tile_start; (void)tile_count; (void)sorted_x_rows; (void)sorted_out_rows;
    (void)y; (void)num_m_tiles; (void)N; (void)K; (void)x_s_stride_row; (void)x_s_stride_blk;
#else
    using P = HintV2Params<Bits>;
    constexpr int BM = 128, BN = 128;
    constexpr int BK = (Bits == 8 || Bits == 4 || Bits == 3 || Bits == 2) ? 128 : 64;
    constexpr int NTHR = (Bits == 4 || Bits == 3 || Bits == 2) ? 512 : 256;
    constexpr int WN_TILES = (Bits == 4 || Bits == 3 || Bits == 2) ? 4 : 8;
    constexpr int STAGES = (Bits == 8) ? 3 : 2;
    const int tm = static_cast<int>(blockIdx.y);
    if (tm >= num_m_tiles) return;
    const int e = tile_expert[tm];
    const int start = tile_start[tm];
    const int count = tile_count[tm];
    if (e < 0 || count <= 0) return;

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    __shared__ float   sXs_buf[2][BM];
    __shared__ float   sWs_buf[2][BN];
    __shared__ int32_t sXRow[BM];
    float* sXs = &sXs_buf[0][0];

    int8_t*  sA_all   = reinterpret_cast<int8_t*>(dyn_smem);
    uint8_t* sWc_all  = nullptr;
    uint8_t* sWm_all  = nullptr;
    int8_t*  sB_all   = nullptr;
    uint4*   sLut4_v4 = nullptr;
    uint2*   sLut3_v2 = nullptr;
    if constexpr (Bits == 8) {
        // Wave 4 proven winner (`micro_wave4`): 3-stage BK=128 (98,304 B SMEM, 51.8 + 30.7 = 82.5 ms!)
        sB_all  = sA_all + STAGES * BM * BK;
    } else if constexpr (Bits == 4) {
        // Wave 6 proven winner (`micro_w6b`): 512-thread 2-stage BK=128 + double-buffered sB[2] + sLut4:
        // sA[2][16K]=32K + sWc[2][8K]=16K + sWm[2][1K]=2K + sB[2][16K]=32K + sLut4=4K = 86 KiB (<= 90112 B)!
        sWc_all  = reinterpret_cast<uint8_t*>(sA_all + STAGES * BM * BK);
        sWm_all  = sWc_all + STAGES * BN * 64;
        sB_all   = reinterpret_cast<int8_t*>(sWm_all + STAGES * BN * 8);
        sLut4_v4 = reinterpret_cast<uint4*>(sB_all + STAGES * BN * BK);
    } else if constexpr (Bits == 3) {
        // 512-thread 2-stage BK=128 + double-buffered sB[2] + sLut3 (2 KiB):
        // sA[2][16K]=32K + sWc[2][6K]=12K + sWm[2][1K]=2K + sB[2][16K]=32K + sLut3=2K = 80 KiB (81920 B)!
        sWc_all  = reinterpret_cast<uint8_t*>(sA_all + STAGES * BM * BK);
        sWm_all  = sWc_all + STAGES * BN * 48;
        sB_all   = reinterpret_cast<int8_t*>(sWm_all + STAGES * BN * 8);
        sLut3_v2 = reinterpret_cast<uint2*>(sB_all + STAGES * BN * BK);
    } else if constexpr (Bits == 2) {
        // Wave 6 proven winner (`micro_w6b`): 512-thread 2-stage BK=128 + double-buffered sB[2]:
        // sA[2][16K]=32K + sWc[2][4K]=8K + sWm[2][3K]=6K + sB[2][16K]=32K = 78 KiB (<= 81920 B)!
        sWc_all = reinterpret_cast<uint8_t*>(sA_all + STAGES * BM * BK);
        sWm_all = sWc_all + STAGES * BN * 32;
        sB_all  = reinterpret_cast<int8_t*>(sWm_all + 2 * BN * 24);
    } else {
        sB_all  = sA_all + STAGES * BM * BK;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int wm = (Bits == 4 || Bits == 3 || Bits == 2) ? (warp_id >> 2) : (warp_id >> 1);
    const int wn = (Bits == 4 || Bits == 3 || Bits == 2) ? (warp_id & 3)  : (warp_id & 1);
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);

    if constexpr (Bits == 4) {
        if (tid < 256) sLut4_v4[tid] = kHint4Lut[tid];
    } else if constexpr (Bits == 3) {
        if (tid < 256) sLut3_v2[tid] = kHint3Lut[tid];
    }

    const uint32_t lut2_reg = (Bits == 2)
        ? static_cast<uint32_t>(pack_i8x4(
              decode_level<2>(0u, lane), decode_level<2>(1u, lane),
              decode_level<2>(2u, lane), decode_level<2>(3u, lane)))
        : 0u;
    if (tid < BM) {
        sXRow[tid] = (tid < count)
            ? ((sorted_x_rows != nullptr) ? sorted_x_rows[start + tid] : (start + tid))
            : -1;
    }
    __syncthreads();

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int nb = K >> 8;
    const size_t w_c_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_m_stride = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const size_t exp_row_base = static_cast<size_t>(e) * static_cast<size_t>(N);

    float acc[2][WN_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto issue_A = [&](int st, int k_off) {
        int8_t* sA = sA_all + st * BM * BK;
        if constexpr (BK == 128) {
            #pragma unroll
            for (int i = 0; i < (1024 / NTHR); ++i) {
                const int id = tid + i * NTHR;
                const int row = id >> 3;
                const int c16 = id & 7;
                const int xr = sXRow[row];
                const bool ok = xr >= 0;
                moe_cp16_z(sA + moe_swz128(row, c16), x_q + (ok ? static_cast<size_t>(xr) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < (512 / NTHR); ++i) {
                const int id = tid + i * NTHR;
                const int row = id >> 2;
                const int c16 = id & 3;
                const int xr = sXRow[row];
                const bool ok = xr >= 0;
                moe_cp16_z(sA + moe_swz64(row, c16), x_q + (ok ? static_cast<size_t>(xr) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
            }
        }
    };
    auto issue_B8 = [&](int st, int k_off) {
        int8_t* sB = sB_all + st * BN * BK;
        #pragma unroll
        for (int i = 0; i < (1024 / NTHR); ++i) {
            const int id = tid + i * NTHR;
            const int row = id >> 3;
            const int c16 = id & 7;
            const int gn = n0 + row;
            const bool ok = gn < N;
            moe_cp16_z(sB + moe_swz128(row, c16), w_codes + (ok ? (exp_row_base + static_cast<size_t>(gn)) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
        }
    };
    auto issue_B4_raw = [&](int st, int st_idx) {
        const int g = st_idx >> 1;
        const int qk = st_idx & 1;
        uint8_t* sWc = sWc_all + st * BN * 64;
        uint8_t* sWm = sWm_all + st * BN * 8;
        {
            const int row = tid >> 2;
            const int h16 = tid & 3;
            const int gn = n0 + row;
            const bool ok = gn < N;
            const uint8_t* src = w_codes + (ok ? (exp_row_base + static_cast<size_t>(gn)) * w_c_stride : 0u) + static_cast<size_t>(g) * 128u + qk * 64 + h16 * 16;
            moe_cp16_z(sWc + row * 64 + h16 * 16, src, ok);
        }
        if (tid < 256) {
            const int row = tid >> 1;
            const int h4 = tid & 1;
            const int gn = n0 + row;
            const bool ok = gn < N;
            const uint8_t* src = w_mscales + (ok ? (exp_row_base + static_cast<size_t>(gn)) * w_m_stride : 0u) + static_cast<size_t>(g) * 16u + qk * 8 + h4 * 4;
            moe_cp4_z(sWm + row * 8 + h4 * 4, src, ok);
        }
    };
    auto unpack_B4_to = [&](int st_src, int sb_slot) {
        const uint8_t* sWc = sWc_all + st_src * BN * 64;
        const uint8_t* sWm = sWm_all + st_src * BN * 8;
        int8_t* sB = sB_all + sb_slot * BN * BK;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 512;
            const int row = id >> 3;
            const int c16 = id & 7;
            const uint32_t sel = static_cast<uint32_t>(sWm[row * 8 + c16]);
            const uint2 pk = *reinterpret_cast<const uint2*>(sWc + row * 64 + c16 * 8);
            const uint4 tbl = sLut4_v4[sel];
            *reinterpret_cast<int4*>(sB + moe_swz128(row, c16)) =
                make_int4(dec4_prmt_asm(tbl, pk.x & 0xFFFFu), dec4_prmt_asm(tbl, pk.x >> 16),
                          dec4_prmt_asm(tbl, pk.y & 0xFFFFu), dec4_prmt_asm(tbl, pk.y >> 16));
        }
    };
    auto issue_B3_raw = [&](int st, int st_idx) {
        const int g = st_idx >> 1;
        const int qk = st_idx & 1;
        uint8_t* sWc = sWc_all + st * BN * 48;
        uint8_t* sWm = sWm_all + st * BN * 8;
        if (tid < 256) {
            const int row = tid >> 1;
            const int h16 = tid & 1;
            const int gn = n0 + row;
            const bool ok = gn < N;
            const uint8_t* src = w_codes + (ok ? (exp_row_base + static_cast<size_t>(gn)) * w_c_stride : 0u) + static_cast<size_t>(g) * 96u + qk * 32 + h16 * 16;
            moe_cp16_z(sWc + row * 48 + h16 * 16, src, ok);
        } else if (tid < 384) {
            const int row = tid - 256;
            const int gn = n0 + row;
            const bool ok = gn < N;
            const uint8_t* src = w_codes + (ok ? (exp_row_base + static_cast<size_t>(gn)) * w_c_stride : 0u) + static_cast<size_t>(g) * 96u + 64u + qk * 16;
            moe_cp16_z(sWc + row * 48 + 32, src, ok);
        } else {
            const int row = tid - 384;
            const int gn = n0 + row;
            const bool ok = gn < N;
            const uint8_t* src = w_mscales + (ok ? (exp_row_base + static_cast<size_t>(gn)) * w_m_stride : 0u) + static_cast<size_t>(g) * 16u + qk * 8;
            moe_cp8_z(sWm + row * 8, src, ok);
        }
    };
    auto unpack_B3_to = [&](int st_src, int sb_slot) {
        const uint8_t* sWc = sWc_all + st_src * BN * 48;
        const uint8_t* sWm = sWm_all + st_src * BN * 8;
        int8_t* sB = sB_all + sb_slot * BN * BK;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 512;
            const int row = id >> 3;
            const int c16 = id & 7;
            const uint32_t sel = static_cast<uint32_t>(sWm[row * 8 + c16]);
            const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(sWc + row * 48 + c16 * 4);
            const uint32_t hi16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sWc + row * 48 + 32 + c16 * 2));
            int32_t w0, w1, w2, w3;
            dec3_g16_prmt(sLut3_v2[sel], raw4, hi16, w0, w1, w2, w3);
            *reinterpret_cast<int4*>(sB + moe_swz128(row, c16)) = make_int4(w0, w1, w2, w3);
        }
    };
    auto issue_B2_raw = [&](int st, int st_idx) {
        const int g = st_idx >> 1;
        const int qk = st_idx & 1;
        uint8_t* sWc = sWc_all + st * BN * 32;
        if (tid < 256) {
            const int row = tid >> 1;
            const int h16 = tid & 1;
            const int gn = n0 + row;
            const bool ok = gn < N;
            const uint8_t* src = w_codes + (ok ? (exp_row_base + static_cast<size_t>(gn)) * w_c_stride : 0u) + static_cast<size_t>(g) * 64u + qk * 32 + h16 * 16;
            moe_cp16_z(sWc + row * 32 + h16 * 16, src, ok);
        }
    };
    auto load_B2_mscales = [&](int g_idx) {
        if constexpr (Bits == 2) {
            uint8_t* sWm_g = sWm_all + (g_idx & 1) * BN * 24;
            if (tid < BN) {
                const int gn = n0 + tid;
                uint32_t* d32 = reinterpret_cast<uint32_t*>(sWm_g + tid * 24);
                if (gn < N) {
                    const uint32_t* m32 = reinterpret_cast<const uint32_t*>(
                        w_mscales + (exp_row_base + static_cast<size_t>(gn)) * w_m_stride + static_cast<size_t>(g_idx) * 20u);
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) d32[w] = m32[w];
                } else {
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) d32[w] = 0u;
                }
            }
        }
    };
    auto unpack_B2_to = [&](int st_src, int sb_slot, int st_idx) {
        const int g_idx = st_idx >> 1;
        const int qk = st_idx & 1;
        const uint8_t* sWc = sWc_all + st_src * BN * 32;
        const uint8_t* sWm_g = sWm_all + (g_idx & 1) * BN * 24;
        int8_t* sB = sB_all + sb_slot * BN * BK;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 512;
            const int row = id >> 3;
            const int c16 = id & 7;
            const uint32_t g16 = static_cast<uint32_t>(qk * 8 + c16);
            const uint8_t* mb = sWm_g + row * 24;
            const uint32_t lo_byte = static_cast<uint32_t>(mb[g16]);
            const uint32_t hi_byte = static_cast<uint32_t>(mb[16u + (g16 >> 2)]);
            const uint32_t sh = (g16 & 3u) * 2u;
            const uint32_t sel0 = (lo_byte & 0xFu) | (((hi_byte >> sh) & 1u) << 4);
            const uint32_t sel1 = (lo_byte >> 4)   | (((hi_byte >> (sh + 1u)) & 1u) << 4);
            const uint32_t tbl0 = __shfl_sync(0xFFFFFFFFu, lut2_reg, sel0);
            const uint32_t tbl1 = __shfl_sync(0xFFFFFFFFu, lut2_reg, sel1);
            const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(sWc + row * 32 + c16 * 4);
            const uint32_t p0 = raw4 & 0x00FF00FFu;
            const uint32_t t0 = (p0 & 0x000F000Fu) | ((p0 & 0x00F000F0u) << 4);
            const uint32_t s0 = (t0 & 0x03030303u) | ((t0 & 0x0C0C0C0Cu) << 2);
            const uint32_t p1 = (raw4 >> 8) & 0x00FF00FFu;
            const uint32_t t1 = (p1 & 0x000F000Fu) | ((p1 & 0x00F000F0u) << 4);
            const uint32_t s1 = (t1 & 0x03030303u) | ((t1 & 0x0C0C0C0Cu) << 2);
            *reinterpret_cast<int4*>(sB + moe_swz128(row, c16)) = make_int4(
                static_cast<int32_t>(__byte_perm(tbl0, 0u, s0)),
                static_cast<int32_t>(__byte_perm(tbl0, 0u, s0 >> 16)),
                static_cast<int32_t>(__byte_perm(tbl1, 0u, s1)),
                static_cast<int32_t>(__byte_perm(tbl1, 0u, s1 >> 16))
            );
        }
    };
    auto unpack_B_generic = [&](int st, int g, int qk) {
        int8_t* sB = sB_all + st * BN * BK;
        const int sub_row = static_cast<int>(lane >> 2);
        const int c16 = static_cast<int>(lane & 3u);
        const uint32_t g16 = static_cast<uint32_t>(qk * 4 + c16);
        #pragma unroll
        for (int r = 0; r < 16; r += 8) {
            const int lr = warp_id * 16 + r + sub_row;
            const int gn = n0 + lr;
            int4 v = make_int4(0, 0, 0, 0);
            if (gn < N) {
                const size_t ridx = exp_row_base + static_cast<size_t>(gn);
                const uint8_t* cb = w_codes + ridx * w_c_stride + static_cast<size_t>(g) * P::code_bytes_per_block;
                const uint8_t* mb = w_mscales + ridx * w_m_stride + static_cast<size_t>(g) * P::mscales_bytes_per_block;
                int32_t w0, w1, w2, w3;
                unpack_group8_i32x2<Bits>(cb, mb, g16 * 2u + 0u, w0, w1);
                unpack_group8_i32x2<Bits>(cb, mb, g16 * 2u + 1u, w2, w3);
                v = make_int4(w0, w1, w2, w3);
            }
            *reinterpret_cast<int4*>(sB + moe_swz64(lr, c16)) = v;
        }
    };

    const int n_stages = nb * (256 / BK);
    if constexpr (Bits == 8) {
        issue_A(0, 0); issue_B8(0, 0); asm volatile("cp.async.commit_group;\n" ::);
        if (n_stages > 1) { issue_A(1, BK); issue_B8(1, BK); }
        asm volatile("cp.async.commit_group;\n" ::);
    } else if constexpr (Bits == 4 || Bits == 3 || Bits == 2) {
        if constexpr (Bits == 2) load_B2_mscales(0);
        issue_A(0, 0);
        if constexpr (Bits == 4)      issue_B4_raw(0, 0);
        else if constexpr (Bits == 3) issue_B3_raw(0, 0);
        else                          issue_B2_raw(0, 0);
        asm volatile("cp.async.commit_group;\n" ::);
        if (n_stages > 1) {
            issue_A(1, BK);
            if constexpr (Bits == 4)      issue_B4_raw(1, 1);
            else if constexpr (Bits == 3) issue_B3_raw(1, 1);
            else                          issue_B2_raw(1, 1);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        if constexpr (Bits == 4)      unpack_B4_to(0, 0);
        else if constexpr (Bits == 3) unpack_B3_to(0, 0);
        else                          unpack_B2_to(0, 0, 0);
    } else {
        issue_A(0, 0); asm volatile("cp.async.commit_group;\n" ::);
        unpack_B_generic(0, 0, 0);
    }

    const int a_r0 = wm * 32 + static_cast<int>(lane & 15u);
    const int a_c0 = static_cast<int>(lane >> 4);
    const int b_r0 = wn * (WN_TILES * 8) + static_cast<int>(lane & 7u) + (static_cast<int>(lane >> 4) << 3);
    const int b_c0 = static_cast<int>((lane >> 3) & 1u);

    for (int g = 0; g < nb; ++g) {
        int32_t c_blk[2][WN_TILES][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni)
                c_blk[mi][ni][0] = c_blk[mi][ni][1] = c_blk[mi][ni][2] = c_blk[mi][ni][3] = 0;

        float* sXs_g = sXs + (g & 1) * BM;
        float* sWs_g = &sWs_buf[g & 1][0];
        if (tid < BM) {
            const int xr = sXRow[tid];
            sXs_g[tid] = (xr >= 0) ? x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)] : 0.0f;
        } else if (tid < BM + BN) {
            const int gn = n0 + (tid - BM);
            sWs_g[tid - BM] = (gn < N) ? w_scales[(exp_row_base + static_cast<size_t>(gn)) * static_cast<size_t>(nb) + static_cast<size_t>(g)] : 0.0f;
        }
        if constexpr (Bits == 2) {
            if (g + 1 < nb) load_B2_mscales(g + 1);
        }

        if constexpr (Bits == 8) {
            #pragma unroll
            for (int qk = 0; qk < 2; ++qk) {
                const int st_idx = g * 2 + qk;
                const int cur = st_idx % 3;
                asm volatile("cp.async.wait_group 1;\n" ::);
                __syncthreads();
                const int pre = st_idx + 2;
                if (pre < n_stages) { issue_A(pre % 3, pre * BK); issue_B8(pre % 3, pre * BK); }
                asm volatile("cp.async.commit_group;\n" ::);

                const int8_t* sA = sA_all + cur * BM * BK;
                const int8_t* sB = sB_all + cur * BN * BK;
                uint32_t af[2][2][4], bf[2][8][2];
                auto load_ks = [&](int ks, uint32_t (&a)[2][4], uint32_t (&b)[8][2]) __attribute__((always_inline)) {
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) moe_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + moe_swz128(a_r0 + mi * 16, ks * 2 + a_c0));
                    #pragma unroll
                    for (int nb2 = 0; nb2 < 4; ++nb2) moe_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + moe_swz128(b_r0 + nb2 * 16, ks * 2 + b_c0));
                };
                load_ks(0, af[0], bf[0]);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int sl = ks & 1;
                    if (ks + 1 < 4) load_ks(ks + 1, af[sl ^ 1], bf[sl ^ 1]);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi)
                        #pragma unroll
                        for (int ni = 0; ni < 8; ++ni)
                            mma_s8_m16n8k32(c_blk[mi][ni], af[sl][mi][0], af[sl][mi][1], af[sl][mi][2], af[sl][mi][3], bf[sl][ni][0], bf[sl][ni][1], c_blk[mi][ni]);
                }
            }
        } else if constexpr (Bits == 4 || Bits == 3 || Bits == 2) {
            #pragma unroll
            for (int qk = 0; qk < 2; ++qk) {
                const int st_idx = g * 2 + qk;
                const int cur = st_idx & 1;
                // Wave 7 (`micro_w7`): run ks=0..2 MMAs BEFORE `cp.async.wait_group 0` so
                // `st_idx+1` DRAM fetch overlaps 100% with 3/4 of MMA (-4.0ms W4 / -4.6ms W2!).
                __syncthreads();
                const int8_t* sA = sA_all + cur * BM * BK;
                const int8_t* sB = sB_all + cur * BN * BK;
                uint32_t a[2][4], b[WN_TILES][2];
                #pragma unroll
                for (int ks = 0; ks < 3; ++ks) {
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) moe_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + moe_swz128(a_r0 + mi * 16, ks * 2 + a_c0));
                    #pragma unroll
                    for (int nb2 = 0; nb2 < WN_TILES / 2; ++nb2) moe_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + moe_swz128(b_r0 + nb2 * 16, ks * 2 + b_c0));
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi)
                        #pragma unroll
                        for (int ni = 0; ni < WN_TILES; ++ni)
                            mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) moe_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + moe_swz128(a_r0 + mi * 16, 6 + a_c0));
                #pragma unroll
                for (int nb2 = 0; nb2 < WN_TILES / 2; ++nb2) moe_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + moe_swz128(b_r0 + nb2 * 16, 6 + b_c0));
                asm volatile("cp.async.wait_group 0;\n" ::);
                __syncthreads();
                if (st_idx + 1 < n_stages) {
                    if constexpr (Bits == 4)      unpack_B4_to(cur ^ 1, cur ^ 1);
                    else if constexpr (Bits == 3) unpack_B3_to(cur ^ 1, cur ^ 1);
                    else                          unpack_B2_to(cur ^ 1, cur ^ 1, st_idx + 1);
                }
                const int pre = st_idx + 2;
                if (pre < n_stages) {
                    issue_A(cur, pre * BK);
                    if constexpr (Bits == 4)      issue_B4_raw(cur, pre);
                    else if constexpr (Bits == 3) issue_B3_raw(cur, pre);
                    else                          issue_B2_raw(cur, pre);
                }
                asm volatile("cp.async.commit_group;\n" ::);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni)
                        mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);
            }
        } else {
        #pragma unroll
        for (int qk = 0; qk < 4; ++qk) {
            const int st_idx = g * 4 + qk;
            const int cur = st_idx & (STAGES - 1);
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            if (st_idx + 1 < n_stages) { issue_A(cur ^ 1, (st_idx + 1) * BK); asm volatile("cp.async.commit_group;\n" ::); }
            const int8_t* sB = sB_all + cur * BN * BK;
            const int8_t* sA = sA_all + cur * BM * BK;
            {
                uint32_t a0[2][4], b0[8][2], a1[2][4], b1[8][2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) moe_ldsm4(a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], sA + moe_swz64(a_r0 + mi * 16, a_c0));
                #pragma unroll
                for (int nb2 = 0; nb2 < 4; ++nb2) moe_ldsm4(b0[nb2*2][0], b0[nb2*2][1], b0[nb2*2+1][0], b0[nb2*2+1][1], sB + moe_swz64(b_r0 + nb2 * 16, b_c0));
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) moe_ldsm4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], sA + moe_swz64(a_r0 + mi * 16, 2 + a_c0));
                #pragma unroll
                for (int nb2 = 0; nb2 < 4; ++nb2) moe_ldsm4(b1[nb2*2][0], b1[nb2*2][1], b1[nb2*2+1][0], b1[nb2*2+1][1], sB + moe_swz64(b_r0 + nb2 * 16, 2 + b_c0));
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni)
                        mma_s8_m16n8k32(c_blk[mi][ni], a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[ni][0], b0[ni][1], c_blk[mi][ni]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni)
                        mma_s8_m16n8k32(c_blk[mi][ni], a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[ni][0], b1[ni][1], c_blk[mi][ni]);
                if (st_idx + 1 < n_stages) unpack_B_generic(cur ^ 1, (st_idx + 1) >> 2, (st_idx + 1) & 3);
            }
        }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const float xs0 = sXs_g[wm * 32 + mi * 16 + grp];
            const float xs1 = sXs_g[wm * 32 + mi * 16 + grp + 8];
            #pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const float ws0 = sWs_g[wn * (WN_TILES * 8) + ni * 8 + 2 * tig];
                const float ws1 = sWs_g[wn * (WN_TILES * 8) + ni * 8 + 2 * tig + 1];
                acc[mi][ni][0] = fmaf(static_cast<float>(c_blk[mi][ni][0]), ieee_mul_rn(xs0, ws0), acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(static_cast<float>(c_blk[mi][ni][1]), ieee_mul_rn(xs0, ws1), acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(static_cast<float>(c_blk[mi][ni][2]), ieee_mul_rn(xs1, ws0), acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(static_cast<float>(c_blk[mi][ni][3]), ieee_mul_rn(xs1, ws1), acc[mi][ni][3]);
            }
        }
    }
    // Wide coalesced 16-byte BF16 stores via quad_transpose (4x better DRAM coalescing!)
    auto quad_transpose = [](uint32_t (&w)[4], int q) __attribute__((always_inline)) {
        #pragma unroll
        for (int x = 2; x >= 1; x >>= 1) {
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                if (a & x) continue;
                const bool hi = (q & x) != 0;
                const uint32_t got = __shfl_xor_sync(0xFFFFFFFFu, hi ? w[a] : w[a | x], x);
                if (hi) w[a] = got;
                else    w[a | x] = got;
            }
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int lr0 = wm * 32 + mi * 16 + grp;
        const int lr1 = lr0 + 8;
        const int or0 = (lr0 < count) ? ((sorted_out_rows != nullptr) ? sorted_out_rows[start + lr0] : (start + lr0)) : -1;
        const int or1 = (lr1 < count) ? ((sorted_out_rows != nullptr) ? sorted_out_rows[start + lr1] : (start + lr1)) : -1;
        if constexpr (sizeof(OutT) == 2) {
            #pragma unroll
            for (int j = 0; j < WN_TILES; j += 4) {
                uint32_t w0[4], w1[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[mi][j + i][0], acc[mi][j + i][1]);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[mi][j + i][2], acc[mi][j + i][3]);
                    w0[i] = *reinterpret_cast<const uint32_t*>(&b0);
                    w1[i] = *reinterpret_cast<const uint32_t*>(&b1);
                }
                quad_transpose(w0, tig);
                quad_transpose(w1, tig);
                const int gn = n0 + wn * (WN_TILES * 8) + (j + tig) * 8;
                if (gn + 7 < N) {
                    if (or0 >= 0) *reinterpret_cast<uint4*>(&y[static_cast<size_t>(or0) * static_cast<size_t>(N) + gn]) = make_uint4(w0[0], w0[1], w0[2], w0[3]);
                    if (or1 >= 0) *reinterpret_cast<uint4*>(&y[static_cast<size_t>(or1) * static_cast<size_t>(N) + gn]) = make_uint4(w1[0], w1[1], w1[2], w1[3]);
                } else {
                    const uint32_t* p0 = w0;
                    const uint32_t* p1 = w1;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int c = gn + k * 2;
                        if (or0 >= 0 && c + 1 < N) *reinterpret_cast<uint32_t*>(&y[static_cast<size_t>(or0) * static_cast<size_t>(N) + c]) = p0[k];
                        else if (or0 >= 0 && c < N) *reinterpret_cast<uint16_t*>(&y[static_cast<size_t>(or0) * static_cast<size_t>(N) + c]) = static_cast<uint16_t>(p0[k] & 0xFFFFu);
                        if (or1 >= 0 && c + 1 < N) *reinterpret_cast<uint32_t*>(&y[static_cast<size_t>(or1) * static_cast<size_t>(N) + c]) = p1[k];
                        else if (or1 >= 0 && c < N) *reinterpret_cast<uint16_t*>(&y[static_cast<size_t>(or1) * static_cast<size_t>(N) + c]) = static_cast<uint16_t>(p1[k] & 0xFFFFu);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int gn0 = n0 + wn * (WN_TILES * 8) + ni * 8 + 2 * tig;
                const int gn1 = gn0 + 1;
                if (or0 >= 0 && gn0 < N) y[static_cast<size_t>(or0) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][0]);
                if (or0 >= 0 && gn1 < N) y[static_cast<size_t>(or0) * static_cast<size_t>(N) + gn1] = convert_out_rn<OutT>(acc[mi][ni][1]);
                if (or1 >= 0 && gn0 < N) y[static_cast<size_t>(or1) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][2]);
                if (or1 >= 0 && gn1 < N) y[static_cast<size_t>(or1) * static_cast<size_t>(N) + gn1] = convert_out_rn<OutT>(acc[mi][ni][3]);
            }
        }
    }
#endif
}

}  // namespace qwen4_hint

// Deterministic 1-CTA unique-expert grouper for decode/verify (`num_pairs = T * 8 <= 64`).
// Launch: grid = (1, 1, 1), block = (256, 1, 1).
extern "C" __global__ void hint_moe_group_small_kernel(
    const int32_t* __restrict__ expert_ids, // [num_pairs]
    int32_t* __restrict__ u_exp,            // [64]
    int32_t* __restrict__ u_off,            // [65]
    int32_t* __restrict__ u_pair,           // [64]
    int32_t* __restrict__ u_count,          // [1]
    int num_pairs
) {
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_w_used[8];
    __shared__ int32_t s_w_cnt[8];

    const int e = static_cast<int>(threadIdx.x); // 0..255 (1 thread per expert)
    qwen4_hint::pdl_wait();
    if (e < num_pairs && e < 64) {
        s_ids[e] = expert_ids[e];
    }
    __syncthreads();

    const int n_p = (num_pairs < 64) ? num_pairs : 64;
    int cnt = 0;
    for (int p = 0; p < n_p; ++p) {
        if (s_ids[p] == e) ++cnt;
    }
    int used = (cnt > 0) ? 1 : 0;

    // Warp inclusive scan for `used` and `cnt`
    const int lane = e & 31;
    const int wid  = e >> 5;
    int u_scan = used;
    int c_scan = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int uu = __shfl_up_sync(0xFFFFFFFFu, u_scan, off);
        const int cc = __shfl_up_sync(0xFFFFFFFFu, c_scan, off);
        if (lane >= off) { u_scan += uu; c_scan += cc; }
    }
    if (lane == 31) {
        s_w_used[wid] = u_scan;
        s_w_cnt[wid]  = c_scan;
    }
    __syncthreads();

    // Prefix across the 8 warps
    int u_base = 0;
    int c_base = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wid) {
            u_base += s_w_used[w];
            c_base += s_w_cnt[w];
        }
    }
    const int grp_idx  = u_base + u_scan - used;
    const int pair_off = c_base + c_scan - cnt;

    if (cnt > 0 && grp_idx < 64) {
        u_exp[grp_idx] = e;
        u_off[grp_idx] = pair_off;
        int k = 0;
        for (int p = 0; p < n_p; ++p) {
            if (s_ids[p] == e) {
                u_pair[pair_off + k] = p;
                ++k;
            }
        }
    }
    if (e == 255) {
        const int tot_used  = u_base + u_scan;
        const int tot_pairs = c_base + c_scan;
        u_count[0] = tot_used;
        u_off[tot_used] = tot_pairs;
    }
    qwen4_hint::pdl_trigger();
}

namespace qwen4_hint {
// ----------------------------------------------------------------------------
// 5. High-occupancy 2-CTA/SM 64x128x64 Grouped MoE TC GEMM (`Bits in {2, 4, 8}`).
//    - Halves per-expert last-tile padding waste vs BM=128 (`-6%` fewer tiles!)
//    - 2 independent CTAs/SM (16 warps/SM, 256 threads/CTA, 0 spills) hide
//      `__syncthreads()`, `cp.async`, and epilogue stalls!
// ----------------------------------------------------------------------------
// Launch: grid = ((N + 127) / 128, num_m_tiles, 1), block = (256, 1, 1)
//         shared: W8 = 36864, W4 = 46592, W2 = 40960.
template <int Bits, typename OutT>
__device__ __forceinline__ void hint_moe_gemm_tc64m_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_x_rows,
    const int32_t* __restrict__ sorted_out_rows,
    OutT* __restrict__ y,
    int num_m_tiles,
    int N,
    int K,
    int x_s_stride_row,
    int x_s_stride_blk
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_mscales; (void)w_scales;
    (void)tile_expert; (void)tile_start; (void)tile_count; (void)sorted_x_rows; (void)sorted_out_rows;
    (void)y; (void)num_m_tiles; (void)N; (void)K; (void)x_s_stride_row; (void)x_s_stride_blk;
#else
    using P = HintV2Params<Bits>;
    constexpr int BM = 64, BN = 128, BK = 64, STAGES = 3;
    const int tm = static_cast<int>(blockIdx.y);
    if (tm >= num_m_tiles) return;
    const int e = tile_expert[tm];
    const int start = tile_start[tm];
    const int count = tile_count[tm];
    if (e < 0 || count <= 0) return;

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    __shared__ float   sXs_buf[2][BM];
    __shared__ float   sWs_buf[2][BN];
    __shared__ int32_t sXRow[BM];
    __shared__ int32_t sOutRow[BM];

    int8_t*  sA_all   = reinterpret_cast<int8_t*>(dyn_smem);
    uint8_t* sWc_all  = nullptr;
    uint8_t* sWh_all  = nullptr;
    uint8_t* sWm_all  = nullptr;
    int8_t*  sB_all   = nullptr;
    uint4*   sLut4_v4 = nullptr;
    uint2*   sLut3_v2 = nullptr;
    if constexpr (Bits == 8) {
        sB_all = sA_all + STAGES * BM * BK;
    } else if constexpr (Bits == 4) {
        sWc_all  = reinterpret_cast<uint8_t*>(sA_all + STAGES * BM * BK);
        sWm_all  = sWc_all + STAGES * BN * 32;
        sB_all   = reinterpret_cast<int8_t*>(sWm_all + STAGES * BN * 4);
        sLut4_v4 = reinterpret_cast<uint4*>(sB_all + 2 * BN * BK);
    } else if constexpr (Bits == 3) {
        sWc_all  = reinterpret_cast<uint8_t*>(sA_all + STAGES * BM * BK);
        sWh_all  = sWc_all + STAGES * BN * 16;
        sWm_all  = sWh_all + STAGES * BN * 8;
        sB_all   = reinterpret_cast<int8_t*>(sWm_all + STAGES * BN * 4);
        sLut3_v2 = reinterpret_cast<uint2*>(sB_all + 2 * BN * BK);
    } else {
        sWc_all = reinterpret_cast<uint8_t*>(sA_all + STAGES * BM * BK);
        sWm_all = sWc_all + STAGES * BN * 16;
        sB_all  = reinterpret_cast<int8_t*>(sWm_all + 2 * BN * 24);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int wm = warp_id >> 2;  // 0..1 -> 32 rows (2x16)
    const int wn = warp_id & 3;   // 0..3 -> 32 cols (4x8)
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);

    if constexpr (Bits == 4) sLut4_v4[tid] = kHint4Lut[tid];
    if constexpr (Bits == 3) sLut3_v2[tid] = kHint3Lut[tid];
    const uint32_t lut2_reg = (Bits == 2)
        ? static_cast<uint32_t>(pack_i8x4(
              decode_level<2>(0u, lane), decode_level<2>(1u, lane),
              decode_level<2>(2u, lane), decode_level<2>(3u, lane)))
        : 0u;
    if (tid < BM) {
        if (tid < count) {
            sXRow[tid]   = (sorted_x_rows   != nullptr) ? sorted_x_rows[start + tid]   : (start + tid);
            sOutRow[tid] = (sorted_out_rows != nullptr) ? sorted_out_rows[start + tid] : (start + tid);
        } else {
            sXRow[tid] = -1;
            sOutRow[tid] = -1;
        }
    }
    __syncthreads();

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int nb = K >> 8;
    const size_t w_c_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_m_stride = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const size_t exp_row_base = static_cast<size_t>(e) * static_cast<size_t>(N);

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto issue_A = [&](int st, int k_off) {
        int8_t* sA = sA_all + st * BM * BK;
        const int row = tid >> 2;
        const int c16 = tid & 3;
        const int xr = sXRow[row];
        const bool ok = xr >= 0;
        moe_cp16_z(sA + moe_swz64(row, c16),
                   x_q + (ok ? static_cast<size_t>(xr) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
    };
    auto issue_B8 = [&](int st, int k_off) {
        int8_t* sB = sB_all + st * BN * BK;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int c16 = id & 3;
            const int gn = n0 + row;
            const bool ok = gn < N;
            moe_cp16_z(sB + moe_swz64(row, c16),
                       w_codes + (ok ? (exp_row_base + static_cast<size_t>(gn)) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
        }
    };
    auto issue_B4_raw = [&](int st, int st_idx) {
        const int g = st_idx >> 2;
        const int qk = st_idx & 3;
        uint8_t* sWc = sWc_all + st * BN * 32;
        uint8_t* sWm = sWm_all + st * BN * 4;
        {
            const int row = tid >> 1;
            const int h16 = tid & 1;
            const int gn = n0 + row;
            const bool ok = gn < N;
            const uint8_t* src = w_codes + (ok ? (exp_row_base + static_cast<size_t>(gn)) * w_c_stride : 0u)
                                 + static_cast<size_t>(g) * 128u + qk * 32 + h16 * 16;
            moe_cp16_z(sWc + row * 32 + h16 * 16, src, ok);
        }
        if (tid < BN) {
            const int gn = n0 + tid;
            const bool ok = gn < N;
            const uint8_t* src = w_mscales + (ok ? (exp_row_base + static_cast<size_t>(gn)) * w_m_stride : 0u)
                                 + static_cast<size_t>(g) * 16u + qk * 4;
            moe_cp4_z(sWm + tid * 4, src, ok);
        }
    };
    auto unpack_B4_to = [&](int st_src, int sb_slot) {
        const uint8_t* sWc = sWc_all + st_src * BN * 32;
        const uint8_t* sWm = sWm_all + st_src * BN * 4;
        int8_t* sB = sB_all + sb_slot * BN * BK;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int c16 = id & 3;
            const uint32_t sel = static_cast<uint32_t>(sWm[row * 4 + c16]);
            const uint2 pk = *reinterpret_cast<const uint2*>(sWc + row * 32 + c16 * 8);
            const uint4 tbl = sLut4_v4[sel];
            *reinterpret_cast<int4*>(sB + moe_swz64(row, c16)) =
                make_int4(dec4_prmt_asm(tbl, pk.x & 0xFFFFu), dec4_prmt_asm(tbl, pk.x >> 16),
                          dec4_prmt_asm(tbl, pk.y & 0xFFFFu), dec4_prmt_asm(tbl, pk.y >> 16));
        }
    };
    auto issue_B2_raw = [&](int st, int st_idx) {
        const int g = st_idx >> 2;
        const int qk = st_idx & 3;
        uint8_t* sWc = sWc_all + st * BN * 16;
        if (tid < BN) {
            const int gn = n0 + tid;
            const bool ok = gn < N;
            const uint8_t* src = w_codes + (ok ? (exp_row_base + static_cast<size_t>(gn)) * w_c_stride : 0u)
                                 + static_cast<size_t>(g) * 64u + qk * 16;
            moe_cp16_z(sWc + tid * 16, src, ok);
        }
    };
    auto load_B2_mscales = [&](int g_idx) {
        if constexpr (Bits == 2) {
            uint8_t* sWm_g = sWm_all + (g_idx & 1) * BN * 24;
            if (tid < BN) {
                const int gn = n0 + tid;
                uint32_t* d32 = reinterpret_cast<uint32_t*>(sWm_g + tid * 24);
                if (gn < N) {
                    const uint32_t* m32 = reinterpret_cast<const uint32_t*>(
                        w_mscales + (exp_row_base + static_cast<size_t>(gn)) * w_m_stride + static_cast<size_t>(g_idx) * 20u);
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) d32[w] = m32[w];
                } else {
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) d32[w] = 0u;
                }
            }
        }
    };
    auto unpack_B2_to = [&](int st_src, int sb_slot, int st_idx) {
        const int g_idx = st_idx >> 2;
        const int qk = st_idx & 3;
        const uint8_t* sWc = sWc_all + st_src * BN * 16;
        const uint8_t* sWm_g = sWm_all + (g_idx & 1) * BN * 24;
        int8_t* sB = sB_all + sb_slot * BN * BK;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int c16 = id & 3;
            const uint32_t g16 = static_cast<uint32_t>(qk * 4 + c16);
            const uint8_t* mb = sWm_g + row * 24;
            const uint32_t lo_byte = static_cast<uint32_t>(mb[g16]);
            const uint32_t hi_byte = static_cast<uint32_t>(mb[16u + (g16 >> 2)]);
            const uint32_t sh = (g16 & 3u) * 2u;
            const uint32_t sel0 = (lo_byte & 0xFu) | (((hi_byte >> sh) & 1u) << 4);
            const uint32_t sel1 = (lo_byte >> 4)   | (((hi_byte >> (sh + 1u)) & 1u) << 4);
            const uint32_t tbl0 = __shfl_sync(0xFFFFFFFFu, lut2_reg, sel0);
            const uint32_t tbl1 = __shfl_sync(0xFFFFFFFFu, lut2_reg, sel1);
            const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(sWc + row * 16 + c16 * 4);
            const uint32_t p0 = raw4 & 0x00FF00FFu;
            const uint32_t t0 = (p0 & 0x000F000Fu) | ((p0 & 0x00F000F0u) << 4);
            const uint32_t s0 = (t0 & 0x03030303u) | ((t0 & 0x0C0C0C0Cu) << 2);
            const uint32_t p1 = (raw4 >> 8) & 0x00FF00FFu;
            const uint32_t t1 = (p1 & 0x000F000Fu) | ((p1 & 0x00F000F0u) << 4);
            const uint32_t s1 = (t1 & 0x03030303u) | ((t1 & 0x0C0C0C0Cu) << 2);
            *reinterpret_cast<int4*>(sB + moe_swz64(row, c16)) = make_int4(
                static_cast<int32_t>(__byte_perm(tbl0, 0u, s0)),
                static_cast<int32_t>(__byte_perm(tbl0, 0u, s0 >> 16)),
                static_cast<int32_t>(__byte_perm(tbl1, 0u, s1)),
                static_cast<int32_t>(__byte_perm(tbl1, 0u, s1 >> 16))
            );
        }
    };

    auto issue_B3_raw = [&](int st, int st_idx) {
        const int g = st_idx >> 2;
        const int qk = st_idx & 3;
        uint8_t* sWc = sWc_all + st * BN * 16;
        uint8_t* sWh = sWh_all + st * BN * 8;
        uint8_t* sWm = sWm_all + st * BN * 4;
        if (tid < BN) {
            const int gn = n0 + tid;
            const bool ok = gn < N;
            const uint8_t* row_c = w_codes + (ok ? (exp_row_base + static_cast<size_t>(gn)) * w_c_stride : 0u)
                                   + static_cast<size_t>(g) * 96u;
            moe_cp16_z(sWc + tid * 16, row_c + qk * 16, ok);
            moe_cp8_z(sWh + tid * 8, row_c + 64u + qk * 8, ok);
            const uint8_t* row_m = w_mscales + (ok ? (exp_row_base + static_cast<size_t>(gn)) * w_m_stride : 0u)
                                   + static_cast<size_t>(g) * 16u + qk * 4;
            moe_cp4_z(sWm + tid * 4, row_m, ok);
        }
    };
    auto unpack_B3_to = [&](int st_src, int sb_slot) {
        const uint8_t* sWc = sWc_all + st_src * BN * 16;
        const uint8_t* sWh = sWh_all + st_src * BN * 8;
        const uint8_t* sWm = sWm_all + st_src * BN * 4;
        int8_t* sB = sB_all + sb_slot * BN * BK;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int c16 = id & 3;
            const uint32_t sel = static_cast<uint32_t>(sWm[row * 4 + c16]);
            const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(sWc + row * 16 + c16 * 4);
            const uint32_t hi16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sWh + row * 8 + c16 * 2));
            const uint2 tbl = sLut3_v2[sel];
            int32_t w0, w1, w2, w3;
            dec3_g16_prmt(tbl, raw4, hi16, w0, w1, w2, w3);
            *reinterpret_cast<int4*>(sB + moe_swz64(row, c16)) = make_int4(w0, w1, w2, w3);
        }
    };

    const int n_stages = nb * 4;
    if constexpr (Bits == 2) load_B2_mscales(0);
    if constexpr (Bits == 8) {
        issue_A(0, 0); issue_B8(0, 0); asm volatile("cp.async.commit_group;\n" ::);
        if (n_stages > 1) { issue_A(1, BK); issue_B8(1, BK); }
        asm volatile("cp.async.commit_group;\n" ::);
    } else {
        issue_A(0, 0);
        if constexpr (Bits == 4) issue_B4_raw(0, 0);
        else if constexpr (Bits == 3) issue_B3_raw(0, 0);
        else issue_B2_raw(0, 0);
        asm volatile("cp.async.commit_group;\n" ::);
        if (n_stages > 1) {
            issue_A(1, BK);
            if constexpr (Bits == 4) issue_B4_raw(1, 1);
            else if constexpr (Bits == 3) issue_B3_raw(1, 1);
            else issue_B2_raw(1, 1);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        if constexpr (Bits == 4) unpack_B4_to(0, 0);
        else if constexpr (Bits == 3) unpack_B3_to(0, 0);
        else unpack_B2_to(0, 0, 0);
    }

    const int a_r0 = wm * 32 + static_cast<int>(lane & 15u);
    const int a_c0 = static_cast<int>(lane >> 4);
    const int b_r0 = wn * 32 + static_cast<int>(lane & 7u) + (static_cast<int>(lane >> 4) << 3);
    const int b_c0 = static_cast<int>((lane >> 3) & 1u);

    int cur_st = 0;
    for (int g = 0; g < nb; ++g) {
        int32_t c_blk[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                c_blk[mi][ni][0] = c_blk[mi][ni][1] = c_blk[mi][ni][2] = c_blk[mi][ni][3] = 0;

        float* sXs_g = &sXs_buf[g & 1][0];
        float* sWs_g = &sWs_buf[g & 1][0];
        if (tid < BM) {
            const int xr = sXRow[tid];
            sXs_g[tid] = (xr >= 0) ? x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row)
                                         + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)] : 0.0f;
        } else if (tid < BM + BN) {
            const int gn = n0 + (tid - BM);
            sWs_g[tid - BM] = (gn < N) ? w_scales[(exp_row_base + static_cast<size_t>(gn)) * static_cast<size_t>(nb)
                                                  + static_cast<size_t>(g)] : 0.0f;
        }
        if constexpr (Bits == 2) {
            if (g + 1 < nb) load_B2_mscales(g + 1);
        }

        #pragma unroll
        for (int qk = 0; qk < 4; ++qk) {
            const int st_idx = g * 4 + qk;
            const int cur = cur_st;
            const int nxt_st = (cur == 2) ? 0 : (cur + 1);
            const int pre_st = (nxt_st == 2) ? 0 : (nxt_st + 1);
            const int8_t* sB;
            if constexpr (Bits == 8) {
                asm volatile("cp.async.wait_group 1;\n" ::);
                __syncthreads();
                const int pre = st_idx + 2;
                if (pre < n_stages) { issue_A(pre_st, pre * BK); issue_B8(pre_st, pre * BK); }
                asm volatile("cp.async.commit_group;\n" ::);
                sB = sB_all + cur * BN * BK;
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
                __syncthreads();
                const int pre = st_idx + 2;
                if (pre < n_stages) {
                    issue_A(pre_st, pre * BK);
                    if constexpr (Bits == 4)      issue_B4_raw(pre_st, pre);
                    else if constexpr (Bits == 3) issue_B3_raw(pre_st, pre);
                    else                          issue_B2_raw(pre_st, pre);
                }
                asm volatile("cp.async.commit_group;\n" ::);
                sB = sB_all + (st_idx & 1) * BN * BK;
            }

            const int8_t* sA = sA_all + cur * BM * BK;
            uint32_t a[2][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) moe_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + moe_swz64(a_r0 + mi * 16, a_c0));
            #pragma unroll
            for (int nb2 = 0; nb2 < 2; ++nb2) moe_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + moe_swz64(b_r0 + nb2 * 16, b_c0));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) moe_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + moe_swz64(a_r0 + mi * 16, 2 + a_c0));
            #pragma unroll
            for (int nb2 = 0; nb2 < 2; ++nb2) moe_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + moe_swz64(b_r0 + nb2 * 16, 2 + b_c0));

            if constexpr (Bits != 8) {
                const int nxt_idx = st_idx + 1;
                if (nxt_idx < n_stages) {
                    if constexpr (Bits == 4)      unpack_B4_to(nxt_st, (st_idx & 1) ^ 1);
                    else if constexpr (Bits == 3) unpack_B3_to(nxt_st, (st_idx & 1) ^ 1);
                    else                          unpack_B2_to(nxt_st, (st_idx & 1) ^ 1, nxt_idx);
                }
            }

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);

            cur_st = nxt_st;
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const float xs0 = sXs_g[wm * 32 + mi * 16 + grp];
            const float xs1 = sXs_g[wm * 32 + mi * 16 + grp + 8];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const float ws0 = sWs_g[wn * 32 + ni * 8 + 2 * tig];
                const float ws1 = sWs_g[wn * 32 + ni * 8 + 2 * tig + 1];
                acc[mi][ni][0] = fmaf(static_cast<float>(c_blk[mi][ni][0]), ieee_mul_rn(xs0, ws0), acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(static_cast<float>(c_blk[mi][ni][1]), ieee_mul_rn(xs0, ws1), acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(static_cast<float>(c_blk[mi][ni][2]), ieee_mul_rn(xs1, ws0), acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(static_cast<float>(c_blk[mi][ni][3]), ieee_mul_rn(xs1, ws1), acc[mi][ni][3]);
            }
        }
    }
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int out0 = sOutRow[wm * 32 + mi * 16 + grp];
        const int out1 = sOutRow[wm * 32 + mi * 16 + grp + 8];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn0 = n0 + wn * 32 + ni * 8 + 2 * tig;
            if constexpr (sizeof(OutT) == 2) {
                if (out0 >= 0 && gn0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&y[static_cast<size_t>(out0) * static_cast<size_t>(N) + gn0]) = __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                else if (out0 >= 0 && gn0 < N) y[static_cast<size_t>(out0) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][0]);
                if (out1 >= 0 && gn0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&y[static_cast<size_t>(out1) * static_cast<size_t>(N) + gn0]) = __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
                else if (out1 >= 0 && gn0 < N) y[static_cast<size_t>(out1) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][2]);
            } else {
                const int gn1 = gn0 + 1;
                if (out0 >= 0 && gn0 < N) y[static_cast<size_t>(out0) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][0]);
                if (out0 >= 0 && gn1 < N) y[static_cast<size_t>(out0) * static_cast<size_t>(N) + gn1] = convert_out_rn<OutT>(acc[mi][ni][1]);
                if (out1 >= 0 && gn0 < N) y[static_cast<size_t>(out1) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][2]);
                if (out1 >= 0 && gn1 < N) y[static_cast<size_t>(out1) * static_cast<size_t>(N) + gn1] = convert_out_rn<OutT>(acc[mi][ni][3]);
            }
        }
    }
#endif
}
}  // namespace qwen4_hint

// 2x-LUT-amortized W4 Grouped MoE GEMV (8 rows/CTA = 2 rows/warp -> 2x less sLut4 overhead!).
// Launch: grid = ((N + 7) / 8, num_pairs, 1), block = (128, 1, 1).
extern "C" __global__ void hint_moe_gemv_grouped_r8_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_pair, const int32_t* __restrict__ u_count,
    float* __restrict__ y,
    int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk
) {
    using P = qwen4_hint::HintV2Params<4>;
    __shared__ uint4 sLut4_buf[256];
    const int tid = static_cast<int>(threadIdx.x);
    sLut4_buf[tid]       = qwen4_hint::kHint4Lut[tid];
    sLut4_buf[tid + 128] = qwen4_hint::kHint4Lut[tid + 128];
    qwen4_hint::pdl_wait();
    __syncthreads();
    const int grp = static_cast<int>(blockIdx.y);
    if (grp >= u_count[0]) return;

    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const uint32_t sub_blk = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    const int e = u_exp[grp];
    const int p0 = u_off[grp];
    const int p1 = u_off[grp + 1];
    const int cnt = p1 - p0;
    if (cnt <= 0) return;

    const int nb = K >> 8;
    const size_t w_c_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_m_stride = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const int n_base = static_cast<int>(blockIdx.x) * 8 + warp_id * 2;
    const bool active_lane = (lane < static_cast<uint32_t>(cnt));
    const int my_pair = active_lane ? u_pair[p0 + static_cast<int>(lane)] : 0;
    const int my_xr = my_pair >> pair_shift;
    const size_t my_xsb = static_cast<size_t>(my_xr) * static_cast<size_t>(x_s_stride_row);

    int xrows[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) xrows[j] = __shfl_sync(0xFFFFFFFFu, my_xr, j);

    #pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        const int n = n_base + ri;
        if (n >= N) break;
        const size_t row_idx = static_cast<size_t>(e) * static_cast<size_t>(N) + static_cast<size_t>(n);
        const uint8_t* wc_row = w_codes + row_idx * w_c_stride;
        const uint8_t* wm_row = w_mscales + row_idx * w_m_stride;
        const float* w_sc_row = w_scales + row_idx * static_cast<size_t>(nb);
        float my_acc = 0.0f;

        if (cnt <= 4) {
            for (int g = 0; g < nb; g += 2) {
                const int gb = g + static_cast<int>(sub_blk);
                const uint8_t* cb = wc_row + static_cast<size_t>(gb) * P::code_bytes_per_block;
                const uint8_t* mb = wm_row + static_cast<size_t>(gb) * P::mscales_bytes_per_block;
                const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                const uint2 pk = *reinterpret_cast<const uint2*>(cb + sub_lane * 8u);
                const uint4 tbl = sLut4_buf[sel];
                const int32_t w0 = qwen4_hint::dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                const int32_t w1 = qwen4_hint::dec4_prmt_asm(tbl, pk.x >> 16);
                const int32_t w2 = qwen4_hint::dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                const int32_t w3 = qwen4_hint::dec4_prmt_asm(tbl, pk.y >> 16);
                const size_t k_off = (static_cast<size_t>(gb) << 8) + sub_lane * 16u;

                int32_t d[4] = { 0, 0, 0, 0 };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < cnt) {
                        const int4 xv = *reinterpret_cast<const int4*>(x_q + static_cast<size_t>(xrows[j]) * static_cast<size_t>(K) + k_off);
                        int32_t dot = __dp4a(xv.x, w0, 0);
                        dot = __dp4a(xv.y, w1, dot);
                        dot = __dp4a(xv.z, w2, dot);
                        dot = __dp4a(xv.w, w3, dot);
                        d[j] = dot;
                    }
                }
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    d[0] += __shfl_xor_sync(0xFFFFFFFFu, d[0], off);
                    d[1] += __shfl_xor_sync(0xFFFFFFFFu, d[1], off);
                    d[2] += __shfl_xor_sync(0xFFFFFFFFu, d[2], off);
                    d[3] += __shfl_xor_sync(0xFFFFFFFFu, d[3], off);
                }
                const int32_t sel_d = (sub_lane == 0u) ? d[0] : (sub_lane == 1u) ? d[1] : (sub_lane == 2u) ? d[2] : d[3];
                const int32_t d1 = __shfl_sync(0xFFFFFFFFu, sel_d, lane | 16u);
                if (active_lane) {
                    const float ws0 = w_sc_row[g];
                    const float ws1 = w_sc_row[g + 1];
                    const float xs0 = x_s[my_xsb + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)];
                    const float xs1 = x_s[my_xsb + static_cast<size_t>(g + 1) * static_cast<size_t>(x_s_stride_blk)];
                    my_acc = fmaf(static_cast<float>(sel_d), qwen4_hint::ieee_mul_rn(xs0, ws0), my_acc);
                    my_acc = fmaf(static_cast<float>(d1),    qwen4_hint::ieee_mul_rn(xs1, ws1), my_acc);
                }
            }
        } else {
            for (int g = 0; g < nb; g += 2) {
                const int gb = g + static_cast<int>(sub_blk);
                const uint8_t* cb = wc_row + static_cast<size_t>(gb) * P::code_bytes_per_block;
                const uint8_t* mb = wm_row + static_cast<size_t>(gb) * P::mscales_bytes_per_block;
                const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                const uint2 pk = *reinterpret_cast<const uint2*>(cb + sub_lane * 8u);
                const uint4 tbl = sLut4_buf[sel];
                const int32_t w0 = qwen4_hint::dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                const int32_t w1 = qwen4_hint::dec4_prmt_asm(tbl, pk.x >> 16);
                const int32_t w2 = qwen4_hint::dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                const int32_t w3 = qwen4_hint::dec4_prmt_asm(tbl, pk.y >> 16);
                const size_t k_off = (static_cast<size_t>(gb) << 8) + sub_lane * 16u;

                int32_t d0[4], d1b[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int4 xv = *reinterpret_cast<const int4*>(x_q + static_cast<size_t>(xrows[j]) * static_cast<size_t>(K) + k_off);
                    int32_t dot = __dp4a(xv.x, w0, 0);
                    dot = __dp4a(xv.y, w1, dot);
                    dot = __dp4a(xv.z, w2, dot);
                    dot = __dp4a(xv.w, w3, dot);
                    d0[j] = dot;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (4 + j < cnt) {
                        const int4 xv = *reinterpret_cast<const int4*>(x_q + static_cast<size_t>(xrows[4 + j]) * static_cast<size_t>(K) + k_off);
                        int32_t dot = __dp4a(xv.x, w0, 0);
                        dot = __dp4a(xv.y, w1, dot);
                        dot = __dp4a(xv.z, w2, dot);
                        dot = __dp4a(xv.w, w3, dot);
                        d1b[j] = dot;
                    } else {
                        d1b[j] = 0;
                    }
                }
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    d0[0]  += __shfl_xor_sync(0xFFFFFFFFu, d0[0],  off);
                    d0[1]  += __shfl_xor_sync(0xFFFFFFFFu, d0[1],  off);
                    d0[2]  += __shfl_xor_sync(0xFFFFFFFFu, d0[2],  off);
                    d0[3]  += __shfl_xor_sync(0xFFFFFFFFu, d0[3],  off);
                    d1b[0] += __shfl_xor_sync(0xFFFFFFFFu, d1b[0], off);
                    d1b[1] += __shfl_xor_sync(0xFFFFFFFFu, d1b[1], off);
                    d1b[2] += __shfl_xor_sync(0xFFFFFFFFu, d1b[2], off);
                    d1b[3] += __shfl_xor_sync(0xFFFFFFFFu, d1b[3], off);
                }
                const int32_t sel_lo = (sub_lane == 0u) ? d0[0] : (sub_lane == 1u) ? d0[1] : (sub_lane == 2u) ? d0[2] : d0[3];
                const int32_t sel_hi = (sub_lane == 4u) ? d1b[0] : (sub_lane == 5u) ? d1b[1] : (sub_lane == 6u) ? d1b[2] : d1b[3];
                const int32_t sel_d = (sub_lane < 4u) ? sel_lo : sel_hi;
                const int32_t d_hi = __shfl_sync(0xFFFFFFFFu, sel_d, lane | 16u);
                if (active_lane) {
                    const float ws0 = w_sc_row[g];
                    const float ws1 = w_sc_row[g + 1];
                    const float xs0 = x_s[my_xsb + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)];
                    const float xs1 = x_s[my_xsb + static_cast<size_t>(g + 1) * static_cast<size_t>(x_s_stride_blk)];
                    my_acc = fmaf(static_cast<float>(sel_d), qwen4_hint::ieee_mul_rn(xs0, ws0), my_acc);
                    my_acc = fmaf(static_cast<float>(d_hi),  qwen4_hint::ieee_mul_rn(xs1, ws1), my_acc);
                }
            }
        }
        if (active_lane) {
            y[static_cast<size_t>(my_pair) * static_cast<size_t>(N) + static_cast<size_t>(n)] = my_acc;
        }
    }
    qwen4_hint::pdl_trigger();
}

// ----------------------------------------------------------------------------
// 6. Wave 4 Zero-SMEM `quad_transpose` Grouped MoE Verify (`mma.sync.m16n8k32`,
//    4 warps/CTA, 64 rows/CTA, ZERO SMEM, ZERO barriers, 0-ULP bit-exact!).
//    Proved 22.64+10.99=33.63 us (W4) and 17.57+8.60=26.17 us (W2) at M=8!
//    Launch: grid = ((N + 63) / 64, max_groups, 1), block = (128, 1, 1).
// ----------------------------------------------------------------------------
namespace qwen4_hint {

__device__ __forceinline__ void moe_quad_transpose(uint32_t (&w)[4], int q) {
    #pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a & x) continue;
            const bool hi = (q & x) != 0;
            const uint32_t got = __shfl_xor_sync(0xFFFFFFFFu, hi ? w[a] : w[a | x], x);
            if (hi) w[a] = got; else w[a | x] = got;
        }
    }
}

template <int Bits>
__device__ __forceinline__ void hint_moe_imma_qt_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ u_exp,
    const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_pair,
    const int32_t* __restrict__ u_count,
    float* __restrict__ y,
    int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_mscales; (void)w_scales;
    (void)u_exp; (void)u_off; (void)u_pair; (void)u_count; (void)y;
    (void)N; (void)K; (void)pair_shift; (void)x_s_stride_row; (void)x_s_stride_blk;
#else
    using P = HintV2Params<Bits>;
    pdl_wait();
    const int g_id = static_cast<int>(blockIdx.y);
    if (g_id >= u_count[0]) return;
    const int e = u_exp[g_id];
    const int p0 = u_off[g_id];
    const int cnt = u_off[g_id + 1] - p0;
    if (cnt <= 0) return;

    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
    const int nb = K >> 8;
    const size_t exp_base = static_cast<size_t>(e) * static_cast<size_t>(N);
    const size_t wc_st = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t wm_st = static_cast<size_t>(nb) * P::mscales_bytes_per_block;

    // Wave 10f: Hybrid `cnt == 1` coalesced zero-K-loop `__dp4a` path for W2 (~75% of routed experts at M=8!).
    // Reuses `x0..x3` in registers across 16 rows (GU) / 4x4 rows (DN), 100% coalesced LDG.128, zero `wv[16]` bloat,
    // strict IEEE ascending B256F fold (0-ULP bit-exact), keeping 1024-CTA grid for Lane 1 Shared Expert overlap!
    if constexpr (Bits == 2) {
        if (cnt == 1 && (K == 2048 || K == 512)) {
            const int pr = u_pair[p0];
            const int xr = pr >> pair_shift;
            const int n_base = (static_cast<int>(blockIdx.x) * 4 + wid) * 16;
            const uint32_t lut2_reg = static_cast<uint32_t>(pack_i8x4(
                decode_level<2>(0u, lane), decode_level<2>(1u, lane),
                decode_level<2>(2u, lane), decode_level<2>(3u, lane)));
            auto dp4a_w2_word = [&](uint32_t r4, uint32_t lo_b, uint32_t hi_b, uint32_t sh, int4 xv, int32_t dot) __attribute__((always_inline)) -> int32_t {
                const uint32_t tbl0 = __shfl_sync(0xFFFFFFFFu, lut2_reg, (lo_b & 0xFu) | (((hi_b >> sh) & 1u) << 4));
                const uint32_t tbl1 = __shfl_sync(0xFFFFFFFFu, lut2_reg, (lo_b >> 4) | (((hi_b >> (sh + 1u)) & 1u) << 4));
                const uint32_t p0b = r4 & 0x00FF00FFu;
                const uint32_t t0b = (p0b & 0x000F000Fu) | ((p0b & 0x00F000F0u) << 4);
                const uint32_t s0b = (t0b & 0x03030303u) | ((t0b & 0x0C0C0C0Cu) << 2);
                const uint32_t p1b = (r4 >> 8) & 0x00FF00FFu;
                const uint32_t t1b = (p1b & 0x000F000Fu) | ((p1b & 0x00F000F0u) << 4);
                const uint32_t s1b = (t1b & 0x03030303u) | ((t1b & 0x0C0C0C0Cu) << 2);
                dot = __dp4a(xv.x, static_cast<int32_t>(__byte_perm(tbl0, 0u, s0b)), dot);
                dot = __dp4a(xv.y, static_cast<int32_t>(__byte_perm(tbl0, 0u, s0b >> 16)), dot);
                dot = __dp4a(xv.z, static_cast<int32_t>(__byte_perm(tbl1, 0u, s1b)), dot);
                dot = __dp4a(xv.w, static_cast<int32_t>(__byte_perm(tbl1, 0u, s1b >> 16)), dot);
                return dot;
            };
            if (K == 2048) {
                const uint32_t g = lane >> 2;
                const uint32_t q64 = lane & 3u;
                const int8_t* xp = x_q + static_cast<size_t>(xr) * 2048u + lane * 64u;
                const int4 x0 = *reinterpret_cast<const int4*>(xp + 0);
                const int4 x1 = *reinterpret_cast<const int4*>(xp + 16);
                const int4 x2 = *reinterpret_cast<const int4*>(xp + 32);
                const int4 x3 = *reinterpret_cast<const int4*>(xp + 48);
                const float xs_g = (q64 == 0u)
                    ? x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)]
                    : 0.0f;
                for (int rn = 0; rn < 16; ++rn) {
                    const int n = n_base + rn;
                    if (n >= N) break;
                    const size_t r = exp_base + static_cast<size_t>(n);
                    const uint4 cv = __ldcs(reinterpret_cast<const uint4*>(w_codes + r * 512u + lane * 16u));
                    const uint32_t lo_w = __ldcs(reinterpret_cast<const uint32_t*>(w_mscales + r * 160u + g * 20u + q64 * 4u));
                    const uint32_t hi_b = static_cast<uint32_t>(__ldcs(w_mscales + r * 160u + g * 20u + 16u + q64));
                    const float ws_g = (q64 == 0u) ? __ldcs(w_scales + r * 8u + g) : 0.0f;
                    int32_t dot = dp4a_w2_word(cv.x, lo_w & 0xFFu, hi_b, 0u, x0, 0);
                    dot = dp4a_w2_word(cv.y, (lo_w >> 8) & 0xFFu, hi_b, 2u, x1, dot);
                    dot = dp4a_w2_word(cv.z, (lo_w >> 16) & 0xFFu, hi_b, 4u, x2, dot);
                    dot = dp4a_w2_word(cv.w, (lo_w >> 24) & 0xFFu, hi_b, 6u, x3, dot);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                    const float term = (q64 == 0u) ? ieee_mul_rn(xs_g, ws_g) : 0.0f;
                    float acc = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const int32_t db = __shfl_sync(0xFFFFFFFFu, dot, b * 4);
                        const float sb = __shfl_sync(0xFFFFFFFFu, term, b * 4);
                        if (lane == 0u) acc = fmaf(static_cast<float>(db), sb, acc);
                    }
                    if (lane == 0u) y[static_cast<size_t>(pr) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
                }
            } else {
                const uint32_t sub = lane & 7u;
                const int row_in_w = static_cast<int>(lane >> 3);
                const uint32_t g = sub >> 2;
                const uint32_t q64 = sub & 3u;
                const int8_t* xp = x_q + static_cast<size_t>(xr) * 512u + sub * 64u;
                const int4 x0 = *reinterpret_cast<const int4*>(xp + 0);
                const int4 x1 = *reinterpret_cast<const int4*>(xp + 16);
                const int4 x2 = *reinterpret_cast<const int4*>(xp + 32);
                const int4 x3 = *reinterpret_cast<const int4*>(xp + 48);
                const float xs0 = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + 0];
                const float xs1 = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(x_s_stride_blk)];
                #pragma unroll
                for (int rn4 = 0; rn4 < 4; ++rn4) {
                    const int n = n_base + rn4 * 4 + row_in_w;
                    const bool ok = (n < N);
                    const size_t r = exp_base + static_cast<size_t>(ok ? n : n_base);
                    const uint4 cv = __ldcs(reinterpret_cast<const uint4*>(w_codes + r * 128u + sub * 16u));
                    const uint32_t lo_w = __ldcs(reinterpret_cast<const uint32_t*>(w_mscales + r * 40u + g * 20u + q64 * 4u));
                    const uint32_t hi_b = static_cast<uint32_t>(__ldcs(w_mscales + r * 40u + g * 20u + 16u + q64));
                    const float ws_g = (q64 == 0u) ? __ldcs(w_scales + r * 2u + g) : 0.0f;
                    int32_t dot = dp4a_w2_word(cv.x, lo_w & 0xFFu, hi_b, 0u, x0, 0);
                    dot = dp4a_w2_word(cv.y, (lo_w >> 8) & 0xFFu, hi_b, 2u, x1, dot);
                    dot = dp4a_w2_word(cv.z, (lo_w >> 16) & 0xFFu, hi_b, 4u, x2, dot);
                    dot = dp4a_w2_word(cv.w, (lo_w >> 24) & 0xFFu, hi_b, 6u, x3, dot);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                    const int32_t d1 = __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                    const float ws1 = __shfl_xor_sync(0xFFFFFFFFu, ws_g, 4);
                    if (ok && sub == 0u) {
                        float acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs0, ws_g), 0.0f);
                        acc = fmaf(static_cast<float>(d1), ieee_mul_rn(xs1, ws1), acc);
                        y[static_cast<size_t>(pr) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
                    }
                }
            }
            pdl_trigger();
            return;
        }
    }

    // Hybrid `cnt == 1` coalesced zero-K-loop `__dp4a` path for W3 (~75% of routed experts at M=8!).
    // Reuses `x0..x3` in registers across 16 rows (GU) / 4x4 rows (DN), 100% coalesced LDG.128/64/32,
    // 2 KiB L1-resident `kHint3Lut` + 4-`prmt` decode, strict IEEE ascending B256F fold (0-ULP bit-exact),
    // keeping 1024-CTA grid for Lane 1 Shared Expert overlap!
    if constexpr (Bits == 3) {
        if (cnt == 1 && (K == 2048 || K == 512)) {
            const int pr = u_pair[p0];
            const int xr = pr >> pair_shift;
            const int n_base = (static_cast<int>(blockIdx.x) * 4 + wid) * 16;
            auto dp4a_w3_g16 = [&](uint32_t raw4, uint32_t hi16, uint32_t sel, int4 xv, int32_t dot) __attribute__((always_inline)) -> int32_t {
                const uint2 tbl = __ldg(&kHint3Lut[sel]);
                int32_t w0, w1, w2, w3;
                dec3_g16_prmt(tbl, raw4, hi16, w0, w1, w2, w3);
                dot = __dp4a(xv.x, w0, dot);
                dot = __dp4a(xv.y, w1, dot);
                dot = __dp4a(xv.z, w2, dot);
                dot = __dp4a(xv.w, w3, dot);
                return dot;
            };
            if (K == 2048) {
                const uint32_t g = lane >> 2;
                const uint32_t q64 = lane & 3u;
                const int8_t* xp = x_q + static_cast<size_t>(xr) * 2048u + lane * 64u;
                const int4 x0 = *reinterpret_cast<const int4*>(xp + 0);
                const int4 x1 = *reinterpret_cast<const int4*>(xp + 16);
                const int4 x2 = *reinterpret_cast<const int4*>(xp + 32);
                const int4 x3 = *reinterpret_cast<const int4*>(xp + 48);
                const float xs_g = (q64 == 0u)
                    ? x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)]
                    : 0.0f;
                for (int rn = 0; rn < 16; ++rn) {
                    const int n = n_base + rn;
                    if (n >= N) break;
                    const size_t r = exp_base + static_cast<size_t>(n);
                    const uint8_t* cb = w_codes + r * 768u + static_cast<size_t>(g) * 96u;
                    const uint4 cv = __ldcs(reinterpret_cast<const uint4*>(cb + q64 * 16u));
                    const uint2 hv = __ldcs(reinterpret_cast<const uint2*>(cb + 64u + q64 * 8u));
                    const uint32_t ms4 = __ldcs(reinterpret_cast<const uint32_t*>(w_mscales + r * 128u + static_cast<size_t>(g) * 16u + q64 * 4u));
                    const float ws_g = (q64 == 0u) ? __ldcs(w_scales + r * 8u + g) : 0.0f;
                    int32_t dot = dp4a_w3_g16(cv.x, hv.x & 0xFFFFu, ms4 & 0xFFu, x0, 0);
                    dot = dp4a_w3_g16(cv.y, hv.x >> 16,       (ms4 >> 8) & 0xFFu, x1, dot);
                    dot = dp4a_w3_g16(cv.z, hv.y & 0xFFFFu,   (ms4 >> 16) & 0xFFu, x2, dot);
                    dot = dp4a_w3_g16(cv.w, hv.y >> 16,       ms4 >> 24, x3, dot);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                    const float term = (q64 == 0u) ? ieee_mul_rn(xs_g, ws_g) : 0.0f;
                    float acc = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const int32_t db = __shfl_sync(0xFFFFFFFFu, dot, b * 4);
                        const float sb = __shfl_sync(0xFFFFFFFFu, term, b * 4);
                        if (lane == 0u) acc = fmaf(static_cast<float>(db), sb, acc);
                    }
                    if (lane == 0u) y[static_cast<size_t>(pr) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
                }
            } else {
                const uint32_t sub = lane & 7u;
                const int row_in_w = static_cast<int>(lane >> 3);
                const uint32_t g = sub >> 2;
                const uint32_t q64 = sub & 3u;
                const int8_t* xp = x_q + static_cast<size_t>(xr) * 512u + sub * 64u;
                const int4 x0 = *reinterpret_cast<const int4*>(xp + 0);
                const int4 x1 = *reinterpret_cast<const int4*>(xp + 16);
                const int4 x2 = *reinterpret_cast<const int4*>(xp + 32);
                const int4 x3 = *reinterpret_cast<const int4*>(xp + 48);
                const float xs0 = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + 0];
                const float xs1 = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(x_s_stride_blk)];
                #pragma unroll
                for (int rn4 = 0; rn4 < 4; ++rn4) {
                    const int n = n_base + rn4 * 4 + row_in_w;
                    const bool ok = (n < N);
                    const size_t r = exp_base + static_cast<size_t>(ok ? n : n_base);
                    const uint8_t* cb = w_codes + r * 192u + static_cast<size_t>(g) * 96u;
                    const uint4 cv = __ldcs(reinterpret_cast<const uint4*>(cb + q64 * 16u));
                    const uint2 hv = __ldcs(reinterpret_cast<const uint2*>(cb + 64u + q64 * 8u));
                    const uint32_t ms4 = __ldcs(reinterpret_cast<const uint32_t*>(w_mscales + r * 32u + static_cast<size_t>(g) * 16u + q64 * 4u));
                    const float ws_g = (q64 == 0u) ? __ldcs(w_scales + r * 2u + g) : 0.0f;
                    int32_t dot = dp4a_w3_g16(cv.x, hv.x & 0xFFFFu, ms4 & 0xFFu, x0, 0);
                    dot = dp4a_w3_g16(cv.y, hv.x >> 16,       (ms4 >> 8) & 0xFFu, x1, dot);
                    dot = dp4a_w3_g16(cv.z, hv.y & 0xFFFFu,   (ms4 >> 16) & 0xFFu, x2, dot);
                    dot = dp4a_w3_g16(cv.w, hv.y >> 16,       ms4 >> 24, x3, dot);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                    const int32_t d1 = __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                    const float ws1 = __shfl_xor_sync(0xFFFFFFFFu, ws_g, 4);
                    if (ok && sub == 0u) {
                        float acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs0, ws_g), 0.0f);
                        acc = fmaf(static_cast<float>(d1), ieee_mul_rn(xs1, ws1), acc);
                        y[static_cast<size_t>(pr) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
                    }
                }
            }
            pdl_trigger();
            return;
        }
    }

    // Wave 5: Hybrid `cnt == 1` fast `__dp4a` path for W4 (75% of routed experts at M=8 have cnt==1!).
    // Eliminates wasted M=8 MMA / quad_transpose overhead -> -1.74 ms/rd vs pure imma_qt on cold DRAM!
    if constexpr (Bits == 4) {
        if (cnt == 1) {
            const int pr = u_pair[p0];
            const int xr = pr >> pair_shift;
            const int8_t* xrow = x_q + static_cast<size_t>(xr) * static_cast<size_t>(K);
            const uint32_t sub_blk = lane >> 4;
            const uint32_t sub_lane = lane & 15u;
            const int n_base = (static_cast<int>(blockIdx.x) * 4 + wid) * 16;
            for (int rn = 0; rn < 16; ++rn) {
                const int n = n_base + rn;
                if (n >= N) break;
                const size_t r = exp_base + static_cast<size_t>(n);
                const uint8_t* wc = w_codes + r * wc_st;
                const uint8_t* wm = w_mscales + r * wm_st;
                const float* wsc = w_scales + r * static_cast<size_t>(nb);
                float acc = 0.0f;
                for (int g = 0; g < nb; g += 2) {
                    const int gb = g + static_cast<int>(sub_blk);
                    const uint8_t* cb = wc + static_cast<size_t>(gb) * 128u;
                    const uint8_t* mb = wm + static_cast<size_t>(gb) * 16u;
                    const uint32_t ms4 = __ldcs(reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u)));
                    const uint2 pk = __ldcs(reinterpret_cast<const uint2*>(cb + sub_lane * 8u));
                    const uint4 tbl = __ldg(&kHint4Lut[(ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu]);
                    const int4 xv = *reinterpret_cast<const int4*>(xrow + (static_cast<size_t>(gb) << 8) + sub_lane * 16u);
                    int32_t dot = __dp4a(xv.x, dec4_prmt_asm(tbl, pk.x & 0xFFFFu), 0);
                    dot = __dp4a(xv.y, dec4_prmt_asm(tbl, pk.x >> 16), dot);
                    dot = __dp4a(xv.z, dec4_prmt_asm(tbl, pk.y & 0xFFFFu), dot);
                    dot = __dp4a(xv.w, dec4_prmt_asm(tbl, pk.y >> 16), dot);
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                    const int32_t d1 = __shfl_sync(0xFFFFFFFFu, dot, 16);
                    if (lane == 0u) {
                        const float xs0 = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)];
                        const float xs1 = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(g + 1) * static_cast<size_t>(x_s_stride_blk)];
                        acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs0, wsc[g]), acc);
                        acc = fmaf(static_cast<float>(d1),  ieee_mul_rn(xs1, wsc[g + 1]), acc);
                    }
                }
                if (lane == 0u) y[static_cast<size_t>(pr) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
            }
            pdl_trigger();
            return;
        }
    }

    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n_base = (static_cast<int>(blockIdx.x) * 4 + wid) * 16;
    const int n0 = n_base + grp;
    const int n1 = n0 + 8;
    if (n0 >= N) return;
    const bool ok1 = (n1 < N);
    const size_t r0 = exp_base + static_cast<size_t>(n0);
    const size_t r1 = exp_base + static_cast<size_t>(ok1 ? n1 : n0);
    const uint8_t* wc0 = w_codes + r0 * wc_st;
    const uint8_t* wc1 = w_codes + r1 * wc_st;
    const uint8_t* wm0 = (Bits == 8) ? nullptr : (w_mscales + r0 * wm_st);
    const uint8_t* wm1 = (Bits == 8) ? nullptr : (w_mscales + r1 * wm_st);
    const float* wsc0 = w_scales + r0 * static_cast<size_t>(nb);
    const float* wsc1 = w_scales + r1 * static_cast<size_t>(nb);

    const uint32_t lut2_reg = (Bits == 2)
        ? static_cast<uint32_t>(pack_i8x4(
              decode_level<2>(0u, lane), decode_level<2>(1u, lane),
              decode_level<2>(2u, lane), decode_level<2>(3u, lane)))
        : 0u;

    const int m0 = 2 * tig;
    const int m1 = m0 + 1;

    for (int c0 = 0; c0 < cnt; c0 += 8) {
        const int c_cnt = (cnt - c0 < 8) ? (cnt - c0) : 8;
        const bool active_l = (lane < static_cast<uint32_t>(c_cnt));
        const int my_pair = active_l ? u_pair[p0 + c0 + static_cast<int>(lane)] : 0;
        const int my_xr = my_pair >> pair_shift;
        const int b_xr = __shfl_sync(0xFFFFFFFFu, my_xr, grp);
        const bool m_ok = (grp < c_cnt);
        const int8_t* xb = x_q + (m_ok ? static_cast<size_t>(b_xr) * static_cast<size_t>(K) : 0u);
        const int pr0 = __shfl_sync(0xFFFFFFFFu, my_pair, m0);
        const int pr1 = __shfl_sync(0xFFFFFFFFu, my_pair, m1);
        const int xr0 = pr0 >> pair_shift;
        const int xr1 = pr1 >> pair_shift;

        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const int base_lane = static_cast<int>(lane & ~3u);
        for (int g = 0; g < nb; ++g) {
            int32_t c[4] = { 0, 0, 0, 0 };
            const size_t k_blk = static_cast<size_t>(g) << 8;
            const uint8_t* cb0 = wc0 + static_cast<size_t>(g) * P::code_bytes_per_block;
            const uint8_t* cb1 = wc1 + static_cast<size_t>(g) * P::code_bytes_per_block;
            const uint8_t* ms0 = (Bits == 8) ? nullptr : (wm0 + static_cast<size_t>(g) * P::mscales_bytes_per_block);
            const uint8_t* ms1 = (Bits == 8) ? nullptr : (wm1 + static_cast<size_t>(g) * P::mscales_bytes_per_block);

            // Wave 10: Vectorized coalesced loads before q64 loop (0-ULP bit-exact):
            //   W2: 1x uint4 LDG.128 + moe_quad_transpose for 64B codes, 2x uint32 LDG.32 for 20B mscales (-0.30 ms/rd!).
            //   W4: 2x uint4 LDG.128 for 128B codes, 1x uint32 LDG.32 for 16B mscales!
            uint32_t rq0[4] = {0, 0, 0, 0}, rq1[4] = {0, 0, 0, 0};
            uint32_t lo_w0 = 0, hi_w0 = 0, lo_w1 = 0, hi_w1 = 0;
            uint2 hi0_all = make_uint2(0, 0), hi1_all = make_uint2(0, 0);
            uint4 p0a = make_uint4(0, 0, 0, 0), p0b = make_uint4(0, 0, 0, 0);
            uint4 p1a = make_uint4(0, 0, 0, 0), p1b = make_uint4(0, 0, 0, 0);
            if constexpr (Bits == 2) {
                const uint4 rv0 = __ldcs(reinterpret_cast<const uint4*>(cb0 + tig * 16u));
                const uint4 rv1 = __ldcs(reinterpret_cast<const uint4*>(cb1 + tig * 16u));
                rq0[0] = rv0.x; rq0[1] = rv0.y; rq0[2] = rv0.z; rq0[3] = rv0.w;
                rq1[0] = rv1.x; rq1[1] = rv1.y; rq1[2] = rv1.z; rq1[3] = rv1.w;
                moe_quad_transpose(rq0, tig);
                moe_quad_transpose(rq1, tig);
                lo_w0 = __ldcs(reinterpret_cast<const uint32_t*>(ms0 + tig * 4u));
                hi_w0 = __ldcs(reinterpret_cast<const uint32_t*>(ms0 + 16u));
                lo_w1 = __ldcs(reinterpret_cast<const uint32_t*>(ms1 + tig * 4u));
                hi_w1 = __ldcs(reinterpret_cast<const uint32_t*>(ms1 + 16u));
            } else if constexpr (Bits == 3) {
                const uint4 rv0 = __ldcs(reinterpret_cast<const uint4*>(cb0 + tig * 16u));
                const uint4 rv1 = __ldcs(reinterpret_cast<const uint4*>(cb1 + tig * 16u));
                rq0[0] = rv0.x; rq0[1] = rv0.y; rq0[2] = rv0.z; rq0[3] = rv0.w;
                rq1[0] = rv1.x; rq1[1] = rv1.y; rq1[2] = rv1.z; rq1[3] = rv1.w;
                moe_quad_transpose(rq0, tig);
                moe_quad_transpose(rq1, tig);
                hi0_all = __ldcs(reinterpret_cast<const uint2*>(cb0 + 64u + tig * 8u));
                hi1_all = __ldcs(reinterpret_cast<const uint2*>(cb1 + 64u + tig * 8u));
                lo_w0 = __ldcs(reinterpret_cast<const uint32_t*>(ms0 + tig * 4u));
                lo_w1 = __ldcs(reinterpret_cast<const uint32_t*>(ms1 + tig * 4u));
            } else if constexpr (Bits == 4) {
                lo_w0 = __ldcs(reinterpret_cast<const uint32_t*>(ms0 + tig * 4u));
                lo_w1 = __ldcs(reinterpret_cast<const uint32_t*>(ms1 + tig * 4u));
                p0a = __ldcs(reinterpret_cast<const uint4*>(cb0 + tig * 16u));
                p0b = __ldcs(reinterpret_cast<const uint4*>(cb0 + 64u + tig * 16u));
                p1a = __ldcs(reinterpret_cast<const uint4*>(cb1 + tig * 16u));
                p1b = __ldcs(reinterpret_cast<const uint4*>(cb1 + 64u + tig * 16u));
            }

            #pragma unroll
            for (int q64 = 0; q64 < 4; ++q64) {
                uint32_t w0[4], w1[4], bv[4];
                if constexpr (Bits == 8) {
                    const int4 v0 = *reinterpret_cast<const int4*>(cb0 + q64 * 64 + tig * 16);
                    const int4 v1 = ok1 ? *reinterpret_cast<const int4*>(cb1 + q64 * 64 + tig * 16) : make_int4(0, 0, 0, 0);
                    w0[0] = static_cast<uint32_t>(v0.x); w0[1] = static_cast<uint32_t>(v0.y);
                    w0[2] = static_cast<uint32_t>(v0.z); w0[3] = static_cast<uint32_t>(v0.w);
                    w1[0] = static_cast<uint32_t>(v1.x); w1[1] = static_cast<uint32_t>(v1.y);
                    w1[2] = static_cast<uint32_t>(v1.z); w1[3] = static_cast<uint32_t>(v1.w);
                } else if constexpr (Bits == 4) {
                    const uint32_t m40 = __shfl_sync(0xFFFFFFFFu, lo_w0, base_lane + q64);
                    const uint32_t m41 = __shfl_sync(0xFFFFFFFFu, lo_w1, base_lane + q64);
                    const uint4 s0 = (q64 < 2) ? p0a : p0b;
                    const uint4 s1 = (q64 < 2) ? p1a : p1b;
                    const int src_l = base_lane + ((q64 & 1) * 2) + (tig >> 1);
                    const uint32_t ax = __shfl_sync(0xFFFFFFFFu, s0.x, src_l);
                    const uint32_t ay = __shfl_sync(0xFFFFFFFFu, s0.y, src_l);
                    const uint32_t az = __shfl_sync(0xFFFFFFFFu, s0.z, src_l);
                    const uint32_t aw = __shfl_sync(0xFFFFFFFFu, s0.w, src_l);
                    const uint32_t p0x = (tig & 1) ? az : ax;
                    const uint32_t p0y = (tig & 1) ? aw : ay;
                    const uint32_t bx = __shfl_sync(0xFFFFFFFFu, s1.x, src_l);
                    const uint32_t by = __shfl_sync(0xFFFFFFFFu, s1.y, src_l);
                    const uint32_t bz = __shfl_sync(0xFFFFFFFFu, s1.z, src_l);
                    const uint32_t bw = __shfl_sync(0xFFFFFFFFu, s1.w, src_l);
                    const uint32_t p1x = (tig & 1) ? bz : bx;
                    const uint32_t p1y = (tig & 1) ? bw : by;
                    const uint4 t0 = __ldg(&kHint4Lut[(m40 >> (tig * 8)) & 0xFFu]);
                    const uint4 t1 = __ldg(&kHint4Lut[(m41 >> (tig * 8)) & 0xFFu]);
                    w0[0] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x & 0xFFFFu));
                    w0[1] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x >> 16));
                    w0[2] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y & 0xFFFFu));
                    w0[3] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y >> 16));
                    w1[0] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x & 0xFFFFu));
                    w1[1] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x >> 16));
                    w1[2] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y & 0xFFFFu));
                    w1[3] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y >> 16));
                } else if constexpr (Bits == 3) {
                    const uint32_t m40 = __shfl_sync(0xFFFFFFFFu, lo_w0, base_lane + q64);
                    const uint32_t m41 = __shfl_sync(0xFFFFFFFFu, lo_w1, base_lane + q64);
                    const uint32_t h0x = __shfl_sync(0xFFFFFFFFu, hi0_all.x, base_lane + q64);
                    const uint32_t h0y = __shfl_sync(0xFFFFFFFFu, hi0_all.y, base_lane + q64);
                    const uint32_t h1x = __shfl_sync(0xFFFFFFFFu, hi1_all.x, base_lane + q64);
                    const uint32_t h1y = __shfl_sync(0xFFFFFFFFu, hi1_all.y, base_lane + q64);
                    const uint32_t hi16_0 = (tig < 2) ? ((tig == 0) ? (h0x & 0xFFFFu) : (h0x >> 16))
                                                      : ((tig == 2) ? (h0y & 0xFFFFu) : (h0y >> 16));
                    const uint32_t hi16_1 = (tig < 2) ? ((tig == 0) ? (h1x & 0xFFFFu) : (h1x >> 16))
                                                      : ((tig == 2) ? (h1y & 0xFFFFu) : (h1y >> 16));
                    const uint2 t0 = __ldg(&kHint3Lut[(m40 >> (tig * 8)) & 0xFFu]);
                    const uint2 t1 = __ldg(&kHint3Lut[(m41 >> (tig * 8)) & 0xFFu]);
                    int32_t a0, a1, a2, a3, b0, b1, b2, b3;
                    dec3_g16_prmt(t0, rq0[q64], hi16_0, a0, a1, a2, a3);
                    dec3_g16_prmt(t1, rq1[q64], hi16_1, b0, b1, b2, b3);
                    w0[0] = static_cast<uint32_t>(a0); w0[1] = static_cast<uint32_t>(a1);
                    w0[2] = static_cast<uint32_t>(a2); w0[3] = static_cast<uint32_t>(a3);
                    w1[0] = static_cast<uint32_t>(b0); w1[1] = static_cast<uint32_t>(b1);
                    w1[2] = static_cast<uint32_t>(b2); w1[3] = static_cast<uint32_t>(b3);
                } else {
                    const uint32_t sh = static_cast<uint32_t>(tig) * 2u;
                    auto dec16_w2 = [&](uint32_t raw4, uint32_t lo_w, uint32_t hi_w, uint32_t (&w)[4]) __attribute__((always_inline)) {
                        const uint32_t lo_q = __shfl_sync(0xFFFFFFFFu, lo_w, base_lane + q64);
                        const uint32_t lo_b = (lo_q >> (static_cast<uint32_t>(tig) * 8u)) & 0xFFu;
                        const uint32_t hi_b = (hi_w >> (q64 * 8u)) & 0xFFu;
                        const uint32_t tbl0 = __shfl_sync(0xFFFFFFFFu, lut2_reg, (lo_b & 0xFu) | (((hi_b >> sh) & 1u) << 4));
                        const uint32_t tbl1 = __shfl_sync(0xFFFFFFFFu, lut2_reg, (lo_b >> 4) | (((hi_b >> (sh + 1u)) & 1u) << 4));
                        const uint32_t p0b = raw4 & 0x00FF00FFu;
                        const uint32_t t0b = (p0b & 0x000F000Fu) | ((p0b & 0x00F000F0u) << 4);
                        const uint32_t s0b = (t0b & 0x03030303u) | ((t0b & 0x0C0C0C0Cu) << 2);
                        const uint32_t p1b = (raw4 >> 8) & 0x00FF00FFu;
                        const uint32_t t1b = (p1b & 0x000F000Fu) | ((p1b & 0x00F000F0u) << 4);
                        const uint32_t s1b = (t1b & 0x03030303u) | ((t1b & 0x0C0C0C0Cu) << 2);
                        w[0] = __byte_perm(tbl0, 0u, s0b);
                        w[1] = __byte_perm(tbl0, 0u, s0b >> 16);
                        w[2] = __byte_perm(tbl1, 0u, s1b);
                        w[3] = __byte_perm(tbl1, 0u, s1b >> 16);
                    };
                    dec16_w2(rq0[q64], lo_w0, hi_w0, w0);
                    dec16_w2(rq1[q64], lo_w1, hi_w1, w1);
                }
                const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + k_blk + q64 * 64 + tig * 16) : make_int4(0, 0, 0, 0);
                bv[0] = static_cast<uint32_t>(xv.x); bv[1] = static_cast<uint32_t>(xv.y);
                bv[2] = static_cast<uint32_t>(xv.z); bv[3] = static_cast<uint32_t>(xv.w);
                moe_quad_transpose(w0, tig);
                moe_quad_transpose(w1, tig);
                moe_quad_transpose(bv, tig);
                mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
                mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
            }
            const float ws0 = wsc0[g];
            const float ws1 = ok1 ? wsc1[g] : 0.0f;
            const float xs0 = (m0 < c_cnt) ? x_s[static_cast<size_t>(xr0) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)] : 0.0f;
            const float xs1 = (m1 < c_cnt) ? x_s[static_cast<size_t>(xr1) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)] : 0.0f;
            acc[0] = fmaf(static_cast<float>(c[0]), ieee_mul_rn(xs0, ws0), acc[0]);
            acc[1] = fmaf(static_cast<float>(c[1]), ieee_mul_rn(xs1, ws0), acc[1]);
            acc[2] = fmaf(static_cast<float>(c[2]), ieee_mul_rn(xs0, ws1), acc[2]);
            acc[3] = fmaf(static_cast<float>(c[3]), ieee_mul_rn(xs1, ws1), acc[3]);
        }
        if (c0 + 8 >= cnt) pdl_trigger();
        if (m0 < c_cnt) y[static_cast<size_t>(pr0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = acc[0];
        if (m1 < c_cnt) y[static_cast<size_t>(pr1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = acc[1];
        if (ok1 && m0 < c_cnt) y[static_cast<size_t>(pr0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = acc[2];
        if (ok1 && m1 < c_cnt) y[static_cast<size_t>(pr1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = acc[3];
    }
#endif
}

// ----------------------------------------------------------------------------
// Wave 10c: Coalesced Zero-K-Loop MoE Kernels (W2 & W4, K=2048 gu / K=512 dn).
//   - 100% coalesced 128B/512B/1024B LDG.128 weight loads, zero K-loop, zero SMEM,
//     zero CTA barriers, register-reused across cnt tokens (cnt==1 streaming decode),
//     strictly IEEE ascending B256F fold (0-ULP bit-exact, 40-48 regs, 0 spills).
//   - Cold-DRAM RTX 5090 verified: -0.46 ms/rd on HINT4 (W2), -0.72 ms/rd on HINT8 (W4).
// ----------------------------------------------------------------------------
template <int WPB>
__device__ __forceinline__ void hint_moe_coal_w2_k2048_impl(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales, const float* __restrict__ w_scales,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_pair, const int32_t* __restrict__ u_count,
    float* __restrict__ y, int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk
) {
    (void)K;
    pdl_wait();
    const int g_id = static_cast<int>(blockIdx.x);
    if (g_id >= u_count[0]) { pdl_trigger(); return; }
    const int e = u_exp[g_id];
    const int p0 = u_off[g_id];
    const int cnt = u_off[g_id + 1] - p0;
    if (cnt <= 0) { pdl_trigger(); return; }

    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int n = static_cast<int>(blockIdx.y) * WPB + wid;
    if (n >= N) { pdl_trigger(); return; }

    const uint32_t lut2_reg = static_cast<uint32_t>(pack_i8x4(
        decode_level<2>(0u, lane), decode_level<2>(1u, lane),
        decode_level<2>(2u, lane), decode_level<2>(3u, lane)));

    const size_t r = static_cast<size_t>(e) * static_cast<size_t>(N) + static_cast<size_t>(n);
    const uint8_t* wc = w_codes + r * 512u;
    const uint8_t* wm = w_mscales + r * 160u;
    const float* wsc = w_scales + r * 8u;

    const uint32_t g = lane >> 2;
    const uint32_t q64 = lane & 3u;
    const uint4 cv = __ldcs(reinterpret_cast<const uint4*>(wc + lane * 16u));
    const uint32_t lo_w = __ldcs(reinterpret_cast<const uint32_t*>(wm + g * 20u + q64 * 4u));
    const uint32_t hi_b = static_cast<uint32_t>(__ldcs(wm + g * 20u + 16u + q64));
    const float ws_g = (q64 == 0u) ? __ldcs(wsc + g) : 0.0f;

    int32_t wv[16];
    const uint32_t raw4[4] = { cv.x, cv.y, cv.z, cv.w };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo_b = (lo_w >> (i * 8u)) & 0xFFu;
        const uint32_t sh = static_cast<uint32_t>(i) * 2u;
        const uint32_t tbl0 = __shfl_sync(0xFFFFFFFFu, lut2_reg, (lo_b & 0xFu) | (((hi_b >> sh) & 1u) << 4));
        const uint32_t tbl1 = __shfl_sync(0xFFFFFFFFu, lut2_reg, (lo_b >> 4) | (((hi_b >> (sh + 1u)) & 1u) << 4));
        const uint32_t r4 = raw4[i];
        const uint32_t p0b = r4 & 0x00FF00FFu;
        const uint32_t t0b = (p0b & 0x000F000Fu) | ((p0b & 0x00F000F0u) << 4);
        const uint32_t s0b = (t0b & 0x03030303u) | ((t0b & 0x0C0C0C0Cu) << 2);
        const uint32_t p1b = (r4 >> 8) & 0x00FF00FFu;
        const uint32_t t1b = (p1b & 0x000F000Fu) | ((p1b & 0x00F000F0u) << 4);
        const uint32_t s1b = (t1b & 0x03030303u) | ((t1b & 0x0C0C0C0Cu) << 2);
        wv[i * 4 + 0] = static_cast<int32_t>(__byte_perm(tbl0, 0u, s0b));
        wv[i * 4 + 1] = static_cast<int32_t>(__byte_perm(tbl0, 0u, s0b >> 16));
        wv[i * 4 + 2] = static_cast<int32_t>(__byte_perm(tbl1, 0u, s1b));
        wv[i * 4 + 3] = static_cast<int32_t>(__byte_perm(tbl1, 0u, s1b >> 16));
    }

    for (int ci = 0; ci < cnt; ++ci) {
        const int pr = u_pair[p0 + ci];
        const int xr = pr >> pair_shift;
        const int8_t* xp = x_q + static_cast<size_t>(xr) * 2048u + lane * 64u;
        const int4 x0 = *reinterpret_cast<const int4*>(xp + 0);
        const int4 x1 = *reinterpret_cast<const int4*>(xp + 16);
        const int4 x2 = *reinterpret_cast<const int4*>(xp + 32);
        const int4 x3 = *reinterpret_cast<const int4*>(xp + 48);
        int32_t dot = __dp4a(x0.x, wv[0], 0);
        dot = __dp4a(x0.y, wv[1], dot); dot = __dp4a(x0.z, wv[2], dot); dot = __dp4a(x0.w, wv[3], dot);
        dot = __dp4a(x1.x, wv[4], dot); dot = __dp4a(x1.y, wv[5], dot); dot = __dp4a(x1.z, wv[6], dot); dot = __dp4a(x1.w, wv[7], dot);
        dot = __dp4a(x2.x, wv[8], dot); dot = __dp4a(x2.y, wv[9], dot); dot = __dp4a(x2.z, wv[10], dot); dot = __dp4a(x2.w, wv[11], dot);
        dot = __dp4a(x3.x, wv[12], dot); dot = __dp4a(x3.y, wv[13], dot); dot = __dp4a(x3.z, wv[14], dot); dot = __dp4a(x3.w, wv[15], dot);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        const float term = (q64 == 0u)
            ? ieee_mul_rn(x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)], ws_g)
            : 0.0f;
        float acc = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int32_t db = __shfl_sync(0xFFFFFFFFu, dot, b * 4);
            const float sb = __shfl_sync(0xFFFFFFFFu, term, b * 4);
            if (lane == 0u) acc = fmaf(static_cast<float>(db), sb, acc);
        }
        if (ci + 1 == cnt) pdl_trigger();
        if (lane == 0u) y[static_cast<size_t>(pr) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
    }
}

template <int WPB>
__device__ __forceinline__ void hint_moe_coal_w2_k512_impl(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales, const float* __restrict__ w_scales,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_pair, const int32_t* __restrict__ u_count,
    float* __restrict__ y, int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk
) {
    (void)K;
    pdl_wait();
    const int g_id = static_cast<int>(blockIdx.x);
    if (g_id >= u_count[0]) { pdl_trigger(); return; }
    const int e = u_exp[g_id];
    const int p0 = u_off[g_id];
    const int cnt = u_off[g_id + 1] - p0;
    if (cnt <= 0) { pdl_trigger(); return; }

    const uint32_t lane = threadIdx.x & 31u;
    const int row_in_cta = static_cast<int>(threadIdx.x >> 3);
    const int n = static_cast<int>(blockIdx.y) * (WPB * 4) + row_in_cta;
    if (n >= N) { pdl_trigger(); return; }

    const uint32_t lut2_reg = static_cast<uint32_t>(pack_i8x4(
        decode_level<2>(0u, lane), decode_level<2>(1u, lane),
        decode_level<2>(2u, lane), decode_level<2>(3u, lane)));

    const uint32_t sub = lane & 7u;
    const uint32_t g = sub >> 2;
    const uint32_t q64 = sub & 3u;
    const size_t r = static_cast<size_t>(e) * static_cast<size_t>(N) + static_cast<size_t>(n);
    const uint8_t* wc = w_codes + r * 128u;
    const uint8_t* wm = w_mscales + r * 40u;
    const float* wsc = w_scales + r * 2u;

    const uint4 cv = __ldcs(reinterpret_cast<const uint4*>(wc + sub * 16u));
    const uint32_t lo_w = __ldcs(reinterpret_cast<const uint32_t*>(wm + g * 20u + q64 * 4u));
    const uint32_t hi_b = static_cast<uint32_t>(__ldcs(wm + g * 20u + 16u + q64));
    const float ws_g = (q64 == 0u) ? __ldcs(wsc + g) : 0.0f;

    int32_t wv[16];
    const uint32_t raw4[4] = { cv.x, cv.y, cv.z, cv.w };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo_b = (lo_w >> (i * 8u)) & 0xFFu;
        const uint32_t sh = static_cast<uint32_t>(i) * 2u;
        const uint32_t tbl0 = __shfl_sync(0xFFFFFFFFu, lut2_reg, (lo_b & 0xFu) | (((hi_b >> sh) & 1u) << 4));
        const uint32_t tbl1 = __shfl_sync(0xFFFFFFFFu, lut2_reg, (lo_b >> 4) | (((hi_b >> (sh + 1u)) & 1u) << 4));
        const uint32_t r4 = raw4[i];
        const uint32_t p0b = r4 & 0x00FF00FFu;
        const uint32_t t0b = (p0b & 0x000F000Fu) | ((p0b & 0x00F000F0u) << 4);
        const uint32_t s0b = (t0b & 0x03030303u) | ((t0b & 0x0C0C0C0Cu) << 2);
        const uint32_t p1b = (r4 >> 8) & 0x00FF00FFu;
        const uint32_t t1b = (p1b & 0x000F000Fu) | ((p1b & 0x00F000F0u) << 4);
        const uint32_t s1b = (t1b & 0x03030303u) | ((t1b & 0x0C0C0C0Cu) << 2);
        wv[i * 4 + 0] = static_cast<int32_t>(__byte_perm(tbl0, 0u, s0b));
        wv[i * 4 + 1] = static_cast<int32_t>(__byte_perm(tbl0, 0u, s0b >> 16));
        wv[i * 4 + 2] = static_cast<int32_t>(__byte_perm(tbl1, 0u, s1b));
        wv[i * 4 + 3] = static_cast<int32_t>(__byte_perm(tbl1, 0u, s1b >> 16));
    }

    for (int ci = 0; ci < cnt; ++ci) {
        const int pr = u_pair[p0 + ci];
        const int xr = pr >> pair_shift;
        const int8_t* xp = x_q + static_cast<size_t>(xr) * 512u + sub * 64u;
        const int4 x0 = *reinterpret_cast<const int4*>(xp + 0);
        const int4 x1 = *reinterpret_cast<const int4*>(xp + 16);
        const int4 x2 = *reinterpret_cast<const int4*>(xp + 32);
        const int4 x3 = *reinterpret_cast<const int4*>(xp + 48);
        int32_t dot = __dp4a(x0.x, wv[0], 0);
        dot = __dp4a(x0.y, wv[1], dot); dot = __dp4a(x0.z, wv[2], dot); dot = __dp4a(x0.w, wv[3], dot);
        dot = __dp4a(x1.x, wv[4], dot); dot = __dp4a(x1.y, wv[5], dot); dot = __dp4a(x1.z, wv[6], dot); dot = __dp4a(x1.w, wv[7], dot);
        dot = __dp4a(x2.x, wv[8], dot); dot = __dp4a(x2.y, wv[9], dot); dot = __dp4a(x2.z, wv[10], dot); dot = __dp4a(x2.w, wv[11], dot);
        dot = __dp4a(x3.x, wv[12], dot); dot = __dp4a(x3.y, wv[13], dot); dot = __dp4a(x3.z, wv[14], dot); dot = __dp4a(x3.w, wv[15], dot);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        const int32_t d1 = __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        const float ws1 = __shfl_xor_sync(0xFFFFFFFFu, ws_g, 4);
        if (ci + 1 == cnt) pdl_trigger();
        if (sub == 0u) {
            const float xs0 = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + 0];
            const float xs1 = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(x_s_stride_blk)];
            float acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs0, ws_g), 0.0f);
            acc = fmaf(static_cast<float>(d1), ieee_mul_rn(xs1, ws1), acc);
            y[static_cast<size_t>(pr) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
        }
    }
}

template <int WPB, int R_PER_W>
__device__ __forceinline__ void hint_moe_coal_w4_k2048_impl(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales, const float* __restrict__ w_scales,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_pair, const int32_t* __restrict__ u_count,
    float* __restrict__ y, int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk
) {
    (void)K;
    pdl_wait();
    const int g_id = static_cast<int>(blockIdx.x);
    if (g_id >= u_count[0]) { pdl_trigger(); return; }
    const int e = u_exp[g_id];
    const int p0 = u_off[g_id];
    const int cnt = u_off[g_id + 1] - p0;
    if (cnt <= 0) { pdl_trigger(); return; }

    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int n_base = (static_cast<int>(blockIdx.y) * WPB + wid) * R_PER_W;
    if (n_base >= N) { pdl_trigger(); return; }
    const uint32_t g = lane >> 2;
    const uint32_t q64 = lane & 3u;
    const size_t exp_off = static_cast<size_t>(e) * static_cast<size_t>(N);

    if (cnt == 1) {
        const int pr = u_pair[p0];
        const int xr = pr >> pair_shift;
        const int8_t* xp = x_q + static_cast<size_t>(xr) * 2048u + lane * 64u;
        const int4 x0 = *reinterpret_cast<const int4*>(xp + 0);
        const int4 x1 = *reinterpret_cast<const int4*>(xp + 16);
        const int4 x2 = *reinterpret_cast<const int4*>(xp + 32);
        const int4 x3 = *reinterpret_cast<const int4*>(xp + 48);
        const float xs_g = (q64 == 0u)
            ? x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)]
            : 0.0f;
        #pragma unroll
        for (int ri = 0; ri < R_PER_W; ++ri) {
            const int n = n_base + ri;
            if (n >= N) break;
            const size_t r = exp_off + static_cast<size_t>(n);
            const uint4 c0 = __ldcs(reinterpret_cast<const uint4*>(w_codes + r * 1024u + lane * 32u));
            const uint4 c1 = __ldcs(reinterpret_cast<const uint4*>(w_codes + r * 1024u + lane * 32u + 16u));
            const uint32_t ms4 = __ldcs(reinterpret_cast<const uint32_t*>(w_mscales + r * 128u + lane * 4u));
            const float ws_g = (q64 == 0u) ? __ldcs(w_scales + r * 8u + g) : 0.0f;
            const uint4 t0 = __ldg(&kHint4Lut[ms4 & 0xFFu]);
            int32_t dot = __dp4a(x0.x, dec4_prmt_asm(t0, c0.x & 0xFFFFu), 0);
            dot = __dp4a(x0.y, dec4_prmt_asm(t0, c0.x >> 16), dot);
            dot = __dp4a(x0.z, dec4_prmt_asm(t0, c0.y & 0xFFFFu), dot);
            dot = __dp4a(x0.w, dec4_prmt_asm(t0, c0.y >> 16), dot);
            const uint4 t1 = __ldg(&kHint4Lut[(ms4 >> 8) & 0xFFu]);
            dot = __dp4a(x1.x, dec4_prmt_asm(t1, c0.z & 0xFFFFu), dot);
            dot = __dp4a(x1.y, dec4_prmt_asm(t1, c0.z >> 16), dot);
            dot = __dp4a(x1.z, dec4_prmt_asm(t1, c0.w & 0xFFFFu), dot);
            dot = __dp4a(x1.w, dec4_prmt_asm(t1, c0.w >> 16), dot);
            const uint4 t2 = __ldg(&kHint4Lut[(ms4 >> 16) & 0xFFu]);
            dot = __dp4a(x2.x, dec4_prmt_asm(t2, c1.x & 0xFFFFu), dot);
            dot = __dp4a(x2.y, dec4_prmt_asm(t2, c1.x >> 16), dot);
            dot = __dp4a(x2.z, dec4_prmt_asm(t2, c1.y & 0xFFFFu), dot);
            dot = __dp4a(x2.w, dec4_prmt_asm(t2, c1.y >> 16), dot);
            const uint4 t3 = __ldg(&kHint4Lut[ms4 >> 24]);
            dot = __dp4a(x3.x, dec4_prmt_asm(t3, c1.z & 0xFFFFu), dot);
            dot = __dp4a(x3.y, dec4_prmt_asm(t3, c1.z >> 16), dot);
            dot = __dp4a(x3.z, dec4_prmt_asm(t3, c1.w & 0xFFFFu), dot);
            dot = __dp4a(x3.w, dec4_prmt_asm(t3, c1.w >> 16), dot);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            const float term = (q64 == 0u) ? ieee_mul_rn(xs_g, ws_g) : 0.0f;
            float acc = 0.0f;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int32_t db = __shfl_sync(0xFFFFFFFFu, dot, b * 4);
                const float sb = __shfl_sync(0xFFFFFFFFu, term, b * 4);
                if (lane == 0u) acc = fmaf(static_cast<float>(db), sb, acc);
            }
            if (ri + 1 == R_PER_W) pdl_trigger();
            if (lane == 0u) y[static_cast<size_t>(pr) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
        }
        return;
    }

    for (int ri = 0; ri < R_PER_W; ++ri) {
        const int n = n_base + ri;
        if (n >= N) break;
        const size_t r = exp_off + static_cast<size_t>(n);
        const uint4 c0 = __ldcs(reinterpret_cast<const uint4*>(w_codes + r * 1024u + lane * 32u));
        const uint4 c1 = __ldcs(reinterpret_cast<const uint4*>(w_codes + r * 1024u + lane * 32u + 16u));
        const uint32_t ms4 = __ldcs(reinterpret_cast<const uint32_t*>(w_mscales + r * 128u + lane * 4u));
        const float ws_g = (q64 == 0u) ? __ldcs(w_scales + r * 8u + g) : 0.0f;
        const uint4 t0 = __ldg(&kHint4Lut[ms4 & 0xFFu]);
        const uint4 t1 = __ldg(&kHint4Lut[(ms4 >> 8) & 0xFFu]);
        const uint4 t2 = __ldg(&kHint4Lut[(ms4 >> 16) & 0xFFu]);
        const uint4 t3 = __ldg(&kHint4Lut[ms4 >> 24]);
        int32_t wv[16];
        wv[0]  = dec4_prmt_asm(t0, c0.x & 0xFFFFu); wv[1]  = dec4_prmt_asm(t0, c0.x >> 16);
        wv[2]  = dec4_prmt_asm(t0, c0.y & 0xFFFFu); wv[3]  = dec4_prmt_asm(t0, c0.y >> 16);
        wv[4]  = dec4_prmt_asm(t1, c0.z & 0xFFFFu); wv[5]  = dec4_prmt_asm(t1, c0.z >> 16);
        wv[6]  = dec4_prmt_asm(t1, c0.w & 0xFFFFu); wv[7]  = dec4_prmt_asm(t1, c0.w >> 16);
        wv[8]  = dec4_prmt_asm(t2, c1.x & 0xFFFFu); wv[9]  = dec4_prmt_asm(t2, c1.x >> 16);
        wv[10] = dec4_prmt_asm(t2, c1.y & 0xFFFFu); wv[11] = dec4_prmt_asm(t2, c1.y >> 16);
        wv[12] = dec4_prmt_asm(t3, c1.z & 0xFFFFu); wv[13] = dec4_prmt_asm(t3, c1.z >> 16);
        wv[14] = dec4_prmt_asm(t3, c1.w & 0xFFFFu); wv[15] = dec4_prmt_asm(t3, c1.w >> 16);
        for (int ci = 0; ci < cnt; ++ci) {
            const int pr = u_pair[p0 + ci];
            const int xr = pr >> pair_shift;
            const int8_t* xp = x_q + static_cast<size_t>(xr) * 2048u + lane * 64u;
            const int4 x0 = *reinterpret_cast<const int4*>(xp + 0);
            const int4 x1 = *reinterpret_cast<const int4*>(xp + 16);
            const int4 x2 = *reinterpret_cast<const int4*>(xp + 32);
            const int4 x3 = *reinterpret_cast<const int4*>(xp + 48);
            int32_t dot = __dp4a(x0.x, wv[0], 0);
            dot = __dp4a(x0.y, wv[1], dot); dot = __dp4a(x0.z, wv[2], dot); dot = __dp4a(x0.w, wv[3], dot);
            dot = __dp4a(x1.x, wv[4], dot); dot = __dp4a(x1.y, wv[5], dot); dot = __dp4a(x1.z, wv[6], dot); dot = __dp4a(x1.w, wv[7], dot);
            dot = __dp4a(x2.x, wv[8], dot); dot = __dp4a(x2.y, wv[9], dot); dot = __dp4a(x2.z, wv[10], dot); dot = __dp4a(x2.w, wv[11], dot);
            dot = __dp4a(x3.x, wv[12], dot); dot = __dp4a(x3.y, wv[13], dot); dot = __dp4a(x3.z, wv[14], dot); dot = __dp4a(x3.w, wv[15], dot);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            const float term = (q64 == 0u)
                ? ieee_mul_rn(x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(g) * static_cast<size_t>(x_s_stride_blk)], ws_g)
                : 0.0f;
            float acc = 0.0f;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int32_t db = __shfl_sync(0xFFFFFFFFu, dot, b * 4);
                const float sb = __shfl_sync(0xFFFFFFFFu, term, b * 4);
                if (lane == 0u) acc = fmaf(static_cast<float>(db), sb, acc);
            }
            if (ri + 1 == R_PER_W && ci + 1 == cnt) pdl_trigger();
            if (lane == 0u) y[static_cast<size_t>(pr) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
        }
    }
}

template <int WPB, int R_PER_8L>
__device__ __forceinline__ void hint_moe_coal_w4_k512_impl(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales, const float* __restrict__ w_scales,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_pair, const int32_t* __restrict__ u_count,
    float* __restrict__ y, int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk
) {
    (void)K;
    pdl_wait();
    const int g_id = static_cast<int>(blockIdx.x);
    if (g_id >= u_count[0]) { pdl_trigger(); return; }
    const int e = u_exp[g_id];
    const int p0 = u_off[g_id];
    const int cnt = u_off[g_id + 1] - p0;
    if (cnt <= 0) { pdl_trigger(); return; }

    const uint32_t lane = threadIdx.x & 31u;
    const int g8_in_cta = static_cast<int>(threadIdx.x >> 3);
    const int stride_cta = WPB * 4;
    const int n_base = static_cast<int>(blockIdx.y) * (stride_cta * R_PER_8L) + g8_in_cta;
    if (n_base >= N) { pdl_trigger(); return; }

    const uint32_t sub = lane & 7u;
    const uint32_t g = sub >> 2;
    const uint32_t q64 = sub & 3u;
    const size_t exp_off = static_cast<size_t>(e) * static_cast<size_t>(N);

    if (cnt == 1) {
        const int pr = u_pair[p0];
        const int xr = pr >> pair_shift;
        const int8_t* xp = x_q + static_cast<size_t>(xr) * 512u + sub * 64u;
        const int4 x0 = *reinterpret_cast<const int4*>(xp + 0);
        const int4 x1 = *reinterpret_cast<const int4*>(xp + 16);
        const int4 x2 = *reinterpret_cast<const int4*>(xp + 32);
        const int4 x3 = *reinterpret_cast<const int4*>(xp + 48);
        const float xs0 = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + 0];
        const float xs1 = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(x_s_stride_blk)];
        #pragma unroll
        for (int ri = 0; ri < R_PER_8L; ++ri) {
            const int n = n_base + ri * stride_cta;
            if (n >= N) break;
            const size_t r = exp_off + static_cast<size_t>(n);
            const uint4 c0 = __ldcs(reinterpret_cast<const uint4*>(w_codes + r * 256u + sub * 32u));
            const uint4 c1 = __ldcs(reinterpret_cast<const uint4*>(w_codes + r * 256u + sub * 32u + 16u));
            const uint32_t ms4 = __ldcs(reinterpret_cast<const uint32_t*>(w_mscales + r * 32u + sub * 4u));
            const float ws_g = (q64 == 0u) ? __ldcs(w_scales + r * 2u + g) : 0.0f;
            const uint4 t0 = __ldg(&kHint4Lut[ms4 & 0xFFu]);
            int32_t dot = __dp4a(x0.x, dec4_prmt_asm(t0, c0.x & 0xFFFFu), 0);
            dot = __dp4a(x0.y, dec4_prmt_asm(t0, c0.x >> 16), dot);
            dot = __dp4a(x0.z, dec4_prmt_asm(t0, c0.y & 0xFFFFu), dot);
            dot = __dp4a(x0.w, dec4_prmt_asm(t0, c0.y >> 16), dot);
            const uint4 t1 = __ldg(&kHint4Lut[(ms4 >> 8) & 0xFFu]);
            dot = __dp4a(x1.x, dec4_prmt_asm(t1, c0.z & 0xFFFFu), dot);
            dot = __dp4a(x1.y, dec4_prmt_asm(t1, c0.z >> 16), dot);
            dot = __dp4a(x1.z, dec4_prmt_asm(t1, c0.w & 0xFFFFu), dot);
            dot = __dp4a(x1.w, dec4_prmt_asm(t1, c0.w >> 16), dot);
            const uint4 t2 = __ldg(&kHint4Lut[(ms4 >> 16) & 0xFFu]);
            dot = __dp4a(x2.x, dec4_prmt_asm(t2, c1.x & 0xFFFFu), dot);
            dot = __dp4a(x2.y, dec4_prmt_asm(t2, c1.x >> 16), dot);
            dot = __dp4a(x2.z, dec4_prmt_asm(t2, c1.y & 0xFFFFu), dot);
            dot = __dp4a(x2.w, dec4_prmt_asm(t2, c1.y >> 16), dot);
            const uint4 t3 = __ldg(&kHint4Lut[ms4 >> 24]);
            dot = __dp4a(x3.x, dec4_prmt_asm(t3, c1.z & 0xFFFFu), dot);
            dot = __dp4a(x3.y, dec4_prmt_asm(t3, c1.z >> 16), dot);
            dot = __dp4a(x3.z, dec4_prmt_asm(t3, c1.w & 0xFFFFu), dot);
            dot = __dp4a(x3.w, dec4_prmt_asm(t3, c1.w >> 16), dot);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            const int32_t d1 = __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            const float ws1 = __shfl_xor_sync(0xFFFFFFFFu, ws_g, 4);
            if (ri + 1 == R_PER_8L) pdl_trigger();
            if (sub == 0u) {
                float acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs0, ws_g), 0.0f);
                acc = fmaf(static_cast<float>(d1), ieee_mul_rn(xs1, ws1), acc);
                y[static_cast<size_t>(pr) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
            }
        }
        return;
    }

    for (int ri = 0; ri < R_PER_8L; ++ri) {
        const int n = n_base + ri * stride_cta;
        if (n >= N) break;
        const size_t r = exp_off + static_cast<size_t>(n);
        const uint4 c0 = __ldcs(reinterpret_cast<const uint4*>(w_codes + r * 256u + sub * 32u));
        const uint4 c1 = __ldcs(reinterpret_cast<const uint4*>(w_codes + r * 256u + sub * 32u + 16u));
        const uint32_t ms4 = __ldcs(reinterpret_cast<const uint32_t*>(w_mscales + r * 32u + sub * 4u));
        const float ws_g = (q64 == 0u) ? __ldcs(w_scales + r * 2u + g) : 0.0f;
        const uint4 t0 = __ldg(&kHint4Lut[ms4 & 0xFFu]);
        const uint4 t1 = __ldg(&kHint4Lut[(ms4 >> 8) & 0xFFu]);
        const uint4 t2 = __ldg(&kHint4Lut[(ms4 >> 16) & 0xFFu]);
        const uint4 t3 = __ldg(&kHint4Lut[ms4 >> 24]);
        int32_t wv[16];
        wv[0]  = dec4_prmt_asm(t0, c0.x & 0xFFFFu); wv[1]  = dec4_prmt_asm(t0, c0.x >> 16);
        wv[2]  = dec4_prmt_asm(t0, c0.y & 0xFFFFu); wv[3]  = dec4_prmt_asm(t0, c0.y >> 16);
        wv[4]  = dec4_prmt_asm(t1, c0.z & 0xFFFFu); wv[5]  = dec4_prmt_asm(t1, c0.z >> 16);
        wv[6]  = dec4_prmt_asm(t1, c0.w & 0xFFFFu); wv[7]  = dec4_prmt_asm(t1, c0.w >> 16);
        wv[8]  = dec4_prmt_asm(t2, c1.x & 0xFFFFu); wv[9]  = dec4_prmt_asm(t2, c1.x >> 16);
        wv[10] = dec4_prmt_asm(t2, c1.y & 0xFFFFu); wv[11] = dec4_prmt_asm(t2, c1.y >> 16);
        wv[12] = dec4_prmt_asm(t3, c1.z & 0xFFFFu); wv[13] = dec4_prmt_asm(t3, c1.z >> 16);
        wv[14] = dec4_prmt_asm(t3, c1.w & 0xFFFFu); wv[15] = dec4_prmt_asm(t3, c1.w >> 16);
        for (int ci = 0; ci < cnt; ++ci) {
            const int pr = u_pair[p0 + ci];
            const int xr = pr >> pair_shift;
            const int8_t* xp = x_q + static_cast<size_t>(xr) * 512u + sub * 64u;
            const int4 x0 = *reinterpret_cast<const int4*>(xp + 0);
            const int4 x1 = *reinterpret_cast<const int4*>(xp + 16);
            const int4 x2 = *reinterpret_cast<const int4*>(xp + 32);
            const int4 x3 = *reinterpret_cast<const int4*>(xp + 48);
            int32_t dot = __dp4a(x0.x, wv[0], 0);
            dot = __dp4a(x0.y, wv[1], dot); dot = __dp4a(x0.z, wv[2], dot); dot = __dp4a(x0.w, wv[3], dot);
            dot = __dp4a(x1.x, wv[4], dot); dot = __dp4a(x1.y, wv[5], dot); dot = __dp4a(x1.z, wv[6], dot); dot = __dp4a(x1.w, wv[7], dot);
            dot = __dp4a(x2.x, wv[8], dot); dot = __dp4a(x2.y, wv[9], dot); dot = __dp4a(x2.z, wv[10], dot); dot = __dp4a(x2.w, wv[11], dot);
            dot = __dp4a(x3.x, wv[12], dot); dot = __dp4a(x3.y, wv[13], dot); dot = __dp4a(x3.z, wv[14], dot); dot = __dp4a(x3.w, wv[15], dot);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            const int32_t d1 = __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            const float ws1 = __shfl_xor_sync(0xFFFFFFFFu, ws_g, 4);
            if (ri + 1 == R_PER_8L && ci + 1 == cnt) pdl_trigger();
            if (sub == 0u) {
                const float xs0 = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + 0];
                const float xs1 = x_s[static_cast<size_t>(xr) * static_cast<size_t>(x_s_stride_row) + static_cast<size_t>(x_s_stride_blk)];
                float acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs0, ws_g), 0.0f);
                acc = fmaf(static_cast<float>(d1), ieee_mul_rn(xs1, ws1), acc);
                y[static_cast<size_t>(pr) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
            }
        }
    }
}

}  // namespace qwen4_hint

extern "C" __global__ void __launch_bounds__(256) hint_moe_coal_w2_k2048_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_pair, const int32_t* __restrict__ u_count,
    float* __restrict__ y, int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk
) {
    qwen4_hint::hint_moe_coal_w2_k2048_impl<8>(
        x_q, x_s, w_codes, w_mscales, w_scales, u_exp, u_off, u_pair, u_count, y,
        N, K, pair_shift, x_s_stride_row, x_s_stride_blk);
}

extern "C" __global__ void __launch_bounds__(128) hint_moe_coal_w2_k512_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_pair, const int32_t* __restrict__ u_count,
    float* __restrict__ y, int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk
) {
    qwen4_hint::hint_moe_coal_w2_k512_impl<4>(
        x_q, x_s, w_codes, w_mscales, w_scales, u_exp, u_off, u_pair, u_count, y,
        N, K, pair_shift, x_s_stride_row, x_s_stride_blk);
}

extern "C" __global__ void __launch_bounds__(256) hint_moe_coal_w4_k2048_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_pair, const int32_t* __restrict__ u_count,
    float* __restrict__ y, int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk
) {
    qwen4_hint::hint_moe_coal_w4_k2048_impl<8, 2>(
        x_q, x_s, w_codes, w_mscales, w_scales, u_exp, u_off, u_pair, u_count, y,
        N, K, pair_shift, x_s_stride_row, x_s_stride_blk);
}

extern "C" __global__ void __launch_bounds__(256) hint_moe_coal_w4_k512_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_pair, const int32_t* __restrict__ u_count,
    float* __restrict__ y, int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk
) {
    qwen4_hint::hint_moe_coal_w4_k512_impl<8, 2>(
        x_q, x_s, w_codes, w_mscales, w_scales, u_exp, u_off, u_pair, u_count, y,
        N, K, pair_shift, x_s_stride_row, x_s_stride_blk);
}

extern "C" __global__ void hint_unpack_w2_to_i8_kernel(
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    int8_t* __restrict__ out,
    int total_b256
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lut2_reg = static_cast<uint32_t>(qwen4_hint::pack_i8x4(
        qwen4_hint::decode_level<2>(0u, lane), qwen4_hint::decode_level<2>(1u, lane),
        qwen4_hint::decode_level<2>(2u, lane), qwen4_hint::decode_level<2>(3u, lane)));
    const size_t b_idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 4;
    const uint32_t g16 = threadIdx.x & 15u;
    const size_t b_stride = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 4;
    for (size_t b = b_idx; b < static_cast<size_t>(total_b256); b += b_stride) {
        const uint8_t* cb = w_codes + b * 64u;
        const uint8_t* mb = w_mscales + b * 20u;
        const uint32_t lo_b = static_cast<uint32_t>(mb[g16]);
        const uint32_t hi_b = static_cast<uint32_t>(mb[16u + (g16 >> 2)]);
        const uint32_t sh = (g16 & 3u) * 2u;
        const uint32_t tbl0 = __shfl_sync(0xFFFFFFFFu, lut2_reg, (lo_b & 0xFu) | (((hi_b >> sh) & 1u) << 4));
        const uint32_t tbl1 = __shfl_sync(0xFFFFFFFFu, lut2_reg, (lo_b >> 4) | (((hi_b >> (sh + 1u)) & 1u) << 4));
        const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(cb + g16 * 4u);
        const uint32_t p0 = raw4 & 0x00FF00FFu;
        const uint32_t t0 = (p0 & 0x000F000Fu) | ((p0 & 0x00F000F0u) << 4);
        const uint32_t s0 = (t0 & 0x03030303u) | ((t0 & 0x0C0C0C0Cu) << 2);
        const uint32_t p1 = (raw4 >> 8) & 0x00FF00FFu;
        const uint32_t t1 = (p1 & 0x000F000Fu) | ((p1 & 0x00F000F0u) << 4);
        const uint32_t s1 = (t1 & 0x03030303u) | ((t1 & 0x0C0C0C0Cu) << 2);
        *reinterpret_cast<int4*>(out + b * 256u + g16 * 16u) = make_int4(
            static_cast<int32_t>(__byte_perm(tbl0, 0u, s0)), static_cast<int32_t>(__byte_perm(tbl0, 0u, s0 >> 16)),
            static_cast<int32_t>(__byte_perm(tbl1, 0u, s1)), static_cast<int32_t>(__byte_perm(tbl1, 0u, s1 >> 16)));
    }
}

#define QWEN4_DEFINE_HINT_MOE_IMMA_QT(BITS)                                                        \
    extern "C" __global__ void hint_moe_imma_qt_w##BITS##_f32(                                     \
        const int8_t* __restrict__ x_q, const float* __restrict__ x_s,                             \
        const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,                \
        const float* __restrict__ w_scales,                                                        \
        const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,                      \
        const int32_t* __restrict__ u_pair, const int32_t* __restrict__ u_count,                   \
        float* __restrict__ y, int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk\
    ) {                                                                                            \
        qwen4_hint::hint_moe_imma_qt_impl<BITS>(                                                   \
            x_q, x_s, w_codes, w_mscales, w_scales, u_exp, u_off, u_pair, u_count, y,              \
            N, K, pair_shift, x_s_stride_row, x_s_stride_blk);                                     \
    }

QWEN4_DEFINE_HINT_MOE_IMMA_QT(2)
QWEN4_DEFINE_HINT_MOE_IMMA_QT(3)
QWEN4_DEFINE_HINT_MOE_IMMA_QT(4)
QWEN4_DEFINE_HINT_MOE_IMMA_QT(8)
#undef QWEN4_DEFINE_HINT_MOE_IMMA_QT

// ----------------------------------------------------------------------------
// Explicit `extern "C"` instantiations for Bits in {2, 3, 4, 5, 6, 8} (F32 + BF16).
// ----------------------------------------------------------------------------

#define QWEN4_DEFINE_HINT_MOE_TC64M(BITS)                                                          \
    extern "C" __global__ void __launch_bounds__(256, 2) hint_moe_gemm_tc64m_w##BITS##_bf16(       \
        const int8_t* __restrict__ x_q, const float* __restrict__ x_s,                             \
        const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,                \
        const float* __restrict__ w_scales,                                                        \
        const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_start,           \
        const int32_t* __restrict__ tile_count,                                                    \
        const int32_t* __restrict__ sorted_x_rows, const int32_t* __restrict__ sorted_out_rows,    \
        __nv_bfloat16* __restrict__ y,                                                             \
        int num_m_tiles, int N, int K, int x_s_stride_row, int x_s_stride_blk                      \
    ) {                                                                                            \
        qwen4_hint::hint_moe_gemm_tc64m_impl<BITS, __nv_bfloat16>(                                 \
            x_q, x_s, w_codes, w_mscales, w_scales,                                                \
            tile_expert, tile_start, tile_count, sorted_x_rows, sorted_out_rows,                   \
            y, num_m_tiles, N, K, x_s_stride_row, x_s_stride_blk                                   \
        );                                                                                         \
    }

QWEN4_DEFINE_HINT_MOE_TC64M(2)
QWEN4_DEFINE_HINT_MOE_TC64M(3)
QWEN4_DEFINE_HINT_MOE_TC64M(4)
QWEN4_DEFINE_HINT_MOE_TC64M(8)
#undef QWEN4_DEFINE_HINT_MOE_TC64M

#define QWEN4_DEFINE_HINT_MOE_KERNELS(BITS, OUT_T, SUFFIX)                                         \
    extern "C" __global__ void hint_moe_gemv_w##BITS##_##SUFFIX(                                   \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        const int32_t* __restrict__ expert_ids,                                                    \
        const int32_t* __restrict__ x_row_ids,                                                     \
        OUT_T* __restrict__ y,                                                                     \
        int num_pairs, int N, int K, int x_s_stride_row, int x_s_stride_blk                        \
    ) {                                                                                            \
        qwen4_hint::hint_moe_gemv_impl<BITS, OUT_T>(                                               \
            x_q, x_s, w_codes, w_mscales, w_scales, expert_ids, x_row_ids, y,                      \
            num_pairs, N, K, x_s_stride_row, x_s_stride_blk                                        \
        );                                                                                         \
    }                                                                                              \
    extern "C" __global__ void hint_moe_gemv_grouped_w##BITS##_##SUFFIX(                           \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        const int32_t* __restrict__ u_exp,                                                         \
        const int32_t* __restrict__ u_off,                                                         \
        const int32_t* __restrict__ u_pair,                                                        \
        const int32_t* __restrict__ u_count,                                                       \
        OUT_T* __restrict__ y,                                                                     \
        int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk                       \
    ) {                                                                                            \
        qwen4_hint::hint_moe_gemv_grouped_impl<BITS, OUT_T>(                                       \
            x_q, x_s, w_codes, w_mscales, w_scales, u_exp, u_off, u_pair, u_count, y,              \
            N, K, pair_shift, x_s_stride_row, x_s_stride_blk                                       \
        );                                                                                         \
    }                                                                                              \
    extern "C" __global__ void hint_moe_verify_tc_w##BITS##_##SUFFIX(                              \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        const int32_t* __restrict__ u_exp,                                                         \
        const int32_t* __restrict__ u_off,                                                         \
        const int32_t* __restrict__ u_pair,                                                        \
        const int32_t* __restrict__ u_count,                                                       \
        OUT_T* __restrict__ y,                                                                     \
        int N, int K, int pair_shift, int x_s_stride_row, int x_s_stride_blk                       \
    ) {                                                                                            \
        qwen4_hint::hint_moe_verify_tc_impl<BITS, OUT_T>(                                          \
            x_q, x_s, w_codes, w_mscales, w_scales, u_exp, u_off, u_pair, u_count, y,              \
            N, K, pair_shift, x_s_stride_row, x_s_stride_blk                                       \
        );                                                                                         \
    }                                                                                              \
    extern "C" __global__ void hint_moe_gemm_wmma_w##BITS##_##SUFFIX(                              \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        const int32_t* __restrict__ tile_expert,                                                   \
        const int32_t* __restrict__ tile_start,                                                    \
        const int32_t* __restrict__ tile_count,                                                    \
        const int32_t* __restrict__ sorted_x_rows,                                                 \
        const int32_t* __restrict__ sorted_out_rows,                                               \
        OUT_T* __restrict__ y,                                                                     \
        int num_m_tiles, int N, int K, int x_s_stride_row, int x_s_stride_blk                      \
    ) {                                                                                            \
        qwen4_hint::hint_moe_gemm_wmma_impl<BITS, OUT_T>(                                          \
            x_q, x_s, w_codes, w_mscales, w_scales,                                                \
            tile_expert, tile_start, tile_count, sorted_x_rows, sorted_out_rows,                   \
            y, num_m_tiles, N, K, x_s_stride_row, x_s_stride_blk                                   \
        );                                                                                         \
    }                                                                                              \
    extern "C" __global__ void hint_moe_gemm_tc_w##BITS##_##SUFFIX(                                \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        const int32_t* __restrict__ tile_expert,                                                   \
        const int32_t* __restrict__ tile_start,                                                    \
        const int32_t* __restrict__ tile_count,                                                    \
        const int32_t* __restrict__ sorted_x_rows,                                                 \
        const int32_t* __restrict__ sorted_out_rows,                                               \
        OUT_T* __restrict__ y,                                                                     \
        int num_m_tiles, int N, int K, int x_s_stride_row, int x_s_stride_blk                      \
    ) {                                                                                            \
        qwen4_hint::hint_moe_gemm_tc_impl<BITS, OUT_T>(                                            \
            x_q, x_s, w_codes, w_mscales, w_scales,                                                \
            tile_expert, tile_start, tile_count, sorted_x_rows, sorted_out_rows,                   \
            y, num_m_tiles, N, K, x_s_stride_row, x_s_stride_blk                                   \
        );                                                                                         \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(((BITS == 4 || BITS == 3 || BITS == 2) ? 512 : 256), 1) hint_moe_gemm_tc128_w##BITS##_##SUFFIX( \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        const int32_t* __restrict__ tile_expert,                                                   \
        const int32_t* __restrict__ tile_start,                                                    \
        const int32_t* __restrict__ tile_count,                                                    \
        const int32_t* __restrict__ sorted_x_rows,                                                 \
        const int32_t* __restrict__ sorted_out_rows,                                               \
        OUT_T* __restrict__ y,                                                                     \
        int num_m_tiles, int N, int K, int x_s_stride_row, int x_s_stride_blk                      \
    ) {                                                                                            \
        qwen4_hint::hint_moe_gemm_tc128_impl<BITS, OUT_T>(                                         \
            x_q, x_s, w_codes, w_mscales, w_scales,                                                \
            tile_expert, tile_start, tile_count, sorted_x_rows, sorted_out_rows,                   \
            y, num_m_tiles, N, K, x_s_stride_row, x_s_stride_blk                                   \
        );                                                                                         \
    }

QWEN4_DEFINE_HINT_MOE_KERNELS(2, float, f32)
QWEN4_DEFINE_HINT_MOE_KERNELS(3, float, f32)
QWEN4_DEFINE_HINT_MOE_KERNELS(4, float, f32)
QWEN4_DEFINE_HINT_MOE_KERNELS(5, float, f32)
QWEN4_DEFINE_HINT_MOE_KERNELS(6, float, f32)
QWEN4_DEFINE_HINT_MOE_KERNELS(8, float, f32)

QWEN4_DEFINE_HINT_MOE_KERNELS(2, __nv_bfloat16, bf16)
QWEN4_DEFINE_HINT_MOE_KERNELS(3, __nv_bfloat16, bf16)
QWEN4_DEFINE_HINT_MOE_KERNELS(4, __nv_bfloat16, bf16)
QWEN4_DEFINE_HINT_MOE_KERNELS(5, __nv_bfloat16, bf16)
QWEN4_DEFINE_HINT_MOE_KERNELS(6, __nv_bfloat16, bf16)
QWEN4_DEFINE_HINT_MOE_KERNELS(8, __nv_bfloat16, bf16)

#undef QWEN4_DEFINE_HINT_MOE_KERNELS

#endif  // QWEN4_CUDA_HINT_MOE_CU_INCLUDED
