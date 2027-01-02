// SPDX-License-Identifier: Apache-2.0
// Width-parameterized HINT4–HINT8 v2 dense linear kernels (SM75+ universal WMMA INT8,
// SM80+/Blackwell `mma.sync.m16n8k32` INT8, and CUDA-Graph-capturable `__dp4a` GEMV).
//
// ONE parameterized core per job (`template<int Bits, typename OutT>`):
//   1. `hint_dense_gemv_core`     : M = 1..16 decode/verify GEMV (`__dp4a`, exact B256F fold)
//   2. `hint_dense_gemm_wmma_core`: M >= 16 universal SM75+ `nvcuda::wmma` INT8 16x16x16 GEMM
//   3. `hint_dense_gemm_tc_core`  : M >= 16 SM80+/Blackwell `mma.sync.m16n8k32` INT8 GEMM
//                                   (delegates to universal WMMA on SM75)
//
// All three paths compute the exact per-256-block `int32` dot product `C_g` and fold in
// ascending block order `acc = fmaf((float)C_g, __fmul_rn(xs[g, m], ws[g, n]), acc)`,
// guaranteeing 0-ULP bit-exact parity across GEMV, WMMA, MMA.SYNC, and the F64/int32 oracle!
//
// Trunk tensor layouts (`hint-v2.md`, `-RM-V2`):
//   - `x_q`      : `int8_t  [M, K]` (row-major `I8-H256-B256F`)
//   - `x_s`      : `float   [K/256, M]` (block-major)
//   - `w_codes`  : `uint8_t [N, (K/256) * code_bytes_per_block]` (or `int8_t [N, K]` for Bits==8)
//   - `w_mscales`: `uint8_t [N, (K/256) * mscales_bytes_per_block]` (row-major `-RM-V2`, null for Bits==8)
//   - `w_scales` : `float   [K/256, N]` (block-major)
//   - `y`        : `OutT    [M, N]` (`float` or `__nv_bfloat16`)

#ifndef QWEN4_CUDA_HINT_DENSE_CU_INCLUDED
#define QWEN4_CUDA_HINT_DENSE_CU_INCLUDED

#include <mma.h>
#include "hint_v2_decode.cuh"

namespace qwen4_hint {

// ----------------------------------------------------------------------------
// 1. Decode/Verify GEMV core (M = 1..16, CUDA Graph capturable, 4 warps/CTA).
// ----------------------------------------------------------------------------
// Launch: grid = ((N + 3) / 4, (M + 15) / 16, 1), block = (128, 1, 1).

template <int Bits, typename OutT>
__device__ __forceinline__ void hint_dense_gemv_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    OutT* __restrict__ y,
    int M,
    int N,
    int K
) {
    using P = HintV2Params<Bits>;
    __shared__ uint4 sLut4_buf[Bits == 4 ? 256 : 1];
    pdl_wait();
    const int nb = K >> 8;
    const bool use_slut4 = (Bits == 4 && nb >= 4);
    if constexpr (Bits == 4) {
        if (use_slut4) {
            for (int i = static_cast<int>(threadIdx.x); i < 256; i += static_cast<int>(blockDim.x)) {
                sLut4_buf[i] = kHint4Lut[i];
            }
            __syncthreads();
        }
    }

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int n = static_cast<int>(blockIdx.x) * n_warps + warp_id;

    const int m0 = static_cast<int>(blockIdx.y) * 16;
    const int m_cnt = (M - m0 < 16) ? (M - m0) : 16;
    if (m_cnt <= 0 || n >= N) return;

    const size_t w_code_row_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_ms_row_stride   = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const uint8_t* w_codes_row = w_codes + static_cast<size_t>(n) * w_code_row_stride;
    const uint8_t* w_ms_row = (Bits == 8) ? nullptr : (w_mscales + static_cast<size_t>(n) * w_ms_row_stride);

    // Fast 16-lane 2-blocks-per-warp path for Bits in {4, 8} when `nb` is even (`K >= 512`) and `m_cnt <= 8`:
    //   - `Bits == 8`: 128-bit `int4` (`LDG.E.128`) weight & activation loads!
    //   - `Bits == 4`: 64-bit `uint2` (`LDG.E.64`) + zero-conflict SMEM `s_lut4[sel]` (`LDS.128`)!
    //   - 2x fewer loop iterations, 4-step 16-lane shuffle reduction, exact ascending B256F fold (0-ULP).
    // Fast 16-lane `nb == 1` (`K = 256`, e.g., `hc_up`!) path: 1 single int4 weight load per lane,
    // 2 output rows per warp (1 per half-warp? No: each warp owns 1 row, 16 lanes = 256 elems!).
    // Wait: using 16 lanes x 16 elems = 256 elems lets lanes 0..15 compute row `n` and lanes 16..31
    // compute `m_cnt` rows with ZERO K-loop! Even simpler: keep `n` per warp, 16 lanes x 16 elems
    // where half-warp 0 computes rows `0..3` and half-warp 1 computes rows `4..7` simultaneously!!
    if constexpr (Bits == 8 || Bits == 4) {
        if (nb == 1 && m_cnt <= 8) {
            const uint32_t half = lane >> 4;      // 0 -> rows 0..3, 1 -> rows 4..7
            const uint32_t sub_lane = lane & 15u; // 0..15 (16 elements = full K=256!)
            int32_t w0, w1, w2, w3;
            if constexpr (Bits == 8) {
                const int4 wv = *reinterpret_cast<const int4*>(w_codes_row + sub_lane * 16u);
                w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
            } else {
                const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(w_ms_row + (sub_lane & 12u));
                const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                const uint2 pk = *reinterpret_cast<const uint2*>(w_codes_row + sub_lane * 8u);
                const uint4 tbl = __ldg(&kHint4Lut[sel]);
                w0 = dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                w1 = dec4_prmt_asm(tbl, pk.x >> 16);
                w2 = dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                w3 = dec4_prmt_asm(tbl, pk.y >> 16);
            }
            const int base_mi = static_cast<int>(half) * 4;
            int32_t d[4] = { 0, 0, 0, 0 };
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int mi = base_mi + r;
                if (mi < m_cnt) {
                    const int4 xv = *reinterpret_cast<const int4*>(
                        x_q + static_cast<size_t>(m0 + mi) * 256u + sub_lane * 16u
                    );
                    int32_t dot = __dp4a(xv.x, w0, 0);
                    dot = __dp4a(xv.y, w1, dot);
                    dot = __dp4a(xv.z, w2, dot);
                    dot = __dp4a(xv.w, w3, dot);
                    d[r] = dot;
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                d[0] += __shfl_xor_sync(0xFFFFFFFFu, d[0], off);
                d[1] += __shfl_xor_sync(0xFFFFFFFFu, d[1], off);
                d[2] += __shfl_xor_sync(0xFFFFFFFFu, d[2], off);
                d[3] += __shfl_xor_sync(0xFFFFFFFFu, d[3], off);
            }
            if (sub_lane < 4u) {
                const int mi = base_mi + static_cast<int>(sub_lane);
                if (mi < m_cnt) {
                    const int32_t dv = (sub_lane == 0u) ? d[0]
                                     : (sub_lane == 1u) ? d[1]
                                     : (sub_lane == 2u) ? d[2] : d[3];
                    const float ws = w_scales[static_cast<size_t>(n)];
                    const float xs = x_s[static_cast<size_t>(m0 + mi)];
                    y[static_cast<size_t>(m0 + mi) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                        convert_out_rn<OutT>(static_cast<float>(dv) * ieee_mul_rn(xs, ws));
                }
            }
            pdl_trigger();
            return;
        }
        if ((nb & 1) == 0 && m_cnt <= 8) {
            const uint32_t sub_blk = lane >> 4;   // 0 -> g, 1 -> g+1
            const uint32_t sub_lane = lane & 15u; // 0..15 (16 elements/lane)

            const bool stream_w = (N >= 65536);
            auto load_w16 = [&](int g, int32_t& w0, int32_t& w1, int32_t& w2, int32_t& w3) __attribute__((always_inline)) {
                const uint8_t* cb = w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block;
                if constexpr (Bits == 8) {
                    const int4 wv = stream_w
                        ? __ldcs(reinterpret_cast<const int4*>(cb + sub_lane * 16u))
                        : *reinterpret_cast<const int4*>(cb + sub_lane * 16u);
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                } else {
                    const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
                    const uint32_t ms4 = stream_w
                        ? __ldcs(reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u)))
                        : *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                    const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                    const uint2 pk = stream_w
                        ? __ldcs(reinterpret_cast<const uint2*>(cb + sub_lane * 8u))
                        : *reinterpret_cast<const uint2*>(cb + sub_lane * 8u);
                    const uint4 tbl = use_slut4 ? sLut4_buf[sel] : __ldg(&kHint4Lut[sel]);
                    w0 = dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                    w1 = dec4_prmt_asm(tbl, pk.x >> 16);
                    w2 = dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                    w3 = dec4_prmt_asm(tbl, pk.y >> 16);
                }
            };

            if (m_cnt == 1) {
                float acc = 0.0f;
                const int m = m0;
                const int8_t* x_row = x_q + static_cast<size_t>(m) * static_cast<size_t>(K);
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
                        const float ws0 = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                        const float xs0 = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m)];
                        acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs0, ws0), acc);
                        const float ws1 = w_scales[static_cast<size_t>(g + 1) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                        const float xs1 = x_s[static_cast<size_t>(g + 1) * static_cast<size_t>(M) + static_cast<size_t>(m)];
                        acc = fmaf(static_cast<float>(dot1), ieee_mul_rn(xs1, ws1), acc);
                    }
                }
                if (lane == 0u) {
                    y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = convert_out_rn<OutT>(acc);
                }
                pdl_trigger();
                return;
            }

            {
                // Batched 4-row LDG.E.128 + parallel `my_acc` lane fold (1 float reg/lane, 0-ULP exact!)
                const bool active_lane = (lane < static_cast<uint32_t>(m_cnt));
                const int my_m = m0 + static_cast<int>(lane);
                float my_acc = 0.0f;

                if (m_cnt <= 4) {
                    for (int g = 0; g < nb; g += 2) {
                        const int gb = g + static_cast<int>(sub_blk);
                        int32_t w0, w1, w2, w3;
                        load_w16(gb, w0, w1, w2, w3);
                        const size_t k_off = (static_cast<size_t>(gb) << 8) + sub_lane * 16u;

                        int32_t d[4] = { 0, 0, 0, 0 };
                        #pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            if (mi < m_cnt) {
                                const int4 xv = *reinterpret_cast<const int4*>(
                                    x_q + static_cast<size_t>(m0 + mi) * static_cast<size_t>(K) + k_off
                                );
                                int32_t dot = __dp4a(xv.x, w0, 0);
                                dot = __dp4a(xv.y, w1, dot);
                                dot = __dp4a(xv.z, w2, dot);
                                dot = __dp4a(xv.w, w3, dot);
                                d[mi] = dot;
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
                            const float ws0 = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                            const float ws1 = w_scales[static_cast<size_t>(g + 1) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                            const float xs0 = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(my_m)];
                            const float xs1 = x_s[static_cast<size_t>(g + 1) * static_cast<size_t>(M) + static_cast<size_t>(my_m)];
                            my_acc = fmaf(static_cast<float>(sel_d), ieee_mul_rn(xs0, ws0), my_acc);
                            my_acc = fmaf(static_cast<float>(d1),    ieee_mul_rn(xs1, ws1), my_acc);
                        }
                    }
                } else {
                    for (int g = 0; g < nb; g += 2) {
                        const int gb = g + static_cast<int>(sub_blk);
                        int32_t w0, w1, w2, w3;
                        load_w16(gb, w0, w1, w2, w3);
                        const size_t k_off = (static_cast<size_t>(gb) << 8) + sub_lane * 16u;

                        int32_t d0[4], d1b[4];
                        #pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const int4 xv = *reinterpret_cast<const int4*>(
                                x_q + static_cast<size_t>(m0 + mi) * static_cast<size_t>(K) + k_off
                            );
                            int32_t dot = __dp4a(xv.x, w0, 0);
                            dot = __dp4a(xv.y, w1, dot);
                            dot = __dp4a(xv.z, w2, dot);
                            dot = __dp4a(xv.w, w3, dot);
                            d0[mi] = dot;
                        }
                        #pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            if (4 + mi < m_cnt) {
                                const int4 xv = *reinterpret_cast<const int4*>(
                                    x_q + static_cast<size_t>(m0 + 4 + mi) * static_cast<size_t>(K) + k_off
                                );
                                int32_t dot = __dp4a(xv.x, w0, 0);
                                dot = __dp4a(xv.y, w1, dot);
                                dot = __dp4a(xv.z, w2, dot);
                                dot = __dp4a(xv.w, w3, dot);
                                d1b[mi] = dot;
                            } else {
                                d1b[mi] = 0;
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
                            const float ws0 = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                            const float ws1 = w_scales[static_cast<size_t>(g + 1) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                            const float xs0 = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(my_m)];
                            const float xs1 = x_s[static_cast<size_t>(g + 1) * static_cast<size_t>(M) + static_cast<size_t>(my_m)];
                            my_acc = fmaf(static_cast<float>(sel_d), ieee_mul_rn(xs0, ws0), my_acc);
                            my_acc = fmaf(static_cast<float>(d_hi),  ieee_mul_rn(xs1, ws1), my_acc);
                        }
                    }
                }
                if (active_lane) {
                    y[static_cast<size_t>(my_m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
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

    if (m_cnt == 1) {
        // Zero-spill M=1 decode / MTP fast path.
        float acc = 0.0f;
        const int m = m0;
        const int8_t* x_row = x_q + static_cast<size_t>(m) * static_cast<size_t>(K);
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
                const float ws = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                const float xs = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m)];
                acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs, ws), acc);
            }
        }
        if (lane == 0u) {
            y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = convert_out_rn<OutT>(acc);
        }
        pdl_trigger();
        return;
    }

    if (m_cnt <= 8) {
        // Zero-spill M=2..8 speculative verify fast path (compile-time unrolled registers).
        float acc[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

        for (int g = 0; g < nb; ++g) {
            int32_t w0, w1;
            load_w_block(g, w0, w1);
            const float ws = (lane == 0u)
                ? w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n)]
                : 0.0f;
            const size_t k_off = (static_cast<size_t>(g) << 8) + lane * 8u;

            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m_cnt) {
                    const int m = m0 + mi;
                    const int2 xv = *reinterpret_cast<const int2*>(
                        x_q + static_cast<size_t>(m) * static_cast<size_t>(K) + k_off
                    );
                    int32_t dot = __dp4a(xv.x, w0, 0);
                    dot = __dp4a(xv.y, w1, dot);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                    }
                    if (lane == 0u) {
                        const float xs = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m)];
                        acc[mi] = fmaf(static_cast<float>(dot), ieee_mul_rn(xs, ws), acc[mi]);
                    }
                }
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m_cnt) {
                    const int m = m0 + mi;
                    y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                        convert_out_rn<OutT>(acc[mi]);
                }
            }
        }
        pdl_trigger();
        return;
    }

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int g = 0; g < nb; ++g) {
        int32_t w0, w1;
        load_w_block(g, w0, w1);

        const float ws = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n)];
        const size_t k_off = (static_cast<size_t>(g) << 8) + lane * 8u;

        for (int mi = 0; mi < m_cnt; ++mi) {
            const int m = m0 + mi;
            const int2 xv = *reinterpret_cast<const int2*>(
                x_q + static_cast<size_t>(m) * static_cast<size_t>(K) + k_off
            );
            int32_t dot = __dp4a(xv.x, w0, 0);
            dot = __dp4a(xv.y, w1, dot);

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }

            if (lane == 0u) {
                const float xs = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m)];
                const float p_g = ieee_mul_rn(xs, ws);
                acc[mi] = fmaf(static_cast<float>(dot), p_g, acc[mi]);
            }
        }
    }

    if (lane == 0u) {
        for (int mi = 0; mi < m_cnt; ++mi) {
            const int m = m0 + mi;
            y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                convert_out_rn<OutT>(acc[mi]);
        }
    }
    pdl_trigger();
}

// ----------------------------------------------------------------------------
// 1b. Small-N K-cooperative Decode/Verify GEMV (1 output row per CTA, 4 warps across K).
// ----------------------------------------------------------------------------
// Eliminates SM starvation on RTX 5090 (170 SMs) for small-N layers:
//   - `hc_down` (N=256, K=8192): 256 CTAs vs 64 CTAs (4x SM utilization, 4 steps of 8 blocks)
//   - `shared_gate/up` / `k_proj` / `v_proj` (N=512, K=2048): 512 CTAs vs 128 CTAs (1 step!)
//   - `idx_qk` (N=640, K=2048): 640 CTAs vs 160 CTAs (1 step!)
// Launch: grid = (N, 1, 1), block = (128, 1, 1), M in 1..8, (K/256) % 4 == 0.
// Preserves exact ascending B256F fold order via `__shared__ int32_t s_dot[8][8]` (0-ULP!).

template <int Bits, typename OutT>
__device__ __forceinline__ void hint_dense_gemv_smalln_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    OutT* __restrict__ y,
    int M,
    int N,
    int K
) {
    using P = HintV2Params<Bits>;
    constexpr int MAX_NB = 32;
    __shared__ int32_t s_dot[MAX_NB][8]; // [block 0..31][m 0..7] -> 1 single CTA barrier for K<=8192!
    __shared__ float s_ws[MAX_NB];

    const int n = static_cast<int>(blockIdx.x);
    if (n >= N || M <= 0 || M > 8) return;
    pdl_wait();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub_blk = lane >> 4;   // 0 or 1
    const uint32_t sub_lane = lane & 15u; // 0..15

    const int nb = K >> 8;
    const size_t w_code_row_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_ms_row_stride   = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const uint8_t* w_codes_row = w_codes + static_cast<size_t>(n) * w_code_row_stride;
    const uint8_t* w_ms_row = (Bits == 8) ? nullptr : (w_mscales + static_cast<size_t>(n) * w_ms_row_stride);

    float acc0 = 0.0f;
    const int step_blks = (Bits == 8 || Bits == 4 || Bits == 5) ? (n_warps * 2) : n_warps;

    if (nb <= MAX_NB) {
        // Preload `w_scales` in parallel across first `nb` threads before the single barrier!
        if (static_cast<int>(threadIdx.x) < nb) {
            s_ws[threadIdx.x] = w_scales[static_cast<size_t>(threadIdx.x) * static_cast<size_t>(N) + static_cast<size_t>(n)];
        }
        // Fast path (`K <= 8192`): accumulate all `nb` blocks into `s_dot[g][mi]` with ZERO in-loop barriers!
        for (int g0 = 0; g0 < nb; g0 += step_blks) {
            if constexpr (Bits == 8 || Bits == 4 || Bits == 5) {
                const int g = g0 + warp_id * 2 + static_cast<int>(sub_blk);
                if (g < nb) {
                    const uint8_t* cb = w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block;
                    int32_t w0, w1, w2, w3;
                    if constexpr (Bits == 8) {
                        const int4 wv = *reinterpret_cast<const int4*>(cb + sub_lane * 16u);
                        w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                    } else if constexpr (Bits == 4) {
                        const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
                        const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                        const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                        const uint2 pk = *reinterpret_cast<const uint2*>(cb + sub_lane * 8u);
                        const uint4 tbl = __ldg(&kHint4Lut[sel]);
                        w0 = dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                        w1 = dec4_prmt_asm(tbl, pk.x >> 16);
                        w2 = dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                        w3 = dec4_prmt_asm(tbl, pk.y >> 16);
                    } else {
                        const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
                        const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                        const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                        const uint2 pk = *reinterpret_cast<const uint2*>(cb + sub_lane * 8u);
                        const uint32_t hi16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(cb + 128u + sub_lane * 2u));
                        dec5_g16_prmt(__ldg(&kHint5Lut[sel][0]), __ldg(&kHint5Lut[sel][1]), pk, hi16, w0, w1, w2, w3);
                    }
                    const size_t k_off = (static_cast<size_t>(g) << 8) + sub_lane * 16u;
                    int32_t d[8];
                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        if (mi < M) {
                            const int4 xv = *reinterpret_cast<const int4*>(
                                x_q + static_cast<size_t>(mi) * static_cast<size_t>(K) + k_off
                            );
                            int32_t dot = __dp4a(xv.x, w0, 0);
                            dot = __dp4a(xv.y, w1, dot);
                            dot = __dp4a(xv.z, w2, dot);
                            dot = __dp4a(xv.w, w3, dot);
                            d[mi] = dot;
                        } else {
                            d[mi] = 0;
                        }
                    }
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        #pragma unroll
                        for (int mi = 0; mi < 8; ++mi) d[mi] += __shfl_xor_sync(0xFFFFFFFFu, d[mi], off);
                    }
                    if (sub_lane < static_cast<uint32_t>(M)) {
                        const int32_t val = (sub_lane == 0u) ? d[0] : (sub_lane == 1u) ? d[1]
                                          : (sub_lane == 2u) ? d[2] : (sub_lane == 3u) ? d[3]
                                          : (sub_lane == 4u) ? d[4] : (sub_lane == 5u) ? d[5]
                                          : (sub_lane == 6u) ? d[6] : d[7];
                        s_dot[g][sub_lane] = val;
                    }
                }
            } else {
                const int g = g0 + warp_id;
                if (g < nb) {
                    int32_t w0, w1;
                    unpack_group8_i32x2<Bits>(
                        w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block,
                        w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block,
                        lane, w0, w1
                    );
                    const size_t k_off = (static_cast<size_t>(g) << 8) + lane * 8u;
                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        if (mi < M) {
                            const int2 xv = *reinterpret_cast<const int2*>(
                                x_q + static_cast<size_t>(mi) * static_cast<size_t>(K) + k_off
                            );
                            int32_t dot = __dp4a(xv.x, w0, 0);
                            dot = __dp4a(xv.y, w1, dot);
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                            }
                            if (lane == 0u) s_dot[g][mi] = dot;
                        }
                    }
                }
            }
        }
        __syncthreads();
        pdl_trigger();
        if (warp_id == 0 && lane < static_cast<uint32_t>(M)) {
            const int mi = static_cast<int>(lane);
            for (int g = 0; g < nb; ++g) {
                const float ws = s_ws[g];
                const float xs = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(mi)];
                acc0 = fmaf(static_cast<float>(s_dot[g][mi]), ieee_mul_rn(xs, ws), acc0);
            }
            y[static_cast<size_t>(mi) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                convert_out_rn<OutT>(acc0);
        }
        return;
    }

    for (int g0 = 0; g0 < nb; g0 += step_blks) {
        const int rem = nb - g0;
        const int n_step = (rem < step_blks) ? rem : step_blks;

        if constexpr (Bits == 8 || Bits == 4) {
            const int blk_in_step = warp_id * 2 + static_cast<int>(sub_blk);
            const int g = g0 + blk_in_step;
            if (g < nb) {
                const uint8_t* cb = w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block;
                int32_t w0, w1, w2, w3;
                if constexpr (Bits == 8) {
                    const int4 wv = *reinterpret_cast<const int4*>(cb + sub_lane * 16u);
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                } else {
                    const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
                    const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                    const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                    const uint2 pk = *reinterpret_cast<const uint2*>(cb + sub_lane * 8u);
                    const uint4 tbl = __ldg(&kHint4Lut[sel]);
                    w0 = dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                    w1 = dec4_prmt_asm(tbl, pk.x >> 16);
                    w2 = dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                    w3 = dec4_prmt_asm(tbl, pk.y >> 16);
                }
                const size_t k_off = (static_cast<size_t>(g) << 8) + sub_lane * 16u;
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < M) {
                        const int4 xv = *reinterpret_cast<const int4*>(
                            x_q + static_cast<size_t>(mi) * static_cast<size_t>(K) + k_off
                        );
                        int32_t dot = __dp4a(xv.x, w0, 0);
                        dot = __dp4a(xv.y, w1, dot);
                        dot = __dp4a(xv.z, w2, dot);
                        dot = __dp4a(xv.w, w3, dot);
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) {
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                        }
                        if (sub_lane == 0u) {
                            s_dot[blk_in_step][mi] = dot;
                        }
                    }
                }
            }
        } else {
            const int g = g0 + warp_id;
            if (g < nb) {
                int32_t w0, w1;
                unpack_group8_i32x2<Bits>(
                    w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block,
                    w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block,
                    lane,
                    w0,
                    w1
                );
                const size_t k_off = (static_cast<size_t>(g) << 8) + lane * 8u;
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < M) {
                        const int2 xv = *reinterpret_cast<const int2*>(
                            x_q + static_cast<size_t>(mi) * static_cast<size_t>(K) + k_off
                        );
                        int32_t dot = __dp4a(xv.x, w0, 0);
                        dot = __dp4a(xv.y, w1, dot);
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                        }
                        if (lane == 0u) {
                            s_dot[warp_id][mi] = dot;
                        }
                    }
                }
            }
        }

        __syncthreads();
        if (warp_id == 0 && lane < static_cast<uint32_t>(M)) {
            const int mi = static_cast<int>(lane);
            float a = acc0;
            for (int b = 0; b < step_blks; ++b) {
                if (b < n_step) {
                    const int g = g0 + b;
                    const float ws = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                    const float xs = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(mi)];
                    a = fmaf(static_cast<float>(s_dot[b][mi]), ieee_mul_rn(xs, ws), a);
                }
            }
            acc0 = a;
        }
        __syncthreads();
    }

    if (warp_id == 0 && lane < static_cast<uint32_t>(M)) {
        const int mi = static_cast<int>(lane);
        y[static_cast<size_t>(mi) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
            convert_out_rn<OutT>(acc0);
    }
    pdl_trigger();
}

// ----------------------------------------------------------------------------
// 1b2. Mapped-row M=1 Decode GEMV for Draft LM Head (`ids_ptr[0..N_map-1]`, -1 -> -inf).
// ----------------------------------------------------------------------------
// Launch: grid = ((N_map + 3) / 4, 1, 1), block = (128, 1, 1).
// Computes ONLY the `N_map` active shortlist rows directly from `lm_head` (0 extra VRAM!).
// Wave 10h: High-occupancy (`(N_map+7)/8` CTAs) SMEM-cached (`sx[2048]` + `sxs[8]` + `sLut4[256]`)
// 2-block-per-iter `uint2` coalesced warp kernel (`17.98 us` on 25.6K rows = 1,520 GB/s, 0-ULP exact!).
template <int Bits>
__device__ __forceinline__ void hint_dense_gemv_mapped_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ ids_ptr,
    float* __restrict__ y,
    int N_map,
    int K,
    int N_full
) {
    using P = HintV2Params<Bits>;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int nb = K >> 8;

    __shared__ __align__(16) int8_t sx_buf[(Bits == 4 || Bits == 8) ? 2048 : 1];
    __shared__ float sxs_buf[(Bits == 4 || Bits == 8) ? 8 : 1];

    pdl_wait();
    if constexpr ((Bits == 4 || Bits == 8)) {
        if (K == 2048) {
            int4* sx_i4 = reinterpret_cast<int4*>(sx_buf);
            const int4* xq_i4 = reinterpret_cast<const int4*>(x_q);
            for (int i = tid; i < 128; i += static_cast<int>(blockDim.x)) {
                sx_i4[i] = xq_i4[i];
            }
            if (tid < 8) sxs_buf[tid] = x_s[tid];
        }
    }
    __syncthreads();

    const int idx = static_cast<int>(blockIdx.x) * n_warps + warp_id;
    if (idx >= N_map) {
        pdl_trigger();
        return;
    }

    const int tok = ids_ptr[idx];
    if (tok < 0 || tok >= N_full) {
        pdl_trigger();
        if (lane == 0u) y[idx] = -1.0e30f;
        return;
    }

    const size_t w_c_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_m_stride = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const uint8_t* w_c_row = w_codes + static_cast<size_t>(tok) * w_c_stride;
    const uint8_t* w_m_row = (Bits == 8) ? nullptr : (w_mscales + static_cast<size_t>(tok) * w_m_stride);

    float acc = 0.0f;
    if constexpr ((Bits == 8 || Bits == 4)) {
        const int8_t* x_src = (K == 2048) ? sx_buf : x_q;
        const float* xs_src = (K == 2048) ? sxs_buf : x_s;
        const uint32_t sub_blk = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        for (int g = 0; g < nb; g += 2) {
            const int gb = g + static_cast<int>(sub_blk);
            const uint8_t* cb = w_c_row + static_cast<size_t>(gb) * P::code_bytes_per_block;
            int32_t w0, w1, w2, w3;
            if constexpr (Bits == 8) {
                const int4 wv = __ldcs(reinterpret_cast<const int4*>(cb + sub_lane * 16u));
                w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
            } else {
                const uint8_t* mb = w_m_row + static_cast<size_t>(gb) * P::mscales_bytes_per_block;
                const uint32_t ms4 = __ldcs(reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u)));
                const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                const uint2 pk = __ldcs(reinterpret_cast<const uint2*>(cb + sub_lane * 8u));
                const uint4 tbl = __ldg(&kHint4Lut[sel]);
                w0 = dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                w1 = dec4_prmt_asm(tbl, pk.x >> 16);
                w2 = dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                w3 = dec4_prmt_asm(tbl, pk.y >> 16);
            }
            const int4 xv = *reinterpret_cast<const int4*>(x_src + (static_cast<size_t>(gb) << 8) + sub_lane * 16u);
            int32_t dot = __dp4a(xv.x, w0, 0);
            dot = __dp4a(xv.y, w1, dot);
            dot = __dp4a(xv.z, w2, dot);
            dot = __dp4a(xv.w, w3, dot);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            const int32_t dot1 = __shfl_sync(0xFFFFFFFFu, dot, 16);
            if (lane == 0u) {
                const float ws0 = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N_full) + static_cast<size_t>(tok)];
                const float ws1 = w_scales[static_cast<size_t>(g + 1) * static_cast<size_t>(N_full) + static_cast<size_t>(tok)];
                acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs_src[g], ws0), acc);
                acc = fmaf(static_cast<float>(dot1), ieee_mul_rn(xs_src[g + 1], ws1), acc);
            }
        }
    } else {
        for (int g = 0; g < nb; ++g) {
            int32_t w0, w1;
            unpack_group8_i32x2<Bits>(
                w_c_row + static_cast<size_t>(g) * P::code_bytes_per_block,
                w_m_row + static_cast<size_t>(g) * P::mscales_bytes_per_block,
                lane, w0, w1
            );
            const int2 xv = *reinterpret_cast<const int2*>(x_q + (static_cast<size_t>(g) << 8) + lane * 8u);
            int32_t dot = __dp4a(xv.x, w0, 0);
            dot = __dp4a(xv.y, w1, dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            if (lane == 0u) {
                const float ws = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N_full) + static_cast<size_t>(tok)];
                acc = fmaf(static_cast<float>(dot), ieee_mul_rn(x_s[g], ws), acc);
            }
        }
    }
    pdl_trigger();
    if (lane == 0u) y[idx] = acc;
}

// ----------------------------------------------------------------------------
// 1b3. Dual-matrix Small-N K-cooperative Decode/Verify GEMV (fuses `shared_gate+up` & `k+v`).
// ----------------------------------------------------------------------------
// Launch: grid = (2 * N, 1, 1), block = (128, 1, 1).
// CTAs `0..N-1` compute `y1 = X @ W1^T`; CTAs `N..2N-1` compute `y2 = X @ W2^T` (0-ULP exact!).
template <int Bits>
__device__ __forceinline__ void hint_dense_gemv_smalln_dual_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_mscales,
    const float* __restrict__ w1_scales,
    float* __restrict__ y1,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_mscales,
    const float* __restrict__ w2_scales,
    float* __restrict__ y2,
    int M,
    int N,
    int K
) {
    const int bx = static_cast<int>(blockIdx.x);
    const bool second = (bx >= N);
    const int n = second ? (bx - N) : bx;
    if (n >= N || M <= 0 || M > 8) return;

    using P = HintV2Params<Bits>;
    constexpr int MAX_NB = 32;
    __shared__ int32_t s_dot[MAX_NB][8];
    __shared__ uint4 sLut4_buf[Bits == 4 ? 256 : 1];
    if constexpr (Bits == 4) {
        const int tid = static_cast<int>(threadIdx.x);
        sLut4_buf[tid]       = kHint4Lut[tid];
        sLut4_buf[tid + 128] = kHint4Lut[tid + 128];
    }
    pdl_wait();
    if constexpr (Bits == 4) __syncthreads();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub_blk = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    const int nb = K >> 8;

    const uint8_t* wc_base = second ? w2_codes : w1_codes;
    const uint8_t* wm_base = second ? w2_mscales : w1_mscales;
    const float* ws_base = second ? w2_scales : w1_scales;
    float* y_dst = second ? y2 : y1;

    const size_t w_c_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_m_stride = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const uint8_t* w_codes_row = wc_base + static_cast<size_t>(n) * w_c_stride;
    const uint8_t* w_ms_row = (Bits == 8) ? nullptr : (wm_base + static_cast<size_t>(n) * w_m_stride);

    constexpr int BLOCKS_PER_STEP = (Bits == 8 || Bits == 4 || Bits == 5) ? 8 : 4;
    for (int g0 = 0; g0 < nb; g0 += BLOCKS_PER_STEP) {
        if constexpr (Bits == 8 || Bits == 4 || Bits == 5) {
            const int g = g0 + warp_id * 2 + static_cast<int>(sub_blk);
            if (g < nb) {
                const uint8_t* cb = w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block;
                int32_t w0, w1, w2, w3;
                if constexpr (Bits == 8) {
                    const int4 wv = *reinterpret_cast<const int4*>(cb + sub_lane * 16u);
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                } else if constexpr (Bits == 4) {
                    const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
                    const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                    const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                    const uint2 pk = *reinterpret_cast<const uint2*>(cb + sub_lane * 8u);
                    const uint4 tbl = sLut4_buf[sel];
                    w0 = dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                    w1 = dec4_prmt_asm(tbl, pk.x >> 16);
                    w2 = dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                    w3 = dec4_prmt_asm(tbl, pk.y >> 16);
                } else {
                    const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
                    const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                    const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                    const uint2 pk = *reinterpret_cast<const uint2*>(cb + sub_lane * 8u);
                    const uint32_t hi16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(cb + 128u + sub_lane * 2u));
                    dec5_g16_prmt(__ldg(&kHint5Lut[sel][0]), __ldg(&kHint5Lut[sel][1]), pk, hi16, w0, w1, w2, w3);
                }
                const size_t k_off = (static_cast<size_t>(g) << 8) + sub_lane * 16u;
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < M) {
                        const int4 xv = *reinterpret_cast<const int4*>(x_q + static_cast<size_t>(mi) * static_cast<size_t>(K) + k_off);
                        int32_t dot = __dp4a(xv.x, w0, 0);
                        dot = __dp4a(xv.y, w1, dot);
                        dot = __dp4a(xv.z, w2, dot);
                        dot = __dp4a(xv.w, w3, dot);
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                        if (sub_lane == 0u) s_dot[g][mi] = dot;
                    }
                }
            }
        } else {
            const int g = g0 + warp_id;
            if (g < nb) {
                int32_t w0, w1;
                unpack_group8_i32x2<Bits>(
                    w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block,
                    w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block,
                    lane, w0, w1
                );
                const size_t k_off = (static_cast<size_t>(g) << 8) + lane * 8u;
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < M) {
                        const int2 xv = *reinterpret_cast<const int2*>(x_q + static_cast<size_t>(mi) * static_cast<size_t>(K) + k_off);
                        int32_t dot = __dp4a(xv.x, w0, 0);
                        dot = __dp4a(xv.y, w1, dot);
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                        if (lane == 0u) s_dot[g][mi] = dot;
                    }
                }
            }
        }
    }
    __syncthreads();
    pdl_trigger();
    if (warp_id == 0 && lane < static_cast<uint32_t>(M)) {
        const int mi = static_cast<int>(lane);
        float acc = 0.0f;
        for (int g = 0; g < nb; ++g) {
            const float ws = ws_base[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n)];
            const float xs = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(mi)];
            acc = fmaf(static_cast<float>(s_dot[g][mi]), ieee_mul_rn(xs, ws), acc);
        }
        y_dst[static_cast<size_t>(mi) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
    }
}

// ----------------------------------------------------------------------------
// 1c. SM80+/Blackwell INT8 Tensor Core Verify GEMM (`M = 1..8`, `mma.sync.m16n8k32`).
// ----------------------------------------------------------------------------
// High-occupancy coalesced load into tiny per-warp swizzled SMEM `sW[16][64]` (1 KiB/warp,
// 2 KiB/CTA total SMEM, ZERO `sLut4` SMEM/barriers — uses `__ldg(&kHint4Lut[sel])`!)
// -> `ldmatrix.x4` -> `mma.sync.m16n8k32` with 0-ULP ascending B256F FMA fold!
//   - `KSplit == 1`: 32 output rows/CTA, 64 threads (2 warps), grid = ((N+31)/32, 1, 1)
//   - `KSplit == 2`: 16 output rows/CTA, 64 threads (2 warps across K), grid = ((N+15)/16, 1, 1)

__device__ __forceinline__ int vtc_swz64(int r, int col16) {
    return (r << 6) | ((col16 ^ ((r >> 1) & 3)) << 4);
}
__device__ __forceinline__ int vtc_swz256(int r, int col16) {
    return (r << 8) | ((col16 ^ (r & 7)) << 4);
}
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void vtc_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
}
#endif

template <int Bits, typename OutT, int KSplit>
__device__ __forceinline__ void hint_dense_verify_tc_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    OutT* __restrict__ y,
    int M,
    int N,
    int K
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_mscales; (void)w_scales; (void)y; (void)M; (void)N; (void)K;
#else
    using P = HintV2Params<Bits>;
    constexpr int SW_BYTES = (Bits == 8 || Bits == 4) ? 1024 : 4096;
    __shared__ alignas(16) int8_t sW[2][SW_BYTES];
    __shared__ int32_t s_c[KSplit == 2 ? 32 : 1][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int grp = static_cast<int>(lane >> 2);   // 0..7
    const int tig = static_cast<int>(lane & 3u);   // 0..3
    const int ld_r = static_cast<int>(lane & 15u);
    const int ld_c16 = static_cast<int>(lane >> 4);

    pdl_wait();
    if (M <= 0 || M > 8) return;

    const int n_base = (KSplit == 2)
        ? (static_cast<int>(blockIdx.x) * 16)
        : (static_cast<int>(blockIdx.x) * 32 + warp_id * 16);
    const int n0_r = n_base + grp;
    const int n1_r = n0_r + 8;
    const bool ok0 = (n0_r < N);
    const bool ok1 = (n1_r < N);

    const int nb = K >> 8;
    const size_t w_c_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_m_stride = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    int8_t* sW_warp = &sW[warp_id][0];

    const int m0 = 2 * tig;
    const int m1 = m0 + 1;
    const bool m_b_ok = (grp < M);
    const int8_t* x_b_row = x_q + (m_b_ok ? static_cast<size_t>(grp) * static_cast<size_t>(K) : 0u);

    auto run_block = [&](int g, int32_t c_blk[4]) __attribute__((always_inline)) {
        c_blk[0] = 0; c_blk[1] = 0; c_blk[2] = 0; c_blk[3] = 0;
        const size_t k_blk = static_cast<size_t>(g) << 8;
        const size_t g_c_off = static_cast<size_t>(g) * P::code_bytes_per_block;
        const size_t g_m_off = static_cast<size_t>(g) * P::mscales_bytes_per_block;

        if constexpr (Bits == 8 || Bits == 4) {
            // Stream 64 K-cols at a time through tiny 1 KiB/warp swizzled SMEM (4 iterations = 256 cols).
            // 32 lanes = 8 rows (grp=0..7) x 4 lanes (tig=0..3):
            //   W8: 4 x int4  = 64 contiguous bytes/row (2 exact 32B sectors)
            //   W4: 4 x uint2 = 32 contiguous bytes/row (1 exact 32B sector) + __ldg(kHint4Lut)!
            const uint8_t* cb0 = ok0 ? (w_codes + static_cast<size_t>(n0_r) * w_c_stride + g_c_off) : nullptr;
            const uint8_t* cb1 = ok1 ? (w_codes + static_cast<size_t>(n1_r) * w_c_stride + g_c_off) : nullptr;
            const uint8_t* mb0 = (Bits == 4 && ok0) ? (w_mscales + static_cast<size_t>(n0_r) * w_m_stride + g_m_off) : nullptr;
            const uint8_t* mb1 = (Bits == 4 && ok1) ? (w_mscales + static_cast<size_t>(n1_r) * w_m_stride + g_m_off) : nullptr;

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
                *reinterpret_cast<int4*>(sW_warp + vtc_swz64(grp, tig)) = wv0;
                *reinterpret_cast<int4*>(sW_warp + vtc_swz64(grp + 8, tig)) = wv1;
                __syncwarp();

                #pragma unroll
                for (int s32 = 0; s32 < 2; ++s32) {
                    const int kk = q64 * 64 + s32 * 32;
                    uint32_t a0, a1, a2, a3;
                    vtc_ldsm4(a0, a1, a2, a3, sW_warp + vtc_swz64(ld_r, s32 * 2 + ld_c16));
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
                    const uint8_t* cb = w_codes + static_cast<size_t>(gn) * w_c_stride + g_c_off;
                    const uint8_t* mb = w_mscales + static_cast<size_t>(gn) * w_m_stride + g_m_off;
                    unpack_group8_i32x2<Bits>(cb, mb, lane, w0, w1);
                }
                *reinterpret_cast<int2*>(sW_warp + vtc_swz256(r, static_cast<int>(lane >> 1)) + static_cast<int>(lane & 1u) * 8) = make_int2(w0, w1);
            }
            __syncwarp();
            #pragma unroll
            for (int q32 = 0; q32 < 8; ++q32) {
                const int kk = q32 * 32;
                uint32_t a0, a1, a2, a3;
                vtc_ldsm4(a0, a1, a2, a3, sW_warp + vtc_swz256(ld_r, q32 * 2 + ld_c16));
                uint32_t b0 = 0u, b1 = 0u;
                if (m_b_ok) {
                    b0 = *reinterpret_cast<const uint32_t*>(x_b_row + k_blk + kk + tig * 4);
                    b1 = *reinterpret_cast<const uint32_t*>(x_b_row + k_blk + kk + 16 + tig * 4);
                }
                mma_s8_m16n8k32(c_blk, a0, a1, a2, a3, b0, b1, c_blk);
            }
            __syncwarp();
        }
    };

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    auto fold_block = [&](int g, const int32_t c_blk[4]) __attribute__((always_inline)) {
        const float ws0 = ok0 ? w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n0_r)] : 0.0f;
        const float ws1 = ok1 ? w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n1_r)] : 0.0f;
        const float xs0 = (m0 < M) ? x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m0)] : 0.0f;
        const float xs1 = (m1 < M) ? x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m1)] : 0.0f;
        acc[0] = fmaf(static_cast<float>(c_blk[0]), ieee_mul_rn(xs0, ws0), acc[0]);
        acc[1] = fmaf(static_cast<float>(c_blk[1]), ieee_mul_rn(xs1, ws0), acc[1]);
        acc[2] = fmaf(static_cast<float>(c_blk[2]), ieee_mul_rn(xs0, ws1), acc[2]);
        acc[3] = fmaf(static_cast<float>(c_blk[3]), ieee_mul_rn(xs1, ws1), acc[3]);
    };

    if constexpr (KSplit == 2) {
        for (int g0 = 0; g0 < nb; g0 += 2) {
            const int g = g0 + warp_id;
            int32_t c_blk[4] = { 0, 0, 0, 0 };
            if (g < nb) run_block(g, c_blk);
            if (warp_id == 1) {
                s_c[lane][0] = c_blk[0];
                s_c[lane][1] = c_blk[1];
                s_c[lane][2] = c_blk[2];
                s_c[lane][3] = c_blk[3];
            }
            __syncthreads();
            if (warp_id == 0) {
                fold_block(g0, c_blk);
                if (g0 + 1 < nb) {
                    int32_t c1[4] = { s_c[lane][0], s_c[lane][1], s_c[lane][2], s_c[lane][3] };
                    fold_block(g0 + 1, c1);
                }
            }
            if (g0 + 2 < nb) __syncthreads();
        }
        if (warp_id == 0) {
            if (ok0 && m0 < M) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0_r)] = convert_out_rn<OutT>(acc[0]);
            if (ok0 && m1 < M) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0_r)] = convert_out_rn<OutT>(acc[1]);
            if (ok1 && m0 < M) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1_r)] = convert_out_rn<OutT>(acc[2]);
            if (ok1 && m1 < M) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1_r)] = convert_out_rn<OutT>(acc[3]);
        }
    } else {
        for (int g = 0; g < nb; ++g) {
            int32_t c_blk[4];
            run_block(g, c_blk);
            fold_block(g, c_blk);
        }
        if (ok0 && m0 < M) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0_r)] = convert_out_rn<OutT>(acc[0]);
        if (ok0 && m1 < M) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0_r)] = convert_out_rn<OutT>(acc[1]);
        if (ok1 && m0 < M) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1_r)] = convert_out_rn<OutT>(acc[2]);
        if (ok1 && m1 < M) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1_r)] = convert_out_rn<OutT>(acc[3]);
    }
    pdl_trigger();
#endif
}

// ----------------------------------------------------------------------------
// 2. Universal SM75+ `nvcuda::wmma` INT8 (16x16x16) Prefill GEMM core.
// ----------------------------------------------------------------------------
// Launch: grid = ((N + 63) / 64, (M + 63) / 64, 1), block = (256, 1, 1).
// Tile: BM = 64, BN = 64, BK = 256 (exact 1 block per K-loop step).
// Static SMEM: ~43.8 KiB (< 48 KiB default on every GPU since Turing SM75).

template <int Bits, typename OutT>
__device__ __forceinline__ void hint_dense_gemm_wmma_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    OutT* __restrict__ y,
    int M,
    int N,
    int K
) {
    using namespace nvcuda;
    using P = HintV2Params<Bits>;

    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 256;
    constexpr int S_STRIDE = 288;  // 256 + 32 padding -> 32-byte aligned rows for WMMA load_matrix_sync (#358 N5)

    __shared__ alignas(32) int8_t sA[BM][S_STRIDE];
    __shared__ alignas(32) int8_t sB[BN][S_STRIDE];
    __shared__ alignas(32) int32_t sC[8][256];  // 16x16 staging per warp (8 warps x 1 KiB)
    __shared__ float sXs[BM];
    __shared__ float sWs[BN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int warp_m = warp_id >> 1;  // 0..3 -> M tile 16 rows
    const int warp_n = warp_id & 1;   // 0..1 -> N tile 32 cols (2 x 16)

    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int nb = K >> 8;

    const size_t w_code_row_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_ms_row_stride   = static_cast<size_t>(nb) * P::mscales_bytes_per_block;

    // 2 N-tiles (16x16 each) x 8 elements/lane = 16 f32 accumulators per thread.
    float acc[2][8];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[ni][e] = 0.0f;
    }

    const int load_row_base = tid >> 5;   // 0..7
    const int load_col8     = tid & 31;   // 0..31 -> 8 bytes

    for (int g = 0; g < nb; ++g) {
        // Cooperative load of sA[64][256].
        const size_t k_blk_off = static_cast<size_t>(g) << 8;
        #pragma unroll
        for (int r = 0; r < BM; r += 8) {
            const int lr = r + load_row_base;
            const int gm = m0 + lr;
            int2 xv = make_int2(0, 0);
            if (gm < M) {
                xv = *reinterpret_cast<const int2*>(
                    x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + k_blk_off + load_col8 * 8
                );
            }
            *reinterpret_cast<int2*>(&sA[lr][load_col8 * 8]) = xv;
        }

        // Cooperative inline unpack of sB[64][256] (8 warps x 8 rows each).
        #pragma unroll
        for (int r = 0; r < BN; r += 8) {
            const int lr = r + warp_id;
            const int gn = n0 + lr;
            int32_t w0 = 0, w1 = 0;
            if (gn < N) {
                const uint8_t* codes_blk = w_codes + static_cast<size_t>(gn) * w_code_row_stride +
                                           static_cast<size_t>(g) * P::code_bytes_per_block;
                const uint8_t* ms_blk = (Bits == 8) ? nullptr
                                                    : (w_mscales + static_cast<size_t>(gn) * w_ms_row_stride +
                                                       static_cast<size_t>(g) * P::mscales_bytes_per_block);
                unpack_group8_i32x2<Bits>(codes_blk, ms_blk, lane, w0, w1);
            }
            *reinterpret_cast<int2*>(&sB[lr][lane * 8u]) = make_int2(w0, w1);
        }

        if (tid < BM) {
            const int gm = m0 + tid;
            sXs[tid] = (gm < M) ? x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(gm)] : 0.0f;
        }
        if (tid < BN) {
            const int gn = n0 + tid;
            sWs[tid] = (gn < N) ? w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(gn)] : 0.0f;
        }
        __syncthreads();

        // 16 K-steps of 16 -> exact int32 block sum C_g over 256 elements via WMMA.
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

        // Exact B256F ascending-block FMA fold via per-warp SMEM staging (100% arch-portable).
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::store_matrix_sync(&sC[warp_id][0], c_frag[ni], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int idx = static_cast<int>(lane) + e * 32;
                const int lm = warp_m * 16 + (idx >> 4);
                const int ln = warp_n * 32 + ni * 16 + (idx & 15);
                const float p_g = ieee_mul_rn(sXs[lm], sWs[ln]);
                acc[ni][e] = fmaf(static_cast<float>(sC[warp_id][idx]), p_g, acc[ni][e]);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Epilogue store.
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int idx = static_cast<int>(lane) + e * 32;
            const int gm = m0 + warp_m * 16 + (idx >> 4);
            const int gn = n0 + warp_n * 32 + ni * 16 + (idx & 15);
            if (gm < M && gn < N) {
                y[static_cast<size_t>(gm) * static_cast<size_t>(N) + static_cast<size_t>(gn)] =
                    convert_out_rn<OutT>(acc[ni][e]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3. SM80+/Blackwell `mma.sync.aligned.m16n8k32` INT8 Prefill GEMM core.
// ----------------------------------------------------------------------------
// Launch: grid = ((N + 63) / 64, (M + 63) / 64, 1), block = (256, 1, 1).
// Delegates automatically to `hint_dense_gemm_wmma_impl` when compiled for SM75.

template <int Bits, typename OutT>
__device__ __forceinline__ void hint_dense_gemm_tc_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    OutT* __restrict__ y,
    int M,
    int N,
    int K
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    hint_dense_gemm_wmma_impl<Bits, OutT>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
#else
    using P = HintV2Params<Bits>;

    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 256;
    constexpr int S_STRIDE = 272;

    __shared__ alignas(16) int8_t sA[BM][S_STRIDE];
    __shared__ alignas(16) int8_t sB[BN][S_STRIDE];
    __shared__ float sXs[BM];
    __shared__ float sWs[BN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int group_id = static_cast<int>(lane >> 2);   // 0..7
    const int tid_in_grp = static_cast<int>(lane & 3u); // 0..3
    const int warp_m = warp_id >> 1;                    // 0..3
    const int warp_n = warp_id & 1;                     // 0..1

    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int nb = K >> 8;

    const size_t w_code_row_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_ms_row_stride   = static_cast<size_t>(nb) * P::mscales_bytes_per_block;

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
            const int gm = m0 + lr;
            int2 xv = make_int2(0, 0);
            if (gm < M) {
                xv = *reinterpret_cast<const int2*>(
                    x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + k_blk_off + load_col8 * 8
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
                const uint8_t* codes_blk = w_codes + static_cast<size_t>(gn) * w_code_row_stride +
                                           static_cast<size_t>(g) * P::code_bytes_per_block;
                const uint8_t* ms_blk = (Bits == 8) ? nullptr
                                                    : (w_mscales + static_cast<size_t>(gn) * w_ms_row_stride +
                                                       static_cast<size_t>(g) * P::mscales_bytes_per_block);
                unpack_group8_i32x2<Bits>(codes_blk, ms_blk, lane, w0, w1);
            }
            *reinterpret_cast<int2*>(&sB[lr][lane * 8u]) = make_int2(w0, w1);
        }

        if (tid < BM) {
            const int gm = m0 + tid;
            sXs[tid] = (gm < M) ? x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(gm)] : 0.0f;
        }
        if (tid < BN) {
            const int gn = n0 + tid;
            sWs[tid] = (gn < N) ? w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(gn)] : 0.0f;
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

        // 8 K-steps of 32 -> exact int32 block sum C_g over 256 elements.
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

        // Exact B256F ascending-block FMA fold in registers.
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

    const int gm0 = m0 + warp_m * 16 + group_id;
    const int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gn0 = n0 + warp_n * 32 + ni * 8 + 2 * tid_in_grp;
        const int gn1 = gn0 + 1;
        if (gm0 < M && gn0 < N) {
            y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + static_cast<size_t>(gn0)] = convert_out_rn<OutT>(acc[ni][0]);
        }
        if (gm0 < M && gn1 < N) {
            y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + static_cast<size_t>(gn1)] = convert_out_rn<OutT>(acc[ni][1]);
        }
        if (gm1 < M && gn0 < N) {
            y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + static_cast<size_t>(gn0)] = convert_out_rn<OutT>(acc[ni][2]);
        }
        if (gm1 < M && gn1 < N) {
            y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + static_cast<size_t>(gn1)] = convert_out_rn<OutT>(acc[ni][3]);
        }
    }
#endif
}

// ----------------------------------------------------------------------------
// 4. High-throughput SM80+/Blackwell 128x128x64 (1 CTA/SM ZERO-SPILL,
//    4-stage cp.async for Bits==8 & Bits==4, kk register double-buffering,
//    fused scale preload, zero-bank-conflict 64B swizzle, BF16x2 epilogue).
// ----------------------------------------------------------------------------
// Launch: grid = ((N + 127) / 128, (M + 127) / 128, 1), block = (256, 1, 1),
//         shared = 66560 (Bits==8 or Bits==4), 34816 (Bits==5 or Bits==6).

__device__ __forceinline__ int dense_swz64(int row, int col16) {
    return (row << 6) | ((col16 ^ ((row >> 1) & 3)) << 4);
}
__device__ __forceinline__ int dense_swz128(int row, int col16) {
    return (row << 7) | ((col16 ^ (row & 7)) << 4);
}
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void dense_cp16_z(void* dst, const void* src, bool valid) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void dense_cp4_z(void* dst, const void* src, bool valid) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void dense_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
}
#endif

template <int Bits, typename OutT>
__device__ __forceinline__ void hint_dense_gemm_tc128_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    OutT* __restrict__ y,
    int M,
    int N,
    int K
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_mscales; (void)w_scales; (void)y; (void)M; (void)N; (void)K;
#else
    using P = HintV2Params<Bits>;
    constexpr int BM = 128, BN = 128;
    constexpr int BK = (Bits == 8) ? 128 : 64;
    constexpr int NTHR = (Bits == 4) ? 512 : 256;
    constexpr int WN_TILES = (Bits == 4) ? 4 : 8;
    constexpr int STAGES = (Bits == 8) ? 3 : ((Bits == 4) ? 4 : 2);
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    __shared__ float sXs_buf[2][BM];
    __shared__ float sWs_buf[2][BN];
    float* sXs = &sXs_buf[0][0];
    float* sWs = &sWs_buf[0][0];

    int8_t*  sA_all   = reinterpret_cast<int8_t*>(dyn_smem);
    uint8_t* sWc_all  = nullptr;
    uint8_t* sWm_all  = nullptr;
    int8_t*  sB_all   = nullptr;
    uint4*   sLut4_v4 = nullptr;
    if constexpr (Bits == 8) {
        // 3-stage BK=128 pipeline: sA[3][16K]=48K + sB[3][16K]=48K = 98,304 B (+ 2K static = 100,352 B <= 101,376 B)!
        sB_all = sA_all + STAGES * BM * BK;
    } else if constexpr (Bits == 4) {
        // 512-thread (4x4 = 16 warps/SM) 4-stage + double-buffered sB[2] + SMEM sLut4_v4:
        // sA[4][8K]=32K + sWc[4][4K]=16K + sWm[4][512]=2K + sB[2][8K]=16K + sLut4=4K = 70 KiB (< 75776 B)!
        sWc_all  = reinterpret_cast<uint8_t*>(sA_all + STAGES * BM * BK);
        sWm_all  = sWc_all + STAGES * BN * 32;
        sB_all   = reinterpret_cast<int8_t*>(sWm_all + STAGES * BN * 4);
        sLut4_v4 = reinterpret_cast<uint4*>(sB_all + 2 * BN * BK);
    } else {
        sB_all = sA_all + STAGES * BM * BK;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int wm = (Bits == 4) ? (warp_id >> 2) : (warp_id >> 1);
    const int wn = (Bits == 4) ? (warp_id & 3)  : (warp_id & 1);
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);

    if constexpr (Bits == 4) {
        if (tid < 256) sLut4_v4[tid] = kHint4Lut[tid];
    }

    // 2D L2 raster swizzle: group 8 M-tiles together, iterate M-tiles fastest inside the group,
    // then N-tiles (weights read ONCE from DRAM per 8 M-tiles -> 8x L2 weight reuse!).
    const int n_tiles = static_cast<int>(gridDim.x);
    const int m_tiles = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * n_tiles + static_cast<int>(blockIdx.x);
    constexpr int GM = 8;
    const int g_first = (lin / (GM * n_tiles)) * GM;
    const int g_sz = (m_tiles - g_first < GM) ? (m_tiles - g_first) : GM;
    const int in_g = lin - g_first * n_tiles;
    const int m0 = (g_first + in_g % g_sz) * BM;
    const int n0 = (in_g / g_sz) * BN;
    const int nb = K >> 8;
    const size_t w_c_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_m_stride = static_cast<size_t>(nb) * P::mscales_bytes_per_block;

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
                const int gm = m0 + row;
                const bool ok = gm < M;
                dense_cp16_z(sA + dense_swz128(row, c16), x_q + (ok ? static_cast<size_t>(gm) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < (512 / NTHR); ++i) {
                const int id = tid + i * NTHR;
                const int row = id >> 2;
                const int c16 = id & 3;
                const int gm = m0 + row;
                const bool ok = gm < M;
                dense_cp16_z(sA + dense_swz64(row, c16), x_q + (ok ? static_cast<size_t>(gm) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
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
            dense_cp16_z(sB + dense_swz128(row, c16), w_codes + (ok ? static_cast<size_t>(gn) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
        }
    };
    auto issue_B4_raw = [&](int st, int st_idx) {
        const int g = st_idx >> 2;
        const int qk = st_idx & 3;
        uint8_t* sWc = sWc_all + st * BN * 32;
        uint8_t* sWm = sWm_all + st * BN * 4;
        if (tid < 256) {
            const int row = tid >> 1;
            const int h16 = tid & 1;
            const int gn = n0 + row;
            const bool ok = gn < N;
            const uint8_t* src = w_codes + (ok ? static_cast<size_t>(gn) * w_c_stride : 0u) + static_cast<size_t>(g) * 128u + qk * 32 + h16 * 16;
            dense_cp16_z(sWc + row * 32 + h16 * 16, src, ok);
        } else if (tid < 256 + BN) {
            const int gn = n0 + (tid - 256);
            const bool ok = gn < N;
            const uint8_t* src = w_mscales + (ok ? static_cast<size_t>(gn) * w_m_stride : 0u) + static_cast<size_t>(g) * 16u + qk * 4;
            dense_cp4_z(sWm + (tid - 256) * 4, src, ok);
        }
    };
    auto unpack_B4_to = [&](int st_src, int sb_slot) {
        const uint8_t* sWc = sWc_all + st_src * BN * 32;
        const uint8_t* sWm = sWm_all + st_src * BN * 4;
        int8_t* sB = sB_all + sb_slot * BN * BK;
        const int row = tid >> 2;
        const int c16 = tid & 3;
        const uint32_t sel = static_cast<uint32_t>(sWm[row * 4 + c16]);
        const uint2 pk = *reinterpret_cast<const uint2*>(sWc + row * 32 + c16 * 8);
        const uint4 tbl = sLut4_v4[sel];
        *reinterpret_cast<int4*>(sB + dense_swz64(row, c16)) =
            make_int4(dec4_prmt_asm(tbl, pk.x & 0xFFFFu), dec4_prmt_asm(tbl, pk.x >> 16),
                      dec4_prmt_asm(tbl, pk.y & 0xFFFFu), dec4_prmt_asm(tbl, pk.y >> 16));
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
                const uint8_t* cb = w_codes + static_cast<size_t>(gn) * w_c_stride + static_cast<size_t>(g) * P::code_bytes_per_block;
                const uint8_t* mb = w_mscales + static_cast<size_t>(gn) * w_m_stride + static_cast<size_t>(g) * P::mscales_bytes_per_block;
                int32_t w0, w1, w2, w3;
                unpack_group8_i32x2<Bits>(cb, mb, g16 * 2u + 0u, w0, w1);
                unpack_group8_i32x2<Bits>(cb, mb, g16 * 2u + 1u, w2, w3);
                v = make_int4(w0, w1, w2, w3);
            }
            *reinterpret_cast<int4*>(sB + dense_swz64(lr, c16)) = v;
        }
    };

    const int n_stages = nb * (256 / BK);
    if constexpr (Bits == 8) {
        issue_A(0, 0); issue_B8(0, 0); asm volatile("cp.async.commit_group;\n" ::);
        if (n_stages > 1) { issue_A(1, BK); issue_B8(1, BK); }
        asm volatile("cp.async.commit_group;\n" ::);
    } else if constexpr (Bits == 4) {
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            if (p < n_stages) { issue_A(p, p * BK); issue_B4_raw(p, p); }
            asm volatile("cp.async.commit_group;\n" ::);
        }
        asm volatile("cp.async.wait_group 2;\n" ::);
        __syncthreads();
        unpack_B4_to(0, 0);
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

        // Double-buffered sXs/sWs (`g & 1`) preloaded before qk=0 __syncthreads(): zero race, zero extra barrier!
        float* sXs_g = sXs + (g & 1) * BM;
        float* sWs_g = sWs + (g & 1) * BN;
        if (tid < BM) { const int gm = m0 + tid; sXs_g[tid] = (gm < M) ? x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(gm)] : 0.0f; }
        else if (tid < BM + BN) { const int gn = n0 + (tid - BM); sWs_g[tid - BM] = (gn < N) ? w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(gn)] : 0.0f; }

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
                uint32_t af[2][2][4], bf[2][WN_TILES][2];
                auto load_ks = [&](int ks, uint32_t (&a)[2][4], uint32_t (&b)[WN_TILES][2]) __attribute__((always_inline)) {
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + dense_swz128(a_r0 + mi * 16, ks * 2 + a_c0));
                    #pragma unroll
                    for (int nb2 = 0; nb2 < WN_TILES / 2; ++nb2) dense_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + dense_swz128(b_r0 + nb2 * 16, ks * 2 + b_c0));
                };
                load_ks(0, af[0], bf[0]);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int slot = ks & 1;
                    if (ks + 1 < 4) load_ks(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi)
                        #pragma unroll
                        for (int ni = 0; ni < WN_TILES; ++ni)
                            mma_s8_m16n8k32(c_blk[mi][ni], af[slot][mi][0], af[slot][mi][1], af[slot][mi][2], af[slot][mi][3], bf[slot][ni][0], bf[slot][ni][1], c_blk[mi][ni]);
                }
            }
        } else {
        #pragma unroll
        for (int qk = 0; qk < 4; ++qk) {
            const int st_idx = g * 4 + qk;
            const int cur = st_idx & (STAGES - 1);
            const int8_t* sB;
            if constexpr (Bits == 4) {
                asm volatile("cp.async.wait_group 1;\n" ::);
                __syncthreads();
                const int pre = st_idx + 3;
                if (pre < n_stages) { issue_A(pre & 3, pre * BK); issue_B4_raw(pre & 3, pre); }
                asm volatile("cp.async.commit_group;\n" ::);
                sB = sB_all + (st_idx & 1) * BN * BK;
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
                __syncthreads();
                if (st_idx + 1 < n_stages) { issue_A(cur ^ 1, (st_idx + 1) * BK); asm volatile("cp.async.commit_group;\n" ::); }
                sB = sB_all + cur * BN * BK;
            }

            const int8_t* sA = sA_all + cur * BM * BK;
            if constexpr (Bits == 4) {
                // Single-buffered a/b keeps 512-thread kernel at ~110 regs (0 spills, Wave 3A winner!).
                uint32_t a[2][4], b[WN_TILES][2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + dense_swz64(a_r0 + mi * 16, a_c0));
                #pragma unroll
                for (int nb2 = 0; nb2 < WN_TILES / 2; ++nb2) dense_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, b_c0));
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni)
                        mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + dense_swz64(a_r0 + mi * 16, 2 + a_c0));
                #pragma unroll
                for (int nb2 = 0; nb2 < WN_TILES / 2; ++nb2) dense_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, 2 + b_c0));
                const int nxt_idx = st_idx + 1;
                if (nxt_idx < n_stages) unpack_B4_to(nxt_idx & 3, (st_idx & 1) ^ 1);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni)
                        mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);
            } else {
                uint32_t a0[2][4], b0[WN_TILES][2], a1[2][4], b1[WN_TILES][2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], sA + dense_swz64(a_r0 + mi * 16, a_c0));
                #pragma unroll
                for (int nb2 = 0; nb2 < WN_TILES / 2; ++nb2) dense_ldsm4(b0[nb2*2][0], b0[nb2*2][1], b0[nb2*2+1][0], b0[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, b_c0));
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], sA + dense_swz64(a_r0 + mi * 16, 2 + a_c0));
                #pragma unroll
                for (int nb2 = 0; nb2 < WN_TILES / 2; ++nb2) dense_ldsm4(b1[nb2*2][0], b1[nb2*2][1], b1[nb2*2+1][0], b1[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, 2 + b_c0));
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni)
                        mma_s8_m16n8k32(c_blk[mi][ni], a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[ni][0], b0[ni][1], c_blk[mi][ni]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni)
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
    // Wide coalesced 16-byte BF16 / F32 stores via quad_transpose!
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
        const int gm0 = m0 + wm * 32 + mi * 16 + grp;
        const int gm1 = gm0 + 8;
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
                    if (gm0 < M) *reinterpret_cast<uint4*>(&y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn]) = make_uint4(w0[0], w0[1], w0[2], w0[3]);
                    if (gm1 < M) *reinterpret_cast<uint4*>(&y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn]) = make_uint4(w1[0], w1[1], w1[2], w1[3]);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int c = gn + k * 2;
                        if (gm0 < M && c + 1 < N) *reinterpret_cast<uint32_t*>(&y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + c]) = w0[k];
                        else if (gm0 < M && c < N) *reinterpret_cast<uint16_t*>(&y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + c]) = static_cast<uint16_t>(w0[k] & 0xFFFFu);
                        if (gm1 < M && c + 1 < N) *reinterpret_cast<uint32_t*>(&y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + c]) = w1[k];
                        else if (gm1 < M && c < N) *reinterpret_cast<uint16_t*>(&y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + c]) = static_cast<uint16_t>(w1[k] & 0xFFFFu);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < WN_TILES; j += 2) {
                const bool odd = (tig & 1) != 0;
                const float2 a0 = make_float2(acc[mi][j][0], acc[mi][j][1]);
                const float2 a1 = make_float2(acc[mi][j + 1][0], acc[mi][j + 1][1]);
                const float2 s0 = odd ? a0 : a1;
                const float2 g0 = make_float2(__shfl_xor_sync(0xFFFFFFFFu, s0.x, 1), __shfl_xor_sync(0xFFFFFFFFu, s0.y, 1));
                const float4 o0 = odd ? make_float4(g0.x, g0.y, a1.x, a1.y) : make_float4(a0.x, a0.y, g0.x, g0.y);

                const float2 b0 = make_float2(acc[mi][j][2], acc[mi][j][3]);
                const float2 b1 = make_float2(acc[mi][j + 1][2], acc[mi][j + 1][3]);
                const float2 s1 = odd ? b0 : b1;
                const float2 g1 = make_float2(__shfl_xor_sync(0xFFFFFFFFu, s1.x, 1), __shfl_xor_sync(0xFFFFFFFFu, s1.y, 1));
                const float4 o1 = odd ? make_float4(g1.x, g1.y, b1.x, b1.y) : make_float4(b0.x, b0.y, g1.x, g1.y);

                const int gn = n0 + wn * (WN_TILES * 8) + (j + (odd ? 1 : 0)) * 8 + 4 * (tig >> 1);
                if (gn + 3 < N) {
                    if (gm0 < M) *reinterpret_cast<float4*>(&y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn]) = o0;
                    if (gm1 < M) *reinterpret_cast<float4*>(&y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn]) = o1;
                } else {
                    const float p0[4] = { o0.x, o0.y, o0.z, o0.w };
                    const float p1[4] = { o1.x, o1.y, o1.z, o1.w };
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (gm0 < M && gn + k < N) y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn + k] = convert_out_rn<OutT>(p0[k]);
                        if (gm1 < M && gn + k < N) y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn + k] = convert_out_rn<OutT>(p1[k]);
                    }
                }
            }
        }
    }
#endif
}

// ----------------------------------------------------------------------------
// 5. High-occupancy SM80+/Blackwell 128x64x64 (2 CTAs/SM, 16 warps/SM, 0 spills!)
//    for small-N (`N <= 512`) and small-K (`K == 256`) dense projections.
// ----------------------------------------------------------------------------
// Launch: grid = ((N + 63) / 64, (M + 127) / 128, 1), block = (256, 1, 1), shared = 36864.
template <typename OutT>
__device__ __forceinline__ void hint_dense_gemm_tc64_w8_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const float* __restrict__ w_scales,
    OutT* __restrict__ y,
    int M, int N, int K
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_scales; (void)y; (void)M; (void)N; (void)K;
#else
    constexpr int BM = 128, BN = 64, BK = 64, STAGES = 3;
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    __shared__ float sXs_buf[2][BM];
    __shared__ float sWs_buf[2][BN];
    int8_t* sA_all = reinterpret_cast<int8_t*>(dyn_smem);
    int8_t* sB_all = sA_all + STAGES * BM * BK;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int wm = warp_id >> 1;  // 0..3 -> 32 rows (2x16)
    const int wn = warp_id & 1;   // 0..1 -> 32 cols (4x8)
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n_tiles = static_cast<int>(gridDim.x);
    const int m_tiles = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * n_tiles + static_cast<int>(blockIdx.x);
    constexpr int GM = 8;
    const int g_first = (lin / (GM * n_tiles)) * GM;
    const int g_sz = (m_tiles - g_first < GM) ? (m_tiles - g_first) : GM;
    const int in_g = lin - g_first * n_tiles;
    const int m0 = (g_first + in_g % g_sz) * BM;
    const int n0 = (in_g / g_sz) * BN;
    const int nb = K >> 8;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto issue_AB = [&](int st, int k_off) {
        int8_t* sA = sA_all + st * BM * BK;
        int8_t* sB = sB_all + st * BN * BK;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int c16 = id & 3;
            const int gm = m0 + row;
            const bool ok = gm < M;
            dense_cp16_z(sA + dense_swz64(row, c16), x_q + (ok ? static_cast<size_t>(gm) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
        }
        {
            const int row = tid >> 2;
            const int c16 = tid & 3;
            const int gn = n0 + row;
            const bool ok = gn < N;
            dense_cp16_z(sB + dense_swz64(row, c16), w_codes + (ok ? static_cast<size_t>(gn) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
        }
    };

    const int n_stages = nb * 4;
    issue_AB(0, 0); asm volatile("cp.async.commit_group;\n" ::);
    if (n_stages > 1) issue_AB(1, BK);
    asm volatile("cp.async.commit_group;\n" ::);

    const int a_r0 = wm * 32 + static_cast<int>(lane & 15u);
    const int a_c0 = static_cast<int>(lane >> 4);
    const int b_r0 = wn * 32 + static_cast<int>(lane & 7u) + (static_cast<int>(lane >> 4) << 3);
    const int b_c0 = static_cast<int>((lane >> 3) & 1u);

    for (int g = 0; g < nb; ++g) {
        int32_t c_blk[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                c_blk[mi][ni][0] = c_blk[mi][ni][1] = c_blk[mi][ni][2] = c_blk[mi][ni][3] = 0;

        float* sXs_g = &sXs_buf[g & 1][0];
        float* sWs_g = &sWs_buf[g & 1][0];
        if (tid < BM) { const int gm = m0 + tid; sXs_g[tid] = (gm < M) ? x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(gm)] : 0.0f; }
        else if (tid < BM + BN) { const int gn = n0 + (tid - BM); sWs_g[tid - BM] = (gn < N) ? w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(gn)] : 0.0f; }

        #pragma unroll
        for (int qk = 0; qk < 4; ++qk) {
            const int st_idx = g * 4 + qk;
            const int cur = st_idx % 3;
            asm volatile("cp.async.wait_group 1;\n" ::);
            __syncthreads();
            const int pre = st_idx + 2;
            if (pre < n_stages) issue_AB(pre % 3, pre * BK);
            asm volatile("cp.async.commit_group;\n" ::);

            const int8_t* sA = sA_all + cur * BM * BK;
            const int8_t* sB = sB_all + cur * BN * BK;
            uint32_t a0[2][4], b0[4][2], a1[2][4], b1[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], sA + dense_swz64(a_r0 + mi * 16, a_c0));
            #pragma unroll
            for (int nb2 = 0; nb2 < 2; ++nb2) dense_ldsm4(b0[nb2*2][0], b0[nb2*2][1], b0[nb2*2+1][0], b0[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, b_c0));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], sA + dense_swz64(a_r0 + mi * 16, 2 + a_c0));
            #pragma unroll
            for (int nb2 = 0; nb2 < 2; ++nb2) dense_ldsm4(b1[nb2*2][0], b1[nb2*2][1], b1[nb2*2+1][0], b1[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, 2 + b_c0));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(c_blk[mi][ni], a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[ni][0], b0[ni][1], c_blk[mi][ni]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(c_blk[mi][ni], a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[ni][0], b1[ni][1], c_blk[mi][ni]);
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
        const int gm0 = m0 + wm * 32 + mi * 16 + grp;
        const int gm1 = gm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn0 = n0 + wn * 32 + ni * 8 + 2 * tig;
            if constexpr (sizeof(OutT) == 2) {
                if (gm0 < M && gn0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn0]) = __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                else if (gm0 < M && gn0 < N) y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][0]);
                if (gm1 < M && gn0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn0]) = __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
                else if (gm1 < M && gn0 < N) y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][2]);
            } else {
                const int gn1 = gn0 + 1;
                if (gm0 < M && gn0 < N) y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][0]);
                if (gm0 < M && gn1 < N) y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn1] = convert_out_rn<OutT>(acc[mi][ni][1]);
                if (gm1 < M && gn0 < N) y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][2]);
                if (gm1 < M && gn1 < N) y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn1] = convert_out_rn<OutT>(acc[mi][ni][3]);
            }
        }
    }
#endif
}

// ----------------------------------------------------------------------------
// 5b. High-occupancy SM80+/Blackwell 128x64x64 W4 (2 CTAs/SM, 16 warps/SM, 0 spills!)
//     for HINT4 prefill GEMMs (`hc_down`, `k_proj`, `v_proj`, `shared_gate/up`, `idx_qk`, etc.).
// ----------------------------------------------------------------------------
// Launch: grid = ((N + 63) / 64, (M + 127) / 128, 1), block = (256, 1, 1), shared = 45056.
template <typename OutT>
__device__ __forceinline__ void hint_dense_gemm_tc64_w4_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    OutT* __restrict__ y,
    int M, int N, int K
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_mscales; (void)w_scales; (void)y; (void)M; (void)N; (void)K;
#else
    constexpr int BM = 128, BN = 64, BK = 64, STAGES = 3;
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    __shared__ float sXs_buf[2][BM];
    __shared__ float sWs_buf[2][BN];
    int8_t* sA_all  = reinterpret_cast<int8_t*>(dyn_smem);           // 3 * 8K = 24K
    uint8_t* sWc_all = reinterpret_cast<uint8_t*>(sA_all + STAGES * BM * BK); // 3 * 2K = 6K
    uint8_t* sWm_all = sWc_all + STAGES * BN * 32;                   // 3 * 256B = 768B
    int8_t* sB_all  = reinterpret_cast<int8_t*>(sWm_all + 1024);     // 2 * 4K = 8K (aligned)
    uint4* sLut4_v4 = reinterpret_cast<uint4*>(sB_all + 2 * BN * BK); // 4K -> total ~43.8 KiB (< 45056)

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int wm = warp_id >> 1;  // 0..3 -> 32 rows (2x16)
    const int wn = warp_id & 1;   // 0..1 -> 32 cols (4x8)
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);

    sLut4_v4[tid] = kHint4Lut[tid];
    __syncthreads();

    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int nb = K >> 8;
    const size_t w_c_stride = static_cast<size_t>(nb) * 128u;
    const size_t w_m_stride = static_cast<size_t>(nb) * 16u;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto issue_AB4 = [&](int st, int st_idx) {
        const int g = st_idx >> 2;
        const int qk = st_idx & 3;
        const int k_off = st_idx * BK;
        int8_t* sA = sA_all + st * BM * BK;
        uint8_t* sWc = sWc_all + st * BN * 32;
        uint8_t* sWm = sWm_all + st * BN * 4;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int c16 = id & 3;
            const int gm = m0 + row;
            const bool ok = gm < M;
            dense_cp16_z(sA + dense_swz64(row, c16), x_q + (ok ? static_cast<size_t>(gm) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
        }
        if (tid < 128) {
            const int row = tid >> 1;
            const int h16 = tid & 1;
            const int gn = n0 + row;
            const bool ok = gn < N;
            const uint8_t* src = w_codes + (ok ? static_cast<size_t>(gn) * w_c_stride : 0u) + static_cast<size_t>(g) * 128u + qk * 32 + h16 * 16;
            dense_cp16_z(sWc + row * 32 + h16 * 16, src, ok);
        } else if (tid < 128 + BN) {
            const int gn = n0 + (tid - 128);
            const bool ok = gn < N;
            const uint8_t* src = w_mscales + (ok ? static_cast<size_t>(gn) * w_m_stride : 0u) + static_cast<size_t>(g) * 16u + qk * 4;
            dense_cp4_z(sWm + (tid - 128) * 4, src, ok);
        }
    };
    auto unpack_B4_to = [&](int st_src, int sb_slot) {
        const uint8_t* sWc = sWc_all + st_src * BN * 32;
        const uint8_t* sWm = sWm_all + st_src * BN * 4;
        int8_t* sB = sB_all + sb_slot * BN * BK;
        const int row = tid >> 2;
        const int c16 = tid & 3;
        const uint32_t sel = static_cast<uint32_t>(sWm[row * 4 + c16]);
        const uint2 pk = *reinterpret_cast<const uint2*>(sWc + row * 32 + c16 * 8);
        const uint4 tbl = sLut4_v4[sel];
        *reinterpret_cast<int4*>(sB + dense_swz64(row, c16)) =
            make_int4(dec4_prmt_asm(tbl, pk.x & 0xFFFFu), dec4_prmt_asm(tbl, pk.x >> 16),
                      dec4_prmt_asm(tbl, pk.y & 0xFFFFu), dec4_prmt_asm(tbl, pk.y >> 16));
    };

    const int n_stages = nb * 4;
    issue_AB4(0, 0); asm volatile("cp.async.commit_group;\n" ::);
    if (n_stages > 1) issue_AB4(1, 1);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 1;\n" ::);
    __syncthreads();
    unpack_B4_to(0, 0);

    const int a_r0 = wm * 32 + static_cast<int>(lane & 15u);
    const int a_c0 = static_cast<int>(lane >> 4);
    const int b_r0 = wn * 32 + static_cast<int>(lane & 7u) + (static_cast<int>(lane >> 4) << 3);
    const int b_c0 = static_cast<int>((lane >> 3) & 1u);

    for (int g = 0; g < nb; ++g) {
        int32_t c_blk[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                c_blk[mi][ni][0] = c_blk[mi][ni][1] = c_blk[mi][ni][2] = c_blk[mi][ni][3] = 0;

        float* sXs_g = &sXs_buf[g & 1][0];
        float* sWs_g = &sWs_buf[g & 1][0];
        if (tid < BM) { const int gm = m0 + tid; sXs_g[tid] = (gm < M) ? x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(gm)] : 0.0f; }
        else if (tid < BM + BN) { const int gn = n0 + (tid - BM); sWs_g[tid - BM] = (gn < N) ? w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(gn)] : 0.0f; }

        #pragma unroll
        for (int qk = 0; qk < 4; ++qk) {
            const int st_idx = g * 4 + qk;
            const int cur = st_idx % 3;
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            const int pre = st_idx + 2;
            if (pre < n_stages) issue_AB4(pre % 3, pre);
            asm volatile("cp.async.commit_group;\n" ::);

            const int8_t* sA = sA_all + cur * BM * BK;
            const int8_t* sB = sB_all + (st_idx & 1) * BN * BK;
            uint32_t a0[2][4], b0[4][2], a1[2][4], b1[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], sA + dense_swz64(a_r0 + mi * 16, a_c0));
            #pragma unroll
            for (int nb2 = 0; nb2 < 2; ++nb2) dense_ldsm4(b0[nb2*2][0], b0[nb2*2][1], b0[nb2*2+1][0], b0[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, b_c0));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], sA + dense_swz64(a_r0 + mi * 16, 2 + a_c0));
            #pragma unroll
            for (int nb2 = 0; nb2 < 2; ++nb2) dense_ldsm4(b1[nb2*2][0], b1[nb2*2][1], b1[nb2*2+1][0], b1[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, 2 + b_c0));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(c_blk[mi][ni], a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[ni][0], b0[ni][1], c_blk[mi][ni]);
            const int nxt_idx = st_idx + 1;
            if (nxt_idx < n_stages) unpack_B4_to(nxt_idx % 3, (st_idx & 1) ^ 1);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(c_blk[mi][ni], a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[ni][0], b1[ni][1], c_blk[mi][ni]);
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
        const int gm0 = m0 + wm * 32 + mi * 16 + grp;
        const int gm1 = gm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn0 = n0 + wn * 32 + ni * 8 + 2 * tig;
            if constexpr (sizeof(OutT) == 2) {
                if (gm0 < M && gn0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn0]) = __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                else if (gm0 < M && gn0 < N) y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][0]);
                if (gm1 < M && gn0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn0]) = __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
                else if (gm1 < M && gn0 < N) y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][2]);
            } else {
                const int gn1 = gn0 + 1;
                if (gm0 < M && gn0 < N) y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][0]);
                if (gm0 < M && gn1 < N) y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn1] = convert_out_rn<OutT>(acc[mi][ni][1]);
                if (gm1 < M && gn0 < N) y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][2]);
                if (gm1 < M && gn1 < N) y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn1] = convert_out_rn<OutT>(acc[mi][ni][3]);
            }
        }
    }
#endif
}

// ----------------------------------------------------------------------------
// 6. Fused HC Up (K=256, N=4*2048) + Stream Mix (R_bf16) + H256 FWHT Quant!
//    Eliminates 47 GB of `up_bf16` DRAM writes+reads across 81 calls (-26+ ms!).
//    Grid: (8, (M + 31) / 32, 1), Block: (256, 1, 1), dyn_smem: 40960 (W8/5/6), 45056 (W4).
// ----------------------------------------------------------------------------
__device__ __forceinline__ float dense_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint4 dense_pack_bf16x8(const float v[8]) {
    uint4 u;
    u.x = static_cast<uint32_t>(f32_to_bf16_bits_rne(v[0])) | (static_cast<uint32_t>(f32_to_bf16_bits_rne(v[1])) << 16);
    u.y = static_cast<uint32_t>(f32_to_bf16_bits_rne(v[2])) | (static_cast<uint32_t>(f32_to_bf16_bits_rne(v[3])) << 16);
    u.z = static_cast<uint32_t>(f32_to_bf16_bits_rne(v[4])) | (static_cast<uint32_t>(f32_to_bf16_bits_rne(v[5])) << 16);
    u.w = static_cast<uint32_t>(f32_to_bf16_bits_rne(v[6])) | (static_cast<uint32_t>(f32_to_bf16_bits_rne(v[7])) << 16);
    return u;
}

template <int Bits>
__device__ __forceinline__ void hint_hc_up_mix_fwht_rbf16_impl(
    const int8_t* __restrict__ down_q,
    const float* __restrict__ down_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const uint16_t* __restrict__ R_bf16,
    const float* __restrict__ inv_rms,
    const uint16_t* __restrict__ nw,
    float* __restrict__ mixed_f32,
    uint16_t* __restrict__ mixed_bf16,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_s_bm,
    float* __restrict__ x_s_rm,
    int M, float inv_hc, int delta_one
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)down_q; (void)down_s; (void)w_codes; (void)w_mscales; (void)w_scales;
    (void)R_bf16; (void)inv_rms; (void)nw; (void)mixed_f32; (void)mixed_bf16;
    (void)x_q; (void)x_s_bm; (void)x_s_rm; (void)M; (void)inv_hc; (void)delta_one;
#else
    using P = HintV2Params<Bits>;
    constexpr int BM = 32, BN = 256, BK = 64;
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    int8_t*   sA_all = reinterpret_cast<int8_t*>(dyn_smem);       // 8192 B
    int8_t*   sB     = sA_all + 4 * BM * BK;                      // 16384 B
    uint16_t* sR     = reinterpret_cast<uint16_t*>(sB + BN * BK); // 16384 B
    uint4*    sLut4  = reinterpret_cast<uint4*>(sR + BM * BN);    // 4096 B (W4 only)
    __shared__ float sXs[BM];
    __shared__ float sWs[BN];
    __shared__ float sInvRms[4][BM];
    __shared__ float sNw[BN];

    const int blk = static_cast<int>(blockIdx.x);
    const int m0  = static_cast<int>(blockIdx.y) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int d_blk = blk * 256;
    const float d1 = delta_one ? 1.0f : 0.0f;

    if constexpr (Bits == 4) sLut4[tid] = kHint4Lut[tid];

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * 256;
        const int row = id >> 4;
        const int c16_full = id & 15;
        const int gm = m0 + row;
        const bool ok = gm < M;
        dense_cp16_z(sA_all + (c16_full >> 2) * BM * BK + dense_swz64(row, c16_full & 3),
                     down_q + (ok ? static_cast<size_t>(gm) * 256u : 0u) + (c16_full << 4), ok);
    }
    if (tid < BM) {
        const int gm = m0 + tid;
        sXs[tid] = (gm < M) ? down_s[gm] : 0.0f;
    } else if (tid < BM + 4 * BM) {
        const int idx = tid - BM;
        const int lm = idx >> 2;
        const int ls = idx & 3;
        const int gm = m0 + lm;
        sInvRms[ls][lm] = (gm < M) ? inv_rms[static_cast<size_t>(gm) * 4u + ls] : 0.0f;
    }
    asm volatile("cp.async.commit_group;\n" ::);

    auto issue_R = [&](int s) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 256;
            const int lm = id >> 5;
            const int c8 = id & 31;
            const int gm = m0 + lm;
            const bool ok = gm < M;
            dense_cp16_z(sR + lm * 256 + c8 * 8,
                         R_bf16 + (ok ? ((static_cast<size_t>(gm) * 4u + s) * 2048u + d_blk) : 0u) + c8 * 8, ok);
        }
    };

    float mix_acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            mix_acc[mi][ni][0] = mix_acc[mi][ni][1] = mix_acc[mi][ni][2] = mix_acc[mi][ni][3] = 0.0f;

    const int a_r0 = static_cast<int>(lane & 15u);
    const int a_c0 = static_cast<int>(lane >> 4);
    const int b_r0 = warp_id * 32 + static_cast<int>(lane & 7u) + (static_cast<int>(lane >> 4) << 3);
    const int b_c0 = static_cast<int>((lane >> 3) & 1u);

    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    for (int s = 0; s < 4; ++s) {
        const int n0 = s * 2048 + d_blk;
        sWs[tid] = w_scales[n0 + tid];
        sNw[tid] = bf16_bits_to_f32(nw[n0 + tid]) + d1;
        if constexpr (Bits != 8) {
            issue_R(s);
            asm volatile("cp.async.commit_group;\n" ::);
        }

        int32_t c_blk[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                c_blk[mi][ni][0] = c_blk[mi][ni][1] = c_blk[mi][ni][2] = c_blk[mi][ni][3] = 0;

        #pragma unroll
        for (int qk = 0; qk < 4; ++qk) {
            if constexpr (Bits == 8) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int id = tid + i * 256;
                    const int row = id >> 2;
                    const int c16 = id & 3;
                    dense_cp16_z(sB + dense_swz64(row, c16),
                                 w_codes + static_cast<size_t>(n0 + row) * 256u + qk * 64 + (c16 << 4), true);
                }
                asm volatile("cp.async.commit_group;\n" ::);
                if (qk == 3) {
                    issue_R(s);
                    asm volatile("cp.async.commit_group;\n" ::);
                    asm volatile("cp.async.wait_group 1;\n" ::);
                } else {
                    asm volatile("cp.async.wait_group 0;\n" ::);
                }
                __syncthreads();
            } else if constexpr (Bits == 4) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int id = tid + i * 256;
                    const int row = id >> 2;
                    const int c16 = id & 3;
                    const uint32_t ms4 = __ldg(reinterpret_cast<const uint32_t*>(w_mscales + static_cast<size_t>(n0 + row) * 16u + qk * 4));
                    const uint32_t sel = (ms4 >> (c16 * 8)) & 0xFFu;
                    const uint2 pk = __ldg(reinterpret_cast<const uint2*>(w_codes + static_cast<size_t>(n0 + row) * 128u + qk * 32 + c16 * 8));
                    const uint4 tbl = sLut4[sel];
                    *reinterpret_cast<int4*>(sB + dense_swz64(row, c16)) =
                        make_int4(dec4_prmt_asm(tbl, pk.x & 0xFFFFu), dec4_prmt_asm(tbl, pk.x >> 16),
                                  dec4_prmt_asm(tbl, pk.y & 0xFFFFu), dec4_prmt_asm(tbl, pk.y >> 16));
                }
                __syncthreads();
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int id = tid + i * 256;
                    const int row = id >> 2;
                    const int c16 = id & 3;
                    const uint32_t g16 = static_cast<uint32_t>(qk * 4 + c16);
                    const uint8_t* cb = w_codes + static_cast<size_t>(n0 + row) * P::code_bytes_per_block;
                    const uint8_t* mb = w_mscales + static_cast<size_t>(n0 + row) * P::mscales_bytes_per_block;
                    int32_t w0, w1, w2, w3;
                    unpack_group8_i32x2<Bits>(cb, mb, g16 * 2u + 0u, w0, w1);
                    unpack_group8_i32x2<Bits>(cb, mb, g16 * 2u + 1u, w2, w3);
                    *reinterpret_cast<int4*>(sB + dense_swz64(row, c16)) = make_int4(w0, w1, w2, w3);
                }
                __syncthreads();
            }

            const int8_t* sA = sA_all + qk * BM * BK;
            uint32_t a[2][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + dense_swz64(a_r0 + mi * 16, a_c0));
            #pragma unroll
            for (int nb2 = 0; nb2 < 2; ++nb2) dense_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, b_c0));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + dense_swz64(a_r0 + mi * 16, 2 + a_c0));
            #pragma unroll
            for (int nb2 = 0; nb2 < 2; ++nb2) dense_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, 2 + b_c0));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);
            __syncthreads();
        }
        if constexpr (Bits != 8) {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int lm0 = mi * 16 + grp;
            const int lm1 = lm0 + 8;
            const float xs0 = sXs[lm0], xs1 = sXs[lm1];
            const float ir0 = sInvRms[s][lm0] * inv_hc;
            const float ir1 = sInvRms[s][lm1] * inv_hc;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int ld0 = warp_id * 32 + ni * 8 + 2 * tig;
                const int ld1 = ld0 + 1;
                const float ws0 = sWs[ld0], ws1 = sWs[ld1];
                const float nw0 = sNw[ld0], nw1 = sNw[ld1];
                {
                    const uint32_t rv = *reinterpret_cast<const uint32_t*>(sR + lm0 * 256 + ld0);
                    const float r0 = bf16_bits_to_f32(static_cast<uint16_t>(rv & 0xFFFFu));
                    const float r1 = bf16_bits_to_f32(static_cast<uint16_t>(rv >> 16));
                    const float u0 = static_cast<float>(c_blk[mi][ni][0]) * ieee_mul_rn(xs0, ws0);
                    const float u1 = static_cast<float>(c_blk[mi][ni][1]) * ieee_mul_rn(xs0, ws1);
                    mix_acc[mi][ni][0] = fmaf(dense_sigmoid_f32(u0) * (r0 * nw0), ir0, mix_acc[mi][ni][0]);
                    mix_acc[mi][ni][1] = fmaf(dense_sigmoid_f32(u1) * (r1 * nw1), ir0, mix_acc[mi][ni][1]);
                }
                {
                    const uint32_t rv = *reinterpret_cast<const uint32_t*>(sR + lm1 * 256 + ld0);
                    const float r0 = bf16_bits_to_f32(static_cast<uint16_t>(rv & 0xFFFFu));
                    const float r1 = bf16_bits_to_f32(static_cast<uint16_t>(rv >> 16));
                    const float u0 = static_cast<float>(c_blk[mi][ni][2]) * ieee_mul_rn(xs1, ws0);
                    const float u1 = static_cast<float>(c_blk[mi][ni][3]) * ieee_mul_rn(xs1, ws1);
                    mix_acc[mi][ni][2] = fmaf(dense_sigmoid_f32(u0) * (r0 * nw0), ir1, mix_acc[mi][ni][2]);
                    mix_acc[mi][ni][3] = fmaf(dense_sigmoid_f32(u1) * (r1 * nw1), ir1, mix_acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    float* sMix = reinterpret_cast<float*>(dyn_smem);
    constexpr int MIX_STRIDE = 264;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int lm0 = mi * 16 + grp;
        const int lm1 = lm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int ld0 = warp_id * 32 + ni * 8 + 2 * tig;
            sMix[lm0 * MIX_STRIDE + ld0]     = mix_acc[mi][ni][0];
            sMix[lm0 * MIX_STRIDE + ld0 + 1] = mix_acc[mi][ni][1];
            sMix[lm1 * MIX_STRIDE + ld0]     = mix_acc[mi][ni][2];
            sMix[lm1 * MIX_STRIDE + ld0 + 1] = mix_acc[mi][ni][3];
        }
    }
    __syncthreads();

    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    #pragma unroll
    for (int r4 = 0; r4 < 4; ++r4) {
        const int lm = warp_id * 4 + r4;
        const int gm = m0 + lm;
        if (gm >= M) continue;
        float v[8];
        const float* src = sMix + lm * MIX_STRIDE + lane * 8u;
        const float4 a = *reinterpret_cast<const float4*>(src);
        const float4 b = *reinterpret_cast<const float4*>(src + 4);
        v[0]=a.x; v[1]=a.y; v[2]=a.z; v[3]=a.w; v[4]=b.x; v[5]=b.y; v[6]=b.z; v[7]=b.w;

        const size_t m_off = static_cast<size_t>(gm) * 2048u + d_blk + lane * 8u;
        if (mixed_f32 != nullptr) {
            *reinterpret_cast<float4*>(mixed_f32 + m_off)      = a;
            *reinterpret_cast<float4*>(mixed_f32 + m_off + 4u) = b;
        }
        if (mixed_bf16 != nullptr) {
            *reinterpret_cast<uint4*>(mixed_bf16 + m_off) = dense_pack_bf16x8(v);
        }
        if (x_q != nullptr) {
            float* s_bm_ptr = (x_s_bm != nullptr) ? (x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(M) + gm) : nullptr;
            float* s_rm_ptr = (x_s_rm != nullptr) ? (x_s_rm + static_cast<size_t>(gm) * 8u + blk) : nullptr;
            fwht256_quant_warp_store(v, blk_k0, lane, x_q + m_off, s_bm_ptr, s_rm_ptr);
        }
    }
#endif
}

// ----------------------------------------------------------------------------
// 5c. High-occupancy 2-CTA/SM 64x128x64 Dense TC GEMM (`Bits in {4, 8}`).
//     Same BN=128 activation reuse as tc128, but 2 independent CTAs/SM (16 warps/SM)!
//     Launch: grid = ((N + 127) / 128, (M + 63) / 64, 1), block = (256, 1, 1)
//     Shared: W8 = 36864, W4 = 46592.
// ----------------------------------------------------------------------------
template <int Bits, typename OutT>
__device__ __forceinline__ void hint_dense_gemm_tc64m_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    OutT* __restrict__ y,
    int M, int N, int K
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_mscales; (void)w_scales; (void)y; (void)M; (void)N; (void)K;
#else
    constexpr int BM = 64, BN = 128, BK = 64, STAGES = 3;
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    __shared__ float sXs_buf[2][BM];
    __shared__ float sWs_buf[2][BN];

    int8_t*  sA_all   = reinterpret_cast<int8_t*>(dyn_smem);
    uint8_t* sWc_all  = nullptr;
    uint8_t* sWm_all  = nullptr;
    int8_t*  sB_all   = nullptr;
    uint4*   sLut4_v4 = nullptr;
    if constexpr (Bits == 8) {
        sB_all = sA_all + STAGES * BM * BK;
    } else {
        sWc_all  = reinterpret_cast<uint8_t*>(sA_all + STAGES * BM * BK);
        sWm_all  = sWc_all + STAGES * BN * 32;
        sB_all   = reinterpret_cast<int8_t*>(sWm_all + STAGES * BN * 4);
        sLut4_v4 = reinterpret_cast<uint4*>(sB_all + 2 * BN * BK);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int wm = warp_id >> 2;  // 0..1 -> 32 rows (2x16)
    const int wn = warp_id & 3;   // 0..3 -> 32 cols (4x8)
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);

    if constexpr (Bits == 4) {
        sLut4_v4[tid] = kHint4Lut[tid];
        __syncthreads();
    }

    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int nb = K >> 8;
    const size_t w_c_stride = static_cast<size_t>(nb) * 128u;
    const size_t w_m_stride = static_cast<size_t>(nb) * 16u;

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
        const int gm = m0 + row;
        const bool ok = gm < M;
        dense_cp16_z(sA + dense_swz64(row, c16),
                     x_q + (ok ? static_cast<size_t>(gm) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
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
            dense_cp16_z(sB + dense_swz64(row, c16),
                         w_codes + (ok ? static_cast<size_t>(gn) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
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
            const uint8_t* src = w_codes + (ok ? static_cast<size_t>(gn) * w_c_stride : 0u)
                                 + static_cast<size_t>(g) * 128u + qk * 32 + h16 * 16;
            dense_cp16_z(sWc + row * 32 + h16 * 16, src, ok);
        }
        if (tid < BN) {
            const int gn = n0 + tid;
            const bool ok = gn < N;
            const uint8_t* src = w_mscales + (ok ? static_cast<size_t>(gn) * w_m_stride : 0u)
                                 + static_cast<size_t>(g) * 16u + qk * 4;
            dense_cp4_z(sWm + tid * 4, src, ok);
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
            *reinterpret_cast<int4*>(sB + dense_swz64(row, c16)) =
                make_int4(dec4_prmt_asm(tbl, pk.x & 0xFFFFu), dec4_prmt_asm(tbl, pk.x >> 16),
                          dec4_prmt_asm(tbl, pk.y & 0xFFFFu), dec4_prmt_asm(tbl, pk.y >> 16));
        }
    };

    const int n_stages = nb * 4;
    if constexpr (Bits == 8) {
        issue_A(0, 0); issue_B8(0, 0); asm volatile("cp.async.commit_group;\n" ::);
        if (n_stages > 1) { issue_A(1, BK); issue_B8(1, BK); }
        asm volatile("cp.async.commit_group;\n" ::);
    } else {
        issue_A(0, 0); issue_B4_raw(0, 0); asm volatile("cp.async.commit_group;\n" ::);
        if (n_stages > 1) { issue_A(1, BK); issue_B4_raw(1, 1); }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        unpack_B4_to(0, 0);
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
            const int gm = m0 + tid;
            sXs_g[tid] = (gm < M) ? x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(gm)] : 0.0f;
        } else if (tid < BM + BN) {
            const int gn = n0 + (tid - BM);
            sWs_g[tid - BM] = (gn < N) ? w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(gn)] : 0.0f;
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
                if (pre < n_stages) { issue_A(pre_st, pre * BK); issue_B4_raw(pre_st, pre); }
                asm volatile("cp.async.commit_group;\n" ::);
                sB = sB_all + (st_idx & 1) * BN * BK;
            }

            const int8_t* sA = sA_all + cur * BM * BK;
            uint32_t a[2][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + dense_swz64(a_r0 + mi * 16, a_c0));
            #pragma unroll
            for (int nb2 = 0; nb2 < 2; ++nb2) dense_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, b_c0));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + dense_swz64(a_r0 + mi * 16, 2 + a_c0));
            #pragma unroll
            for (int nb2 = 0; nb2 < 2; ++nb2) dense_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, 2 + b_c0));

            if constexpr (Bits == 4) {
                const int nxt_idx = st_idx + 1;
                if (nxt_idx < n_stages) unpack_B4_to(nxt_st, (st_idx & 1) ^ 1);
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
        const int gm0 = m0 + wm * 32 + mi * 16 + grp;
        const int gm1 = gm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn0 = n0 + wn * 32 + ni * 8 + 2 * tig;
            if constexpr (sizeof(OutT) == 2) {
                if (gm0 < M && gn0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn0]) = __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                else if (gm0 < M && gn0 < N) y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][0]);
                if (gm1 < M && gn0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn0]) = __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
                else if (gm1 < M && gn0 < N) y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][2]);
            } else {
                const int gn1 = gn0 + 1;
                if (gm0 < M && gn0 < N) y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][0]);
                if (gm0 < M && gn1 < N) y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn1] = convert_out_rn<OutT>(acc[mi][ni][1]);
                if (gm1 < M && gn0 < N) y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn0] = convert_out_rn<OutT>(acc[mi][ni][2]);
                if (gm1 < M && gn1 < N) y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn1] = convert_out_rn<OutT>(acc[mi][ni][3]);
            }
        }
    }
#endif
}

// ----------------------------------------------------------------------------
// 6b. Fused Verify/Decode `hc_up` (K=256, N=8192) + `hc_mix` (`n_flat_bf16`) + `H256 FWHT quant`!
//     Eliminates 81 serial `hc_mix_fwht_bf16` launches + 81x `up_bf16` DRAM roundtrips per verify!
//     Launch: grid = (8, M, 1), block = (256, 1, 1).
// ----------------------------------------------------------------------------
template <int Bits>
__device__ __forceinline__ void hint_hc_up_mix_fwht_verify_impl(
    const int8_t* __restrict__ down_q,        // [M, 256] i8
    const float* __restrict__ down_s,         // [M] f32
    const uint8_t* __restrict__ w_codes,      // [8192, cb]
    const uint8_t* __restrict__ w_mscales,    // [8192, ms] or null
    const float* __restrict__ w_scales,       // [8192] f32
    const uint16_t* __restrict__ n_flat_bf16, // [M, 4, 2048] bf16
    float* __restrict__ mixed_f32,            // [M, 2048] f32 or null
    uint16_t* __restrict__ mixed_bf16,        // [M, 2048] bf16 or null
    int8_t* __restrict__ x_q,                 // [M, 2048] i8 or null
    float* __restrict__ x_s_bm,               // [8, M] f32 or null
    float* __restrict__ x_s_rm,               // [M, 8] f32 or null
    int M, float inv_hc
) {
    using P = HintV2Params<Bits>;
    const int blk = static_cast<int>(blockIdx.x); // 0..7
    const int m   = static_cast<int>(blockIdx.y); // 0..M-1
    if (blk >= 8 || m >= M) return;

    __shared__ int8_t s_dq[256];
    __shared__ float  s_mix[256];
    __shared__ uint4  sLut4_buf[Bits == 4 ? 256 : 1];

    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    s_dq[tid] = down_q[static_cast<size_t>(m) * 256u + static_cast<size_t>(tid)];
    if constexpr (Bits == 4) sLut4_buf[tid] = kHint4Lut[tid];
    __syncthreads();

    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const uint32_t sub_blk = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    const float xs = down_s[m];
    const int d_blk = blk * 256;

    if constexpr (Bits == 8 || Bits == 4) {
        const int4 xv = *reinterpret_cast<const int4*>(s_dq + sub_lane * 16u);
        #pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            const int ld = warp_id * 32 + j * 2 + static_cast<int>(sub_blk);
            float mix_val = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int n = s * 2048 + d_blk + ld;
                const uint8_t* cb = w_codes + static_cast<size_t>(n) * P::code_bytes_per_block;
                int32_t w0, w1, w2, w3;
                if constexpr (Bits == 8) {
                    const int4 wv = *reinterpret_cast<const int4*>(cb + sub_lane * 16u);
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                } else {
                    const uint8_t* mb = w_mscales + static_cast<size_t>(n) * P::mscales_bytes_per_block;
                    const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                    const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                    const uint2 pk = *reinterpret_cast<const uint2*>(cb + sub_lane * 8u);
                    const uint4 tbl = sLut4_buf[sel];
                    w0 = dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                    w1 = dec4_prmt_asm(tbl, pk.x >> 16);
                    w2 = dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                    w3 = dec4_prmt_asm(tbl, pk.y >> 16);
                }
                int32_t dot = __dp4a(xv.x, w0, 0);
                dot = __dp4a(xv.y, w1, dot);
                dot = __dp4a(xv.z, w2, dot);
                dot = __dp4a(xv.w, w3, dot);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                if (sub_lane == 0u) {
                    const float u = static_cast<float>(dot) * ieee_mul_rn(xs, w_scales[n]);
                    const float nf = bf16_bits_to_f32(n_flat_bf16[(static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * 2048u + static_cast<size_t>(d_blk + ld)]);
                    mix_val = fmaf(dense_sigmoid_f32(u) * nf, inv_hc, mix_val);
                }
            }
            if (sub_lane == 0u) s_mix[ld] = mix_val;
        }
    } else {
        const int2 xv = *reinterpret_cast<const int2*>(s_dq + lane * 8u);
        for (int j = 0; j < 32; ++j) {
            const int ld = warp_id * 32 + j;
            float mix_val = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int n = s * 2048 + d_blk + ld;
                int32_t w0, w1;
                unpack_group8_i32x2<Bits>(
                    w_codes + static_cast<size_t>(n) * P::code_bytes_per_block,
                    w_mscales + static_cast<size_t>(n) * P::mscales_bytes_per_block,
                    lane, w0, w1
                );
                int32_t dot = __dp4a(xv.x, w0, 0);
                dot = __dp4a(xv.y, w1, dot);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                if (lane == 0u) {
                    const float u = static_cast<float>(dot) * ieee_mul_rn(xs, w_scales[n]);
                    const float nf = bf16_bits_to_f32(n_flat_bf16[(static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * 2048u + static_cast<size_t>(d_blk + ld)]);
                    mix_val = fmaf(dense_sigmoid_f32(u) * nf, inv_hc, mix_val);
                }
            }
            if (lane == 0u) s_mix[ld] = mix_val;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float v[8];
        const float* src = s_mix + lane * 8u;
        const float4 a = *reinterpret_cast<const float4*>(src);
        const float4 b = *reinterpret_cast<const float4*>(src + 4);
        v[0]=a.x; v[1]=a.y; v[2]=a.z; v[3]=a.w; v[4]=b.x; v[5]=b.y; v[6]=b.z; v[7]=b.w;

        const size_t m_off = static_cast<size_t>(m) * 2048u + static_cast<size_t>(d_blk) + lane * 8u;
        if (mixed_f32 != nullptr) {
            *reinterpret_cast<float4*>(mixed_f32 + m_off)      = a;
            *reinterpret_cast<float4*>(mixed_f32 + m_off + 4u) = b;
        }
        if (mixed_bf16 != nullptr) {
            *reinterpret_cast<uint4*>(mixed_bf16 + m_off) = dense_pack_bf16x8(v);
        }
        if (x_q != nullptr) {
            float* s_bm_ptr = (x_s_bm != nullptr) ? (x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(M) + m) : nullptr;
            float* s_rm_ptr = (x_s_rm != nullptr) ? (x_s_rm + static_cast<size_t>(m) * 8u + blk) : nullptr;
            fwht256_quant_warp_store(v, static_cast<uint32_t>(blk) << 8, lane, x_q + m_off, s_bm_ptr, s_rm_ptr);
        }
    }
    pdl_trigger();
}

}  // namespace qwen4_hint

#define QWEN4_DEFINE_HC_UP_MIX_VERIFY(BITS)                                                        \
    extern "C" __global__ void hint_hc_up_mix_fwht_verify_w##BITS(                                 \
        const int8_t* __restrict__ down_q, const float* __restrict__ down_s,                       \
        const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,                \
        const float* __restrict__ w_scales, const uint16_t* __restrict__ n_flat_bf16,              \
        float* __restrict__ mixed_f32, uint16_t* __restrict__ mixed_bf16,                          \
        int8_t* __restrict__ x_q, float* __restrict__ x_s_bm, float* __restrict__ x_s_rm,          \
        int M, float inv_hc                                                                        \
    ) {                                                                                            \
        qwen4_hint::hint_hc_up_mix_fwht_verify_impl<BITS>(                                         \
            down_q, down_s, w_codes, w_mscales, w_scales, n_flat_bf16,                             \
            mixed_f32, mixed_bf16, x_q, x_s_bm, x_s_rm, M, inv_hc);                                \
    }

QWEN4_DEFINE_HC_UP_MIX_VERIFY(4)
QWEN4_DEFINE_HC_UP_MIX_VERIFY(5)
QWEN4_DEFINE_HC_UP_MIX_VERIFY(6)
QWEN4_DEFINE_HC_UP_MIX_VERIFY(8)
#undef QWEN4_DEFINE_HC_UP_MIX_VERIFY

// 4x-LUT-amortized W4 Decode/Verify GEMV (16 rows/CTA = 4 rows/warp -> 4x less sLut4 overhead!).
// Launch: grid = ((N + 15) / 16, 1, 1), block = (128, 1, 1), M in 1..8, (K/256) even.
extern "C" __global__ void hint_dense_gemv_r16_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    using P = qwen4_hint::HintV2Params<4>;
    __shared__ uint4 sLut4_buf[256];
    qwen4_hint::pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    sLut4_buf[tid]       = qwen4_hint::kHint4Lut[tid];
    sLut4_buf[tid + 128] = qwen4_hint::kHint4Lut[tid + 128];
    __syncthreads();

    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const uint32_t sub_blk = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    const int nb = K >> 8;
    const size_t w_c_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_m_stride = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const int n_base = static_cast<int>(blockIdx.x) * 16 + warp_id * 4;
    const bool active_lane = (lane < static_cast<uint32_t>(M));
    const int my_m = static_cast<int>(lane);

    #pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        const int n = n_base + ri;
        if (n >= N) break;
        const uint8_t* wc_row = w_codes + static_cast<size_t>(n) * w_c_stride;
        const uint8_t* wm_row = w_mscales + static_cast<size_t>(n) * w_m_stride;
        float my_acc = 0.0f;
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

            if (M <= 4) {
                int32_t d[4] = { 0, 0, 0, 0 };
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    if (mi < M) {
                        const int4 xv = *reinterpret_cast<const int4*>(x_q + static_cast<size_t>(mi) * static_cast<size_t>(K) + k_off);
                        int32_t dot = __dp4a(xv.x, w0, 0);
                        dot = __dp4a(xv.y, w1, dot);
                        dot = __dp4a(xv.z, w2, dot);
                        dot = __dp4a(xv.w, w3, dot);
                        d[mi] = dot;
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
                    const float ws0 = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                    const float ws1 = w_scales[static_cast<size_t>(g + 1) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                    const float xs0 = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(my_m)];
                    const float xs1 = x_s[static_cast<size_t>(g + 1) * static_cast<size_t>(M) + static_cast<size_t>(my_m)];
                    my_acc = fmaf(static_cast<float>(sel_d), qwen4_hint::ieee_mul_rn(xs0, ws0), my_acc);
                    my_acc = fmaf(static_cast<float>(d1),    qwen4_hint::ieee_mul_rn(xs1, ws1), my_acc);
                }
            } else {
                int32_t d0[4], d1b[4];
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int4 xv = *reinterpret_cast<const int4*>(x_q + static_cast<size_t>(mi) * static_cast<size_t>(K) + k_off);
                    int32_t dot = __dp4a(xv.x, w0, 0);
                    dot = __dp4a(xv.y, w1, dot);
                    dot = __dp4a(xv.z, w2, dot);
                    dot = __dp4a(xv.w, w3, dot);
                    d0[mi] = dot;
                }
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    if (4 + mi < M) {
                        const int4 xv = *reinterpret_cast<const int4*>(x_q + static_cast<size_t>(4 + mi) * static_cast<size_t>(K) + k_off);
                        int32_t dot = __dp4a(xv.x, w0, 0);
                        dot = __dp4a(xv.y, w1, dot);
                        dot = __dp4a(xv.z, w2, dot);
                        dot = __dp4a(xv.w, w3, dot);
                        d1b[mi] = dot;
                    } else {
                        d1b[mi] = 0;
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
                    const float ws0 = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                    const float ws1 = w_scales[static_cast<size_t>(g + 1) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                    const float xs0 = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(my_m)];
                    const float xs1 = x_s[static_cast<size_t>(g + 1) * static_cast<size_t>(M) + static_cast<size_t>(my_m)];
                    my_acc = fmaf(static_cast<float>(sel_d), qwen4_hint::ieee_mul_rn(xs0, ws0), my_acc);
                    my_acc = fmaf(static_cast<float>(d_hi),  qwen4_hint::ieee_mul_rn(xs1, ws1), my_acc);
                }
            }
        }
        if (active_lane) {
            y[static_cast<size_t>(my_m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = my_acc;
        }
    }
    qwen4_hint::pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(256, 2) hint_dense_gemm_tc64m_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_gemm_tc64m_impl<4, float>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 2) hint_dense_gemm_tc64m_w4_bf16(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_gemm_tc64m_impl<4, __nv_bfloat16>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 2) hint_dense_gemm_tc64m_w8_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_gemm_tc64m_impl<8, float>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 2) hint_dense_gemm_tc64m_w8_bf16(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_gemm_tc64m_impl<8, __nv_bfloat16>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}

#define QWEN4_DEFINE_HC_UP_MIX(BITS)                                                               \
    extern "C" __global__ void __launch_bounds__(256, 2) hint_hc_up_mix_fwht_rbf16_w##BITS(        \
        const int8_t* __restrict__ down_q, const float* __restrict__ down_s,                       \
        const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,                \
        const float* __restrict__ w_scales, const uint16_t* __restrict__ R_bf16,                   \
        const float* __restrict__ inv_rms, const uint16_t* __restrict__ nw,                        \
        float* __restrict__ mixed_f32, uint16_t* __restrict__ mixed_bf16,                          \
        int8_t* __restrict__ x_q, float* __restrict__ x_s_bm, float* __restrict__ x_s_rm,          \
        int M, float inv_hc, int delta_one                                                         \
    ) {                                                                                            \
        qwen4_hint::hint_hc_up_mix_fwht_rbf16_impl<BITS>(                                          \
            down_q, down_s, w_codes, w_mscales, w_scales, R_bf16, inv_rms, nw,                     \
            mixed_f32, mixed_bf16, x_q, x_s_bm, x_s_rm, M, inv_hc, delta_one);                     \
    }

QWEN4_DEFINE_HC_UP_MIX(4)
QWEN4_DEFINE_HC_UP_MIX(5)
QWEN4_DEFINE_HC_UP_MIX(6)
#undef QWEN4_DEFINE_HC_UP_MIX

// Wave 7 proven winner (`micro_w7b`): BM=64, BN=256, BK=64, STAGES=2, 512 threads (80 KiB SMEM,
// 16 warps/SM, 2x weight reuse, double-buffered sB[2] + overlapped R(s): -3.63 ms burst / ~-4.5 ms prefill, 0-ULP!).
extern "C" __global__ void __launch_bounds__(512, 1) hint_hc_up_mix_fwht_rbf16_w8(
    const int8_t* __restrict__ down_q, const float* __restrict__ down_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, const uint16_t* __restrict__ R_bf16,
    const float* __restrict__ inv_rms, const uint16_t* __restrict__ nw,
    float* __restrict__ mixed_f32, uint16_t* __restrict__ mixed_bf16,
    int8_t* __restrict__ x_q, float* __restrict__ x_s_bm, float* __restrict__ x_s_rm,
    int M, float inv_hc, int delta_one
) {
    (void)w_mscales;
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)down_q; (void)down_s; (void)w_codes; (void)w_scales; (void)R_bf16; (void)inv_rms;
    (void)nw; (void)mixed_f32; (void)mixed_bf16; (void)x_q; (void)x_s_bm; (void)x_s_rm;
    (void)M; (void)inv_hc; (void)delta_one;
#else
    using namespace qwen4_hint;
    constexpr int BM = 64, BN = 256, BK = 64;
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    int8_t*   sA_all = reinterpret_cast<int8_t*>(dyn_smem);
    int8_t*   sB_all = sA_all + 4 * BM * BK;
    uint16_t* sR     = reinterpret_cast<uint16_t*>(sB_all + 2 * BN * BK);
    __shared__ float sXs[BM];
    __shared__ float sWs[BN];
    __shared__ float sInvRms[4][BM];
    __shared__ float sNw[BN];

    const int blk = static_cast<int>(blockIdx.x);
    const int m0  = static_cast<int>(blockIdx.y) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int wm = wid >> 3, wn = wid & 7;
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int d_blk = blk * 256;
    const float d1 = delta_one ? 1.0f : 0.0f;

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * 512, row = id >> 4, c16_full = id & 15, gm = m0 + row;
        const bool ok = gm < M;
        dense_cp16_z(sA_all + (c16_full >> 2) * BM * BK + dense_swz64(row, c16_full & 3),
                     down_q + (ok ? static_cast<size_t>(gm) * 256u : 0u) + (c16_full << 4), ok);
    }
    if (tid < BM) {
        const int gm = m0 + tid;
        sXs[tid] = (gm < M) ? down_s[gm] : 0.0f;
    } else if (tid < BM + 4 * BM) {
        const int idx = tid - BM, lm = idx >> 2, ls = idx & 3, gm = m0 + lm;
        sInvRms[ls][lm] = (gm < M) ? inv_rms[static_cast<size_t>(gm) * 4u + ls] : 0.0f;
    }
    auto issue_B = [&](int buf, int s_idx, int qk) {
        int8_t* sB = sB_all + buf * BN * BK;
        const int n0 = s_idx * 2048 + d_blk;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 512, row = id >> 2, c16 = id & 3;
            dense_cp16_z(sB + dense_swz64(row, c16),
                         w_codes + static_cast<size_t>(n0 + row) * 256u + qk * 64 + (c16 << 4), true);
        }
    };
    auto issue_R = [&](int s_idx) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 512, lm = id >> 5, c8 = id & 31, gm = m0 + lm;
            const bool ok = gm < M;
            dense_cp16_z(sR + lm * 256 + c8 * 8,
                         R_bf16 + (ok ? ((static_cast<size_t>(gm) * 4u + s_idx) * 2048u + d_blk) : 0u) + c8 * 8, ok);
        }
    };

    issue_B(0, 0, 0);
    asm volatile("cp.async.commit_group;\n" ::);

    float mix_acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            mix_acc[mi][ni][0] = mix_acc[mi][ni][1] = mix_acc[mi][ni][2] = mix_acc[mi][ni][3] = 0.0f;

    const int a_r0 = wm * 32 + static_cast<int>(lane & 15u);
    const int a_c0 = static_cast<int>(lane >> 4);
    const int b_r0 = wn * 32 + static_cast<int>(lane & 7u) + (static_cast<int>(lane >> 4) << 3);
    const int b_c0 = static_cast<int>((lane >> 3) & 1u);

    for (int s = 0; s < 4; ++s) {
        const int n0 = s * 2048 + d_blk;
        if (tid < 256) {
            sWs[tid] = w_scales[n0 + tid];
            sNw[tid] = bf16_bits_to_f32(nw[n0 + tid]) + d1;
        }
        int32_t c_blk[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                c_blk[mi][ni][0] = c_blk[mi][ni][1] = c_blk[mi][ni][2] = c_blk[mi][ni][3] = 0;

        #pragma unroll
        for (int qk = 0; qk < 4; ++qk) {
            const int cur = qk & 1, nxt = cur ^ 1;
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            if (qk < 3) {
                issue_B(nxt, s, qk + 1);
                if (qk == 1) issue_R(s);
                asm volatile("cp.async.commit_group;\n" ::);
            } else if (s + 1 < 4) {
                issue_B(nxt, s + 1, 0);
                asm volatile("cp.async.commit_group;\n" ::);
            }
            const int8_t* sA = sA_all + qk * BM * BK;
            const int8_t* sB = sB_all + cur * BN * BK;
            uint32_t a[2][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + dense_swz64(a_r0 + mi * 16, a_c0));
            #pragma unroll
            for (int nb2 = 0; nb2 < 2; ++nb2) dense_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, b_c0));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + dense_swz64(a_r0 + mi * 16, 2 + a_c0));
            #pragma unroll
            for (int nb2 = 0; nb2 < 2; ++nb2) dense_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, 2 + b_c0));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int lm0 = wm * 32 + mi * 16 + grp, lm1 = lm0 + 8;
            const float xs0 = sXs[lm0], xs1 = sXs[lm1];
            const float ir0 = sInvRms[s][lm0] * inv_hc, ir1 = sInvRms[s][lm1] * inv_hc;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int ld0 = wn * 32 + ni * 8 + 2 * tig, ld1 = ld0 + 1;
                const float ws0 = sWs[ld0], ws1 = sWs[ld1], nw0 = sNw[ld0], nw1 = sNw[ld1];
                const uint32_t rv0 = *reinterpret_cast<const uint32_t*>(sR + lm0 * 256 + ld0);
                const float u0 = static_cast<float>(c_blk[mi][ni][0]) * ieee_mul_rn(xs0, ws0);
                const float u1 = static_cast<float>(c_blk[mi][ni][1]) * ieee_mul_rn(xs0, ws1);
                mix_acc[mi][ni][0] = fmaf(dense_sigmoid_f32(u0) * (bf16_bits_to_f32(static_cast<uint16_t>(rv0 & 0xFFFFu)) * nw0), ir0, mix_acc[mi][ni][0]);
                mix_acc[mi][ni][1] = fmaf(dense_sigmoid_f32(u1) * (bf16_bits_to_f32(static_cast<uint16_t>(rv0 >> 16)) * nw1), ir0, mix_acc[mi][ni][1]);
                const uint32_t rv1 = *reinterpret_cast<const uint32_t*>(sR + lm1 * 256 + ld0);
                const float u2 = static_cast<float>(c_blk[mi][ni][2]) * ieee_mul_rn(xs1, ws0);
                const float u3 = static_cast<float>(c_blk[mi][ni][3]) * ieee_mul_rn(xs1, ws1);
                mix_acc[mi][ni][2] = fmaf(dense_sigmoid_f32(u2) * (bf16_bits_to_f32(static_cast<uint16_t>(rv1 & 0xFFFFu)) * nw0), ir1, mix_acc[mi][ni][2]);
                mix_acc[mi][ni][3] = fmaf(dense_sigmoid_f32(u3) * (bf16_bits_to_f32(static_cast<uint16_t>(rv1 >> 16)) * nw1), ir1, mix_acc[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    float* sMix = reinterpret_cast<float*>(dyn_smem);
    constexpr int MIX_STRIDE = 264;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int lm0 = wm * 32 + mi * 16 + grp, lm1 = lm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int ld0 = wn * 32 + ni * 8 + 2 * tig;
            sMix[lm0 * MIX_STRIDE + ld0]     = mix_acc[mi][ni][0];
            sMix[lm0 * MIX_STRIDE + ld0 + 1] = mix_acc[mi][ni][1];
            sMix[lm1 * MIX_STRIDE + ld0]     = mix_acc[mi][ni][2];
            sMix[lm1 * MIX_STRIDE + ld0 + 1] = mix_acc[mi][ni][3];
        }
    }
    __syncthreads();

    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    #pragma unroll
    for (int r4 = 0; r4 < 4; ++r4) {
        const int lm = wid * 4 + r4;
        const int gm = m0 + lm;
        if (gm >= M) continue;
        float v[8];
        const float* src = sMix + lm * MIX_STRIDE + lane * 8u;
        const float4 a = *reinterpret_cast<const float4*>(src);
        const float4 b = *reinterpret_cast<const float4*>(src + 4);
        v[0]=a.x; v[1]=a.y; v[2]=a.z; v[3]=a.w; v[4]=b.x; v[5]=b.y; v[6]=b.z; v[7]=b.w;
        const size_t m_off = static_cast<size_t>(gm) * 2048u + d_blk + lane * 8u;
        if (mixed_f32 != nullptr) {
            *reinterpret_cast<float4*>(mixed_f32 + m_off)      = a;
            *reinterpret_cast<float4*>(mixed_f32 + m_off + 4u) = b;
        }
        if (mixed_bf16 != nullptr) {
            *reinterpret_cast<uint4*>(mixed_bf16 + m_off) = dense_pack_bf16x8(v);
        }
        if (x_q != nullptr) {
            float* s_bm_ptr = (x_s_bm != nullptr) ? (x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(M) + gm) : nullptr;
            float* s_rm_ptr = (x_s_rm != nullptr) ? (x_s_rm + static_cast<size_t>(gm) * 8u + blk) : nullptr;
            fwht256_quant_warp_store(v, blk_k0, lane, x_q + m_off, s_bm_ptr, s_rm_ptr);
        }
    }
#endif
}

#define QWEN4_DEFINE_MAPPED_GEMV(BITS)                                                             \
    extern "C" __global__ void hint_dense_gemv_mapped_w##BITS##_f32(                               \
        const int8_t* __restrict__ x_q, const float* __restrict__ x_s,                             \
        const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,                \
        const float* __restrict__ w_scales, const int32_t* __restrict__ ids_ptr,                   \
        float* __restrict__ y, int N_map, int K, int N_full                                        \
    ) {                                                                                            \
        qwen4_hint::hint_dense_gemv_mapped_impl<BITS>(                                             \
            x_q, x_s, w_codes, w_mscales, w_scales, ids_ptr, y, N_map, K, N_full);                 \
    }

QWEN4_DEFINE_MAPPED_GEMV(4)
QWEN4_DEFINE_MAPPED_GEMV(5)
QWEN4_DEFINE_MAPPED_GEMV(6)
QWEN4_DEFINE_MAPPED_GEMV(8)
#undef QWEN4_DEFINE_MAPPED_GEMV

#define QWEN4_DEFINE_SMALLN_DUAL(BITS)                                                             \
    extern "C" __global__ void hint_dense_gemv_smalln_dual_w##BITS##_f32(                          \
        const int8_t* __restrict__ x_q, const float* __restrict__ x_s,                             \
        const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_mscales,              \
        const float* __restrict__ w1_scales, float* __restrict__ y1,                               \
        const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_mscales,              \
        const float* __restrict__ w2_scales, float* __restrict__ y2,                               \
        int M, int N, int K                                                                        \
    ) {                                                                                            \
        qwen4_hint::hint_dense_gemv_smalln_dual_impl<BITS>(                                        \
            x_q, x_s, w1_codes, w1_mscales, w1_scales, y1,                                         \
            w2_codes, w2_mscales, w2_scales, y2, M, N, K);                                         \
    }

QWEN4_DEFINE_SMALLN_DUAL(4)
QWEN4_DEFINE_SMALLN_DUAL(5)
QWEN4_DEFINE_SMALLN_DUAL(6)
QWEN4_DEFINE_SMALLN_DUAL(8)
#undef QWEN4_DEFINE_SMALLN_DUAL

extern "C" __global__ void __launch_bounds__(256, 2) hint_dense_gemm_tc64_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_gemm_tc64_w4_impl<float>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 2) hint_dense_gemm_tc64_w4_bf16(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_gemm_tc64_w4_impl<__nv_bfloat16>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) hint_dense_gemm_tc64_w8_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    (void)w_mscales;
    qwen4_hint::hint_dense_gemm_tc64_w8_impl<float>(x_q, x_s, w_codes, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 2) hint_dense_gemm_tc64_w8_bf16(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
    int M, int N, int K
) {
    (void)w_mscales;
    qwen4_hint::hint_dense_gemm_tc64_w8_impl<__nv_bfloat16>(x_q, x_s, w_codes, w_scales, y, M, N, K);
}

// ----------------------------------------------------------------------------
// 5d. Dedicated `BM=32, BN=256, BK=64` (1 CTA covers ALL N=256 cols -> reads
//     145 MB `x_q` ONCE instead of 4x for `hc_down` `N=256, K=8192`! `555` CTAs =
//     3.26 waves, MT=1 -> ~115 regs -> 2 CTAs/SM on W8!).
//     Launch: grid = (1, (M + 31) / 32, 1), block = (256, 1, 1)
//     Shared: W8 = 37888, W4 = 70656.
// ----------------------------------------------------------------------------
namespace qwen4_hint {

template <int Bits>
__device__ __forceinline__ void hint_dense_gemm_tc256n_f32_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    float* __restrict__ y,
    int M, int N, int K
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_mscales; (void)w_scales; (void)y; (void)M; (void)N; (void)K;
#else
    // Wave 4 proven winner (`micro_wave4c`):
    //   - Bits == 8: BM=64, BN=256, BK=128, STAGES=2 (80 KiB SMEM, 0.195 ms / 15.8 ms x81 -> -7.3 ms!)
    //   - Bits == 4: BM=64, BN=256, BK=64,  STAGES=3 (Wave 3A fallback when unpack slab unused)
    constexpr int BM = 64, BN = 256;
    constexpr int BK = (Bits == 8) ? 128 : 64;
    constexpr int STAGES = (Bits == 8) ? 2 : 3;
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    __shared__ float sXs_buf[2][BM];
    __shared__ float sWs_buf[2][BN];

    int8_t*  sA_all   = reinterpret_cast<int8_t*>(dyn_smem);
    uint8_t* sWc_all  = nullptr;
    uint8_t* sWm_all  = nullptr;
    int8_t*  sB_all   = nullptr;
    uint4*   sLut4_v4 = nullptr;
    if constexpr (Bits == 8) {
        sB_all = sA_all + STAGES * BM * BK;
    } else {
        sWc_all  = reinterpret_cast<uint8_t*>(sA_all + STAGES * BM * BK);
        sWm_all  = sWc_all + STAGES * BN * 32;
        sB_all   = reinterpret_cast<int8_t*>(sWm_all + STAGES * BN * 4);
        sLut4_v4 = reinterpret_cast<uint4*>(sB_all + 2 * BN * BK);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int wm = warp_id >> 2;  // 0..1 -> 32 rows (2x16)
    const int wn = warp_id & 3;   // 0..3 -> 64 cols (8x8)
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);

    if constexpr (Bits == 4) {
        sLut4_v4[tid] = kHint4Lut[tid];
    }

    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int nb = K >> 8;
    const size_t w_c_stride = static_cast<size_t>(nb) * 128u;
    const size_t w_m_stride = static_cast<size_t>(nb) * 16u;

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto issue_A = [&](int st, int k_off) {
        int8_t* sA = sA_all + st * BM * BK;
        if constexpr (BK == 128) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int id = tid + i * 256;
                const int row = id >> 3;
                const int c16 = id & 7;
                const int gm = m0 + row;
                const bool ok = gm < M;
                dense_cp16_z(sA + dense_swz128(row, c16),
                             x_q + (ok ? static_cast<size_t>(gm) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
            }
        } else {
            const int row = tid >> 2;
            const int c16 = tid & 3;
            const int gm = m0 + row;
            const bool ok = gm < M;
            dense_cp16_z(sA + dense_swz64(row, c16),
                         x_q + (ok ? static_cast<size_t>(gm) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
        }
    };
    auto issue_B8 = [&](int st, int k_off) {
        int8_t* sB = sB_all + st * BN * BK;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 3;
            const int c16 = id & 7;
            const int gn = n0 + row;
            const bool ok = gn < N;
            dense_cp16_z(sB + dense_swz128(row, c16),
                         w_codes + (ok ? static_cast<size_t>(gn) * static_cast<size_t>(K) : 0u) + k_off + (c16 << 4), ok);
        }
    };
    auto issue_B4_raw = [&](int st, int st_idx) {
        const int g = st_idx >> 2;
        const int qk = st_idx & 3;
        uint8_t* sWc = sWc_all + st * BN * 32;
        uint8_t* sWm = sWm_all + st * BN * 4;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 1;
            const int h16 = id & 1;
            const int gn = n0 + row;
            const bool ok = gn < N;
            const uint8_t* src = w_codes + (ok ? static_cast<size_t>(gn) * w_c_stride : 0u)
                                 + static_cast<size_t>(g) * 128u + qk * 32 + h16 * 16;
            dense_cp16_z(sWc + row * 32 + h16 * 16, src, ok);
        }
        {
            const int gn = n0 + tid;
            const bool ok = gn < N;
            const uint8_t* src = w_mscales + (ok ? static_cast<size_t>(gn) * w_m_stride : 0u)
                                 + static_cast<size_t>(g) * 16u + qk * 4;
            dense_cp4_z(sWm + tid * 4, src, ok);
        }
    };
    auto unpack_B4_to = [&](int st_src, int sb_slot) {
        const uint8_t* sWc = sWc_all + st_src * BN * 32;
        const uint8_t* sWm = sWm_all + st_src * BN * 4;
        int8_t* sB = sB_all + sb_slot * BN * BK;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int c16 = id & 3;
            const uint32_t sel = static_cast<uint32_t>(sWm[row * 4 + c16]);
            const uint2 pk = *reinterpret_cast<const uint2*>(sWc + row * 32 + c16 * 8);
            const uint4 tbl = sLut4_v4[sel];
            *reinterpret_cast<int4*>(sB + dense_swz64(row, c16)) =
                make_int4(dec4_prmt_asm(tbl, pk.x & 0xFFFFu), dec4_prmt_asm(tbl, pk.x >> 16),
                          dec4_prmt_asm(tbl, pk.y & 0xFFFFu), dec4_prmt_asm(tbl, pk.y >> 16));
        }
    };

    const int n_stages = nb * (256 / BK);
    if constexpr (Bits == 8) {
        issue_A(0, 0); issue_B8(0, 0); asm volatile("cp.async.commit_group;\n" ::);
    } else {
        issue_A(0, 0); issue_B4_raw(0, 0); asm volatile("cp.async.commit_group;\n" ::);
        if (n_stages > 1) { issue_A(1, BK); issue_B4_raw(1, 1); }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        unpack_B4_to(0, 0);
    }

    const int a_r0 = wm * 32 + static_cast<int>(lane & 15u);
    const int a_c0 = static_cast<int>(lane >> 4);
    const int b_r0 = wn * 64 + static_cast<int>(lane & 7u) + (static_cast<int>(lane >> 4) << 3);
    const int b_c0 = static_cast<int>((lane >> 3) & 1u);

    for (int g = 0; g < nb; ++g) {
        int32_t c_blk[2][8][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni)
                c_blk[mi][ni][0] = c_blk[mi][ni][1] = c_blk[mi][ni][2] = c_blk[mi][ni][3] = 0;

        float* sXs_g = &sXs_buf[g & 1][0];
        float* sWs_g = &sWs_buf[g & 1][0];
        if (tid < BM) { const int gm = m0 + tid; sXs_g[tid] = (gm < M) ? x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(gm)] : 0.0f; }
        { const int gn = n0 + tid; sWs_g[tid] = (gn < N) ? w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(gn)] : 0.0f; }

        if constexpr (Bits == 8) {
            #pragma unroll
            for (int qk = 0; qk < 2; ++qk) {
                const int st_idx = g * 2 + qk;
                const int cur = st_idx & 1;
                asm volatile("cp.async.wait_group 0;\n" ::);
                __syncthreads();
                const int pre = st_idx + 1;
                if (pre < n_stages) { issue_A(pre & 1, pre * BK); issue_B8(pre & 1, pre * BK); }
                asm volatile("cp.async.commit_group;\n" ::);

                const int8_t* sA = sA_all + cur * BM * BK;
                const int8_t* sB = sB_all + cur * BN * BK;
                uint32_t af[2][2][4], bf[2][8][2];
                auto load_ks = [&](int ks, uint32_t (&a)[2][4], uint32_t (&b)[8][2]) __attribute__((always_inline)) {
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + dense_swz128(a_r0 + mi * 16, ks * 2 + a_c0));
                    #pragma unroll
                    for (int nb2 = 0; nb2 < 4; ++nb2) dense_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + dense_swz128(b_r0 + nb2 * 16, ks * 2 + b_c0));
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
        } else {
            #pragma unroll
            for (int qk = 0; qk < 4; ++qk) {
                const int st_idx = g * 4 + qk;
                const int cur = st_idx % 3;
                asm volatile("cp.async.wait_group 0;\n" ::);
                __syncthreads();
                const int pre = st_idx + 2;
                if (pre < n_stages) { issue_A(pre % 3, pre * BK); issue_B4_raw(pre % 3, pre); }
                asm volatile("cp.async.commit_group;\n" ::);

                const int8_t* sA = sA_all + cur * BM * BK;
                const int8_t* sB = sB_all + (st_idx & 1) * BN * BK;
                uint32_t a[2][4], b[8][2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + dense_swz64(a_r0 + mi * 16, a_c0));
                #pragma unroll
                for (int nb2 = 0; nb2 < 4; ++nb2) dense_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, b_c0));
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni)
                        mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) dense_ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sA + dense_swz64(a_r0 + mi * 16, 2 + a_c0));
                #pragma unroll
                for (int nb2 = 0; nb2 < 4; ++nb2) dense_ldsm4(b[nb2*2][0], b[nb2*2][1], b[nb2*2+1][0], b[nb2*2+1][1], sB + dense_swz64(b_r0 + nb2 * 16, 2 + b_c0));
                const int nxt = st_idx + 1;
                if (nxt < n_stages) unpack_B4_to(nxt % 3, (st_idx & 1) ^ 1);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni)
                        mma_s8_m16n8k32(c_blk[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], c_blk[mi][ni]);
            }
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const float xs0 = sXs_g[wm * 32 + mi * 16 + grp];
            const float xs1 = sXs_g[wm * 32 + mi * 16 + grp + 8];
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const float ws0 = sWs_g[wn * 64 + ni * 8 + 2 * tig];
                const float ws1 = sWs_g[wn * 64 + ni * 8 + 2 * tig + 1];
                acc[mi][ni][0] = fmaf(static_cast<float>(c_blk[mi][ni][0]), ieee_mul_rn(xs0, ws0), acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(static_cast<float>(c_blk[mi][ni][1]), ieee_mul_rn(xs0, ws1), acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(static_cast<float>(c_blk[mi][ni][2]), ieee_mul_rn(xs1, ws0), acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(static_cast<float>(c_blk[mi][ni][3]), ieee_mul_rn(xs1, ws1), acc[mi][ni][3]);
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = m0 + wm * 32 + mi * 16 + grp;
        const int gm1 = gm0 + 8;
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const bool odd = (tig & 1) != 0;
            const float2 a0 = make_float2(acc[mi][j][0], acc[mi][j][1]);
            const float2 a1 = make_float2(acc[mi][j + 1][0], acc[mi][j + 1][1]);
            const float2 s0 = odd ? a0 : a1;
            const float2 g0 = make_float2(__shfl_xor_sync(0xFFFFFFFFu, s0.x, 1), __shfl_xor_sync(0xFFFFFFFFu, s0.y, 1));
            const float4 o0 = odd ? make_float4(g0.x, g0.y, a1.x, a1.y) : make_float4(a0.x, a0.y, g0.x, g0.y);

            const float2 b0 = make_float2(acc[mi][j][2], acc[mi][j][3]);
            const float2 b1 = make_float2(acc[mi][j + 1][2], acc[mi][j + 1][3]);
            const float2 s1 = odd ? b0 : b1;
            const float2 g1 = make_float2(__shfl_xor_sync(0xFFFFFFFFu, s1.x, 1), __shfl_xor_sync(0xFFFFFFFFu, s1.y, 1));
            const float4 o1 = odd ? make_float4(g1.x, g1.y, b1.x, b1.y) : make_float4(b0.x, b0.y, g1.x, g1.y);

            const int gn = n0 + wn * 64 + (j + (odd ? 1 : 0)) * 8 + 4 * (tig >> 1);
            if (gn + 3 < N) {
                if (gm0 < M) *reinterpret_cast<float4*>(&y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn]) = o0;
                if (gm1 < M) *reinterpret_cast<float4*>(&y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn]) = o1;
            }
        }
    }
#endif
}

// ----------------------------------------------------------------------------
// 7. Wave 4 Zero-SMEM `quad_transpose` K-Cooperative `mma.sync.m16n8k32` Verify
//    GEMM (`M = 2..8`, `Bits in {4, 8}`, `1.6x–2.75x` faster than GEMV, 0-ULP!).
//    - ZERO SMEM for weights, ZERO `ldmatrix`, full `LDG.E.128` (W8) / `LDG.E.64` (W4)!
//    - Launch: grid = ((N + 15) / 16, 1, 1), block = (32 * KSPLIT, 1, 1).
// ----------------------------------------------------------------------------
__device__ __forceinline__ void dense_quad_transpose(uint32_t (&w)[4], int q) {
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

template <int Bits, int KSPLIT, bool STREAM_W, int MAX_NB = 16>
__device__ __forceinline__ void hint_dense_imma_qt_ks_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    float* __restrict__ y,
    int M, int N, int K
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_mscales; (void)w_scales; (void)y; (void)M; (void)N; (void)K;
#else
    using P = HintV2Params<Bits>;
    __shared__ __align__(16) int4 s_c[MAX_NB][32];
    __shared__ float s_ws[MAX_NB][16];
    if (M <= 0 || M > 8) return;
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n_base = static_cast<int>(blockIdx.x) * 16;
    const int n0 = n_base + grp;
    const int n1 = n0 + 8;
    if (n0 >= N) return;
    const bool ok1 = (n1 < N);
    const int nb = K >> 8;
    const size_t wc_st = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t wm_st = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const uint8_t* wc0 = w_codes + static_cast<size_t>(n0) * wc_st;
    const uint8_t* wc1 = ok1 ? (w_codes + static_cast<size_t>(n1) * wc_st) : wc0;
    const uint8_t* wm0 = (Bits != 8) ? (w_mscales + static_cast<size_t>(n0) * wm_st) : nullptr;
    const uint8_t* wm1 = (Bits != 8 && ok1) ? (w_mscales + static_cast<size_t>(n1) * wm_st) : wm0;
    const bool m_ok = (grp < M);
    const int8_t* xb = x_q + (m_ok ? static_cast<size_t>(grp) * static_cast<size_t>(K) : 0u);
    const int m0 = 2 * tig;
    const int m1 = m0 + 1;
    const int base_lane = static_cast<int>(lane & ~3u);

    // Wave 11 zero-loop fast path when `nb == KSPLIT == MAX_NB` (100% of K=2048 ks8 & K=4096 ks16 calls!):
    // Issues constant weight + scale loads BEFORE `pdl_wait()` so DRAM latency overlaps producer epilogue,
    // caches `w_scales` in SMEM `s_ws` (0-cycle reads in `wid == 0`), and hits REG<=63 / 0 spills!
    if constexpr (KSPLIT == MAX_NB) {
      if (nb == KSPLIT) {
        const int g = wid;
        const size_t k_blk = static_cast<size_t>(g) << 8;
        const uint8_t* c0 = wc0 + static_cast<size_t>(g) * P::code_bytes_per_block;
        const uint8_t* c1 = wc1 + static_cast<size_t>(g) * P::code_bytes_per_block;
        const uint8_t* ms0 = (Bits != 8) ? (wm0 + static_cast<size_t>(g) * 16u) : nullptr;
        const uint8_t* ms1 = (Bits != 8) ? (wm1 + static_cast<size_t>(g) * 16u) : nullptr;

        if (tig == 0) {
            s_ws[g][grp] = __ldg(w_scales + static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n0));
            s_ws[g][grp + 8] = ok1 ? __ldg(w_scales + static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n1)) : 0.0f;
        }
        uint32_t m40_all = 0u, m41_all = 0u;
        uint4 p0a = make_uint4(0, 0, 0, 0), p0b = make_uint4(0, 0, 0, 0);
        uint4 p1a = make_uint4(0, 0, 0, 0), p1b = make_uint4(0, 0, 0, 0);
        uint2 h0_all = make_uint2(0, 0), h1_all = make_uint2(0, 0);
        if constexpr (Bits == 4 || Bits == 5) {
            m40_all = STREAM_W ? __ldcs(reinterpret_cast<const uint32_t*>(ms0 + tig * 4))
                               : __ldg(reinterpret_cast<const uint32_t*>(ms0 + tig * 4));
            m41_all = ok1 ? (STREAM_W ? __ldcs(reinterpret_cast<const uint32_t*>(ms1 + tig * 4))
                                      : __ldg(reinterpret_cast<const uint32_t*>(ms1 + tig * 4))) : 0u;
            p0a = STREAM_W ? __ldcs(reinterpret_cast<const uint4*>(c0 + tig * 16))
                           : __ldg(reinterpret_cast<const uint4*>(c0 + tig * 16));
            p0b = STREAM_W ? __ldcs(reinterpret_cast<const uint4*>(c0 + 64 + tig * 16))
                           : __ldg(reinterpret_cast<const uint4*>(c0 + 64 + tig * 16));
            if constexpr (Bits == 5) {
                h0_all = STREAM_W ? __ldcs(reinterpret_cast<const uint2*>(c0 + 128 + tig * 8))
                                  : __ldg(reinterpret_cast<const uint2*>(c0 + 128 + tig * 8));
            }
            if (ok1) {
                p1a = STREAM_W ? __ldcs(reinterpret_cast<const uint4*>(c1 + tig * 16))
                               : __ldg(reinterpret_cast<const uint4*>(c1 + tig * 16));
                p1b = STREAM_W ? __ldcs(reinterpret_cast<const uint4*>(c1 + 64 + tig * 16))
                               : __ldg(reinterpret_cast<const uint4*>(c1 + 64 + tig * 16));
                if constexpr (Bits == 5) {
                    h1_all = STREAM_W ? __ldcs(reinterpret_cast<const uint2*>(c1 + 128 + tig * 8))
                                      : __ldg(reinterpret_cast<const uint2*>(c1 + 128 + tig * 8));
                }
            }
        }
        pdl_wait();

        int32_t c[4] = { 0, 0, 0, 0 };
        #pragma unroll
        for (int q64 = 0; q64 < 4; ++q64) {
            uint32_t w0[4], w1[4], bv[4];
            if constexpr (Bits == 8) {
                const int4 v0 = STREAM_W ? __ldcs(reinterpret_cast<const int4*>(c0 + q64 * 64 + tig * 16))
                                         : __ldg(reinterpret_cast<const int4*>(c0 + q64 * 64 + tig * 16));
                const int4 v1 = ok1 ? (STREAM_W ? __ldcs(reinterpret_cast<const int4*>(c1 + q64 * 64 + tig * 16))
                                                : __ldg(reinterpret_cast<const int4*>(c1 + q64 * 64 + tig * 16)))
                                    : make_int4(0, 0, 0, 0);
                w0[0] = static_cast<uint32_t>(v0.x); w0[1] = static_cast<uint32_t>(v0.y);
                w0[2] = static_cast<uint32_t>(v0.z); w0[3] = static_cast<uint32_t>(v0.w);
                w1[0] = static_cast<uint32_t>(v1.x); w1[1] = static_cast<uint32_t>(v1.y);
                w1[2] = static_cast<uint32_t>(v1.z); w1[3] = static_cast<uint32_t>(v1.w);
            } else {
                const uint32_t m40 = __shfl_sync(0xFFFFFFFFu, m40_all, base_lane + q64);
                const uint4 s0 = (q64 < 2) ? p0a : p0b;
                const int src_l = base_lane + ((q64 & 1) * 2) + (tig >> 1);
                const uint32_t ax = __shfl_sync(0xFFFFFFFFu, s0.x, src_l);
                const uint32_t ay = __shfl_sync(0xFFFFFFFFu, s0.y, src_l);
                const uint32_t az = __shfl_sync(0xFFFFFFFFu, s0.z, src_l);
                const uint32_t aw = __shfl_sync(0xFFFFFFFFu, s0.w, src_l);
                const uint32_t p0x = (tig & 1) ? az : ax;
                const uint32_t p0y = (tig & 1) ? aw : ay;
                const uint32_t sel0 = (m40 >> (tig * 8)) & 0xFFu;
                if constexpr (Bits == 4) {
                    const uint4 t0 = __ldg(&kHint4Lut[sel0]);
                    w0[0] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x & 0xFFFFu));
                    w0[1] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x >> 16));
                    w0[2] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y & 0xFFFFu));
                    w0[3] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y >> 16));
                } else {
                    const uint32_t h0x = __shfl_sync(0xFFFFFFFFu, h0_all.x, base_lane + q64);
                    const uint32_t h0y = __shfl_sync(0xFFFFFFFFu, h0_all.y, base_lane + q64);
                    const uint32_t hi16_0 = (tig < 2) ? ((tig == 0) ? (h0x & 0xFFFFu) : (h0x >> 16))
                                                      : ((tig == 2) ? (h0y & 0xFFFFu) : (h0y >> 16));
                    int32_t d0, d1, d2, d3;
                    dec5_g16_prmt(__ldg(&kHint5Lut[sel0][0]), __ldg(&kHint5Lut[sel0][1]), make_uint2(p0x, p0y), hi16_0, d0, d1, d2, d3);
                    w0[0] = static_cast<uint32_t>(d0); w0[1] = static_cast<uint32_t>(d1);
                    w0[2] = static_cast<uint32_t>(d2); w0[3] = static_cast<uint32_t>(d3);
                }
                if (ok1) {
                    const uint32_t m41 = __shfl_sync(0xFFFFFFFFu, m41_all, base_lane + q64);
                    const uint4 s1 = (q64 < 2) ? p1a : p1b;
                    const uint32_t bx = __shfl_sync(0xFFFFFFFFu, s1.x, src_l);
                    const uint32_t by = __shfl_sync(0xFFFFFFFFu, s1.y, src_l);
                    const uint32_t bz = __shfl_sync(0xFFFFFFFFu, s1.z, src_l);
                    const uint32_t bw = __shfl_sync(0xFFFFFFFFu, s1.w, src_l);
                    const uint32_t p1x = (tig & 1) ? bz : bx;
                    const uint32_t p1y = (tig & 1) ? bw : by;
                    const uint32_t sel1 = (m41 >> (tig * 8)) & 0xFFu;
                    if constexpr (Bits == 4) {
                        const uint4 t1 = __ldg(&kHint4Lut[sel1]);
                        w1[0] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x & 0xFFFFu));
                        w1[1] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x >> 16));
                        w1[2] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y & 0xFFFFu));
                        w1[3] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y >> 16));
                    } else {
                        const uint32_t h1x = __shfl_sync(0xFFFFFFFFu, h1_all.x, base_lane + q64);
                        const uint32_t h1y = __shfl_sync(0xFFFFFFFFu, h1_all.y, base_lane + q64);
                        const uint32_t hi16_1 = (tig < 2) ? ((tig == 0) ? (h1x & 0xFFFFu) : (h1x >> 16))
                                                          : ((tig == 2) ? (h1y & 0xFFFFu) : (h1y >> 16));
                        int32_t d0, d1, d2, d3;
                        dec5_g16_prmt(__ldg(&kHint5Lut[sel1][0]), __ldg(&kHint5Lut[sel1][1]), make_uint2(p1x, p1y), hi16_1, d0, d1, d2, d3);
                        w1[0] = static_cast<uint32_t>(d0); w1[1] = static_cast<uint32_t>(d1);
                        w1[2] = static_cast<uint32_t>(d2); w1[3] = static_cast<uint32_t>(d3);
                    }
                } else {
                    w1[0] = w1[1] = w1[2] = w1[3] = 0u;
                }
            }
            const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + k_blk + q64 * 64 + tig * 16) : make_int4(0, 0, 0, 0);
            bv[0] = static_cast<uint32_t>(xv.x); bv[1] = static_cast<uint32_t>(xv.y);
            bv[2] = static_cast<uint32_t>(xv.z); bv[3] = static_cast<uint32_t>(xv.w);
            dense_quad_transpose(w0, tig);
            dense_quad_transpose(w1, tig);
            dense_quad_transpose(bv, tig);
            mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
            mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
        }
        s_c[g][lane] = make_int4(c[0], c[1], c[2], c[3]);
        __syncthreads();
        if (wid == 0) {
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (int gg = 0; gg < MAX_NB; ++gg) {
                const float ws0 = s_ws[gg][grp];
                const float ws1 = s_ws[gg][grp + 8];
                const float xs0 = (m0 < M) ? __ldg(x_s + static_cast<size_t>(gg) * static_cast<size_t>(M) + static_cast<size_t>(m0)) : 0.0f;
                const float xs1 = (m1 < M) ? __ldg(x_s + static_cast<size_t>(gg) * static_cast<size_t>(M) + static_cast<size_t>(m1)) : 0.0f;
                const int4 sc = s_c[gg][lane];
                acc[0] = fmaf(static_cast<float>(sc.x), ieee_mul_rn(xs0, ws0), acc[0]);
                acc[1] = fmaf(static_cast<float>(sc.y), ieee_mul_rn(xs1, ws0), acc[1]);
                acc[2] = fmaf(static_cast<float>(sc.z), ieee_mul_rn(xs0, ws1), acc[2]);
                acc[3] = fmaf(static_cast<float>(sc.w), ieee_mul_rn(xs1, ws1), acc[3]);
            }
            if (m0 < M) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = acc[0];
            if (m1 < M) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = acc[1];
            if (ok1 && m0 < M) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = acc[2];
            if (ok1 && m1 < M) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = acc[3];
        }
        pdl_trigger();
        return;
      }
    }

    // Wave 12i: Pre-`pdl_wait()` weight preload for `ks4_{w4,w5}` (41 calls/rd = 570 us/rd!) so block `g=wid`
    // DRAM latency overlaps producer epilogue while keeping REG <= 64 and 8 CTAs/SM!
    if constexpr ((Bits == 4 || Bits == 5) && KSPLIT == 4 && MAX_NB == 8) {
      if (nb == 8) {
        const uint8_t* c0_0 = wc0 + static_cast<size_t>(wid) * P::code_bytes_per_block;
        const uint8_t* c1_0 = wc1 + static_cast<size_t>(wid) * P::code_bytes_per_block;
        const uint8_t* ms0_0 = wm0 + static_cast<size_t>(wid) * 16u;
        const uint8_t* ms1_0 = wm1 + static_cast<size_t>(wid) * 16u;
        if (tig == 0) {
            s_ws[wid][grp] = __ldg(w_scales + static_cast<size_t>(wid) * static_cast<size_t>(N) + static_cast<size_t>(n0));
            s_ws[wid][grp + 8] = ok1 ? __ldg(w_scales + static_cast<size_t>(wid) * static_cast<size_t>(N) + static_cast<size_t>(n1)) : 0.0f;
            s_ws[wid + 4][grp] = __ldg(w_scales + static_cast<size_t>(wid + 4) * static_cast<size_t>(N) + static_cast<size_t>(n0));
            s_ws[wid + 4][grp + 8] = ok1 ? __ldg(w_scales + static_cast<size_t>(wid + 4) * static_cast<size_t>(N) + static_cast<size_t>(n1)) : 0.0f;
        }
        uint32_t m40_all = __ldcs(reinterpret_cast<const uint32_t*>(ms0_0 + tig * 4));
        uint32_t m41_all = ok1 ? __ldcs(reinterpret_cast<const uint32_t*>(ms1_0 + tig * 4)) : 0u;
        uint4 p0a = __ldcs(reinterpret_cast<const uint4*>(c0_0 + tig * 16));
        uint4 p0b = __ldcs(reinterpret_cast<const uint4*>(c0_0 + 64 + tig * 16));
        uint4 p1a = ok1 ? __ldcs(reinterpret_cast<const uint4*>(c1_0 + tig * 16)) : make_uint4(0, 0, 0, 0);
        uint4 p1b = ok1 ? __ldcs(reinterpret_cast<const uint4*>(c1_0 + 64 + tig * 16)) : make_uint4(0, 0, 0, 0);
        uint2 h0_all = make_uint2(0, 0), h1_all = make_uint2(0, 0);
        if constexpr (Bits == 5) {
            h0_all = __ldcs(reinterpret_cast<const uint2*>(c0_0 + 128 + tig * 8));
            if (ok1) h1_all = __ldcs(reinterpret_cast<const uint2*>(c1_0 + 128 + tig * 8));
        }
        pdl_wait();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int g = wid + pass * 4;
            const size_t k_blk = static_cast<size_t>(g) << 8;
            if (pass == 1) {
                const uint8_t* c0 = wc0 + static_cast<size_t>(g) * P::code_bytes_per_block;
                const uint8_t* c1 = wc1 + static_cast<size_t>(g) * P::code_bytes_per_block;
                const uint8_t* ms0 = wm0 + static_cast<size_t>(g) * 16u;
                const uint8_t* ms1 = wm1 + static_cast<size_t>(g) * 16u;
                m40_all = __ldcs(reinterpret_cast<const uint32_t*>(ms0 + tig * 4));
                m41_all = ok1 ? __ldcs(reinterpret_cast<const uint32_t*>(ms1 + tig * 4)) : 0u;
                p0a = __ldcs(reinterpret_cast<const uint4*>(c0 + tig * 16));
                p0b = __ldcs(reinterpret_cast<const uint4*>(c0 + 64 + tig * 16));
                if constexpr (Bits == 5) {
                    h0_all = __ldcs(reinterpret_cast<const uint2*>(c0 + 128 + tig * 8));
                }
                if (ok1) {
                    p1a = __ldcs(reinterpret_cast<const uint4*>(c1 + tig * 16));
                    p1b = __ldcs(reinterpret_cast<const uint4*>(c1 + 64 + tig * 16));
                    if constexpr (Bits == 5) {
                        h1_all = __ldcs(reinterpret_cast<const uint2*>(c1 + 128 + tig * 8));
                    }
                }
            }
            int32_t c[4] = { 0, 0, 0, 0 };
            #pragma unroll
            for (int q64 = 0; q64 < 4; ++q64) {
                uint32_t w0[4], w1[4], bv[4];
                const uint32_t m40 = __shfl_sync(0xFFFFFFFFu, m40_all, base_lane + q64);
                const uint4 s0 = (q64 < 2) ? p0a : p0b;
                const int src_l = base_lane + ((q64 & 1) * 2) + (tig >> 1);
                const uint32_t ax = __shfl_sync(0xFFFFFFFFu, s0.x, src_l);
                const uint32_t ay = __shfl_sync(0xFFFFFFFFu, s0.y, src_l);
                const uint32_t az = __shfl_sync(0xFFFFFFFFu, s0.z, src_l);
                const uint32_t aw = __shfl_sync(0xFFFFFFFFu, s0.w, src_l);
                const uint32_t p0x = (tig & 1) ? az : ax;
                const uint32_t p0y = (tig & 1) ? aw : ay;
                const uint32_t sel0 = (m40 >> (tig * 8)) & 0xFFu;
                if constexpr (Bits == 4) {
                    const uint4 t0 = __ldg(&kHint4Lut[sel0]);
                    w0[0] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x & 0xFFFFu));
                    w0[1] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x >> 16));
                    w0[2] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y & 0xFFFFu));
                    w0[3] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y >> 16));
                } else {
                    const uint32_t h0x = __shfl_sync(0xFFFFFFFFu, h0_all.x, base_lane + q64);
                    const uint32_t h0y = __shfl_sync(0xFFFFFFFFu, h0_all.y, base_lane + q64);
                    const uint32_t hi16_0 = (tig < 2) ? ((tig == 0) ? (h0x & 0xFFFFu) : (h0x >> 16))
                                                      : ((tig == 2) ? (h0y & 0xFFFFu) : (h0y >> 16));
                    int32_t d0, d1, d2, d3;
                    dec5_g16_prmt(__ldg(&kHint5Lut[sel0][0]), __ldg(&kHint5Lut[sel0][1]), make_uint2(p0x, p0y), hi16_0, d0, d1, d2, d3);
                    w0[0] = static_cast<uint32_t>(d0); w0[1] = static_cast<uint32_t>(d1);
                    w0[2] = static_cast<uint32_t>(d2); w0[3] = static_cast<uint32_t>(d3);
                }
                if (ok1) {
                    const uint32_t m41 = __shfl_sync(0xFFFFFFFFu, m41_all, base_lane + q64);
                    const uint4 s1 = (q64 < 2) ? p1a : p1b;
                    const uint32_t bx = __shfl_sync(0xFFFFFFFFu, s1.x, src_l);
                    const uint32_t by = __shfl_sync(0xFFFFFFFFu, s1.y, src_l);
                    const uint32_t bz = __shfl_sync(0xFFFFFFFFu, s1.z, src_l);
                    const uint32_t bw = __shfl_sync(0xFFFFFFFFu, s1.w, src_l);
                    const uint32_t p1x = (tig & 1) ? bz : bx;
                    const uint32_t p1y = (tig & 1) ? bw : by;
                    const uint32_t sel1 = (m41 >> (tig * 8)) & 0xFFu;
                    if constexpr (Bits == 4) {
                        const uint4 t1 = __ldg(&kHint4Lut[sel1]);
                        w1[0] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x & 0xFFFFu));
                        w1[1] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x >> 16));
                        w1[2] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y & 0xFFFFu));
                        w1[3] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y >> 16));
                    } else {
                        const uint32_t h1x = __shfl_sync(0xFFFFFFFFu, h1_all.x, base_lane + q64);
                        const uint32_t h1y = __shfl_sync(0xFFFFFFFFu, h1_all.y, base_lane + q64);
                        const uint32_t hi16_1 = (tig < 2) ? ((tig == 0) ? (h1x & 0xFFFFu) : (h1x >> 16))
                                                          : ((tig == 2) ? (h1y & 0xFFFFu) : (h1y >> 16));
                        int32_t d0, d1, d2, d3;
                        dec5_g16_prmt(__ldg(&kHint5Lut[sel1][0]), __ldg(&kHint5Lut[sel1][1]), make_uint2(p1x, p1y), hi16_1, d0, d1, d2, d3);
                        w1[0] = static_cast<uint32_t>(d0); w1[1] = static_cast<uint32_t>(d1);
                        w1[2] = static_cast<uint32_t>(d2); w1[3] = static_cast<uint32_t>(d3);
                    }
                } else {
                    w1[0] = w1[1] = w1[2] = w1[3] = 0u;
                }
                const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + k_blk + q64 * 64 + tig * 16) : make_int4(0, 0, 0, 0);
                bv[0] = static_cast<uint32_t>(xv.x); bv[1] = static_cast<uint32_t>(xv.y);
                bv[2] = static_cast<uint32_t>(xv.z); bv[3] = static_cast<uint32_t>(xv.w);
                dense_quad_transpose(w0, tig);
                dense_quad_transpose(w1, tig);
                dense_quad_transpose(bv, tig);
                mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
                mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
            }
            s_c[g][lane] = make_int4(c[0], c[1], c[2], c[3]);
        }
        __syncthreads();
        if (wid == 0) {
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (int gg = 0; gg < 8; ++gg) {
                const float ws0 = s_ws[gg][grp];
                const float ws1 = s_ws[gg][grp + 8];
                const float xs0 = (m0 < M) ? __ldg(x_s + static_cast<size_t>(gg) * static_cast<size_t>(M) + static_cast<size_t>(m0)) : 0.0f;
                const float xs1 = (m1 < M) ? __ldg(x_s + static_cast<size_t>(gg) * static_cast<size_t>(M) + static_cast<size_t>(m1)) : 0.0f;
                const int4 sc = s_c[gg][lane];
                acc[0] = fmaf(static_cast<float>(sc.x), ieee_mul_rn(xs0, ws0), acc[0]);
                acc[1] = fmaf(static_cast<float>(sc.y), ieee_mul_rn(xs1, ws0), acc[1]);
                acc[2] = fmaf(static_cast<float>(sc.z), ieee_mul_rn(xs0, ws1), acc[2]);
                acc[3] = fmaf(static_cast<float>(sc.w), ieee_mul_rn(xs1, ws1), acc[3]);
            }
            if (m0 < M) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = acc[0];
            if (m1 < M) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = acc[1];
            if (ok1 && m0 < M) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = acc[2];
            if (ok1 && m1 < M) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = acc[3];
        }
        pdl_trigger();
        return;
      }
    }

    pdl_wait();
    for (int g = wid; g < nb; g += KSPLIT) {
        if (tig == 0) {
            s_ws[g][grp] = __ldg(w_scales + static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n0));
            s_ws[g][grp + 8] = ok1 ? __ldg(w_scales + static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n1)) : 0.0f;
        }
        int32_t c[4] = { 0, 0, 0, 0 };
        const size_t k_blk = static_cast<size_t>(g) << 8;
        const uint8_t* c0 = wc0 + static_cast<size_t>(g) * P::code_bytes_per_block;
        const uint8_t* c1 = wc1 + static_cast<size_t>(g) * P::code_bytes_per_block;
        const uint8_t* ms0 = (Bits != 8) ? (wm0 + static_cast<size_t>(g) * 16u) : nullptr;
        const uint8_t* ms1 = (Bits != 8) ? (wm1 + static_cast<size_t>(g) * 16u) : nullptr;

        // Wave 10 (`micro_w10_lm`): Vectorized 1x uint32 LDG.32 for 16B mscales + 2x uint4 LDG.128
        // for 128B codes + direct __ldg(&kHint4Lut / kHint5Lut) (eliminates sLut SMEM & CTA barrier!).
        uint32_t m40_all = 0u, m41_all = 0u;
        uint4 p0a = make_uint4(0, 0, 0, 0), p0b = make_uint4(0, 0, 0, 0);
        uint4 p1a = make_uint4(0, 0, 0, 0), p1b = make_uint4(0, 0, 0, 0);
        uint2 h0_all = make_uint2(0, 0), h1_all = make_uint2(0, 0);
        if constexpr (Bits == 4 || Bits == 5) {
            m40_all = STREAM_W ? __ldcs(reinterpret_cast<const uint32_t*>(ms0 + tig * 4))
                               : *reinterpret_cast<const uint32_t*>(ms0 + tig * 4);
            m41_all = ok1 ? (STREAM_W ? __ldcs(reinterpret_cast<const uint32_t*>(ms1 + tig * 4))
                                      : *reinterpret_cast<const uint32_t*>(ms1 + tig * 4)) : 0u;
            p0a = STREAM_W ? __ldcs(reinterpret_cast<const uint4*>(c0 + tig * 16))
                           : *reinterpret_cast<const uint4*>(c0 + tig * 16);
            p0b = STREAM_W ? __ldcs(reinterpret_cast<const uint4*>(c0 + 64 + tig * 16))
                           : *reinterpret_cast<const uint4*>(c0 + 64 + tig * 16);
            if constexpr (Bits == 5) {
                h0_all = STREAM_W ? __ldcs(reinterpret_cast<const uint2*>(c0 + 128 + tig * 8))
                                  : *reinterpret_cast<const uint2*>(c0 + 128 + tig * 8);
            }
            if (ok1) {
                p1a = STREAM_W ? __ldcs(reinterpret_cast<const uint4*>(c1 + tig * 16))
                               : *reinterpret_cast<const uint4*>(c1 + tig * 16);
                p1b = STREAM_W ? __ldcs(reinterpret_cast<const uint4*>(c1 + 64 + tig * 16))
                               : *reinterpret_cast<const uint4*>(c1 + 64 + tig * 16);
                if constexpr (Bits == 5) {
                    h1_all = STREAM_W ? __ldcs(reinterpret_cast<const uint2*>(c1 + 128 + tig * 8))
                                      : *reinterpret_cast<const uint2*>(c1 + 128 + tig * 8);
                }
            }
        }
        #pragma unroll
        for (int q64 = 0; q64 < 4; ++q64) {
            uint32_t w0[4], w1[4], bv[4];
            if constexpr (Bits == 8) {
                const int4 v0 = STREAM_W ? __ldcs(reinterpret_cast<const int4*>(c0 + q64 * 64 + tig * 16))
                                         : *reinterpret_cast<const int4*>(c0 + q64 * 64 + tig * 16);
                const int4 v1 = ok1 ? (STREAM_W ? __ldcs(reinterpret_cast<const int4*>(c1 + q64 * 64 + tig * 16))
                                                : *reinterpret_cast<const int4*>(c1 + q64 * 64 + tig * 16))
                                    : make_int4(0, 0, 0, 0);
                w0[0] = static_cast<uint32_t>(v0.x); w0[1] = static_cast<uint32_t>(v0.y);
                w0[2] = static_cast<uint32_t>(v0.z); w0[3] = static_cast<uint32_t>(v0.w);
                w1[0] = static_cast<uint32_t>(v1.x); w1[1] = static_cast<uint32_t>(v1.y);
                w1[2] = static_cast<uint32_t>(v1.z); w1[3] = static_cast<uint32_t>(v1.w);
            } else {
                const uint32_t m40 = __shfl_sync(0xFFFFFFFFu, m40_all, base_lane + q64);
                const uint4 s0 = (q64 < 2) ? p0a : p0b;
                const int src_l = base_lane + ((q64 & 1) * 2) + (tig >> 1);
                const uint32_t ax = __shfl_sync(0xFFFFFFFFu, s0.x, src_l);
                const uint32_t ay = __shfl_sync(0xFFFFFFFFu, s0.y, src_l);
                const uint32_t az = __shfl_sync(0xFFFFFFFFu, s0.z, src_l);
                const uint32_t aw = __shfl_sync(0xFFFFFFFFu, s0.w, src_l);
                const uint32_t p0x = (tig & 1) ? az : ax;
                const uint32_t p0y = (tig & 1) ? aw : ay;
                const uint32_t sel0 = (m40 >> (tig * 8)) & 0xFFu;
                if constexpr (Bits == 4) {
                    const uint4 t0 = __ldg(&kHint4Lut[sel0]);
                    w0[0] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x & 0xFFFFu));
                    w0[1] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x >> 16));
                    w0[2] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y & 0xFFFFu));
                    w0[3] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y >> 16));
                } else {
                    const uint32_t h0x = __shfl_sync(0xFFFFFFFFu, h0_all.x, base_lane + q64);
                    const uint32_t h0y = __shfl_sync(0xFFFFFFFFu, h0_all.y, base_lane + q64);
                    const uint32_t hi16_0 = (tig < 2) ? ((tig == 0) ? (h0x & 0xFFFFu) : (h0x >> 16))
                                                      : ((tig == 2) ? (h0y & 0xFFFFu) : (h0y >> 16));
                    int32_t d0, d1, d2, d3;
                    dec5_g16_prmt(__ldg(&kHint5Lut[sel0][0]), __ldg(&kHint5Lut[sel0][1]), make_uint2(p0x, p0y), hi16_0, d0, d1, d2, d3);
                    w0[0] = static_cast<uint32_t>(d0); w0[1] = static_cast<uint32_t>(d1);
                    w0[2] = static_cast<uint32_t>(d2); w0[3] = static_cast<uint32_t>(d3);
                }
                if (ok1) {
                    const uint32_t m41 = __shfl_sync(0xFFFFFFFFu, m41_all, base_lane + q64);
                    const uint4 s1 = (q64 < 2) ? p1a : p1b;
                    const uint32_t bx = __shfl_sync(0xFFFFFFFFu, s1.x, src_l);
                    const uint32_t by = __shfl_sync(0xFFFFFFFFu, s1.y, src_l);
                    const uint32_t bz = __shfl_sync(0xFFFFFFFFu, s1.z, src_l);
                    const uint32_t bw = __shfl_sync(0xFFFFFFFFu, s1.w, src_l);
                    const uint32_t p1x = (tig & 1) ? bz : bx;
                    const uint32_t p1y = (tig & 1) ? bw : by;
                    const uint32_t sel1 = (m41 >> (tig * 8)) & 0xFFu;
                    if constexpr (Bits == 4) {
                        const uint4 t1 = __ldg(&kHint4Lut[sel1]);
                        w1[0] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x & 0xFFFFu));
                        w1[1] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x >> 16));
                        w1[2] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y & 0xFFFFu));
                        w1[3] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y >> 16));
                    } else {
                        const uint32_t h1x = __shfl_sync(0xFFFFFFFFu, h1_all.x, base_lane + q64);
                        const uint32_t h1y = __shfl_sync(0xFFFFFFFFu, h1_all.y, base_lane + q64);
                        const uint32_t hi16_1 = (tig < 2) ? ((tig == 0) ? (h1x & 0xFFFFu) : (h1x >> 16))
                                                          : ((tig == 2) ? (h1y & 0xFFFFu) : (h1y >> 16));
                        int32_t d0, d1, d2, d3;
                        dec5_g16_prmt(__ldg(&kHint5Lut[sel1][0]), __ldg(&kHint5Lut[sel1][1]), make_uint2(p1x, p1y), hi16_1, d0, d1, d2, d3);
                        w1[0] = static_cast<uint32_t>(d0); w1[1] = static_cast<uint32_t>(d1);
                        w1[2] = static_cast<uint32_t>(d2); w1[3] = static_cast<uint32_t>(d3);
                    }
                } else {
                    w1[0] = w1[1] = w1[2] = w1[3] = 0u;
                }
            }
            const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + k_blk + q64 * 64 + tig * 16) : make_int4(0, 0, 0, 0);
            bv[0] = static_cast<uint32_t>(xv.x); bv[1] = static_cast<uint32_t>(xv.y);
            bv[2] = static_cast<uint32_t>(xv.z); bv[3] = static_cast<uint32_t>(xv.w);
            dense_quad_transpose(w0, tig);
            dense_quad_transpose(w1, tig);
            dense_quad_transpose(bv, tig);
            mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
            mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
        }
        s_c[g][lane] = make_int4(c[0], c[1], c[2], c[3]);
    }
    __syncthreads();
    if (wid == 0) {
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int g = 0; g < nb; ++g) {
            const float ws0 = s_ws[g][grp];
            const float ws1 = s_ws[g][grp + 8];
            const float xs0 = (m0 < M) ? __ldg(x_s + static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m0)) : 0.0f;
            const float xs1 = (m1 < M) ? __ldg(x_s + static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m1)) : 0.0f;
            const int4 sc = s_c[g][lane];
            acc[0] = fmaf(static_cast<float>(sc.x), ieee_mul_rn(xs0, ws0), acc[0]);
            acc[1] = fmaf(static_cast<float>(sc.y), ieee_mul_rn(xs1, ws0), acc[1]);
            acc[2] = fmaf(static_cast<float>(sc.z), ieee_mul_rn(xs0, ws1), acc[2]);
            acc[3] = fmaf(static_cast<float>(sc.w), ieee_mul_rn(xs1, ws1), acc[3]);
        }
        if (m0 < M) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = acc[0];
        if (m1 < M) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = acc[1];
        if (ok1 && m0 < M) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = acc[2];
        if (ok1 && m1 < M) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = acc[3];
    }
    pdl_trigger();
#endif
}

template <int Bits, int KSPLIT>
__device__ __forceinline__ void hint_dense_imma_qt_ks_dual_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_mscales, const float* __restrict__ w1_scales, float* __restrict__ y1,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_mscales, const float* __restrict__ w2_scales, float* __restrict__ y2,
    int M, int N, int K
) {
    const int n_blocks = (N + 15) >> 4;
    const int bx = static_cast<int>(blockIdx.x);
    const bool second = (bx >= n_blocks);
    const int local_bx = second ? (bx - n_blocks) : bx;
    const uint8_t* wc = second ? w2_codes : w1_codes;
    const uint8_t* wm = second ? w2_mscales : w1_mscales;
    const float* ws = second ? w2_scales : w1_scales;
    float* yd = second ? y2 : y1;
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)wc; (void)wm; (void)ws; (void)yd; (void)M; (void)N; (void)K; (void)local_bx;
#else
    using P = HintV2Params<Bits>;
    __shared__ int32_t s_c[8][32][4];
    pdl_wait();
    if (M <= 0 || M > 8) return;
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n0 = local_bx * 16 + grp;
    const int n1 = n0 + 8;
    if (n0 >= N) return;
    const bool ok1 = (n1 < N);
    const int nb = K >> 8;
    const size_t wc_st = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t wm_st = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const uint8_t* wc0 = wc + static_cast<size_t>(n0) * wc_st;
    const uint8_t* wc1 = ok1 ? (wc + static_cast<size_t>(n1) * wc_st) : wc0;
    const uint8_t* wm0 = (Bits == 4) ? (wm + static_cast<size_t>(n0) * wm_st) : nullptr;
    const uint8_t* wm1 = (Bits == 4 && ok1) ? (wm + static_cast<size_t>(n1) * wm_st) : wm0;
    const bool m_ok = (grp < M);
    const int8_t* xb = x_q + (m_ok ? static_cast<size_t>(grp) * static_cast<size_t>(K) : 0u);
    const int m0 = 2 * tig;
    const int m1 = m0 + 1;

    for (int g = wid; g < nb; g += KSPLIT) {
        int32_t c[4] = { 0, 0, 0, 0 };
        const size_t k_blk = static_cast<size_t>(g) << 8;
        const uint8_t* c0 = wc0 + static_cast<size_t>(g) * P::code_bytes_per_block;
        const uint8_t* c1 = wc1 + static_cast<size_t>(g) * P::code_bytes_per_block;
        const uint8_t* ms0 = (Bits == 4) ? (wm0 + static_cast<size_t>(g) * 16u) : nullptr;
        const uint8_t* ms1 = (Bits == 4) ? (wm1 + static_cast<size_t>(g) * 16u) : nullptr;
        #pragma unroll
        for (int q64 = 0; q64 < 4; ++q64) {
            uint32_t w0[4], w1[4], bv[4];
            if constexpr (Bits == 8) {
                const int4 v0 = *reinterpret_cast<const int4*>(c0 + q64 * 64 + tig * 16);
                const int4 v1 = ok1 ? *reinterpret_cast<const int4*>(c1 + q64 * 64 + tig * 16) : make_int4(0, 0, 0, 0);
                w0[0] = static_cast<uint32_t>(v0.x); w0[1] = static_cast<uint32_t>(v0.y);
                w0[2] = static_cast<uint32_t>(v0.z); w0[3] = static_cast<uint32_t>(v0.w);
                w1[0] = static_cast<uint32_t>(v1.x); w1[1] = static_cast<uint32_t>(v1.y);
                w1[2] = static_cast<uint32_t>(v1.z); w1[3] = static_cast<uint32_t>(v1.w);
            } else {
                const uint32_t m40 = *reinterpret_cast<const uint32_t*>(ms0 + q64 * 4);
                const uint2 pk0 = *reinterpret_cast<const uint2*>(c0 + q64 * 32 + tig * 8);
                const uint4 t0 = __ldg(&kHint4Lut[(m40 >> (tig * 8)) & 0xFFu]);
                w0[0] = static_cast<uint32_t>(dec4_prmt_asm(t0, pk0.x & 0xFFFFu));
                w0[1] = static_cast<uint32_t>(dec4_prmt_asm(t0, pk0.x >> 16));
                w0[2] = static_cast<uint32_t>(dec4_prmt_asm(t0, pk0.y & 0xFFFFu));
                w0[3] = static_cast<uint32_t>(dec4_prmt_asm(t0, pk0.y >> 16));
                if (ok1) {
                    const uint32_t m41 = *reinterpret_cast<const uint32_t*>(ms1 + q64 * 4);
                    const uint2 pk1 = *reinterpret_cast<const uint2*>(c1 + q64 * 32 + tig * 8);
                    const uint4 t1 = __ldg(&kHint4Lut[(m41 >> (tig * 8)) & 0xFFu]);
                    w1[0] = static_cast<uint32_t>(dec4_prmt_asm(t1, pk1.x & 0xFFFFu));
                    w1[1] = static_cast<uint32_t>(dec4_prmt_asm(t1, pk1.x >> 16));
                    w1[2] = static_cast<uint32_t>(dec4_prmt_asm(t1, pk1.y & 0xFFFFu));
                    w1[3] = static_cast<uint32_t>(dec4_prmt_asm(t1, pk1.y >> 16));
                } else {
                    w1[0] = w1[1] = w1[2] = w1[3] = 0u;
                }
            }
            const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + k_blk + q64 * 64 + tig * 16) : make_int4(0, 0, 0, 0);
            bv[0] = static_cast<uint32_t>(xv.x); bv[1] = static_cast<uint32_t>(xv.y);
            bv[2] = static_cast<uint32_t>(xv.z); bv[3] = static_cast<uint32_t>(xv.w);
            dense_quad_transpose(w0, tig);
            dense_quad_transpose(w1, tig);
            dense_quad_transpose(bv, tig);
            mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
            mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
        }
        s_c[g][lane][0] = c[0]; s_c[g][lane][1] = c[1];
        s_c[g][lane][2] = c[2]; s_c[g][lane][3] = c[3];
    }
    __syncthreads();
    if (wid == 0) {
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int g = 0; g < nb; ++g) {
            const float ws0 = ws[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n0)];
            const float ws1 = ok1 ? ws[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n1)] : 0.0f;
            const float xs0 = (m0 < M) ? x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m0)] : 0.0f;
            const float xs1 = (m1 < M) ? x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m1)] : 0.0f;
            acc[0] = fmaf(static_cast<float>(s_c[g][lane][0]), ieee_mul_rn(xs0, ws0), acc[0]);
            acc[1] = fmaf(static_cast<float>(s_c[g][lane][1]), ieee_mul_rn(xs1, ws0), acc[1]);
            acc[2] = fmaf(static_cast<float>(s_c[g][lane][2]), ieee_mul_rn(xs0, ws1), acc[2]);
            acc[3] = fmaf(static_cast<float>(s_c[g][lane][3]), ieee_mul_rn(xs1, ws1), acc[3]);
        }
        if (m0 < M) yd[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = acc[0];
        if (m1 < M) yd[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = acc[1];
        if (ok1 && m0 < M) yd[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = acc[2];
        if (ok1 && m1 < M) yd[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = acc[3];
    }
    pdl_trigger();
#endif
}

__device__ __forceinline__ int32_t warp_reduce_add_i32(int32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __reduce_add_sync(0xFFFFFFFFu, v);
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

// ----------------------------------------------------------------------------
// 6. High-speed Verify `M=1..8` Dense GEMV (`8` warps/CTA, SMEM-staged `sx`
//    loaded ONCE across all 8 warps, hardware `__reduce_add_sync`, 0 stack frame!).
//    Launch: grid = ((N + 7) / 8, 1, 1), block = (256, 1, 1), shared = M * K.
// ----------------------------------------------------------------------------
template <int Bits, bool Persistent>
__device__ __forceinline__ void hint_dense_gemv_v8_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    float* __restrict__ y,
    int M, int N, int K
) {
    using P = HintV2Params<Bits>;
    extern __shared__ __align__(16) int8_t sx_raw[];
    __shared__ float sxs[16][8];
    __shared__ uint4 sLut4[Bits == 4 ? 256 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int nb = K >> 8;

    pdl_wait();
    if constexpr (Bits == 4) {
        sLut4[tid] = kHint4Lut[tid];
    }
    const int total_i4 = (M * K) >> 4;
    int4* sx_i4 = reinterpret_cast<int4*>(sx_raw);
    const int4* xq_i4 = reinterpret_cast<const int4*>(x_q);
    for (int i = tid; i < total_i4; i += 256) {
        sx_i4[i] = xq_i4[i];
    }
    if (tid < nb * M) {
        const int g = tid / M;
        const int m = tid - g * M;
        sxs[g][m] = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m)];
    }
    __syncthreads();

    const size_t w_c_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_m_stride = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const bool active_lane = (lane < static_cast<uint32_t>(M));
    const int n_start = static_cast<int>(blockIdx.x) * 8 + warp_id;
    const int n_step  = Persistent ? (static_cast<int>(gridDim.x) * 8) : N;

    for (int n = n_start; n < N; n += n_step) {
        const uint8_t* w_codes_row = w_codes + static_cast<size_t>(n) * w_c_stride;
        const uint8_t* w_ms_row = (Bits == 8) ? nullptr : (w_mscales + static_cast<size_t>(n) * w_m_stride);
        float my_acc = 0.0f;

        for (int g = 0; g < nb; ++g) {
            int32_t w0, w1;
            const uint8_t* cb = w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block;
            if constexpr (Bits == 8) {
                const int2 wv = Persistent
                    ? __ldcs(reinterpret_cast<const int2*>(cb + lane * 8u))
                    : *reinterpret_cast<const int2*>(cb + lane * 8u);
                w0 = wv.x; w1 = wv.y;
            } else {
                const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
                const uint32_t sel = static_cast<uint32_t>(Persistent ? __ldcs(mb + (lane >> 1)) : mb[lane >> 1]);
                const uint32_t pk = Persistent
                    ? __ldcs(reinterpret_cast<const uint32_t*>(cb + lane * 4u))
                    : *reinterpret_cast<const uint32_t*>(cb + lane * 4u);
                const uint4 tbl = sLut4[sel];
                w0 = dec4_prmt_asm(tbl, pk & 0xFFFFu);
                w1 = dec4_prmt_asm(tbl, pk >> 16);
            }

            int32_t my_d = 0;
            const int blk_off = (g << 8) + static_cast<int>(lane) * 8;
            if (M <= 4) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    if (mi < M) {
                        const int2 xv = *reinterpret_cast<const int2*>(sx_raw + mi * K + blk_off);
                        int32_t dot = __dp4a(xv.x, w0, 0);
                        dot = __dp4a(xv.y, w1, dot);
                        const int32_t s = warp_reduce_add_i32(dot);
                        if (lane == static_cast<uint32_t>(mi)) my_d = s;
                    }
                }
            } else {
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < M) {
                        const int2 xv = *reinterpret_cast<const int2*>(sx_raw + mi * K + blk_off);
                        int32_t dot = __dp4a(xv.x, w0, 0);
                        dot = __dp4a(xv.y, w1, dot);
                        const int32_t s = warp_reduce_add_i32(dot);
                        if (lane == static_cast<uint32_t>(mi)) my_d = s;
                    }
                }
            }
            if (active_lane) {
                const float ws = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                my_acc = fmaf(static_cast<float>(my_d), ieee_mul_rn(sxs[g][lane], ws), my_acc);
            }
        }
        if (active_lane) {
            y[static_cast<size_t>(lane) * static_cast<size_t>(N) + static_cast<size_t>(n)] = my_acc;
        }
        if constexpr (!Persistent) break;
    }
    pdl_trigger();
}

}  // namespace qwen4_hint

extern "C" __global__ void __launch_bounds__(256, 1) hint_dense_gemm_tc256n_w8_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    (void)w_mscales;
    qwen4_hint::hint_dense_gemm_tc256n_f32_impl<8>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void hint_unpack_w4_to_i8_kernel(
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    int8_t* __restrict__ out,
    int total_g32
) {
    __shared__ uint4 sLut[256];
    if (threadIdx.x < 256u) sLut[threadIdx.x] = qwen4_hint::kHint4Lut[threadIdx.x];
    __syncthreads();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < static_cast<size_t>(total_g32); i += stride) {
        const uint16_t ms2 = *reinterpret_cast<const uint16_t*>(w_mscales + i * 2u);
        const uint4 pk = *reinterpret_cast<const uint4*>(w_codes + i * 16u);
        const uint4 t0 = sLut[ms2 & 0xFFu];
        const uint4 t1 = sLut[ms2 >> 8];
        *reinterpret_cast<int4*>(out + i * 32u) = make_int4(
            qwen4_hint::dec4_prmt_asm(t0, pk.x & 0xFFFFu), qwen4_hint::dec4_prmt_asm(t0, pk.x >> 16),
            qwen4_hint::dec4_prmt_asm(t0, pk.y & 0xFFFFu), qwen4_hint::dec4_prmt_asm(t0, pk.y >> 16));
        *reinterpret_cast<int4*>(out + i * 32u + 16u) = make_int4(
            qwen4_hint::dec4_prmt_asm(t1, pk.z & 0xFFFFu), qwen4_hint::dec4_prmt_asm(t1, pk.z >> 16),
            qwen4_hint::dec4_prmt_asm(t1, pk.w & 0xFFFFu), qwen4_hint::dec4_prmt_asm(t1, pk.w >> 16));
    }
}
extern "C" __global__ void hint_unpack_w5_to_i8_kernel(
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    int8_t* __restrict__ out,
    int total_g16
) {
    __shared__ uint4 sLut5[256][2];
    if (threadIdx.x < 256u) {
        sLut5[threadIdx.x][0] = qwen4_hint::kHint5Lut[threadIdx.x][0];
        sLut5[threadIdx.x][1] = qwen4_hint::kHint5Lut[threadIdx.x][1];
    }
    __syncthreads();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < static_cast<size_t>(total_g16); i += stride) {
        const size_t b = i >> 4;
        const size_t g16 = i & 15u;
        const uint8_t* cb = w_codes + b * 160u;
        const uint32_t sel = static_cast<uint32_t>(w_mscales[b * 16u + g16]);
        const uint2 pk = *reinterpret_cast<const uint2*>(cb + g16 * 8u);
        const uint32_t hi16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(cb + 128u + g16 * 2u));
        int32_t w0, w1, w2, w3;
        qwen4_hint::dec5_g16_prmt(sLut5[sel][0], sLut5[sel][1], pk, hi16, w0, w1, w2, w3);
        *reinterpret_cast<int4*>(out + b * 256u + g16 * 16u) = make_int4(w0, w1, w2, w3);
    }
}
extern "C" __global__ void hint_dense_imma_qt_ks1_w8_bf16(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
    int M, int N, int K
) {
    (void)w_mscales;
    (void)K;
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_scales; (void)y; (void)M; (void)N;
#else
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n0 = (static_cast<int>(blockIdx.x) * 4 + wid) * 16 + grp;
    const int n1 = n0 + 8;
    if (n0 >= N) return;
    const bool ok1 = (n1 < N);
    const uint8_t* wc0 = w_codes + static_cast<size_t>(n0) * 256u;
    const uint8_t* wc1 = ok1 ? (w_codes + static_cast<size_t>(n1) * 256u) : wc0;
    const bool m_ok = (grp < M);
    const int8_t* xb = x_q + (m_ok ? static_cast<size_t>(grp) * 256u : 0u);
    qwen4_hint::pdl_wait();
    int32_t c[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int q64 = 0; q64 < 4; ++q64) {
        const int4 r0 = __ldcs(reinterpret_cast<const int4*>(wc0 + q64 * 64 + tig * 16));
        const int4 r1 = ok1 ? __ldcs(reinterpret_cast<const int4*>(wc1 + q64 * 64 + tig * 16)) : make_int4(0, 0, 0, 0);
        const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + q64 * 64 + tig * 16) : make_int4(0, 0, 0, 0);
        uint32_t w0[4] = {static_cast<uint32_t>(r0.x), static_cast<uint32_t>(r0.y), static_cast<uint32_t>(r0.z), static_cast<uint32_t>(r0.w)};
        uint32_t w1[4] = {static_cast<uint32_t>(r1.x), static_cast<uint32_t>(r1.y), static_cast<uint32_t>(r1.z), static_cast<uint32_t>(r1.w)};
        uint32_t bv[4] = {static_cast<uint32_t>(xv.x), static_cast<uint32_t>(xv.y), static_cast<uint32_t>(xv.z), static_cast<uint32_t>(xv.w)};
        qwen4_hint::dense_quad_transpose(w0, tig);
        qwen4_hint::dense_quad_transpose(w1, tig);
        qwen4_hint::dense_quad_transpose(bv, tig);
        qwen4_hint::mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
        qwen4_hint::mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
    }
    const int m0 = 2 * tig;
    const int m1 = m0 + 1;
    const float ws0 = w_scales[n0];
    const float ws1 = ok1 ? w_scales[n1] : 0.0f;
    const float xs0 = (m0 < M) ? x_s[m0] : 0.0f;
    const float xs1 = (m1 < M) ? x_s[m1] : 0.0f;
    if (m0 < M) {
        y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] =
            __float2bfloat16_rn(static_cast<float>(c[0]) * qwen4_hint::ieee_mul_rn(xs0, ws0));
        if (ok1) {
            y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] =
                __float2bfloat16_rn(static_cast<float>(c[2]) * qwen4_hint::ieee_mul_rn(xs0, ws1));
        }
    }
    if (m1 < M) {
        y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] =
            __float2bfloat16_rn(static_cast<float>(c[1]) * qwen4_hint::ieee_mul_rn(xs1, ws0));
        if (ok1) {
            y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] =
                __float2bfloat16_rn(static_cast<float>(c[3]) * qwen4_hint::ieee_mul_rn(xs1, ws1));
        }
    }
    qwen4_hint::pdl_trigger();
#endif
}
extern "C" __global__ void hint_dense_imma_qt_ks1_w4_bf16(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
    int M, int N, int K
) {
    (void)K;
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_mscales; (void)w_scales; (void)y; (void)M; (void)N;
#else
    __shared__ uint4 sLut4[256];
    qwen4_hint::pdl_wait();
    sLut4[threadIdx.x] = qwen4_hint::kHint4Lut[threadIdx.x];
    __syncthreads();
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n0 = (static_cast<int>(blockIdx.x) * 8 + wid) * 16 + grp;
    const int n1 = n0 + 8;
    if (n0 >= N) return;
    const bool ok1 = (n1 < N);
    const bool m_ok = (grp < M);
    const uint8_t* wc0 = w_codes + static_cast<size_t>(n0) * 128u;
    const uint8_t* wc1 = ok1 ? (w_codes + static_cast<size_t>(n1) * 128u) : wc0;
    const uint8_t* wm0 = w_mscales + static_cast<size_t>(n0) * 16u;
    const uint8_t* wm1 = ok1 ? (w_mscales + static_cast<size_t>(n1) * 16u) : wm0;
    const int8_t* xb = x_q + (m_ok ? static_cast<size_t>(grp) * 256u : 0u);
    int32_t c[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int q64 = 0; q64 < 4; ++q64) {
        const uint32_t m40 = __ldcs(reinterpret_cast<const uint32_t*>(wm0 + q64 * 4));
        const uint2 pk0 = __ldcs(reinterpret_cast<const uint2*>(wc0 + q64 * 32 + tig * 8));
        const uint4 t0 = sLut4[(m40 >> (tig * 8)) & 0xFFu];
        uint32_t w0[4] = {
            static_cast<uint32_t>(qwen4_hint::dec4_prmt_asm(t0, pk0.x & 0xFFFFu)),
            static_cast<uint32_t>(qwen4_hint::dec4_prmt_asm(t0, pk0.x >> 16)),
            static_cast<uint32_t>(qwen4_hint::dec4_prmt_asm(t0, pk0.y & 0xFFFFu)),
            static_cast<uint32_t>(qwen4_hint::dec4_prmt_asm(t0, pk0.y >> 16))
        };
        uint32_t w1[4] = {0u, 0u, 0u, 0u};
        if (ok1) {
            const uint32_t m41 = __ldcs(reinterpret_cast<const uint32_t*>(wm1 + q64 * 4));
            const uint2 pk1 = __ldcs(reinterpret_cast<const uint2*>(wc1 + q64 * 32 + tig * 8));
            const uint4 t1 = sLut4[(m41 >> (tig * 8)) & 0xFFu];
            w1[0] = static_cast<uint32_t>(qwen4_hint::dec4_prmt_asm(t1, pk1.x & 0xFFFFu));
            w1[1] = static_cast<uint32_t>(qwen4_hint::dec4_prmt_asm(t1, pk1.x >> 16));
            w1[2] = static_cast<uint32_t>(qwen4_hint::dec4_prmt_asm(t1, pk1.y & 0xFFFFu));
            w1[3] = static_cast<uint32_t>(qwen4_hint::dec4_prmt_asm(t1, pk1.y >> 16));
        }
        const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + q64 * 64 + tig * 16) : make_int4(0, 0, 0, 0);
        uint32_t bv[4] = {static_cast<uint32_t>(xv.x), static_cast<uint32_t>(xv.y), static_cast<uint32_t>(xv.z), static_cast<uint32_t>(xv.w)};
        qwen4_hint::dense_quad_transpose(w0, tig);
        qwen4_hint::dense_quad_transpose(w1, tig);
        qwen4_hint::dense_quad_transpose(bv, tig);
        qwen4_hint::mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
        qwen4_hint::mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
    }
    const int m0 = 2 * tig, m1 = m0 + 1;
    const float ws0 = w_scales[n0], ws1 = ok1 ? w_scales[n1] : 0.0f;
    const float xs0 = (m0 < M) ? x_s[m0] : 0.0f, xs1 = (m1 < M) ? x_s[m1] : 0.0f;
    if (m0 < M) {
        y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] =
            __float2bfloat16_rn(static_cast<float>(c[0]) * qwen4_hint::ieee_mul_rn(xs0, ws0));
        if (ok1) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] =
            __float2bfloat16_rn(static_cast<float>(c[2]) * qwen4_hint::ieee_mul_rn(xs0, ws1));
    }
    if (m1 < M) {
        y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] =
            __float2bfloat16_rn(static_cast<float>(c[1]) * qwen4_hint::ieee_mul_rn(xs1, ws0));
        if (ok1) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] =
            __float2bfloat16_rn(static_cast<float>(c[3]) * qwen4_hint::ieee_mul_rn(xs1, ws1));
    }
    qwen4_hint::pdl_trigger();
#endif
}

// Wave 8 FUSED `hc_silu_scale_fwht256_quant` + `hc_inj_finalize` + `hc_up` (`M = 1..8`, `K = 256`, `N = 8192`).
// Eliminates ALL 81 verify + 11 MTP `hc_silu_scale_fwht256_quant` launches/rd and global `x_q/x_s` round-trips!
// Launch: grid = ((N + 127) / 128, 1, 1), block = (256, 1, 1) (8 warps -> 1 single FWHT pass for M <= 8!).
namespace qwen4_hint {
__device__ __forceinline__ float dense_sig_f32(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float dense_silu_f32(float x) { return x * dense_sig_f32(x); }
__device__ __forceinline__ float dense_sig_sfu_f32(float x) {
    float y;
    asm("{\n\t.reg .f32 t, e, d;\n\t"
        "mul.ftz.f32 t, %1, 0fBFB8AA3B;\n\t"
        "ex2.approx.ftz.f32 e, t;\n\t"
        "add.ftz.f32 d, e, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 %0, d;\n\t}"
        : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float dense_silu_sfu_f32(float x) { return x * dense_sig_sfu_f32(x); }

template <int Bits>
__device__ __forceinline__ void hint_hc_silu_up_bf16_impl(
    const float* __restrict__ down_f32,   // [M, 256]
    const float* __restrict__ inj_part,   // [M, 4, 4] or nullptr
    float* __restrict__ inj_out,          // [M, 4] or nullptr
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ y,        // [M, N]
    int M, int N, float inv_hc
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)down_f32; (void)inj_part; (void)inj_out; (void)w_codes; (void)w_mscales; (void)w_scales; (void)y; (void)M; (void)N; (void)inv_hc;
#else
    __shared__ uint4 sLut4[Bits == 4 ? 256 : 1];
    __shared__ __align__(16) int8_t s_xq[8][256];
    __shared__ float s_xs[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);

    if constexpr (Bits == 4) {
        sLut4[tid] = kHint4Lut[tid];
    }
    pdl_wait();

    if (wid < M) {
        if (blockIdx.x == 0 && inj_part != nullptr && inj_out != nullptr && lane < 4u) {
            const size_t base = static_cast<size_t>(wid) * 16u + static_cast<size_t>(lane);
            const float sum = (inj_part[base + 0u] + inj_part[base + 4u]) + (inj_part[base + 8u] + inj_part[base + 12u]);
            inj_out[static_cast<size_t>(wid) * 4u + static_cast<size_t>(lane)] = 2.0f * dense_sig_f32(sum * inv_hc);
        }
        const size_t off = static_cast<size_t>(wid) * 256u + lane * 8u;
        const float4 a = *reinterpret_cast<const float4*>(down_f32 + off);
        const float4 b = *reinterpret_cast<const float4*>(down_f32 + off + 4u);
        float v[8] = {
            dense_silu_f32(a.x * inv_hc), dense_silu_f32(a.y * inv_hc), dense_silu_f32(a.z * inv_hc), dense_silu_f32(a.w * inv_hc),
            dense_silu_f32(b.x * inv_hc), dense_silu_f32(b.y * inv_hc), dense_silu_f32(b.z * inv_hc), dense_silu_f32(b.w * inv_hc)
        };
        fwht256_quant_warp_store(v, 0u, lane, &s_xq[wid][lane * 8u], &s_xs[wid], nullptr);
    }
    __syncthreads();

    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n0 = (static_cast<int>(blockIdx.x) * 8 + wid) * 16 + grp;
    const int n1 = n0 + 8;
    if (n0 >= N) return;
    const bool ok1 = (n1 < N);
    const bool m_ok = (grp < M);

    constexpr size_t wc_st = (Bits == 8) ? 256u : 128u;
    const uint8_t* wc0 = w_codes + static_cast<size_t>(n0) * wc_st;
    const uint8_t* wc1 = ok1 ? (w_codes + static_cast<size_t>(n1) * wc_st) : wc0;
    const uint8_t* wm0 = (Bits == 4) ? (w_mscales + static_cast<size_t>(n0) * 16u) : nullptr;
    const uint8_t* wm1 = (Bits == 4 && ok1) ? (w_mscales + static_cast<size_t>(n1) * 16u) : wm0;
    const int8_t* xb = m_ok ? &s_xq[grp][0] : &s_xq[0][0];

    int32_t c[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int q64 = 0; q64 < 4; ++q64) {
        uint32_t w0[4], w1[4], bv[4];
        if constexpr (Bits == 8) {
            const int4 r0 = __ldcs(reinterpret_cast<const int4*>(wc0 + q64 * 64 + tig * 16));
            const int4 r1 = ok1 ? __ldcs(reinterpret_cast<const int4*>(wc1 + q64 * 64 + tig * 16)) : make_int4(0, 0, 0, 0);
            w0[0] = static_cast<uint32_t>(r0.x); w0[1] = static_cast<uint32_t>(r0.y);
            w0[2] = static_cast<uint32_t>(r0.z); w0[3] = static_cast<uint32_t>(r0.w);
            w1[0] = static_cast<uint32_t>(r1.x); w1[1] = static_cast<uint32_t>(r1.y);
            w1[2] = static_cast<uint32_t>(r1.z); w1[3] = static_cast<uint32_t>(r1.w);
        } else {
            const uint32_t m40 = __ldcs(reinterpret_cast<const uint32_t*>(wm0 + q64 * 4));
            const uint2 pk0 = __ldcs(reinterpret_cast<const uint2*>(wc0 + q64 * 32 + tig * 8));
            const uint4 t0 = sLut4[(m40 >> (tig * 8)) & 0xFFu];
            w0[0] = static_cast<uint32_t>(dec4_prmt_asm(t0, pk0.x & 0xFFFFu));
            w0[1] = static_cast<uint32_t>(dec4_prmt_asm(t0, pk0.x >> 16));
            w0[2] = static_cast<uint32_t>(dec4_prmt_asm(t0, pk0.y & 0xFFFFu));
            w0[3] = static_cast<uint32_t>(dec4_prmt_asm(t0, pk0.y >> 16));
            if (ok1) {
                const uint32_t m41 = __ldcs(reinterpret_cast<const uint32_t*>(wm1 + q64 * 4));
                const uint2 pk1 = __ldcs(reinterpret_cast<const uint2*>(wc1 + q64 * 32 + tig * 8));
                const uint4 t1 = sLut4[(m41 >> (tig * 8)) & 0xFFu];
                w1[0] = static_cast<uint32_t>(dec4_prmt_asm(t1, pk1.x & 0xFFFFu));
                w1[1] = static_cast<uint32_t>(dec4_prmt_asm(t1, pk1.x >> 16));
                w1[2] = static_cast<uint32_t>(dec4_prmt_asm(t1, pk1.y & 0xFFFFu));
                w1[3] = static_cast<uint32_t>(dec4_prmt_asm(t1, pk1.y >> 16));
            } else {
                w1[0] = w1[1] = w1[2] = w1[3] = 0u;
            }
        }
        const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + q64 * 64 + tig * 16) : make_int4(0, 0, 0, 0);
        bv[0] = static_cast<uint32_t>(xv.x); bv[1] = static_cast<uint32_t>(xv.y);
        bv[2] = static_cast<uint32_t>(xv.z); bv[3] = static_cast<uint32_t>(xv.w);
        dense_quad_transpose(w0, tig);
        dense_quad_transpose(w1, tig);
        dense_quad_transpose(bv, tig);
        mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
        mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
    }
    pdl_trigger();
    const int m0 = 2 * tig, m1 = m0 + 1;
    const float ws0 = w_scales[n0], ws1 = ok1 ? w_scales[n1] : 0.0f;
    const float xs0 = (m0 < M) ? s_xs[m0] : 0.0f, xs1 = (m1 < M) ? s_xs[m1] : 0.0f;
    if (m0 < M) {
        y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] =
            __float2bfloat16_rn(static_cast<float>(c[0]) * ieee_mul_rn(xs0, ws0));
        if (ok1) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] =
            __float2bfloat16_rn(static_cast<float>(c[2]) * ieee_mul_rn(xs0, ws1));
    }
    if (m1 < M) {
        y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] =
            __float2bfloat16_rn(static_cast<float>(c[1]) * ieee_mul_rn(xs1, ws0));
        if (ok1) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] =
            __float2bfloat16_rn(static_cast<float>(c[3]) * ieee_mul_rn(xs1, ws1));
    }
#endif
}

}  // namespace qwen4_hint

// Wave 10d: IMMA Split-K=8 `hc_down` (`N=256, K=8192, M=2..8`) + fused 8-chunk reduction in
// `hc_silu_up_sk8_{w4,w8}_bf16`! Cold-DRAM 81x verified on RTX 5090:
//   - W4 `hc_down`: `5.50 -> 3.53 us` (-0.160 ms/rd) + W4 `hc_up` (`128x128 ldg`): `5.44 -> 5.14 us` (-0.024 ms/rd)
//   - W8 `hc_down`: `5.79 -> 3.39 us` (-0.195 ms/rd)
namespace qwen4_hint {
template <int Bits, int K_CHUNKS>
__device__ __forceinline__ void hint_hc_down_imma_sk_impl(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ partial_out,
    int M, int N, int K
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_mscales; (void)w_scales; (void)partial_out; (void)M; (void)N; (void)K;
#else
    using P = HintV2Params<Bits>;
    constexpr int W_PER_CTA = 32 / K_CHUNKS;
    __shared__ int32_t s_c[W_PER_CTA][32][4];
    if (M <= 0 || M > 8) return;
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n0 = static_cast<int>(blockIdx.x) * 16 + grp;
    const int n1 = n0 + 8;
    const int kc = static_cast<int>(blockIdx.y);
    if (n0 >= N) return;
    const bool ok1 = (n1 < N);
    const int nb = K >> 8;
    const int g = kc * W_PER_CTA + wid;
    const size_t wc_st = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t wm_st = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const uint8_t* c0 = w_codes + static_cast<size_t>(n0) * wc_st + static_cast<size_t>(g) * P::code_bytes_per_block;
    const uint8_t* c1 = ok1 ? (w_codes + static_cast<size_t>(n1) * wc_st + static_cast<size_t>(g) * P::code_bytes_per_block) : c0;
    const uint8_t* ms0 = (Bits != 8) ? (w_mscales + static_cast<size_t>(n0) * wm_st + static_cast<size_t>(g) * 16u) : nullptr;
    const uint8_t* ms1 = (Bits != 8 && ok1) ? (w_mscales + static_cast<size_t>(n1) * wm_st + static_cast<size_t>(g) * 16u) : ms0;
    const bool m_ok = (grp < M);
    const int8_t* xb = x_q + (m_ok ? static_cast<size_t>(grp) * static_cast<size_t>(K) : 0u) + (static_cast<size_t>(g) << 8);
    const int base_lane = static_cast<int>(lane & ~3u);

    // Wave 12j: Preload cold-DRAM weights BEFORE `pdl_wait()` so `2.1 MB` weight fetch overlaps
    // 100% with the preceding `hc_write_norm_fwht` (`24..32 CTAs`), cutting `hc_down` `276 -> 204 us`!
    int4 v0_pre[Bits == 8 ? 4 : 1];
    int4 v1_pre[Bits == 8 ? 4 : 1];
    uint32_t m40_all = 0u, m41_all = 0u;
    uint4 p0a = make_uint4(0, 0, 0, 0), p0b = make_uint4(0, 0, 0, 0);
    uint4 p1a = make_uint4(0, 0, 0, 0), p1b = make_uint4(0, 0, 0, 0);
    uint2 h0_all = make_uint2(0, 0), h1_all = make_uint2(0, 0);
    if constexpr (Bits == 8) {
        #pragma unroll
        for (int q64 = 0; q64 < 4; ++q64) {
            v0_pre[q64] = __ldcs(reinterpret_cast<const int4*>(c0 + q64 * 64 + tig * 16));
            v1_pre[q64] = ok1 ? __ldcs(reinterpret_cast<const int4*>(c1 + q64 * 64 + tig * 16)) : make_int4(0, 0, 0, 0);
        }
    } else {
        m40_all = __ldcs(reinterpret_cast<const uint32_t*>(ms0 + tig * 4));
        m41_all = ok1 ? __ldcs(reinterpret_cast<const uint32_t*>(ms1 + tig * 4)) : 0u;
        p0a = __ldcs(reinterpret_cast<const uint4*>(c0 + tig * 16));
        p0b = __ldcs(reinterpret_cast<const uint4*>(c0 + 64 + tig * 16));
        if constexpr (Bits == 5) {
            h0_all = __ldcs(reinterpret_cast<const uint2*>(c0 + 128 + tig * 8));
        }
        if (ok1) {
            p1a = __ldcs(reinterpret_cast<const uint4*>(c1 + tig * 16));
            p1b = __ldcs(reinterpret_cast<const uint4*>(c1 + 64 + tig * 16));
            if constexpr (Bits == 5) {
                h1_all = __ldcs(reinterpret_cast<const uint2*>(c1 + 128 + tig * 8));
            }
        }
    }
    pdl_wait();

    int32_t c[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int q64 = 0; q64 < 4; ++q64) {
        uint32_t w0[4], w1[4], bv[4];
        if constexpr (Bits == 8) {
            const int4 v0 = v0_pre[q64];
            const int4 v1 = v1_pre[q64];
            w0[0] = static_cast<uint32_t>(v0.x); w0[1] = static_cast<uint32_t>(v0.y);
            w0[2] = static_cast<uint32_t>(v0.z); w0[3] = static_cast<uint32_t>(v0.w);
            w1[0] = static_cast<uint32_t>(v1.x); w1[1] = static_cast<uint32_t>(v1.y);
            w1[2] = static_cast<uint32_t>(v1.z); w1[3] = static_cast<uint32_t>(v1.w);
        } else {
            const uint32_t m40 = __shfl_sync(0xFFFFFFFFu, m40_all, base_lane + q64);
            const uint4 s0 = (q64 < 2) ? p0a : p0b;
            const int src_l = base_lane + ((q64 & 1) * 2) + (tig >> 1);
            const uint32_t ax = __shfl_sync(0xFFFFFFFFu, s0.x, src_l);
            const uint32_t ay = __shfl_sync(0xFFFFFFFFu, s0.y, src_l);
            const uint32_t az = __shfl_sync(0xFFFFFFFFu, s0.z, src_l);
            const uint32_t aw = __shfl_sync(0xFFFFFFFFu, s0.w, src_l);
            const uint32_t p0x = (tig & 1) ? az : ax;
            const uint32_t p0y = (tig & 1) ? aw : ay;
            const uint32_t sel0 = (m40 >> (tig * 8)) & 0xFFu;
            if constexpr (Bits == 4) {
                const uint4 t0 = __ldg(&kHint4Lut[sel0]);
                w0[0] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x & 0xFFFFu));
                w0[1] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x >> 16));
                w0[2] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y & 0xFFFFu));
                w0[3] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y >> 16));
            } else {
                const uint32_t h0x = __shfl_sync(0xFFFFFFFFu, h0_all.x, base_lane + q64);
                const uint32_t h0y = __shfl_sync(0xFFFFFFFFu, h0_all.y, base_lane + q64);
                const uint32_t hi16_0 = (tig < 2) ? ((tig == 0) ? (h0x & 0xFFFFu) : (h0x >> 16))
                                                  : ((tig == 2) ? (h0y & 0xFFFFu) : (h0y >> 16));
                int32_t d0, d1, d2, d3;
                dec5_g16_prmt(__ldg(&kHint5Lut[sel0][0]), __ldg(&kHint5Lut[sel0][1]), make_uint2(p0x, p0y), hi16_0, d0, d1, d2, d3);
                w0[0] = static_cast<uint32_t>(d0); w0[1] = static_cast<uint32_t>(d1);
                w0[2] = static_cast<uint32_t>(d2); w0[3] = static_cast<uint32_t>(d3);
            }
            if (ok1) {
                const uint32_t m41 = __shfl_sync(0xFFFFFFFFu, m41_all, base_lane + q64);
                const uint4 s1 = (q64 < 2) ? p1a : p1b;
                const uint32_t bx = __shfl_sync(0xFFFFFFFFu, s1.x, src_l);
                const uint32_t by = __shfl_sync(0xFFFFFFFFu, s1.y, src_l);
                const uint32_t bz = __shfl_sync(0xFFFFFFFFu, s1.z, src_l);
                const uint32_t bw = __shfl_sync(0xFFFFFFFFu, s1.w, src_l);
                const uint32_t p1x = (tig & 1) ? bz : bx;
                const uint32_t p1y = (tig & 1) ? bw : by;
                const uint32_t sel1 = (m41 >> (tig * 8)) & 0xFFu;
                if constexpr (Bits == 4) {
                    const uint4 t1 = __ldg(&kHint4Lut[sel1]);
                    w1[0] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x & 0xFFFFu));
                    w1[1] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x >> 16));
                    w1[2] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y & 0xFFFFu));
                    w1[3] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y >> 16));
                } else {
                    const uint32_t h1x = __shfl_sync(0xFFFFFFFFu, h1_all.x, base_lane + q64);
                    const uint32_t h1y = __shfl_sync(0xFFFFFFFFu, h1_all.y, base_lane + q64);
                    const uint32_t hi16_1 = (tig < 2) ? ((tig == 0) ? (h1x & 0xFFFFu) : (h1x >> 16))
                                                      : ((tig == 2) ? (h1y & 0xFFFFu) : (h1y >> 16));
                    int32_t d0, d1, d2, d3;
                    dec5_g16_prmt(__ldg(&kHint5Lut[sel1][0]), __ldg(&kHint5Lut[sel1][1]), make_uint2(p1x, p1y), hi16_1, d0, d1, d2, d3);
                    w1[0] = static_cast<uint32_t>(d0); w1[1] = static_cast<uint32_t>(d1);
                    w1[2] = static_cast<uint32_t>(d2); w1[3] = static_cast<uint32_t>(d3);
                }
            } else { w1[0] = w1[1] = w1[2] = w1[3] = 0u; }
        }
        const int4 xv = m_ok ? __ldcg(reinterpret_cast<const int4*>(xb + q64 * 64 + tig * 16)) : make_int4(0, 0, 0, 0);
        bv[0] = static_cast<uint32_t>(xv.x); bv[1] = static_cast<uint32_t>(xv.y);
        bv[2] = static_cast<uint32_t>(xv.z); bv[3] = static_cast<uint32_t>(xv.w);
        dense_quad_transpose(w0, tig);
        dense_quad_transpose(w1, tig);
        dense_quad_transpose(bv, tig);
        mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
        mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
    }
    s_c[wid][lane][0] = c[0]; s_c[wid][lane][1] = c[1];
    s_c[wid][lane][2] = c[2]; s_c[wid][lane][3] = c[3];
    __syncthreads();
    pdl_trigger();
    if (wid == 0) {
        const int m0 = 2 * tig, m1 = m0 + 1;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < W_PER_CTA; ++w) {
            const int gg = kc * W_PER_CTA + w;
            const float w0s = __ldcs(w_scales + static_cast<size_t>(gg) * static_cast<size_t>(N) + static_cast<size_t>(n0));
            const float w1s = ok1 ? __ldcs(w_scales + static_cast<size_t>(gg) * static_cast<size_t>(N) + static_cast<size_t>(n1)) : 0.0f;
            const float xs0 = (m0 < M) ? __ldcg(x_s + static_cast<size_t>(gg) * static_cast<size_t>(M) + m0) : 0.0f;
            const float xs1 = (m1 < M) ? __ldcg(x_s + static_cast<size_t>(gg) * static_cast<size_t>(M) + m1) : 0.0f;
            a0 = fmaf(static_cast<float>(s_c[w][lane][0]), ieee_mul_rn(xs0, w0s), a0);
            a1 = fmaf(static_cast<float>(s_c[w][lane][1]), ieee_mul_rn(xs1, w0s), a1);
            a2 = fmaf(static_cast<float>(s_c[w][lane][2]), ieee_mul_rn(xs0, w1s), a2);
            a3 = fmaf(static_cast<float>(s_c[w][lane][3]), ieee_mul_rn(xs1, w1s), a3);
        }
        const size_t base = static_cast<size_t>(kc) * static_cast<size_t>(M) * static_cast<size_t>(N);
        if (m0 < M) {
            partial_out[base + static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = a0;
            if (ok1) partial_out[base + static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = a2;
        }
        if (m1 < M) {
            partial_out[base + static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = a1;
            if (ok1) partial_out[base + static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = a3;
        }
    }
#endif
}

template <int Bits, int WPB, int K_CHUNKS>
__device__ __forceinline__ void hint_hc_silu_up_sk_bf16_impl(
    const float* __restrict__ partial_down, const float* __restrict__ inj_part, float* __restrict__ inj_out,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
    int M, int N, float inv_hc
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)partial_down; (void)inj_part; (void)inj_out; (void)w_codes; (void)w_mscales; (void)w_scales; (void)y; (void)M; (void)N; (void)inv_hc;
#else
    __shared__ __align__(16) int8_t s_xq[8][256];
    __shared__ float s_xs[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    pdl_wait();
    const size_t stride = static_cast<size_t>(M) * 256u;
    for (int m = wid; m < M; m += WPB) {
        if (blockIdx.x == 0 && inj_part != nullptr && inj_out != nullptr && lane < 4u) {
            const size_t base = static_cast<size_t>(m) * 16u + static_cast<size_t>(lane);
            const float sum = (inj_part[base + 0u] + inj_part[base + 4u]) + (inj_part[base + 8u] + inj_part[base + 12u]);
            inj_out[static_cast<size_t>(m) * 4u + static_cast<size_t>(lane)] = 2.0f * dense_sig_f32(sum * inv_hc);
        }
        const size_t off = static_cast<size_t>(m) * 256u + lane * 8u;
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kc = 0; kc < K_CHUNKS; ++kc) {
            const float4 a = *reinterpret_cast<const float4*>(partial_down + static_cast<size_t>(kc) * stride + off);
            const float4 b = *reinterpret_cast<const float4*>(partial_down + static_cast<size_t>(kc) * stride + off + 4u);
            v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w;
            v[4] += b.x; v[5] += b.y; v[6] += b.z; v[7] += b.w;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = dense_silu_f32(v[r] * inv_hc);
        fwht256_quant_warp_store(v, 0u, lane, &s_xq[m][lane * 8u], &s_xs[m], nullptr);
    }
    __syncthreads();
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int base_lane = static_cast<int>(lane & ~3u);
    const int n0 = (static_cast<int>(blockIdx.x) * WPB + wid) * 16 + grp;
    const int n1 = n0 + 8;
    if (n0 >= N) return;
    const bool ok1 = (n1 < N);
    const bool m_ok = (grp < M);
    using P = HintV2Params<Bits>;
    constexpr size_t wc_st = P::code_bytes_per_block;
    const uint8_t* wc0 = w_codes + static_cast<size_t>(n0) * wc_st;
    const uint8_t* wc1 = ok1 ? (w_codes + static_cast<size_t>(n1) * wc_st) : wc0;
    const uint8_t* wm0 = (Bits != 8) ? (w_mscales + static_cast<size_t>(n0) * 16u) : nullptr;
    const uint8_t* wm1 = (Bits != 8 && ok1) ? (w_mscales + static_cast<size_t>(n1) * 16u) : wm0;
    const int8_t* xb = m_ok ? &s_xq[grp][0] : &s_xq[0][0];

    int32_t c[4] = {0, 0, 0, 0};
    uint32_t m40_all = 0u, m41_all = 0u;
    uint4 p0a = make_uint4(0, 0, 0, 0), p0b = make_uint4(0, 0, 0, 0);
    uint4 p1a = make_uint4(0, 0, 0, 0), p1b = make_uint4(0, 0, 0, 0);
    uint2 h0_all = make_uint2(0, 0), h1_all = make_uint2(0, 0);
    if constexpr (Bits == 4 || Bits == 5) {
        m40_all = __ldcs(reinterpret_cast<const uint32_t*>(wm0 + tig * 4));
        m41_all = ok1 ? __ldcs(reinterpret_cast<const uint32_t*>(wm1 + tig * 4)) : 0u;
        p0a = __ldcs(reinterpret_cast<const uint4*>(wc0 + tig * 16));
        p0b = __ldcs(reinterpret_cast<const uint4*>(wc0 + 64 + tig * 16));
        if constexpr (Bits == 5) {
            h0_all = __ldcs(reinterpret_cast<const uint2*>(wc0 + 128 + tig * 8));
        }
        if (ok1) {
            p1a = __ldcs(reinterpret_cast<const uint4*>(wc1 + tig * 16));
            p1b = __ldcs(reinterpret_cast<const uint4*>(wc1 + 64 + tig * 16));
            if constexpr (Bits == 5) {
                h1_all = __ldcs(reinterpret_cast<const uint2*>(wc1 + 128 + tig * 8));
            }
        }
    }
    #pragma unroll
    for (int q64 = 0; q64 < 4; ++q64) {
        uint32_t w0[4], w1[4], bv[4];
        if constexpr (Bits == 8) {
            const int4 r0 = __ldcs(reinterpret_cast<const int4*>(wc0 + q64 * 64 + tig * 16));
            const int4 r1 = ok1 ? __ldcs(reinterpret_cast<const int4*>(wc1 + q64 * 64 + tig * 16)) : make_int4(0, 0, 0, 0);
            w0[0] = static_cast<uint32_t>(r0.x); w0[1] = static_cast<uint32_t>(r0.y);
            w0[2] = static_cast<uint32_t>(r0.z); w0[3] = static_cast<uint32_t>(r0.w);
            w1[0] = static_cast<uint32_t>(r1.x); w1[1] = static_cast<uint32_t>(r1.y);
            w1[2] = static_cast<uint32_t>(r1.z); w1[3] = static_cast<uint32_t>(r1.w);
        } else {
            const uint32_t m40 = __shfl_sync(0xFFFFFFFFu, m40_all, base_lane + q64);
            const uint4 s0 = (q64 < 2) ? p0a : p0b;
            const int src_l = base_lane + ((q64 & 1) * 2) + (tig >> 1);
            const uint32_t ax = __shfl_sync(0xFFFFFFFFu, s0.x, src_l);
            const uint32_t ay = __shfl_sync(0xFFFFFFFFu, s0.y, src_l);
            const uint32_t az = __shfl_sync(0xFFFFFFFFu, s0.z, src_l);
            const uint32_t aw = __shfl_sync(0xFFFFFFFFu, s0.w, src_l);
            const uint32_t p0x = (tig & 1) ? az : ax;
            const uint32_t p0y = (tig & 1) ? aw : ay;
            const uint32_t sel0 = (m40 >> (tig * 8)) & 0xFFu;
            if constexpr (Bits == 4) {
                const uint4 t0 = __ldg(&kHint4Lut[sel0]);
                w0[0] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x & 0xFFFFu));
                w0[1] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x >> 16));
                w0[2] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y & 0xFFFFu));
                w0[3] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y >> 16));
            } else {
                const uint32_t h0x = __shfl_sync(0xFFFFFFFFu, h0_all.x, base_lane + q64);
                const uint32_t h0y = __shfl_sync(0xFFFFFFFFu, h0_all.y, base_lane + q64);
                const uint32_t hi16_0 = (tig < 2) ? ((tig == 0) ? (h0x & 0xFFFFu) : (h0x >> 16))
                                                  : ((tig == 2) ? (h0y & 0xFFFFu) : (h0y >> 16));
                int32_t d0, d1, d2, d3;
                dec5_g16_prmt(__ldg(&kHint5Lut[sel0][0]), __ldg(&kHint5Lut[sel0][1]), make_uint2(p0x, p0y), hi16_0, d0, d1, d2, d3);
                w0[0] = static_cast<uint32_t>(d0); w0[1] = static_cast<uint32_t>(d1);
                w0[2] = static_cast<uint32_t>(d2); w0[3] = static_cast<uint32_t>(d3);
            }
            if (ok1) {
                const uint32_t m41 = __shfl_sync(0xFFFFFFFFu, m41_all, base_lane + q64);
                const uint4 s1 = (q64 < 2) ? p1a : p1b;
                const uint32_t bx = __shfl_sync(0xFFFFFFFFu, s1.x, src_l);
                const uint32_t by = __shfl_sync(0xFFFFFFFFu, s1.y, src_l);
                const uint32_t bz = __shfl_sync(0xFFFFFFFFu, s1.z, src_l);
                const uint32_t bw = __shfl_sync(0xFFFFFFFFu, s1.w, src_l);
                const uint32_t p1x = (tig & 1) ? bz : bx;
                const uint32_t p1y = (tig & 1) ? bw : by;
                const uint32_t sel1 = (m41 >> (tig * 8)) & 0xFFu;
                if constexpr (Bits == 4) {
                    const uint4 t1 = __ldg(&kHint4Lut[sel1]);
                    w1[0] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x & 0xFFFFu));
                    w1[1] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x >> 16));
                    w1[2] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y & 0xFFFFu));
                    w1[3] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y >> 16));
                } else {
                    const uint32_t h1x = __shfl_sync(0xFFFFFFFFu, h1_all.x, base_lane + q64);
                    const uint32_t h1y = __shfl_sync(0xFFFFFFFFu, h1_all.y, base_lane + q64);
                    const uint32_t hi16_1 = (tig < 2) ? ((tig == 0) ? (h1x & 0xFFFFu) : (h1x >> 16))
                                                      : ((tig == 2) ? (h1y & 0xFFFFu) : (h1y >> 16));
                    int32_t d0, d1, d2, d3;
                    dec5_g16_prmt(__ldg(&kHint5Lut[sel1][0]), __ldg(&kHint5Lut[sel1][1]), make_uint2(p1x, p1y), hi16_1, d0, d1, d2, d3);
                    w1[0] = static_cast<uint32_t>(d0); w1[1] = static_cast<uint32_t>(d1);
                    w1[2] = static_cast<uint32_t>(d2); w1[3] = static_cast<uint32_t>(d3);
                }
            } else { w1[0] = w1[1] = w1[2] = w1[3] = 0u; }
        }
        const int4 xv = m_ok ? __ldcg(reinterpret_cast<const int4*>(xb + q64 * 64 + tig * 16)) : make_int4(0, 0, 0, 0);
        bv[0] = static_cast<uint32_t>(xv.x); bv[1] = static_cast<uint32_t>(xv.y);
        bv[2] = static_cast<uint32_t>(xv.z); bv[3] = static_cast<uint32_t>(xv.w);
        dense_quad_transpose(w0, tig);
        dense_quad_transpose(w1, tig);
        dense_quad_transpose(bv, tig);
        mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
        mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
    }
    pdl_trigger();
    const int m0 = 2 * tig, m1 = m0 + 1;
    const float ws0 = w_scales[n0], ws1 = ok1 ? w_scales[n1] : 0.0f;
    const float xs0 = (m0 < M) ? s_xs[m0] : 0.0f, xs1 = (m1 < M) ? s_xs[m1] : 0.0f;
    if (m0 < M) {
        y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] =
            __float2bfloat16_rn(static_cast<float>(c[0]) * ieee_mul_rn(xs0, ws0));
        if (ok1) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] =
            __float2bfloat16_rn(static_cast<float>(c[2]) * ieee_mul_rn(xs0, ws1));
    }
    if (m1 < M) {
        y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] =
            __float2bfloat16_rn(static_cast<float>(c[1]) * ieee_mul_rn(xs1, ws0));
        if (ok1) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] =
            __float2bfloat16_rn(static_cast<float>(c[3]) * ieee_mul_rn(xs1, ws1));
    }
#endif
}

// Wave 10e: Fused `hc_silu_up_mix_sk8_{w4,w8}_f32` (128 CTAs x 128 thr = 4 warps = 4 HC slices, 16 cols/CTA).
// Computes `SiLU(sum_kc partial_down) -> H256 FWHT -> hc_up (all 4 slices) -> BF16-rounded up * nf -> sum slices -> d_mixed`.
// Eliminates ALL 81 `d_up[M, 8192]` BF16 global round-trips (20.7 MB/rd) with 0-ULP parity vs `hc_silu_up_sk8 + hc_mix_fwht_bf16`!
template <int Bits, int K_CHUNKS>
__device__ __forceinline__ void hint_hc_silu_up_mix_sk8_f32_impl(
    const float* __restrict__ partial_down,
    const float* __restrict__ inj_part,
    float* __restrict__ inj_out,
    const __nv_bfloat16* __restrict__ d_nf,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    float* __restrict__ d_mixed,
    int M,
    float inv_hc
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)partial_down; (void)inj_part; (void)inj_out; (void)d_nf;
    (void)w_codes; (void)w_mscales; (void)w_scales; (void)d_mixed; (void)M; (void)inv_hc;
#else
    __shared__ __align__(16) int8_t s_xq[8][256];
    __shared__ float s_xs[8];
    __shared__ float s_part[4][8][16];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    pdl_wait();
    const size_t stride = static_cast<size_t>(M) * 256u;
    for (int m = wid; m < M; m += 4) {
        if (blockIdx.x == 0 && inj_part != nullptr && inj_out != nullptr && lane < 4u) {
            const size_t base = static_cast<size_t>(m) * 16u + static_cast<size_t>(lane);
            const float sum = (inj_part[base + 0u] + inj_part[base + 4u]) + (inj_part[base + 8u] + inj_part[base + 12u]);
            inj_out[static_cast<size_t>(m) * 4u + static_cast<size_t>(lane)] = 2.0f * dense_sig_f32(sum * inv_hc);
        }
        const size_t off = static_cast<size_t>(m) * 256u + lane * 8u;
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kc = 0; kc < K_CHUNKS; ++kc) {
            const float4 a = *reinterpret_cast<const float4*>(partial_down + static_cast<size_t>(kc) * stride + off);
            const float4 b = *reinterpret_cast<const float4*>(partial_down + static_cast<size_t>(kc) * stride + off + 4u);
            v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w;
            v[4] += b.x; v[5] += b.y; v[6] += b.z; v[7] += b.w;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = dense_silu_f32(v[r] * inv_hc);
        fwht256_quant_warp_store(v, 0u, lane, &s_xq[m][lane * 8u], &s_xs[m], nullptr);
    }
    __syncthreads();
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int col_base = static_cast<int>(blockIdx.x) * 16;
    const int n0 = wid * 2048 + col_base + grp;
    const int n1 = n0 + 8;
    const bool m_ok = (grp < M);
    constexpr size_t wc_st = (Bits == 8) ? 256u : 128u;
    const uint8_t* wc0 = w_codes + static_cast<size_t>(n0) * wc_st;
    const uint8_t* wc1 = w_codes + static_cast<size_t>(n1) * wc_st;
    const uint8_t* wm0 = (Bits == 4) ? (w_mscales + static_cast<size_t>(n0) * 16u) : nullptr;
    const uint8_t* wm1 = (Bits == 4) ? (w_mscales + static_cast<size_t>(n1) * 16u) : nullptr;
    const int8_t* xb = m_ok ? &s_xq[grp][0] : &s_xq[0][0];

    int32_t c[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int q64 = 0; q64 < 4; ++q64) {
        uint32_t w0[4], w1[4], bv[4];
        if constexpr (Bits == 8) {
            const int4 r0 = __ldcs(reinterpret_cast<const int4*>(wc0 + q64 * 64 + tig * 16));
            const int4 r1 = __ldcs(reinterpret_cast<const int4*>(wc1 + q64 * 64 + tig * 16));
            w0[0] = static_cast<uint32_t>(r0.x); w0[1] = static_cast<uint32_t>(r0.y);
            w0[2] = static_cast<uint32_t>(r0.z); w0[3] = static_cast<uint32_t>(r0.w);
            w1[0] = static_cast<uint32_t>(r1.x); w1[1] = static_cast<uint32_t>(r1.y);
            w1[2] = static_cast<uint32_t>(r1.z); w1[3] = static_cast<uint32_t>(r1.w);
        } else {
            const int g16 = q64 * 4 + tig;
            const uint2 p0 = __ldcs(reinterpret_cast<const uint2*>(wc0 + g16 * 8));
            const uint2 p1 = __ldcs(reinterpret_cast<const uint2*>(wc1 + g16 * 8));
            const uint4 t0 = __ldg(&kHint4Lut[__ldcs(wm0 + g16)]);
            const uint4 t1 = __ldg(&kHint4Lut[__ldcs(wm1 + g16)]);
            w0[0] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0.x & 0xFFFFu));
            w0[1] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0.x >> 16));
            w0[2] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0.y & 0xFFFFu));
            w0[3] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0.y >> 16));
            w1[0] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1.x & 0xFFFFu));
            w1[1] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1.x >> 16));
            w1[2] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1.y & 0xFFFFu));
            w1[3] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1.y >> 16));
        }
        const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + q64 * 64 + tig * 16) : make_int4(0, 0, 0, 0);
        bv[0] = static_cast<uint32_t>(xv.x); bv[1] = static_cast<uint32_t>(xv.y);
        bv[2] = static_cast<uint32_t>(xv.z); bv[3] = static_cast<uint32_t>(xv.w);
        dense_quad_transpose(w0, tig);
        dense_quad_transpose(w1, tig);
        dense_quad_transpose(bv, tig);
        mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
        mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
    }
    const int m0 = 2 * tig, m1 = m0 + 1;
    const float ws0 = w_scales[n0], ws1 = w_scales[n1];
    if (m0 < M) {
        const float u0 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(c[0]) * ieee_mul_rn(s_xs[m0], ws0)));
        const float u2 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(c[2]) * ieee_mul_rn(s_xs[m0], ws1)));
        s_part[wid][m0][grp]     = ieee_mul_rn(dense_sig_f32(u0), __bfloat162float(d_nf[static_cast<size_t>(m0) * 8192u + static_cast<size_t>(n0)]));
        s_part[wid][m0][grp + 8] = ieee_mul_rn(dense_sig_f32(u2), __bfloat162float(d_nf[static_cast<size_t>(m0) * 8192u + static_cast<size_t>(n1)]));
    }
    if (m1 < M) {
        const float u1 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(c[1]) * ieee_mul_rn(s_xs[m1], ws0)));
        const float u3 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(c[3]) * ieee_mul_rn(s_xs[m1], ws1)));
        s_part[wid][m1][grp]     = ieee_mul_rn(dense_sig_f32(u1), __bfloat162float(d_nf[static_cast<size_t>(m1) * 8192u + static_cast<size_t>(n0)]));
        s_part[wid][m1][grp + 8] = ieee_mul_rn(dense_sig_f32(u3), __bfloat162float(d_nf[static_cast<size_t>(m1) * 8192u + static_cast<size_t>(n1)]));
    }
    __syncthreads();
    pdl_trigger();
    const int rm = tid >> 4;
    const int c16 = tid & 15;
    if (rm < M) {
        float acc = 0.0f;
        acc = fmaf(s_part[0][rm][c16], inv_hc, acc);
        acc = fmaf(s_part[1][rm][c16], inv_hc, acc);
        acc = fmaf(s_part[2][rm][c16], inv_hc, acc);
        acc = fmaf(s_part[3][rm][c16], inv_hc, acc);
        d_mixed[static_cast<size_t>(rm) * 2048u + static_cast<size_t>(col_base + c16)] = acc;
    }
#endif
}

// Wave 10f: SM90+/SM120 DSMEM Cluster-Fused `hc_silu_up_mix_fwht_cluster_sk8_{w4,w8}_f32`.
// Grid: (64, 1, 1) = 8 FWHT blocks x 8 CTAs/cluster (cluster_dim = 8), Block: (256, 1, 1).
// Eliminates ALL 81 `d_up` global round-trips AND ALL 102 `encodeFwhtQuant` launches/rd with 0-ULP parity!
template <int Bits, int K_CHUNKS>
__device__ __forceinline__ void hint_hc_silu_up_mix_fwht_cluster_sk8_impl(
    const float* __restrict__ partial_down,
    const float* __restrict__ inj_part,
    float* __restrict__ inj_out,
    const __nv_bfloat16* __restrict__ d_nf,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    float* __restrict__ d_mixed,
    int8_t* __restrict__ d_xq,
    float* __restrict__ d_xs_bm,
    float* __restrict__ d_xs_rm,
    int M,
    float inv_hc
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 900)
    (void)partial_down; (void)inj_part; (void)inj_out; (void)d_nf;
    (void)w_codes; (void)w_mscales; (void)w_scales; (void)d_mixed;
    (void)d_xq; (void)d_xs_bm; (void)d_xs_rm; (void)M; (void)inv_hc;
#else
    __shared__ __align__(16) int8_t s_xq[8][256];
    __shared__ float s_xs[8];
    __shared__ float s_part[4][8][32];
    __shared__ __align__(16) float s_mixed[8][32];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int fwht_blk = static_cast<int>(blockIdx.x) >> 3;
    const int c_rank = static_cast<int>(blockIdx.x) & 7;
    const int col_base = fwht_blk * 256 + c_rank * 32;
    pdl_wait();

    // Wave 10m: Preload cold-DRAM `w_codes`/`w_mscales` AFTER `pdl_wait()` (no `hc_down` contention!)
    // and BEFORE TOP (`partial_down + silu + fwht`), hiding 2.5 us weight load behind TOP!
    const int slice = wid & 3;
    const int h16 = wid >> 2;
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int base_lane = static_cast<int>(lane & ~3u);
    const int n0 = slice * 2048 + col_base + h16 * 16 + grp;
    const int n1 = n0 + 8;
    constexpr size_t wc_st = (Bits == 8) ? 256u : 128u;
    const uint8_t* wc0 = w_codes + static_cast<size_t>(n0) * wc_st;
    const uint8_t* wc1 = w_codes + static_cast<size_t>(n1) * wc_st;
    const uint8_t* wm0 = (Bits == 4) ? (w_mscales + static_cast<size_t>(n0) * 16u) : nullptr;
    const uint8_t* wm1 = (Bits == 4) ? (w_mscales + static_cast<size_t>(n1) * 16u) : nullptr;

    int4 r0_pre[Bits == 8 ? 4 : 1];
    int4 r1_pre[Bits == 8 ? 4 : 1];
    uint32_t m40_all = 0, m41_all = 0;
    uint4 p0a = make_uint4(0, 0, 0, 0), p0b = make_uint4(0, 0, 0, 0);
    uint4 p1a = make_uint4(0, 0, 0, 0), p1b = make_uint4(0, 0, 0, 0);
    if constexpr (Bits == 8) {
        #pragma unroll
        for (int q64 = 0; q64 < 4; ++q64) {
            r0_pre[q64] = __ldcs(reinterpret_cast<const int4*>(wc0 + q64 * 64 + tig * 16));
            r1_pre[q64] = __ldcs(reinterpret_cast<const int4*>(wc1 + q64 * 64 + tig * 16));
        }
    } else {
        m40_all = __ldcs(reinterpret_cast<const uint32_t*>(wm0 + tig * 4));
        m41_all = __ldcs(reinterpret_cast<const uint32_t*>(wm1 + tig * 4));
        p0a = __ldcs(reinterpret_cast<const uint4*>(wc0 + tig * 16));
        p0b = __ldcs(reinterpret_cast<const uint4*>(wc0 + 64 + tig * 16));
        p1a = __ldcs(reinterpret_cast<const uint4*>(wc1 + tig * 16));
        p1b = __ldcs(reinterpret_cast<const uint4*>(wc1 + 64 + tig * 16));
    }

    if (wid < M) {
        if (blockIdx.x == 0 && inj_part != nullptr && inj_out != nullptr && lane < 4u) {
            const size_t base = static_cast<size_t>(wid) * 16u + static_cast<size_t>(lane);
            const float sum = (inj_part[base + 0u] + inj_part[base + 4u]) + (inj_part[base + 8u] + inj_part[base + 12u]);
            inj_out[static_cast<size_t>(wid) * 4u + static_cast<size_t>(lane)] = 2.0f * dense_sig_f32(sum * inv_hc);
        }
        const size_t stride = static_cast<size_t>(M) * 256u;
        const size_t off = static_cast<size_t>(wid) * 256u + lane * 8u;
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kc = 0; kc < K_CHUNKS; ++kc) {
            const float4 a = *reinterpret_cast<const float4*>(partial_down + static_cast<size_t>(kc) * stride + off);
            const float4 b = *reinterpret_cast<const float4*>(partial_down + static_cast<size_t>(kc) * stride + off + 4u);
            v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w;
            v[4] += b.x; v[5] += b.y; v[6] += b.z; v[7] += b.w;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = dense_silu_f32(v[r] * inv_hc);
        fwht256_quant_warp_store(v, 0u, lane, &s_xq[wid][lane * 8u], &s_xs[wid], nullptr);
    }
    __syncthreads();

    const bool m_ok = (grp < M);
    const int8_t* xb = m_ok ? &s_xq[grp][0] : &s_xq[0][0];

    int32_t c[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int q64 = 0; q64 < 4; ++q64) {
        uint32_t w0[4], w1[4], bv[4];
        if constexpr (Bits == 8) {
            const int4 r0 = r0_pre[q64];
            const int4 r1 = r1_pre[q64];
            w0[0] = static_cast<uint32_t>(r0.x); w0[1] = static_cast<uint32_t>(r0.y);
            w0[2] = static_cast<uint32_t>(r0.z); w0[3] = static_cast<uint32_t>(r0.w);
            w1[0] = static_cast<uint32_t>(r1.x); w1[1] = static_cast<uint32_t>(r1.y);
            w1[2] = static_cast<uint32_t>(r1.z); w1[3] = static_cast<uint32_t>(r1.w);
        } else {
            const uint32_t m40 = __shfl_sync(0xFFFFFFFFu, m40_all, base_lane + q64);
            const uint32_t m41 = __shfl_sync(0xFFFFFFFFu, m41_all, base_lane + q64);
            const uint4 s0 = (q64 < 2) ? p0a : p0b;
            const uint4 s1 = (q64 < 2) ? p1a : p1b;
            const int src_l = base_lane + ((q64 & 1) * 2) + (tig >> 1);
            const uint32_t ax = __shfl_sync(0xFFFFFFFFu, s0.x, src_l);
            const uint32_t ay = __shfl_sync(0xFFFFFFFFu, s0.y, src_l);
            const uint32_t az = __shfl_sync(0xFFFFFFFFu, s0.z, src_l);
            const uint32_t aw = __shfl_sync(0xFFFFFFFFu, s0.w, src_l);
            const uint32_t p0x = (tig & 1) ? az : ax;
            const uint32_t p0y = (tig & 1) ? aw : ay;
            const uint4 t0 = __ldg(&kHint4Lut[(m40 >> (tig * 8)) & 0xFFu]);
            w0[0] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x & 0xFFFFu));
            w0[1] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x >> 16));
            w0[2] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y & 0xFFFFu));
            w0[3] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y >> 16));
            const uint32_t bx = __shfl_sync(0xFFFFFFFFu, s1.x, src_l);
            const uint32_t by = __shfl_sync(0xFFFFFFFFu, s1.y, src_l);
            const uint32_t bz = __shfl_sync(0xFFFFFFFFu, s1.z, src_l);
            const uint32_t bw = __shfl_sync(0xFFFFFFFFu, s1.w, src_l);
            const uint32_t p1x = (tig & 1) ? bz : bx;
            const uint32_t p1y = (tig & 1) ? bw : by;
            const uint4 t1 = __ldg(&kHint4Lut[(m41 >> (tig * 8)) & 0xFFu]);
            w1[0] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x & 0xFFFFu));
            w1[1] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x >> 16));
            w1[2] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y & 0xFFFFu));
            w1[3] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y >> 16));
        }
        const int4 xv = m_ok ? __ldcg(reinterpret_cast<const int4*>(xb + q64 * 64 + tig * 16)) : make_int4(0, 0, 0, 0);
        bv[0] = static_cast<uint32_t>(xv.x); bv[1] = static_cast<uint32_t>(xv.y);
        bv[2] = static_cast<uint32_t>(xv.z); bv[3] = static_cast<uint32_t>(xv.w);
        dense_quad_transpose(w0, tig);
        dense_quad_transpose(w1, tig);
        dense_quad_transpose(bv, tig);
        mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
        mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
    }

    const int m0 = 2 * tig, m1 = m0 + 1;
    const float ws0 = w_scales[n0], ws1 = w_scales[n1];
    const int c0_off = h16 * 16 + grp;
    if (m0 < M) {
        const float u0 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(c[0]) * ieee_mul_rn(s_xs[m0], ws0)));
        const float u2 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(c[2]) * ieee_mul_rn(s_xs[m0], ws1)));
        s_part[slice][m0][c0_off]     = ieee_mul_rn(dense_sig_f32(u0), __bfloat162float(d_nf[static_cast<size_t>(m0) * 8192u + static_cast<size_t>(n0)]));
        s_part[slice][m0][c0_off + 8] = ieee_mul_rn(dense_sig_f32(u2), __bfloat162float(d_nf[static_cast<size_t>(m0) * 8192u + static_cast<size_t>(n1)]));
    }
    if (m1 < M) {
        const float u1 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(c[1]) * ieee_mul_rn(s_xs[m1], ws0)));
        const float u3 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(c[3]) * ieee_mul_rn(s_xs[m1], ws1)));
        s_part[slice][m1][c0_off]     = ieee_mul_rn(dense_sig_f32(u1), __bfloat162float(d_nf[static_cast<size_t>(m1) * 8192u + static_cast<size_t>(n0)]));
        s_part[slice][m1][c0_off + 8] = ieee_mul_rn(dense_sig_f32(u3), __bfloat162float(d_nf[static_cast<size_t>(m1) * 8192u + static_cast<size_t>(n1)]));
    }
    __syncthreads();

    const int rm = tid >> 5;
    const int c32 = tid & 31;
    if (rm < M) {
        float acc = 0.0f;
        acc = fmaf(s_part[0][rm][c32], inv_hc, acc);
        acc = fmaf(s_part[1][rm][c32], inv_hc, acc);
        acc = fmaf(s_part[2][rm][c32], inv_hc, acc);
        acc = fmaf(s_part[3][rm][c32], inv_hc, acc);
        s_mixed[rm][c32] = acc;
        if (d_mixed != nullptr) {
            d_mixed[static_cast<size_t>(rm) * 2048u + static_cast<size_t>(col_base + c32)] = acc;
        }
    }

    asm volatile("barrier.cluster.arrive.aligned;\n");
    asm volatile("barrier.cluster.wait.aligned;\n");
    if (d_xq != nullptr && wid == 0 && c_rank < M) {
        const uint32_t peer_cta = lane >> 2;
        const uint32_t peer_off = (lane & 3u) * 8u;
        const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_mixed[c_rank][peer_off]));
        uint32_t remote_addr;
        asm("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(remote_addr) : "r"(smem_addr), "r"(peer_cta));
        float4 a, b;
        asm("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w) : "r"(remote_addr));
        asm("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4 + 16];\n" : "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w) : "r"(remote_addr));
        float fv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        const uint32_t blk_k0 = static_cast<uint32_t>(fwht_blk) << 8;
        const size_t row_off = static_cast<size_t>(c_rank) * 2048u + blk_k0 + lane * 8u;
        float* s_bm = (d_xs_bm != nullptr) ? (d_xs_bm + static_cast<size_t>(fwht_blk) * static_cast<size_t>(M) + static_cast<size_t>(c_rank)) : nullptr;
        float* s_rm = (d_xs_rm != nullptr) ? (d_xs_rm + static_cast<size_t>(c_rank) * 8u + static_cast<size_t>(fwht_blk)) : nullptr;
        fwht256_quant_warp_store(fv, blk_k0, lane, d_xq + row_off, s_bm, s_rm);
    }
    asm volatile("barrier.cluster.arrive.aligned;\n");
    asm volatile("barrier.cluster.wait.aligned;\n");
    pdl_trigger();
#endif
}
}  // namespace qwen4_hint

extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(256, 4) hint_hc_silu_up_mix_fwht_cluster_sk8_w4_f32(
    const float* __restrict__ partial_down, const float* __restrict__ inj_part, float* __restrict__ inj_out,
    const __nv_bfloat16* __restrict__ d_nf,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ d_mixed,
    int8_t* __restrict__ d_xq, float* __restrict__ d_xs_bm, float* __restrict__ d_xs_rm,
    int M, float inv_hc
) {
    qwen4_hint::hint_hc_silu_up_mix_fwht_cluster_sk8_impl<4, 8>(
        partial_down, inj_part, inj_out, d_nf, w_codes, w_mscales, w_scales,
        d_mixed, d_xq, d_xs_bm, d_xs_rm, M, inv_hc);
}

extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(256, 4) hint_hc_silu_up_mix_fwht_cluster_sk8_w8_f32(
    const float* __restrict__ partial_down, const float* __restrict__ inj_part, float* __restrict__ inj_out,
    const __nv_bfloat16* __restrict__ d_nf,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ d_mixed,
    int8_t* __restrict__ d_xq, float* __restrict__ d_xs_bm, float* __restrict__ d_xs_rm,
    int M, float inv_hc
) {
    (void)w_mscales;
    qwen4_hint::hint_hc_silu_up_mix_fwht_cluster_sk8_impl<8, 8>(
        partial_down, inj_part, inj_out, d_nf, w_codes, w_mscales, w_scales,
        d_mixed, d_xq, d_xs_bm, d_xs_rm, M, inv_hc);
}

// Wave 12j: Early-PDL 128-CTA HC Mixer (`812.9 -> 500.8 us/81-layers`, 0-ULP bit-exact, 100% deterministic!):
// 1. `hint_init_bf16_sig_lut_f32`: one-time GPU init of exact 65536-entry BF16->F32 `dense_sig_f32` LUT.
// 2. `hint_hc_red_silu_fwht_sk8_f32`: M-CTA (`1..8` warps) early-trigger PDL reduction + `inj_finalize` +
//    `SiLU` + `FWHT256`. Fires `pdl_trigger()` immediately after `pdl_wait()` so `up_mix_fwht_a128` launches
//    on the other 128 SMs and preloads 2.1 MB of cold-DRAM `w_up` 100% in parallel!
// 3. `hint_hc_up_mix_fwht_a128_{w4,w8}_f32`: 128 CTAs x 128 thr (NO cluster barriers!), pre-PDL `w_up` preload,
//    0-ULP BF16 sigmoid LUT, and deterministic last-CTA-per-256-col-block FWHT256 via `d_blk_cnt[0..7]`.
namespace qwen4_hint {
template <int Bits>
__device__ __forceinline__ void hint_hc_up_mix_fwht_a128_impl(
    const int8_t* __restrict__ d_xq_mid,
    const float* __restrict__ d_xs_mid,
    const __nv_bfloat16* __restrict__ d_nf,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ sig_lut,
    float* __restrict__ d_mixed,
    int8_t* __restrict__ d_xq,
    float* __restrict__ d_xs_bm,
    float* __restrict__ d_xs_rm,
    uint32_t* __restrict__ d_blk_cnt,
    int M,
    float inv_hc
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)d_xq_mid; (void)d_xs_mid; (void)d_nf; (void)w_codes; (void)w_mscales; (void)w_scales;
    (void)sig_lut; (void)d_mixed; (void)d_xq; (void)d_xs_bm; (void)d_xs_rm; (void)d_blk_cnt; (void)M; (void)inv_hc;
#else
    __shared__ float s_part[4][8][16];
    __shared__ uint32_t s_is_last;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int base_lane = static_cast<int>(lane & ~3u);
    const int col_base = static_cast<int>(blockIdx.x) * 16;
    const int fwht_blk = col_base >> 8;
    using P = HintV2Params<Bits>;
    const int n0 = wid * 2048 + col_base + grp;
    const int n1 = n0 + 8;
    constexpr size_t wc_st = P::code_bytes_per_block;
    const uint8_t* wc0 = w_codes + static_cast<size_t>(n0) * wc_st;
    const uint8_t* wc1 = w_codes + static_cast<size_t>(n1) * wc_st;
    const uint8_t* wm0 = (Bits != 8) ? (w_mscales + static_cast<size_t>(n0) * 16u) : nullptr;
    const uint8_t* wm1 = (Bits != 8) ? (w_mscales + static_cast<size_t>(n1) * 16u) : nullptr;

    int4 r0_pre[Bits == 8 ? 4 : 1];
    int4 r1_pre[Bits == 8 ? 4 : 1];
    uint32_t m40_all = 0u, m41_all = 0u;
    uint4 p0a = make_uint4(0, 0, 0, 0), p0b = make_uint4(0, 0, 0, 0);
    uint4 p1a = make_uint4(0, 0, 0, 0), p1b = make_uint4(0, 0, 0, 0);
    uint2 h0_all = make_uint2(0, 0), h1_all = make_uint2(0, 0);
    if constexpr (Bits == 8) {
        #pragma unroll
        for (int q64 = 0; q64 < 4; ++q64) {
            r0_pre[q64] = __ldcs(reinterpret_cast<const int4*>(wc0 + q64 * 64 + tig * 16));
            r1_pre[q64] = __ldcs(reinterpret_cast<const int4*>(wc1 + q64 * 64 + tig * 16));
        }
    } else {
        m40_all = __ldcs(reinterpret_cast<const uint32_t*>(wm0 + tig * 4));
        m41_all = __ldcs(reinterpret_cast<const uint32_t*>(wm1 + tig * 4));
        p0a = __ldcs(reinterpret_cast<const uint4*>(wc0 + tig * 16));
        p0b = __ldcs(reinterpret_cast<const uint4*>(wc0 + 64 + tig * 16));
        p1a = __ldcs(reinterpret_cast<const uint4*>(wc1 + tig * 16));
        p1b = __ldcs(reinterpret_cast<const uint4*>(wc1 + 64 + tig * 16));
        if constexpr (Bits == 5) {
            h0_all = __ldcs(reinterpret_cast<const uint2*>(wc0 + 128 + tig * 8));
            h1_all = __ldcs(reinterpret_cast<const uint2*>(wc1 + 128 + tig * 8));
        }
    }
    pdl_wait();

    const bool m_ok = (grp < M);
    const int8_t* xb = m_ok ? (d_xq_mid + static_cast<size_t>(grp) * 256u) : d_xq_mid;
    int32_t c[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int q64 = 0; q64 < 4; ++q64) {
        uint32_t w0[4], w1[4], bv[4];
        if constexpr (Bits == 8) {
            const int4 r0 = r0_pre[q64];
            const int4 r1 = r1_pre[q64];
            w0[0] = static_cast<uint32_t>(r0.x); w0[1] = static_cast<uint32_t>(r0.y);
            w0[2] = static_cast<uint32_t>(r0.z); w0[3] = static_cast<uint32_t>(r0.w);
            w1[0] = static_cast<uint32_t>(r1.x); w1[1] = static_cast<uint32_t>(r1.y);
            w1[2] = static_cast<uint32_t>(r1.z); w1[3] = static_cast<uint32_t>(r1.w);
        } else {
            const uint32_t m40 = __shfl_sync(0xFFFFFFFFu, m40_all, base_lane + q64);
            const uint32_t m41 = __shfl_sync(0xFFFFFFFFu, m41_all, base_lane + q64);
            const uint4 s0 = (q64 < 2) ? p0a : p0b;
            const uint4 s1 = (q64 < 2) ? p1a : p1b;
            const int src_l = base_lane + ((q64 & 1) * 2) + (tig >> 1);
            const uint32_t ax = __shfl_sync(0xFFFFFFFFu, s0.x, src_l);
            const uint32_t ay = __shfl_sync(0xFFFFFFFFu, s0.y, src_l);
            const uint32_t az = __shfl_sync(0xFFFFFFFFu, s0.z, src_l);
            const uint32_t aw = __shfl_sync(0xFFFFFFFFu, s0.w, src_l);
            const uint32_t p0x = (tig & 1) ? az : ax;
            const uint32_t p0y = (tig & 1) ? aw : ay;
            const uint32_t sel0 = (m40 >> (tig * 8)) & 0xFFu;
            const uint32_t bx = __shfl_sync(0xFFFFFFFFu, s1.x, src_l);
            const uint32_t by = __shfl_sync(0xFFFFFFFFu, s1.y, src_l);
            const uint32_t bz = __shfl_sync(0xFFFFFFFFu, s1.z, src_l);
            const uint32_t bw = __shfl_sync(0xFFFFFFFFu, s1.w, src_l);
            const uint32_t p1x = (tig & 1) ? bz : bx;
            const uint32_t p1y = (tig & 1) ? bw : by;
            const uint32_t sel1 = (m41 >> (tig * 8)) & 0xFFu;
            if constexpr (Bits == 4) {
                const uint4 t0 = __ldg(&kHint4Lut[sel0]);
                w0[0] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x & 0xFFFFu));
                w0[1] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0x >> 16));
                w0[2] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y & 0xFFFFu));
                w0[3] = static_cast<uint32_t>(dec4_prmt_asm(t0, p0y >> 16));
                const uint4 t1 = __ldg(&kHint4Lut[sel1]);
                w1[0] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x & 0xFFFFu));
                w1[1] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1x >> 16));
                w1[2] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y & 0xFFFFu));
                w1[3] = static_cast<uint32_t>(dec4_prmt_asm(t1, p1y >> 16));
            } else {
                const uint32_t h0x = __shfl_sync(0xFFFFFFFFu, h0_all.x, base_lane + q64);
                const uint32_t h0y = __shfl_sync(0xFFFFFFFFu, h0_all.y, base_lane + q64);
                const uint32_t hi16_0 = (tig < 2) ? ((tig == 0) ? (h0x & 0xFFFFu) : (h0x >> 16))
                                                  : ((tig == 2) ? (h0y & 0xFFFFu) : (h0y >> 16));
                const uint32_t h1x = __shfl_sync(0xFFFFFFFFu, h1_all.x, base_lane + q64);
                const uint32_t h1y = __shfl_sync(0xFFFFFFFFu, h1_all.y, base_lane + q64);
                const uint32_t hi16_1 = (tig < 2) ? ((tig == 0) ? (h1x & 0xFFFFu) : (h1x >> 16))
                                                  : ((tig == 2) ? (h1y & 0xFFFFu) : (h1y >> 16));
                int32_t a0, a1, a2, a3, b0, b1, b2, b3;
                dec5_g16_prmt(__ldg(&kHint5Lut[sel0][0]), __ldg(&kHint5Lut[sel0][1]), make_uint2(p0x, p0y), hi16_0, a0, a1, a2, a3);
                dec5_g16_prmt(__ldg(&kHint5Lut[sel1][0]), __ldg(&kHint5Lut[sel1][1]), make_uint2(p1x, p1y), hi16_1, b0, b1, b2, b3);
                w0[0] = static_cast<uint32_t>(a0); w0[1] = static_cast<uint32_t>(a1);
                w0[2] = static_cast<uint32_t>(a2); w0[3] = static_cast<uint32_t>(a3);
                w1[0] = static_cast<uint32_t>(b0); w1[1] = static_cast<uint32_t>(b1);
                w1[2] = static_cast<uint32_t>(b2); w1[3] = static_cast<uint32_t>(b3);
            }
        }
        const int4 xv = m_ok ? __ldcg(reinterpret_cast<const int4*>(xb + q64 * 64 + tig * 16)) : make_int4(0, 0, 0, 0);
        bv[0] = static_cast<uint32_t>(xv.x); bv[1] = static_cast<uint32_t>(xv.y);
        bv[2] = static_cast<uint32_t>(xv.z); bv[3] = static_cast<uint32_t>(xv.w);
        dense_quad_transpose(w0, tig);
        dense_quad_transpose(w1, tig);
        dense_quad_transpose(bv, tig);
        mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
        mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
    }

    const int m0 = 2 * tig, m1 = m0 + 1;
    const float ws0 = w_scales[n0], ws1 = w_scales[n1];
    auto eval_sig = [&](float val) -> float {
        const __nv_bfloat16 bf = __float2bfloat16_rn(val);
        return (sig_lut != nullptr) ? __ldg(sig_lut + __bfloat16_as_ushort(bf)) : dense_sig_f32(__bfloat162float(bf));
    };
    if (m0 < M) {
        const float xs = __ldcg(d_xs_mid + m0);
        s_part[wid][m0][grp]     = ieee_mul_rn(eval_sig(static_cast<float>(c[0]) * ieee_mul_rn(xs, ws0)), __bfloat162float(__ldcg(d_nf + static_cast<size_t>(m0) * 8192u + static_cast<size_t>(n0))));
        s_part[wid][m0][grp + 8] = ieee_mul_rn(eval_sig(static_cast<float>(c[2]) * ieee_mul_rn(xs, ws1)), __bfloat162float(__ldcg(d_nf + static_cast<size_t>(m0) * 8192u + static_cast<size_t>(n1))));
    }
    if (m1 < M) {
        const float xs = __ldcg(d_xs_mid + m1);
        s_part[wid][m1][grp]     = ieee_mul_rn(eval_sig(static_cast<float>(c[1]) * ieee_mul_rn(xs, ws0)), __bfloat162float(__ldcg(d_nf + static_cast<size_t>(m1) * 8192u + static_cast<size_t>(n0))));
        s_part[wid][m1][grp + 8] = ieee_mul_rn(eval_sig(static_cast<float>(c[3]) * ieee_mul_rn(xs, ws1)), __bfloat162float(__ldcg(d_nf + static_cast<size_t>(m1) * 8192u + static_cast<size_t>(n1))));
    }
    __syncthreads();
    pdl_trigger();

    const int rm = tid >> 4;
    const int cc = tid & 15;
    if (rm < M) {
        float acc = 0.0f;
        acc = fmaf(s_part[0][rm][cc], inv_hc, acc);
        acc = fmaf(s_part[1][rm][cc], inv_hc, acc);
        acc = fmaf(s_part[2][rm][cc], inv_hc, acc);
        acc = fmaf(s_part[3][rm][cc], inv_hc, acc);
        __stcg(d_mixed + static_cast<size_t>(rm) * 2048u + static_cast<size_t>(col_base + cc), acc);
    }
    if (d_xq != nullptr) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t old = atomicAdd(d_blk_cnt + fwht_blk, 1u);
            const uint32_t is_last = (old + 1u == 16u) ? 1u : 0u;
            if (is_last) atomicExch(d_blk_cnt + fwht_blk, 0u);
            s_is_last = is_last;
        }
        __syncthreads();
        if (s_is_last) {
            __threadfence();
            const uint32_t blk_k0 = static_cast<uint32_t>(fwht_blk) << 8;
            for (int m = wid; m < M; m += 4) {
                const size_t off = static_cast<size_t>(m) * 2048u + blk_k0 + lane * 8u;
                const float4 a = __ldcg(reinterpret_cast<const float4*>(d_mixed + off));
                const float4 b = __ldcg(reinterpret_cast<const float4*>(d_mixed + off + 4u));
                float fv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
                float* s_bm = (d_xs_bm != nullptr) ? (d_xs_bm + static_cast<size_t>(fwht_blk) * static_cast<size_t>(M) + static_cast<size_t>(m)) : nullptr;
                float* s_rm = (d_xs_rm != nullptr) ? (d_xs_rm + static_cast<size_t>(m) * 8u + static_cast<size_t>(fwht_blk)) : nullptr;
                fwht256_quant_warp_store(fv, blk_k0, lane, d_xq + off, s_bm, s_rm);
            }
        }
    }
#endif
}
}  // namespace qwen4_hint

extern "C" __global__ void __launch_bounds__(256) hint_init_bf16_sig_lut_f32(float* __restrict__ lut) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (idx < 65536u) {
        const __nv_bfloat16 bf = __ushort_as_bfloat16(static_cast<unsigned short>(idx));
        lut[idx] = qwen4_hint::dense_sig_f32(__bfloat162float(bf));
    }
}

extern "C" __global__ void __launch_bounds__(32) hint_hc_red_silu_fwht_sk8_f32(
    const float* __restrict__ partial_down,
    const float* __restrict__ inj_part,
    float* __restrict__ inj_out,
    int8_t* __restrict__ d_xq_mid,
    float* __restrict__ d_xs_mid,
    int M,
    float inv_hc
) {
    qwen4_hint::pdl_wait();
    qwen4_hint::pdl_trigger();
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    if (inj_part != nullptr && inj_out != nullptr && lane < 4u) {
        const size_t base = static_cast<size_t>(m) * 16u + static_cast<size_t>(lane);
        const float sum = (__ldcg(inj_part + base + 0u) + __ldcg(inj_part + base + 4u)) + (__ldcg(inj_part + base + 8u) + __ldcg(inj_part + base + 12u));
        inj_out[static_cast<size_t>(m) * 4u + static_cast<size_t>(lane)] = 2.0f * qwen4_hint::dense_sig_f32(sum * inv_hc);
    }
    const size_t stride = static_cast<size_t>(M) * 256u;
    const size_t off = static_cast<size_t>(m) * 256u + lane * 8u;
    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        const float4 a = __ldcg(reinterpret_cast<const float4*>(partial_down + static_cast<size_t>(kc) * stride + off));
        const float4 b = __ldcg(reinterpret_cast<const float4*>(partial_down + static_cast<size_t>(kc) * stride + off + 4u));
        v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w;
        v[4] += b.x; v[5] += b.y; v[6] += b.z; v[7] += b.w;
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = qwen4_hint::dense_silu_f32(v[r] * inv_hc);
    qwen4_hint::fwht256_quant_warp_store(v, 0u, lane, d_xq_mid + off, d_xs_mid + m, nullptr);
}

extern "C" __global__ void __launch_bounds__(128) hint_hc_up_mix_fwht_a128_w4_f32(
    const int8_t* __restrict__ d_xq_mid, const float* __restrict__ d_xs_mid,
    const __nv_bfloat16* __restrict__ d_nf,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, const float* __restrict__ sig_lut,
    float* __restrict__ d_mixed, int8_t* __restrict__ d_xq,
    float* __restrict__ d_xs_bm, float* __restrict__ d_xs_rm,
    uint32_t* __restrict__ d_blk_cnt, int M, float inv_hc
) {
    qwen4_hint::hint_hc_up_mix_fwht_a128_impl<4>(
        d_xq_mid, d_xs_mid, d_nf, w_codes, w_mscales, w_scales, sig_lut,
        d_mixed, d_xq, d_xs_bm, d_xs_rm, d_blk_cnt, M, inv_hc);
}

extern "C" __global__ void __launch_bounds__(128) hint_hc_up_mix_fwht_a128_w5_f32(
    const int8_t* __restrict__ d_xq_mid, const float* __restrict__ d_xs_mid,
    const __nv_bfloat16* __restrict__ d_nf,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, const float* __restrict__ sig_lut,
    float* __restrict__ d_mixed, int8_t* __restrict__ d_xq,
    float* __restrict__ d_xs_bm, float* __restrict__ d_xs_rm,
    uint32_t* __restrict__ d_blk_cnt, int M, float inv_hc
) {
    qwen4_hint::hint_hc_up_mix_fwht_a128_impl<5>(
        d_xq_mid, d_xs_mid, d_nf, w_codes, w_mscales, w_scales, sig_lut,
        d_mixed, d_xq, d_xs_bm, d_xs_rm, d_blk_cnt, M, inv_hc);
}

extern "C" __global__ void __launch_bounds__(128) hint_hc_up_mix_fwht_a128_w8_f32(
    const int8_t* __restrict__ d_xq_mid, const float* __restrict__ d_xs_mid,
    const __nv_bfloat16* __restrict__ d_nf,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, const float* __restrict__ sig_lut,
    float* __restrict__ d_mixed, int8_t* __restrict__ d_xq,
    float* __restrict__ d_xs_bm, float* __restrict__ d_xs_rm,
    uint32_t* __restrict__ d_blk_cnt, int M, float inv_hc
) {
    (void)w_mscales;
    qwen4_hint::hint_hc_up_mix_fwht_a128_impl<8>(
        d_xq_mid, d_xs_mid, d_nf, w_codes, w_mscales, w_scales, sig_lut,
        d_mixed, d_xq, d_xs_bm, d_xs_rm, d_blk_cnt, M, inv_hc);
}

extern "C" __global__ void __launch_bounds__(128) hint_hc_silu_up_mix_sk8_w4_f32(
    const float* __restrict__ partial_down, const float* __restrict__ inj_part, float* __restrict__ inj_out,
    const __nv_bfloat16* __restrict__ d_nf,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ d_mixed,
    int M, float inv_hc
) {
    qwen4_hint::hint_hc_silu_up_mix_sk8_f32_impl<4, 8>(partial_down, inj_part, inj_out, d_nf, w_codes, w_mscales, w_scales, d_mixed, M, inv_hc);
}
extern "C" __global__ void __launch_bounds__(128) hint_hc_silu_up_mix_sk8_w8_f32(
    const float* __restrict__ partial_down, const float* __restrict__ inj_part, float* __restrict__ inj_out,
    const __nv_bfloat16* __restrict__ d_nf,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ d_mixed,
    int M, float inv_hc
) {
    (void)w_mscales;
    qwen4_hint::hint_hc_silu_up_mix_sk8_f32_impl<8, 8>(partial_down, inj_part, inj_out, d_nf, w_codes, w_mscales, w_scales, d_mixed, M, inv_hc);
}

extern "C" __global__ void __launch_bounds__(128) hint_hc_down_imma_sk8_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ partial_out,
    int M, int N, int K
) {
    qwen4_hint::hint_hc_down_imma_sk_impl<4, 8>(x_q, x_s, w_codes, w_mscales, w_scales, partial_out, M, N, K);
}
extern "C" __global__ void __launch_bounds__(128) hint_hc_down_imma_sk8_w5_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ partial_out,
    int M, int N, int K
) {
    qwen4_hint::hint_hc_down_imma_sk_impl<5, 8>(x_q, x_s, w_codes, w_mscales, w_scales, partial_out, M, N, K);
}
extern "C" __global__ void __launch_bounds__(128) hint_hc_down_imma_sk8_w8_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ partial_out,
    int M, int N, int K
) {
    (void)w_mscales;
    qwen4_hint::hint_hc_down_imma_sk_impl<8, 8>(x_q, x_s, w_codes, w_mscales, w_scales, partial_out, M, N, K);
}
extern "C" __global__ void __launch_bounds__(128) hint_hc_silu_up_sk8_w4_bf16(
    const float* __restrict__ partial_down, const float* __restrict__ inj_part, float* __restrict__ inj_out,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
    int M, int N, float inv_hc
) {
    qwen4_hint::hint_hc_silu_up_sk_bf16_impl<4, 4, 8>(partial_down, inj_part, inj_out, w_codes, w_mscales, w_scales, y, M, N, inv_hc);
}
extern "C" __global__ void __launch_bounds__(128) hint_hc_silu_up_sk8_w5_bf16(
    const float* __restrict__ partial_down, const float* __restrict__ inj_part, float* __restrict__ inj_out,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
    int M, int N, float inv_hc
) {
    qwen4_hint::hint_hc_silu_up_sk_bf16_impl<5, 4, 8>(partial_down, inj_part, inj_out, w_codes, w_mscales, w_scales, y, M, N, inv_hc);
}
extern "C" __global__ void __launch_bounds__(256) hint_hc_silu_up_sk8_w8_bf16(
    const float* __restrict__ partial_down, const float* __restrict__ inj_part, float* __restrict__ inj_out,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
    int M, int N, float inv_hc
) {
    (void)w_mscales;
    qwen4_hint::hint_hc_silu_up_sk_bf16_impl<8, 8, 8>(partial_down, inj_part, inj_out, w_codes, w_mscales, w_scales, y, M, N, inv_hc);
}

extern "C" __global__ void hint_hc_silu_up_w4_bf16(
    const float* __restrict__ down_f32, const float* __restrict__ inj_part, float* __restrict__ inj_out,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
    int M, int N, float inv_hc
) {
    qwen4_hint::hint_hc_silu_up_bf16_impl<4>(down_f32, inj_part, inj_out, w_codes, w_mscales, w_scales, y, M, N, inv_hc);
}
extern "C" __global__ void hint_hc_silu_up_w8_bf16(
    const float* __restrict__ down_f32, const float* __restrict__ inj_part, float* __restrict__ inj_out,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
    int M, int N, float inv_hc
) {
    (void)w_mscales;
    qwen4_hint::hint_hc_silu_up_bf16_impl<8>(down_f32, inj_part, inj_out, w_codes, w_mscales, w_scales, y, M, N, inv_hc);
}
extern "C" __global__ void __launch_bounds__(128, 6) hint_dense_imma_qt_ks4_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_imma_qt_ks_impl<4, 4, true, 8>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(128, 6) hint_dense_imma_qt_ks4_w5_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_imma_qt_ks_impl<5, 4, true, 8>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void hint_dense_imma_qt_ks2_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_imma_qt_ks_impl<4, 2, true, 2>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(64) hint_dense_imma_qt_ks2_w8_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    (void)w_mscales;
    qwen4_hint::hint_dense_imma_qt_ks_impl<8, 2, true, 2>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
// Wave 10k: 2-CTA DSMEM cluster-fused dual small-N W8 IMMA (`shared_gate + shared_up`, K=2048, N<=640, N%16==0).
// Grid: (2 * (N/16) * 2, 1, 1) = 128 CTAs (vs 1024 CTAs in smalln_dual!), Block: (128, 1, 1), Cluster: (2, 1, 1).
// 0-ULP exact ascending B256F FMA fold across g = 0..7!
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(128) hint_dense_imma_qt_cl2_dual_w8_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_mscales, const float* __restrict__ w1_scales, float* __restrict__ y1,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_mscales, const float* __restrict__ w2_scales, float* __restrict__ y2,
    int M, int N, int K
) {
    (void)w1_mscales; (void)w2_mscales; (void)K;
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 900)
    (void)x_q; (void)x_s; (void)w1_codes; (void)w1_scales; (void)y1; (void)w2_codes; (void)w2_scales; (void)y2; (void)M; (void)N;
#else
    __shared__ int32_t s_c[4][32][4];
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n_tiles = N >> 4;
    const int tile_all = static_cast<int>(blockIdx.x) >> 1;
    const int kc = static_cast<int>(blockIdx.x) & 1;
    const bool second = (tile_all >= n_tiles);
    const int tile = second ? (tile_all - n_tiles) : tile_all;
    const uint8_t* wc = second ? w2_codes : w1_codes;
    const float* ws = second ? w2_scales : w1_scales;
    float* yd = second ? y2 : y1;
    const int n0 = tile * 16 + grp;
    const int n1 = n0 + 8;
    const int g = kc * 4 + wid;
    const uint8_t* c0 = wc + static_cast<size_t>(n0) * 2048u + static_cast<size_t>(g) * 256u;
    const uint8_t* c1 = wc + static_cast<size_t>(n1) * 2048u + static_cast<size_t>(g) * 256u;

    qwen4_hint::pdl_wait();
    if (M <= 0 || M > 8) return;
    const bool m_ok = (grp < M);
    const int8_t* xb = x_q + (m_ok ? static_cast<size_t>(grp) * 2048u : 0u) + (static_cast<size_t>(g) << 8);
    int32_t c[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int q64 = 0; q64 < 4; ++q64) {
        const int4 v0 = __ldcs(reinterpret_cast<const int4*>(c0 + q64 * 64 + tig * 16));
        const int4 v1 = __ldcs(reinterpret_cast<const int4*>(c1 + q64 * 64 + tig * 16));
        const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + q64 * 64 + tig * 16) : make_int4(0, 0, 0, 0);
        uint32_t w0[4] = { static_cast<uint32_t>(v0.x), static_cast<uint32_t>(v0.y), static_cast<uint32_t>(v0.z), static_cast<uint32_t>(v0.w) };
        uint32_t w1[4] = { static_cast<uint32_t>(v1.x), static_cast<uint32_t>(v1.y), static_cast<uint32_t>(v1.z), static_cast<uint32_t>(v1.w) };
        uint32_t bv[4] = { static_cast<uint32_t>(xv.x), static_cast<uint32_t>(xv.y), static_cast<uint32_t>(xv.z), static_cast<uint32_t>(xv.w) };
        qwen4_hint::dense_quad_transpose(w0, tig);
        qwen4_hint::dense_quad_transpose(w1, tig);
        qwen4_hint::dense_quad_transpose(bv, tig);
        qwen4_hint::mma_s8_m16n8k32(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
        qwen4_hint::mma_s8_m16n8k32(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
    }
    s_c[wid][lane][0] = c[0]; s_c[wid][lane][1] = c[1]; s_c[wid][lane][2] = c[2]; s_c[wid][lane][3] = c[3];
    asm volatile("barrier.cluster.arrive.aligned;\n");
    asm volatile("barrier.cluster.wait.aligned;\n");
    if (kc == 0 && wid == 0) {
        const int m0 = 2 * tig, m1 = m0 + 1;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int g0 = 0; g0 < 4; ++g0) {
            const float ws0 = ws[static_cast<size_t>(g0) * static_cast<size_t>(N) + static_cast<size_t>(n0)];
            const float ws1 = ws[static_cast<size_t>(g0) * static_cast<size_t>(N) + static_cast<size_t>(n1)];
            const float xs0 = (m0 < M) ? x_s[static_cast<size_t>(g0) * static_cast<size_t>(M) + static_cast<size_t>(m0)] : 0.0f;
            const float xs1 = (m1 < M) ? x_s[static_cast<size_t>(g0) * static_cast<size_t>(M) + static_cast<size_t>(m1)] : 0.0f;
            acc[0] = fmaf(static_cast<float>(s_c[g0][lane][0]), qwen4_hint::ieee_mul_rn(xs0, ws0), acc[0]);
            acc[1] = fmaf(static_cast<float>(s_c[g0][lane][1]), qwen4_hint::ieee_mul_rn(xs1, ws0), acc[1]);
            acc[2] = fmaf(static_cast<float>(s_c[g0][lane][2]), qwen4_hint::ieee_mul_rn(xs0, ws1), acc[2]);
            acc[3] = fmaf(static_cast<float>(s_c[g0][lane][3]), qwen4_hint::ieee_mul_rn(xs1, ws1), acc[3]);
        }
        #pragma unroll
        for (int g1 = 0; g1 < 4; ++g1) {
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_c[g1][lane][0]));
            uint32_t rem;
            asm("mapa.shared::cluster.u32 %0, %1, 1;\n" : "=r"(rem) : "r"(sa));
            int4 p;
            asm("ld.shared::cluster.v4.s32 {%0,%1,%2,%3}, [%4];\n" : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w) : "r"(rem));
            const int gg = 4 + g1;
            const float ws0 = ws[static_cast<size_t>(gg) * static_cast<size_t>(N) + static_cast<size_t>(n0)];
            const float ws1 = ws[static_cast<size_t>(gg) * static_cast<size_t>(N) + static_cast<size_t>(n1)];
            const float xs0 = (m0 < M) ? x_s[static_cast<size_t>(gg) * static_cast<size_t>(M) + static_cast<size_t>(m0)] : 0.0f;
            const float xs1 = (m1 < M) ? x_s[static_cast<size_t>(gg) * static_cast<size_t>(M) + static_cast<size_t>(m1)] : 0.0f;
            acc[0] = fmaf(static_cast<float>(p.x), qwen4_hint::ieee_mul_rn(xs0, ws0), acc[0]);
            acc[1] = fmaf(static_cast<float>(p.y), qwen4_hint::ieee_mul_rn(xs1, ws0), acc[1]);
            acc[2] = fmaf(static_cast<float>(p.z), qwen4_hint::ieee_mul_rn(xs0, ws1), acc[2]);
            acc[3] = fmaf(static_cast<float>(p.w), qwen4_hint::ieee_mul_rn(xs1, ws1), acc[3]);
        }
        if (m0 < M) yd[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = acc[0];
        if (m1 < M) yd[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = acc[1];
        if (m0 < M) yd[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = acc[2];
        if (m1 < M) yd[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = acc[3];
    }
    asm volatile("barrier.cluster.arrive.aligned;\n");
    asm volatile("barrier.cluster.wait.aligned;\n");
    qwen4_hint::pdl_trigger();
#endif
}
extern "C" __global__ void __launch_bounds__(128, 8) hint_dense_imma_qt_ks4_w8_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    (void)w_mscales;
    qwen4_hint::hint_dense_imma_qt_ks_impl<8, 4, true, 8>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 3) hint_dense_imma_qt_ks8_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_imma_qt_ks_impl<4, 8, true, 8>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 3) hint_dense_imma_qt_ks8_w5_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_imma_qt_ks_impl<5, 8, true, 8>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 4) hint_dense_imma_qt_ks8_w8_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    (void)w_mscales;
    qwen4_hint::hint_dense_imma_qt_ks_impl<8, 8, true, 8>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(512, 2) hint_dense_imma_qt_ks16_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_imma_qt_ks_impl<4, 16, true, 16>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(512, 2) hint_dense_imma_qt_ks16_w5_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_imma_qt_ks_impl<5, 16, true, 16>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(512, 2) hint_dense_imma_qt_ks16_w8_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    (void)w_mscales;
    qwen4_hint::hint_dense_imma_qt_ks_impl<8, 16, true, 16>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void hint_dense_imma_qt_ks8_dual_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_mscales, const float* __restrict__ w1_scales, float* __restrict__ y1,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_mscales, const float* __restrict__ w2_scales, float* __restrict__ y2,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_imma_qt_ks_dual_impl<4, 8>(x_q, x_s, w1_codes, w1_mscales, w1_scales, y1, w2_codes, w2_mscales, w2_scales, y2, M, N, K);
}
extern "C" __global__ void hint_dense_imma_qt_ks8_dual_w8_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_mscales, const float* __restrict__ w1_scales, float* __restrict__ y1,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_mscales, const float* __restrict__ w2_scales, float* __restrict__ y2,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_imma_qt_ks_dual_impl<8, 8>(x_q, x_s, w1_codes, w1_mscales, w1_scales, y1, w2_codes, w2_mscales, w2_scales, y2, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 1) hint_dense_gemm_tc256n_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_gemm_tc256n_f32_impl<4>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 2) hint_dense_gemv_v8_w8_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    (void)w_mscales;
    qwen4_hint::hint_dense_gemv_v8_impl<8, false>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 2) hint_dense_gemv_v8_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_gemv_v8_impl<4, false>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 2) hint_dense_lmhead_w8_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    (void)w_mscales;
    qwen4_hint::hint_dense_gemv_v8_impl<8, true>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 2) hint_dense_lmhead_w4_f32(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales, float* __restrict__ y,
    int M, int N, int K
) {
    qwen4_hint::hint_dense_gemv_v8_impl<4, true>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K);
}

// ----------------------------------------------------------------------------
// Explicit `extern "C"` instantiations for Bits in {4, 5, 6, 8} (F32 + BF16).
// ----------------------------------------------------------------------------

#define QWEN4_DEFINE_HINT_DENSE_KERNELS(BITS, OUT_T, SUFFIX)                                       \
    extern "C" __global__ void hint_dense_gemv_w##BITS##_##SUFFIX(                                 \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        OUT_T* __restrict__ y,                                                                     \
        int M, int N, int K                                                                        \
    ) {                                                                                            \
        qwen4_hint::hint_dense_gemv_impl<BITS, OUT_T>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K); \
    }                                                                                              \
    extern "C" __global__ void hint_dense_gemv_smalln_w##BITS##_##SUFFIX(                          \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        OUT_T* __restrict__ y,                                                                     \
        int M, int N, int K                                                                        \
    ) {                                                                                            \
        qwen4_hint::hint_dense_gemv_smalln_impl<BITS, OUT_T>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K); \
    }                                                                                              \
    extern "C" __global__ void hint_dense_verify_tc_w##BITS##_##SUFFIX(                            \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        OUT_T* __restrict__ y,                                                                     \
        int M, int N, int K                                                                        \
    ) {                                                                                            \
        qwen4_hint::hint_dense_verify_tc_impl<BITS, OUT_T, 1>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K); \
    }                                                                                              \
    extern "C" __global__ void hint_dense_verify_tc_ks2_w##BITS##_##SUFFIX(                        \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        OUT_T* __restrict__ y,                                                                     \
        int M, int N, int K                                                                        \
    ) {                                                                                            \
        qwen4_hint::hint_dense_verify_tc_impl<BITS, OUT_T, 2>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K); \
    }                                                                                              \
    extern "C" __global__ void hint_dense_gemm_wmma_w##BITS##_##SUFFIX(                            \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        OUT_T* __restrict__ y,                                                                     \
        int M, int N, int K                                                                        \
    ) {                                                                                            \
        qwen4_hint::hint_dense_gemm_wmma_impl<BITS, OUT_T>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K); \
    }                                                                                              \
    extern "C" __global__ void hint_dense_gemm_tc_w##BITS##_##SUFFIX(                              \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        OUT_T* __restrict__ y,                                                                     \
        int M, int N, int K                                                                        \
    ) {                                                                                            \
        qwen4_hint::hint_dense_gemm_tc_impl<BITS, OUT_T>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K); \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(((BITS == 4) ? 512 : 256), 1) hint_dense_gemm_tc128_w##BITS##_##SUFFIX( \
        const int8_t* __restrict__ x_q,                                                            \
        const float* __restrict__ x_s,                                                             \
        const uint8_t* __restrict__ w_codes,                                                       \
        const uint8_t* __restrict__ w_mscales,                                                     \
        const float* __restrict__ w_scales,                                                        \
        OUT_T* __restrict__ y,                                                                     \
        int M, int N, int K                                                                        \
    ) {                                                                                            \
        qwen4_hint::hint_dense_gemm_tc128_impl<BITS, OUT_T>(x_q, x_s, w_codes, w_mscales, w_scales, y, M, N, K); \
    }

QWEN4_DEFINE_HINT_DENSE_KERNELS(4, float, f32)
QWEN4_DEFINE_HINT_DENSE_KERNELS(5, float, f32)
QWEN4_DEFINE_HINT_DENSE_KERNELS(6, float, f32)
QWEN4_DEFINE_HINT_DENSE_KERNELS(8, float, f32)

QWEN4_DEFINE_HINT_DENSE_KERNELS(4, __nv_bfloat16, bf16)
QWEN4_DEFINE_HINT_DENSE_KERNELS(5, __nv_bfloat16, bf16)
QWEN4_DEFINE_HINT_DENSE_KERNELS(6, __nv_bfloat16, bf16)
QWEN4_DEFINE_HINT_DENSE_KERNELS(8, __nv_bfloat16, bf16)

#undef QWEN4_DEFINE_HINT_DENSE_KERNELS

// ============================================================================
// 2-Stage 1-Bit Sign-Sketch Screen + Exact 0-ULP HINT B256F Refine for lm_head
// ============================================================================
// Stage 0 (load-time, ~2 ms): Packs `lm_head` [N, 2048] (w4/w5/w6/w8) into:
//   - `w_bits`  : `[N/32, 64, 32]` uint32_t (1-bit sign of exact decoded w_i8 >= 0, 63.6 MB)
//   - `w_alpha` : `[N/32, 8, 32]`  __half   (per-256-block mean(|w_i8|) * w_scale, 4.0 MB)
// Stage 1a (~0.7 us): `hint_lmhead_x_bplanes_kernel` encodes `x_q [M, 2048]` into
//   exact symmetric mid-riser P-bit planes (zero bias approximation error).
// Stage 1b (~44 us Verify M=8 P=2 / ~60 us P=3 / ~3.1 us MTP Tier-0 L2-warm):
//   Screens all rows in 1-bit sign space, keeping true per-CTA top-K distinct vocab IDs.
// Stage 2 (~7.7 us Verify / ~1.9 us MTP): Evaluates exact 0-ULP strict-IEEE HINT B256F
//   dot products on ONLY the screened candidates, followed by fused argmax / top_prob / top-k.

namespace qwen4_hint {

template <int Bits>
__device__ __forceinline__ void hint_lmhead_pack_1b_impl(
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    uint32_t* __restrict__ w_bits,
    __half* __restrict__ w_alpha,
    int N
) {
    using P = HintV2Params<Bits>;
    const int n = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (n >= N) return;

    const int nb = 8; // K = 2048 = 8 * 256
    const int tile32 = n >> 5;
    const int sub = n & 31;
    const size_t code_row_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t ms_row_stride   = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const uint8_t* wc_row = w_codes + static_cast<size_t>(n) * code_row_stride;
    const uint8_t* wm_row = (Bits == 8) ? nullptr : (w_mscales + static_cast<size_t>(n) * ms_row_stride);

    #pragma unroll 1
    for (int blk = 0; blk < 8; ++blk) {
        const uint8_t* cb = wc_row + static_cast<size_t>(blk) * P::code_bytes_per_block;
        const uint8_t* mb = (Bits == 8) ? nullptr : (wm_row + static_cast<size_t>(blk) * P::mscales_bytes_per_block);
        int sum_abs = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t bits32 = 0u;
            if constexpr (Bits == 8 || Bits == 4) {
                #pragma unroll
                for (int b = 0; b < 32; ++b) {
                    const int j = (w << 5) + b;
                    int8_t v = 0;
                    if constexpr (Bits == 8) {
                        v = reinterpret_cast<const int8_t*>(cb)[j];
                    } else {
                        const uint32_t sel = mb[j >> 4];
                        const uint8_t pk = cb[j >> 1];
                        const uint32_t code = (j & 1) ? (pk >> 4) : (pk & 0x0Fu);
                        const uint4 tbl = __ldg(&kHint4Lut[sel]);
                        const uint32_t wd = (code < 4u) ? tbl.x : (code < 8u) ? tbl.y : (code < 12u) ? tbl.z : tbl.w;
                        v = static_cast<int8_t>((wd >> ((code & 3u) * 8u)) & 0xFFu);
                    }
                    if (v >= 0) bits32 |= (1u << b);
                    sum_abs += (v < 0) ? -static_cast<int>(v) : static_cast<int>(v);
                }
            } else {
                // Single-owner `b256-plane` unpack for HINT5/HINT6 (exact 0-ULP parity with `hint_v2_decode.cuh`).
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int32_t iw0 = 0, iw1 = 0;
                    unpack_group8_i32x2<Bits>(cb, mb, static_cast<uint32_t>(w * 4 + q), iw0, iw1);
                    const uint32_t uw0 = static_cast<uint32_t>(iw0);
                    const uint32_t uw1 = static_cast<uint32_t>(iw1);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int8_t v0 = static_cast<int8_t>((uw0 >> (k * 8)) & 0xFFu);
                        if (v0 >= 0) bits32 |= (1u << (q * 8 + k));
                        sum_abs += (v0 < 0) ? -static_cast<int>(v0) : static_cast<int>(v0);
                        const int8_t v1 = static_cast<int8_t>((uw1 >> (k * 8)) & 0xFFu);
                        if (v1 >= 0) bits32 |= (1u << (q * 8 + 4 + k));
                        sum_abs += (v1 < 0) ? -static_cast<int>(v1) : static_cast<int>(v1);
                    }
                }
            }
            w_bits[(static_cast<size_t>(tile32) * 64u + static_cast<size_t>(blk * 8 + w)) * 32u + static_cast<size_t>(sub)] = bits32;
        }
        const float ws = w_scales[static_cast<size_t>(blk) * static_cast<size_t>(N) + static_cast<size_t>(n)];
        const float alpha = (static_cast<float>(sum_abs) * (1.0f / 256.0f)) * ws;
        w_alpha[(static_cast<size_t>(tile32) * 8u + static_cast<size_t>(blk)) * 32u + static_cast<size_t>(sub)] = __float2half_rn(alpha);
    }
}

__device__ __forceinline__ uint32_t half_to_ordered_u16(__half h) {
    const uint16_t u = __half_as_ushort(h);
    return static_cast<uint32_t>((u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u));
}

template <int M, int NPLANES>
__device__ __forceinline__ void hint_lmhead_screen_1b_verify_impl(
    const uint32_t* __restrict__ w_bits,   // [N/32, 64, 32]
    const __half* __restrict__ w_alpha,    // [N/32, 8, 32]
    const uint32_t* __restrict__ x_planes, // [M, 8, 4, 8]
    const float* __restrict__ x_xs_eff,    // [M, 8]
    const float* __restrict__ x_xb_eff,    // [M, 8]
    __half* __restrict__ out_scores,       // [M, N]
    uint32_t* __restrict__ g_hist,         // [M, 512] (zeroed by x_bplanes!)
    int N
) {
    pdl_wait();
    __shared__ uint32_t s_xp[M][8][NPLANES][8];
    __shared__ float s_xs[M][8];
    __shared__ float s_xb[M][8];

    const int tid = static_cast<int>(threadIdx.x);
    const int total_xp = M * 8 * NPLANES * 8;
    for (int i = tid; i < total_xp; i += 256) {
        const int word = i & 7;
        const int tmp1 = i >> 3;
        const int p = tmp1 % NPLANES;
        const int tmp2 = tmp1 / NPLANES;
        const int blk = tmp2 & 7;
        const int m = tmp2 >> 3;
        s_xp[m][blk][p][word] = x_planes[((m * 8 + blk) * 4 + p) * 8 + word];
    }
    if (tid < M * 8) {
        reinterpret_cast<float*>(s_xs)[tid] = x_xs_eff[tid];
        reinterpret_cast<float*>(s_xb)[tid] = x_xb_eff[tid];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile32 = static_cast<int>(blockIdx.x) * 8 + warp;
    const int row = tile32 * 32 + lane;

    float score[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) score[m] = 0.0f;

    if (row < N) {
        const uint32_t* wb = w_bits + static_cast<size_t>(tile32) * (64u * 32u) + static_cast<size_t>(lane);
        const __half* wa = w_alpha + static_cast<size_t>(tile32) * (8u * 32u) + static_cast<size_t>(lane);

        #pragma unroll 1
        for (int blk = 0; blk < 8; ++blk) {
            const uint32_t w0 = __ldcs(wb + (blk * 8 + 0) * 32);
            const uint32_t w1 = __ldcs(wb + (blk * 8 + 1) * 32);
            const uint32_t w2 = __ldcs(wb + (blk * 8 + 2) * 32);
            const uint32_t w3 = __ldcs(wb + (blk * 8 + 3) * 32);
            const uint32_t w4 = __ldcs(wb + (blk * 8 + 4) * 32);
            const uint32_t w5 = __ldcs(wb + (blk * 8 + 5) * 32);
            const uint32_t w6 = __ldcs(wb + (blk * 8 + 6) * 32);
            const uint32_t w7 = __ldcs(wb + (blk * 8 + 7) * 32);
            const float a = __half2float(__ldcs(wa + blk * 32));

            #pragma unroll 1
            for (int m = 0; m < M; ++m) {
                int dot = 0;
                #pragma unroll
                for (int p = 0; p < NPLANES; ++p) {
                    const int c = __popc(w0 ^ s_xp[m][blk][p][0])
                                + __popc(w1 ^ s_xp[m][blk][p][1])
                                + __popc(w2 ^ s_xp[m][blk][p][2])
                                + __popc(w3 ^ s_xp[m][blk][p][3])
                                + __popc(w4 ^ s_xp[m][blk][p][4])
                                + __popc(w5 ^ s_xp[m][blk][p][5])
                                + __popc(w6 ^ s_xp[m][blk][p][6])
                                + __popc(w7 ^ s_xp[m][blk][p][7]);
                    dot = (dot << 1) + c;
                }
                score[m] = fmaf(a, fmaf(static_cast<float>(dot), s_xs[m][blk], s_xb[m][blk]), score[m]);
            }
        }
    }

    // Write coalesced fp16 scores [M, N] and warp-aggregated 512-bin global histogram (zero SMEM atomic stalls!)
    __shared__ uint32_t s_hist[512];
    s_hist[tid] = 0u;
    s_hist[tid + 256] = 0u;
    __syncthreads();
    #pragma unroll 1
    for (int m = 0; m < M; ++m) {
        if (row < N) {
            float sc = score[m];
            if (!(sc >= -65000.0f && sc <= 65000.0f)) sc = (sc > 65000.0f) ? 65000.0f : -65000.0f;
            const __half h = __float2half_rn(sc);
            out_scores[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row)] = h;
            const uint32_t bin = half_to_ordered_u16(h) >> 7;
            const uint32_t active = __activemask();
            const uint32_t peer = __match_any_sync(active, bin);
            if (__ffs(peer) - 1 == lane) {
                atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peer)));
            }
        }
        __syncthreads();
        const uint32_t c0 = s_hist[tid];
        const uint32_t c1 = s_hist[tid + 256];
        s_hist[tid] = 0u;
        s_hist[tid + 256] = 0u;
        if (c0) atomicAdd(&g_hist[m * 512 + tid], c0);
        if (c1) atomicAdd(&g_hist[m * 512 + tid + 256], c1);
        if (m + 1 < M) __syncthreads();
    }
    pdl_trigger();
}

template <int Bits>
__device__ __forceinline__ void hint_lmhead_refine_impl(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_mscales,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ cand_ids,   // [M, K_max]
    const int32_t* __restrict__ cand_count, // [M] (nullable -> K_max)
    float* __restrict__ out_logits,         // [M, K_max]
    int M,
    int N,
    int K_max
) {
    using P = HintV2Params<Bits>;
    __shared__ uint4 sLut4_buf[Bits == 4 ? 256 : 1];
    pdl_wait();

    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) {
        pdl_trigger();
        return;
    }
    int k_use = K_max;
    if (cand_count != nullptr) {
        const int c = cand_count[m];
        if (c < k_use) k_use = c;
    }
    // Early-exit entire idle CTAs BEFORE loading 4 KB `kHint4Lut` into SMEM!
    if (static_cast<int>(blockIdx.x) * 4 >= k_use) {
        pdl_trigger();
        return;
    }
    if constexpr (Bits == 4) {
        for (int i = static_cast<int>(threadIdx.x); i < 256; i += static_cast<int>(blockDim.x)) {
            sLut4_buf[i] = kHint4Lut[i];
        }
        __syncthreads();
    }

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int ci = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (ci >= k_use) {
        pdl_trigger();
        return;
    }

    const int row = cand_ids[static_cast<size_t>(m) * static_cast<size_t>(K_max) + static_cast<size_t>(ci)];
    if (row < 0 || row >= N) {
        if (lane == 0u) out_logits[static_cast<size_t>(m) * static_cast<size_t>(K_max) + static_cast<size_t>(ci)] = -1e30f;
        pdl_trigger();
        return;
    }

    const int nb = 8; // K = 2048
    const size_t w_code_row_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_ms_row_stride   = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const uint8_t* w_codes_row = w_codes + static_cast<size_t>(row) * w_code_row_stride;
    const uint8_t* w_ms_row = (Bits == 8) ? nullptr : (w_mscales + static_cast<size_t>(row) * w_ms_row_stride);
    const int8_t* x_row = x_q + static_cast<size_t>(m) * 2048u;

    float acc = 0.0f;
    if constexpr (Bits == 4 || Bits == 5 || Bits == 8) {
        const uint32_t sub_blk = lane >> 4;   // 0 -> g, 1 -> g+1
        const uint32_t sub_lane = lane & 15u; // 0..15 (16 elems/lane)
        #pragma unroll
        for (int g = 0; g < 8; g += 2) {
            const int gb = g + static_cast<int>(sub_blk);
            const uint8_t* cb = w_codes_row + static_cast<size_t>(gb) * P::code_bytes_per_block;
            int32_t w0, w1, w2, w3;
            if constexpr (Bits == 8) {
                const int4 wv = *reinterpret_cast<const int4*>(cb + sub_lane * 16u);
                w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
            } else if constexpr (Bits == 4) {
                const uint8_t* mb = w_ms_row + static_cast<size_t>(gb) * P::mscales_bytes_per_block;
                const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                const uint2 pk = *reinterpret_cast<const uint2*>(cb + sub_lane * 8u);
                const uint4 tbl = sLut4_buf[sel];
                w0 = dec4_prmt_asm(tbl, pk.x & 0xFFFFu);
                w1 = dec4_prmt_asm(tbl, pk.x >> 16);
                w2 = dec4_prmt_asm(tbl, pk.y & 0xFFFFu);
                w3 = dec4_prmt_asm(tbl, pk.y >> 16);
            } else {
                const uint8_t* mb = w_ms_row + static_cast<size_t>(gb) * P::mscales_bytes_per_block;
                const uint32_t ms4 = *reinterpret_cast<const uint32_t*>(mb + (sub_lane & 12u));
                const uint32_t sel = (ms4 >> ((sub_lane & 3u) * 8u)) & 0xFFu;
                const uint2 pk = *reinterpret_cast<const uint2*>(cb + sub_lane * 8u);
                const uint32_t hi16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(cb + 128u + sub_lane * 2u));
                dec5_g16_prmt(__ldg(&kHint5Lut[sel][0]), __ldg(&kHint5Lut[sel][1]), pk, hi16, w0, w1, w2, w3);
            }
            const int4 xv = *reinterpret_cast<const int4*>(x_row + (static_cast<size_t>(gb) << 8) + sub_lane * 16u);
            int32_t dot = __dp4a(xv.x, w0, 0);
            dot = __dp4a(xv.y, w1, dot);
            dot = __dp4a(xv.z, w2, dot);
            dot = __dp4a(xv.w, w3, dot);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            const int32_t dot1 = __shfl_sync(0xFFFFFFFFu, dot, 16);
            if (lane == 0u) {
                const float ws0 = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(row)];
                const float xs0 = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m)];
                acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs0, ws0), acc);
                const float ws1 = w_scales[static_cast<size_t>(g + 1) * static_cast<size_t>(N) + static_cast<size_t>(row)];
                const float xs1 = x_s[static_cast<size_t>(g + 1) * static_cast<size_t>(M) + static_cast<size_t>(m)];
                acc = fmaf(static_cast<float>(dot1), ieee_mul_rn(xs1, ws1), acc);
            }
        }
    } else {
        // Single-owner `b256-plane` unpack + vectorized `__dp4a` for HINT5/HINT6 (0-ULP exact).
        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const uint8_t* cb = w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block;
            const uint8_t* mb = w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block;
            int32_t w0 = 0, w1 = 0;
            unpack_group8_i32x2<Bits>(cb, mb, lane, w0, w1);
            const int2 xv = *reinterpret_cast<const int2*>(x_row + (static_cast<size_t>(g) << 8) + static_cast<size_t>(lane) * 8u);
            int32_t dot = __dp4a(xv.x, w0, 0);
            dot = __dp4a(xv.y, w1, dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            if (lane == 0u) {
                const float ws = w_scales[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(row)];
                const float xs = x_s[static_cast<size_t>(g) * static_cast<size_t>(M) + static_cast<size_t>(m)];
                acc = fmaf(static_cast<float>(dot), ieee_mul_rn(xs, ws), acc);
            }
        }
    }
    if (lane == 0u) {
        out_logits[static_cast<size_t>(m) * static_cast<size_t>(K_max) + static_cast<size_t>(ci)] = acc;
    }
    pdl_trigger();
}

__device__ __forceinline__ uint64_t hint_splitmix64(uint64_t x) {
    uint64_t z = x + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

} // namespace qwen4_hint

extern "C" __global__ void hint_lmhead_pack_1b_w4_kernel(const uint8_t* wc, const uint8_t* wm, const float* ws, uint32_t* wb, __half* wa, int N) {
    qwen4_hint::hint_lmhead_pack_1b_impl<4>(wc, wm, ws, wb, wa, N);
}
extern "C" __global__ void hint_lmhead_pack_1b_w5_kernel(const uint8_t* wc, const uint8_t* wm, const float* ws, uint32_t* wb, __half* wa, int N) {
    qwen4_hint::hint_lmhead_pack_1b_impl<5>(wc, wm, ws, wb, wa, N);
}
extern "C" __global__ void hint_lmhead_pack_1b_w6_kernel(const uint8_t* wc, const uint8_t* wm, const float* ws, uint32_t* wb, __half* wa, int N) {
    qwen4_hint::hint_lmhead_pack_1b_impl<6>(wc, wm, ws, wb, wa, N);
}
extern "C" __global__ void hint_lmhead_pack_1b_w8_kernel(const uint8_t* wc, const uint8_t* wm, const float* ws, uint32_t* wb, __half* wa, int N) {
    qwen4_hint::hint_lmhead_pack_1b_impl<8>(wc, wm, ws, wb, wa, N);
}

// Grid: (M, 1, 1), Block: (256, 1, 1) -> encodes x_q to P-bit planes AND zeroes g_hist[M, 512] + cand_count[M]
extern "C" __global__ void __launch_bounds__(256) hint_lmhead_x_bplanes_kernel(
    const int8_t* __restrict__ x_q,     // [M, 2048]
    const float* __restrict__ x_s_bm,   // [8, M]
    uint32_t* __restrict__ x_planes,    // [M, 8, 4, 8]
    float* __restrict__ x_xs_eff,       // [M, 8]
    float* __restrict__ x_xb_eff,       // [M, 8]
    uint32_t* __restrict__ g_hist,      // [M, 512]
    int32_t* __restrict__ cand_count,   // [M]
    int M,
    int n_planes
) {
    qwen4_hint::pdl_wait();
    const int m = static_cast<int>(blockIdx.x);
    const int j = static_cast<int>(threadIdx.x); // 0..255
    if (m >= M) { qwen4_hint::pdl_trigger(); return; }
    // Zero per-row histogram (512 u32) and candidate counter (1 i32)
    g_hist[m * 512 + j] = 0u;
    g_hist[m * 512 + j + 256] = 0u;
    if (j == 0) cand_count[m] = 0;

    const int word = j >> 5;
    const int lane = j & 31;
    const int sh = 8 - n_planes;
    const float step_mul = 128.0f / static_cast<float>(1 << n_planes);
    const float bias_mul = 256.0f * static_cast<float>((1 << n_planes) - 1);

    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        const uint32_t u = static_cast<uint32_t>(static_cast<int>(x_q[static_cast<size_t>(m) * 2048u + static_cast<size_t>(blk * 256 + j)]) + 128);
        const uint32_t q = u >> sh;
        for (int p = 0; p < n_planes; ++p) {
            const uint32_t b = __ballot_sync(0xffffffffu, (q >> (n_planes - 1 - p)) & 1u);
            if (lane == 0) {
                x_planes[((m * 8 + blk) * 4 + p) * 8 + word] = b;
            }
        }
        if (j == blk) {
            const float step = x_s_bm[static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(m)] * step_mul;
            x_xs_eff[m * 8 + blk] = -2.0f * step;
            x_xb_eff[m * 8 + blk] = bias_mul * step;
        }
    }
    qwen4_hint::pdl_trigger();
}

#define QWEN4_DEF_SCREEN_1B(M_VAL, P_VAL)                                                           \
    extern "C" __global__ void __launch_bounds__(256, 3)                                            \
    hint_lmhead_screen_1b_m##M_VAL##_p##P_VAL##_kernel(                                             \
        const uint32_t* __restrict__ w_bits,                                                        \
        const __half* __restrict__ w_alpha,                                                         \
        const uint32_t* __restrict__ x_planes,                                                      \
        const float* __restrict__ x_xs_eff,                                                         \
        const float* __restrict__ x_xb_eff,                                                         \
        __half* __restrict__ out_scores,                                                            \
        uint32_t* __restrict__ g_hist,                                                              \
        int N                                                                                       \
    ) {                                                                                             \
        qwen4_hint::hint_lmhead_screen_1b_verify_impl<M_VAL, P_VAL>(                                \
            w_bits, w_alpha, x_planes, x_xs_eff, x_xb_eff, out_scores, g_hist, N                    \
        );                                                                                          \
    }

QWEN4_DEF_SCREEN_1B(1, 2)
QWEN4_DEF_SCREEN_1B(2, 2)
QWEN4_DEF_SCREEN_1B(3, 2)
QWEN4_DEF_SCREEN_1B(4, 2)
QWEN4_DEF_SCREEN_1B(5, 2)
QWEN4_DEF_SCREEN_1B(6, 2)
QWEN4_DEF_SCREEN_1B(7, 2)
QWEN4_DEF_SCREEN_1B(8, 2)

QWEN4_DEF_SCREEN_1B(1, 3)
QWEN4_DEF_SCREEN_1B(2, 3)
QWEN4_DEF_SCREEN_1B(3, 3)
QWEN4_DEF_SCREEN_1B(4, 3)
QWEN4_DEF_SCREEN_1B(5, 3)
QWEN4_DEF_SCREEN_1B(6, 3)
QWEN4_DEF_SCREEN_1B(7, 3)
QWEN4_DEF_SCREEN_1B(8, 3)
#undef QWEN4_DEF_SCREEN_1B

// MTP Tier-0 1-bit screen (M=1, 2 planes, L2-resident 24,576 static + 1,024 dynamic dvocab slots, 128 thr x 200 CTAs -> 100% SM occupancy!)
extern "C" __global__ void __launch_bounds__(128, 4) hint_lmhead_screen_1b_mtp_t0_p3_kernel(
    const uint32_t* __restrict__ w_bits,   // [N_vocab/32, 64, 32]
    const __half* __restrict__ w_alpha,    // [N_vocab/32, 8, 32]
    const int32_t* __restrict__ dvocab,    // [n_static + n_dyn]
    const uint32_t* __restrict__ x_planes, // [1, 8, 4, 8]
    const float* __restrict__ x_xs_eff,    // [8]
    const float* __restrict__ x_xb_eff,    // [8]
    __half* __restrict__ out_scores,       // [n_total]
    uint32_t* __restrict__ g_hist,         // [512]
    int n_static,
    int n_total,
    int N_vocab
) {
    qwen4_hint::pdl_wait();
    __shared__ uint32_t s_xp[8][2][8];
    __shared__ float s_xs[8];
    __shared__ float s_xb[8];
    __shared__ uint32_t s_hist[512];
    const int tid = static_cast<int>(threadIdx.x);
    {
        const int word = tid & 7;
        const int tmp = tid >> 3;
        const int p = tmp & 1;
        const int blk = tmp >> 1;
        s_xp[blk][p][word] = x_planes[(blk * 4 + p) * 8 + word];
    }
    if (tid < 8) {
        s_xs[tid] = x_xs_eff[tid];
        s_xb[tid] = x_xb_eff[tid];
    }
    s_hist[tid] = 0u;
    s_hist[tid + 128] = 0u;
    s_hist[tid + 256] = 0u;
    s_hist[tid + 384] = 0u;
    __syncthreads();

    const int slot_idx = static_cast<int>(blockIdx.x) * 128 + tid;
    int row = -1;
    if (slot_idx < n_static) {
        row = slot_idx;
    } else if (slot_idx < n_total) {
        const int r = dvocab[slot_idx];
        if (r >= 0 && r < N_vocab) row = r;
    }

    if (slot_idx < n_total) {
        float sc = -65000.0f;
        if (row >= 0) {
            sc = 0.0f;
            const int tile32 = row >> 5;
            const int sub = row & 31;
            const uint32_t* wb = w_bits + static_cast<size_t>(tile32) * (64u * 32u) + static_cast<size_t>(sub);
            const __half* wa = w_alpha + static_cast<size_t>(tile32) * (8u * 32u) + static_cast<size_t>(sub);
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                const uint32_t w0 = __ldg(wb + (blk * 8 + 0) * 32);
                const uint32_t w1 = __ldg(wb + (blk * 8 + 1) * 32);
                const uint32_t w2 = __ldg(wb + (blk * 8 + 2) * 32);
                const uint32_t w3 = __ldg(wb + (blk * 8 + 3) * 32);
                const uint32_t w4 = __ldg(wb + (blk * 8 + 4) * 32);
                const uint32_t w5 = __ldg(wb + (blk * 8 + 5) * 32);
                const uint32_t w6 = __ldg(wb + (blk * 8 + 6) * 32);
                const uint32_t w7 = __ldg(wb + (blk * 8 + 7) * 32);
                const float a = __half2float(__ldg(wa + blk * 32));
                const int c0 = __popc(w0 ^ s_xp[blk][0][0]) + __popc(w1 ^ s_xp[blk][0][1])
                             + __popc(w2 ^ s_xp[blk][0][2]) + __popc(w3 ^ s_xp[blk][0][3])
                             + __popc(w4 ^ s_xp[blk][0][4]) + __popc(w5 ^ s_xp[blk][0][5])
                             + __popc(w6 ^ s_xp[blk][0][6]) + __popc(w7 ^ s_xp[blk][0][7]);
                const int c1 = __popc(w0 ^ s_xp[blk][1][0]) + __popc(w1 ^ s_xp[blk][1][1])
                             + __popc(w2 ^ s_xp[blk][1][2]) + __popc(w3 ^ s_xp[blk][1][3])
                             + __popc(w4 ^ s_xp[blk][1][4]) + __popc(w5 ^ s_xp[blk][1][5])
                             + __popc(w6 ^ s_xp[blk][1][6]) + __popc(w7 ^ s_xp[blk][1][7]);
                const int dot = (c0 << 1) + c1;
                sc = fmaf(a, fmaf(static_cast<float>(dot), s_xs[blk], s_xb[blk]), sc);
            }
            if (!(sc >= -65000.0f && sc <= 65000.0f)) sc = (sc > 65000.0f) ? 65000.0f : -65000.0f;
            const __half h = __float2half_rn(sc);
            out_scores[slot_idx] = h;
            const uint32_t bin = qwen4_hint::half_to_ordered_u16(h) >> 7;
            const uint32_t active = __activemask();
            const uint32_t peer = __match_any_sync(active, bin);
            if (__ffs(peer) - 1 == (tid & 31)) {
                atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peer)));
            }
        } else {
            out_scores[slot_idx] = __float2half_rn(-65000.0f);
        }
    }
    __syncthreads();
    const uint32_t c0 = s_hist[tid];
    const uint32_t c1 = s_hist[tid + 128];
    const uint32_t c2 = s_hist[tid + 256];
    const uint32_t c3 = s_hist[tid + 384];
    if (c0) atomicAdd(&g_hist[tid], c0);
    if (c1) atomicAdd(&g_hist[tid + 128], c1);
    if (c2) atomicAdd(&g_hist[tid + 256], c2);
    if (c3) atomicAdd(&g_hist[tid + 384], c3);
    qwen4_hint::pdl_trigger();
}

// Global histogram cutoff -> collect exact global top ~target_min..max_cand distinct vocab IDs (zero CTA crowding!)
// Grid: (128, M, 1) for Verify N=248K or (32, 1, 1) for MTP Tier-0 N=25.6K; Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) hint_lmhead_select_global_kernel(
    const __half* __restrict__ scores,     // [M, N]
    const uint32_t* __restrict__ g_hist,   // [M, 512]
    const int32_t* __restrict__ dvocab,    // nullable (when non-null & idx >= n_static -> dvocab[idx])
    int32_t* __restrict__ out_cand,        // [M, K_max]
    int32_t* __restrict__ cand_count,      // [M]
    int N,
    int n_static,
    int K_max,
    int target_min
) {
    qwen4_hint::pdl_wait();
    const int m = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ uint32_t s_hist[512];
    __shared__ uint32_t s_bcut;
    s_hist[tid] = g_hist[m * 512 + tid];
    s_hist[tid + 256] = g_hist[m * 512 + tid + 256];
    __syncthreads();

    if (tid == 0) {
        uint32_t cum = 0u;
        uint32_t bcut = 0u;
        for (int b = 511; b >= 0; --b) {
            const uint32_t c = s_hist[b];
            const uint32_t next = cum + c;
            if (next >= static_cast<uint32_t>(target_min)) {
                if (next <= static_cast<uint32_t>(K_max)) {
                    bcut = static_cast<uint32_t>(b);
                } else if (cum >= 64u) {
                    bcut = static_cast<uint32_t>(b + 1);
                } else {
                    bcut = static_cast<uint32_t>(b);
                }
                break;
            }
            cum = next;
        }
        s_bcut = bcut;
    }
    __syncthreads();

    const uint32_t bcut = s_bcut;
    const __half* sc_row = scores + static_cast<size_t>(m) * static_cast<size_t>(N);
    int32_t* dst = out_cand + static_cast<size_t>(m) * static_cast<size_t>(K_max);
    int32_t* cnt_p = cand_count + m;

    // 128-bit vectorized `uint4` scan (8 `__half` per load = 8x fewer load instructions, 100% coalesced!)
    const int n_vec8 = N >> 3;
    const uint4* sc_v8 = reinterpret_cast<const uint4*>(sc_row);
    const int stride_v8 = static_cast<int>(gridDim.x) * 256;
    const int lane = tid & 31;
    for (int vi = static_cast<int>(blockIdx.x) * 256 + tid; vi < n_vec8; vi += stride_v8) {
        const uint4 pk = __ldg(sc_v8 + vi);
        const uint32_t words[4] = { pk.x, pk.y, pk.z, pk.w };
        const int base_idx = vi << 3;
        int local_ids[8];
        int n_loc = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t ww = words[w];
            const uint16_t u0 = static_cast<uint16_t>(ww & 0xFFFFu);
            const uint32_t o0 = (u0 & 0x8000u) ? (~u0 & 0xFFFFu) : (u0 | 0x8000u);
            if ((o0 >> 7) >= bcut) {
                const int idx = base_idx + w * 2;
                const int r = (dvocab == nullptr || idx < n_static) ? idx : dvocab[idx];
                if (r >= 0) local_ids[n_loc++] = r;
            }
            const uint16_t u1 = static_cast<uint16_t>(ww >> 16);
            const uint32_t o1 = (u1 & 0x8000u) ? (~u1 & 0xFFFFu) : (u1 | 0x8000u);
            if ((o1 >> 7) >= bcut) {
                const int idx = base_idx + w * 2 + 1;
                const int r = (dvocab == nullptr || idx < n_static) ? idx : dvocab[idx];
                if (r >= 0) local_ids[n_loc++] = r;
            }
        }
        // Warp-aggregated prefix sum of n_loc (1 single atomicAdd per warp when any thread has matches!)
        if (__any_sync(0xffffffffu, n_loc > 0)) {
            int pref = n_loc;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, pref, off);
                if (lane >= off) pref += v;
            }
            const int tot_warp = __shfl_sync(0xffffffffu, pref, 31);
            int base_slot = 0;
            if (lane == 0) base_slot = atomicAdd(cnt_p, tot_warp);
            base_slot = __shfl_sync(0xffffffffu, base_slot, 0);
            const int my_slot = base_slot + (pref - n_loc);
            for (int k = 0; k < n_loc; ++k) {
                if (my_slot + k < K_max) dst[my_slot + k] = local_ids[k];
            }
        }
    }
    // Tail if N not multiple of 8 (N=248320 and N=25600 are both multiples of 256!)
    if ((N & 7) != 0 && blockIdx.x == 0 && tid < (N & 7)) {
        const int idx = (n_vec8 << 3) + tid;
        const uint32_t bin = qwen4_hint::half_to_ordered_u16(sc_row[idx]) >> 7;
        if (bin >= bcut) {
            const int r = (dvocab == nullptr || idx < n_static) ? idx : dvocab[idx];
            if (r >= 0) {
                const int slot = atomicAdd(cnt_p, 1);
                if (slot < K_max) dst[slot] = r;
            }
        }
    }
    qwen4_hint::pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(128, 4) hint_lmhead_refine_w4_kernel(
    const int8_t* x_q, const float* x_s, const uint8_t* wc, const uint8_t* wm, const float* ws,
    const int32_t* cand_ids, const int32_t* cand_count, float* out_logits, int M, int N, int K_max
) { qwen4_hint::hint_lmhead_refine_impl<4>(x_q, x_s, wc, wm, ws, cand_ids, cand_count, out_logits, M, N, K_max); }

extern "C" __global__ void __launch_bounds__(128, 4) hint_lmhead_refine_w5_kernel(
    const int8_t* x_q, const float* x_s, const uint8_t* wc, const uint8_t* wm, const float* ws,
    const int32_t* cand_ids, const int32_t* cand_count, float* out_logits, int M, int N, int K_max
) { qwen4_hint::hint_lmhead_refine_impl<5>(x_q, x_s, wc, wm, ws, cand_ids, cand_count, out_logits, M, N, K_max); }

extern "C" __global__ void __launch_bounds__(128, 4) hint_lmhead_refine_w6_kernel(
    const int8_t* x_q, const float* x_s, const uint8_t* wc, const uint8_t* wm, const float* ws,
    const int32_t* cand_ids, const int32_t* cand_count, float* out_logits, int M, int N, int K_max
) { qwen4_hint::hint_lmhead_refine_impl<6>(x_q, x_s, wc, wm, ws, cand_ids, cand_count, out_logits, M, N, K_max); }

extern "C" __global__ void __launch_bounds__(128, 4) hint_lmhead_refine_w8_kernel(
    const int8_t* x_q, const float* x_s, const uint8_t* wc, const uint8_t* wm, const float* ws,
    const int32_t* cand_ids, const int32_t* cand_count, float* out_logits, int M, int N, int K_max
) { qwen4_hint::hint_lmhead_refine_impl<8>(x_q, x_s, wc, wm, ws, cand_ids, cand_count, out_logits, M, N, K_max); }

// Grid: (1, M, 1), Block: (256, 1, 1) -> exact argmax over refined candidates + system fence to pinned host!
extern "C" __global__ void __launch_bounds__(256) hint_lmhead_cand_argmax_kernel(
    const float* __restrict__ cand_logits, // [M, K_max]
    const int32_t* __restrict__ cand_ids,  // [M, K_max]
    const int32_t* __restrict__ cand_count,// [M]
    int K_max,
    int32_t* __restrict__ out_tok          // [M] pinned host
) {
    qwen4_hint::pdl_wait();
    const int m = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    int k_use = K_max;
    if (cand_count != nullptr) {
        const int c = cand_count[m];
        if (c < k_use) k_use = c;
    }
    const float* lg = cand_logits + static_cast<size_t>(m) * static_cast<size_t>(K_max);
    const int32_t* ids = cand_ids + static_cast<size_t>(m) * static_cast<size_t>(K_max);

    float best_v = -1e30f;
    int best_id = 0x7fffffff;
    for (int i = tid; i < k_use; i += 256) {
        const int id = ids[i];
        if (id >= 0) {
            const float v = lg[i];
            if (v > best_v || (v == best_v && id < best_id)) { best_v = v; best_id = id; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, best_id, off);
        if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int s_id[8];
    if ((tid & 31) == 0) { s_v[tid >> 5] = best_v; s_id[tid >> 5] = best_id; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0]; int bi = s_id[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_id[w] < bi)) { bv = s_v[w]; bi = s_id[w]; }
        }
        __threadfence_system();
        *reinterpret_cast<volatile int32_t*>(out_tok + m) = (bi == 0x7fffffff) ? 0 : bi;
    }
    qwen4_hint::pdl_trigger();
}

// Grid: (1, 1, 1), Block: (256, 1, 1) -> MTP exact argmax + strict-IEEE softmax top_prob over refined candidates!
extern "C" __global__ void __launch_bounds__(256) hint_lmhead_cand_top_prob_kernel(
    const float* __restrict__ cand_logits,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_count,
    int K_max,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_prob
) {
    qwen4_hint::pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    int k_use = K_max;
    if (cand_count != nullptr) {
        const int c = cand_count[0];
        if (c < k_use) k_use = c;
    }
    float best_v = -1e30f;
    int best_id = 0x7fffffff;
    for (int i = tid; i < k_use; i += 256) {
        const int id = cand_ids[i];
        if (id >= 0) {
            const float v = cand_logits[i];
            if (v > best_v || (v == best_v && id < best_id)) { best_v = v; best_id = id; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, best_id, off);
        if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int s_id[8];
    __shared__ float s_max;
    if ((tid & 31) == 0) { s_v[tid >> 5] = best_v; s_id[tid >> 5] = best_id; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0]; int bi = s_id[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_id[w] < bi)) { bv = s_v[w]; bi = s_id[w]; }
        }
        s_max = bv;
        *out_id = (bi == 0x7fffffff) ? 0 : bi;
    }
    __syncthreads();

    const float mx = s_max;
    float sum_e = 0.0f;
    for (int i = tid; i < k_use; i += 256) {
        if (cand_ids[i] >= 0) {
            const float d = cand_logits[i] - mx;
            if (d > -80.0f) sum_e += expf(d);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xffffffffu, sum_e, off);
    if ((tid & 31) == 0) s_v[tid >> 5] = sum_e;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        *out_prob = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
    }
    qwen4_hint::pdl_trigger();
}

// Grid: (1, M, 1), Block: (256, 1, 1) -> Model Card exact top-K (K <= 64) + temp + min_p + top_p sampler over refined candidates!
extern "C" __global__ void __launch_bounds__(256) hint_lmhead_cand_sampler_topk_kernel(
    const float* __restrict__ cand_logits, // [M, K_max]
    const int32_t* __restrict__ cand_ids,  // [M, K_max]
    const int32_t* __restrict__ cand_count,// [M]
    int K_max,
    int top_k,
    float temperature,
    float top_p,
    float min_p,
    uint64_t seed,
    uint64_t counter0,
    int32_t* __restrict__ out_sampled      // [M] pinned host
) {
    qwen4_hint::pdl_wait();
    const int m = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    int k_use_cand = K_max;
    if (cand_count != nullptr) {
        const int c = cand_count[m];
        if (c < k_use_cand) k_use_cand = c;
    }
    const float* lg = cand_logits + static_cast<size_t>(m) * static_cast<size_t>(K_max);
    const int32_t* ids = cand_ids + static_cast<size_t>(m) * static_cast<size_t>(K_max);

    __shared__ float s_lg[2048];
    __shared__ int32_t s_ids[2048];
    __shared__ float s_topv[64];
    __shared__ int32_t s_topid[64];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_wpos[8];

    const int n_c = (k_use_cand < 2048) ? k_use_cand : 2048;
    for (int i = tid; i < n_c; i += 256) {
        const int id = ids[i];
        s_ids[i] = id;
        s_lg[i] = (id >= 0) ? lg[i] : -1e30f;
    }
    __syncthreads();

    const int k_use = (top_k < 1) ? 1 : (top_k > 64) ? 64 : top_k;
    for (int step = 0; step < k_use; ++step) {
        float bv = -1e30f;
        int bi = 0x7fffffff;
        int bpos = -1;
        for (int i = tid; i < n_c; i += 256) {
            const int id = s_ids[i];
            if (id >= 0) {
                const float v = s_lg[i];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bpos = i; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int op = __shfl_xor_sync(0xffffffffu, bpos, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bpos = op; }
        }
        if ((tid & 31) == 0) { s_wv[tid >> 5] = bv; s_wi[tid >> 5] = bi; s_wpos[tid >> 5] = bpos; }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wv[0]; int gi = s_wi[0]; int gp = s_wpos[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi)) { gv = s_wv[w]; gi = s_wi[w]; gp = s_wpos[w]; }
            }
            s_topv[step] = gv;
            s_topid[step] = (gi == 0x7fffffff) ? 0 : gi;
            if (gp >= 0) { s_lg[gp] = -1e30f; s_ids[gp] = -1; }
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
        const float v0 = s_topv[0];
        float probs[64];
        float sum_p = 0.0f;
        for (int i = 0; i < k_use; ++i) {
            const float p = (s_topv[i] > -1e29f) ? expf((s_topv[i] - v0) * inv_t) : 0.0f;
            probs[i] = p;
            sum_p += p;
        }
        if (sum_p <= 0.0f) {
            __threadfence_system();
            *reinterpret_cast<volatile int32_t*>(out_sampled + m) = s_topid[0];
        } else {
            const float inv_sum = 1.0f / sum_p;
            const float p0 = probs[0] * inv_sum;
            const float mp_thr = (min_p > 0.0f && min_p < 1.0f) ? (p0 * min_p) : 0.0f;
            int keep = 1;
            float kept_sum = p0;
            probs[0] = p0;
            for (int i = 1; i < k_use; ++i) {
                const float pi = probs[i] * inv_sum;
                if (pi < mp_thr) break;
                if (top_p > 0.0f && top_p < 1.0f && kept_sum >= top_p) break;
                probs[i] = pi;
                kept_sum += pi;
                keep = i + 1;
            }
            const uint64_t r = qwen4_hint::hint_splitmix64(seed ^ ((counter0 + static_cast<uint64_t>(m)) * 0x9E3779B97F4A7C15ULL));
            const float u = static_cast<float>(r >> 40) * (1.0f / 16777216.0f) * kept_sum;
            float cdf = 0.0f;
            int picked = s_topid[0];
            for (int i = 0; i < keep; ++i) {
                cdf += probs[i];
                if (u <= cdf || i == keep - 1) { picked = s_topid[i]; break; }
            }
            __threadfence_system();
            *reinterpret_cast<volatile int32_t*>(out_sampled + m) = picked;
        }
    }
    qwen4_hint::pdl_trigger();
}

#endif  // QWEN4_CUDA_HINT_DENSE_CU_INCLUDED
