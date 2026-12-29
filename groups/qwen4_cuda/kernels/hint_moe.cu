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
    if (n >= N || p >= num_pairs) return;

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
        unpack_group8_i32x2<Bits>(
            w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block,
            (Bits == 8) ? nullptr : (w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block),
            lane,
            w0,
            w1
        );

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
    constexpr int S_STRIDE = 272;

    const int tm = static_cast<int>(blockIdx.y);
    if (tm >= num_m_tiles) return;
    const int e = tile_expert[tm];
    const int start = tile_start[tm];
    const int count = tile_count[tm];
    if (e < 0 || count <= 0) return;

    __shared__ alignas(16) int8_t sA[BM][S_STRIDE];
    __shared__ alignas(16) int8_t sB[BN][S_STRIDE];
    __shared__ alignas(16) int32_t sC[8][256];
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

}  // namespace qwen4_hint

// ----------------------------------------------------------------------------
// Explicit `extern "C"` instantiations for Bits in {2, 3, 4, 5, 6, 8} (F32 + BF16).
// ----------------------------------------------------------------------------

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
