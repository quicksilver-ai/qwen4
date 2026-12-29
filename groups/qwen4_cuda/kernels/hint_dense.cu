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
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int n = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (n >= N) return;

    const int m0 = static_cast<int>(blockIdx.y) * 16;
    const int m_cnt = (M - m0 < 16) ? (M - m0) : 16;
    if (m_cnt <= 0) return;

    const int nb = K >> 8;
    const size_t w_code_row_stride = static_cast<size_t>(nb) * P::code_bytes_per_block;
    const size_t w_ms_row_stride   = static_cast<size_t>(nb) * P::mscales_bytes_per_block;
    const uint8_t* w_codes_row = w_codes + static_cast<size_t>(n) * w_code_row_stride;
    const uint8_t* w_ms_row = (Bits == 8) ? nullptr : (w_mscales + static_cast<size_t>(n) * w_ms_row_stride);

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int g = 0; g < nb; ++g) {
        int32_t w0, w1;
        unpack_group8_i32x2<Bits>(
            w_codes_row + static_cast<size_t>(g) * P::code_bytes_per_block,
            (Bits == 8) ? nullptr : (w_ms_row + static_cast<size_t>(g) * P::mscales_bytes_per_block),
            lane,
            w0,
            w1
        );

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
    constexpr int S_STRIDE = 272;  // 256 + 16 padding -> 16-byte aligned, bank-conflict-free

    __shared__ alignas(16) int8_t sA[BM][S_STRIDE];
    __shared__ alignas(16) int8_t sB[BN][S_STRIDE];
    __shared__ alignas(16) int32_t sC[8][256];  // 16x16 staging per warp (8 warps x 1 KiB)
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

}  // namespace qwen4_hint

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

#endif  // QWEN4_CUDA_HINT_DENSE_CU_INCLUDED
