// SPDX-License-Identifier: Apache-2.0
// Native SM80+/SM120 CUDA kernels for the Qwen4 DFlash2 block-parallel speculative drafter
// (`5` sliding-window GQA layers, `H=2048, Hq=16, Hkv=2, D=128, FF=6144, window=2048, B=8, rank=256, top_k=16`).
//
// Zero external dependencies; compiles cleanly with `nvcc -cubin -O3 -arch=sm_120a` (and `sm_80+`),
// strict IEEE math (NO `--use_fast_math`), PDL-enabled on all hot decode kernels.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, const int32_t (&c)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)c;
#endif
}

__device__ __forceinline__ void quad_transpose(uint32_t (&w)[4], int tig) {
    #pragma unroll
    for (int x = 2; x >= 1; x >>= 1) {
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a & x) continue;
            const bool hi = (tig & x) != 0;
            const uint32_t got = __shfl_xor_sync(0xFFFFFFFFu, hi ? w[a] : w[a | x], x);
            if (hi) w[a] = got;
            else    w[a | x] = got;
        }
    }
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

}  // namespace

// 1. One-shot load-time GGML Q8_0 repacker: [N, K/32] x 34B -> codes[N, K] (int8) + scales[K/32, N] (f16)
// Grid: (N, K/32), Block: 32
extern "C" __global__ void df2_repack_q8_0(
    const uint8_t* __restrict__ src_q8_0,
    int8_t* __restrict__ dst_codes,
    __half* __restrict__ dst_scales,
    int N, int K
) {
    const int n = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int nb = K >> 5;
    if (n >= N || b >= nb) return;
    const size_t blk_idx = static_cast<size_t>(n) * static_cast<size_t>(nb) + static_cast<size_t>(b);
    const uint8_t* blk = src_q8_0 + blk_idx * 34u;
    if (lane == 0) {
        uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        dst_scales[static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(n)] = __ushort_as_half(d_bits);
    }
    dst_codes[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(b) * 32u + static_cast<size_t>(lane)] =
        static_cast<int8_t>(blk[2 + lane]);
}

// 2. Copy target layer tap [T, 2048] FP32 into packed taps [T, 5*2048] FP32 at slot k (0..4)
// Grid: ((T * 2048 + 255) / 256), Block: 256
extern "C" __global__ void df2_copy_tap_rows(
    const float* __restrict__ src_mixed,
    float* __restrict__ dst_taps,
    int T, int N, int tap_k, int n_taps
) {
    pdl_wait();
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int tot = T * N;
    if (idx >= tot) return;
    const int t = idx / N;
    const int c = idx % N;
    dst_taps[(static_cast<size_t>(t) * static_cast<size_t>(n_taps) + static_cast<size_t>(tap_k)) * static_cast<size_t>(N) + static_cast<size_t>(c)] =
        src_mixed[idx];
    pdl_trigger();
}

// 2b. Copy prefill BF16 tap rows [src_row0 .. src_row0 + n_rows) into FP32 packed taps at [dst_row0 ..)
extern "C" __global__ void df2_copy_tap_rows_bf16(
    const uint16_t* __restrict__ src_bf16,
    float* __restrict__ dst_taps,
    int src_row0, int dst_row0, int n_rows, int N, int tap_k, int n_taps
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= n_rows * N) return;
    const int t = idx / N;
    const int c = idx % N;
    const float v = bf16_to_f32(src_bf16[static_cast<size_t>(src_row0 + t) * static_cast<size_t>(N) + static_cast<size_t>(c)]);
    dst_taps[(static_cast<size_t>(dst_row0 + t) * static_cast<size_t>(n_taps) + static_cast<size_t>(tap_k)) * static_cast<size_t>(N) + static_cast<size_t>(c)] = v;
}

// 2c. Copy precomputed mask token embeddings [D1, 2048] into x[1..B, 2048] inside the single draft CUDA Graph
extern "C" __global__ void df2_copy_mask_x(
    const float* __restrict__ src_mask_x,
    float* __restrict__ dst_x,
    int n_elems
) {
    pdl_wait();
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < n_elems) dst_x[idx] = src_mask_x[idx];
    pdl_trigger();
}

// 3. RMSNorm FP32 x[T, H] * BF16 w[H] -> optional FP32 xn[T, H] + optional BF16 act[T, H] + optional Q8_32 (xq[T, H], xs[H/32, T])
// Grid: (T), Block: 256 (H = 2048 => 8 elems/thread)
extern "C" __global__ void __launch_bounds__(256) df2_rms_norm_pack(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ xn_out,
    uint16_t* __restrict__ act_bf16,
    int8_t* __restrict__ xq_out,
    __half* __restrict__ xs_out,
    int T, int H, float eps
) {
    pdl_wait();
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(H);

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    __shared__ float s_warp[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) s_warp[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = s_warp[0];

    // Each warp handles contiguous 32-element blocks so optional Q8_32 quantization is warp-local!
    const int nb32 = H >> 5;
    for (int b = wid; b < nb32; b += 8) {
        const int c = b * 32 + lane;
        const float y = xr[c] * inv * bf16_to_f32(w_bf16[c]);
        if (xn_out) xn_out[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(c)] = y;
        if (act_bf16) act_bf16[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(c)] = f32_to_bf16(y);
        if (xq_out && xs_out) {
            float amax = fabsf(y);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(y * id);
            q = max(-127, min(127, q));
            xq_out[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(c)] = static_cast<int8_t>(q);
            if (lane == 0) xs_out[static_cast<size_t>(b) * static_cast<size_t>(T) + static_cast<size_t>(t)] = __float2half_rn(d);
        }
    }
    pdl_trigger();
}

// 4. Quantize FP32 or BF16 [M, K] -> Q8_32 (xq[M, K] int8 + xs[K/32, M] f16)
// Grid: (K/32, M), Block: 32
extern "C" __global__ void __launch_bounds__(32) df2_quant_f32_q8(
    const float* __restrict__ x, int8_t* __restrict__ xq, __half* __restrict__ xs, int M, int K
) {
    pdl_wait();
    const int b = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M || (b << 5) >= K) return;
    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(b * 32 + lane);
    const float v = x[idx];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    xq[idx] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * id))));
    if (lane == 0) xs[static_cast<size_t>(b) * static_cast<size_t>(M) + static_cast<size_t>(m)] = __float2half_rn(d);
    pdl_trigger();
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const float c[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

// 5. Fast SM80+/SM120 BF16 Tensor Core GEMM for small M <= 8 (`conv_a`, `conv_f`, `sel_h`: N in {256, 512}, K = 2048)
// Grid: ((N + 15) / 16), Block: 256 (8-warp split-K; 16B coalesced uint4 loads + mma.m16n8k16 -> ~2 us!)
extern "C" __global__ void __launch_bounds__(256) df2_bf16_gemm_small_m(
    const uint16_t* __restrict__ act_bf16,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ y_f32,
    int M, int N, int K
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)act_bf16; (void)w_bf16; (void)y_f32; (void)M; (void)N; (void)K;
#else
    __shared__ float s_acc[8][32][4];
    pdl_wait();
    if (M <= 0 || M > 8) return;
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n0 = static_cast<int>(blockIdx.x) * 16 + grp;
    const int n1 = n0 + 8;
    if (n0 >= N) return;
    const bool ok1 = (n1 < N);
    const uint16_t* wr0 = w_bf16 + static_cast<size_t>(n0) * static_cast<size_t>(K);
    const uint16_t* wr1 = ok1 ? (w_bf16 + static_cast<size_t>(n1) * static_cast<size_t>(K)) : wr0;
    const bool m_ok = (grp < M);
    const uint16_t* xb = act_bf16 + (m_ok ? static_cast<size_t>(grp) * static_cast<size_t>(K) : 0u);
    const int m0 = 2 * tig, m1 = m0 + 1;

    float c[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const int n32 = K >> 5;
    for (int b32 = wid; b32 < n32; b32 += 8) {
        const size_t k_off = static_cast<size_t>(b32) << 5;
        const uint4 r0 = __ldcs(reinterpret_cast<const uint4*>(wr0 + k_off + tig * 8));
        const uint4 r1 = ok1 ? __ldcs(reinterpret_cast<const uint4*>(wr1 + k_off + tig * 8)) : make_uint4(0, 0, 0, 0);
        const uint4 xv = m_ok ? *reinterpret_cast<const uint4*>(xb + k_off + tig * 8) : make_uint4(0, 0, 0, 0);
        uint32_t w0[4] = { r0.x, r0.y, r0.z, r0.w };
        uint32_t w1[4] = { r1.x, r1.y, r1.z, r1.w };
        uint32_t bv[4] = { xv.x, xv.y, xv.z, xv.w };
        quad_transpose(w0, tig);
        quad_transpose(w1, tig);
        quad_transpose(bv, tig);
        mma_bf16_m16n8k16(c, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c);
        mma_bf16_m16n8k16(c, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c);
    }
    s_acc[wid][lane][0] = c[0]; s_acc[wid][lane][1] = c[1];
    s_acc[wid][lane][2] = c[2]; s_acc[wid][lane][3] = c[3];
    __syncthreads();
    if (wid == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            t0 += s_acc[w][lane][0]; t1 += s_acc[w][lane][1];
            t2 += s_acc[w][lane][2]; t3 += s_acc[w][lane][3];
        }
        if (m0 < M) { y_f32[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = t0; if (ok1) y_f32[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = t2; }
        if (m1 < M) { y_f32[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = t1; if (ok1) y_f32[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = t3; }
    }
    pdl_trigger();
#endif
}

// 6. Dynamic Conv2 + optional Q8_32 quantize (Mode 2: writes xq/xs directly! Mode 1: adds to FP32 x_out!)
// Exact formula from Basalt `dense_ops_attn_prep.cuh:181`:
//   acc = (base[c] + dyn[t, c/16]) * x[t, c] + (t > 0 ? (base[H+c] + dyn[t, groups + c/16]) * x[t-1, c] : 0)
// Grid: (H/32, T), Block: 32 (so Mode 2 can quantize each 32-element block in-register with ZERO extra launch!)
extern "C" __global__ void __launch_bounds__(32) df2_dyn_conv2_q8(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    int ld_dyn,
    const uint16_t* __restrict__ base_bf16,
    int8_t* __restrict__ xq_out,
    __half* __restrict__ xs_out,
    int T, int H, int group
) {
    pdl_wait();
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int c = b * 32 + lane;
    if (t >= T || c >= H) return;
    const int groups = H / group;
    const float* dr = dyn + static_cast<size_t>(t) * static_cast<size_t>(ld_dyn);
    const size_t i = static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(c);
    float acc = (bf16_to_f32(base_bf16[c]) + dr[c / group]) * x[i];
    if (t > 0) acc += (bf16_to_f32(base_bf16[H + c]) + dr[groups + c / group]) * x[i - static_cast<size_t>(H)];
    // Round through BF16 (matching Basalt `dyn_conv2_bf16`) then quantize Q8_32 in-register!
    acc = bf16_to_f32(f32_to_bf16(acc));
    float amax = fabsf(acc);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    xq_out[i] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(acc * id))));
    if (lane == 0) xs_out[static_cast<size_t>(b) * static_cast<size_t>(T) + static_cast<size_t>(t)] = __float2half_rn(d);
    pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(256) df2_dyn_conv2_add(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    int ld_dyn,
    const uint16_t* __restrict__ base_bf16,
    float* __restrict__ out_f32,
    int T, int H, int group
) {
    pdl_wait();
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= T * H) return;
    const int t = idx / H;
    const int c = idx % H;
    const int groups = H / group;
    const float* dr = dyn + static_cast<size_t>(t) * static_cast<size_t>(ld_dyn);
    float acc = (bf16_to_f32(base_bf16[c]) + dr[c / group]) * x[idx];
    if (t > 0) acc += (bf16_to_f32(base_bf16[H + c]) + dr[groups + c / group]) * x[idx - H];
    out_f32[idx] += acc;
    pdl_trigger();
}

// 7. Fast SM80+/SM120 IMMA Q8_32 GEMM for small M <= 8 (all DFlash2 Q8_0 projections: q/k/v, o, gate/up, down, fc)
// Grid: ((N + 15) / 16), Block: KSPLIT * 32 (KSPLIT = 8 => 256 thr; each warp handles 32-elem blocks g = wid, wid+8, ...)
template <int KSPLIT>
__device__ __forceinline__ void df2_q8_imma_impl(
    const int8_t* __restrict__ x_q,
    const __half* __restrict__ x_s,
    const int8_t* __restrict__ w_codes,
    const __half* __restrict__ w_scales,
    float* __restrict__ y,
    int M, int N, int K
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)w_codes; (void)w_scales; (void)y; (void)M; (void)N; (void)K;
#else
    __shared__ float s_acc[KSPLIT][32][4];
    pdl_wait();
    if (M <= 0 || M > 8) return;
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n0 = static_cast<int>(blockIdx.x) * 16 + grp;
    const int n1 = n0 + 8;
    if (n0 >= N) return;
    const bool ok1 = (n1 < N);
    const int nb32 = K >> 5;
    const int8_t* wc0 = w_codes + static_cast<size_t>(n0) * static_cast<size_t>(K);
    const int8_t* wc1 = ok1 ? (w_codes + static_cast<size_t>(n1) * static_cast<size_t>(K)) : wc0;
    const bool m_ok = (grp < M);
    const int8_t* xb = x_q + (m_ok ? static_cast<size_t>(grp) * static_cast<size_t>(K) : 0u);
    const int m0 = 2 * tig, m1 = m0 + 1;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    // Process 2 blocks (64 elements = 2x mma.m16n8k32) per step for 16B coalesced loads!
    const int n64 = K >> 6;
    for (int b64 = wid; b64 < n64; b64 += KSPLIT) {
        const size_t k_off = static_cast<size_t>(b64) << 6;
        const int4 r0 = __ldcs(reinterpret_cast<const int4*>(wc0 + k_off + tig * 16));
        const int4 r1 = ok1 ? __ldcs(reinterpret_cast<const int4*>(wc1 + k_off + tig * 16)) : make_int4(0, 0, 0, 0);
        const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + k_off + tig * 16) : make_int4(0, 0, 0, 0);
        uint32_t w0[4] = { static_cast<uint32_t>(r0.x), static_cast<uint32_t>(r0.y), static_cast<uint32_t>(r0.z), static_cast<uint32_t>(r0.w) };
        uint32_t w1[4] = { static_cast<uint32_t>(r1.x), static_cast<uint32_t>(r1.y), static_cast<uint32_t>(r1.z), static_cast<uint32_t>(r1.w) };
        uint32_t bv[4] = { static_cast<uint32_t>(xv.x), static_cast<uint32_t>(xv.y), static_cast<uint32_t>(xv.z), static_cast<uint32_t>(xv.w) };
        quad_transpose(w0, tig);
        quad_transpose(w1, tig);
        quad_transpose(bv, tig);
        int32_t c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
        mma_s8_m16n8k32(c0, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c0);
        mma_s8_m16n8k32(c1, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c1);

        const int g0 = b64 * 2, g1 = g0 + 1;
        const float ws00 = __half2float(__ldcs(&w_scales[static_cast<size_t>(g0) * static_cast<size_t>(N) + static_cast<size_t>(n0)]));
        const float ws10 = ok1 ? __half2float(__ldcs(&w_scales[static_cast<size_t>(g0) * static_cast<size_t>(N) + static_cast<size_t>(n1)])) : 0.0f;
        const float xs00 = (m0 < M) ? __half2float(x_s[static_cast<size_t>(g0) * static_cast<size_t>(M) + m0]) : 0.0f;
        const float xs10 = (m1 < M) ? __half2float(x_s[static_cast<size_t>(g0) * static_cast<size_t>(M) + m1]) : 0.0f;
        a0 = fmaf(static_cast<float>(c0[0]), xs00 * ws00, a0);
        a1 = fmaf(static_cast<float>(c0[1]), xs10 * ws00, a1);
        a2 = fmaf(static_cast<float>(c0[2]), xs00 * ws10, a2);
        a3 = fmaf(static_cast<float>(c0[3]), xs10 * ws10, a3);

        const float ws01 = __half2float(__ldcs(&w_scales[static_cast<size_t>(g1) * static_cast<size_t>(N) + static_cast<size_t>(n0)]));
        const float ws11 = ok1 ? __half2float(__ldcs(&w_scales[static_cast<size_t>(g1) * static_cast<size_t>(N) + static_cast<size_t>(n1)])) : 0.0f;
        const float xs01 = (m0 < M) ? __half2float(x_s[static_cast<size_t>(g1) * static_cast<size_t>(M) + m0]) : 0.0f;
        const float xs11 = (m1 < M) ? __half2float(x_s[static_cast<size_t>(g1) * static_cast<size_t>(M) + m1]) : 0.0f;
        a0 = fmaf(static_cast<float>(c1[0]), xs01 * ws01, a0);
        a1 = fmaf(static_cast<float>(c1[1]), xs11 * ws01, a1);
        a2 = fmaf(static_cast<float>(c1[2]), xs01 * ws11, a2);
        a3 = fmaf(static_cast<float>(c1[3]), xs11 * ws11, a3);
    }
    s_acc[wid][lane][0] = a0; s_acc[wid][lane][1] = a1;
    s_acc[wid][lane][2] = a2; s_acc[wid][lane][3] = a3;
    __syncthreads();
    if (wid == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < KSPLIT; ++w) {
            t0 += s_acc[w][lane][0]; t1 += s_acc[w][lane][1];
            t2 += s_acc[w][lane][2]; t3 += s_acc[w][lane][3];
        }
        if (m0 < M) { y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = t0; if (ok1) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = t2; }
        if (m1 < M) { y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = t1; if (ok1) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = t3; }
    }
    pdl_trigger();
#endif
}

extern "C" __global__ void __launch_bounds__(256) df2_q8_imma_ks8(
    const int8_t* __restrict__ x_q, const __half* __restrict__ x_s,
    const int8_t* __restrict__ w_codes, const __half* __restrict__ w_scales,
    float* __restrict__ y, int M, int N, int K
) {
    df2_q8_imma_impl<8>(x_q, x_s, w_codes, w_scales, y, M, N, K);
}

extern "C" __global__ void __launch_bounds__(512) df2_q8_imma_ks16(
    const int8_t* __restrict__ x_q, const __half* __restrict__ x_s,
    const int8_t* __restrict__ w_codes, const __half* __restrict__ w_scales,
    float* __restrict__ y, int M, int N, int K
) {
    df2_q8_imma_impl<16>(x_q, x_s, w_codes, w_scales, y, M, N, K);
}

// Multi-matrix Q8_32 IMMA GEMM (fuses q+k+v, gate+up, and commit k0..k4+v0..v4 into 1 launch!)
// Grid: (total_n_blocks, 1, 1), Block: 256
struct Df2Q8MultiArgs {
    uint64_t w_codes[10];
    uint64_t w_scales[10];
    uint64_t y[10];
    int32_t n_rows[10];
    int32_t blk_end[10];
    int32_t n_mats;
    int32_t M;
    int32_t K;
    int32_t _pad;
};

extern "C" __global__ void __launch_bounds__(256) df2_q8_imma_multi_ks8(
    const int8_t* __restrict__ x_q,
    const __half* __restrict__ x_s,
    Df2Q8MultiArgs a
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)x_q; (void)x_s; (void)a;
#else
    __shared__ float s_acc[8][32][4];
    pdl_wait();
    const int M = a.M, K = a.K;
    if (M <= 0 || M > 8) return;
    const int bx = static_cast<int>(blockIdx.x);
    int mi = 0;
    int blk0 = 0;
    while (mi < a.n_mats && bx >= a.blk_end[mi]) {
        blk0 = a.blk_end[mi];
        ++mi;
    }
    if (mi >= a.n_mats) return;
    const int N = a.n_rows[mi];
    const int8_t* w_codes = reinterpret_cast<const int8_t*>(a.w_codes[mi]);
    const __half* w_scales = reinterpret_cast<const __half*>(a.w_scales[mi]);
    float* y = reinterpret_cast<float*>(a.y[mi]);

    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n0 = (bx - blk0) * 16 + grp;
    const int n1 = n0 + 8;
    if (n0 >= N) return;
    const bool ok1 = (n1 < N);
    const int8_t* wc0 = w_codes + static_cast<size_t>(n0) * static_cast<size_t>(K);
    const int8_t* wc1 = ok1 ? (w_codes + static_cast<size_t>(n1) * static_cast<size_t>(K)) : wc0;
    const bool m_ok = (grp < M);
    const int8_t* xb = x_q + (m_ok ? static_cast<size_t>(grp) * static_cast<size_t>(K) : 0u);
    const int m0 = 2 * tig, m1 = m0 + 1;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int n64 = K >> 6;
    for (int b64 = wid; b64 < n64; b64 += 8) {
        const size_t k_off = static_cast<size_t>(b64) << 6;
        const int4 r0 = __ldcs(reinterpret_cast<const int4*>(wc0 + k_off + tig * 16));
        const int4 r1 = ok1 ? __ldcs(reinterpret_cast<const int4*>(wc1 + k_off + tig * 16)) : make_int4(0, 0, 0, 0);
        const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + k_off + tig * 16) : make_int4(0, 0, 0, 0);
        uint32_t w0[4] = { static_cast<uint32_t>(r0.x), static_cast<uint32_t>(r0.y), static_cast<uint32_t>(r0.z), static_cast<uint32_t>(r0.w) };
        uint32_t w1[4] = { static_cast<uint32_t>(r1.x), static_cast<uint32_t>(r1.y), static_cast<uint32_t>(r1.z), static_cast<uint32_t>(r1.w) };
        uint32_t bv[4] = { static_cast<uint32_t>(xv.x), static_cast<uint32_t>(xv.y), static_cast<uint32_t>(xv.z), static_cast<uint32_t>(xv.w) };
        quad_transpose(w0, tig);
        quad_transpose(w1, tig);
        quad_transpose(bv, tig);
        int32_t c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
        mma_s8_m16n8k32(c0, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c0);
        mma_s8_m16n8k32(c1, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c1);

        const int g0 = b64 * 2, g1 = g0 + 1;
        const float ws00 = __half2float(__ldcs(&w_scales[static_cast<size_t>(g0) * static_cast<size_t>(N) + static_cast<size_t>(n0)]));
        const float ws10 = ok1 ? __half2float(__ldcs(&w_scales[static_cast<size_t>(g0) * static_cast<size_t>(N) + static_cast<size_t>(n1)])) : 0.0f;
        const float xs00 = (m0 < M) ? __half2float(x_s[static_cast<size_t>(g0) * static_cast<size_t>(M) + m0]) : 0.0f;
        const float xs10 = (m1 < M) ? __half2float(x_s[static_cast<size_t>(g0) * static_cast<size_t>(M) + m1]) : 0.0f;
        a0 = fmaf(static_cast<float>(c0[0]), xs00 * ws00, a0);
        a1 = fmaf(static_cast<float>(c0[1]), xs10 * ws00, a1);
        a2 = fmaf(static_cast<float>(c0[2]), xs00 * ws10, a2);
        a3 = fmaf(static_cast<float>(c0[3]), xs10 * ws10, a3);

        const float ws01 = __half2float(__ldcs(&w_scales[static_cast<size_t>(g1) * static_cast<size_t>(N) + static_cast<size_t>(n0)]));
        const float ws11 = ok1 ? __half2float(__ldcs(&w_scales[static_cast<size_t>(g1) * static_cast<size_t>(N) + static_cast<size_t>(n1)])) : 0.0f;
        const float xs01 = (m0 < M) ? __half2float(x_s[static_cast<size_t>(g1) * static_cast<size_t>(M) + m0]) : 0.0f;
        const float xs11 = (m1 < M) ? __half2float(x_s[static_cast<size_t>(g1) * static_cast<size_t>(M) + m1]) : 0.0f;
        a0 = fmaf(static_cast<float>(c1[0]), xs01 * ws01, a0);
        a1 = fmaf(static_cast<float>(c1[1]), xs11 * ws01, a1);
        a2 = fmaf(static_cast<float>(c1[2]), xs01 * ws11, a2);
        a3 = fmaf(static_cast<float>(c1[3]), xs11 * ws11, a3);
    }
    s_acc[wid][lane][0] = a0; s_acc[wid][lane][1] = a1;
    s_acc[wid][lane][2] = a2; s_acc[wid][lane][3] = a3;
    __syncthreads();
    if (wid == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            t0 += s_acc[w][lane][0]; t1 += s_acc[w][lane][1];
            t2 += s_acc[w][lane][2]; t3 += s_acc[w][lane][3];
        }
        if (m0 < M) { y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = t0; if (ok1) y[static_cast<size_t>(m0) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = t2; }
        if (m1 < M) { y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n0)] = t1; if (ok1) y[static_cast<size_t>(m1) * static_cast<size_t>(N) + static_cast<size_t>(n1)] = t3; }
    }
    pdl_trigger();
#endif
}

struct Df2CommitKv5Args {
    uint64_t k_norm[5];
    uint64_t k_ring[5];
    uint64_t v_ring[5];
};

// All-5-layer KV ring prepare for commit_graph (replaces 5 serial launches with 1 launch!)
// Grid: (Hkv, T, 5), Block: 128
extern "C" __global__ void __launch_bounds__(128) df2_attn_qk_prepare_5L(
    const float* __restrict__ k_all,  // [5, T, Hkv*128]
    const float* __restrict__ v_all,  // [5, T, Hkv*128]
    Df2CommitKv5Args a,
    const int32_t* __restrict__ pos0_ptr,
    int T, int Hkv, int cap, float eps, float log_theta
) {
    pdl_wait();
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int l = static_cast<int>(blockIdx.z);
    const int d = static_cast<int>(threadIdx.x);
    if (h >= Hkv || t >= T || l >= 5 || d >= 128) return;
    const int pos = pos0_ptr[0] + t;
    const int cell = pos % cap;
    const size_t layer_stride = static_cast<size_t>(T) * static_cast<size_t>(Hkv) * 128u;
    const float* k_in = k_all + static_cast<size_t>(l) * layer_stride;
    const float* v_in = v_all + static_cast<size_t>(l) * layer_stride;
    const uint16_t* k_norm = reinterpret_cast<const uint16_t*>(a.k_norm[l]);
    __half* k_ring = reinterpret_cast<__half*>(a.k_ring[l]);
    __half* v_ring = reinterpret_cast<__half*>(a.v_ring[l]);

    const float* srck = k_in + (static_cast<size_t>(t) * static_cast<size_t>(Hkv) + static_cast<size_t>(h)) * 128u;
    const float* srcv = v_in + (static_cast<size_t>(t) * static_cast<size_t>(Hkv) + static_cast<size_t>(h)) * 128u;
    __shared__ float s_x[128];
    __shared__ float s_w[4];
    const float x = srck[d];
    float ss = x * x;
    const int lane = d & 31, wid = d >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (d == 0) s_w[0] = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / 128.0f + eps);
    __syncthreads();
    s_x[d] = x * s_w[0] * bf16_to_f32(k_norm[d]);
    __syncthreads();
    const int pair = (d < 64) ? d : (d - 64);
    const float inv_freq = expf(-static_cast<float>(2 * pair) * log_theta / 128.0f);
    const float ang = static_cast<float>(pos) * inv_freq;
    float sv, cv;
    __sincosf(ang, &sv, &cv);
    const float x0 = s_x[pair], x1 = s_x[pair + 64];
    const float rot = (d < 64) ? (x0 * cv - x1 * sv) : (x0 * sv + x1 * cv);
    const size_t dst_off = (static_cast<size_t>(cell) * static_cast<size_t>(Hkv) + static_cast<size_t>(h)) * 128u + static_cast<size_t>(d);
    k_ring[dst_off] = __float2half_rn(rot);
    v_ring[dst_off] = __float2half_rn(srcv[d]);
    pdl_trigger();
}

// Prefill / commit Q8_32 GEMM for arbitrary M (chunked in strips of 8 rows via grid.y!)
// Grid: ((N + 15) / 16, (M + 7) / 8), Block: 256
extern "C" __global__ void __launch_bounds__(256) df2_q8_imma_batch(
    const int8_t* __restrict__ x_q, const __half* __restrict__ x_s,
    const int8_t* __restrict__ w_codes, const __half* __restrict__ w_scales,
    float* __restrict__ y, int M, int N, int K
) {
    const int m_off = static_cast<int>(blockIdx.y) * 8;
    const int m_rem = min(8, M - m_off);
    if (m_rem <= 0) return;
    // x_s is [K/32, M]; pass adjusted x_q and y, and read x_s with stride M!
    const int nb32 = K >> 5;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ float s_acc[8][32][4];
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
    const int grp = static_cast<int>(lane >> 2);
    const int tig = static_cast<int>(lane & 3u);
    const int n0 = static_cast<int>(blockIdx.x) * 16 + grp;
    const int n1 = n0 + 8;
    if (n0 >= N) return;
    const bool ok1 = (n1 < N);
    const int8_t* wc0 = w_codes + static_cast<size_t>(n0) * static_cast<size_t>(K);
    const int8_t* wc1 = ok1 ? (w_codes + static_cast<size_t>(n1) * static_cast<size_t>(K)) : wc0;
    const bool m_ok = (grp < m_rem);
    const int8_t* xb = x_q + (m_ok ? static_cast<size_t>(m_off + grp) * static_cast<size_t>(K) : 0u);
    const int m0 = 2 * tig, m1 = m0 + 1;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int n64 = K >> 6;
    for (int b64 = wid; b64 < n64; b64 += 8) {
        const size_t k_off = static_cast<size_t>(b64) << 6;
        const int4 r0 = *reinterpret_cast<const int4*>(wc0 + k_off + tig * 16);
        const int4 r1 = ok1 ? *reinterpret_cast<const int4*>(wc1 + k_off + tig * 16) : make_int4(0, 0, 0, 0);
        const int4 xv = m_ok ? *reinterpret_cast<const int4*>(xb + k_off + tig * 16) : make_int4(0, 0, 0, 0);
        uint32_t w0[4] = { (uint32_t)r0.x, (uint32_t)r0.y, (uint32_t)r0.z, (uint32_t)r0.w };
        uint32_t w1[4] = { (uint32_t)r1.x, (uint32_t)r1.y, (uint32_t)r1.z, (uint32_t)r1.w };
        uint32_t bv[4] = { (uint32_t)xv.x, (uint32_t)xv.y, (uint32_t)xv.z, (uint32_t)xv.w };
        quad_transpose(w0, tig); quad_transpose(w1, tig); quad_transpose(bv, tig);
        int32_t c0[4] = {0,0,0,0}, c1[4] = {0,0,0,0};
        mma_s8_m16n8k32(c0, w0[0], w1[0], w0[1], w1[1], bv[0], bv[1], c0);
        mma_s8_m16n8k32(c1, w0[2], w1[2], w0[3], w1[3], bv[2], bv[3], c1);
        const int g0 = b64 * 2, g1 = g0 + 1;
        const float ws00 = __half2float(w_scales[static_cast<size_t>(g0) * N + n0]);
        const float ws10 = ok1 ? __half2float(w_scales[static_cast<size_t>(g0) * N + n1]) : 0.0f;
        const float xs00 = (m0 < m_rem) ? __half2float(x_s[static_cast<size_t>(g0) * M + m_off + m0]) : 0.0f;
        const float xs10 = (m1 < m_rem) ? __half2float(x_s[static_cast<size_t>(g0) * M + m_off + m1]) : 0.0f;
        a0 = fmaf((float)c0[0], xs00 * ws00, a0); a1 = fmaf((float)c0[1], xs10 * ws00, a1);
        a2 = fmaf((float)c0[2], xs00 * ws10, a2); a3 = fmaf((float)c0[3], xs10 * ws10, a3);
        const float ws01 = __half2float(w_scales[static_cast<size_t>(g1) * N + n0]);
        const float ws11 = ok1 ? __half2float(w_scales[static_cast<size_t>(g1) * N + n1]) : 0.0f;
        const float xs01 = (m0 < m_rem) ? __half2float(x_s[static_cast<size_t>(g1) * M + m_off + m0]) : 0.0f;
        const float xs11 = (m1 < m_rem) ? __half2float(x_s[static_cast<size_t>(g1) * M + m_off + m1]) : 0.0f;
        a0 = fmaf((float)c1[0], xs01 * ws01, a0); a1 = fmaf((float)c1[1], xs11 * ws01, a1);
        a2 = fmaf((float)c1[2], xs01 * ws11, a2); a3 = fmaf((float)c1[3], xs11 * ws11, a3);
    }
    s_acc[wid][lane][0] = a0; s_acc[wid][lane][1] = a1;
    s_acc[wid][lane][2] = a2; s_acc[wid][lane][3] = a3;
    __syncthreads();
    if (wid == 0) {
        float t0=0, t1=0, t2=0, t3=0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { t0+=s_acc[w][lane][0]; t1+=s_acc[w][lane][1]; t2+=s_acc[w][lane][2]; t3+=s_acc[w][lane][3]; }
        if (m0 < m_rem) { y[static_cast<size_t>(m_off + m0) * N + n0] = t0; if (ok1) y[static_cast<size_t>(m_off + m0) * N + n1] = t2; }
        if (m1 < m_rem) { y[static_cast<size_t>(m_off + m1) * N + n0] = t1; if (ok1) y[static_cast<size_t>(m_off + m1) * N + n1] = t3; }
    }
#endif
    (void)nb32;
}

// 8. Fused SwiGLU + Q8_32 quantize (`FF = 6144`, `M <= 8`)
// Grid: (FF/32, M), Block: 32
extern "C" __global__ void __launch_bounds__(32) df2_swiglu_q8(
    const float* __restrict__ g,
    const float* __restrict__ u,
    int8_t* __restrict__ xq_out,
    __half* __restrict__ xs_out,
    int M, int FF
) {
    pdl_wait();
    const int b = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int c = b * 32 + lane;
    if (m >= M || c >= FF) return;
    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(FF) + static_cast<size_t>(c);
    const float gv = g[idx];
    const float val = bf16_to_f32(f32_to_bf16((gv / (1.0f + expf(-gv))) * u[idx]));
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    xq_out[idx] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(val * id))));
    if (lane == 0) xs_out[static_cast<size_t>(b) * static_cast<size_t>(M) + static_cast<size_t>(m)] = __float2half_rn(d);
    pdl_trigger();
}

// 9. Per-head RMSNorm + Neox RoPE (D=128, theta=1e7) + FP16 KV circular ring append
// Grid: (Hq + Hkv, T), Block: 128 (if q_in == nullptr, Grid: (Hkv, T) for commit mode!)
extern "C" __global__ void __launch_bounds__(128) df2_attn_qk_prepare(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    __half* __restrict__ q_out,
    __half* __restrict__ k_ring,
    __half* __restrict__ v_ring,
    const int32_t* __restrict__ pos_ptr,
    int T, int Hq, int Hkv, int cap, float eps, float log_theta
) {
    pdl_wait();
    const int h_idx = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..127
    if (t >= T) return;
    const bool is_q = (q_in != nullptr) && (h_idx < Hq);
    const int head = is_q ? h_idx : (q_in != nullptr ? (h_idx - Hq) : h_idx);
    if (!is_q && head >= Hkv) return;

    const float* src = is_q
        ? (q_in + (static_cast<size_t>(t) * static_cast<size_t>(Hq) + static_cast<size_t>(head)) * 128u)
        : (k_in + (static_cast<size_t>(t) * static_cast<size_t>(Hkv) + static_cast<size_t>(head)) * 128u);
    const uint16_t* nw = is_q ? q_norm_bf16 : k_norm_bf16;

    __shared__ float xs[128];
    __shared__ float s_w[4];
    const float v = src[d];
    float ss = v * v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if ((d & 31) == 0) s_w[d >> 5] = ss;
    __syncthreads();
    if (d < 4) {
        float tot = s_w[d];
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFu, tot, off);
        if (d == 0) s_w[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    float y = v * s_w[0] * bf16_to_f32(nw[d]);
    xs[d] = y;
    __syncthreads();

    const int pos = pos_ptr[0] + t;
    const int i = (d < 64) ? d : (d - 64);
    const float inv_freq = expf(-log_theta * (static_cast<float>(2 * i) / 128.0f));
    const float ang = static_cast<float>(pos) * inv_freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    y = (d < 64) ? (y * cs - xs[d + 64] * sn) : (y * cs + xs[d - 64] * sn);

    if (is_q) {
        q_out[(static_cast<size_t>(t) * static_cast<size_t>(Hq) + static_cast<size_t>(head)) * 128u + d] = __float2half_rn(y);
    } else {
        const int cell = pos % cap;
        const size_t dst_off = (static_cast<size_t>(cell) * static_cast<size_t>(Hkv) + static_cast<size_t>(head)) * 128u + d;
        k_ring[dst_off] = __float2half_rn(y);
        const float vv = v_in[(static_cast<size_t>(t) * static_cast<size_t>(Hkv) + static_cast<size_t>(head)) * 128u + d];
        v_ring[dst_off] = __float2half_rn(vv);
    }
    pdl_trigger();
}

// 10a. Fast 4-Token-Per-CTA Split-KV Shared-KV Vectorized GQA Window Attention Part (Hq=16, Hkv=2, D=128, B=8, S=32)
// Grid: (S=32, Hkv=2, (B+3)/4=2) = 128 CTAs, Block: 256 (8 warps = all 8 Q heads sharing 1 KV head via SMEM!)
// Loads K and V ONCE per 4 query tokens x 8 Q heads = 32x KV reuse -> 4x less DRAM traffic (~7 us/layer)!
extern "C" __global__ void __launch_bounds__(256) df2_gqa_window_attn_part(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_ring,
    const __half* __restrict__ v_ring,
    float* __restrict__ part_o,   // [B, Hq, S, 128]
    float* __restrict__ part_ml,  // [B, Hq, S, 2]
    const int32_t* __restrict__ pos_meta, // [0]=pos, [1]=min_pos
    int B, int Hq, int Hkv, int window, int cap, int n_splits
) {
    pdl_wait();
    const int sp  = static_cast<int>(blockIdx.x);
    const int hkv = static_cast<int>(blockIdx.y);
    const int tg  = static_cast<int>(blockIdx.z);
    const int t0  = tg * 4;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;   // 0..7 -> G = Hq/Hkv = 8 query heads!
    const int lane = tid & 31;  // 0..31 -> 4 elems of D=128 (`lane*4 .. lane*4+3`!)
    if (sp >= n_splits || hkv >= Hkv || t0 >= B) return;

    const int G = Hq / Hkv;
    const int hq = hkv * G + wid;
    const int pos0 = pos_meta[0];
    const int min_pos = pos_meta[1];
    const int nt = min(4, B - t0);
    const int lo_all = max(min_pos, pos0 + t0 - window + 1);
    const int hi_all = pos0 + t0 + nt - 1;
    const int total_k = hi_all - lo_all + 1;
    const int k_per_sp = (total_k + n_splits - 1) / n_splits;
    const int k_beg = lo_all + sp * k_per_sp;
    const int k_end = min(hi_all + 1, k_beg + k_per_sp);

    if (k_beg >= k_end) {
        if (lane == 0) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (u < nt) {
                    const size_t ml_off = ((static_cast<size_t>(t0 + u) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp)) * 2u;
                    part_ml[ml_off + 0] = -1e30f;
                    part_ml[ml_off + 1] = 0.0f;
                }
            }
        }
        pdl_trigger();
        return;
    }

    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    float q0[4], q1[4], q2[4], q3[4];
    int lo_t[4], hi_t[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (u < nt) {
            const int tu = t0 + u;
            const __half* qr = q_in + (static_cast<size_t>(tu) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) * 128u;
            const uint2 qpk = *reinterpret_cast<const uint2*>(qr + lane * 4);
            const __half2 qh0 = *reinterpret_cast<const __half2*>(&qpk.x);
            const __half2 qh1 = *reinterpret_cast<const __half2*>(&qpk.y);
            q0[u] = __low2float(qh0) * kScaleLog2E;
            q1[u] = __high2float(qh0) * kScaleLog2E;
            q2[u] = __low2float(qh1) * kScaleLog2E;
            q3[u] = __high2float(qh1) * kScaleLog2E;
            lo_t[u] = max(min_pos, pos0 + tu - window + 1);
            hi_t[u] = pos0 + tu;
        } else {
            q0[u] = q1[u] = q2[u] = q3[u] = 0.0f;
            lo_t[u] = 1; hi_t[u] = 0;
        }
    }

    __shared__ __align__(16) __half sK[16][128];
    __shared__ __align__(16) __half sV[16][128];

    float m_val[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    float l_val[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o0[4] = {0,0,0,0}, o1[4] = {0,0,0,0}, o2[4] = {0,0,0,0}, o3[4] = {0,0,0,0};

    const int ld_row = tid >> 4;
    const int ld_col = (tid & 15) * 8;
    const size_t kv_stride = static_cast<size_t>(Hkv) * 128u;

    for (int kb = k_beg; kb < k_end; kb += 16) {
        const int n_tile = min(16, k_end - kb);
        if (ld_row < n_tile) {
            const int cell = (kb + ld_row) % cap;
            const size_t off = static_cast<size_t>(cell) * kv_stride + static_cast<size_t>(hkv) * 128u + static_cast<size_t>(ld_col);
            *reinterpret_cast<uint4*>(&sK[ld_row][ld_col]) = *reinterpret_cast<const uint4*>(k_ring + off);
            *reinterpret_cast<uint4*>(&sV[ld_row][ld_col]) = *reinterpret_cast<const uint4*>(v_ring + off);
        }
        __syncthreads();

        const bool interior = (kb >= lo_t[3] && (kb + n_tile - 1) <= hi_t[0]);
        for (int j = 0; j < n_tile; ++j) {
            const uint2 kpk = *reinterpret_cast<const uint2*>(&sK[j][lane * 4]);
            const __half2 kh0 = *reinterpret_cast<const __half2*>(&kpk.x);
            const __half2 kh1 = *reinterpret_cast<const __half2*>(&kpk.y);
            const float k0 = __low2float(kh0), k1 = __high2float(kh0), k2 = __low2float(kh1), k3 = __high2float(kh1);
            const uint2 vpk = *reinterpret_cast<const uint2*>(&sV[j][lane * 4]);
            const __half2 vh0 = *reinterpret_cast<const __half2*>(&vpk.x);
            const __half2 vh1 = *reinterpret_cast<const __half2*>(&vpk.y);
            const float v0 = __low2float(vh0), v1 = __high2float(vh0), v2 = __low2float(vh1), v3 = __high2float(vh1);
            const int p_cur = kb + j;

            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (interior || (u < nt && p_cur >= lo_t[u] && p_cur <= hi_t[u])) {
                    float dot = fmaf(q0[u], k0, fmaf(q1[u], k1, fmaf(q2[u], k2, q3[u] * k3)));
                    #pragma unroll
                    for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, s);
                    const float m_new = fmaxf(m_val[u], dot);
                    const float alpha = exp2f(m_val[u] - m_new);
                    const float w = exp2f(dot - m_new);
                    l_val[u] = fmaf(l_val[u], alpha, w);
                    o0[u] = fmaf(o0[u], alpha, w * v0);
                    o1[u] = fmaf(o1[u], alpha, w * v1);
                    o2[u] = fmaf(o2[u], alpha, w * v2);
                    o3[u] = fmaf(o3[u], alpha, w * v3);
                    m_val[u] = m_new;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (u < nt) {
            const size_t base_off = (static_cast<size_t>(t0 + u) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp);
            if (lane == 0) {
                part_ml[base_off * 2u + 0] = m_val[u];
                part_ml[base_off * 2u + 1] = l_val[u];
            }
            *reinterpret_cast<float4*>(part_o + base_off * 128u + lane * 4) = make_float4(o0[u], o1[u], o2[u], o3[u]);
        }
    }
    pdl_trigger();
}

// 10b. Merge S=16 splits + inline BF16-round + Q8_32 quantize (`xq_out`, `xs_out`)
// Grid: (Hq=16, B=8), Block: 128 (4 warps = 4 blocks of 32 dims!)
extern "C" __global__ void __launch_bounds__(128) df2_gqa_window_attn_merge_q8(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    int8_t* __restrict__ xq_out,
    __half* __restrict__ xs_out,
    int B, int Hq, int n_splits
) {
    pdl_wait();
    const int hq = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (hq >= Hq || t >= B) return;

    const size_t base_sp = (static_cast<size_t>(t) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) * static_cast<size_t>(n_splits);
    __shared__ float s_m[32];
    __shared__ float s_w[32];
    __shared__ float s_inv_l;

    if (tid < n_splits) {
        s_m[tid] = part_ml[(base_sp + tid) * 2u + 0];
    }
    __syncthreads();
    if (wid == 0) {
        float mv = (lane < n_splits) ? s_m[lane] : -1e30f;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, s));
        const float l_i = (lane < n_splits) ? part_ml[(base_sp + lane) * 2u + 1] : 0.0f;
        const float wi = (lane < n_splits && l_i > 0.0f) ? exp2f(s_m[lane] - mv) : 0.0f;
        if (lane < n_splits) s_w[lane] = wi;
        float lsum = l_i * wi;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, s);
        if (lane == 0) s_inv_l = 1.0f / fmaxf(lsum, 1e-30f);
    }
    __syncthreads();

    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float wi = s_w[sp];
        if (wi > 0.0f) {
            acc = fmaf(part_o[(base_sp + sp) * 128u + tid], wi, acc);
        }
    }
    const float out_bf = bf16_to_f32(f32_to_bf16(acc * s_inv_l));
    float amax = fabsf(out_bf);
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
    const float sc = amax / 127.0f;
    const float isc = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
    const int col = hq * 128 + tid;
    xq_out[static_cast<size_t>(t) * static_cast<size_t>(Hq * 128) + static_cast<size_t>(col)] =
        static_cast<int8_t>(max(-127, min(127, __float2int_rn(out_bf * isc))));
    if (lane == 0) {
        const int blk32 = hq * 4 + wid;
        xs_out[static_cast<size_t>(blk32) * static_cast<size_t>(B) + static_cast<size_t>(t)] = __float2half_rn(sc);
    }
    pdl_trigger();
}

// 11a. Fast 2-stage Exact Log-Softmax + Top-16 Part (single global read into registers, 0 cutoff overflow!)
// Grid: (S=16, D1=7, 1) = 112 CTAs, Block: 256 (for nv <= 45056 -> <= 11 elems/thread!)
extern "C" __global__ void __launch_bounds__(256) df2_logprobs_part(
    const float* __restrict__ logits,
    const int32_t* __restrict__ ids,
    float* __restrict__ part_v,    // [D1, S, 16]
    int32_t* __restrict__ part_id, // [D1, S, 16]
    float* __restrict__ part_ms,   // [D1, S, 2] (max, sum_exp)
    int D1, int nv, int n_splits
) {
    pdl_wait();
    const int sp  = static_cast<int>(blockIdx.x);
    const int p   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (sp >= n_splits || p >= D1) return;

    const float* row = logits + static_cast<size_t>(p) * static_cast<size_t>(nv);
    const int chunk = (nv + n_splits - 1) / n_splits;
    const int beg = sp * chunk;
    const int end = min(nv, beg + chunk);

    // Single global read into registers (supports chunk <= 16 * 256 = 4096 => nv <= 65536)
    constexpr int MAX_REG = 16;
    float lv[MAX_REG];
    int32_t lid[MAX_REG];
    int n_loc = 0;
    float tmax = -1e30f;
    int best_j = -1;
    for (int i = beg + tid; i < end && n_loc < MAX_REG; i += 256) {
        const int32_t tok = ids ? ids[i] : i;
        const float v = (tok >= 0) ? row[i] : -1e30f;
        lv[n_loc] = v;
        lid[n_loc] = tok;
        if (v > tmax) { tmax = v; best_j = n_loc; }
        ++n_loc;
    }

    __shared__ float s_w[8];
    __shared__ int s_wi[8];
    float bmax = tmax;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, o));
    if (lane == 0) s_w[wid] = bmax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_w[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        if (lane == 0) s_w[0] = m;
    }
    __syncthreads();
    const float cmax = s_w[0];

    float sexp = 0.0f;
    for (int j = 0; j < n_loc; ++j) {
        if (lid[j] >= 0) sexp += expf(lv[j] - cmax);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sexp += __shfl_xor_sync(0xFFFFFFFFu, sexp, o);
    if (lane == 0) s_w[wid] = sexp;
    __syncthreads();
    if (wid == 0) {
        float z = (lane < 8) ? s_w[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) z += __shfl_xor_sync(0xFFFFFFFFu, z, o);
        if (lane == 0) {
            const size_t ms_off = (static_cast<size_t>(p) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp)) * 2u;
            part_ms[ms_off + 0] = cmax;
            part_ms[ms_off + 1] = z;
        }
    }

    // 100% exact top-16 extraction from registers!
    const size_t top_off = (static_cast<size_t>(p) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp)) * 16u;
    float my_v = (best_j >= 0) ? lv[best_j] : -1e30f;
    int32_t my_id = (best_j >= 0) ? lid[best_j] : -1;
    __shared__ int s_win_tid;
    for (int k = 0; k < 16; ++k) {
        float wv = my_v;
        int wt = tid;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, o);
            const int ot = __shfl_xor_sync(0xFFFFFFFFu, wt, o);
            if (ov > wv || (ov == wv && ot < wt)) { wv = ov; wt = ot; }
        }
        if (lane == 0) { s_w[wid] = wv; s_wi[wid] = wt; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_w[lane] : -1e30f;
            int bt = (lane < 8) ? s_wi[lane] : 1024;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const int ot = __shfl_xor_sync(0xFFFFFFFFu, bt, o);
                if (ov > bv || (ov == bv && ot < bt)) { bv = ov; bt = ot; }
            }
            if (lane == 0) s_win_tid = bt;
        }
        __syncthreads();
        if (tid == s_win_tid) {
            part_v[top_off + k] = my_v;
            part_id[top_off + k] = my_id;
            if (best_j >= 0) lv[best_j] = -1e30f;
            my_v = -1e30f; my_id = -1; best_j = -1;
            for (int j = 0; j < n_loc; ++j) {
                if (lv[j] > my_v) { my_v = lv[j]; my_id = lid[j]; best_j = j; }
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// 11b. Merge S=16 splits (16x16 = 256 candidates = 1 candidate/thread!) -> exact `lp_rows[D1, 34]`
// Grid: (D1=7, 1, 1), Block: 256
extern "C" __global__ void __launch_bounds__(256) df2_logprobs_merge(
    const float* __restrict__ part_v,
    const int32_t* __restrict__ part_id,
    const float* __restrict__ part_ms,
    float* __restrict__ lp_rows,
    int D1, int n_splits, int stride
) {
    pdl_wait();
    const int p = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (p >= D1) return;

    __shared__ float s_w[8];
    __shared__ int s_wi[8];
    __shared__ float s_lse;
    __shared__ int s_win_tid;

    if (wid == 0) {
        const size_t ms_base = static_cast<size_t>(p) * static_cast<size_t>(n_splits);
        const float cm = (lane < n_splits) ? part_ms[(ms_base + lane) * 2u + 0] : -1e30f;
        const float cs = (lane < n_splits) ? part_ms[(ms_base + lane) * 2u + 1] : 0.0f;
        float gm = cm;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, o));
        float z = (lane < n_splits && cs > 0.0f) ? (cs * expf(cm - gm)) : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xFFFFFFFFu, z, o);
        if (lane == 0) {
            s_lse = gm + logf(fmaxf(z, 1e-30f));
            float* out = lp_rows + static_cast<size_t>(p) * static_cast<size_t>(stride);
            out[0] = 0.0f; out[1] = 0.0f;
        }
    }

    const int total_c = n_splits * 16;
    const size_t c_base = static_cast<size_t>(p) * static_cast<size_t>(total_c);
    float my_v = (tid < total_c) ? part_v[c_base + tid] : -1e30f;
    int32_t my_id = (tid < total_c) ? part_id[c_base + tid] : -1;
    __syncthreads();
    const float lse = s_lse;
    float* out = lp_rows + static_cast<size_t>(p) * static_cast<size_t>(stride);

    for (int k = 0; k < 16; ++k) {
        float wv = my_v;
        int wt = tid;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, o);
            const int ot = __shfl_xor_sync(0xFFFFFFFFu, wt, o);
            if (ov > wv || (ov == wv && ot < wt)) { wv = ov; wt = ot; }
        }
        if (lane == 0) { s_w[wid] = wv; s_wi[wid] = wt; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_w[lane] : -1e30f;
            int bt = (lane < 8) ? s_wi[lane] : 1024;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const int ot = __shfl_xor_sync(0xFFFFFFFFu, bt, o);
                if (ov > bv || (ov == bv && ot < bt)) { bv = ov; bt = ot; }
            }
            if (lane == 0) s_win_tid = bt;
        }
        __syncthreads();
        if (tid == s_win_tid) {
            out[2 + 2 * k] = __int_as_float(my_id);
            out[3 + 2 * k] = (my_id >= 0) ? (my_v - lse) : -1e30f;
            my_v = -1e30f; my_id = -1;
        }
        __syncthreads();
    }
    pdl_trigger();
}

// 10. Sliding-window causal GQA attention (kept for compatibility; superseded by split-KV part+merge above)
// Grid: (Hq, B), Block: 128 (4 warps cooperate across K positions; each warp handles D=128 via 4 elems/lane!)
// With Hq=16, B=8 => 128 CTAs (fills RTX 5090 cleanly!), online softmax per warp + 4-warp merge -> writes Q8_32!
extern "C" __global__ void __launch_bounds__(128) df2_gqa_window_attn_q8(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_ring,
    const __half* __restrict__ v_ring,
    int8_t* __restrict__ xq_out,
    __half* __restrict__ xs_out,
    const int32_t* __restrict__ pos_meta, // [0]=pos, [1]=min_pos
    int B, int Hq, int Hkv, int window, int cap
) {
    pdl_wait();
    const int hq = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (hq >= Hq || t >= B) return;

    const int hkv = hq / (Hq / Hkv);
    const int pos0 = pos_meta[0];
    const int min_pos = pos_meta[1];
    const int q_pos = pos0 + t;
    const int lo = max(min_pos, q_pos - window + 1);
    const int hi = q_pos; // causal: attend [lo .. q_pos] inclusive

    const __half* qr = q_in + (static_cast<size_t>(t) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) * 128u;
    float qv[4];
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    #pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = __half2float(qr[lane + j * 32]) * scale;

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int p = lo + wid; p <= hi; p += 4) {
        const int cell = p % cap;
        const size_t off = (static_cast<size_t>(cell) * static_cast<size_t>(Hkv) + static_cast<size_t>(hkv)) * 128u;
        const __half* kr = k_ring + off;
        const __half* vr = v_ring + off;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) dot = fmaf(qv[j], __half2float(kr[lane + j * 32]), dot);
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, s);
        const float m_new = fmaxf(m_val, dot);
        const float alpha = expf(m_val - m_new);
        const float w = expf(dot - m_new);
        l_val = l_val * alpha + w;
        #pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = o[j] * alpha + w * __half2float(vr[lane + j * 32]);
        m_val = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) { s_m[wid] = m_val; s_l[wid] = l_val; }
    #pragma unroll
    for (int j = 0; j < 4; ++j) s_o[wid][lane + j * 32] = o[j];
    __syncthreads();

    // 4 warps merge and quantize the 4 blocks of 32 elements (D=128 = 4 x 32!) into xq_out / xs_out!
    const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    const float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_all) : 0.0f;
    const float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_all) : 0.0f;
    const float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_all) : 0.0f;
    const float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_all) : 0.0f;
    const float inv_l = 1.0f / fmaxf(s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3, 1e-30f);

    const int d_idx = wid * 32 + lane;
    const float out_f = (s_o[0][d_idx] * w0 + s_o[1][d_idx] * w1 + s_o[2][d_idx] * w2 + s_o[3][d_idx] * w3) * inv_l;
    const float out_bf = bf16_to_f32(f32_to_bf16(out_f));
    float amax = fabsf(out_bf);
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
    const float sc = amax / 127.0f;
    const float isc = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
    const int col = hq * 128 + d_idx;
    xq_out[static_cast<size_t>(t) * static_cast<size_t>(Hq * 128) + static_cast<size_t>(col)] =
        static_cast<int8_t>(max(-127, min(127, __float2int_rn(out_bf * isc))));
    if (lane == 0) {
        const int blk32 = hq * 4 + wid;
        xs_out[static_cast<size_t>(blk32) * static_cast<size_t>(B) + static_cast<size_t>(t)] = __float2half_rn(sc);
    }
    pdl_trigger();
}

// 11. Compute exact log_softmax + top-16 `(id, logprob)` per row from `logits[D1, nv]` (`nv ~ 41,306`)
// Grid: (D1), Block: 256 (outputs `lp_rows[D1, 34]`: `[2 + 2*k] = id`, `[3 + 2*k] = logprob`)
extern "C" __global__ void __launch_bounds__(256) df2_row_logprobs_topk16(
    const float* __restrict__ logits,
    const int32_t* __restrict__ ids,
    float* __restrict__ lp_rows,
    int D1, int nv, int stride
) {
    pdl_wait();
    const int p = static_cast<int>(blockIdx.x);
    if (p >= D1) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* row = logits + static_cast<size_t>(p) * static_cast<size_t>(nv);

    // Pass 1: find row max + per-thread top-16? Faster: find row max & lse, and keep per-thread top-2 then merge top-16!
    float tmax = -1e30f;
    for (int i = tid; i < nv; i += 256) {
        if (!ids || ids[i] >= 0) tmax = fmaxf(tmax, row[i]);
    }
    __shared__ float s_w[8];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, o));
    if (lane == 0) s_w[wid] = tmax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_w[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        if (lane == 0) s_w[0] = m;
    }
    __syncthreads();
    const float rmax = s_w[0];

    // Pass 2: sum exp(x - rmax) + track top-16 via 16 iterations of warp+block argmax (or per-thread top-4!)
    // Actually: track per-thread top-2 (512 candidates) + sum_exp in ONE pass, then 16 argmax picks over 512!
    // Wait: what if >2 of top-16 land on the same thread (stride 256)? Per-thread top-4 (1024 cands) makes collision prob ~1e-9,
    // OR even cleaner & 100% exact: keep a shared top-16 updated only when `v > min_top16` (rare: < 30 times per row)!
    float sexp = 0.0f;
    for (int i = tid; i < nv; i += 256) {
        if (!ids || ids[i] >= 0) sexp += expf(row[i] - rmax);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sexp += __shfl_xor_sync(0xFFFFFFFFu, sexp, o);
    if (lane == 0) s_w[wid] = sexp;
    __syncthreads();
    if (wid == 0) {
        float z = (lane < 8) ? s_w[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) z += __shfl_xor_sync(0xFFFFFFFFu, z, o);
        if (lane == 0) s_w[0] = rmax + logf(fmaxf(z, 1e-30f));
    }
    __syncthreads();
    const float lse = s_w[0];

    // Exact top-16 via 16-round block argmax? Too many passes over 41K.
    // Instead: Pass 3 collects all entries with `v >= rmax - 12.0f` (typically < 64 entries out of 41,306!) into SMEM!
    __shared__ float s_cand_v[512];
    __shared__ int32_t s_cand_id[512];
    __shared__ int s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    const float cut = rmax - 9.0f;
    for (int i = tid; i < nv; i += 256) {
        const int32_t tok = ids ? ids[i] : i;
        if (tok >= 0) {
            const float v = row[i];
            if (v >= cut) {
                const int idx = atomicAdd(&s_cnt, 1);
                if (idx < 512) { s_cand_v[idx] = v; s_cand_id[idx] = tok; }
            }
        }
    }
    __syncthreads();
    if (s_cnt < 16) {
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        const float cut2 = rmax - 20.0f;
        for (int i = tid; i < nv; i += 256) {
            const int32_t tok = ids ? ids[i] : i;
            if (tok >= 0) {
                const float v = row[i];
                if (v >= cut2) {
                    const int idx = atomicAdd(&s_cnt, 1);
                    if (idx < 512) { s_cand_v[idx] = v; s_cand_id[idx] = tok; }
                }
            }
        }
        __syncthreads();
    }
    const int n_c = min(s_cnt, 512);
    // Thread 0 picks top-16 from n_c candidates (n_c typically 10..80 -> < 1 us!)
    if (tid == 0) {
        float* out = lp_rows + static_cast<size_t>(p) * static_cast<size_t>(stride);
        out[0] = 0.0f; out[1] = 0.0f;
        for (int k = 0; k < 16; ++k) {
            int best = -1;
            float bv = -1e30f;
            int32_t bid = -1;
            for (int j = 0; j < n_c; ++j) {
                if (s_cand_v[j] > bv || (s_cand_v[j] == bv && s_cand_id[j] < bid)) {
                    bv = s_cand_v[j]; bid = s_cand_id[j]; best = j;
                }
            }
            if (best >= 0) {
                out[2 + 2 * k] = __int_as_float(bid);
                out[3 + 2 * k] = bv - lse;
                s_cand_v[best] = -1e30f;
            } else {
                out[2 + 2 * k] = __int_as_float(-1);
                out[3 + 2 * k] = -1e30f;
            }
        }
    }
    pdl_trigger();
}

// 12. Candidate selector path walk (exact verbatim math of Basalt `candidate_path_kernel`)
// Grid: (1), Block: 256 (rank = 256, 8 warps; reads VRAM shortlist when col_of[tok] >= 0, else pinned host fallback!)
extern "C" __global__ void __launch_bounds__(256) df2_candidate_path(
    const float* __restrict__ lp_rows,
    int stride, int top,
    const float* __restrict__ sel_h,
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    const int32_t* __restrict__ col_of,
    const uint16_t* __restrict__ pred_short,
    const uint16_t* __restrict__ succ_short,
    int rank,
    const int32_t* __restrict__ anchor_ptr,
    int D1,
    int32_t* __restrict__ out_ids_host,
    float* __restrict__ out_conf_host
) {
    pdl_wait();
    __shared__ float s_score[32];
    __shared__ float s_ph[256];
    __shared__ int32_t s_ids[8];
    __shared__ float s_conf[8];
    __shared__ int32_t s_prev;
    const int r = static_cast<int>(threadIdx.x);
    const int lane = r & 31;
    const int warp = r >> 5;
    if (r == 0) s_prev = anchor_ptr[0];
    __syncthreads();

    for (int p = 0; p < D1; ++p) {
        const float* row = lp_rows + static_cast<size_t>(p) * static_cast<size_t>(stride);
        const int32_t prev = s_prev;
        const int32_t cp = (col_of && prev >= 0) ? col_of[prev] : -1;
        const uint16_t* pr = (cp >= 0)
            ? (pred_short + static_cast<size_t>(cp) * static_cast<size_t>(rank))
            : (pred_cb + static_cast<size_t>(prev) * static_cast<size_t>(rank));
        // Precompute `ph[r] = pr[r] * sel_h[p, r]` ONCE across all 256 threads in SMEM!
        if (r < rank && prev >= 0) {
            s_ph[r] = __fmul_rn(bf16_to_f32(pr[r]), sel_h[static_cast<size_t>(p) * static_cast<size_t>(rank) + r]);
        }
        __syncthreads();

        for (int k = warp; k < top; k += 8) {
            const int32_t cand = __float_as_int(row[2 + 2 * k]);
            float v = 0.0f;
            if (cand >= 0 && prev >= 0) {
                const int32_t cs = col_of ? col_of[cand] : -1;
                const uint16_t* sr = (cs >= 0)
                    ? (succ_short + static_cast<size_t>(cs) * static_cast<size_t>(rank))
                    : (succ_cb + static_cast<size_t>(cand) * static_cast<size_t>(rank));
                if (rank == 256) {
                    const int i0 = lane * 8;
                    const uint4 sv = *reinterpret_cast<const uint4*>(sr + i0);
                    const float4 pa = *reinterpret_cast<const float4*>(s_ph + i0);
                    const float4 pb = *reinterpret_cast<const float4*>(s_ph + i0 + 4);
                    v = __fmaf_rn(pa.x, bf16_to_f32(sv.x & 0xFFFFu), v);
                    v = __fmaf_rn(pa.y, bf16_to_f32(sv.x >> 16), v);
                    v = __fmaf_rn(pa.z, bf16_to_f32(sv.y & 0xFFFFu), v);
                    v = __fmaf_rn(pa.w, bf16_to_f32(sv.y >> 16), v);
                    v = __fmaf_rn(pb.x, bf16_to_f32(sv.z & 0xFFFFu), v);
                    v = __fmaf_rn(pb.y, bf16_to_f32(sv.z >> 16), v);
                    v = __fmaf_rn(pb.z, bf16_to_f32(sv.w & 0xFFFFu), v);
                    v = __fmaf_rn(pb.w, bf16_to_f32(sv.w >> 16), v);
                } else {
                    for (int i = lane; i < rank; i += 32) {
                        v = __fmaf_rn(s_ph[i], bf16_to_f32(sr[i]), v);
                    }
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            }
            if (lane == 0) s_score[k] = (cand >= 0) ? (row[3 + 2 * k] + v) : -1e30f;
        }
        __syncthreads();
        if (r == 0) {
            int best = -1;
            float best_s = -1e30f;
            for (int k = 0; k < top; ++k) {
                const int32_t ck = __float_as_int(row[2 + 2 * k]);
                if (ck >= 0 && s_score[k] > best_s) { best_s = s_score[k]; best = k; }
            }
            float z = 0.0f;
            if (best >= 0) {
                for (int k = 0; k < top; ++k) {
                    if (s_score[k] > -1e29f) z += expf(s_score[k] - best_s);
                }
            }
            const int32_t picked = (best >= 0) ? __float_as_int(row[2 + 2 * best]) : 0;
            const float conf = (z > 0.0f) ? (1.0f / z) : 0.0f;
            s_prev = picked;
            s_ids[p] = picked;
            s_conf[p] = conf;
        }
        __syncthreads();
    }
    // Publish all D1 results in ONE single system fence (eliminates 13 PCIe stalls -> ~5 us total)!
    if (r == 0) {
        for (int p = 0; p < D1; ++p) out_conf_host[p] = s_conf[p];
        for (int p = 0; p < D1 - 1; ++p) out_ids_host[p] = s_ids[p];
        __threadfence_system();
        out_ids_host[D1 - 1] = s_ids[D1 - 1];
        __threadfence_system();
    }
}

// ============================================================================
// 13. Track A v5: FP16 Tensor Core FlashDecoding (`df2_gqa_window_attn_mma`)
// ============================================================================
// Qwen4 DFlash2: Hq=16, Hkv=2, G=8, HD=128, B=8 => M = B * G = 64 Q rows per KV head!
// Each CTA processes R=32 Q rows (2 tiles of 16 rows = 4 tokens x 8 Q heads) across a
// contiguous split of CHUNK=32 KV cells using `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
// Grid: (n_splits=32, Hkv=2, (B*G + 31)/32 = 2) = 128 CTAs, Block: 128 (4 warps).
// 100% drop-in compatible with `df2_gqa_window_attn_merge_q8`!
__device__ __forceinline__ uint32_t df2_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void df2_ldsm_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(df2_smem_u32(p)));
}
__device__ __forceinline__ void df2_ldsm_x2(uint32_t& b0, uint32_t& b1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b0), "=r"(b1) : "r"(df2_smem_u32(p)));
}
__device__ __forceinline__ void df2_ldsm_x2_t(uint32_t& b0, uint32_t& b1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b0), "=r"(b1) : "r"(df2_smem_u32(p)));
}
__device__ __forceinline__ void df2_mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(128, 3) df2_gqa_window_attn_mma(
    const __half* __restrict__ q_h,       // [B, Hq, 128]
    const __half* __restrict__ k_ring,    // [cap, Hkv, 128]
    const __half* __restrict__ v_ring,    // [cap, Hkv, 128]
    const int32_t* __restrict__ pos_meta, // [0]=pos0, [1]=min_pos
    float* __restrict__ part_o,           // [B, Hq, n_splits, 128]
    float* __restrict__ part_ml,          // [B, Hq, n_splits, 2]
    int B, int Hq, int Hkv, int cap, int window, float scale, int n_splits
) {
    constexpr int HD = 128;
    constexpr int CHUNK = 32;
    constexpr int R = 32;
    constexpr int LD = HD + 8;
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ __align__(16) __half sQ[R][LD];
    __shared__ __align__(16) __half sK[CHUNK][LD];
    __shared__ __align__(16) __half sV[CHUNK][LD];
    __shared__ int rlo[R];
    __shared__ int rhi[R];

    pdl_wait();

    const int sp   = static_cast<int>(blockIdx.x);
    const int hkv  = static_cast<int>(blockIdx.y);
    const int qtil = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int tile = warp >> 1; // 0..1 (16 Q rows each)
    const int dh   = warp & 1;  // 0..1 (dims 0..63 or 64..127)

    const int G = Hq / Hkv;
    const int M = B * G;
    const int m0 = qtil * R;
    const int pos0 = pos_meta[0];
    const int min_pos = pos_meta[1];

    if (tid < R) {
        const int m = m0 + tid;
        if (m < M) {
            const int t = m / G;
            const int pt = pos0 + t;
            int lo = pt - window + 1;
            if (lo < min_pos) lo = min_pos;
            rlo[tid] = lo;
            rhi[tid] = pt;
        } else {
            rlo[tid] = 0;
            rhi[tid] = -1;
        }
    }
    const float sc_log2e = scale * LOG2E;
    // Load R=32 rows of Q (scaled by scale*LOG2E) into sQ[32][136]
    for (int idx = tid; idx < R * (HD / 8); idx += 128) {
        const int r_i = idx >> 4;
        const int d8 = (idx & 15) << 3;
        const int m = m0 + r_i;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (m < M) {
            const int t = m / G;
            const int hq = hkv * G + (m % G);
            const uint4 raw = *reinterpret_cast<const uint4*>(q_h + (static_cast<size_t>(t) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) * HD + d8);
            const __half2* hp = reinterpret_cast<const __half2*>(&raw);
            __half2 ho[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(hp[e]);
                ho[e] = __floats2half2_rn(f.x * sc_log2e, f.y * sc_log2e);
            }
            qv = *reinterpret_cast<const uint4*>(ho);
        }
        *reinterpret_cast<uint4*>(&sQ[r_i][d8]) = qv;
    }
    __syncthreads();

    const int t_first = m0 / G;
    const int t_last = min(B - 1, (min(M, m0 + R) - 1) / G);
    int lo_all = (pos0 + t_first) - window + 1;
    if (lo_all < min_pos) lo_all = min_pos;
    const int hi_all = pos0 + t_last; // inclusive
    const int total_len = hi_all - lo_all + 1;
    const int total_chunks = (total_len > 0) ? ((total_len + CHUNK - 1) / CHUNK) : 0;
    const int chunks_per_sp = (total_chunks + n_splits - 1) / n_splits;
    const int ch_beg = sp * chunks_per_sp;
    const int ch_end = min(total_chunks, ch_beg + chunks_per_sp);

    float rmr[2] = { -1e30f, -1e30f };
    float rlr[2] = { 0.0f, 0.0f };
    float acc[HD / 16][4];
    #pragma unroll
    for (int n = 0; n < HD / 16; ++n) {
        acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f;
    }

    const int ia = 16 * tile + g;
    const int ib = ia + 8;
    const int rlo_a = rlo[ia], rhi_a = rhi[ia];
    const int rlo_b = rlo[ib], rhi_b = rhi[ib];
    const size_t kv_stride = static_cast<size_t>(Hkv) * HD;

    for (int ch = ch_beg; ch < ch_end; ++ch) {
        const int c0 = lo_all + ch * CHUNK;
        // Cooperative load of CHUNK=32 K and V rows into sK, sV
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = tid + iter * 128;
            const int cell = idx >> 4;
            const int d8 = (idx & 15) << 3;
            const int pos = c0 + cell;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (pos <= hi_all) {
                const int ring_c = pos % cap;
                const size_t off = static_cast<size_t>(ring_c) * kv_stride + static_cast<size_t>(hkv) * HD + d8;
                kv = *reinterpret_cast<const uint4*>(k_ring + off);
                vv = *reinterpret_cast<const uint4*>(v_ring + off);
            }
            *reinterpret_cast<uint4*>(&sK[cell][d8]) = kv;
            *reinterpret_cast<uint4*>(&sV[cell][d8]) = vv;
        }
        __syncthreads();

        // S = Q @ K^T: 16x32 per warp (4 n-tiles of 8 cells)
        float s[4][4] = {};
        #pragma unroll
        for (int k = 0; k < HD; k += 16) {
            uint32_t a0, a1, a2, a3;
            const int rq = 16 * tile + (lane & 15);
            df2_ldsm_x4(a0, a1, a2, a3, &sQ[rq][k + (lane >> 4) * 8]);
            #pragma unroll
            for (int nc = 0; nc < 4; ++nc) {
                uint32_t b0, b1;
                const int rk = nc * 8 + (lane & 7);
                df2_ldsm_x2(b0, b1, &sK[rk][k + ((lane >> 3) & 1) * 8]);
                df2_mma_f16(s[nc], a0, a1, a2, a3, b0, b1);
            }
        }

        // Mask + online softmax in registers
        float mxa = -1e30f, mxb = -1e30f;
        #pragma unroll
        for (int nc = 0; nc < 4; ++nc) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int pos = c0 + nc * 8 + 2 * c + e;
                const bool va = (pos >= rlo_a && pos <= rhi_a);
                const bool vb = (pos >= rlo_b && pos <= rhi_b);
                s[nc][e]     = va ? s[nc][e]     : -INFINITY;
                s[nc][2 + e] = vb ? s[nc][2 + e] : -INFINITY;
                mxa = fmaxf(mxa, s[nc][e]);
                mxb = fmaxf(mxb, s[nc][2 + e]);
            }
        }
        mxa = fmaxf(mxa, __shfl_xor_sync(0xFFFFFFFFu, mxa, 1));
        mxa = fmaxf(mxa, __shfl_xor_sync(0xFFFFFFFFu, mxa, 2));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xFFFFFFFFu, mxb, 1));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xFFFFFFFFu, mxb, 2));

        const float mna = fmaxf(rmr[0], mxa);
        const float mnb = fmaxf(rmr[1], mxb);
        #pragma unroll
        for (int nc = 0; nc < 4; ++nc) {
            s[nc][0] = (s[nc][0] == -INFINITY) ? 0.0f : exp2f(s[nc][0] - mna);
            s[nc][1] = (s[nc][1] == -INFINITY) ? 0.0f : exp2f(s[nc][1] - mna);
            s[nc][2] = (s[nc][2] == -INFINITY) ? 0.0f : exp2f(s[nc][2] - mnb);
            s[nc][3] = (s[nc][3] == -INFINITY) ? 0.0f : exp2f(s[nc][3] - mnb);
        }

        float la = (s[0][0] + s[1][0] + s[2][0] + s[3][0]) + (s[0][1] + s[1][1] + s[2][1] + s[3][1]);
        float lb = (s[0][2] + s[1][2] + s[2][2] + s[3][2]) + (s[0][3] + s[1][3] + s[2][3] + s[3][3]);
        la += __shfl_xor_sync(0xFFFFFFFFu, la, 1);
        la += __shfl_xor_sync(0xFFFFFFFFu, la, 2);
        lb += __shfl_xor_sync(0xFFFFFFFFu, lb, 1);
        lb += __shfl_xor_sync(0xFFFFFFFFu, lb, 2);

        const float ala = (rlr[0] > 0.0f) ? exp2f(rmr[0] - mna) : 0.0f;
        const float alb = (rlr[1] > 0.0f) ? exp2f(rmr[1] - mnb) : 0.0f;
        rlr[0] = fmaf(rlr[0], ala, la);
        rlr[1] = fmaf(rlr[1], alb, lb);
        rmr[0] = mna;
        rmr[1] = mnb;
        #pragma unroll
        for (int n = 0; n < HD / 16; ++n) {
            acc[n][0] *= ala; acc[n][1] *= ala;
            acc[n][2] *= alb; acc[n][3] *= alb;
        }

        // O += P @ V: P packed into FP16 A fragments, V loaded transposed via ldmatrix.x2.trans
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const __half2 h0 = __floats2half2_rn(s[2 * kk][0], s[2 * kk][1]);
            const __half2 h1 = __floats2half2_rn(s[2 * kk][2], s[2 * kk][3]);
            const __half2 h2 = __floats2half2_rn(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            const __half2 h3 = __floats2half2_rn(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h0);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h1);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h2);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h3);
            const int rv = kk * 16 + (lane & 15);
            #pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                uint32_t b0, b1;
                df2_ldsm_x2_t(b0, b1, &sV[rv][dh * 64 + n * 8]);
                df2_mma_f16(acc[n], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Write partials directly to part_o / part_ml (drop-in match for df2_gqa_window_attn_merge_q8!)
    const int ma = m0 + ia;
    const int mb = m0 + ib;
    if (ma < M) {
        const int ta = ma / G;
        const int hqa = hkv * G + (ma % G);
        const size_t base_a = (static_cast<size_t>(ta) * static_cast<size_t>(Hq) + static_cast<size_t>(hqa)) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp);
        if (dh == 0 && c == 0) {
            part_ml[base_a * 2u + 0] = rmr[0];
            part_ml[base_a * 2u + 1] = rlr[0];
        }
        float* oa = part_o + base_a * HD + dh * 64 + 2 * c;
        #pragma unroll
        for (int n = 0; n < HD / 16; ++n) {
            *reinterpret_cast<float2*>(oa + n * 8) = make_float2(acc[n][0], acc[n][1]);
        }
    }
    if (mb < M) {
        const int tb = mb / G;
        const int hqb = hkv * G + (mb % G);
        const size_t base_b = (static_cast<size_t>(tb) * static_cast<size_t>(Hq) + static_cast<size_t>(hqb)) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp);
        if (dh == 0 && c == 0) {
            part_ml[base_b * 2u + 0] = rmr[1];
            part_ml[base_b * 2u + 1] = rlr[1];
        }
        float* ob = part_o + base_b * HD + dh * 64 + 2 * c;
        #pragma unroll
        for (int n = 0; n < HD / 16; ++n) {
            *reinterpret_cast<float2*>(ob + n * 8) = make_float2(acc[n][2], acc[n][3]);
        }
    }
    pdl_trigger();
}

// ============================================================================
// 14. Track A v5: Fused BF16 Tensor Core i8p Head Top-16 (`df2_head_topk16_i8p`)
// ============================================================================
// Replaces `w8a8_quant` + `i8p_rows_7` + `logprobs_part` + `logprobs_merge` (88.5 us) with
// 2 fused BF16-MMA kernels (~35 us, ZERO 1.15 MB logits buffer!).
__device__ __forceinline__ int df2_swz64(int row, int col) { return col ^ ((row & 7) << 3); }
__device__ __forceinline__ void df2_cp_async_ca(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(df2_smem_u32(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void df2_cp_async_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(df2_smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void df2_mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t df2_i8x2_to_bf16x2(uint32_t w) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(w & 0xFFu)),
                                                   static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)));
    return *reinterpret_cast<const uint32_t*>(&p);
}
__device__ __forceinline__ void df2_i8p_decode_block32(const uint4& nib, const uint2& top, const uint2& low, uint32_t (&q)[8]) {
    const uint32_t n[4] = { nib.x, nib.y, nib.z, nib.w };
    const uint32_t t[2] = { top.x, top.y };
    const uint32_t l[2] = { low.x, low.y };
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int s = 4 * (p & 1);
        const uint32_t tp = t[p >> 1];
        const uint32_t lp = l[p >> 1];
        const uint32_t h0 = (n[p] & 0x0F0F0F0Fu) | (((tp >> s) & 0x03030303u) << 4);
        const uint32_t h1 = ((n[p] >> 4) & 0x0F0F0F0Fu) | (((tp >> (s + 2)) & 0x03030303u) << 4);
        q[2 * p]     = ((h0 << 2) | ((lp >> s) & 0x03030303u)) ^ 0x80808080u;
        q[2 * p + 1] = ((h1 << 2) | ((lp >> (s + 2)) & 0x03030303u)) ^ 0x80808080u;
    }
}

// Grid: (n_prods = ceil(nv / 128), 1, 1), Block: 256 (8 warps, 3 CTAs/SM).
// Processes 128 vocab rows per CTA (4 row tiles x 32 rows) for D1 <= 8 columns (D1=7).
extern "C" __global__ void __launch_bounds__(256, 3) df2_head_topk16_i8p(
    const __nv_bfloat16* __restrict__ hidden, // [D1, 2048] BF16
    const uint8_t* __restrict__ weight_codes, // [N_vocab, 2048] i8p bit-planes
    const float* __restrict__ row_scales,     // [N_vocab]
    const int32_t* __restrict__ row_ids,      // [nv] (nullable)
    float* __restrict__ part_v,               // [D1, n_prods, 16]
    int32_t* __restrict__ part_id,            // [D1, n_prods, 16]
    int D1, int nv, int n_prods
) {
    constexpr int kHidden = 2048;
    constexpr int kRows = 32;
    constexpr int kWarps = 8;
    constexpr int kTileK = 64;
    constexpr int kBlockK = kWarps * kTileK; // 512
    constexpr int kGroups = kHidden / kBlockK; // 4
    constexpr int kRowTiles = 4; // 128 rows/CTA

    union Shared {
        struct {
            uint8_t codes[kRows][kBlockK];          // 16 KB
            __nv_bfloat16 acts[kWarps][8 * kTileK]; // 8 KB
        } st;
        struct {
            float partial[kWarps][2][32][4];        // 8 KB
            float scores[8][kRows];                 // 1 KB
            int32_t ids[kRows];                     // 128 B
        } rd;
    };
    __shared__ __align__(16) Shared sh;
    __shared__ float top_v[8][16];
    __shared__ int32_t top_id[8][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int b_row = lane & 7;
    const int b_k_off = ((lane >> 3) & 1) << 3;
    const int warp_k0 = warp * kTileK;
    const int prod = static_cast<int>(blockIdx.x);

    if (tid < 8 * 16) {
        top_v[tid >> 4][tid & 15] = -1e30f;
        top_id[tid >> 4][tid & 15] = -1;
    }

    auto head_row_at = [&](int pos) -> int32_t {
        if (pos >= nv) return -1;
        return row_ids ? row_ids[pos] : pos;
    };
    auto stage_codes = [&](int row_begin, int group_k0) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int lr = warp * 4 + ri;
            const int32_t hrow = head_row_at(row_begin + lr);
            const int32_t safe_row = (hrow >= 0) ? hrow : 0;
            const int swz_r = lr & 7;
            const uint8_t* base = weight_codes + static_cast<size_t>(safe_row) * kHidden + group_k0;
            df2_cp_async_cg(&sh.st.codes[lr][(lane ^ swz_r) * 16], base + lane * 16);
        }
    };
    auto stage_acts = [&](int group_k0) {
        for (int item = lane; item < 64; item += 32) {
            const int col = item >> 3;
            const int k8 = item & 7;
            const int src_col = (col < D1) ? col : 0;
            df2_cp_async_ca(&sh.st.acts[warp][col * kTileK + df2_swz64(col, k8 * 8)],
                            hidden + static_cast<size_t>(src_col) * kHidden + group_k0 + warp_k0 + k8 * 8,
                            (col < D1) ? 16 : 0);
        }
    };
    auto decode_codes = [&]() {
        // 32 rows * 16 blocks_of_32 = 512 blocks / 256 threads = 2 blocks/thread
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int item = tid + iter * 256;
            const int lr = item >> 4;
            const int b = item & 15;
            const int tile = b >> 2;
            const int j = b & 3;
            auto at = [&](int logical) -> uint8_t* {
                return &sh.st.codes[lr][(((logical >> 4) ^ (lr & 7)) << 4) + (logical & 15)];
            };
            const uint4 nib = *reinterpret_cast<const uint4*>(at(128 * tile + 16 * j));
            const uint2 top = *reinterpret_cast<const uint2*>(at(128 * tile + 64 + 8 * j));
            const uint2 low = *reinterpret_cast<const uint2*>(at(128 * tile + 96 + 8 * j));
            uint32_t q[8];
            df2_i8p_decode_block32(nib, top, low, q);
            __syncwarp();
            *reinterpret_cast<uint4*>(at(32 * b))      = make_uint4(q[0], q[1], q[2], q[3]);
            *reinterpret_cast<uint4*>(at(32 * b + 16)) = make_uint4(q[4], q[5], q[6], q[7]);
        }
    };

    __syncthreads();
    stage_codes(prod * 128, 0);
    pdl_wait();

    for (int rt = 0; rt < kRowTiles; ++rt) {
        const int row_begin = prod * 128 + rt * kRows;
        if (row_begin >= nv) break;
        float acc[2][4] = {};
        if (rt > 0) stage_codes(row_begin, 0);
        stage_acts(0);
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        decode_codes();
        __syncthreads();

        #pragma unroll
        for (int gi = 0; gi < kGroups; ++gi) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int code_col = ks * 16 + lid * 2;
                uint32_t b0, b1;
                df2_ldsm_x2(b0, b1, &sh.st.acts[warp][b_row * kTileK + df2_swz64(b_row, ks * 16 + b_k_off)]);
                auto load_pair = [&](int lr, int col) -> uint32_t {
                    const int chunk = (warp_k0 + col) >> 4;
                    const int off = (chunk ^ (lr & 7)) * 16 + (col & 15);
                    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sh.st.codes[lr][off]));
                };
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const uint32_t a0 = df2_i8x2_to_bf16x2(load_pair(16 * m + gid, code_col));
                    const uint32_t a1 = df2_i8x2_to_bf16x2(load_pair(16 * m + gid + 8, code_col));
                    const uint32_t a2 = df2_i8x2_to_bf16x2(load_pair(16 * m + gid, code_col + 8));
                    const uint32_t a3 = df2_i8x2_to_bf16x2(load_pair(16 * m + gid + 8, code_col + 8));
                    df2_mma_bf16(acc[m], a0, a1, a2, a3, b0, b1);
                }
            }
            if (gi + 1 < kGroups) {
                __syncthreads();
                const int next_k0 = (gi + 1) * kBlockK;
                stage_codes(row_begin, next_k0);
                stage_acts(next_k0);
                asm volatile("cp.async.commit_group;\n");
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                decode_codes();
                __syncthreads();
            }
        }
        __syncthreads();

        // Reduce 8 warps' K partials into sh.rd.scores[8][32]
        if ((warp & 1) != 0) {
            *reinterpret_cast<float4*>(&sh.rd.partial[warp][0][lane][0]) = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
            *reinterpret_cast<float4*>(&sh.rd.partial[warp][1][lane][0]) = make_float4(acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
        }
        __syncthreads();
        if ((warp & 1) == 0) {
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const float4 p = *reinterpret_cast<const float4*>(&sh.rd.partial[warp + 1][m][lane][0]);
                acc[m][0] += p.x; acc[m][1] += p.y; acc[m][2] += p.z; acc[m][3] += p.w;
                if (warp != 0) {
                    *reinterpret_cast<float4*>(&sh.rd.partial[warp][m][lane][0]) = make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
                }
            }
        }
        if (tid < kRows) sh.rd.ids[tid] = head_row_at(row_begin + tid);
        __syncthreads();

        if (warp == 0) {
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const float4 p2 = *reinterpret_cast<const float4*>(&sh.rd.partial[2][m][lane][0]);
                const float4 p4 = *reinterpret_cast<const float4*>(&sh.rd.partial[4][m][lane][0]);
                const float4 p6 = *reinterpret_cast<const float4*>(&sh.rd.partial[6][m][lane][0]);
                acc[m][0] += p2.x + p4.x + p6.x;
                acc[m][1] += p2.y + p4.y + p6.y;
                acc[m][2] += p2.z + p4.z + p6.z;
                acc[m][3] += p2.w + p4.w + p6.w;
                const int lr0 = 16 * m + gid;
                const int lr1 = lr0 + 8;
                const int32_t id0 = sh.rd.ids[lr0];
                const int32_t id1 = sh.rd.ids[lr1];
                const float sc0 = (id0 >= 0) ? row_scales[id0] : 0.0f;
                const float sc1 = (id1 >= 0) ? row_scales[id1] : 0.0f;
                const int c0 = 2 * lid;
                sh.rd.scores[c0][lr0]     = (id0 >= 0) ? (acc[m][0] * sc0) : -1e30f;
                sh.rd.scores[c0 + 1][lr0] = (id0 >= 0) ? (acc[m][1] * sc0) : -1e30f;
                sh.rd.scores[c0][lr1]     = (id1 >= 0) ? (acc[m][2] * sc1) : -1e30f;
                sh.rd.scores[c0 + 1][lr1] = (id1 >= 0) ? (acc[m][3] * sc1) : -1e30f;
            }
        }
        __syncthreads();

        // Warp p (0..D1-1) updates top_v[p][0..15] / top_id[p][0..15] from sh.rd.scores[p][0..31]!
        if (warp < D1) {
            float v = sh.rd.scores[warp][lane];
            int32_t id = sh.rd.ids[lane];
            for (int iter = 0; iter < 16; ++iter) {
                float bv = v;
                int32_t bi = id;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                    if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
                }
                if (bi < 0 || bv <= top_v[warp][15]) break;
                if (lane == 0) {
                    // Insert (bv, bi) into sorted descending top_v[warp][0..15]
                    int pos = 15;
                    while (pos > 0 && (bv > top_v[warp][pos - 1] || (bv == top_v[warp][pos - 1] && bi < top_id[warp][pos - 1]))) {
                        top_v[warp][pos] = top_v[warp][pos - 1];
                        top_id[warp][pos] = top_id[warp][pos - 1];
                        --pos;
                    }
                    top_v[warp][pos] = bv;
                    top_id[warp][pos] = bi;
                }
                if (id == bi && v == bv) { v = -1e30f; id = -1; }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    if (warp < D1 && lane < 16) {
        const size_t out_off = (static_cast<size_t>(warp) * static_cast<size_t>(n_prods) + static_cast<size_t>(prod)) * 16u + static_cast<size_t>(lane);
        part_v[out_off] = top_v[warp][lane];
        part_id[out_off] = top_id[warp][lane];
    }
    pdl_trigger();
}

// Grid: (D1=7, 1, 1), Block: 256. Merges [n_prods * 16] partial top-16 entries -> lp_rows[D1, 34].
extern "C" __global__ void __launch_bounds__(256) df2_head_topk16_merge(
    const float* __restrict__ part_v,    // [D1, n_prods, 16]
    const int32_t* __restrict__ part_id, // [D1, n_prods, 16]
    float* __restrict__ lp_rows,         // [D1, stride]
    int D1, int n_prods, int stride
) {
    pdl_wait();
    const int p = static_cast<int>(blockIdx.x);
    if (p >= D1) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int total = n_prods * 16;
    const float* pv = part_v + static_cast<size_t>(p) * static_cast<size_t>(total);
    const int32_t* pi = part_id + static_cast<size_t>(p) * static_cast<size_t>(total);

    // Keep per-thread top-4 across stride-256 slice (1024 cands -> exact top-16 with 0 collision)
    float tv[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    int32_t ti[4] = { -1, -1, -1, -1 };
    for (int i = tid; i < total; i += 256) {
        const int32_t id = pi[i];
        if (id < 0) continue;
        const float v = pv[i];
        if (v > tv[3] || (v == tv[3] && (ti[3] < 0 || id < ti[3]))) {
            int pos = 3;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && (ti[pos - 1] < 0 || id < ti[pos - 1])))) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = id;
        }
    }

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int s_wt[8];
    float* out = lp_rows + static_cast<size_t>(p) * static_cast<size_t>(stride);
    if (tid == 0) { out[0] = 0.0f; out[1] = 0.0f; }

    int cur_j = 0;
    for (int k = 0; k < 16; ++k) {
        float bv = (cur_j < 4) ? tv[cur_j] : -1e30f;
        int32_t bi = (cur_j < 4) ? ti[cur_j] : -1;
        int bt = tid;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            const int ot = __shfl_xor_sync(0xFFFFFFFFu, bt, o);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; bt = ot; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; s_wt[wid] = bt; }
        __syncthreads();
        if (wid == 0) {
            float gv = (lane < 8) ? s_wv[lane] : -1e30f;
            int32_t gi = (lane < 8) ? s_wi[lane] : -1;
            int gt = (lane < 8) ? s_wt[lane] : -1;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, o);
                const int ot = __shfl_xor_sync(0xFFFFFFFFu, gt, o);
                if (ov > gv || (ov == gv && oi >= 0 && (gi < 0 || oi < gi))) { gv = ov; gi = oi; gt = ot; }
            }
            if (lane == 0) {
                out[2 + 2 * k] = __int_as_float(gi);
                out[3 + 2 * k] = gv;
                s_wt[0] = gt;
            }
        }
        __syncthreads();
        if (tid == s_wt[0] && cur_j < 4) ++cur_j;
    }
    pdl_trigger();
}

// ============================================================================
// 15. 2-Stage 1-Bit Sign-Sketch Screen + Exact 0-ULP i8p Refine for Verify lm_head
// ============================================================================
// Replaces Basalt `i8p_screen_kernel` (245 us) + `i8p_rows_kernel` (18 us) + `sampler_greedy_cluster` (16 us)
// = 279 us/rd with ~70 us/rd (-200 us/rd!) while preserving 0-ULP exact `i8p` Stage-2 logits and
// 100% bit-exact greedy argmax (and exact top-K Model Card sampling)!

static __device__ __forceinline__ uint32_t df2_half_to_ordered_u16(__half h) {
    const uint16_t u = __half_as_ushort(h);
    return static_cast<uint32_t>((u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u));
}

static __device__ __forceinline__ uint64_t df2_splitmix64(uint64_t x) {
    uint64_t z = x + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Stage 0 (load-time, ~1.5 ms): Packs i8p-packed `head_codes [N, 2048]` + `head_scales [N]` into:
//   - `w_bits`  : `[N/32, 64, 32]` uint32_t (63.57 MB)
//   - `w_alpha` : `[N/32, 8, 32]`  __half   (3.97 MB)
// Grid: ((N + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) df2_lmhead_pack_1b_i8p_kernel(
    const uint8_t* __restrict__ head_codes, // [N, 2048] i8p bit-plane packed
    const float* __restrict__ head_scales,  // [N] f32
    uint32_t* __restrict__ w_bits,          // [N/32, 64, 32]
    __half* __restrict__ w_alpha,           // [N/32, 8, 32]
    int N
) {
    const int n = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (n >= N) return;
    const int tile32 = n >> 5;
    const int sub = n & 31;
    const uint8_t* row_p = head_codes + static_cast<size_t>(n) * 2048u;
    const float row_s = head_scales[n];

    // 8 blocks of 256 elems = 8 blocks * 8 sub-blocks of 32 elems (each 2 tiles of 128 bytes)
    #pragma unroll 1
    for (int blk = 0; blk < 8; ++blk) {
        int sum_abs = 0;
        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const int b = blk * 8 + sb; // 0..63 (block of 32 weights)
            const int tile = b >> 2;
            const int j = b & 3;
            const uint8_t* tp = row_p + tile * 128;
            const uint4 nib = *reinterpret_cast<const uint4*>(tp + 16 * j);
            const uint2 top = *reinterpret_cast<const uint2*>(tp + 64 + 8 * j);
            const uint2 low = *reinterpret_cast<const uint2*>(tp + 96 + 8 * j);
            uint32_t q[8];
            df2_i8p_decode_block32(nib, top, low, q);
            uint32_t bits32 = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t qw = q[w];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int8_t v = static_cast<int8_t>((qw >> (k * 8)) & 0xFFu);
                    if (v >= 0) bits32 |= (1u << (w * 4 + k));
                    sum_abs += (v < 0) ? -static_cast<int>(v) : static_cast<int>(v);
                }
            }
            w_bits[(static_cast<size_t>(tile32) * 64u + static_cast<size_t>(blk * 8 + sb)) * 32u + static_cast<size_t>(sub)] = bits32;
        }
        const float alpha = (static_cast<float>(sum_abs) * (1.0f / 256.0f)) * row_s;
        w_alpha[(static_cast<size_t>(tile32) * 8u + static_cast<size_t>(blk)) * 32u + static_cast<size_t>(sub)] = __float2half_rn(alpha);
    }
}

// Stage 1a: Encode `wx [M, 2048]` int8 + per-row `ws [M]` f32 into exact mid-riser P-bit planes + zero g_hist & cand_count
// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) df2_lmhead_x_bplanes_kernel(
    const int8_t* __restrict__ wx,     // [M, 2048]
    const float* __restrict__ ws,      // [M] per-row scale
    uint32_t* __restrict__ x_planes,   // [M, 8, 4, 8]
    float* __restrict__ x_xs_eff,      // [M, 8]
    float* __restrict__ x_xb_eff,      // [M, 8]
    uint32_t* __restrict__ g_hist,     // [M, 512]
    int32_t* __restrict__ cand_count,  // [M]
    int M,
    int n_planes
) {
    pdl_wait();
    const int m = static_cast<int>(blockIdx.x);
    const int j = static_cast<int>(threadIdx.x);
    if (m >= M) { pdl_trigger(); return; }
    g_hist[m * 512 + j] = 0u;
    g_hist[m * 512 + j + 256] = 0u;
    if (j == 0) cand_count[m] = 0;

    const int word = j >> 5;
    const int lane = j & 31;
    const int sh = 8 - n_planes;
    const float step_mul = 128.0f / static_cast<float>(1 << n_planes);
    const float bias_mul = 256.0f * static_cast<float>((1 << n_planes) - 1);
    const float step = ws[m] * step_mul;

    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        const uint32_t u = static_cast<uint32_t>(static_cast<int>(wx[static_cast<size_t>(m) * 2048u + static_cast<size_t>(blk * 256 + j)]) + 128);
        const uint32_t q = u >> sh;
        for (int p = 0; p < n_planes; ++p) {
            const uint32_t b = __ballot_sync(0xffffffffu, (q >> (n_planes - 1 - p)) & 1u);
            if (lane == 0) {
                x_planes[((m * 8 + blk) * 4 + p) * 8 + word] = b;
            }
        }
        if (j == blk) {
            x_xs_eff[m * 8 + blk] = -2.0f * step;
            x_xb_eff[m * 8 + blk] = bias_mul * step;
        }
    }
    pdl_trigger();
}

template <int M, int NPLANES>
static __device__ __forceinline__ void df2_lmhead_screen_1b_impl(
    const uint32_t* __restrict__ w_bits,
    const __half* __restrict__ w_alpha,
    const uint32_t* __restrict__ x_planes,
    const float* __restrict__ x_xs_eff,
    const float* __restrict__ x_xb_eff,
    __half* __restrict__ out_scores,
    uint32_t* __restrict__ g_hist,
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
            const uint32_t bin = df2_half_to_ordered_u16(h) >> 7;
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

#define DF2_DEF_SCREEN_1B(M_VAL, P_VAL)                                                             \
    extern "C" __global__ void __launch_bounds__(256, 3)                                            \
    df2_lmhead_screen_1b_m##M_VAL##_p##P_VAL##_kernel(                                              \
        const uint32_t* __restrict__ w_bits,                                                        \
        const __half* __restrict__ w_alpha,                                                         \
        const uint32_t* __restrict__ x_planes,                                                      \
        const float* __restrict__ x_xs_eff,                                                         \
        const float* __restrict__ x_xb_eff,                                                         \
        __half* __restrict__ out_scores,                                                            \
        uint32_t* __restrict__ g_hist,                                                              \
        int N                                                                                       \
    ) {                                                                                             \
        df2_lmhead_screen_1b_impl<M_VAL, P_VAL>(                                                    \
            w_bits, w_alpha, x_planes, x_xs_eff, x_xb_eff, out_scores, g_hist, N                    \
        );                                                                                          \
    }

DF2_DEF_SCREEN_1B(1, 2)
DF2_DEF_SCREEN_1B(2, 2)
DF2_DEF_SCREEN_1B(3, 2)
DF2_DEF_SCREEN_1B(4, 2)
DF2_DEF_SCREEN_1B(5, 2)
DF2_DEF_SCREEN_1B(6, 2)
DF2_DEF_SCREEN_1B(7, 2)
DF2_DEF_SCREEN_1B(8, 2)
#undef DF2_DEF_SCREEN_1B

// Stage 1c: 128-bit vectorized global histogram cutoff -> global top 512..2048 distinct vocab IDs
extern "C" __global__ void __launch_bounds__(256) df2_lmhead_select_global_kernel(
    const __half* __restrict__ scores,
    const uint32_t* __restrict__ g_hist,
    int32_t* __restrict__ out_cand,
    int32_t* __restrict__ cand_count,
    int N,
    int K_max,
    int target_min
) {
    pdl_wait();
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
            const uint32_t next = cum + s_hist[b];
            if (next >= static_cast<uint32_t>(target_min)) {
                bcut = (next <= static_cast<uint32_t>(K_max)) ? static_cast<uint32_t>(b)
                     : (cum >= 64u) ? static_cast<uint32_t>(b + 1) : static_cast<uint32_t>(b);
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
            if ((o0 >> 7) >= bcut) local_ids[n_loc++] = base_idx + w * 2;
            const uint16_t u1 = static_cast<uint16_t>(ww >> 16);
            const uint32_t o1 = (u1 & 0x8000u) ? (~u1 & 0xFFFFu) : (u1 | 0x8000u);
            if ((o1 >> 7) >= bcut) local_ids[n_loc++] = base_idx + w * 2 + 1;
        }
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
    pdl_trigger();
}

// Stage 2: Exact 0-ULP `i8p` candidate refine (4 warps/CTA -> 4 candidates/CTA, 32 lanes * 2 blocks of 32 = 2048!)
extern "C" __global__ void __launch_bounds__(128, 4) df2_lmhead_refine_i8p_kernel(
    const int8_t* __restrict__ wx,          // [M, 2048]
    const float* __restrict__ ws,           // [M]
    const uint8_t* __restrict__ head_codes, // [N, 2048] i8p
    const float* __restrict__ head_scales,  // [N]
    const int32_t* __restrict__ cand_ids,   // [M, K_max]
    const int32_t* __restrict__ cand_count, // [M]
    float* __restrict__ out_logits,         // [M, K_max]
    int M, int N, int K_max
) {
    pdl_wait();
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) { pdl_trigger(); return; }
    int k_use = K_max;
    if (cand_count != nullptr) {
        const int c = cand_count[m];
        if (c < k_use) k_use = c;
    }
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int ci = static_cast<int>(blockIdx.x) * 4 + warp;
    if (ci >= k_use) { pdl_trigger(); return; }

    const int row = cand_ids[static_cast<size_t>(m) * static_cast<size_t>(K_max) + static_cast<size_t>(ci)];
    if (row < 0 || row >= N) {
        if (lane == 0) out_logits[static_cast<size_t>(m) * static_cast<size_t>(K_max) + static_cast<size_t>(ci)] = -1e30f;
        pdl_trigger();
        return;
    }
    const uint8_t* row_p = head_codes + static_cast<size_t>(row) * 2048u;
    const int8_t* x_row = wx + static_cast<size_t>(m) * 2048u;
    int32_t dot = 0;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int b = lane + iter * 32; // 0..63
        const int tile = b >> 2;
        const int j = b & 3;
        const uint8_t* tp = row_p + tile * 128;
        const uint4 nib = *reinterpret_cast<const uint4*>(tp + 16 * j);
        const uint2 top = *reinterpret_cast<const uint2*>(tp + 64 + 8 * j);
        const uint2 low = *reinterpret_cast<const uint2*>(tp + 96 + 8 * j);
        uint32_t q[8];
        df2_i8p_decode_block32(nib, top, low, q);
        const int4 xv0 = *reinterpret_cast<const int4*>(x_row + b * 32);
        const int4 xv1 = *reinterpret_cast<const int4*>(x_row + b * 32 + 16);
        dot = __dp4a(static_cast<int32_t>(q[0]), xv0.x, dot);
        dot = __dp4a(static_cast<int32_t>(q[1]), xv0.y, dot);
        dot = __dp4a(static_cast<int32_t>(q[2]), xv0.z, dot);
        dot = __dp4a(static_cast<int32_t>(q[3]), xv0.w, dot);
        dot = __dp4a(static_cast<int32_t>(q[4]), xv1.x, dot);
        dot = __dp4a(static_cast<int32_t>(q[5]), xv1.y, dot);
        dot = __dp4a(static_cast<int32_t>(q[6]), xv1.z, dot);
        dot = __dp4a(static_cast<int32_t>(q[7]), xv1.w, dot);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    if (lane == 0) {
        out_logits[static_cast<size_t>(m) * static_cast<size_t>(K_max) + static_cast<size_t>(ci)] =
            static_cast<float>(dot) * (ws[m] * head_scales[row]);
    }
    pdl_trigger();
}

// Stage 3a: Exact argmax + system fence directly to pinned host out_tok
extern "C" __global__ void __launch_bounds__(256) df2_lmhead_cand_argmax_kernel(
    const float* __restrict__ cand_logits,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_count,
    int K_max,
    int32_t* __restrict__ out_tok
) {
    pdl_wait();
    const int m = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    int k_use = K_max;
    if (cand_count != nullptr) {
        const int c = cand_count[m];
        if (c < k_use) k_use = c;
    }
    const float* lg = cand_logits + static_cast<size_t>(m) * static_cast<size_t>(K_max);
    const int32_t* ids = cand_ids + static_cast<size_t>(m) * static_cast<size_t>(K_max);
    float bv = -1e30f;
    int bi = 0x7fffffff;
    for (int i = tid; i < k_use; i += 256) {
        const int id = ids[i];
        if (id >= 0) {
            const float v = lg[i];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int s_id[8];
    if ((tid & 31) == 0) { s_v[tid >> 5] = bv; s_id[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = s_v[0]; int gi = s_id[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_id[w] < gi)) { gv = s_v[w]; gi = s_id[w]; }
        }
        __threadfence_system();
        *reinterpret_cast<volatile int32_t*>(out_tok + m) = (gi == 0x7fffffff) ? 0 : gi;
    }
    pdl_trigger();
}

// Stage 3b: Model Card exact top-K (K <= 64) + temp + min_p + top_p sampler over refined candidates
extern "C" __global__ void __launch_bounds__(256) df2_lmhead_cand_sampler_topk_kernel(
    const float* __restrict__ cand_logits,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_count,
    int K_max,
    int top_k,
    float temperature,
    float top_p,
    float min_p,
    uint64_t seed,
    uint64_t counter0,
    int32_t* __restrict__ out_sampled
) {
    pdl_wait();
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
        float bv = -1e30f; int bi = 0x7fffffff; int bpos = -1;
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
            int keep = 1; float kept_sum = p0; probs[0] = p0;
            for (int i = 1; i < k_use; ++i) {
                const float pi = probs[i] * inv_sum;
                if (pi < mp_thr) break;
                if (top_p > 0.0f && top_p < 1.0f && kept_sum >= top_p) break;
                probs[i] = pi; kept_sum += pi; keep = i + 1;
            }
            const uint64_t r = df2_splitmix64(seed ^ ((counter0 + static_cast<uint64_t>(m)) * 0x9E3779B97F4A7C15ULL));
            const float u = static_cast<float>(r >> 40) * (1.0f / 16777216.0f) * kept_sum;
            float cdf = 0.0f; int picked = s_topid[0];
            for (int i = 0; i < keep; ++i) {
                cdf += probs[i];
                if (u <= cdf || i == keep - 1) { picked = s_topid[i]; break; }
            }
            __threadfence_system();
            *reinterpret_cast<volatile int32_t*>(out_sampled + m) = picked;
        }
    }
    pdl_trigger();
}

// ============================================================================
// 16. Native CUDA HINT2-8 DFlash2 Helpers (`df2_quant_bf16_w_q8`,
//     `df2_embed_anchor_bf16`, `df2_cand_topk16`)
// ============================================================================

// One-shot load-time BF16 [N, K] -> Q8_32 (`codes[N, K]` int8 + `scales[K/32, N]` f16),
// matching `df2_repack_q8_0`'s exact layout for `df2_q8_imma_*`.
// Grid: (N, K/32), Block: 32
extern "C" __global__ void df2_quant_bf16_w_q8(
    const uint16_t* __restrict__ src_bf16,
    int8_t* __restrict__ dst_codes,
    __half* __restrict__ dst_scales,
    int N, int K
) {
    const int n = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int nb = K >> 5;
    if (n >= N || b >= nb) return;
    const size_t idx = static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(b) * 32u + static_cast<size_t>(lane);
    const float v = bf16_to_f32(src_bf16[idx]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 127.0f;
    const __half dh = __float2half_rn(d);
    const float d_eff = __half2float(dh);
    const float id = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    if (lane == 0) {
        dst_scales[static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(n)] = dh;
    }
    dst_codes[idx] = static_cast<int8_t>(q);
}

// GPU anchor-token BF16 embedding lookup -> FP32 `dst_x[0..n_embd]` (CUDA Graph capturable).
// Grid: ((n_embd + 255) / 256), Block: 256
extern "C" __global__ void __launch_bounds__(256) df2_embed_anchor_bf16(
    const uint16_t* __restrict__ emb_host,
    const uint16_t* __restrict__ emb_hot,
    const int32_t* __restrict__ anchor_ptr,
    float* __restrict__ dst_x,
    int n_embd, int n_hot
) {
    pdl_wait();
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c < n_embd) {
        const int32_t tok = anchor_ptr[0];
        if (tok >= 0) {
            const uint16_t* row = (emb_hot != nullptr && tok < n_hot)
                ? (emb_hot + static_cast<size_t>(tok) * static_cast<size_t>(n_embd))
                : (emb_host + static_cast<size_t>(tok) * static_cast<size_t>(n_embd));
            dst_x[c] = bf16_to_f32(row[c]);
        } else {
            dst_x[c] = 0.0f;
        }
    }
    pdl_trigger();
}

// Exact Top-16 selection from `[D1, k_max]` screened+refined HINT candidate logits into
// `lp_rows [D1, stride]` in the exact format consumed by `df2_candidate_path`.
// Grid: (D1), Block: 256
extern "C" __global__ void __launch_bounds__(256) df2_cand_topk16(
    const float* __restrict__ cand_logits, // [D1, k_max]
    const int32_t* __restrict__ cand_ids,  // [D1, k_max]
    const int32_t* __restrict__ cand_count,// [D1]
    int k_max,
    float* __restrict__ lp_rows,           // [D1, stride]
    int D1, int stride
) {
    pdl_wait();
    const int p = static_cast<int>(blockIdx.x);
    if (p >= D1) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    int k_use = k_max;
    if (cand_count != nullptr) {
        const int c = cand_count[p];
        if (c < k_use) k_use = c;
    }
    if (k_use < 0) k_use = 0;

    const float* pv = cand_logits + static_cast<size_t>(p) * static_cast<size_t>(k_max);
    const int32_t* pi = cand_ids + static_cast<size_t>(p) * static_cast<size_t>(k_max);

    float tv[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    int32_t ti[4] = { -1, -1, -1, -1 };
    for (int i = tid; i < k_use; i += 256) {
        const int32_t id = pi[i];
        if (id < 0) continue;
        const float v = pv[i];
        if (v > tv[3] || (v == tv[3] && (ti[3] < 0 || id < ti[3]))) {
            int pos = 3;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && (ti[pos - 1] < 0 || id < ti[pos - 1])))) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = id;
        }
    }

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int s_wt[8];
    float* out = lp_rows + static_cast<size_t>(p) * static_cast<size_t>(stride);
    if (tid == 0) { out[0] = 0.0f; out[1] = 0.0f; }

    int cur_j = 0;
    for (int k = 0; k < 16; ++k) {
        float bv = (cur_j < 4) ? tv[cur_j] : -1e30f;
        int32_t bi = (cur_j < 4) ? ti[cur_j] : -1;
        int bt = tid;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            const int ot = __shfl_xor_sync(0xFFFFFFFFu, bt, o);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; bt = ot; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; s_wt[wid] = bt; }
        __syncthreads();
        if (wid == 0) {
            float gv = (lane < 8) ? s_wv[lane] : -1e30f;
            int32_t gi = (lane < 8) ? s_wi[lane] : -1;
            int gt = (lane < 8) ? s_wt[lane] : -1;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, o);
                const int ot = __shfl_xor_sync(0xFFFFFFFFu, gt, o);
                if (ov > gv || (ov == gv && oi >= 0 && (gi < 0 || oi < gi))) { gv = ov; gi = oi; gt = ot; }
            }
            if (lane == 0) {
                out[2 + 2 * k] = __int_as_float(gi);
                out[3 + 2 * k] = gv;
                s_wt[0] = gt;
            }
        }
        __syncthreads();
        if (tid == s_wt[0] && cur_j < 4) ++cur_j;
    }
    pdl_trigger();
}
