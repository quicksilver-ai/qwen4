// SPDX-License-Identifier: Apache-2.0
// Strict-IEEE non-GEMM CUDA kernels for Qwen4-35B-A3B HINT2–HINT8 v2 end-to-end execution.
//
// Compiled strictly WITHOUT `--use_fast_math` for BOTH universal SM75+ (`-arch=sm_75`)
// and Blackwell (`-arch=sm_120a`, `-arch=sm_121a`).
//
// Covers every non-HINT2–8 op in the Qwen4-35B-A3B forward pass:
//   1. Token embedding broadcast (BF16 -> FP32 4-stream HC state)
//   2. Hyper-Connections (HC) per-stream RMSNorm, SiLU scale, sigmoid stream mix,
//      BF16 inject projection (`2 * sigmoid(dot / 4)`), residual stream write
//   3. Layer-1 PLE fused gate + norm_conv + dilated causal Conv1D (k=4, d=3) + SiLU + add
//   4. Small BF16 GEMV/GEMM (`in_proj_a`, `in_proj_b`, `mlp.gate`, `shared_expert_gate`)
//   5. GDN causal depthwise Conv1D (k=4) + SiLU, Q/K RMS-norm + scale, and exact FP32
//      recurrent delta-rule update + plain-weight RMSNorm * SiLU(z)
//   6. Full-Attention + QSA (Q/gate split, Q/K RMSNorm + NeoX partial RoPE 64-dim,
//      INT8 KV cache write, indexer Q/K norm + RoPE + 4-token block pooling,
//      QSA ReLU-sum block scoring + top-512 selection, causal INT8-KV attention + sigmoid gate)
//   7. MoE strict-F32 softmax + top-8 + renorm router, tile planner for grouped GEMM,
//      fused SwiGLU + H256 signed FWHT + `I8-H256-B256F` activation quantizer (both
//      interleaved `[gate, up]` and split `gate`/`up`), and routed + shared combine
//   8. Deterministic 2-stage block argmax + top-K extraction for Greedy & Model Card sampling

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <math.h>
#include <stdint.h>

#include "hint_v2_decode.cuh"

namespace qwen4_hint_ops {

using qwen4_hint::bf16_bits_to_f32;
using qwen4_hint::f32_to_bf16_bits_rne;
using qwen4_hint::fwht_h256_warp;
using qwen4_hint::fwht256_quant_warp_store;
using qwen4_hint::ieee_div_rn;
using qwen4_hint::ieee_mul_rn;
using qwen4_hint::ieee_rsqrt_rn;
using qwen4_hint::kScaleFloorBits;
using qwen4_hint::max_nan_prop;
using qwen4_hint::pack_i8x4;
using qwen4_hint::pdl_trigger;
using qwen4_hint::pdl_wait;
using qwen4_hint::uint_bits_to_f32;

__device__ __forceinline__ float load_bf16(const uint16_t* p, size_t idx) {
    return bf16_bits_to_f32(p[idx]);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float sig_sfu_f32(float x) {
    float y;
    asm("{\n\t.reg .f32 t, e, d;\n\t"
        "mul.ftz.f32 t, %1, 0fBFB8AA3B;\n\t"
        "ex2.approx.ftz.f32 e, t;\n\t"
        "add.ftz.f32 d, e, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 %0, d;\n\t}"
        : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float silu_sfu_f32(float x) {
    return x * sig_sfu_f32(x);
}

__device__ __forceinline__ float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = max_nan_prop(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// ============================================================================
// 1. Embedding BF16 -> FP32 4-Stream HC Broadcast
// ============================================================================
// Grid: ((M * H + 255) / 256, 1, 1), Block: (256, 1, 1)

extern "C" __global__ void hint_embed_broadcast_f32_kernel(
    const uint16_t* __restrict__ emb_rows_bf16,  // [M, H]
    float* __restrict__ R_out,                   // [M, HC, H]
    int M,
    int H,
    int HC
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
    if (idx >= total) return;
    const size_t m = idx / static_cast<size_t>(H);
    const size_t d = idx - m * static_cast<size_t>(H);
    const float v = load_bf16(emb_rows_bf16, idx);
    for (int s = 0; s < HC; ++s) {
        R_out[(m * static_cast<size_t>(HC) + static_cast<size_t>(s)) * static_cast<size_t>(H) + d] = v;
    }
}

// ============================================================================
// 2. Hyper-Connections (HC) Kernels
// ============================================================================

// Per-stream RMSNorm: R [M, HC, H] -> n_flat [M, HC, H].
// Optionally fuses deferred HC write (`R += br_out * inj`) when `br_out != nullptr`.
// Grid: (HC, M, 1), Block: (256, 1, 1) (8 warps per stream row of length H=2048).
extern "C" __global__ void hint_hc_write_norm_f32_kernel(
    float* __restrict__ R,              // [M, HC, H] (in/out if br_out != nullptr)
    const float* __restrict__ br_out,   // [M, H] or nullptr
    const float* __restrict__ inj,      // [M, HC] or nullptr
    const uint16_t* __restrict__ nw,    // [HC * H] bf16
    float* __restrict__ n_flat,         // [M, HC, H]
    int M,
    int H,
    int HC,
    float eps,
    int delta_one
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (s >= HC || m >= M) return;

    pdl_wait();
    const size_t stream_off = (static_cast<size_t>(m) * static_cast<size_t>(HC) + static_cast<size_t>(s)) * static_cast<size_t>(H);
    const size_t w_off = static_cast<size_t>(s) * static_cast<size_t>(H);
    const float inj_val = (br_out != nullptr && inj != nullptr)
        ? inj[static_cast<size_t>(m) * static_cast<size_t>(HC) + static_cast<size_t>(s)]
        : 0.0f;
    const float* br_row = (br_out != nullptr) ? (br_out + static_cast<size_t>(m) * static_cast<size_t>(H)) : nullptr;

    float ss = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < H; d += 256) {
        float x = R[stream_off + static_cast<size_t>(d)];
        if (br_row != nullptr) {
            x = fmaf(br_row[d], inj_val, x);
            R[stream_off + static_cast<size_t>(d)] = x;
        }
        ss = fmaf(x, x, ss);
    }

    __shared__ float smem[8];
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = ieee_rsqrt_rn(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int d = static_cast<int>(threadIdx.x); d < H; d += 256) {
        const float x = R[stream_off + static_cast<size_t>(d)];
        float w = load_bf16(nw, w_off + static_cast<size_t>(d));
        if (delta_one) w += 1.0f;
        n_flat[stream_off + static_cast<size_t>(d)] = x * inv_rms * w;
    }
}

// HC SiLU scale: out[i] = silu(down[i] * inv_hc)
// Grid: ((count + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void hint_hc_silu_scale_f32_kernel(
    const float* __restrict__ down,
    float* __restrict__ out,
    int count,
    float inv_hc
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= count) return;
    out[idx] = silu_f32(down[idx] * inv_hc);
}

// HC stream mix: mixed[m, d] = sum_{s=0..HC-1} sigmoid(up[m, s, d]) * n_flat[m, s, d] * inv_hc
// Grid: ((M * H + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void hint_hc_mix_f32_kernel(
    const float* __restrict__ up,
    const float* __restrict__ n_flat,
    float* __restrict__ mixed,
    int M,
    int H,
    int HC,
    float inv_hc
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
    if (idx >= total) return;
    const size_t m = idx / static_cast<size_t>(H);
    const size_t d = idx - m * static_cast<size_t>(H);
    float acc = 0.0f;
    for (int s = 0; s < HC; ++s) {
        const size_t off = (m * static_cast<size_t>(HC) + static_cast<size_t>(s)) * static_cast<size_t>(H) + d;
        acc = fmaf(sigmoid_f32(up[off]) * n_flat[off], inv_hc, acc);
    }
    mixed[idx] = acc;
}

// HC branch injection projection: inj[m, s] = 2 * sigmoid((n_flat[m] @ w_inj[s]^T) * inv_hc)
// Grid: (HC, M, 1), Block: (256, 1, 1)
extern "C" __global__ void hint_hc_inject_bf16_kernel(
    const float* __restrict__ n_flat,     // [M, KH]
    const uint16_t* __restrict__ w_inj,   // [HC, KH] bf16
    float* __restrict__ inj_out,          // [M, HC]
    int M,
    int KH,
    int HC,
    float inv_hc
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (s >= HC || m >= M) return;

    const float* x_row = n_flat + static_cast<size_t>(m) * static_cast<size_t>(KH);
    const uint16_t* w_row = w_inj + static_cast<size_t>(s) * static_cast<size_t>(KH);

    float dot = 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < KH; k += 256) {
        dot = fmaf(x_row[k], load_bf16(w_row, static_cast<size_t>(k)), dot);
    }

    __shared__ float smem[8];
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[warp] = dot;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            inj_out[static_cast<size_t>(m) * static_cast<size_t>(HC) + static_cast<size_t>(s)] =
                2.0f * sigmoid_f32(v * inv_hc);
        }
    }
}

// Standalone HC write: R[m, s, d] += br_out[m, d] * inj[m, s]
// Grid: ((M * HC * H + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void hint_hc_write_f32_kernel(
    float* __restrict__ R,
    const float* __restrict__ br_out,
    const float* __restrict__ inj,
    int M,
    int H,
    int HC
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(HC) * static_cast<size_t>(H);
    if (idx >= total) return;
    pdl_wait();
    const size_t row = idx / static_cast<size_t>(H);
    const size_t d = idx - row * static_cast<size_t>(H);
    const size_t m = row / static_cast<size_t>(HC);
    R[idx] = fmaf(br_out[m * static_cast<size_t>(H) + d], inj[row], R[idx]);
    pdl_trigger();
}

// ============================================================================
// 3. Layer-1 PLE Gate + NormConv + Dilated Causal Conv1D (k=4, d=3) + Add
// ============================================================================

// Fused PLE per-stream gate + gv + norm_conv:
//   key4   = rmsNorm(key_raw[m, s], norm_key[s], eps, delta_one)
//   query4 = rmsNorm(R[m, s], norm_query[s], eps, delta_one)
//   gate   = sum_d(key4[d] * query4[d]) / sqrt(H)
//   g_sig  = sigmoid(sign(gate) * sqrt(max(|gate|, 1e-6f)))
//   gv     = g_sig * val[m, :]
//   gvn    = rmsNorm(gv, norm_conv[s], eps, delta_one)
// Grid: (HC, M, 1), Block: (256, 1, 1)
extern "C" __global__ void hint_ple_gate_gv_norm_f32_kernel(
    const float* __restrict__ R,              // [M, HC, H]
    const float* __restrict__ key_raw,        // [M, HC, H]
    const float* __restrict__ val,            // [M, H]
    const uint16_t* __restrict__ norm_key,    // [HC * H] bf16
    const uint16_t* __restrict__ norm_query,  // [HC * H] bf16
    const uint16_t* __restrict__ norm_conv,   // [HC * H] bf16
    float* __restrict__ gv_out,               // [M, HC, H]
    float* __restrict__ gvn_out,              // [M, HC, H]
    int M,
    int H,
    int HC,
    float eps,
    int delta_one
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (s >= HC || m >= M) return;

    pdl_wait();
    const size_t stream_off = (static_cast<size_t>(m) * static_cast<size_t>(HC) + static_cast<size_t>(s)) * static_cast<size_t>(H);
    const size_t w_off = static_cast<size_t>(s) * static_cast<size_t>(H);
    const float* val_row = val + static_cast<size_t>(m) * static_cast<size_t>(H);

    float ss_k = 0.0f;
    float ss_q = 0.0f;
    float ss_v = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < H; d += 256) {
        const float kr = key_raw[stream_off + static_cast<size_t>(d)];
        const float qr = R[stream_off + static_cast<size_t>(d)];
        const float vr = val_row[d];
        ss_k = fmaf(kr, kr, ss_k);
        ss_q = fmaf(qr, qr, ss_q);
        ss_v = fmaf(vr, vr, ss_v);
    }

    __shared__ float smem[33];
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    ss_k = warp_reduce_sum(ss_k);
    ss_q = warp_reduce_sum(ss_q);
    ss_v = warp_reduce_sum(ss_v);
    if (lane == 0) {
        smem[warp] = ss_k;
        smem[8 + warp] = ss_q;
        smem[16 + warp] = ss_v;
    }
    __syncthreads();

    if (warp == 0) {
        float vk = (lane < 8) ? smem[lane] : 0.0f;
        float vq = (lane < 8) ? smem[8 + lane] : 0.0f;
        float vv = (lane < 8) ? smem[16 + lane] : 0.0f;
        vk = warp_reduce_sum(vk);
        vq = warp_reduce_sum(vq);
        vv = warp_reduce_sum(vv);
        if (lane == 0) {
            smem[0] = ieee_rsqrt_rn(vk / static_cast<float>(H) + eps);
            smem[1] = ieee_rsqrt_rn(vq / static_cast<float>(H) + eps);
            smem[24] = vv;
        }
    }
    __syncthreads();
    const float inv_k = smem[0];
    const float inv_q = smem[1];
    // Barrier before any warp writes dot partials (eliminates smem[0..1] race, #358 B2).
    __syncthreads();

    float dot = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < H; d += 256) {
        float wk = load_bf16(norm_key, w_off + static_cast<size_t>(d));
        float wq = load_bf16(norm_query, w_off + static_cast<size_t>(d));
        if (delta_one) {
            wk += 1.0f;
            wq += 1.0f;
        }
        const float k4 = key_raw[stream_off + static_cast<size_t>(d)] * inv_k * wk;
        const float q4 = R[stream_off + static_cast<size_t>(d)] * inv_q * wq;
        dot = fmaf(k4, q4, dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[25 + warp] = dot;
    __syncthreads();

    if (warp == 0) {
        float vd = (lane < 8) ? smem[25 + lane] : 0.0f;
        vd = warp_reduce_sum(vd);
        if (lane == 0) {
            const float g_sc = vd * ieee_rsqrt_rn(static_cast<float>(H));
            const float g_abs = fabsf(g_sc);
            const float g_sqrt = sqrtf(fmaxf(g_abs, 1.0e-6f));
            const float g_sign = (g_sc > 0.0f) ? 1.0f : ((g_sc < 0.0f) ? -1.0f : 0.0f);
            const float g_sig = sigmoid_f32(g_sqrt * g_sign);
            smem[0] = g_sig;
            // ss(g_sig * val) == g_sig^2 * ss(val)
            const float ss_gv = g_sig * g_sig * smem[24];
            smem[1] = ieee_rsqrt_rn(ss_gv / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();
    const float g_sig = smem[0];
    const float inv_gv = smem[1];

    for (int d = static_cast<int>(threadIdx.x); d < H; d += 256) {
        const float gv = g_sig * val_row[d];
        gv_out[stream_off + static_cast<size_t>(d)] = gv;
        float wc = load_bf16(norm_conv, w_off + static_cast<size_t>(d));
        if (delta_one) wc += 1.0f;
        gvn_out[stream_off + static_cast<size_t>(d)] = gv * inv_gv * wc;
    }
    pdl_trigger();
}

// Dilated causal depthwise Conv1D (k_size=4, dilation=3, hist_len=9) + SiLU + residual add:
//   R[t, ch] += gv[t, ch] + silu(sum_{k=0..3} w[ch, k] * tap(t - (3 - k) * 3))
// Updates rolling `conv_hist [9, ch]` in-place cleanly across arbitrary M >= 1.
// Grid: ((CH + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void hint_ple_dilated_conv_add_f32_kernel(
    float* __restrict__ R,                // [M, CH]
    const float* __restrict__ gv,         // [M, CH]
    const float* __restrict__ gvn,        // [M, CH]
    const uint16_t* __restrict__ conv_w,  // [CH, 4] bf16
    float* __restrict__ conv_hist,        // [9, CH]
    int M,
    int CH
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (ch >= CH) return;

    const float w0 = load_bf16(conv_w, static_cast<size_t>(ch) * 4u + 0u);
    const float w1 = load_bf16(conv_w, static_cast<size_t>(ch) * 4u + 1u);
    const float w2 = load_bf16(conv_w, static_cast<size_t>(ch) * 4u + 2u);
    const float w3 = load_bf16(conv_w, static_cast<size_t>(ch) * 4u + 3u);

    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        h[i] = conv_hist[static_cast<size_t>(i) * static_cast<size_t>(CH) + static_cast<size_t>(ch)];
    }

    for (int t = 0; t < M; ++t) {
        const size_t off = static_cast<size_t>(t) * static_cast<size_t>(CH) + static_cast<size_t>(ch);
        const float x_cur = gvn[off];
        // Taps: h[0] = t-9, h[3] = t-6, h[6] = t-3, x_cur = t
        float acc = w0 * h[0];
        acc = fmaf(w1, h[3], acc);
        acc = fmaf(w2, h[6], acc);
        acc = fmaf(w3, x_cur, acc);
        R[off] += gv[off] + silu_f32(acc);

        // Shift rolling 9-slot history
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = x_cur;
    }

    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        conv_hist[static_cast<size_t>(i) * static_cast<size_t>(CH) + static_cast<size_t>(ch)] = h[i];
    }
}

// ============================================================================
// 4. Small BF16 Dense Linear (`in_proj_a/b`, `mlp.gate`, `shared_expert_gate`)
// ============================================================================
// Computes Y [M, N] = X [M, K] @ W [N, K]^T where X is FP32 and W is BF16.
// Grid: ((N + 3) / 4, M, 1), Block: (128, 1, 1) (4 warps/CTA, 1 warp per output element).
extern "C" __global__ void hint_bf16_linear_f32_kernel(
    const float* __restrict__ X,     // [M, K]
    const uint16_t* __restrict__ W,  // [N, K] bf16
    float* __restrict__ Y,           // [M, N]
    int M,
    int N,
    int K
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n = static_cast<int>(blockIdx.x) * 4 + warp;
    const int m = static_cast<int>(blockIdx.y);
    if (n >= N || m >= M) return;

    pdl_wait();
    const float* x_row = X + static_cast<size_t>(m) * static_cast<size_t>(K);
    const uint16_t* w_row = W + static_cast<size_t>(n) * static_cast<size_t>(K);

    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(x_row[k], load_bf16(w_row, static_cast<size_t>(k)), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
    }
    pdl_trigger();
}

// Fused BF16 Router (`[N_r, K]`) + Shared Gate Input (`[1, K]`) in a single launch (eliminates 40 serial 1-CTA launches!).
// Grid: ((N_r + 3) / 4 + 1, M, 1), Block: (128, 1, 1).
extern "C" __global__ void hint_bf16_router_sg_f32_kernel(
    const float* __restrict__ X,        // [M, K]
    const uint16_t* __restrict__ W_r,   // [N_r, K] bf16
    const uint16_t* __restrict__ W_sg,  // [1, K] bf16
    float* __restrict__ Y_r,            // [M, N_r]
    float* __restrict__ Y_sg,           // [M]
    int M,
    int N_r,
    int K
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int m = static_cast<int>(blockIdx.y);
    const int r_blocks = (N_r + 3) >> 2;
    const int bx = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    pdl_wait();
    const float* x_row = X + static_cast<size_t>(m) * static_cast<size_t>(K);
    if (bx < r_blocks) {
        const int n = bx * 4 + warp;
        if (n < N_r) {
            const uint16_t* w_row = W_r + static_cast<size_t>(n) * static_cast<size_t>(K);
            float acc = 0.0f;
            if ((K & 7) == 0) {
                for (int k = lane * 8; k < K; k += 256) {
                    const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
                    const float4 xa = *reinterpret_cast<const float4*>(x_row + k);
                    const float4 xb = *reinterpret_cast<const float4*>(x_row + k + 4);
                    acc = fmaf(xa.x, bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)), acc);
                    acc = fmaf(xa.y, bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16)), acc);
                    acc = fmaf(xa.z, bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)), acc);
                    acc = fmaf(xa.w, bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16)), acc);
                    acc = fmaf(xb.x, bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)), acc);
                    acc = fmaf(xb.y, bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16)), acc);
                    acc = fmaf(xb.z, bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)), acc);
                    acc = fmaf(xb.w, bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16)), acc);
                }
            } else {
                for (int k = lane; k < K; k += 32) {
                    acc = fmaf(x_row[k], load_bf16(w_row, static_cast<size_t>(k)), acc);
                }
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                Y_r[static_cast<size_t>(m) * static_cast<size_t>(N_r) + static_cast<size_t>(n)] = acc;
            }
            pdl_trigger();
        }
    } else if (bx == r_blocks && warp == 0) {
        float acc = 0.0f;
        if ((K & 7) == 0) {
            for (int k = lane * 8; k < K; k += 256) {
                const uint4 wv = *reinterpret_cast<const uint4*>(W_sg + k);
                const float4 xa = *reinterpret_cast<const float4*>(x_row + k);
                const float4 xb = *reinterpret_cast<const float4*>(x_row + k + 4);
                acc = fmaf(xa.x, bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)), acc);
                acc = fmaf(xa.y, bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16)), acc);
                acc = fmaf(xa.z, bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)), acc);
                acc = fmaf(xa.w, bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16)), acc);
                acc = fmaf(xb.x, bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)), acc);
                acc = fmaf(xb.y, bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16)), acc);
                acc = fmaf(xb.z, bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)), acc);
                acc = fmaf(xb.w, bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16)), acc);
            }
        } else {
            for (int k = lane; k < K; k += 32) {
                acc = fmaf(x_row[k], load_bf16(W_sg, static_cast<size_t>(k)), acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            Y_sg[m] = acc;
        }
        pdl_trigger();
    }
}

// ============================================================================
// 5. GDN (Gated Delta Net) Kernels
// ============================================================================

// Causal depthwise Conv1D (k=4, hist_len=3) + SiLU in-place over qkv [M, C=8192].
// Updates rolling `conv_hist [3, C]` cleanly across arbitrary M >= 1.
// Grid: ((C + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void hint_gdn_conv1d_silu_f32_kernel(
    float* __restrict__ qkv,              // [M, C] (in/out)
    const uint16_t* __restrict__ conv_w,  // [C, 4] bf16
    float* __restrict__ conv_hist,        // [3, C]
    int M,
    int C
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (ch >= C) return;

    const float w0 = load_bf16(conv_w, static_cast<size_t>(ch) * 4u + 0u);
    const float w1 = load_bf16(conv_w, static_cast<size_t>(ch) * 4u + 1u);
    const float w2 = load_bf16(conv_w, static_cast<size_t>(ch) * 4u + 2u);
    const float w3 = load_bf16(conv_w, static_cast<size_t>(ch) * 4u + 3u);

    float h0 = conv_hist[0u * static_cast<size_t>(C) + static_cast<size_t>(ch)];
    float h1 = conv_hist[1u * static_cast<size_t>(C) + static_cast<size_t>(ch)];
    float h2 = conv_hist[2u * static_cast<size_t>(C) + static_cast<size_t>(ch)];

    for (int t = 0; t < M; ++t) {
        const size_t off = static_cast<size_t>(t) * static_cast<size_t>(C) + static_cast<size_t>(ch);
        const float x = qkv[off];
        float acc = w0 * h0;
        acc = fmaf(w1, h1, acc);
        acc = fmaf(w2, h2, acc);
        acc = fmaf(w3, x, acc);
        qkv[off] = silu_f32(acc);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    conv_hist[0u * static_cast<size_t>(C) + static_cast<size_t>(ch)] = h0;
    conv_hist[1u * static_cast<size_t>(C) + static_cast<size_t>(ch)] = h1;
    conv_hist[2u * static_cast<size_t>(C) + static_cast<size_t>(ch)] = h2;
}

// GDN Q/K RMS-normalization & scaling matching `gdn_prep.qkh.hpp`:
//   Q heads `0..HK-1` (offset 0):      `inv = rsqrt(sumsq / DK + eps)`, `out = x * inv * (1 / DK)`
//   K heads `0..HK-1` (offset HK*DK):  `inv = rsqrt(sumsq / DK + eps)`, `out = x * inv * (1 / sqrt(DK))`
// Grid: (2 * HK, M, 1), Block: (32, 1, 1) (1 warp per 128-dim head, 4 elems/lane).
extern "C" __global__ void hint_gdn_qk_norm_f32_kernel(
    float* __restrict__ qkv,  // [M, 8192]
    int M,
    int C,
    int HK,
    int DK,
    float eps
) {
    const int head = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (head >= 2 * HK || m >= M) return;

    float* row = qkv + static_cast<size_t>(m) * static_cast<size_t>(C) + static_cast<size_t>(head) * static_cast<size_t>(DK);
    float v[4];
    float ss = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int idx = lane + r * 32;
        v[r] = row[idx];
        ss = fmaf(v[r], v[r], ss);
    }
    ss = warp_reduce_sum(ss);
    const float inv = ieee_rsqrt_rn(ss / static_cast<float>(DK) + eps);
    const float scale = (head < HK) ? (1.0f / static_cast<float>(DK)) : ieee_rsqrt_rn(static_cast<float>(DK));
    const float mul = inv * scale;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        row[lane + r * 32] = v[r] * mul;
    }
}

// Exact FP32 GDN delta-rule recurrence + plain-weight RMSNorm * SiLU(z).
// Register-resident state `S[hv, 128, 128]` loaded ONCE per chunk and written ONCE!
// Uses GQA mapping `hk = hv / (HV / HK)` (Qwen4 SafeTensors `repeat_interleave` = `hv >> 1`).
// Grid: (HV=32, 1, 1), Block: (512, 1, 1) -> 128 columns j = tid & 127, 4 slices s = tid >> 7 (32 rows/thread).
extern "C" __global__ void hint_gdn_recurrence_norm_gate_f32_kernel(
    const float* __restrict__ qkv,        // [M, 8192] (Q: 0..2048, K: 2048..4096, V: 4096..8192)
    const float* __restrict__ z_in,       // [M, 4096]
    const float* __restrict__ a_in,       // [M, 32]
    const float* __restrict__ b_in,       // [M, 32]
    const float* __restrict__ a_log,      // [32] f32
    const uint16_t* __restrict__ dt_bias, // [32] bf16
    const uint16_t* __restrict__ norm_w,  // [128] bf16 (delta_one = false!)
    float* __restrict__ state,            // [32, 128, 128] f32 (S[hv, i, j])
    float* __restrict__ y_out,            // [M, 4096]
    int M,
    int C,
    int HK,
    int HV,
    float eps
) {
    const int hv = static_cast<int>(blockIdx.x);
    if (hv >= HV) return;
    const int hk = hv / (HV / HK);

    const int tid = static_cast<int>(threadIdx.x);
    const int j = tid & 127;     // dv column [0..127]
    const int sl = tid >> 7;     // dk slice [0..3], owns rows i = sl*32 .. sl*32+31
    const int i0 = sl * 32;

    float* S_head = state + static_cast<size_t>(hv) * 16384u;
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = S_head[static_cast<size_t>(i0 + r) * 128u + static_cast<size_t>(j)];
    }

    const float exp_alog = expf(a_log[hv]);
    const float dtb = load_bf16(dt_bias, static_cast<size_t>(hv));
    const float nw_j = load_bf16(norm_w, static_cast<size_t>(j));

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4][128];
    __shared__ float s_y[128];
    __shared__ float s_inv_rms;

    for (int t = 0; t < M; ++t) {
        const float* qkv_t = qkv + static_cast<size_t>(t) * static_cast<size_t>(C);
        if (tid < 128) {
            s_q[tid] = qkv_t[static_cast<size_t>(hk) * 128u + static_cast<size_t>(tid)];
            s_k[tid] = qkv_t[static_cast<size_t>(HK + hk) * 128u + static_cast<size_t>(tid)];
        }
        __syncthreads();

        const float a_val = a_in[static_cast<size_t>(t) * static_cast<size_t>(HV) + static_cast<size_t>(hv)];
        const float b_val = b_in[static_cast<size_t>(t) * static_cast<size_t>(HV) + static_cast<size_t>(hv)];
        const float g = -(exp_alog * softplus_f32(a_val + dtb));
        const float decay = expf(g);
        const float beta = sigmoid_f32(b_val);

        float pred_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] *= decay;
            pred_part = fmaf(s_reg[r], s_k[i0 + r], pred_part);
        }
        s_red[sl][j] = pred_part;
        __syncthreads();

        const float pred = (s_red[0][j] + s_red[1][j]) + (s_red[2][j] + s_red[3][j]);
        // Barrier so all 4 warps finish reading `s_red[0..3][j]` before overwriting with `y_part` (#358 B2).
        __syncthreads();
        const float v_j = qkv_t[static_cast<size_t>(2 * HK + hv) * 128u + static_cast<size_t>(j)];
        const float delta = beta * (v_j - pred);

        float y_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] = fmaf(s_k[i0 + r], delta, s_reg[r]);
            y_part = fmaf(s_reg[r], s_q[i0 + r], y_part);
        }
        s_red[sl][j] = y_part;
        __syncthreads();

        if (sl == 0) {
            const float yj = (s_red[0][j] + s_red[1][j]) + (s_red[2][j] + s_red[3][j]);
            s_y[j] = yj;
        }
        __syncthreads();

        // Plain-weight RMSNorm across 128 channels of s_y + multiply by sigmoid(z)
        if (tid < 32) {
            float ss = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float yv = s_y[tid + r * 32];
                ss = fmaf(yv, yv, ss);
            }
            ss = warp_reduce_sum(ss);
            if (tid == 0) {
                s_inv_rms = ieee_rsqrt_rn(ss / 128.0f + eps);
            }
        }
        __syncthreads();

        if (sl == 0) {
            const size_t z_off = static_cast<size_t>(t) * static_cast<size_t>(HV * 128) + static_cast<size_t>(hv) * 128u + static_cast<size_t>(j);
            const float y_norm = s_y[j] * s_inv_rms * nw_j;
            y_out[z_off] = y_norm * sigmoid_f32(z_in[z_off]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        S_head[static_cast<size_t>(i0 + r) * 128u + static_cast<size_t>(j)] = s_reg[r];
    }
}

// ============================================================================
// 6. Full-Attention + QSA (INT8 KV, NeoX Partial RoPE 64-dim)
// ============================================================================

__device__ __forceinline__ void apply_neox_rope_64_pair(
    float& x0,
    float& x1,
    int pair_idx,
    float pos,
    float log2_theta
) {
    const float inv_freq = exp2f(-(static_cast<float>(pair_idx) / 32.0f) * log2_theta);
    const float th = pos * inv_freq;
    float sn, cs;
    sincosf(th, &sn, &cs);
    const float r0 = x0 * cs - x1 * sn;
    const float r1 = x0 * sn + x1 * cs;
    x0 = r0;
    x1 = r1;
}

// Q split + Q RMSNorm + NeoX partial RoPE (64 dims) + copy gate.
// `q_proj [M, 16, 512]` has per-head `[q(256), gate(256)]`.
// Grid: (16, M, 1), Block: (32, 1, 1) (1 warp/head, 8 elems/lane: lane + r*32).
extern "C" __global__ void hint_qsa_prep_q_f32_kernel(
    const float* __restrict__ q_proj,     // [M, 8192]
    const uint16_t* __restrict__ q_norm,  // [256] bf16
    float* __restrict__ q_rot,            // [M, 16, 256]
    float* __restrict__ q_gate,           // [M, 16, 256]
    int M,
    int kv_pos,
    float eps,
    float log2_theta,
    int delta_one
) {
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (h >= 16 || m >= M) return;

    const float* src_q = q_proj + static_cast<size_t>(m) * 8192u + static_cast<size_t>(h) * 512u;
    const float* src_g = src_q + 256u;
    float* dst_q = q_rot + (static_cast<size_t>(m) * 16u + static_cast<size_t>(h)) * 256u;
    float* dst_g = q_gate + (static_cast<size_t>(m) * 16u + static_cast<size_t>(h)) * 256u;

    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int idx = lane + r * 32;
        v[r] = src_q[idx];
        ss = fmaf(v[r], v[r], ss);
        dst_g[idx] = src_g[idx];
    }
    ss = warp_reduce_sum(ss);
    const float inv = ieee_rsqrt_rn(ss / 256.0f + eps);

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int idx = lane + r * 32;
        float w = load_bf16(q_norm, static_cast<size_t>(idx));
        if (delta_one) w += 1.0f;
        v[r] = v[r] * inv * w;
    }

    // NeoX partial RoPE on dims [0..63]: pair (lane, lane + 32) = (v[0], v[1])
    apply_neox_rope_64_pair(v[0], v[1], lane, static_cast<float>(kv_pos + m), log2_theta);

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        dst_q[lane + r * 32] = v[r];
    }
}

// K RMSNorm + NeoX partial RoPE (64 dims) + symmetric INT8 quantization into KV cache,
// AND V symmetric INT8 quantization into KV cache.
// Grid: (2, M, 1), Block: (32, 1, 1) (1 warp per KV head).
extern "C" __global__ void hint_qsa_prep_kv_int8_kernel(
    const float* __restrict__ k_proj,     // [M, 512]
    const float* __restrict__ v_proj,     // [M, 512]
    const uint16_t* __restrict__ k_norm,  // [256] bf16
    int8_t* __restrict__ kv_k_q,          // [2, max_ctx, 256]
    float* __restrict__ kv_k_s,           // [2, max_ctx]
    int8_t* __restrict__ kv_v_q,          // [2, max_ctx, 256]
    float* __restrict__ kv_v_s,           // [2, max_ctx]
    int M,
    int kv_pos,
    int max_ctx,
    float eps,
    float log2_theta,
    int delta_one
) {
    const int kvh = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (kvh >= 2 || m >= M) return;

    const int pos = kv_pos + m;
    const float* src_k = k_proj + static_cast<size_t>(m) * 512u + static_cast<size_t>(kvh) * 256u;
    const float* src_v = v_proj + static_cast<size_t>(m) * 512u + static_cast<size_t>(kvh) * 256u;

    // 1. K: RMSNorm + NeoX RoPE 64 + INT8 quant
    float kv[8];
    float ss = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        kv[r] = src_k[lane + r * 32];
        ss = fmaf(kv[r], kv[r], ss);
    }
    ss = warp_reduce_sum(ss);
    const float inv = ieee_rsqrt_rn(ss / 256.0f + eps);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int idx = lane + r * 32;
        float w = load_bf16(k_norm, static_cast<size_t>(idx));
        if (delta_one) w += 1.0f;
        kv[r] = kv[r] * inv * w;
    }
    apply_neox_rope_64_pair(kv[0], kv[1], lane, static_cast<float>(pos), log2_theta);

    float k_amax = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) k_amax = fmaxf(k_amax, fabsf(kv[r]));
    k_amax = warp_reduce_max(k_amax);
    const float floor_s = uint_bits_to_f32(kScaleFloorBits);
    const float ks = fmaxf(ieee_div_rn(k_amax, 127.0f), floor_s);
    const float k_inv = ieee_div_rn(1.0f, ks);

    const size_t cache_row = static_cast<size_t>(kvh) * static_cast<size_t>(max_ctx) + static_cast<size_t>(pos);
    int8_t* dst_kq = kv_k_q + cache_row * 256u;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int32_t q = __float2int_rn(ieee_mul_rn(kv[r], k_inv));
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        dst_kq[lane + r * 32] = static_cast<int8_t>(q);
    }
    if (lane == 0) kv_k_s[cache_row] = ks;

    // 2. V: INT8 quant
    float vv[8];
    float v_amax = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        vv[r] = src_v[lane + r * 32];
        v_amax = fmaxf(v_amax, fabsf(vv[r]));
    }
    v_amax = warp_reduce_max(v_amax);
    const float vs = fmaxf(ieee_div_rn(v_amax, 127.0f), floor_s);
    const float v_inv = ieee_div_rn(1.0f, vs);

    int8_t* dst_vq = kv_v_q + cache_row * 256u;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int32_t q = __float2int_rn(ieee_mul_rn(vv[r], v_inv));
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        dst_vq[lane + r * 32] = static_cast<int8_t>(q);
    }
    if (lane == 0) kv_v_s[cache_row] = vs;
}

// QSA Indexer Q prep: `idx_qk [M, 640]` (first 512 = 4x128 Q, last 128 = raw K).
// Normalizes + NeoX RoPE (64 dims) the 4 indexer Q heads -> `idx_q_rot [M, 4, 128]`.
// Grid: (4, M, 1), Block: (32, 1, 1) (1 warp per indexer Q head, 4 elems/lane).
extern "C" __global__ void hint_qsa_prep_idx_q_f32_kernel(
    const float* __restrict__ idx_qk,         // [M, 640]
    const uint16_t* __restrict__ idx_q_norm,  // [128] bf16
    float* __restrict__ idx_q_rot,            // [M, 4, 128]
    int M,
    int kv_pos,
    float eps,
    float log2_theta,
    int delta_one
) {
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (h >= 4 || m >= M) return;

    const float* src = idx_qk + static_cast<size_t>(m) * 640u + static_cast<size_t>(h) * 128u;
    float* dst = idx_q_rot + (static_cast<size_t>(m) * 4u + static_cast<size_t>(h)) * 128u;

    float v[4];
    float ss = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        v[r] = src[lane + r * 32];
        ss = fmaf(v[r], v[r], ss);
    }
    ss = warp_reduce_sum(ss);
    const float inv = ieee_rsqrt_rn(ss / 128.0f + eps);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int idx = lane + r * 32;
        float w = load_bf16(idx_q_norm, static_cast<size_t>(idx));
        if (delta_one) w += 1.0f;
        v[r] = v[r] * inv * w;
    }
    apply_neox_rope_64_pair(v[0], v[1], lane, static_cast<float>(kv_pos + m), log2_theta);
    #pragma unroll
    for (int r = 0; r < 4; ++r) dst[lane + r * 32] = v[r];
}

// QSA Indexer K 4-token block pooling + RMSNorm + NeoX RoPE (64 dims at pos = b * 4) + tail update.
// Reads `idx_k_tail [0..tail_len-1]` + `idx_qk[0..M-1, 512..639]`.
// Grid: (max(n_new, 1), 1, 1), Block: (32, 1, 1) (1 warp per new block; block 0 also updates tail).
extern "C" __global__ void hint_qsa_pool_k_f32_kernel(
    const float* __restrict__ idx_qk,         // [M, 640]
    const uint16_t* __restrict__ idx_k_norm,  // [128] bf16
    float* __restrict__ idx_k_tail,           // [4, 128] (read old tail, write new tail)
    float* __restrict__ idx_k_pool,           // [max_blocks, 128]
    int M,
    int tail_len,
    int nb_cached,
    int n_new,
    float eps,
    float log2_theta,
    int delta_one
) {
    const int bi = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);

    if (bi < n_new) {
        const int c0 = bi * 4;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j < 4; ++j) {
            const int ci = c0 + j;
            const float* src = (ci < tail_len)
                ? (idx_k_tail + static_cast<size_t>(ci) * 128u)
                : (idx_qk + static_cast<size_t>(ci - tail_len) * 640u + 512u);
            #pragma unroll
            for (int r = 0; r < 4; ++r) v[r] += src[lane + r * 32];
        }
        float ss = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            v[r] *= 0.25f;
            ss = fmaf(v[r], v[r], ss);
        }
        ss = warp_reduce_sum(ss);
        const float inv = ieee_rsqrt_rn(ss / 128.0f + eps);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = lane + r * 32;
            float w = load_bf16(idx_k_norm, static_cast<size_t>(idx));
            if (delta_one) w += 1.0f;
            v[r] = v[r] * inv * w;
        }
        const int blk_id = nb_cached + bi;
        apply_neox_rope_64_pair(v[0], v[1], lane, static_cast<float>(blk_id * 4), log2_theta);
        float* dst = idx_k_pool + static_cast<size_t>(blk_id) * 128u;
        #pragma unroll
        for (int r = 0; r < 4; ++r) dst[lane + r * 32] = v[r];
    }
}

// Separate tiny tail-update kernel (run AFTER `hint_qsa_pool_k_f32_kernel` so tail reads never race tail writes).
// Grid: (1, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void hint_qsa_update_tail_f32_kernel(
    const float* __restrict__ idx_qk,  // [M, 640]
    float* __restrict__ idx_k_tail,    // [4, 128]
    int M,
    int tail_len,
    int n_new
) {
    const int d = static_cast<int>(threadIdx.x);
    if (d >= 128) return;
    const int cat_len = tail_len + M;
    const int rem_start = n_new * 4;
    const int rem = cat_len - rem_start;
    float tmp[4];
    for (int j = 0; j < rem; ++j) {
        const int ci = rem_start + j;
        tmp[j] = (ci < tail_len)
            ? idx_k_tail[static_cast<size_t>(ci) * 128u + static_cast<size_t>(d)]
            : idx_qk[static_cast<size_t>(ci - tail_len) * 640u + 512u + static_cast<size_t>(d)];
    }
    for (int j = 0; j < rem; ++j) {
        idx_k_tail[static_cast<size_t>(j) * 128u + static_cast<size_t>(d)] = tmp[j];
    }
}

// QSA Indexer block scoring (`score[m, b] = sum_{h=0..3} max(dot(idx_q[m, h], idx_k_pool[b]), 0) / sqrt(128)`).
// Grid: ((nb_total + 3) / 4, M, 1), Block: (128, 1, 1) (4 warps/CTA, 1 warp per block).
extern "C" __global__ void hint_qsa_block_scores_f32_kernel(
    const float* __restrict__ idx_q_rot,   // [M, 4, 128]
    const float* __restrict__ idx_k_pool,  // [nb_total, 128]
    float* __restrict__ scores,            // [M, nb_total]
    int M,
    int kv_pos,
    int nb_total
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int b = static_cast<int>(blockIdx.x) * 4 + warp;
    const int m = static_cast<int>(blockIdx.y);
    if (b >= nb_total || m >= M) return;

    const int complete = (kv_pos + m + 1) >> 2;
    if (b >= complete) {
        if (lane == 0) scores[static_cast<size_t>(m) * static_cast<size_t>(nb_total) + static_cast<size_t>(b)] = -1.0f;
        return;
    }

    const float* k_row = idx_k_pool + static_cast<size_t>(b) * 128u;
    float k0 = k_row[lane];
    float k1 = k_row[lane + 32];
    float k2 = k_row[lane + 64];
    float k3 = k_row[lane + 96];

    float total = 0.0f;
    const float* q_base = idx_q_rot + static_cast<size_t>(m) * 512u;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* q_row = q_base + static_cast<size_t>(h) * 128u;
        float d = q_row[lane] * k0 + q_row[lane + 32] * k1 + q_row[lane + 64] * k2 + q_row[lane + 96] * k3;
        d = warp_reduce_sum(d);
        if (lane == 0) total += (isnan(d) ? d : (d > 0.0f ? d : 0.0f));
    }
    if (lane == 0) {
        scores[static_cast<size_t>(m) * static_cast<size_t>(nb_total) + static_cast<size_t>(b)] = total * 0.08838834764831845f; // 1/sqrt(128)
    }
}

// QSA Exact Top-512 Block Selection per query row (parallel radix histogram on IEEE sortable float bits!).
// Guarantees exact top-K = 512 with lower-block-index tie-breaking, works for ANY nb_total up to 262,144 (1M ctx)!
// Grid: (M, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_qsa_topk512_kernel(
    const float* __restrict__ scores,  // [M, nb_total]
    int32_t* __restrict__ top_blocks,  // [M, 512]
    int M,
    int kv_pos,
    int nb_total,
    int topk
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int complete = (kv_pos + m + 1) >> 2;
    const float* s_row = scores + static_cast<size_t>(m) * static_cast<size_t>(nb_total);
    int32_t* out_row = top_blocks + static_cast<size_t>(m) * static_cast<size_t>(topk);

    if (complete <= topk) {
        for (int i = tid; i < complete; i += 256) out_row[i] = i;
        return;
    }

    // 4-pass 8-bit MSB radix threshold finding on non-negative IEEE-754 float bits (higher uint32 == higher score).
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_gt_count;

    if (tid == 0) {
        s_prefix = 0u;
    }
    __syncthreads();

    int remaining = topk;
    uint32_t prefix = 0u;
    uint32_t mask = 0u;

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();

        for (int b = tid; b < complete; b += 256) {
            float sc = s_row[b];
            uint32_t key = (sc > 0.0f) ? __float_as_uint(sc) : 0u;
            if ((key & mask) == prefix) {
                uint32_t bucket = (key >> shift) & 0xFFu;
                atomicAdd(&hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            int chosen = 0;
            for (int bk = 255; bk >= 0; --bk) {
                int c = static_cast<int>(hist[bk]);
                if (acc + c >= remaining) {
                    chosen = bk;
                    remaining -= acc;
                    break;
                }
                acc += c;
            }
            s_prefix = prefix | (static_cast<uint32_t>(chosen) << shift);
            s_gt_count = remaining;
        }
        __syncthreads();
        prefix = s_prefix;
        remaining = s_gt_count;
        mask |= (0xFFu << shift);
    }

    const uint32_t thresh = prefix;
    // Exact deterministic ascending block-index emission (zero atomicAdd race order, #358 B3).
    // First count strictly-greater blocks to get the exact `eq_budget = topk - gt_total`,
    // then scan tiles of 256 blocks in ascending order with warp-ballot prefix sums so
    // `out_row[0] < out_row[1] < ... < out_row[topk - 1]` identically on every run.
    __shared__ int32_t s_warp_eq[8];
    __shared__ int32_t s_warp_sel[8];
    __shared__ int32_t s_eq_seen;
    __shared__ int32_t s_out_seen;

    int local_gt = 0;
    for (int b = tid; b < complete; b += 256) {
        float sc = s_row[b];
        uint32_t key = (sc > 0.0f) ? __float_as_uint(sc) : 0u;
        if (key > thresh) local_gt += 1;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    local_gt = warp_reduce_sum_i32(local_gt);
    if (lane == 0) s_warp_eq[warp] = local_gt;
    __syncthreads();
    if (tid == 0) {
        int gt_total = 0;
        for (int w = 0; w < 8; ++w) gt_total += s_warp_eq[w];
        s_gt_count = (topk > gt_total) ? (topk - gt_total) : 0; // eq_budget
        s_eq_seen = 0;
        s_out_seen = 0;
    }
    __syncthreads();
    const int eq_budget = s_gt_count;
    const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

    for (int b0 = 0; b0 < complete; b0 += 256) {
        const int b = b0 + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (b < complete) {
            float sc = s_row[b];
            uint32_t key = (sc > 0.0f) ? __float_as_uint(sc) : 0u;
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }
        const uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const int eq_warp_rank = __popc(eq_ballot & lane_mask);
        if (lane == 0) s_warp_eq[warp] = __popc(eq_ballot);
        __syncthreads();

        int eq_warp_off = 0;
        for (int w = 0; w < warp; ++w) eq_warp_off += s_warp_eq[w];
        const int eq_rank = s_eq_seen + eq_warp_off + eq_warp_rank;
        const bool selected = is_gt || (is_eq && (eq_rank < eq_budget));

        const uint32_t sel_ballot = __ballot_sync(0xFFFFFFFFu, selected);
        const int sel_warp_rank = __popc(sel_ballot & lane_mask);
        if (lane == 0) s_warp_sel[warp] = __popc(sel_ballot);
        __syncthreads();

        if (selected) {
            int sel_warp_off = 0;
            for (int w = 0; w < warp; ++w) sel_warp_off += s_warp_sel[w];
            const int dst = s_out_seen + sel_warp_off + sel_warp_rank;
            if (dst < topk) out_row[dst] = b;
        }
        __syncthreads();
        if (tid == 0) {
            int eq_tile = 0;
            int sel_tile = 0;
            for (int w = 0; w < 8; ++w) {
                eq_tile += s_warp_eq[w];
                sel_tile += s_warp_sel[w];
            }
            s_eq_seen += eq_tile;
            s_out_seen += sel_tile;
        }
        __syncthreads();
    }
}

// Unified Causal INT8-KV FlashAttention + Sigmoid Output Gate!
// Handles BOTH dense (`complete <= 512`) and sparse (`complete > 512`, using `top_blocks[m, 0..511]` + tail `[complete*4 .. kv_pos+m]`).
// Grid: (16, M, 1), Block: (128, 1, 1) (4 warps per Q head; 4 warps cooperate over KV tokens and merge via online softmax!).
extern "C" __global__ void hint_qsa_attn_gate_int8_kernel(
    const float* __restrict__ q_rot,        // [M, 16, 256]
    const float* __restrict__ q_gate,       // [M, 16, 256]
    const int8_t* __restrict__ kv_k_q,      // [2, max_ctx, 256]
    const float* __restrict__ kv_k_s,       // [2, max_ctx]
    const int8_t* __restrict__ kv_v_q,      // [2, max_ctx, 256]
    const float* __restrict__ kv_v_s,       // [2, max_ctx]
    const int32_t* __restrict__ top_blocks, // [M, 512] or nullptr
    float* __restrict__ out,                // [M, 16, 256]
    int M,
    int kv_pos,
    int max_ctx,
    int topk_blocks
) {
    const int qh = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (qh >= 16 || m >= M) return;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int kvh = qh >> 3;  // 16 Q heads -> 2 KV heads (group size 8)
    const int q_pos = kv_pos + m;
    const int n_visible = q_pos + 1;
    const int complete = n_visible >> 2;
    const bool is_sparse = (top_blocks != nullptr) && (complete > topk_blocks);
    const int tail_start = complete << 2;
    const int n_tail = n_visible - tail_start;
    const int n_keys = is_sparse ? (topk_blocks * 4 + n_tail) : n_visible;

    const float* q_ptr = q_rot + (static_cast<size_t>(m) * 16u + static_cast<size_t>(qh)) * 256u;
    float q_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        q_reg[r] = q_ptr[lane + r * 32] * 0.0625f;  // pre-scaled by 1/sqrt(256)
    }

    const int8_t* kq_base = kv_k_q + static_cast<size_t>(kvh) * static_cast<size_t>(max_ctx) * 256u;
    const float* ks_base = kv_k_s + static_cast<size_t>(kvh) * static_cast<size_t>(max_ctx);
    const int8_t* vq_base = kv_v_q + static_cast<size_t>(kvh) * static_cast<size_t>(max_ctx) * 256u;
    const float* vs_base = kv_v_s + static_cast<size_t>(kvh) * static_cast<size_t>(max_ctx);
    const int32_t* tb_row = is_sparse ? (top_blocks + static_cast<size_t>(m) * static_cast<size_t>(topk_blocks)) : nullptr;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int ki = warp; ki < n_keys; ki += 4) {
        int tok_pos;
        if (!is_sparse) {
            tok_pos = ki;
        } else if (ki < topk_blocks * 4) {
            tok_pos = (tb_row[ki >> 2] << 2) + (ki & 3);
        } else {
            tok_pos = tail_start + (ki - topk_blocks * 4);
        }

        const int8_t* k_row = kq_base + static_cast<size_t>(tok_pos) * 256u;
        const float ks = ks_base[tok_pos];
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            dot = fmaf(q_reg[r], static_cast<float>(k_row[lane + r * 32]), dot);
        }
        dot = warp_reduce_sum(dot) * ks;

        const float new_max = fmaxf(m_max, dot);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
        const float p = expf(dot - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;

        const int8_t* v_row = vq_base + static_cast<size_t>(tok_pos) * 256u;
        const float p_vs = p * vs_base[tok_pos];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc[r] = fmaf(static_cast<float>(v_row[lane + r * 32]), p_vs, acc[r] * alpha);
        }
    }

    // Merge 4 warps via SMEM
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];

    if (lane == 0) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_acc[warp][lane + r * 32] = acc[r];
    }
    __syncthreads();

    if (warp == 0) {
        const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - gm) : 0.0f;
        float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - gm) : 0.0f;
        float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - gm) : 0.0f;
        float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - gm) : 0.0f;
        const float gl = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

        const float* g_ptr = q_gate + (static_cast<size_t>(m) * 16u + static_cast<size_t>(qh)) * 256u;
        float* o_ptr = out + (static_cast<size_t>(m) * 16u + static_cast<size_t>(qh)) * 256u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + r * 32;
            const float val = (w0 * s_acc[0][d] + w1 * s_acc[1][d] + w2 * s_acc[2][d] + w3 * s_acc[3][d]) * inv_l;
            o_ptr[d] = val * sigmoid_f32(g_ptr[d]);
        }
    }
}

// ============================================================================
// 7. MoE Router, Tile Planner, Fused SwiGLU + H256 FWHT Quant, and Combine
// ============================================================================

// Exact strict-F32 softmax + top-8 + renorm router (tie-break: highest index wins, matching qwen4_math_ref).
// Warp-parallel (1 warp = 32 lanes x 8 experts = 256 experts in registers; 4 warps = 4 tokens per CTA).
// Grid: ((M + 3) / 4, 1, 1), Block: (32, 4, 1) (for E == 256, K_top <= 8; falls back cleanly for other E).
extern "C" __global__ void hint_moe_router_topk8_f32_kernel(
    const float* __restrict__ logits,  // [M, 256]
    int32_t* __restrict__ expert_ids,  // [M, 8]
    float* __restrict__ expert_wts,    // [M, 8]
    int32_t* __restrict__ x_row_ids,   // [M, 8]
    int M,
    int E,
    int K_top
) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int m = static_cast<int>(blockIdx.x) * 4 + warp;
    if (m >= M) return;

    pdl_wait();
    const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(E);
    const int e_base = lane * 8;
    float lg[8];
    if (E == 256) {
        const float4 a = *reinterpret_cast<const float4*>(row + e_base);
        const float4 b = *reinterpret_cast<const float4*>(row + e_base + 4);
        lg[0] = a.x; lg[1] = a.y; lg[2] = a.z; lg[3] = a.w;
        lg[4] = b.x; lg[5] = b.y; lg[6] = b.z; lg[7] = b.w;
    } else {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = e_base + r;
            lg[r] = (e < E) ? row[e] : -INFINITY;
        }
    }

    float mx = -INFINITY;
    #pragma unroll
    for (int r = 0; r < 8; ++r) mx = fmaxf(mx, lg[r]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));

    float pr[8];
    float sum_e = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float p = ((e_base + r) < E) ? expf(lg[r] - mx) : 0.0f;
        pr[r] = p;
        sum_e += p;
    }
    sum_e = warp_reduce_sum(sum_e);
    const float inv_sum = 1.0f / sum_e;
    #pragma unroll
    for (int r = 0; r < 8; ++r) pr[r] *= inv_sum;

    int32_t ids[8];
    float wts[8];
    float sel_sum = 0.0f;

    for (int k = 0; k < K_top; ++k) {
        float best_v = -INFINITY;
        int best_e = -1;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (lg[r] >= best_v) {
                best_v = lg[r];
                best_e = e_base + r;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe > best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        float win_p = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (e_base + r == best_e) {
                win_p = pr[r];
                lg[r] = -INFINITY;
            }
        }
        win_p = warp_reduce_sum(win_p);
        if (lane == 0) {
            ids[k] = best_e;
            wts[k] = win_p;
            sel_sum += win_p;
        }
    }

    if (lane == 0) {
        const float inv_sel = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
        const size_t base_off = static_cast<size_t>(m) * static_cast<size_t>(K_top);
        for (int k = 0; k < K_top; ++k) {
            expert_ids[base_off + k] = ids[k];
            expert_wts[base_off + k] = wts[k] * inv_sel;
            if (x_row_ids != nullptr) x_row_ids[base_off + k] = m;
        }
    }
    pdl_trigger();
}

// Wave 9 FUSED MoE TopK-8 + Unique-Expert Grouper (1 CTA, 256 threads = 8 warps, M <= 8, E == 256, K_top == 8).
// Eliminates ALL 40 verify + 5 MTP `moe_group_small` launches & global `expert_ids` round-trips (0-ULP bit-exact!).
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_moe_router_topk8_group_f32_kernel(
    const float* __restrict__ logits,  // [M, 256]
    float* __restrict__ expert_wts,    // [M, 8]
    int32_t* __restrict__ u_exp,       // [64]
    int32_t* __restrict__ u_off,       // [65]
    int32_t* __restrict__ u_pair,      // [64]
    int32_t* __restrict__ u_count,     // [1]
    int M
) {
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_w_used[8];
    __shared__ int32_t s_w_cnt[8];

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7 (1 warp per token m < M)
    const int lane = tid & 31;                     // 0..31

    pdl_wait();
    if (warp < M) {
        const float* row = logits + static_cast<size_t>(warp) * 256u;
        const int e_base = lane * 8;
        const float4 a = *reinterpret_cast<const float4*>(row + e_base);
        const float4 b = *reinterpret_cast<const float4*>(row + e_base + 4);
        float lg[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };

        float mx = -INFINITY;
        #pragma unroll
        for (int r = 0; r < 8; ++r) mx = fmaxf(mx, lg[r]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));

        float pr[8];
        float sum_e = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float p = expf(lg[r] - mx);
            pr[r] = p;
            sum_e += p;
        }
        sum_e = warp_reduce_sum(sum_e);
        const float inv_sum = 1.0f / sum_e;
        #pragma unroll
        for (int r = 0; r < 8; ++r) pr[r] *= inv_sum;

        int32_t ids[8];
        float wts[8];
        float sel_sum = 0.0f;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best_v = -INFINITY;
            int best_e = -1;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (lg[r] >= best_v) {
                    best_v = lg[r];
                    best_e = e_base + r;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                const int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                if (ov > best_v || (ov == best_v && oe > best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            float win_p = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (e_base + r == best_e) {
                    win_p = pr[r];
                    lg[r] = -INFINITY;
                }
            }
            win_p = __shfl_sync(0xFFFFFFFFu, win_p, best_e >> 3);
            if (lane == 0) {
                ids[k] = best_e;
                wts[k] = win_p;
                sel_sum += win_p;
            }
        }

        if (lane == 0) {
            const float inv_sel = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
            const int base_off = warp * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_ids[base_off + k] = ids[k];
                expert_wts[base_off + k] = wts[k] * inv_sel;
            }
        }
    }
    __syncthreads();

    // Unique-expert grouper directly out of SMEM `s_ids[0 .. M*8-1]` (identical to `hint_moe_group_small_kernel`)
    const int e = tid;
    const int n_p = (M * 8 < 64) ? (M * 8) : 64;
    int cnt = 0;
    for (int p = 0; p < n_p; ++p) {
        if (s_ids[p] == e) ++cnt;
    }
    const int used = (cnt > 0) ? 1 : 0;

    int u_scan = used;
    int c_scan = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int uu = __shfl_up_sync(0xFFFFFFFFu, u_scan, off);
        const int cc = __shfl_up_sync(0xFFFFFFFFu, c_scan, off);
        if (lane >= off) { u_scan += uu; c_scan += cc; }
    }
    if (lane == 31) {
        s_w_used[warp] = u_scan;
        s_w_cnt[warp]  = c_scan;
    }
    __syncthreads();

    int u_base = 0;
    int c_base = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) {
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
    pdl_trigger();
}

// Grouped MoE tile planner for `hint_moe_gemm_{tc,wmma}` (`BM = 64`).
// Sorts `M * K_top` pairs by `expert_id` and emits `tile_expert`, `tile_start`, `tile_count`,
// `sorted_x_rows`, `sorted_out_rows`, and `num_tiles_out[0]`.
// Grid: (1, 1, 1), Block: (256, 1, 1) (1 thread per expert, fast for M <= 2560 -> 20,480 pairs).
extern "C" __global__ void hint_moe_plan_tiles_kernel(
    const int32_t* __restrict__ expert_ids,  // [num_pairs]
    int32_t* __restrict__ sorted_x_rows,     // [num_pairs]
    int32_t* __restrict__ sorted_out_rows,   // [num_pairs]
    int32_t* __restrict__ tile_expert,       // [max_tiles]
    int32_t* __restrict__ tile_start,        // [max_tiles]
    int32_t* __restrict__ tile_count,        // [max_tiles]
    int32_t* __restrict__ num_tiles_out,     // [1]
    int M,
    int K_top,
    int E,
    int max_tiles
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int num_pairs = M * K_top;

    __shared__ int32_t counts[256];
    __shared__ int32_t offsets[256];
    __shared__ int32_t write_pos[256];
    __shared__ int32_t tile_offs[256];
    __shared__ int32_t s_total_tiles;

    counts[tid] = 0;
    __syncthreads();

    for (int p = tid; p < num_pairs; p += 256) {
        const int e = expert_ids[p];
        if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int t_off = 0;
        for (int e = 0; e < E; ++e) {
            const int c = counts[e];
            offsets[e] = off;
            write_pos[e] = off;
            tile_offs[e] = t_off;
            off += c;
            t_off += (c + 63) >> 6;
        }
        s_total_tiles = t_off;
        if (num_tiles_out != nullptr) num_tiles_out[0] = t_off;
    }
    __syncthreads();

    // Scatter pairs into expert-sorted order
    for (int p = tid; p < num_pairs; p += 256) {
        const int e = expert_ids[p];
        if (e >= 0 && e < E) {
            const int dst = atomicAdd(&write_pos[e], 1);
            sorted_x_rows[dst] = p / K_top;
            sorted_out_rows[dst] = p;
        }
    }
    __syncthreads();

    // Emit 64-row tiles per expert
    if (tid < E) {
        const int c = counts[tid];
        const int base = offsets[tid];
        const int tb = tile_offs[tid];
        const int nt = (c + 63) >> 6;
        for (int ti = 0; ti < nt; ++ti) {
            const int rem = c - ti * 64;
            tile_expert[tb + ti] = tid;
            tile_start[tb + ti] = base + ti * 64;
            tile_count[tb + ti] = (rem < 64) ? rem : 64;
        }
    }

    // Fill unused tail tiles with sentinel (-1, 0) for zero-drain fixed-grid dispatch
    const int tot = s_total_tiles;
    for (int t = tot + tid; t < max_tiles; t += 256) {
        tile_expert[t] = -1;
        tile_start[t] = 0;
        tile_count[t] = 0;
    }
}

// Fused SwiGLU (`silu(gate) * up`) + H256 signed FWHT + `I8-H256-B256F` quantization!
// Mode 0 (`up_in == nullptr`): `gate_in` is `[num_rows, 2*D]` with `gate = [0..D-1]`, `up = [D..2*D-1]`.
// Mode 1 (`up_in != nullptr`): `gate_in` is `[num_rows, D]` and `up_in` is `[num_rows, D]`.
// Grid: (D / 256, (num_rows + 3) / 4, 1), Block: (32, 4, 1).
extern "C" __global__ void hint_swiglu_fwht256_quant_f32_kernel(
    const float* __restrict__ gate_in,
    const float* __restrict__ up_in,  // nullptr for packed [gate | up]
    int8_t* __restrict__ x_q,         // [num_rows, D]
    float* __restrict__ x_s_bm,       // [D/256, num_rows] or nullptr
    float* __restrict__ x_s_rm,       // [num_rows, D/256] or nullptr
    int num_rows,
    int D
) {
    const int nb = D >> 8;
    const int blk = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const uint32_t lane = threadIdx.x;
    const int row = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + warp_id;
    if (blk >= nb || row >= num_rows) return;

    pdl_wait();
    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    const size_t k_base = static_cast<size_t>(blk_k0) + lane * 8u;
    const float* g_ptr = (up_in == nullptr)
        ? (gate_in + static_cast<size_t>(row) * static_cast<size_t>(2 * D) + k_base)
        : (gate_in + static_cast<size_t>(row) * static_cast<size_t>(D) + k_base);
    const float* u_ptr = (up_in == nullptr)
        ? (g_ptr + static_cast<size_t>(D))
        : (up_in + static_cast<size_t>(row) * static_cast<size_t>(D) + k_base);

    const float4 ga = *reinterpret_cast<const float4*>(g_ptr);
    const float4 gb = *reinterpret_cast<const float4*>(g_ptr + 4);
    const float4 ua = *reinterpret_cast<const float4*>(u_ptr);
    const float4 ub = *reinterpret_cast<const float4*>(u_ptr + 4);
    float v[8] = {
        silu_f32(ga.x) * ua.x, silu_f32(ga.y) * ua.y, silu_f32(ga.z) * ua.z, silu_f32(ga.w) * ua.w,
        silu_f32(gb.x) * ub.x, silu_f32(gb.y) * ub.y, silu_f32(gb.z) * ub.z, silu_f32(gb.w) * ub.w
    };

    pdl_trigger();
    const size_t dst_off = static_cast<size_t>(row) * static_cast<size_t>(D) + k_base;
    float* s_bm_ptr = (x_s_bm != nullptr) ? (x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(num_rows) + static_cast<size_t>(row)) : nullptr;
    float* s_rm_ptr = (x_s_rm != nullptr) ? (x_s_rm + static_cast<size_t>(row) * static_cast<size_t>(nb) + static_cast<size_t>(blk)) : nullptr;
    fwht256_quant_warp_store(v, blk_k0, lane, x_q + dst_off, s_bm_ptr, s_rm_ptr);
}

// MoE combine: out[m, d] = sum_{k=0..K_top-1} w[m, k] * routed[m, k, d] + sigmoid(sg_logit[m]) * shared[m, d]
// Grid: ((M * H + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void hint_moe_combine_f32_kernel(
    const float* __restrict__ routed,    // [M, K_top, H]
    const float* __restrict__ wts,       // [M, K_top]
    const float* __restrict__ shared,    // [M, H]
    const float* __restrict__ sg_logit,  // [M]
    float* __restrict__ out,             // [M, H]
    int M,
    int H,
    int K_top
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
    if (idx >= total) return;
    pdl_wait();
    const size_t m = idx / static_cast<size_t>(H);
    const size_t d = idx - m * static_cast<size_t>(H);

    float acc = sigmoid_f32(sg_logit[m]) * shared[idx];
    for (int k = 0; k < K_top; ++k) {
        const float w = wts[m * static_cast<size_t>(K_top) + static_cast<size_t>(k)];
        const float r = routed[(m * static_cast<size_t>(K_top) + static_cast<size_t>(k)) * static_cast<size_t>(H) + d];
        acc = fmaf(w, r, acc);
    }
    out[idx] = acc;
    pdl_trigger();
}

// ============================================================================
// 8. Deterministic 2-Stage Argmax (Greedy)
// ============================================================================

// Stage 1: Grid: (num_blocks, 1, 1) (e.g. 256), Block: (256, 1, 1)
extern "C" __global__ void hint_argmax_stage1_f32_kernel(
    const float* __restrict__ logits,  // [V]
    float* __restrict__ blk_vals,      // [num_blocks]
    int32_t* __restrict__ blk_ids,     // [num_blocks]
    int V
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    float best_v = -INFINITY;
    int32_t best_i = 0;

    for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < V; i += stride) {
        const float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            const float ov = s_v[tid + off];
            const int32_t oi = s_i[tid + off];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        blk_vals[blockIdx.x] = s_v[0];
        blk_ids[blockIdx.x] = s_i[0];
    }
}

// Stage 2: Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void hint_argmax_stage2_f32_kernel(
    const float* __restrict__ blk_vals,
    const int32_t* __restrict__ blk_ids,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_val,
    int num_blocks
) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[tid] = (tid < num_blocks) ? blk_vals[tid] : -INFINITY;
    s_i[tid] = (tid < num_blocks) ? blk_ids[tid] : 0x7FFFFFFF;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            const float ov = s_v[tid + off];
            const int32_t oi = s_i[tid + off];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_id[0] = s_i[0];
        if (out_val != nullptr) out_val[0] = s_v[0];
    }
}

// ============================================================================
// 9. High-Throughput Prefill + CUDA-Graph Decode/Verify + HINT8 MTP Kernels
// ============================================================================

// Grouped MoE tile planner for `hint_moe_gemm_tc128` (`BM = 128`).
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_moe_plan_tiles_128_kernel(
    const int32_t* __restrict__ expert_ids,  // [num_pairs]
    int32_t* __restrict__ sorted_x_rows,     // [num_pairs]
    int32_t* __restrict__ sorted_out_rows,   // [num_pairs]
    int32_t* __restrict__ tile_expert,       // [max_tiles]
    int32_t* __restrict__ tile_start,        // [max_tiles]
    int32_t* __restrict__ tile_count,        // [max_tiles]
    int32_t* __restrict__ num_tiles_out,     // [1]
    int M,
    int K_top,
    int E,
    int max_tiles
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int num_pairs = M * K_top;

    __shared__ int32_t counts[256];
    __shared__ int32_t offsets[256];
    __shared__ int32_t write_pos[256];
    __shared__ int32_t tile_offs[256];
    __shared__ int32_t s_total_tiles;

    counts[tid] = 0;
    __syncthreads();

    for (int p = tid; p < num_pairs; p += 256) {
        const int e = expert_ids[p];
        if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int t_off = 0;
        for (int e = 0; e < E; ++e) {
            const int c = counts[e];
            offsets[e] = off;
            write_pos[e] = off;
            tile_offs[e] = t_off;
            off += c;
            t_off += (c + 127) >> 7;
        }
        s_total_tiles = t_off;
        if (num_tiles_out != nullptr) num_tiles_out[0] = t_off;
    }
    __syncthreads();

    for (int p = tid; p < num_pairs; p += 256) {
        const int e = expert_ids[p];
        if (e >= 0 && e < E) {
            const int dst = atomicAdd(&write_pos[e], 1);
            sorted_x_rows[dst] = p / K_top;
            sorted_out_rows[dst] = p;
        }
    }
    __syncthreads();

    if (tid < E) {
        const int c = counts[tid];
        const int base = offsets[tid];
        const int tb = tile_offs[tid];
        const int nt = (c + 127) >> 7;
        for (int ti = 0; ti < nt; ++ti) {
            const int rem = c - ti * 128;
            tile_expert[tb + ti] = tid;
            tile_start[tb + ti] = base + ti * 128;
            tile_count[tb + ti] = (rem < 128) ? rem : 128;
        }
    }

    const int tot = s_total_tiles;
    for (int t = tot + tid; t < max_tiles; t += 256) {
        tile_expert[t] = -1;
        tile_start[t] = 0;
        tile_count[t] = 0;
    }
}

// GPU-side BF16 embedding lookup + 4-stream HC broadcast (CUDA Graph capturable!).
// Uses hot VRAM table for `tok < n_hot`, else pinned host table.
// Grid: ((M * H + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_embed_lookup_broadcast_f32_kernel(
    const uint16_t* __restrict__ emb_table,  // [V, H] bf16 (pinned host or device)
    const uint16_t* __restrict__ emb_hot,    // [n_hot, H] bf16 (device VRAM) or nullptr
    const int32_t* __restrict__ tok_ids,     // [M]
    float* __restrict__ R_out,               // [M, HC, H]
    int M,
    int H,
    int HC,
    int n_hot
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
    if (idx >= total) return;
    pdl_wait();
    const size_t m = idx / static_cast<size_t>(H);
    const size_t d = idx - m * static_cast<size_t>(H);
    const int tok = tok_ids[m];
    const uint16_t* src = (emb_hot != nullptr && tok >= 0 && tok < n_hot) ? emb_hot : emb_table;
    const float v = (tok >= 0) ? load_bf16(src, static_cast<size_t>(tok) * static_cast<size_t>(H) + d) : 0.0f;
    for (int s = 0; s < HC; ++s) {
        R_out[(m * static_cast<size_t>(HC) + static_cast<size_t>(s)) * static_cast<size_t>(H) + d] = v;
    }
    pdl_trigger();
}

// Split packed `idx_qk [M, 640]` -> `q_idx [M, 512]` and `k_idx [M, 128]` for Basalt QSA prefill union.
// Grid: ((M * 640 + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_split_idx_qk_f32_kernel(
    const float* __restrict__ idx_qk,  // [M, 640]
    float* __restrict__ q_idx,         // [M, 512]
    float* __restrict__ k_idx,         // [M, 128]
    int M
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * 640u;
    if (idx >= total) return;
    pdl_wait();
    const size_t m = idx / 640u;
    const size_t c = idx - m * 640u;
    const float v = idx_qk[idx];
    if (c < 512u) q_idx[m * 512u + c] = v;
    else          k_idx[m * 128u + (c - 512u)] = v;
    pdl_trigger();
}

// Vectorized F32 -> BF16 conversion (strict RNE).
// Grid: ((count + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_f32_to_bf16_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t count
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i < count) {
        dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
    }
}

// Vectorized BF16 -> F32 conversion.
// Grid: ((count + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_bf16_to_f32_kernel(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    size_t count
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i < count) {
        dst[i] = load_bf16(src, i);
    }
}

// Fast BF16 Linear for Prefill (M >= 16, routers [M, 2048]x[256, 2048] and GDN a/b [M, 2048]x[32, 2048]).
// Tiled BM=32 x BN=32 x BK=32 in SMEM with 4x4 thread register tile (256 threads/CTA).
// Grid: ((N + 31) / 32, (M + 31) / 32, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_bf16_linear_tiled_f32_kernel(
    const float* __restrict__ X,       // [M, K] f32
    const uint16_t* __restrict__ W,    // [N, K] bf16
    float* __restrict__ Y,             // [M, N] f32
    int M,
    int N,
    int K
) {
    constexpr int BM = 32, BN = 32, BK = 32;
    __shared__ float sX[BM][BK + 1];
    __shared__ float sW[BN][BK + 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;  // 0..15 -> 2 rows each
    const int tx = tid & 15;  // 0..15 -> 2 cols each
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;

    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 256;
            const int r = id >> 5;
            const int c = id & 31;
            const int gm = m0 + r;
            const int gn = n0 + r;
            sX[r][c] = (gm < M && (k0 + c) < K) ? X[static_cast<size_t>(gm) * static_cast<size_t>(K) + k0 + c] : 0.0f;
            sW[r][c] = (gn < N && (k0 + c) < K) ? load_bf16(W, static_cast<size_t>(gn) * static_cast<size_t>(K) + k0 + c) : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float x0 = sX[ty * 2 + 0][kk];
            const float x1 = sX[ty * 2 + 1][kk];
            const float w0 = sW[tx * 2 + 0][kk];
            const float w1 = sW[tx * 2 + 1][kk];
            acc[0][0] = fmaf(x0, w0, acc[0][0]);
            acc[0][1] = fmaf(x0, w1, acc[0][1]);
            acc[1][0] = fmaf(x1, w0, acc[1][0]);
            acc[1][1] = fmaf(x1, w1, acc[1][1]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm = m0 + ty * 2 + mi;
        if (gm < M) {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int gn = n0 + tx * 2 + ni;
                if (gn < N) Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[mi][ni];
            }
        }
    }
}

// MTP pre-FC RMSNorm for next-token embedding `[M, H]` (bf16 lookup) -> `emb_norm [M, H]` f32,
// and per-stream RMSNorm for trunk final residual `R_prev [M, HC, H]` -> `hid_norm [M * HC, H]` f32.
// MTP pre-FC RMSNorm for embedding (`blockIdx.x == 0`, H = 2048) and hidden (`blockIdx.x == 1`, HC*H = 8192)!
// Supports BOTH FP32 `R_prev` (`r_is_bf16 == 0`, after verify) and BF16 `R_prev` (`r_is_bf16 != 0`, after SM120 prefill).
// Grid: (2, M, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_mtp_pre_fc_norm_f32_kernel(
    const uint16_t* __restrict__ emb_table,     // [V, H] bf16
    const uint16_t* __restrict__ emb_hot,       // [n_hot, H] bf16 or nullptr
    const int32_t* __restrict__ next_toks,      // [M]
    const void* __restrict__ R_prev,            // [M, HC * H] f32 (r_is_bf16==0) or bf16 (r_is_bf16!=0)
    const uint16_t* __restrict__ norm_emb_w,    // [H] bf16
    const uint16_t* __restrict__ norm_hid_w,    // [HC * H] bf16
    float* __restrict__ emb_norm_out,           // [M, H]
    float* __restrict__ hid_norm_out,           // [M * HC, H]
    int M, int H, int HC, int n_hot, float eps, int delta_one, int r_is_bf16
) {
    const int kind = static_cast<int>(blockIdx.x); // 0 = emb (2048), 1 = hidden (8192)
    const int m = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M || kind > 1) return;

    pdl_wait();
    __shared__ float s_w[8];
    const float d1 = delta_one ? 1.0f : 0.0f;

    if (kind == 0) {
        const int tok = next_toks[m];
        const uint16_t* src = (emb_hot != nullptr && tok >= 0 && tok < n_hot) ? emb_hot : emb_table;
        float vals[8];
        float ss = 0.0f;
        if (H == 2048) {
            // Vectorized 16-byte `uint4` PCIe/VRAM load (1 transaction/thread instead of 8 scalar BF16 loads!)
            const uint4 v4 = (tok >= 0)
                ? *reinterpret_cast<const uint4*>(src + static_cast<size_t>(tok) * 2048u + static_cast<size_t>(tid) * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint16_t* vp = reinterpret_cast<const uint16_t*>(&v4);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = bf16_bits_to_f32(vp[i]);
                vals[i] = v;
                ss = fmaf(v, v, ss);
            }
            ss = warp_reduce_sum(ss);
            if ((tid & 31) == 0) s_w[tid >> 5] = ss;
            __syncthreads();
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_w[w];
            const float inv = ieee_rsqrt_rn(tot / 2048.0f + eps);
            const uint4 w4 = *reinterpret_cast<const uint4*>(norm_emb_w + static_cast<size_t>(tid) * 8u);
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
            float* dst = emb_norm_out + static_cast<size_t>(m) * 2048u + static_cast<size_t>(tid) * 8u;
            *reinterpret_cast<float4*>(dst) = make_float4(
                vals[0] * inv * (bf16_bits_to_f32(wp[0]) + d1),
                vals[1] * inv * (bf16_bits_to_f32(wp[1]) + d1),
                vals[2] * inv * (bf16_bits_to_f32(wp[2]) + d1),
                vals[3] * inv * (bf16_bits_to_f32(wp[3]) + d1));
            *reinterpret_cast<float4*>(dst + 4) = make_float4(
                vals[4] * inv * (bf16_bits_to_f32(wp[4]) + d1),
                vals[5] * inv * (bf16_bits_to_f32(wp[5]) + d1),
                vals[6] * inv * (bf16_bits_to_f32(wp[6]) + d1),
                vals[7] * inv * (bf16_bits_to_f32(wp[7]) + d1));
        } else {
            for (int i = 0; i < 8; ++i) {
                const int d = tid + i * 256;
                const float v = (d < H && tok >= 0) ? load_bf16(src, static_cast<size_t>(tok) * static_cast<size_t>(H) + d) : 0.0f;
                vals[i] = v;
                ss = fmaf(v, v, ss);
            }
            ss = warp_reduce_sum(ss);
            if ((tid & 31) == 0) s_w[tid >> 5] = ss;
            __syncthreads();
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_w[w];
            const float inv = ieee_rsqrt_rn(tot / static_cast<float>(H) + eps);
            float* dst = emb_norm_out + static_cast<size_t>(m) * static_cast<size_t>(H);
            for (int i = 0; i < 8; ++i) {
                const int d = tid + i * 256;
                if (d < H) {
                    const float w = load_bf16(norm_emb_w, static_cast<size_t>(d)) + d1;
                    dst[d] = vals[i] * inv * w;
                }
            }
        }
    } else {
        const int D = HC * H; // 8192 -> 32 elements per thread
        const size_t base = static_cast<size_t>(m) * static_cast<size_t>(D);
        float ss = 0.0f;
        if ((D & 7) == 0) {
            if (r_is_bf16 != 0) {
                const uint4* r4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(R_prev) + base);
                for (int c = tid; c < (D >> 3); c += 256) {
                    const uint4 v = r4[c];
                    const uint16_t* vp = reinterpret_cast<const uint16_t*>(&v);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float f = bf16_bits_to_f32(vp[i]);
                        ss = fmaf(f, f, ss);
                    }
                }
            } else {
                const float4* r4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(R_prev) + base);
                for (int c = tid; c < (D >> 2); c += 256) {
                    const float4 v = r4[c];
                    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
                }
            }
            ss = warp_reduce_sum(ss);
            if ((tid & 31) == 0) s_w[tid >> 5] = ss;
            __syncthreads();
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_w[w];
            const float inv = ieee_rsqrt_rn(tot / static_cast<float>(D) + eps);
            float* dst = hid_norm_out + base;
            if (r_is_bf16 != 0) {
                const uint4* r4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(R_prev) + base);
                const uint4* w4 = reinterpret_cast<const uint4*>(norm_hid_w);
                for (int c = tid; c < (D >> 3); c += 256) {
                    const uint4 v = r4[c], w = w4[c];
                    const uint16_t* vp = reinterpret_cast<const uint16_t*>(&v);
                    const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w);
                    *reinterpret_cast<float4*>(dst + c * 8) = make_float4(
                        bf16_bits_to_f32(vp[0]) * inv * (bf16_bits_to_f32(wp[0]) + d1),
                        bf16_bits_to_f32(vp[1]) * inv * (bf16_bits_to_f32(wp[1]) + d1),
                        bf16_bits_to_f32(vp[2]) * inv * (bf16_bits_to_f32(wp[2]) + d1),
                        bf16_bits_to_f32(vp[3]) * inv * (bf16_bits_to_f32(wp[3]) + d1));
                    *reinterpret_cast<float4*>(dst + c * 8 + 4) = make_float4(
                        bf16_bits_to_f32(vp[4]) * inv * (bf16_bits_to_f32(wp[4]) + d1),
                        bf16_bits_to_f32(vp[5]) * inv * (bf16_bits_to_f32(wp[5]) + d1),
                        bf16_bits_to_f32(vp[6]) * inv * (bf16_bits_to_f32(wp[6]) + d1),
                        bf16_bits_to_f32(vp[7]) * inv * (bf16_bits_to_f32(wp[7]) + d1));
                }
            } else {
                const float4* r4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(R_prev) + base);
                const uint2* w2 = reinterpret_cast<const uint2*>(norm_hid_w);
                for (int c = tid; c < (D >> 2); c += 256) {
                    const float4 v = r4[c];
                    const uint2 w = w2[c];
                    const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w);
                    *reinterpret_cast<float4*>(dst + c * 4) = make_float4(
                        v.x * inv * (bf16_bits_to_f32(wp[0]) + d1),
                        v.y * inv * (bf16_bits_to_f32(wp[1]) + d1),
                        v.z * inv * (bf16_bits_to_f32(wp[2]) + d1),
                        v.w * inv * (bf16_bits_to_f32(wp[3]) + d1));
                }
            }
        } else {
            if (r_is_bf16 != 0) {
                const uint16_t* r16 = reinterpret_cast<const uint16_t*>(R_prev) + base;
                for (int d = tid; d < D; d += 256) {
                    const float v = load_bf16(r16, static_cast<size_t>(d));
                    ss = fmaf(v, v, ss);
                }
            } else {
                const float* r32 = reinterpret_cast<const float*>(R_prev) + base;
                for (int d = tid; d < D; d += 256) {
                    const float v = r32[d];
                    ss = fmaf(v, v, ss);
                }
            }
            ss = warp_reduce_sum(ss);
            if ((tid & 31) == 0) s_w[tid >> 5] = ss;
            __syncthreads();
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_w[w];
            const float inv = ieee_rsqrt_rn(tot / static_cast<float>(D) + eps);
            float* dst = hid_norm_out + base;
            if (r_is_bf16 != 0) {
                const uint16_t* r16 = reinterpret_cast<const uint16_t*>(R_prev) + base;
                for (int d = tid; d < D; d += 256) {
                    const float v = load_bf16(r16, static_cast<size_t>(d));
                    const float w = load_bf16(norm_hid_w, static_cast<size_t>(d)) + d1;
                    dst[d] = v * inv * w;
                }
            } else {
                const float* r32 = reinterpret_cast<const float*>(R_prev) + base;
                for (int d = tid; d < D; d += 256) {
                    const float v = r32[d];
                    const float w = load_bf16(norm_hid_w, static_cast<size_t>(d)) + d1;
                    dst[d] = v * inv * w;
                }
            }
        }
    }
    pdl_trigger();
}

// MTP combine: R_mtp[m, s, d] = fc_emb[m, d] + fc_hid[m * HC + s, d].
// Grid: ((M * HC * H + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_mtp_combine_r_f32_kernel(
    const float* __restrict__ fc_emb,   // [M, H]
    const float* __restrict__ fc_hid,   // [M * HC, H]
    float* __restrict__ R_mtp,          // [M, HC, H]
    int M, int H, int HC
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(HC) * static_cast<size_t>(H);
    if (idx >= total) return;
    pdl_wait();
    const size_t row = idx / static_cast<size_t>(H);
    const size_t d = idx - row * static_cast<size_t>(H);
    const size_t m = row / static_cast<size_t>(HC);
    R_mtp[idx] = fc_emb[m * static_cast<size_t>(H) + d] + fc_hid[idx];
    pdl_trigger();
}

// GDN output RMSNorm + sigmoid(z) gate on BF16 tensors (bridges Basalt `gdn_chunk` BF16 output
// directly into `hint_fwht256_quant_bf16_kernel`!).
// Un-permutes Basalt/GGUF V-head order `[2, 16]` (`basalt_hv = (st_hv & 1) * 16 + (st_hv >> 1)`)
// back to SafeTensors `[16, 2]` order (`st_hv`). `y_out` MUST NOT alias `y_in`.
// Grid: (HV=32, M, 1), Block: (128, 1, 1).
extern "C" __global__ void hint_gdn_out_norm_bf16_kernel(
    const uint16_t* __restrict__ y_in,     // [M, 4096] bf16 (Basalt [2, 16] V-head order)
    const uint16_t* __restrict__ z_in,     // [M, 4096] bf16 (SafeTensors [16, 2] V-head order)
    const float* __restrict__ norm_w_f32,  // [128] f32
    uint16_t* __restrict__ y_out,          // [M, 4096] bf16 (SafeTensors [16, 2] V-head order)
    int M, int HV, float eps
) {
    const int hv = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(threadIdx.x);
    if (hv >= HV || t >= M) return;
    const int basalt_hv = ((hv & 1) * (HV >> 1)) + (hv >> 1);
    const size_t in_off  = (static_cast<size_t>(t) * static_cast<size_t>(HV) + static_cast<size_t>(basalt_hv)) * 128u + static_cast<size_t>(j);
    const size_t out_off = (static_cast<size_t>(t) * static_cast<size_t>(HV) + static_cast<size_t>(hv)) * 128u + static_cast<size_t>(j);
    const float yv = load_bf16(y_in, in_off);
    float ss = yv * yv;
    ss = warp_reduce_sum(ss);
    __shared__ float s_w[4];
    if ((j & 31) == 0) s_w[j >> 5] = ss;
    __syncthreads();
    const float tot = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
    const float inv = ieee_rsqrt_rn(tot / 128.0f + eps);
    const float out_v = (yv * inv * norm_w_f32[j]) * sigmoid_f32(load_bf16(z_in, out_off));
    y_out[out_off] = __bfloat16_as_ushort(__float2bfloat16_rn(out_v));
}

// Fused SwiGLU (`silu(gate) * up`) + H256 FWHT + `I8-H256-B256F` quant from BF16 inputs (uint4 vectorized!).
// Mode 0 (`up_in == nullptr`): packed BF16 `[num_rows, 2*D]`.
// Mode 1 (`up_in != nullptr`): separate BF16 `[num_rows, D]`.
// Grid: (D / 256, (num_rows + 3) / 4, 1), Block: (32, 4, 1).
extern "C" __global__ void hint_swiglu_fwht256_quant_bf16_kernel(
    const uint16_t* __restrict__ gate_in,
    const uint16_t* __restrict__ up_in,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_s_bm,
    float* __restrict__ x_s_rm,
    int num_rows,
    int D
) {
    const int nb = D >> 8;
    const int blk = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.y);
    const uint32_t lane = threadIdx.x;
    const int row = static_cast<int>(blockIdx.y) * 4 + warp_id;
    if (blk >= nb || row >= num_rows) return;

    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    const size_t k_base = static_cast<size_t>(blk_k0) + lane * 8u;
    const size_t g_off = (up_in == nullptr)
        ? (static_cast<size_t>(row) * static_cast<size_t>(2 * D) + k_base)
        : (static_cast<size_t>(row) * static_cast<size_t>(D) + k_base);
    const size_t u_off = (up_in == nullptr) ? (g_off + static_cast<size_t>(D)) : g_off;
    const uint16_t* u_src = (up_in == nullptr) ? gate_in : up_in;

    const uint4 gv = *reinterpret_cast<const uint4*>(gate_in + g_off);
    const uint4 uv = *reinterpret_cast<const uint4*>(u_src + u_off);
    float v[8];
    v[0] = silu_f32(bf16_bits_to_f32(static_cast<uint16_t>(gv.x & 0xFFFFu))) * bf16_bits_to_f32(static_cast<uint16_t>(uv.x & 0xFFFFu));
    v[1] = silu_f32(bf16_bits_to_f32(static_cast<uint16_t>(gv.x >> 16)))      * bf16_bits_to_f32(static_cast<uint16_t>(uv.x >> 16));
    v[2] = silu_f32(bf16_bits_to_f32(static_cast<uint16_t>(gv.y & 0xFFFFu))) * bf16_bits_to_f32(static_cast<uint16_t>(uv.y & 0xFFFFu));
    v[3] = silu_f32(bf16_bits_to_f32(static_cast<uint16_t>(gv.y >> 16)))      * bf16_bits_to_f32(static_cast<uint16_t>(uv.y >> 16));
    v[4] = silu_f32(bf16_bits_to_f32(static_cast<uint16_t>(gv.z & 0xFFFFu))) * bf16_bits_to_f32(static_cast<uint16_t>(uv.z & 0xFFFFu));
    v[5] = silu_f32(bf16_bits_to_f32(static_cast<uint16_t>(gv.z >> 16)))      * bf16_bits_to_f32(static_cast<uint16_t>(uv.z >> 16));
    v[6] = silu_f32(bf16_bits_to_f32(static_cast<uint16_t>(gv.w & 0xFFFFu))) * bf16_bits_to_f32(static_cast<uint16_t>(uv.w & 0xFFFFu));
    v[7] = silu_f32(bf16_bits_to_f32(static_cast<uint16_t>(gv.w >> 16)))      * bf16_bits_to_f32(static_cast<uint16_t>(uv.w >> 16));

    const size_t dst_off = static_cast<size_t>(row) * static_cast<size_t>(D) + k_base;
    float* s_bm_ptr = (x_s_bm != nullptr) ? (x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(num_rows) + static_cast<size_t>(row)) : nullptr;
    float* s_rm_ptr = (x_s_rm != nullptr) ? (x_s_rm + static_cast<size_t>(row) * static_cast<size_t>(nb) + static_cast<size_t>(blk)) : nullptr;
    fwht256_quant_warp_store(v, blk_k0, lane, x_q + dst_off, s_bm_ptr, s_rm_ptr);
}

// MoE combine from BF16 routed `[M, K_top, H]` + BF16 shared `[M, H]` -> F32 `out [M, H]` (uint4 + float4x2!).
// Grid: ((M * (H / 8) + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_moe_combine_bf16_kernel(
    const uint16_t* __restrict__ routed, // [M, K_top, H] bf16
    const float* __restrict__ wts,       // [M, K_top] f32
    const uint16_t* __restrict__ shared, // [M, H] bf16
    const float* __restrict__ sg_logit,  // [M] f32
    float* __restrict__ out,             // [M, H] f32
    int M,
    int H,
    int K_top
) {
    const size_t idx8 = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t h8 = static_cast<size_t>(H >> 3);
    const size_t total8 = static_cast<size_t>(M) * h8;
    if (idx8 >= total8) return;
    const size_t m = idx8 / h8;
    const size_t d0 = (idx8 - m * h8) << 3;
    const size_t base = m * static_cast<size_t>(H) + d0;

    const float sg = sigmoid_f32(sg_logit[m]);
    const uint4 sv = *reinterpret_cast<const uint4*>(shared + base);
    float a0 = sg * bf16_bits_to_f32(static_cast<uint16_t>(sv.x & 0xFFFFu));
    float a1 = sg * bf16_bits_to_f32(static_cast<uint16_t>(sv.x >> 16));
    float a2 = sg * bf16_bits_to_f32(static_cast<uint16_t>(sv.y & 0xFFFFu));
    float a3 = sg * bf16_bits_to_f32(static_cast<uint16_t>(sv.y >> 16));
    float a4 = sg * bf16_bits_to_f32(static_cast<uint16_t>(sv.z & 0xFFFFu));
    float a5 = sg * bf16_bits_to_f32(static_cast<uint16_t>(sv.z >> 16));
    float a6 = sg * bf16_bits_to_f32(static_cast<uint16_t>(sv.w & 0xFFFFu));
    float a7 = sg * bf16_bits_to_f32(static_cast<uint16_t>(sv.w >> 16));

    const float* w_row = wts + m * static_cast<size_t>(K_top);
    const uint16_t* r_base = routed + m * static_cast<size_t>(K_top) * static_cast<size_t>(H) + d0;
    for (int k = 0; k < K_top; ++k) {
        const float w = w_row[k];
        const uint4 rv = *reinterpret_cast<const uint4*>(r_base + static_cast<size_t>(k) * static_cast<size_t>(H));
        a0 = fmaf(w, bf16_bits_to_f32(static_cast<uint16_t>(rv.x & 0xFFFFu)), a0);
        a1 = fmaf(w, bf16_bits_to_f32(static_cast<uint16_t>(rv.x >> 16)),      a1);
        a2 = fmaf(w, bf16_bits_to_f32(static_cast<uint16_t>(rv.y & 0xFFFFu)), a2);
        a3 = fmaf(w, bf16_bits_to_f32(static_cast<uint16_t>(rv.y >> 16)),      a3);
        a4 = fmaf(w, bf16_bits_to_f32(static_cast<uint16_t>(rv.z & 0xFFFFu)), a4);
        a5 = fmaf(w, bf16_bits_to_f32(static_cast<uint16_t>(rv.z >> 16)),      a5);
        a6 = fmaf(w, bf16_bits_to_f32(static_cast<uint16_t>(rv.w & 0xFFFFu)), a6);
        a7 = fmaf(w, bf16_bits_to_f32(static_cast<uint16_t>(rv.w >> 16)),      a7);
    }
    *reinterpret_cast<float4*>(out + base)      = make_float4(a0, a1, a2, a3);
    *reinterpret_cast<float4*>(out + base + 4u) = make_float4(a4, a5, a6, a7);
}

// ============================================================================
// 10. Fused High-Throughput Prefill Elementwise Kernels (HC, GDN, PLE)
// ============================================================================

__device__ __forceinline__ uint4 pack_bf16x8(const float v[8]) {
    uint4 u;
    u.x = static_cast<uint32_t>(f32_to_bf16_bits_rne(v[0])) | (static_cast<uint32_t>(f32_to_bf16_bits_rne(v[1])) << 16);
    u.y = static_cast<uint32_t>(f32_to_bf16_bits_rne(v[2])) | (static_cast<uint32_t>(f32_to_bf16_bits_rne(v[3])) << 16);
    u.z = static_cast<uint32_t>(f32_to_bf16_bits_rne(v[4])) | (static_cast<uint32_t>(f32_to_bf16_bits_rne(v[5])) << 16);
    u.w = static_cast<uint32_t>(f32_to_bf16_bits_rne(v[6])) | (static_cast<uint32_t>(f32_to_bf16_bits_rne(v[7])) << 16);
    return u;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 u, float v[8]) {
    v[0] = bf16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
    v[1] = bf16_bits_to_f32(static_cast<uint16_t>(u.x >> 16));
    v[2] = bf16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
    v[3] = bf16_bits_to_f32(static_cast<uint16_t>(u.y >> 16));
    v[4] = bf16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
    v[5] = bf16_bits_to_f32(static_cast<uint16_t>(u.z >> 16));
    v[6] = bf16_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
    v[7] = bf16_bits_to_f32(static_cast<uint16_t>(u.w >> 16));
}

// FUSED 4-in-1 HC Read:
//   (1) Optional deferred HC write `R += br_out * inj_in` (single pass over R, zero re-read!)
//   (2) Per-stream RMSNorm -> BF16 `n_flat_bf16 [M, 4, 2048]` (`uint4` store, 2x less traffic!)
//   (3) Direct in-register H256 signed FWHT + `I8-H256-B256F` quant -> `x_q [M, 8192]`, `x_s_bm [32, M]`
//   (4) Optional direct in-register `w_inj` partial dot -> `inj_part [M, 4, 4]` (0 extra DRAM reads of n_flat!)
// Grid: (HC=4, M, 1), Block: (256, 1, 1) (8 warps x 32 lanes; warp w owns 256-elem block `s*8 + w`!).
extern "C" __global__ void hint_hc_write_norm_fwht_inj_bf16_kernel(
    float* __restrict__ R,              // [M, 4, 2048] f32
    const float* __restrict__ br_out,   // [M, 2048] f32 or nullptr
    const float* __restrict__ inj_in,   // [M, 4] f32 or nullptr
    const uint16_t* __restrict__ nw,    // [4 * 2048] bf16
    const uint16_t* __restrict__ w_inj, // [4, 8192] bf16 or nullptr
    uint16_t* __restrict__ n_flat_bf16, // [M, 4, 2048] bf16
    int8_t* __restrict__ x_q,           // [M, 8192] i8
    float* __restrict__ x_s_bm,         // [32, M] f32
    float* __restrict__ inj_part,       // [M, 4, 4] f32 or nullptr
    int M,
    float eps,
    int delta_one
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (s >= 4 || m >= M) return;

    const int warp = static_cast<int>(threadIdx.x >> 5); // 0..7 (block within H=2048)
    const uint32_t lane = threadIdx.x & 31u;
    const int d0 = warp * 256 + static_cast<int>(lane) * 8;
    const size_t stream_off = (static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * 2048u + static_cast<size_t>(d0);
    const size_t w_off = static_cast<size_t>(s) * 2048u + static_cast<size_t>(d0);

    pdl_wait();
    float4 xa = *reinterpret_cast<const float4*>(R + stream_off);
    float4 xb = *reinterpret_cast<const float4*>(R + stream_off + 4u);
    float x[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };

    if (br_out != nullptr && inj_in != nullptr) {
        const float inj_val = inj_in[static_cast<size_t>(m) * 4u + static_cast<size_t>(s)];
        const float* br_ptr = br_out + static_cast<size_t>(m) * 2048u + static_cast<size_t>(d0);
        const float4 ba = *reinterpret_cast<const float4*>(br_ptr);
        const float4 bb = *reinterpret_cast<const float4*>(br_ptr + 4u);
        x[0] = fmaf(ba.x, inj_val, x[0]); x[1] = fmaf(ba.y, inj_val, x[1]);
        x[2] = fmaf(ba.z, inj_val, x[2]); x[3] = fmaf(ba.w, inj_val, x[3]);
        x[4] = fmaf(bb.x, inj_val, x[4]); x[5] = fmaf(bb.y, inj_val, x[5]);
        x[6] = fmaf(bb.z, inj_val, x[6]); x[7] = fmaf(bb.w, inj_val, x[7]);
        *reinterpret_cast<float4*>(R + stream_off)      = make_float4(x[0], x[1], x[2], x[3]);
        *reinterpret_cast<float4*>(R + stream_off + 4u) = make_float4(x[4], x[5], x[6], x[7]);
    }

    float ss = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) ss = fmaf(x[r], x[r], ss);
    ss = warp_reduce_sum(ss);

    __shared__ float smem[32];
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0u) smem[0] = ieee_rsqrt_rn(v / 2048.0f + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    float nw_v[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(nw + w_off), nw_v);
    const float d1 = delta_one ? 1.0f : 0.0f;
    float nf[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) nf[r] = x[r] * inv_rms * (nw_v[r] + d1);

    // Store BF16 n_flat (coalesced 16-byte store)
    *reinterpret_cast<uint4*>(n_flat_bf16 + stream_off) = pack_bf16x8(nf);

    // Optional in-register w_inj partial dot for all 4 output streams (64 KiB weight, 100% L2 hit!)
    if (w_inj != nullptr && inj_part != nullptr) {
        float dots[4];
        #pragma unroll
        for (int os = 0; os < 4; ++os) {
            float wi[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(w_inj + static_cast<size_t>(os) * 8192u + w_off), wi);
            float d = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) d = fmaf(nf[r], wi[r], d);
            dots[os] = warp_reduce_sum(d);
        }
        __syncthreads();
        if (lane == 0u) {
            #pragma unroll
            for (int os = 0; os < 4; ++os) smem[os * 8 + warp] = dots[os];
        }
        __syncthreads();
        if (warp < 4 && lane == 0u) {
            const int os = warp;
            const float sum = ((smem[os * 8 + 0] + smem[os * 8 + 1]) + (smem[os * 8 + 2] + smem[os * 8 + 3])) +
                              ((smem[os * 8 + 4] + smem[os * 8 + 5]) + (smem[os * 8 + 6] + smem[os * 8 + 7]));
            inj_part[(static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * 4u + static_cast<size_t>(os)] = sum;
        }
    }

    // In-register H256 signed FWHT + INT8 quant directly from exact F32 `nf[0..7]`!
    pdl_trigger();
    const int blk = s * 8 + warp;
    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    float* s_bm_ptr = x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(m);
    fwht256_quant_warp_store(nf, blk_k0, lane, x_q + stream_off, s_bm_ptr, nullptr);
}

// Finalize deterministic 4-stream HC injection from `inj_part [M, 4, 4]` -> `inj_out [M, 4]`.
// Grid: ((M * 4 + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_hc_inj_finalize_f32_kernel(
    const float* __restrict__ inj_part, // [M, 4, 4]
    float* __restrict__ inj_out,        // [M, 4]
    int M,
    float inv_hc
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= M * 4) return;
    pdl_wait();
    const int m = idx >> 2;
    const int os = idx & 3;
    const size_t base = static_cast<size_t>(m) * 16u + static_cast<size_t>(os);
    const float sum = (inj_part[base + 0u] + inj_part[base + 4u]) + (inj_part[base + 8u] + inj_part[base + 12u]);
    inj_out[idx] = 2.0f * sigmoid_f32(sum * inv_hc);
    pdl_trigger();
}

// FUSED HC Stream Mix (BF16 up + BF16 n_flat) + optional BF16 mixed + direct in-register H256 FWHT quant!
// Grid: (8, (M + 3) / 4, 1), Block: (32, 4, 1).
extern "C" __global__ void hint_hc_mix_fwht_bf16_kernel(
    const uint16_t* __restrict__ up_bf16,     // [M, 4, 2048] bf16
    const uint16_t* __restrict__ n_flat_bf16, // [M, 4, 2048] bf16
    float* __restrict__ mixed_f32,            // [M, 2048] f32 or nullptr
    uint16_t* __restrict__ mixed_bf16,        // [M, 2048] bf16 or nullptr
    int8_t* __restrict__ x_q,                 // [M, 2048] i8 or nullptr
    float* __restrict__ x_s_bm,               // [8, M] f32 or nullptr
    float* __restrict__ x_s_rm,               // [M, 8] f32 or nullptr
    int M,
    float inv_hc
) {
    const int blk = static_cast<int>(blockIdx.x); // 0..7
    const int warp = static_cast<int>(threadIdx.y);
    const uint32_t lane = threadIdx.x;
    const int m = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + warp;
    if (blk >= 8 || m >= M) return;

    pdl_wait();
    const int d0 = blk * 256 + static_cast<int>(lane) * 8;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t off = (static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * 2048u + static_cast<size_t>(d0);
        float u[8], nf[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(up_bf16 + off), u);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(n_flat_bf16 + off), nf);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc[r] = fmaf(sigmoid_f32(u[r]) * nf[r], inv_hc, acc[r]);
        }
    }

    pdl_trigger();
    const size_t m_off = static_cast<size_t>(m) * 2048u + static_cast<size_t>(d0);
    if (mixed_f32 != nullptr) {
        *reinterpret_cast<float4*>(mixed_f32 + m_off)      = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(mixed_f32 + m_off + 4u) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    if (mixed_bf16 != nullptr) {
        *reinterpret_cast<uint4*>(mixed_bf16 + m_off) = pack_bf16x8(acc);
    }
    if (x_q != nullptr) {
        const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
        float* s_bm_ptr = (x_s_bm != nullptr) ? (x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(m)) : nullptr;
        float* s_rm_ptr = (x_s_rm != nullptr) ? (x_s_rm + static_cast<size_t>(m) * 8u + static_cast<size_t>(blk)) : nullptr;
        fwht256_quant_warp_store(acc, blk_k0, lane, x_q + m_off, s_bm_ptr, s_rm_ptr);
    }
}

// FUSED GDN Output RMSNorm + Un-permute Basalt [2, 16] -> SafeTensors [16, 2] + Sigmoid(z) + H256 FWHT Quant!
// Each warp owns 1 256-elem FWHT block = 2 consecutive SafeTensors 128-dim heads (lanes 0..15 = even head, 16..31 = odd head).
// Grid: (16, (M + 3) / 4, 1), Block: (32, 4, 1).
extern "C" __global__ void hint_gdn_out_norm_fwht_bf16_kernel(
    const uint16_t* __restrict__ y_in,     // [M, 4096] bf16 (Basalt [2, 16] V-head order)
    const uint16_t* __restrict__ z_in,     // [M, 4096] bf16 (SafeTensors [16, 2] V-head order)
    const float* __restrict__ norm_w_f32,  // [128] f32
    int8_t* __restrict__ x_q,              // [M, 4096] i8
    float* __restrict__ x_s_bm,            // [16, M] f32
    int M,
    float eps
) {
    const int blk = static_cast<int>(blockIdx.x); // 0..15 (2 heads per block)
    const int warp = static_cast<int>(threadIdx.y);
    const uint32_t lane = threadIdx.x;
    const int m = static_cast<int>(blockIdx.y) * 4 + warp;
    if (blk >= 16 || m >= M) return;

    const int sub_h = static_cast<int>(lane >> 4); // 0 or 1
    const int hv = blk * 2 + sub_h;                // SafeTensors head 0..31
    const int basalt_hv = ((hv & 1) * 16) + (hv >> 1);
    const int j0 = static_cast<int>(lane & 15u) * 8; // 0, 8, ..., 120

    const size_t in_off = (static_cast<size_t>(m) * 32u + static_cast<size_t>(basalt_hv)) * 128u + static_cast<size_t>(j0);
    const size_t z_off  = (static_cast<size_t>(m) * 32u + static_cast<size_t>(hv)) * 128u + static_cast<size_t>(j0);

    float yv[8], zv[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(y_in + in_off), yv);
    unpack_bf16x8(*reinterpret_cast<const uint4*>(z_in + z_off), zv);
    const float4 nwa = *reinterpret_cast<const float4*>(norm_w_f32 + j0);
    const float4 nwb = *reinterpret_cast<const float4*>(norm_w_f32 + j0 + 4);
    const float nw[8] = { nwa.x, nwa.y, nwa.z, nwa.w, nwb.x, nwb.y, nwb.z, nwb.w };

    // Half-warp reduction (lanes 0..15 and lanes 16..31 reduce independently with zero SMEM!)
    float ss = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) ss = fmaf(yv[r], yv[r], ss);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const float inv = ieee_rsqrt_rn(ss / 128.0f + eps);

    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = (yv[r] * inv * nw[r]) * sigmoid_f32(zv[r]);

    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    const size_t dst_off = static_cast<size_t>(m) * 4096u + static_cast<size_t>(blk_k0) + lane * 8u;
    float* s_bm_ptr = x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(m);
    fwht256_quant_warp_store(v, blk_k0, lane, x_q + dst_off, s_bm_ptr, nullptr);
}

// Parallel Dilated Causal Depthwise Conv1D (k=4, dilation=3, hist_len=9) + SiLU + residual add!
// Parallelized across BOTH CH and M (100% SM utilization on prefill!).
// Grid: ((CH + 255) / 256, M, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_ple_dilated_conv_add_par_f32_kernel(
    float* __restrict__ R,                // [M, CH]
    const float* __restrict__ gv,         // [M, CH]
    const float* __restrict__ gvn,        // [M, CH]
    const uint16_t* __restrict__ conv_w,  // [CH, 4] bf16
    const float* __restrict__ conv_hist,  // [9, CH]
    int M,
    int CH
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (ch >= CH || t >= M) return;

    const size_t cw = static_cast<size_t>(ch) * 4u;
    const float w0 = load_bf16(conv_w, cw + 0u);
    const float w1 = load_bf16(conv_w, cw + 1u);
    const float w2 = load_bf16(conv_w, cw + 2u);
    const float w3 = load_bf16(conv_w, cw + 3u);

    auto tap = [&](int tt) -> float {
        if (tt >= 0) return gvn[static_cast<size_t>(tt) * static_cast<size_t>(CH) + static_cast<size_t>(ch)];
        return conv_hist[static_cast<size_t>(9 + tt) * static_cast<size_t>(CH) + static_cast<size_t>(ch)];
    };

    const size_t off = static_cast<size_t>(t) * static_cast<size_t>(CH) + static_cast<size_t>(ch);
    float acc = w0 * tap(t - 9);
    acc = fmaf(w1, tap(t - 6), acc);
    acc = fmaf(w2, tap(t - 3), acc);
    acc = fmaf(w3, gvn[off], acc);
    R[off] += gv[off] + silu_f32(acc);
}

// Updates rolling 9-slot PLE conv history after parallel conv kernel.
// Grid: ((CH + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_ple_conv_hist_update_f32_kernel(
    const float* __restrict__ gvn,        // [M, CH]
    float* __restrict__ conv_hist,        // [9, CH]
    int M,
    int CH
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (ch >= CH) return;
    float nh[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int src_t = M - 9 + i;
        nh[i] = (src_t >= 0)
            ? gvn[static_cast<size_t>(src_t) * static_cast<size_t>(CH) + static_cast<size_t>(ch)]
            : conv_hist[static_cast<size_t>(9 + src_t) * static_cast<size_t>(CH) + static_cast<size_t>(ch)];
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        conv_hist[static_cast<size_t>(i) * static_cast<size_t>(CH) + static_cast<size_t>(ch)] = nh[i];
    }
}

// Fused HC SiLU(x * scale) + H256 signed FWHT + `I8-H256-B256F` quant on `[M, 256]`.
// Replaces `hint_hc_silu_scale_f32` + `hint_fwht256_quant_f32` (zero intermediate DRAM round-trip!).
// Grid: ((M + 3) / 4, 1, 1), Block: (32, 4, 1).
extern "C" __global__ void hint_hc_silu_scale_fwht256_quant_f32_kernel(
    const float* __restrict__ src,       // [M, 256] f32
    int8_t* __restrict__ x_q,            // [M, 256] i8
    float* __restrict__ x_s_bm,          // [1, M] f32
    const float* __restrict__ inj_part,  // [M, 4, 4] f32 or nullptr (fused hc_inj_finalize!)
    float* __restrict__ inj_out,         // [M, 4] f32 or nullptr
    int M,
    float scale
) {
    const int warp_id = static_cast<int>(threadIdx.y);
    const uint32_t lane = threadIdx.x;
    const int row = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) + warp_id;
    if (row >= M) return;

    pdl_wait();
    if (inj_part != nullptr && inj_out != nullptr && lane < 4u) {
        const size_t base = static_cast<size_t>(row) * 16u + static_cast<size_t>(lane);
        const float sum = (inj_part[base + 0u] + inj_part[base + 4u]) + (inj_part[base + 8u] + inj_part[base + 12u]);
        inj_out[static_cast<size_t>(row) * 4u + static_cast<size_t>(lane)] = 2.0f * sigmoid_f32(sum * scale);
    }
    const size_t off = static_cast<size_t>(row) * 256u + lane * 8u;
    const float4 a = *reinterpret_cast<const float4*>(src + off);
    const float4 b = *reinterpret_cast<const float4*>(src + off + 4u);
    float v[8] = {
        silu_f32(a.x * scale), silu_f32(a.y * scale), silu_f32(a.z * scale), silu_f32(a.w * scale),
        silu_f32(b.x * scale), silu_f32(b.y * scale), silu_f32(b.z * scale), silu_f32(b.w * scale)
    };
    fwht256_quant_warp_store(v, 0u, lane, x_q + off, x_s_bm + static_cast<size_t>(row), nullptr);
    pdl_trigger();
}

// ============================================================================
// 11. BF16-Residual (`R_bf16`) High-Throughput Prefill Kernels (2x less HC DRAM!)
// ============================================================================

// GPU-side vectorized BF16 embedding lookup + 4-stream HC broadcast -> BF16 `R_bf16 [M, 4, 2048]`.
// Grid: (M, 1, 1), Block: (256, 1, 1) (each thread copies 8 BF16s via `uint4`).
extern "C" __global__ void hint_embed_lookup_broadcast_bf16_kernel(
    const uint16_t* __restrict__ emb_table, // [V, 2048] bf16 (pinned host or device)
    const uint16_t* __restrict__ emb_hot,   // [n_hot, 2048] bf16 (device VRAM) or nullptr
    const int32_t* __restrict__ tok_ids,    // [M]
    uint16_t* __restrict__ R_bf16,          // [M, 4, 2048] bf16
    int M,
    int n_hot
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M) return;
    const int tok = tok_ids[m];
    const uint16_t* src = (emb_hot != nullptr && tok >= 0 && tok < n_hot) ? emb_hot : emb_table;
    const uint4 v = (tok >= 0)
        ? *reinterpret_cast<const uint4*>(src + static_cast<size_t>(tok) * 2048u + static_cast<size_t>(tid) * 8u)
        : make_uint4(0u, 0u, 0u, 0u);
    const size_t base = static_cast<size_t>(m) * 8192u + static_cast<size_t>(tid) * 8u;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        *reinterpret_cast<uint4*>(R_bf16 + base + static_cast<size_t>(s) * 2048u) = v;
    }
}

// Deferred HC write on BF16 residual: `R_bf16[m, s, d] += br_out_bf16[m, d] * inj_in[m, s]`.
// Grid: (4, M, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_hc_write_rbf16_kernel(
    uint16_t* __restrict__ R_bf16,            // [M, 4, 2048] bf16
    const uint16_t* __restrict__ br_out_bf16, // [M, 2048] bf16
    const float* __restrict__ inj_in,         // [M, 4] f32
    int M
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (s >= 4 || m >= M) return;
    const size_t d0 = static_cast<size_t>(tid) * 8u;
    const size_t r_off = (static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * 2048u + d0;
    const size_t b_off = static_cast<size_t>(m) * 2048u + d0;
    float x[8], b[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(R_bf16 + r_off), x);
    unpack_bf16x8(*reinterpret_cast<const uint4*>(br_out_bf16 + b_off), b);
    const float inj = inj_in[static_cast<size_t>(m) * 4u + static_cast<size_t>(s)];
    #pragma unroll
    for (int r = 0; r < 8; ++r) x[r] = fmaf(b[r], inj, x[r]);
    *reinterpret_cast<uint4*>(R_bf16 + r_off) = pack_bf16x8(x);
}

// FUSED 4-in-1 HC Read on BF16 Residual (`R_bf16`) with ZERO `n_flat` DRAM write!
// Stores only `inv_rms [M, 4]` (284 KB vs 290 MB `n_flat`!), cutting HC read DRAM traffic 2.2x!
// Grid: (4, M, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_hc_write_norm_fwht_inj_rbf16_kernel(
    uint16_t* __restrict__ R_bf16,            // [M, 4, 2048] bf16
    const uint16_t* __restrict__ br_out_bf16, // [M, 2048] bf16 or nullptr
    const float* __restrict__ inj_in,         // [M, 4] f32 or nullptr
    const uint16_t* __restrict__ nw,          // [4 * 2048] bf16
    const uint16_t* __restrict__ w_inj,       // [4, 8192] bf16 or nullptr
    float* __restrict__ inv_rms_out,          // [M, 4] f32
    int8_t* __restrict__ x_q,                 // [M, 8192] i8
    float* __restrict__ x_s_bm,               // [32, M] f32
    float* __restrict__ inj_part,             // [M, 4, 4] f32 or nullptr
    int M,
    float eps,
    int delta_one
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (s >= 4 || m >= M) return;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int d0 = warp * 256 + static_cast<int>(lane) * 8;
    const size_t stream_off = (static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * 2048u + static_cast<size_t>(d0);
    const size_t w_off = static_cast<size_t>(s) * 2048u + static_cast<size_t>(d0);

    float x[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(R_bf16 + stream_off), x);

    if (br_out_bf16 != nullptr && inj_in != nullptr) {
        const float inj_val = inj_in[static_cast<size_t>(m) * 4u + static_cast<size_t>(s)];
        float b[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(br_out_bf16 + static_cast<size_t>(m) * 2048u + static_cast<size_t>(d0)), b);
        #pragma unroll
        for (int r = 0; r < 8; ++r) x[r] = fmaf(b[r], inj_val, x[r]);
        const uint4 r_packed = pack_bf16x8(x);
        *reinterpret_cast<uint4*>(R_bf16 + stream_off) = r_packed;
        // Match BF16-stored R exactly so `hc_mix_fwht_rbf16` reproduces identical `nf`!
        unpack_bf16x8(r_packed, x);
    }

    float ss = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) ss = fmaf(x[r], x[r], ss);
    ss = warp_reduce_sum(ss);

    __shared__ float smem[40];
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0u) {
            const float ir = ieee_rsqrt_rn(v / 2048.0f + eps);
            smem[0] = ir;
            inv_rms_out[static_cast<size_t>(m) * 4u + static_cast<size_t>(s)] = ir;
        }
    }
    __syncthreads();
    const float inv_rms = smem[0];

    float nw_v[8];
    unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(nw + w_off)), nw_v);
    const float d1 = delta_one ? 1.0f : 0.0f;
    float nf[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) nf[r] = x[r] * inv_rms * (nw_v[r] + d1);

    if (w_inj != nullptr && inj_part != nullptr) {
        float dots[4];
        #pragma unroll
        for (int os = 0; os < 4; ++os) {
            float wi[8];
            unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(w_inj + static_cast<size_t>(os) * 8192u + w_off)), wi);
            float d = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) d = fmaf(nf[r], wi[r], d);
            dots[os] = warp_reduce_sum(d);
        }
        if (lane == 0u) {
            #pragma unroll
            for (int os = 0; os < 4; ++os) smem[8 + os * 8 + warp] = dots[os];
        }
        __syncthreads();
        if (warp < 4 && lane == 0u) {
            const int os = warp;
            const int b = 8 + os * 8;
            const float sum = ((smem[b + 0] + smem[b + 1]) + (smem[b + 2] + smem[b + 3])) +
                              ((smem[b + 4] + smem[b + 5]) + (smem[b + 6] + smem[b + 7]));
            inj_part[(static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * 4u + static_cast<size_t>(os)] = sum;
        }
    }

    const int blk = s * 8 + warp;
    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    float* s_bm_ptr = x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(m);
    fwht256_quant_warp_store(nf, blk_k0, lane, x_q + stream_off, s_bm_ptr, nullptr);
}

// FUSED 512-thread (2-3 CTAs/SM = 100% SM occupancy on Blackwell!) 1-CTA-per-token HC Read on BF16 Residual!
//   - Preloads `R_bf16` into registers before `br_out` / `moe_combine` (overlaps memory latency!).
//   - When `COMB`: fuses `moe_combine_bf16_out_gather` directly into `sh_bo[2048]` via 8-byte `uint2` coalesced loads!
//   - Computes exact 0-ULP `inj_out [M, 4]` directly inside the CTA (eliminates all 81 `hc_inj_finalize` launches!).
// Grid: (M, 1, 1), Block: (512, 1, 1).
template <bool COMB>
__device__ __forceinline__ void hint_hc_read_rbf16_1024_impl(
    uint16_t* __restrict__ R_bf16,            // [M, 4, 2048] bf16
    const uint16_t* __restrict__ br_out_bf16, // [M, 2048] bf16 (when !COMB) or nullptr
    const float* __restrict__ inj_in,         // [M, 4] f32 or nullptr
    const uint16_t* __restrict__ nw,          // [4 * 2048] bf16
    const uint16_t* __restrict__ w_inj,       // [4, 8192] bf16 or nullptr
    float* __restrict__ inv_rms_out,          // [M, 4] f32
    int8_t* __restrict__ x_q,                 // [M, 8192] i8
    float* __restrict__ x_s_bm,               // [32, M] f32
    float* __restrict__ inj_out,              // [M, 4] f32 or nullptr (may alias inj_in!)
    const uint16_t* __restrict__ routed,      // [num_pairs, 2048] bf16 (when COMB)
    const float* __restrict__ exp_wts,        // [M, K_top] f32 (when COMB)
    const int32_t* __restrict__ tok_to_sorted,// [M, K_top] i32 (when COMB)
    const uint16_t* __restrict__ shared,      // [M, 2048] bf16 (when COMB)
    const float* __restrict__ sg_logit,       // [M] f32 (when COMB)
    int M,
    int K_top,
    float eps,
    float inv_hc,
    int delta_one
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int s = tid >> 7;             // 0..3 HC stream (128 threads / 4 warps per stream)
    const int ltid = tid & 127;         // 0..127 within stream
    const int warp = ltid >> 5;         // 0..3 within stream
    const int wg = tid >> 5;            // 0..15 global warp
    const uint32_t lane = tid & 31u;
    const int d0 = (warp * 2) * 256 + static_cast<int>(lane) * 8;
    const int d1 = (warp * 2 + 1) * 256 + static_cast<int>(lane) * 8;
    const size_t stream_base = (static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * 2048u;
    const size_t w_base = static_cast<size_t>(s) * 2048u;

    // Preload BOTH `R_bf16` blocks and `inj_in` into registers FIRST!
    const uint4 ur0 = *reinterpret_cast<const uint4*>(R_bf16 + stream_base + static_cast<size_t>(d0));
    const uint4 ur1 = *reinterpret_cast<const uint4*>(R_bf16 + stream_base + static_cast<size_t>(d1));
    const bool do_write = (COMB || br_out_bf16 != nullptr) && (inj_in != nullptr);
    const float inj_val = do_write ? inj_in[static_cast<size_t>(m) * 4u + static_cast<size_t>(s)] : 0.0f;

    __shared__ __align__(16) uint16_t sh_bo[2048];
    __shared__ float sh_ss[32];
    __shared__ float sh_ir[4];
    __shared__ float sh_d[4][32];

    if constexpr (COMB) {
        // All 512 threads combine 2048 BF16 outputs (4 elems = uint2 = 8B coalesced per thread!).
        const float sg = sigmoid_f32(sg_logit[m]);
        const size_t tk_base = static_cast<size_t>(m) * static_cast<size_t>(K_top);
        uint2 raw[8];
        float wv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < K_top) {
                wv[k] = exp_wts[tk_base + k];
                const int srow = tok_to_sorted[tk_base + k];
                raw[k] = reinterpret_cast<const uint2*>(routed + static_cast<size_t>(srow) * 2048u)[tid];
            } else {
                wv[k] = 0.0f;
                raw[k] = make_uint2(0u, 0u);
            }
        }
        const uint2 shw = reinterpret_cast<const uint2*>(shared + static_cast<size_t>(m) * 2048u)[tid];
        float a0 = sg * bf16_bits_to_f32(static_cast<uint16_t>(shw.x & 0xFFFFu));
        float a1 = sg * bf16_bits_to_f32(static_cast<uint16_t>(shw.x >> 16));
        float a2 = sg * bf16_bits_to_f32(static_cast<uint16_t>(shw.y & 0xFFFFu));
        float a3 = sg * bf16_bits_to_f32(static_cast<uint16_t>(shw.y >> 16));
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < K_top) {
                a0 = fmaf(wv[k], bf16_bits_to_f32(static_cast<uint16_t>(raw[k].x & 0xFFFFu)), a0);
                a1 = fmaf(wv[k], bf16_bits_to_f32(static_cast<uint16_t>(raw[k].x >> 16)), a1);
                a2 = fmaf(wv[k], bf16_bits_to_f32(static_cast<uint16_t>(raw[k].y & 0xFFFFu)), a2);
                a3 = fmaf(wv[k], bf16_bits_to_f32(static_cast<uint16_t>(raw[k].y >> 16)), a3);
            }
        }
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(a0, a1);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(a2, a3);
        reinterpret_cast<uint2*>(sh_bo)[tid] = make_uint2(*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1));
        __syncthreads();
    } else if (do_write) {
        if (tid < 256) {
            *reinterpret_cast<uint4*>(sh_bo + tid * 8) =
                *reinterpret_cast<const uint4*>(br_out_bf16 + static_cast<size_t>(m) * 2048u + tid * 8);
        }
        __syncthreads();
    }

    float x0[8], x1[8];
    unpack_bf16x8(ur0, x0);
    unpack_bf16x8(ur1, x1);

    if (do_write) {
        float b0[8], b1[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(sh_bo + d0), b0);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(sh_bo + d1), b1);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            x0[r] = fmaf(b0[r], inj_val, x0[r]);
            x1[r] = fmaf(b1[r], inj_val, x1[r]);
        }
        const uint4 r0_pk = pack_bf16x8(x0);
        const uint4 r1_pk = pack_bf16x8(x1);
        *reinterpret_cast<uint4*>(R_bf16 + stream_base + static_cast<size_t>(d0)) = r0_pk;
        *reinterpret_cast<uint4*>(R_bf16 + stream_base + static_cast<size_t>(d1)) = r1_pk;
        unpack_bf16x8(r0_pk, x0);
        unpack_bf16x8(r1_pk, x1);
    }

    float ss0 = 0.0f, ss1 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        ss0 = fmaf(x0[r], x0[r], ss0);
        ss1 = fmaf(x1[r], x1[r], ss1);
    }
    const float r0 = warp_reduce_sum(ss0);
    const float r1 = warp_reduce_sum(ss1);
    if (lane == 0u) {
        sh_ss[s * 8 + warp * 2 + 0] = r0;
        sh_ss[s * 8 + warp * 2 + 1] = r1;
    }
    __syncthreads();

    if (wg < 4) {
        float v = (lane < 8u) ? sh_ss[wg * 8 + lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0u) {
            const float ir = ieee_rsqrt_rn(v / 2048.0f + eps);
            sh_ir[wg] = ir;
            inv_rms_out[static_cast<size_t>(m) * 4u + static_cast<size_t>(wg)] = ir;
        }
    }
    __syncthreads();
    const float inv_rms = sh_ir[s];

    const float d1_val = delta_one ? 1.0f : 0.0f;
    float nw0[8], nw1[8], nf0[8], nf1[8];
    unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(nw + w_base + static_cast<size_t>(d0))), nw0);
    unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(nw + w_base + static_cast<size_t>(d1))), nw1);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        nf0[r] = x0[r] * inv_rms * (nw0[r] + d1_val);
        nf1[r] = x1[r] * inv_rms * (nw1[r] + d1_val);
    }

    if (w_inj != nullptr && inj_out != nullptr) {
        #pragma unroll
        for (int os = 0; os < 4; ++os) {
            float wi0[8], wi1[8];
            unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(w_inj + static_cast<size_t>(os) * 8192u + w_base + static_cast<size_t>(d0))), wi0);
            unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(w_inj + static_cast<size_t>(os) * 8192u + w_base + static_cast<size_t>(d1))), wi1);
            float dot0 = 0.0f, dot1 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                dot0 = fmaf(nf0[r], wi0[r], dot0);
                dot1 = fmaf(nf1[r], wi1[r], dot1);
            }
            dot0 = warp_reduce_sum(dot0);
            dot1 = warp_reduce_sum(dot1);
            if (lane == 0u) {
                sh_d[os][s * 8 + warp * 2 + 0] = dot0;
                sh_d[os][s * 8 + warp * 2 + 1] = dot1;
            }
        }
        __syncthreads();
        if (wg < 4 && lane == 0u) {
            const int os = wg;
            float ssum[4];
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int b = st * 8;
                ssum[st] = ((sh_d[os][b + 0] + sh_d[os][b + 1]) + (sh_d[os][b + 2] + sh_d[os][b + 3])) +
                           ((sh_d[os][b + 4] + sh_d[os][b + 5]) + (sh_d[os][b + 6] + sh_d[os][b + 7]));
            }
            const float total = (ssum[0] + ssum[1]) + (ssum[2] + ssum[3]);
            inj_out[static_cast<size_t>(m) * 4u + static_cast<size_t>(os)] = 2.0f * sigmoid_f32(total * inv_hc);
        }
    }

    const int blk0 = s * 8 + warp * 2;
    const int blk1 = blk0 + 1;
    fwht256_quant_warp_store(nf0, static_cast<uint32_t>(blk0) << 8, lane,
                             x_q + stream_base + static_cast<size_t>(d0),
                             x_s_bm + static_cast<size_t>(blk0) * static_cast<size_t>(M) + static_cast<size_t>(m),
                             nullptr);
    fwht256_quant_warp_store(nf1, static_cast<uint32_t>(blk1) << 8, lane,
                             x_q + stream_base + static_cast<size_t>(d1),
                             x_s_bm + static_cast<size_t>(blk1) * static_cast<size_t>(M) + static_cast<size_t>(m),
                             nullptr);
}

extern "C" __global__ void __launch_bounds__(512, 2) hint_hc_read_rbf16_1024_kernel(
    uint16_t* __restrict__ R_bf16,
    const uint16_t* __restrict__ br_out_bf16,
    const float* __restrict__ inj_in,
    const uint16_t* __restrict__ nw,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ inv_rms_out,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_s_bm,
    float* __restrict__ inj_out,
    int M,
    float eps,
    float inv_hc,
    int delta_one
) {
    hint_hc_read_rbf16_1024_impl<false>(
        R_bf16, br_out_bf16, inj_in, nw, w_inj, inv_rms_out, x_q, x_s_bm, inj_out,
        nullptr, nullptr, nullptr, nullptr, nullptr, M, 0, eps, inv_hc, delta_one);
}

extern "C" __global__ void __launch_bounds__(512, 2) hint_moe_combine_hc_read_rbf16_1024_kernel(
    uint16_t* __restrict__ R_bf16,
    const float* __restrict__ inj_in,
    const uint16_t* __restrict__ nw,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ inv_rms_out,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_s_bm,
    float* __restrict__ inj_out,
    const uint16_t* __restrict__ routed,
    const float* __restrict__ exp_wts,
    const int32_t* __restrict__ tok_to_sorted,
    const uint16_t* __restrict__ shared,
    const float* __restrict__ sg_logit,
    int M,
    int K_top,
    float eps,
    float inv_hc,
    int delta_one
) {
    hint_hc_read_rbf16_1024_impl<true>(
        R_bf16, nullptr, inj_in, nw, w_inj, inv_rms_out, x_q, x_s_bm, inj_out,
        routed, exp_wts, tok_to_sorted, shared, sg_logit, M, K_top, eps, inv_hc, delta_one);
}

// FUSED HC Stream Mix reading `R_bf16` + `inv_rms` + `nw` directly (ZERO `n_flat` buffer!) + FWHT quant!
// Grid: (8, (M + 3) / 4, 1), Block: (32, 4, 1).
extern "C" __global__ void hint_hc_mix_fwht_rbf16_kernel(
    const uint16_t* __restrict__ up_bf16, // [M, 4, 2048] bf16
    const uint16_t* __restrict__ R_bf16,  // [M, 4, 2048] bf16
    const float* __restrict__ inv_rms,    // [M, 4] f32
    const uint16_t* __restrict__ nw,      // [4 * 2048] bf16
    float* __restrict__ mixed_f32,        // [M, 2048] f32 or nullptr
    uint16_t* __restrict__ mixed_bf16,    // [M, 2048] bf16 or nullptr
    int8_t* __restrict__ x_q,             // [M, 2048] i8 or nullptr
    float* __restrict__ x_s_bm,           // [8, M] f32 or nullptr
    float* __restrict__ x_s_rm,           // [M, 8] f32 or nullptr
    int M,
    float inv_hc,
    int delta_one
) {
    const int blk = static_cast<int>(blockIdx.x); // 0..7
    const int warp = static_cast<int>(threadIdx.y);
    const uint32_t lane = threadIdx.x;
    const int m = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + warp;
    if (blk >= 8 || m >= M) return;

    const int d0 = blk * 256 + static_cast<int>(lane) * 8;
    const float d1 = delta_one ? 1.0f : 0.0f;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t off = (static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * 2048u + static_cast<size_t>(d0);
        const size_t w_off = static_cast<size_t>(s) * 2048u + static_cast<size_t>(d0);
        const float ir = inv_rms[static_cast<size_t>(m) * 4u + static_cast<size_t>(s)];
        float u[8], rv[8], nwv[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(up_bf16 + off), u);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(R_bf16 + off), rv);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(nw + w_off), nwv);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float nf = rv[r] * ir * (nwv[r] + d1);
            acc[r] = fmaf(sigmoid_f32(u[r]) * nf, inv_hc, acc[r]);
        }
    }

    const size_t m_off = static_cast<size_t>(m) * 2048u + static_cast<size_t>(d0);
    if (mixed_f32 != nullptr) {
        *reinterpret_cast<float4*>(mixed_f32 + m_off)      = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(mixed_f32 + m_off + 4u) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    if (mixed_bf16 != nullptr) {
        *reinterpret_cast<uint4*>(mixed_bf16 + m_off) = pack_bf16x8(acc);
    }
    if (x_q != nullptr) {
        const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
        float* s_bm_ptr = (x_s_bm != nullptr) ? (x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(m)) : nullptr;
        float* s_rm_ptr = (x_s_rm != nullptr) ? (x_s_rm + static_cast<size_t>(m) * 8u + static_cast<size_t>(blk)) : nullptr;
        fwht256_quant_warp_store(acc, blk_k0, lane, x_q + m_off, s_bm_ptr, s_rm_ptr);
    }
}

// MoE combine from BF16 routed `[M, K_top, H]` + BF16 shared `[M, H]` -> BF16 `out_bf16 [M, H]`.
// Grid: ((M * (H / 8) + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_moe_combine_bf16_out_kernel(
    const uint16_t* __restrict__ routed, // [M, K_top, H] bf16
    const float* __restrict__ wts,       // [M, K_top] f32
    const uint16_t* __restrict__ shared, // [M, H] bf16
    const float* __restrict__ sg_logit,  // [M] f32
    uint16_t* __restrict__ out_bf16,     // [M, H] bf16
    int M,
    int H,
    int K_top
) {
    const size_t idx8 = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t h8 = static_cast<size_t>(H >> 3);
    const size_t total8 = static_cast<size_t>(M) * h8;
    if (idx8 >= total8) return;
    const size_t m = idx8 / h8;
    const size_t d0 = (idx8 - m * h8) << 3;
    const size_t base = m * static_cast<size_t>(H) + d0;

    const float sg = sigmoid_f32(sg_logit[m]);
    float sv[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(shared + base), sv);
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = sg * sv[r];

    const float* w_row = wts + m * static_cast<size_t>(K_top);
    const uint16_t* r_base = routed + m * static_cast<size_t>(K_top) * static_cast<size_t>(H) + d0;
    for (int k = 0; k < K_top; ++k) {
        const float w = w_row[k];
        float rv[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(r_base + static_cast<size_t>(k) * static_cast<size_t>(H)), rv);
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = fmaf(w, rv[r], acc[r]);
    }
    *reinterpret_cast<uint4*>(out_bf16 + base) = pack_bf16x8(acc);
}

// Layer-1 PLE gate + norm operating directly on `R_bf16 [M, 4, 2048]`.
// Grid: (4, M, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_ple_gate_gv_norm_rbf16_kernel(
    const uint16_t* __restrict__ R_bf16,      // [M, 4, 2048] bf16
    const float* __restrict__ key_raw,        // [M, 4, 2048] f32
    const float* __restrict__ val,            // [M, 2048] f32
    const uint16_t* __restrict__ norm_key,    // [4, 2048] bf16
    const uint16_t* __restrict__ norm_query,  // [4, 2048] bf16
    const uint16_t* __restrict__ norm_conv,   // [4, 2048] bf16
    float* __restrict__ gv_out,               // [M, 4, 2048] f32
    float* __restrict__ gvn_out,              // [M, 4, 2048] f32
    int M, int H, int HC, float eps, int delta_one
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (s >= HC || m >= M) return;

    __shared__ float s_w[8];
    const size_t stream_base = (static_cast<size_t>(m) * static_cast<size_t>(HC) + static_cast<size_t>(s)) * static_cast<size_t>(H);
    const size_t w_base = static_cast<size_t>(s) * static_cast<size_t>(H);
    const float d1 = delta_one ? 1.0f : 0.0f;

    float k_ss = 0.0f, q_ss = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float kv = key_raw[stream_base + static_cast<size_t>(d)];
        const float qv = load_bf16(R_bf16, stream_base + static_cast<size_t>(d));
        k_ss = fmaf(kv, kv, k_ss);
        q_ss = fmaf(qv, qv, q_ss);
    }
    k_ss = warp_reduce_sum(k_ss);
    if ((tid & 31) == 0) s_w[tid >> 5] = k_ss;
    __syncthreads();
    const float k_inv = ieee_rsqrt_rn(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7])) / static_cast<float>(H) + eps);
    __syncthreads();

    q_ss = warp_reduce_sum(q_ss);
    if ((tid & 31) == 0) s_w[tid >> 5] = q_ss;
    __syncthreads();
    const float q_inv = ieee_rsqrt_rn(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7])) / static_cast<float>(H) + eps);
    __syncthreads();

    float dot = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float kv = key_raw[stream_base + static_cast<size_t>(d)] * k_inv * (load_bf16(norm_key, w_base + static_cast<size_t>(d)) + d1);
        const float qv = load_bf16(R_bf16, stream_base + static_cast<size_t>(d)) * q_inv * (load_bf16(norm_query, w_base + static_cast<size_t>(d)) + d1);
        dot = fmaf(kv, qv, dot);
    }
    dot = warp_reduce_sum(dot);
    if ((tid & 31) == 0) s_w[tid >> 5] = dot;
    __syncthreads();
    const float vd = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7]);
    const float g_sc = vd * ieee_rsqrt_rn(static_cast<float>(H));
    const float g_abs = fabsf(g_sc);
    const float g_sqrt = sqrtf(fmaxf(g_abs, 1.0e-6f));
    const float g_sign = (g_sc > 0.0f) ? 1.0f : ((g_sc < 0.0f) ? -1.0f : 0.0f);
    const float gate = sigmoid_f32(g_sqrt * g_sign);
    __syncthreads();

    float gv_ss = 0.0f;
    const float* v_row = val + static_cast<size_t>(m) * static_cast<size_t>(H);
    for (int d = tid; d < H; d += 256) {
        const float gv = gate * v_row[d];
        gv_out[stream_base + static_cast<size_t>(d)] = gv;
        gv_ss = fmaf(gv, gv, gv_ss);
    }
    gv_ss = warp_reduce_sum(gv_ss);
    if ((tid & 31) == 0) s_w[tid >> 5] = gv_ss;
    __syncthreads();
    const float gv_inv = ieee_rsqrt_rn(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7])) / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += 256) {
        const float gv = gv_out[stream_base + static_cast<size_t>(d)];
        gvn_out[stream_base + static_cast<size_t>(d)] = gv * gv_inv * (load_bf16(norm_conv, w_base + static_cast<size_t>(d)) + d1);
    }
}

// Parallel Dilated Causal Conv1D + SiLU + residual add directly onto `R_bf16 [M, CH]`.
// Grid: ((CH + 255) / 256, M, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_ple_dilated_conv_add_par_rbf16_kernel(
    uint16_t* __restrict__ R_bf16,        // [M, CH] bf16
    const float* __restrict__ gv,         // [M, CH]
    const float* __restrict__ gvn,        // [M, CH]
    const uint16_t* __restrict__ conv_w,  // [CH, 4] bf16
    const float* __restrict__ conv_hist,  // [9, CH]
    int M,
    int CH
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (ch >= CH || t >= M) return;

    const size_t cw = static_cast<size_t>(ch) * 4u;
    const float w0 = load_bf16(conv_w, cw + 0u);
    const float w1 = load_bf16(conv_w, cw + 1u);
    const float w2 = load_bf16(conv_w, cw + 2u);
    const float w3 = load_bf16(conv_w, cw + 3u);

    auto tap = [&](int tt) -> float {
        if (tt >= 0) return gvn[static_cast<size_t>(tt) * static_cast<size_t>(CH) + static_cast<size_t>(ch)];
        return conv_hist[static_cast<size_t>(9 + tt) * static_cast<size_t>(CH) + static_cast<size_t>(ch)];
    };

    const size_t off = static_cast<size_t>(t) * static_cast<size_t>(CH) + static_cast<size_t>(ch);
    float acc = w0 * tap(t - 9);
    acc = fmaf(w1, tap(t - 6), acc);
    acc = fmaf(w2, tap(t - 3), acc);
    acc = fmaf(w3, gvn[off], acc);
    const float updated = load_bf16(R_bf16, off) + gv[off] + silu_f32(acc);
    R_bf16[off] = f32_to_bf16_bits_rne(updated);
}

// ============================================================================
// 12. Parallel 64-CTA MoE Tile Planner + Contiguous-Down Gather Combine!
// ============================================================================

// Stage 1: 64-CTA parallel expert histogram (`hist_64 [64, 256]`).
// Grid: (64, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_moe_hist_64_kernel(
    const int32_t* __restrict__ expert_ids, // [num_pairs]
    int32_t* __restrict__ hist_64,          // [64, 256]
    int num_pairs,
    int E
) {
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t c[256];
    c[tid] = 0;
    __syncthreads();

    const int chunk = (num_pairs + 63) >> 6;
    const int p0 = blk * chunk;
    const int p1 = (p0 + chunk < num_pairs) ? (p0 + chunk) : num_pairs;
    for (int p = p0 + tid; p < p1; p += 256) {
        const int e = expert_ids[p];
        if (e >= 0 && e < E) atomicAdd(&c[e], 1);
    }
    __syncthreads();
    hist_64[blk * 256 + tid] = c[tid];
}

// Stage 2: 1-CTA prefix scan of `hist_64 [64, 256]` + emit `tile_expert/start/count` (BM=128).
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_moe_scan_tiles_128_kernel(
    int32_t* __restrict__ hist_64,          // [64, 256] (in: counts -> out: per-block write offsets!)
    int32_t* __restrict__ tile_expert,      // [max_tiles]
    int32_t* __restrict__ tile_start,       // [max_tiles]
    int32_t* __restrict__ tile_count,       // [max_tiles]
    int32_t* __restrict__ num_tiles_out,    // [1]
    int E,
    int max_tiles
) {
    const int e = static_cast<int>(threadIdx.x);
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    __shared__ int32_t s_toff[256];
    __shared__ int32_t s_tot_tiles;

    int sum = 0;
    if (e < E) {
        for (int b = 0; b < 64; ++b) {
            const int v = hist_64[b * 256 + e];
            hist_64[b * 256 + e] = sum;
            sum += v;
        }
    }
    s_cnt[e] = sum;
    __syncthreads();

    if (e == 0) {
        int off = 0, toff = 0;
        for (int i = 0; i < E; ++i) {
            const int c = s_cnt[i];
            s_off[i] = off;
            s_toff[i] = toff;
            off += c;
            toff += (c + 127) >> 7;
        }
        s_tot_tiles = toff;
        if (num_tiles_out != nullptr) num_tiles_out[0] = toff;
    }
    __syncthreads();

    if (e < E) {
        const int base = s_off[e];
        for (int b = 0; b < 64; ++b) hist_64[b * 256 + e] += base;
        const int c = s_cnt[e];
        const int tb = s_toff[e];
        const int nt = (c + 127) >> 7;
        for (int ti = 0; ti < nt; ++ti) {
            const int rem = c - ti * 128;
            tile_expert[tb + ti] = e;
            tile_start[tb + ti] = base + ti * 128;
            tile_count[tb + ti] = (rem < 128) ? rem : 128;
        }
    }
    const int tot = s_tot_tiles;
    for (int t = tot + e; t < max_tiles; t += 256) {
        tile_expert[t] = -1;
        tile_start[t] = 0;
        tile_count[t] = 0;
    }
}

// Stage 2b: BM=64 tile scan for 2-CTA/SM `hint_moe_gemm_tc64m` (halves per-expert tile padding waste!).
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_moe_scan_tiles_64_kernel(
    int32_t* __restrict__ hist_64,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ num_tiles_out,
    int E,
    int max_tiles
) {
    const int e = static_cast<int>(threadIdx.x);
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    __shared__ int32_t s_toff[256];
    __shared__ int32_t s_tot_tiles;

    int sum = 0;
    if (e < E) {
        for (int b = 0; b < 64; ++b) {
            const int v = hist_64[b * 256 + e];
            hist_64[b * 256 + e] = sum;
            sum += v;
        }
    }
    s_cnt[e] = sum;
    __syncthreads();

    if (e == 0) {
        int off = 0, toff = 0;
        for (int i = 0; i < E; ++i) {
            const int c = s_cnt[i];
            s_off[i] = off;
            s_toff[i] = toff;
            off += c;
            toff += (c + 63) >> 6;
        }
        s_tot_tiles = toff;
        if (num_tiles_out != nullptr) num_tiles_out[0] = toff;
    }
    __syncthreads();

    if (e < E) {
        const int base = s_off[e];
        for (int b = 0; b < 64; ++b) hist_64[b * 256 + e] += base;
        const int c = s_cnt[e];
        const int tb = s_toff[e];
        const int nt = (c + 63) >> 6;
        for (int ti = 0; ti < nt; ++ti) {
            const int rem = c - ti * 64;
            tile_expert[tb + ti] = e;
            tile_start[tb + ti] = base + ti * 64;
            tile_count[tb + ti] = (rem < 64) ? rem : 64;
        }
    }
    const int tot = s_tot_tiles;
    for (int t = tot + e; t < max_tiles; t += 256) {
        tile_expert[t] = -1;
        tile_start[t] = 0;
        tile_count[t] = 0;
    }
}

// Stage 3: 64-CTA parallel scatter writing `sorted_x_rows[dst]` AND `tok_to_sorted[p] = dst`!
// Grid: (64, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_moe_scatter_64_kernel(
    const int32_t* __restrict__ expert_ids,  // [num_pairs]
    const int32_t* __restrict__ hist_64,     // [64, 256] (per-block write offsets)
    int32_t* __restrict__ sorted_x_rows,     // [num_pairs]
    int32_t* __restrict__ tok_to_sorted,     // [num_pairs] (inverse map for contiguous down_proj!)
    int num_pairs,
    int K_top,
    int E
) {
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t pos[256];
    pos[tid] = hist_64[blk * 256 + tid];
    __syncthreads();

    const int chunk = (num_pairs + 63) >> 6;
    const int p0 = blk * chunk;
    const int p1 = (p0 + chunk < num_pairs) ? (p0 + chunk) : num_pairs;
    for (int p = p0 + tid; p < p1; p += 256) {
        const int e = expert_ids[p];
        if (e >= 0 && e < E) {
            const int dst = atomicAdd(&pos[e], 1);
            sorted_x_rows[dst] = p / K_top;
            tok_to_sorted[p] = dst;
        }
    }
}

// MoE combine gathering directly from CONTIGUOUS expert-sorted `routed [num_pairs, H]` via `tok_to_sorted [M, K_top]`!
// Grid: ((M * (H / 8) + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_moe_combine_bf16_out_gather_kernel(
    const uint16_t* __restrict__ routed,       // [num_pairs, H] bf16 (expert-sorted contiguous!)
    const float* __restrict__ wts,             // [M, K_top] f32
    const int32_t* __restrict__ tok_to_sorted, // [M, K_top] i32
    const uint16_t* __restrict__ shared,       // [M, H] bf16
    const float* __restrict__ sg_logit,        // [M] f32
    uint16_t* __restrict__ out_bf16,           // [M, H] bf16
    int M,
    int H,
    int K_top
) {
    const size_t idx8 = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t h8 = static_cast<size_t>(H >> 3);
    const size_t total8 = static_cast<size_t>(M) * h8;
    if (idx8 >= total8) return;
    const size_t m = idx8 / h8;
    const size_t d0 = (idx8 - m * h8) << 3;
    const size_t base = m * static_cast<size_t>(H) + d0;

    const float sg = sigmoid_f32(sg_logit[m]);
    float sv[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(shared + base), sv);
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = sg * sv[r];

    const size_t tk_base = m * static_cast<size_t>(K_top);
    for (int k = 0; k < K_top; ++k) {
        const float w = wts[tk_base + k];
        const int srow = tok_to_sorted[tk_base + k];
        float rv[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(routed + static_cast<size_t>(srow) * static_cast<size_t>(H) + d0), rv);
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = fmaf(w, rv[r], acc[r]);
    }
    *reinterpret_cast<uint4*>(out_bf16 + base) = pack_bf16x8(acc);
}

// ============================================================================
// 11. Speculative Verify (`M = 1..8`) & Commit Helpers
// ============================================================================

// FUSED GDN Output RMSNorm + Un-permute Basalt [2, 16] -> SafeTensors [16, 2] + Sigmoid(z) + H256 FWHT Quant (FP32 inputs)!
// Bridges Basalt `gdn_window` (`rec_split_seg_kernel` FP32 `y_in`) + `hint_dense_gemv` FP32 `z_in`
// directly into `hint_dense_gemv(out_proj)` for `M = 1..8` decode/verify.
// Grid: (16, (M + 3) / 4, 1), Block: (32, 4, 1).
extern "C" __global__ void hint_gdn_out_norm_fwht_f32_kernel(
    const float* __restrict__ y_in,        // [M, 4096] f32 (Basalt [2, 16] V-head order)
    const float* __restrict__ z_in,        // [M, 4096] f32 (SafeTensors [16, 2] V-head order)
    const float* __restrict__ norm_w_f32,  // [128] f32
    int8_t* __restrict__ x_q,              // [M, 4096] i8
    float* __restrict__ x_s_bm,            // [16, M] f32
    int M,
    float eps
) {
    const int blk = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const uint32_t lane = threadIdx.x;
    const int m = static_cast<int>(blockIdx.y) * 4 + warp;
    if (blk >= 16 || m >= M) return;

    pdl_wait();
    const int sub_h = static_cast<int>(lane >> 4);
    const int hv = blk * 2 + sub_h;
    const int basalt_hv = ((hv & 1) * 16) + (hv >> 1);
    const int j0 = static_cast<int>(lane & 15u) * 8;

    const size_t in_off = (static_cast<size_t>(m) * 32u + static_cast<size_t>(basalt_hv)) * 128u + static_cast<size_t>(j0);
    const size_t z_off  = (static_cast<size_t>(m) * 32u + static_cast<size_t>(hv)) * 128u + static_cast<size_t>(j0);

    const float4 ya = *reinterpret_cast<const float4*>(y_in + in_off);
    const float4 yb = *reinterpret_cast<const float4*>(y_in + in_off + 4);
    const float4 za = *reinterpret_cast<const float4*>(z_in + z_off);
    const float4 zb = *reinterpret_cast<const float4*>(z_in + z_off + 4);
    const float4 nwa = *reinterpret_cast<const float4*>(norm_w_f32 + j0);
    const float4 nwb = *reinterpret_cast<const float4*>(norm_w_f32 + j0 + 4);

    const float yv[8] = { ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w };
    const float zv[8] = { za.x, za.y, za.z, za.w, zb.x, zb.y, zb.z, zb.w };
    const float nw[8] = { nwa.x, nwa.y, nwa.z, nwa.w, nwb.x, nwb.y, nwb.z, nwb.w };

    float ss = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) ss = fmaf(yv[r], yv[r], ss);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const float inv = ieee_rsqrt_rn(ss / 128.0f + eps);

    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = (yv[r] * inv * nw[r]) * sigmoid_f32(zv[r]);

    pdl_trigger();
    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    const size_t dst_off = static_cast<size_t>(m) * 4096u + static_cast<size_t>(blk_k0) + lane * 8u;
    float* s_bm_ptr = x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(m);
    fwht256_quant_warp_store(v, blk_k0, lane, x_q + dst_off, s_bm_ptr, nullptr);
}

// Read-only (or in-place when `in_place != 0`) PLE dilated causal Conv1D for speculative verify `M = 1..8`.
// Writes per-step 9-slot history snapshots into `conv_hist_snap [M, 9, CH]` so `commitWindow` can restore
// `conv_hist` to step `n_keep - 1` cleanly without re-running PLE conv.
// Grid: ((CH + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_ple_dilated_conv_add_verify_f32_kernel(
    float* __restrict__ R,                // [M, CH]
    const float* __restrict__ gv,         // [M, CH]
    const float* __restrict__ gvn,        // [M, CH]
    const uint16_t* __restrict__ conv_w,  // [CH, 4] bf16
    float* __restrict__ conv_hist,        // [9, CH]
    float* __restrict__ conv_hist_snap,   // [M, 9, CH] or nullptr
    int M,
    int CH,
    int in_place
) {
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (ch >= CH) return;
    pdl_wait();
    const float w0 = load_bf16(conv_w, static_cast<size_t>(ch) * 4u + 0u);
    const float w1 = load_bf16(conv_w, static_cast<size_t>(ch) * 4u + 1u);
    const float w2 = load_bf16(conv_w, static_cast<size_t>(ch) * 4u + 2u);
    const float w3 = load_bf16(conv_w, static_cast<size_t>(ch) * 4u + 3u);

    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        h[i] = conv_hist[static_cast<size_t>(i) * static_cast<size_t>(CH) + static_cast<size_t>(ch)];
    }

    const size_t snap_stride = 9u * static_cast<size_t>(CH);
    for (int t = 0; t < M; ++t) {
        const size_t off = static_cast<size_t>(t) * static_cast<size_t>(CH) + static_cast<size_t>(ch);
        const float x_cur = gvn[off];
        float acc = w0 * h[0];
        acc = fmaf(w1, h[3], acc);
        acc = fmaf(w2, h[6], acc);
        acc = fmaf(w3, x_cur, acc);
        R[off] += gv[off] + silu_f32(acc);

        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = x_cur;

        if (conv_hist_snap != nullptr) {
            float* snap_t = conv_hist_snap + static_cast<size_t>(t) * snap_stride;
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                snap_t[static_cast<size_t>(i) * static_cast<size_t>(CH) + static_cast<size_t>(ch)] = h[i];
            }
        }
    }

    if (in_place != 0) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            conv_hist[static_cast<size_t>(i) * static_cast<size_t>(CH) + static_cast<size_t>(ch)] = h[i];
        }
    }
    pdl_trigger();
}

// Indexed FP32 vector copy for commit graph (e.g., `ple_conv_hist <- ple_conv_hist_snap[*idx_ptr]`).
// Grid: (64, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_copy_indexed_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int64_t stride_elems,
    const int32_t* __restrict__ idx_ptr,
    int64_t n_elems
) {
    const int idx = idx_ptr[0];
    if (idx < 0) return;
    const float* s = src + static_cast<size_t>(idx) * static_cast<size_t>(stride_elems);
    const int64_t n4 = n_elems >> 2;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    const int64_t step = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4* s4 = reinterpret_cast<const float4*>(s);
    for (int64_t i = tid; i < n4; i += step) {
        d4[i] = s4[i];
    }
}

// Wave 8 FUSED MoE combine + HC write + per-stream RMSNorm + BF16 n_flat + in-register FWHT quant + w_inj partial dot!
// Eliminates 38/40 `moe_combine` launches + 76 PDL transitions + `d_br` DRAM round-trip in decode!
// Grid: (HC=4, M, 1), Block: (256, 1, 1).
extern "C" __global__ void hint_moe_combine_hc_write_norm_fwht_inj_bf16_kernel(
    float* __restrict__ R,              // [M, 4, 2048] f32
    const float* __restrict__ routed,   // [M, 8, 2048] f32
    const float* __restrict__ wts,      // [M, 8] f32
    const float* __restrict__ shared,   // [M, 2048] f32
    const float* __restrict__ sg_logit, // [M] f32
    const float* __restrict__ inj_in,   // [M, 4] f32
    const uint16_t* __restrict__ nw,    // [4 * 2048] bf16
    const uint16_t* __restrict__ w_inj, // [4, 8192] bf16 or nullptr
    uint16_t* __restrict__ n_flat_bf16, // [M, 4, 2048] bf16
    int8_t* __restrict__ x_q,           // [M, 8192] i8
    float* __restrict__ x_s_bm,         // [32, M] f32
    float* __restrict__ inj_part,       // [M, 4, 4] f32 or nullptr
    int M,
    float eps,
    int delta_one
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (s >= 4 || m >= M) return;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int d0 = warp * 256 + static_cast<int>(lane) * 8;
    const size_t stream_off = (static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * 2048u + static_cast<size_t>(d0);
    const size_t w_off = static_cast<size_t>(s) * 2048u + static_cast<size_t>(d0);

    pdl_wait();
    float4 xa = *reinterpret_cast<const float4*>(R + stream_off);
    float4 xb = *reinterpret_cast<const float4*>(R + stream_off + 4u);
    float x[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };

    const float sg = sigmoid_f32(sg_logit[m]);
    const float* sh_p = shared + static_cast<size_t>(m) * 2048u + static_cast<size_t>(d0);
    const float4 sa = *reinterpret_cast<const float4*>(sh_p);
    const float4 sb = *reinterpret_cast<const float4*>(sh_p + 4u);
    float bo[8] = { sg * sa.x, sg * sa.y, sg * sa.z, sg * sa.w, sg * sb.x, sg * sb.y, sg * sb.z, sg * sb.w };
    const float* w_row = wts + static_cast<size_t>(m) * 8u;
    const float* r_base = routed + static_cast<size_t>(m) * 8u * 2048u + static_cast<size_t>(d0);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float w = w_row[k];
        const float* rp = r_base + static_cast<size_t>(k) * 2048u;
        const float4 ra = *reinterpret_cast<const float4*>(rp);
        const float4 rb = *reinterpret_cast<const float4*>(rp + 4u);
        bo[0] = fmaf(w, ra.x, bo[0]); bo[1] = fmaf(w, ra.y, bo[1]);
        bo[2] = fmaf(w, ra.z, bo[2]); bo[3] = fmaf(w, ra.w, bo[3]);
        bo[4] = fmaf(w, rb.x, bo[4]); bo[5] = fmaf(w, rb.y, bo[5]);
        bo[6] = fmaf(w, rb.z, bo[6]); bo[7] = fmaf(w, rb.w, bo[7]);
    }

    const float inj_val = inj_in[static_cast<size_t>(m) * 4u + static_cast<size_t>(s)];
    #pragma unroll
    for (int r = 0; r < 8; ++r) x[r] = fmaf(bo[r], inj_val, x[r]);
    *reinterpret_cast<float4*>(R + stream_off)      = make_float4(x[0], x[1], x[2], x[3]);
    *reinterpret_cast<float4*>(R + stream_off + 4u) = make_float4(x[4], x[5], x[6], x[7]);

    float ss = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) ss = fmaf(x[r], x[r], ss);
    ss = warp_reduce_sum(ss);

    __shared__ float smem[32];
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0u) smem[0] = ieee_rsqrt_rn(v / 2048.0f + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    float nw_v[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(nw + w_off), nw_v);
    const float d1 = delta_one ? 1.0f : 0.0f;
    float nf[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) nf[r] = x[r] * inv_rms * (nw_v[r] + d1);
    *reinterpret_cast<uint4*>(n_flat_bf16 + stream_off) = pack_bf16x8(nf);

    if (w_inj != nullptr && inj_part != nullptr) {
        float dots[4];
        #pragma unroll
        for (int os = 0; os < 4; ++os) {
            float wi[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(w_inj + static_cast<size_t>(os) * 8192u + w_off), wi);
            float d = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) d = fmaf(nf[r], wi[r], d);
            dots[os] = warp_reduce_sum(d);
        }
        __syncthreads();
        if (lane == 0u) {
            #pragma unroll
            for (int os = 0; os < 4; ++os) smem[os * 8 + warp] = dots[os];
        }
        __syncthreads();
        if (warp < 4 && lane == 0u) {
            const int os = warp;
            const float sum = ((smem[os * 8 + 0] + smem[os * 8 + 1]) + (smem[os * 8 + 2] + smem[os * 8 + 3])) +
                              ((smem[os * 8 + 4] + smem[os * 8 + 5]) + (smem[os * 8 + 6] + smem[os * 8 + 7]));
            inj_part[(static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * 4u + static_cast<size_t>(os)] = sum;
        }
    }

    pdl_trigger();
    const int blk = s * 8 + warp;
    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    float* s_bm_ptr = x_s_bm + static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(m);
    fwht256_quant_warp_store(nf, blk_k0, lane, x_q + stream_off, s_bm_ptr, nullptr);
}

// Wave 8 FUSED MTP pre-FC RMSNorm + H256 FWHT Quant for BOTH embedding (`blockIdx.x == 0`, H=2048)
// and hidden (`blockIdx.x == 1`, 4x2048) -> disjoint `(emb_xq, emb_xs_bm)` and `(hid_xq, hid_xs_bm)`.
// Eliminates BOTH `fwht256_quant` launches per MTP step AND enables 2-lane `fc_embedding || fc_hidden`!
// Grid: (2, M, 1), Block: (256, 1, 1) (8 warps = 8 blocks of 256 per 2048 row!).
extern "C" __global__ void hint_mtp_pre_fc_norm_fwht_f32_kernel(
    const uint16_t* __restrict__ emb_table,     // [V, 2048] bf16
    const uint16_t* __restrict__ emb_hot,       // [n_hot, 2048] bf16 or nullptr
    const int32_t* __restrict__ next_toks,      // [M]
    const void* __restrict__ R_prev,            // [M, 8192] f32 (r_is_bf16==0) or bf16 (r_is_bf16!=0)
    const uint16_t* __restrict__ norm_emb_w,    // [2048] bf16
    const uint16_t* __restrict__ norm_hid_w,    // [8192] bf16
    int8_t* __restrict__ emb_xq,                // [M, 2048] i8
    float* __restrict__ emb_xs_bm,              // [8, M] f32
    int8_t* __restrict__ hid_xq,                // [M * 4, 2048] i8
    float* __restrict__ hid_xs_bm,              // [8, M * 4] f32
    int M, int n_hot, float eps, int delta_one, int r_is_bf16
) {
    const int kind = (emb_xq == nullptr) ? 1 : static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M || kind > 1) return;

    const int blk = tid >> 5;           // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    const float d1 = delta_one ? 1.0f : 0.0f;
    __shared__ float s_w[8];

    pdl_wait();
    if (kind == 0) {
        const int tok = next_toks[m];
        const uint16_t* src = (emb_hot != nullptr && tok >= 0 && tok < n_hot) ? emb_hot : emb_table;
        const uint4 v4 = (tok >= 0)
            ? *reinterpret_cast<const uint4*>(src + static_cast<size_t>(tok) * 2048u + static_cast<size_t>(tid) * 8u)
            : make_uint4(0u, 0u, 0u, 0u);
        float vals[8];
        unpack_bf16x8(v4, vals);
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(vals[i], vals[i], ss);
        ss = warp_reduce_sum(ss);
        if (lane == 0u) s_w[blk] = ss;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        const float inv = ieee_rsqrt_rn(tot / 2048.0f + eps);
        float wv[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(norm_emb_w + static_cast<size_t>(tid) * 8u), wv);
        float out_v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) out_v[i] = vals[i] * inv * (wv[i] + d1);
        fwht256_quant_warp_store(
            out_v, blk_k0, lane,
            emb_xq + static_cast<size_t>(m) * 2048u + static_cast<size_t>(tid) * 8u,
            emb_xs_bm + static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(m),
            nullptr
        );
        pdl_trigger();
    } else {
        const size_t base = static_cast<size_t>(m) * 8192u;
        float ss = 0.0f;
        float vals[4][8];
        if (r_is_bf16 != 0) {
            const uint16_t* r16 = reinterpret_cast<const uint16_t*>(R_prev) + base;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                unpack_bf16x8(*reinterpret_cast<const uint4*>(r16 + static_cast<size_t>(s) * 2048u + static_cast<size_t>(tid) * 8u), vals[s]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) ss = fmaf(vals[s][i], vals[s][i], ss);
            }
        } else {
            const float* r32 = reinterpret_cast<const float*>(R_prev) + base;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float* rp = r32 + static_cast<size_t>(s) * 2048u + static_cast<size_t>(tid) * 8u;
                const float4 a = *reinterpret_cast<const float4*>(rp);
                const float4 b = *reinterpret_cast<const float4*>(rp + 4);
                vals[s][0] = a.x; vals[s][1] = a.y; vals[s][2] = a.z; vals[s][3] = a.w;
                vals[s][4] = b.x; vals[s][5] = b.y; vals[s][6] = b.z; vals[s][7] = b.w;
                #pragma unroll
                for (int i = 0; i < 8; ++i) ss = fmaf(vals[s][i], vals[s][i], ss);
            }
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0u) s_w[blk] = ss;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        const float inv = ieee_rsqrt_rn(tot / 8192.0f + eps);
        const size_t m_hc = static_cast<size_t>(M) * 4u;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float wv[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(norm_hid_w + static_cast<size_t>(s) * 2048u + static_cast<size_t>(tid) * 8u), wv);
            float out_v[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) out_v[i] = vals[s][i] * inv * (wv[i] + d1);
            const size_t row = static_cast<size_t>(m) * 4u + static_cast<size_t>(s);
            fwht256_quant_warp_store(
                out_v, blk_k0, lane,
                hid_xq + row * 2048u + static_cast<size_t>(tid) * 8u,
                hid_xs_bm + static_cast<size_t>(blk) * m_hc + row,
                nullptr
            );
        }
        pdl_trigger();
    }
}

// ============================================================================
// Wave 10k: Fused QSA Verify/Draft Attention Merge + Gate + H256 FWHT Quant
// ============================================================================
// Eliminates `10` verify + `~6` MTP `hint_fwht256_quant_f32_kernel` launches/rd,
// all unused `attn`/`attn_gated` DRAM round-trips, and Basalt's unused `q8_1_store_fm`!
// Matches Basalt `verify_attn_merge<false>` / `draft_merge` + `hint_fwht256_quant_f32_kernel` 0-ULP!

__device__ __forceinline__ float qsa_v_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float qsa_gate_fast(float x, float raw) {
    float y;
    asm("{\n\t.reg .f32 t, e, d, r;\n\t"
        "mul.ftz.f32 t, %2, 0fBFB8AA3B;\n\t"
        "ex2.approx.ftz.f32 e, t;\n\t"
        "add.ftz.f32 d, e, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 r, d;\n\t"
        "mul.ftz.f32 %0, %1, r;\n\t}"
        : "=f"(y) : "f"(x), "f"(raw));
    return y;
}

__device__ __forceinline__ int qsa_draft_tpc(int n_ids) {
    const int tiles = (n_ids + 63) / 64;
    return tiles >= 256 ? 4 : tiles >= 96 ? 2 : 1;
}

// Grid: (QSA_NH=16, T, 1), Block: (256, 1, 1), Shared: 2 * n_chunks * sizeof(float)
extern "C" __global__ void __launch_bounds__(256) hint_qsa_verify_attn_merge_fwht_f32_kernel(
    const float* __restrict__ scratch,
    const int32_t* __restrict__ steps,
    const float* __restrict__ q_full,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_s_bm,
    int n_kv_heads,
    int n_chunks,
    int64_t stride,
    int n_rows
) {
    constexpr int G = 8;
    constexpr int HD = 256;
    constexpr int VSPAN = 128;
    constexpr int kStepCount = 4;
    constexpr int kStepWidth = 3;
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + n_chunks;
    __shared__ float s_red[8];
    __shared__ __align__(16) float s_gv[HD];

    pdl_wait();
    const int h = static_cast<int>(blockIdx.x);
    const int qi = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const float* part_acc = scratch + static_cast<size_t>(qi) * static_cast<size_t>(stride);
    const float* part_m = part_acc + static_cast<size_t>(n_chunks) * static_cast<size_t>(n_kv_heads) * G * HD;
    const float* part_l = part_m + static_cast<size_t>(n_chunks) * static_cast<size_t>(n_kv_heads) * G;
    const int n_ids = __ldg(steps + static_cast<size_t>(qi) * kStepCount + kStepWidth);
    const int nc = min(n_chunks, (n_ids + VSPAN - 1) / VSPAN);
    const int kvh = h / G;
    const int hl = h % G;

    float mx = -INFINITY;
    for (int c = d; c < nc; c += 256) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        const float l = part_l[slot * G + hl];
        s_w[c] = m;
        s_l[c] = l;
        if (l > 0.0f) mx = fmaxf(mx, m);
    }
    constexpr int PRE = 18;
    const float* pa = part_acc + (static_cast<size_t>(kvh * n_chunks) * G + static_cast<size_t>(hl)) * HD + static_cast<size_t>(d);
    const size_t cs = static_cast<size_t>(G * HD);
    float xp[PRE];
    #pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = (j < nc) ? pa[static_cast<size_t>(j) * cs] : 0.0f;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) M = fmaxf(M, s_red[w]);
    for (int c = d; c < nc; c += 256) s_w[c] = (s_l[c] > 0.0f) ? qsa_v_ex2(s_w[c] - M) : 0.0f;
    __syncthreads();

    float L = 0.0f, acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w == 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    for (int c = PRE; c < nc; ++c) {
        const float w = s_w[c];
        if (w == 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[static_cast<size_t>(c) * cs], w, acc);
    }
    const int n_head = n_kv_heads * G;
    const float o = (L > 0.0f) ? (acc / L) : 0.0f;
    const float raw = q_full[(static_cast<size_t>(qi) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) * (2u * HD) + HD + static_cast<size_t>(d)];
    s_gv[d] = qsa_gate_fast(o, raw);
    __syncthreads();

    if (d < 32) {
        const uint32_t lane = static_cast<uint32_t>(d);
        const float4 a = *reinterpret_cast<const float4*>(s_gv + lane * 8u);
        const float4 b = *reinterpret_cast<const float4*>(s_gv + lane * 8u + 4u);
        float fv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        const uint32_t blk_k0 = static_cast<uint32_t>(h) << 8;
        const size_t row_off = static_cast<size_t>(qi) * static_cast<size_t>(n_head * HD) + blk_k0 + lane * 8u;
        fwht256_quant_warp_store(
            fv, blk_k0, lane,
            x_q + row_off,
            x_s_bm + static_cast<size_t>(h) * static_cast<size_t>(n_rows) + static_cast<size_t>(qi),
            nullptr
        );
    }
    __syncthreads();
    pdl_trigger();
}

// Grid: (QSA_NH=16, 1, 1), Block: (256, 1, 1), Shared: 2 * n_chunks * sizeof(float)
extern "C" __global__ void __launch_bounds__(256) hint_qsa_draft_merge_fwht_f32_kernel(
    const float* __restrict__ scratch,
    const int32_t* __restrict__ steps,
    const float* __restrict__ q_full,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_s_bm,
    int n_kv_heads,
    int n_chunks,
    int64_t stride,
    int n_rows
) {
    constexpr int G = 8;
    constexpr int HD = 256;
    constexpr int DT = 64;
    constexpr int kStepCount = 4;
    constexpr int kStepWidth = 3;
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + n_chunks;
    __shared__ float s_red[8], s_L[4];
    __shared__ __align__(16) float sacc[4][HD];
    __shared__ __align__(16) float s_gv[HD];

    pdl_wait();
    const int h = static_cast<int>(blockIdx.x);
    const int qi = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(threadIdx.x);
    const float* part_acc = scratch + static_cast<size_t>(qi) * static_cast<size_t>(stride);
    const float* part_m = part_acc + static_cast<size_t>(n_chunks) * static_cast<size_t>(n_kv_heads) * G * HD;
    const float* part_l = part_m + static_cast<size_t>(n_chunks) * static_cast<size_t>(n_kv_heads) * G;
    const int n_ids = __ldg(steps + static_cast<size_t>(qi) * kStepCount + kStepWidth);
    const int chunk_cells = DT * qsa_draft_tpc(n_ids);
    const int nc = min(n_chunks, (n_ids + chunk_cells - 1) / chunk_cells);
    const int kvh = h / G;
    const int hl = h % G;

    float mx = -3.402823466e+38f;
    for (int c = t; c < nc; c += 256) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        s_w[c] = m;
        s_l[c] = part_l[slot * G + hl];
        mx = fmaxf(mx, m);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if ((t & 31) == 0) s_red[t >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) M = fmaxf(M, s_red[w]);
    for (int c = t; c < nc; c += 256) {
        const float m = s_w[c];
        s_w[c] = (m == -3.402823466e+38f) ? -1.0f : __expf(m - M);
    }
    __syncthreads();

    const int dg = t & 63;
    const int cg = t >> 6;
    const size_t cs = static_cast<size_t>(G * HD);
    const float* pa = part_acc + (static_cast<size_t>(kvh * n_chunks) * G + static_cast<size_t>(hl)) * HD + static_cast<size_t>(4 * dg);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float L = 0.0f;
    #pragma unroll 8
    for (int c = cg; c < nc; c += 4) {
        const float w = s_w[c];
        if (w < 0.0f) continue;
        const float4 v = *reinterpret_cast<const float4*>(pa + static_cast<size_t>(c) * cs);
        acc.x = fmaf(v.x, w, acc.x); acc.y = fmaf(v.y, w, acc.y);
        acc.z = fmaf(v.z, w, acc.z); acc.w = fmaf(v.w, w, acc.w);
        L = fmaf(s_l[c], w, L);
    }
    *reinterpret_cast<float4*>(&sacc[cg][4 * dg]) = acc;
    if (dg == 0) s_L[cg] = L;
    __syncthreads();

    const float Lt = s_L[0] + s_L[1] + s_L[2] + s_L[3];
    const float tot = (sacc[0][t] + sacc[1][t]) + (sacc[2][t] + sacc[3][t]);
    const int n_head = n_kv_heads * G;
    const float o = (Lt > 0.0f) ? (tot / Lt) : 0.0f;
    const float raw = q_full[(static_cast<size_t>(qi) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) * (2u * HD) + HD + static_cast<size_t>(t)];
    s_gv[t] = qsa_gate_fast(o, raw);
    __syncthreads();

    if (t < 32) {
        const uint32_t lane = static_cast<uint32_t>(t);
        const float4 a = *reinterpret_cast<const float4*>(s_gv + lane * 8u);
        const float4 b = *reinterpret_cast<const float4*>(s_gv + lane * 8u + 4u);
        float fv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        const uint32_t blk_k0 = static_cast<uint32_t>(h) << 8;
        const size_t row_off = static_cast<size_t>(qi) * static_cast<size_t>(n_head * HD) + blk_k0 + lane * 8u;
        fwht256_quant_warp_store(
            fv, blk_k0, lane,
            x_q + row_off,
            x_s_bm + static_cast<size_t>(h) * static_cast<size_t>(n_rows) + static_cast<size_t>(qi),
            nullptr
        );
    }
    __syncthreads();
    pdl_trigger();
}

// ============================================================================
// Load-time deterministic GPU HINT8 (b8) -> HINT4 (b4) weight repacker
// ============================================================================
// Used for speculative MTP drafter weights only (ZERO effect on target model
// KLD or greedy output!). Cuts MTP weight DRAM traffic by ~45% and saves ~365 MiB VRAM.
// Grid: ((num_groups16 + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) hint_repack_b8_to_b4_kernel(
    const int8_t* __restrict__ src_codes,   // [num_groups16 * 16]
    uint8_t* __restrict__ dst_codes,        // [num_groups16 * 8]
    uint8_t* __restrict__ dst_mscales,      // [num_groups16]
    uint64_t num_groups16
) {
    __shared__ int8_t s_levels[256][16];
    const int tid = static_cast<int>(threadIdx.x);
    {
        const uint4 tbl = qwen4_hint::kHint4Lut[tid];
        // Strictly ascending order of HINT4 codes: 15,14,13,12, 11,10,9,8, 0,1,2,3, 4,5,6,7
        s_levels[tid][0]  = static_cast<int8_t>((tbl.w >> 24) & 0xFFu);
        s_levels[tid][1]  = static_cast<int8_t>((tbl.w >> 16) & 0xFFu);
        s_levels[tid][2]  = static_cast<int8_t>((tbl.w >> 8)  & 0xFFu);
        s_levels[tid][3]  = static_cast<int8_t>((tbl.w >> 0)  & 0xFFu);
        s_levels[tid][4]  = static_cast<int8_t>((tbl.z >> 24) & 0xFFu);
        s_levels[tid][5]  = static_cast<int8_t>((tbl.z >> 16) & 0xFFu);
        s_levels[tid][6]  = static_cast<int8_t>((tbl.z >> 8)  & 0xFFu);
        s_levels[tid][7]  = static_cast<int8_t>((tbl.z >> 0)  & 0xFFu);
        s_levels[tid][8]  = static_cast<int8_t>((tbl.x >> 0)  & 0xFFu);
        s_levels[tid][9]  = static_cast<int8_t>((tbl.x >> 8)  & 0xFFu);
        s_levels[tid][10] = static_cast<int8_t>((tbl.x >> 16) & 0xFFu);
        s_levels[tid][11] = static_cast<int8_t>((tbl.x >> 24) & 0xFFu);
        s_levels[tid][12] = static_cast<int8_t>((tbl.y >> 0)  & 0xFFu);
        s_levels[tid][13] = static_cast<int8_t>((tbl.y >> 8)  & 0xFFu);
        s_levels[tid][14] = static_cast<int8_t>((tbl.y >> 16) & 0xFFu);
        s_levels[tid][15] = static_cast<int8_t>((tbl.y >> 24) & 0xFFu);
    }
    __syncthreads();

    const uint64_t g = static_cast<uint64_t>(blockIdx.x) * 256ULL + static_cast<uint64_t>(tid);
    if (g >= num_groups16) return;

    const int4 raw = *reinterpret_cast<const int4*>(src_codes + g * 16ULL);
    int8_t w[16];
    *reinterpret_cast<int4*>(w) = raw;

    int w_min = static_cast<int>(w[0]);
    int w_max = w_min;
    #pragma unroll
    for (int i = 1; i < 16; ++i) {
        const int v = static_cast<int>(w[i]);
        if (v < w_min) w_min = v;
        if (v > w_max) w_max = v;
    }

    const float w_mid = 0.5f * static_cast<float>(w_min + w_max);
    const float w_half = 0.5f * static_cast<float>(w_max - w_min);
    int k_est = __float2int_rn((w_mid * 0.7755004f + 15.0f) * 0.5f);
    if (k_est < 0) k_est = 0;
    if (k_est > 15) k_est = 15;
    int m_est = __float2int_rn((w_half - 50.0f) * 0.2608696f);
    if (m_est < 0) m_est = 0;
    if (m_est > 15) m_est = 15;

    const int k0 = (k_est > 2) ? (k_est - 2) : 0;
    const int k1 = (k_est < 13) ? (k_est + 2) : 15;
    const int m0 = (m_est > 6) ? (m_est - 6) : 0;
    const int m1 = (m_est < 13) ? (m_est + 2) : 15;

    int best_err = 0x7FFFFFFF;
    int best_sel = (k_est << 4) | m_est;
    for (int k = k0; k <= k1; ++k) {
        for (int m = m0; m <= m1; ++m) {
            const int sel = (k << 4) | m;
            const int8_t* lv = s_levels[sel];
            int err = 0;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int wi = static_cast<int>(w[i]);
                int lo = 0;
                if (static_cast<int>(lv[lo + 8]) <= wi) lo += 8;
                if (static_cast<int>(lv[lo + 4]) <= wi) lo += 4;
                if (static_cast<int>(lv[lo + 2]) <= wi) lo += 2;
                if (static_cast<int>(lv[lo + 1]) <= wi) lo += 1;
                int d0 = wi - static_cast<int>(lv[lo]);
                int bd = (d0 < 0) ? -d0 : d0;
                if (lo < 15) {
                    int d1 = static_cast<int>(lv[lo + 1]) - wi;
                    if (d1 < 0) d1 = -d1;
                    if (d1 < bd) bd = d1;
                }
                err += bd * bd;
            }
            if (err < best_err) {
                best_err = err;
                best_sel = sel;
            }
        }
    }

    static constexpr uint8_t kSortedToCode[16] = {
        15, 14, 13, 12, 11, 10, 9, 8, 0, 1, 2, 3, 4, 5, 6, 7
    };
    const int8_t* lv = s_levels[best_sel];
    uint8_t packed[8];
    #pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        uint8_t c_lo = 0, c_hi = 0;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int wi = static_cast<int>(w[pair * 2 + h]);
            int lo = 0;
            if (static_cast<int>(lv[lo + 8]) <= wi) lo += 8;
            if (static_cast<int>(lv[lo + 4]) <= wi) lo += 4;
            if (static_cast<int>(lv[lo + 2]) <= wi) lo += 2;
            if (static_cast<int>(lv[lo + 1]) <= wi) lo += 1;
            int idx = lo;
            if (lo < 15) {
                int d0 = wi - static_cast<int>(lv[lo]);
                if (d0 < 0) d0 = -d0;
                int d1 = static_cast<int>(lv[lo + 1]) - wi;
                if (d1 < 0) d1 = -d1;
                if (d1 < d0) idx = lo + 1;
            }
            if (h == 0) c_lo = kSortedToCode[idx];
            else c_hi = kSortedToCode[idx];
        }
        packed[pair] = static_cast<uint8_t>(c_lo | (c_hi << 4));
    }

    *reinterpret_cast<uint2*>(dst_codes + g * 8ULL) = *reinterpret_cast<const uint2*>(packed);
    dst_mscales[g] = static_cast<uint8_t>(best_sel);
}

}  // namespace qwen4_hint_ops
