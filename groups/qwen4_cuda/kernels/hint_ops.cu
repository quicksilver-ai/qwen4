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
#include <math.h>
#include <stdint.h>

#include "hint_v2_decode.cuh"

namespace qwen4_hint_ops {

using qwen4_hint::bf16_bits_to_f32;
using qwen4_hint::f32_to_bf16_bits_rne;
using qwen4_hint::fwht_h256_warp;
using qwen4_hint::ieee_div_rn;
using qwen4_hint::ieee_mul_rn;
using qwen4_hint::kScaleFloorBits;
using qwen4_hint::pack_i8x4;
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

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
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
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(H) + eps);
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
    const size_t row = idx / static_cast<size_t>(H);
    const size_t d = idx - row * static_cast<size_t>(H);
    const size_t m = row / static_cast<size_t>(HC);
    R[idx] = fmaf(br_out[m * static_cast<size_t>(H) + d], inj[row], R[idx]);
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

    __shared__ float smem[25];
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
            smem[0] = rsqrtf(vk / static_cast<float>(H) + eps);
            smem[1] = rsqrtf(vq / static_cast<float>(H) + eps);
            smem[24] = vv;
        }
    }
    __syncthreads();
    const float inv_k = smem[0];
    const float inv_q = smem[1];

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
    if (lane == 0) smem[warp] = dot;
    __syncthreads();

    if (warp == 0) {
        float vd = (lane < 8) ? smem[lane] : 0.0f;
        vd = warp_reduce_sum(vd);
        if (lane == 0) {
            const float g_sc = vd * rsqrtf(static_cast<float>(H));
            const float g_abs = fabsf(g_sc);
            const float g_sqrt = sqrtf(fmaxf(g_abs, 1.0e-6f));
            const float g_sign = (g_sc > 0.0f) ? 1.0f : ((g_sc < 0.0f) ? -1.0f : 0.0f);
            const float g_sig = sigmoid_f32(g_sqrt * g_sign);
            smem[0] = g_sig;
            // ss(g_sig * val) == g_sig^2 * ss(val)
            const float ss_gv = g_sig * g_sig * smem[24];
            smem[1] = rsqrtf(ss_gv / static_cast<float>(H) + eps);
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
    const float inv = rsqrtf(ss / static_cast<float>(DK) + eps);
    const float scale = (head < HK) ? (1.0f / static_cast<float>(DK)) : rsqrtf(static_cast<float>(DK));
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

        // Plain-weight RMSNorm across 128 channels of s_y + multiply by silu(z)
        if (tid < 32) {
            float ss = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float yv = s_y[tid + r * 32];
                ss = fmaf(yv, yv, ss);
            }
            ss = warp_reduce_sum(ss);
            if (tid == 0) {
                s_inv_rms = rsqrtf(ss / 128.0f + eps);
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
    const float inv = rsqrtf(ss / 256.0f + eps);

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
    const float inv = rsqrtf(ss / 256.0f + eps);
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
    const float inv = rsqrtf(ss / 128.0f + eps);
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
        const float inv = rsqrtf(ss / 128.0f + eps);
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
        if (lane == 0) total += fmaxf(d, 0.0f);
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
    __shared__ int32_t s_write_idx;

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
    if (tid == 0) {
        s_write_idx = 0;
        s_gt_count = 0;
    }
    __syncthreads();

    // Pass 1: emit all blocks strictly greater than `thresh`
    for (int b = tid; b < complete; b += 256) {
        float sc = s_row[b];
        uint32_t key = (sc > 0.0f) ? __float_as_uint(sc) : 0u;
        if (key > thresh) {
            int dst = atomicAdd(&s_write_idx, 1);
            if (dst < topk) out_row[dst] = b;
        }
    }
    __syncthreads();

    // Pass 2: emit lowest-index blocks equal to `thresh` deterministically up to `topk`
    if (tid == 0) {
        int dst = s_write_idx;
        for (int b = 0; b < complete && dst < topk; ++b) {
            float sc = s_row[b];
            uint32_t key = (sc > 0.0f) ? __float_as_uint(sc) : 0u;
            if (key == thresh) {
                out_row[dst++] = b;
            }
        }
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
// Grid: (M, 1, 1), Block: (256, 1, 1) (1 thread per expert for E=256).
extern "C" __global__ void hint_moe_router_topk8_f32_kernel(
    const float* __restrict__ logits,  // [M, 256]
    int32_t* __restrict__ expert_ids,  // [M, 8]
    float* __restrict__ expert_wts,    // [M, 8]
    int32_t* __restrict__ x_row_ids,   // [M, 8]
    int M,
    int E,
    int K_top
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M) return;

    __shared__ float s_logits[256];
    __shared__ float s_probs[256];
    __shared__ uint8_t s_used[256];

    const float v = (tid < E) ? logits[static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(tid)] : -INFINITY;
    s_logits[tid] = v;
    s_used[tid] = 0u;
    __syncthreads();

    if (tid == 0) {
        float mx = -INFINITY;
        for (int e = 0; e < E; ++e) mx = fmaxf(mx, s_logits[e]);
        float sum_e = 0.0f;
        for (int e = 0; e < E; ++e) {
            float p = expf(s_logits[e] - mx);
            s_probs[e] = p;
            sum_e += p;
        }
        float inv_sum = 1.0f / sum_e;
        for (int e = 0; e < E; ++e) s_probs[e] *= inv_sum;

        float sel_sum = 0.0f;
        int32_t ids[8];
        float wts[8];
        for (int k = 0; k < K_top; ++k) {
            float best_v = -INFINITY;
            int best_e = 0;
            for (int e = 0; e < E; ++e) {
                if (!s_used[e] && s_logits[e] >= best_v) {
                    best_v = s_logits[e];
                    best_e = e;
                }
            }
            s_used[best_e] = 1u;
            ids[k] = best_e;
            wts[k] = s_probs[best_e];
            sel_sum += wts[k];
        }
        const float inv_sel = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
        for (int k = 0; k < K_top; ++k) {
            const size_t off = static_cast<size_t>(m) * static_cast<size_t>(K_top) + static_cast<size_t>(k);
            expert_ids[off] = ids[k];
            expert_wts[off] = wts[k] * inv_sel;
            if (x_row_ids != nullptr) x_row_ids[off] = m;
        }
    }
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
    const int row = static_cast<int>(blockIdx.y) * 4 + warp_id;
    if (blk >= nb || row >= num_rows) return;

    const uint32_t blk_k0 = static_cast<uint32_t>(blk) << 8;
    const size_t k_base = static_cast<size_t>(blk_k0) + lane * 8u;
    const float* g_ptr = (up_in == nullptr)
        ? (gate_in + static_cast<size_t>(row) * static_cast<size_t>(2 * D) + k_base)
        : (gate_in + static_cast<size_t>(row) * static_cast<size_t>(D) + k_base);
    const float* u_ptr = (up_in == nullptr)
        ? (g_ptr + static_cast<size_t>(D))
        : (up_in + static_cast<size_t>(row) * static_cast<size_t>(D) + k_base);

    float v[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        v[r] = silu_f32(g_ptr[r]) * u_ptr[r];
    }

    fwht_h256_warp(v, blk_k0, lane);

    float amax = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v[r]));
    amax = warp_reduce_max(amax);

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

    const size_t dst_off = static_cast<size_t>(row) * static_cast<size_t>(D) + k_base;
    int2 packed;
    packed.x = pack_i8x4(q[0], q[1], q[2], q[3]);
    packed.y = pack_i8x4(q[4], q[5], q[6], q[7]);
    *reinterpret_cast<int2*>(x_q + dst_off) = packed;

    if (lane == 0u) {
        if (x_s_bm != nullptr) x_s_bm[static_cast<size_t>(blk) * static_cast<size_t>(num_rows) + static_cast<size_t>(row)] = s;
        if (x_s_rm != nullptr) x_s_rm[static_cast<size_t>(row) * static_cast<size_t>(nb) + static_cast<size_t>(blk)] = s;
    }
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
    const size_t m = idx / static_cast<size_t>(H);
    const size_t d = idx - m * static_cast<size_t>(H);

    float acc = sigmoid_f32(sg_logit[m]) * shared[idx];
    for (int k = 0; k < K_top; ++k) {
        const float w = wts[m * static_cast<size_t>(K_top) + static_cast<size_t>(k)];
        const float r = routed[(m * static_cast<size_t>(K_top) + static_cast<size_t>(k)) * static_cast<size_t>(H) + d];
        acc = fmaf(w, r, acc);
    }
    out[idx] = acc;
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

}  // namespace qwen4_hint_ops
