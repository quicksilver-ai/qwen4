// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Load-Time MLX Affine Q6-G64 -> Q2-G64 LM-Head Quantizer
// (`Q6G64ToQ2G64Core`, 0 B SMEM, 0 private stack allocas, TG `(256, 1, 1)`).
//
// Converts resident affine Q6-G64 weights:
//   - `w_q    [N, K * 6 / 32]` uint32 (little-endian 6-bit packed, 48 B per 64-element group)
//   - `scales [N, K / 64]`     bfloat16
//   - `biases [N, K / 64]`     bfloat16
// into the exact `LmHeadQ2` format consumed by `turbonax_nax_int8.q2_lm_head` Pass-1 kernels:
//   - `wq_q2  [N, K / 4]`      uint8   (LSB-first 2-bit packed, 16 B per 64-element group)
//   - `ws_q2  [N, K / 64]`     float16
//   - `wb_q2  [N, K / 64]`     float16
//
// Grid: `(ceilDiv(N * (K / 64), 256), 1, 1)`, TG: `(256, 1, 1)`.

#ifndef QS_QWEN4_MODEL_Q6_G64_TO_Q2_G64_QKH_HPP
#define QS_QWEN4_MODEL_Q6_G64_TO_Q2_G64_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct Q6G64ToQ2G64Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_q[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint* wqGroupPtr(QS_CONST_REF(Bindings) b, size_t group_idx) {
        return reinterpret_cast<const device uint*>(b.qs__op_w_q) + group_idx * 12u;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadScale(QS_CONST_REF(Bindings) b, size_t group_idx) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_scales)[group_idx]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadBias(QS_CONST_REF(Bindings) b, size_t group_idx) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_biases)[group_idx]);
    }
#endif
};

struct Q6G64ToQ2G64Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(qs_u8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_wq_q2[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storePacked(
        QS_CONST_REF(Bindings) b,
        size_t group_idx,
        uint4 packed_q2
    ) {
        reinterpret_cast<device uint4*>(b.qs__op_wq_q2)[group_idx] = packed_q2;
    }
#endif
};

struct Q6G64ToQ2G64SbStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(qs_u8 v, QS_CONST_REF(CtxT) ctx) {
        (void)v;
        qs_f16 z{};
        ctx.qs__op_ws_q2[ctx.col_idx] = z;
        ctx.qs__op_wb_q2[ctx.col_idx] = z;
        return z;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeScaleBias(
        QS_CONST_REF(Bindings) b,
        size_t group_idx,
        half qs_h,
        half qb_h
    ) {
        reinterpret_cast<device half*>(b.qs__op_ws_q2)[group_idx] = qs_h;
        reinterpret_cast<device half*>(b.qs__op_wb_q2)[group_idx] = qb_h;
    }
#endif
};

struct CastBf16ToF16Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_bf16[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadElem(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_x_bf16)[idx];
    }
#endif
};

struct CastBf16ToF16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(qs_f16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_x_f16[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeElem(QS_CONST_REF(Bindings) b, size_t idx, half v) {
        reinterpret_cast<device half*>(b.qs__op_x_f16)[idx] = v;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct Q6G64ToQ2G64Core {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void minmax16(
        uint w0,
        uint w1,
        uint w2,
        thread uint& qmin,
        thread uint& qmax
    ) {
        const uint q0  =  w0        & 0x3fu;
        const uint q1  = (w0 >>  6) & 0x3fu;
        const uint q2  = (w0 >> 12) & 0x3fu;
        const uint q3  = (w0 >> 18) & 0x3fu;
        const uint q4  = (w0 >> 24) & 0x3fu;
        const uint q5  = ((w0 >> 30) & 0x03u) | ((w1 & 0x0fu) << 2);
        const uint q6  = (w1 >>  4) & 0x3fu;
        const uint q7  = (w1 >> 10) & 0x3fu;
        const uint q8  = (w1 >> 16) & 0x3fu;
        const uint q9  = (w1 >> 22) & 0x3fu;
        const uint q10 = ((w1 >> 28) & 0x0fu) | ((w2 & 0x03u) << 4);
        const uint q11 = (w2 >>  2) & 0x3fu;
        const uint q12 = (w2 >>  8) & 0x3fu;
        const uint q13 = (w2 >> 14) & 0x3fu;
        const uint q14 = (w2 >> 20) & 0x3fu;
        const uint q15 = (w2 >> 26) & 0x3fu;

        uint lo = metal::min(metal::min(metal::min(q0, q1), metal::min(q2, q3)),
                             metal::min(metal::min(q4, q5), metal::min(q6, q7)));
        lo = metal::min(lo, metal::min(metal::min(metal::min(q8, q9), metal::min(q10, q11)),
                                       metal::min(metal::min(q12, q13), metal::min(q14, q15))));

        uint hi = metal::max(metal::max(metal::max(q0, q1), metal::max(q2, q3)),
                             metal::max(metal::max(q4, q5), metal::max(q6, q7)));
        hi = metal::max(hi, metal::max(metal::max(metal::max(q8, q9), metal::max(q10, q11)),
                                       metal::max(metal::max(q12, q13), metal::max(q14, q15))));

        qmin = metal::min(qmin, lo);
        qmax = metal::max(qmax, hi);
    }

    static QS_DEVICE QS_FORCEINLINE uint quantCode(
        uint q,
        float s,
        float b,
        float qb_f,
        float t0,
        float t1,
        float t2,
        bool nonzero_scale
    ) {
        if (!nonzero_scale) return 0u;
        const float d = (float(q) * s + b) - qb_f;
        // Exact round-half-to-even of `d / qs_f` clamped to `[0, 3]` with ZERO fdiv:
        // `qs_f` is widened from `half` (11 mantissa bits), so `0.5*qs_f`, `1.5*qs_f`, and
        // `2.5*qs_f` are all mathematically exact in `float` (<= 14 mantissa bits).
        return uint(d > t0) + uint(d >= t1) + uint(d > t2);
    }

    static QS_DEVICE QS_FORCEINLINE uint pack16(
        uint w0,
        uint w1,
        uint w2,
        float s,
        float b,
        float qb_f,
        float t0,
        float t1,
        float t2,
        bool nonzero_scale
    ) {
        const uint c0  = quantCode( w0        & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c1  = quantCode((w0 >>  6) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c2  = quantCode((w0 >> 12) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c3  = quantCode((w0 >> 18) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c4  = quantCode((w0 >> 24) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c5  = quantCode(((w0 >> 30) & 0x03u) | ((w1 & 0x0fu) << 2), s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c6  = quantCode((w1 >>  4) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c7  = quantCode((w1 >> 10) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c8  = quantCode((w1 >> 16) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c9  = quantCode((w1 >> 22) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c10 = quantCode(((w1 >> 28) & 0x0fu) | ((w2 & 0x03u) << 4), s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c11 = quantCode((w2 >>  2) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c12 = quantCode((w2 >>  8) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c13 = quantCode((w2 >> 14) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c14 = quantCode((w2 >> 20) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);
        const uint c15 = quantCode((w2 >> 26) & 0x3fu, s, b, qb_f, t0, t1, t2, nonzero_scale);

        return  c0        | (c1  <<  2) | (c2  <<  4) | (c3  <<  6)
             | (c4  <<  8) | (c5  << 10) | (c6  << 12) | (c7  << 14)
             | (c8  << 16) | (c9  << 18) | (c10 << 20) | (c11 << 22)
             | (c12 << 24) | (c13 << 26) | (c14 << 28) | (c15 << 30);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t::node_t PackedStore;
        typedef typename Binding::store_t::epilogue_t SbStore;

        const size_t n_rows = size_t(p.qs__op_n_rows);
        const size_t n_g64 = size_t(p.qs__op_k_dim) / 64u;
        const size_t total_g = n_rows * n_g64;
        const size_t idx = size_t(QS_BLOCK_IDX_X()) * 256u + size_t(uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID()));
        if (idx >= total_g) return;

        const device uint* wp = Loader::wqGroupPtr(b, idx);
        const uint w0  = wp[0];  const uint w1  = wp[1];  const uint w2  = wp[2];
        const uint w3  = wp[3];  const uint w4  = wp[4];  const uint w5  = wp[5];
        const uint w6  = wp[6];  const uint w7  = wp[7];  const uint w8  = wp[8];
        const uint w9  = wp[9];  const uint w10 = wp[10]; const uint w11 = wp[11];

        uint qmin = 63u;
        uint qmax = 0u;
        minmax16(w0, w1, w2, qmin, qmax);
        minmax16(w3, w4, w5, qmin, qmax);
        minmax16(w6, w7, w8, qmin, qmax);
        minmax16(w9, w10, w11, qmin, qmax);

        const float s = Loader::loadScale(b, idx);
        const float bias = Loader::loadBias(b, idx);
        const float v0 = float(qmin) * s + bias;
        const float v1 = float(qmax) * s + bias;
        const float w_min = metal::min(v0, v1);
        const float w_max = metal::max(v0, v1);
        const float span = w_max - w_min;
        // Exact IEEE-754 `span / 3.0f` via 1-step FMA Newton-Raphson (0 fdiv, 0-ULP vs CPU).
        const float r3 = 1.0f / 3.0f;
        const float q0 = span * r3;
        const float span_div3 = metal::fma(metal::fma(-3.0f, q0, span), r3, q0);
        const half qs_h = half((span > 0.0f) ? span_div3 : 0.0f);
        const half qb_h = half(w_min);

        const float qs_f = float(qs_h);
        const float qb_f = float(qb_h);
        const bool nonzero_scale = (qs_f > 0.0f);
        const float t0 = 0.5f * qs_f;
        const float t1 = 1.5f * qs_f;
        const float t2 = 2.5f * qs_f;

        const uint p0 = pack16(w0, w1, w2, s, bias, qb_f, t0, t1, t2, nonzero_scale);
        const uint p1 = pack16(w3, w4, w5, s, bias, qb_f, t0, t1, t2, nonzero_scale);
        const uint p2 = pack16(w6, w7, w8, s, bias, qb_f, t0, t1, t2, nonzero_scale);
        const uint p3 = pack16(w9, w10, w11, s, bias, qb_f, t0, t1, t2, nonzero_scale);

        PackedStore::storePacked(b, idx, uint4(p0, p1, p2, p3));
        SbStore::storeScaleBias(b, idx, qs_h, qb_h);
#else
        (void)b;
        (void)p;
#endif
    }
};

struct CastBf16ToF16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const size_t n = size_t(p.qs__op_count);
        const size_t base = (size_t(QS_BLOCK_IDX_X()) * 256u + size_t(uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID()))) * 4u;
        if (base >= n) return;
        if (base + 4u <= n) {
            Store::storeElem(b, base + 0u, half(float(Loader::loadElem(b, base + 0u))));
            Store::storeElem(b, base + 1u, half(float(Loader::loadElem(b, base + 1u))));
            Store::storeElem(b, base + 2u, half(float(Loader::loadElem(b, base + 2u))));
            Store::storeElem(b, base + 3u, half(float(Loader::loadElem(b, base + 3u))));
        } else {
            for (size_t i = base; i < n; ++i) {
                Store::storeElem(b, i, half(float(Loader::loadElem(b, i))));
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_Q6_G64_TO_Q2_G64_QKH_HPP
