// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Affine Q4-G64 M=1 MoE Decode Cores:
//   1. `Q4G64MoeDecodeS1SwigluCore` (`qwen4_q4_g64_moe_decode_s1_swiglu`):
//      M=1 Q4-G64 Stage 1 (`gate_up`) + fused SwiGLU, loading `x_in` once per K-block.
//      Grid: `(ceilDiv(I, 8), topk, 1)`, TG: `(64, 1, 1)`.
//   2. `Q4G64MoeDecodeS2SumSharedCore` (`qwen4_q4_g64_moe_decode_s2_sum_shared`):
//      M=1 Q4-G64 Stage 2 (`down`) + weighted topk sum + shared expert gate add.
//      Grid: `(ceilDiv(H, 8), 1, 1)`, TG: `(64, 1, 1)`.
//
// Exact Q4-G64 dequant formula matching `turbonax.nax_bf16.q4_row_inv`:
//   nibbles `(uv >> (4*j)) & 0xFu`, `dp += x * q`, `xs += x`, `acc += ws * dp + wb * xs`,
//   `#pragma clang fp reassociate(off)`, deterministic `simd_shuffle_xor(1, 2, 4)`.
// Zero SMEM, zero barriers, zero private stack allocas.

#ifndef QS_QWEN4_MODEL_Q4_G64_MOE_DECODE_QKH_HPP
#define QS_QWEN4_MODEL_Q4_G64_MOE_DECODE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct Q4G64MoeS1Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bool is_x_aligned16(QS_CONST_REF(Bindings) b) {
        return (reinterpret_cast<ulong>(b.qs__op_x_in) & 15ul) == 0ul;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_x8(
        QS_CONST_REF(Bindings) b,
        size_t k_idx,
        bool aligned16,
        thread metal::float4& x0,
        thread metal::float4& x1
    ) {
        const device bfloat* xp = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) + k_idx;
        if (aligned16) {
            const uint4 xu = *(const device uint4*)xp;
            x0 = metal::float4(as_type<metal::vec<bfloat, 4>>(xu.xy));
            x1 = metal::float4(as_type<metal::vec<bfloat, 4>>(xu.zw));
        } else {
            x0 = metal::float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
            x1 = metal::float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_sb(
        QS_CONST_REF(Bindings) b,
        size_t idx,
        thread float& ws,
        thread float& wb
    ) {
        const device bfloat* sp = reinterpret_cast<const device bfloat*>(b.qs__op_scales);
        const device bfloat* bp = reinterpret_cast<const device bfloat*>(b.qs__op_biases);
        ws = float(sp[idx]);
        wb = float(bp[idx]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_ind(QS_CONST_REF(Bindings) b, uint slot) {
        return reinterpret_cast<const device uint*>(b.qs__op_inds)[slot];
    }
#endif
};

struct Q4G64MoeS1SwigluStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_act_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeSwiglu(
        QS_CONST_REF(Bindings) b,
        size_t idx,
        float gate,
        float up
    ) {
        const float sw = (gate / (1.0f + metal::exp(-gate))) * up;
        reinterpret_cast<device bfloat*>(b.qs__op_act_out)[idx] = bfloat(sw);
    }
#endif
};

struct Q4G64MoeS2Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bool is_act_aligned16(QS_CONST_REF(Bindings) b) {
        return (reinterpret_cast<ulong>(b.qs__op_act_in) & 15ul) == 0ul;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_act8(
        QS_CONST_REF(Bindings) b,
        size_t row_base,
        size_t k_idx,
        bool aligned16,
        thread metal::float4& x0,
        thread metal::float4& x1
    ) {
        const device bfloat* xp = reinterpret_cast<const device bfloat*>(b.qs__op_act_in) + row_base + k_idx;
        if (aligned16) {
            const uint4 xu = *(const device uint4*)xp;
            x0 = metal::float4(as_type<metal::vec<bfloat, 4>>(xu.xy));
            x1 = metal::float4(as_type<metal::vec<bfloat, 4>>(xu.zw));
        } else {
            x0 = metal::float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
            x1 = metal::float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_sb(
        QS_CONST_REF(Bindings) b,
        size_t idx,
        thread float& ws,
        thread float& wb
    ) {
        const device bfloat* sp = reinterpret_cast<const device bfloat*>(b.qs__op_scales);
        const device bfloat* bp = reinterpret_cast<const device bfloat*>(b.qs__op_biases);
        ws = float(sp[idx]);
        wb = float(bp[idx]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_ind(QS_CONST_REF(Bindings) b, uint slot) {
        return reinterpret_cast<const device uint*>(b.qs__op_inds)[slot];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_score(QS_CONST_REF(Bindings) b, uint slot) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_scores)[slot]);
    }
#endif
};

struct Q4G64MoeS2SharedStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeSumShared(
        QS_CONST_REF(Bindings) b,
        size_t col,
        float total
    ) {
        const float sg_l = float(reinterpret_cast<const device bfloat*>(b.qs__op_sg_logit)[0]);
        const float sg_w = 1.0f / (1.0f + metal::exp(-sg_l));
        const float sh = float(reinterpret_cast<const device bfloat*>(b.qs__op_sh_down)[col]);
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[col] = bfloat(total + sg_w * sh);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Composable M=1 Q4-G64 MoE Decode Stage 1 + Fused SwiGLU (`Binding::in_t` -> `Binding::store_t`).
/// Grid: `(ceilDiv(i_dim, 8), topk, 1)`, TG: `(64, 1, 1)`.
struct Q4G64MoeDecodeS1SwigluCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint4 load_w4(const device uint* wp, bool w_aligned16) {
        return w_aligned16 ? *(const device uint4*)wp : uint4(wp[0], wp[1], wp[2], wp[3]);
    }

    template <typename Loader, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void word8_dual(
        QS_CONST_REF(Bindings) b,
        size_t k_idx,
        bool x_aligned16,
        uint uv_g,
        uint uv_u,
        ushort4 q4_mask_h,
        half4 q4_bias_h,
        thread metal::float4& dp_g,
        thread metal::float4& dp_u,
        thread metal::float4& xs
    ) {
        metal::float4 x0, x1;
        Loader::load_x8(b, k_idx, x_aligned16, x0, x1);

        const ushort4 nlg = ushort4(uv_g, uv_g >> 4, uv_g >> 8, uv_g >> 12) & ushort4(0xFu);
        const ushort4 nhg = ushort4(uv_g >> 16, uv_g >> 20, uv_g >> 24, uv_g >> 28) & ushort4(0xFu);
        const metal::float4 wg0 = metal::float4(as_type<half4>(nlg | q4_mask_h) - q4_bias_h);
        const metal::float4 wg1 = metal::float4(as_type<half4>(nhg | q4_mask_h) - q4_bias_h);
        dp_g = metal::fma(x0, wg0, dp_g);
        dp_g = metal::fma(x1, wg1, dp_g);

        const ushort4 nlu = ushort4(uv_u, uv_u >> 4, uv_u >> 8, uv_u >> 12) & ushort4(0xFu);
        const ushort4 nhu = ushort4(uv_u >> 16, uv_u >> 20, uv_u >> 24, uv_u >> 28) & ushort4(0xFu);
        const metal::float4 wu0 = metal::float4(as_type<half4>(nlu | q4_mask_h) - q4_bias_h);
        const metal::float4 wu1 = metal::float4(as_type<half4>(nhu | q4_mask_h) - q4_bias_h);
        dp_u = metal::fma(x0, wu0, dp_u);
        dp_u = metal::fma(x1, wu1, dp_u);

        xs += x0;
        xs += x1;
    }

    template <typename Loader, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void accum32_dual(
        QS_CONST_REF(Bindings) b,
        bool x_aligned16,
        uint4 pw_g,
        uint4 pw_u,
        float ws_g,
        float wb_g,
        float ws_u,
        float wb_u,
        size_t k_off,
        ushort4 q4_mask_h,
        half4 q4_bias_h,
        thread float& acc_g,
        thread float& acc_u
    ) {
        metal::float4 dp_g = metal::float4(0.0f);
        metal::float4 dp_u = metal::float4(0.0f);
        metal::float4 xs = metal::float4(0.0f);
        word8_dual<Loader>(b, k_off + 0u, x_aligned16, pw_g.x, pw_u.x, q4_mask_h, q4_bias_h, dp_g, dp_u, xs);
        word8_dual<Loader>(b, k_off + 8u, x_aligned16, pw_g.y, pw_u.y, q4_mask_h, q4_bias_h, dp_g, dp_u, xs);
        word8_dual<Loader>(b, k_off + 16u, x_aligned16, pw_g.z, pw_u.z, q4_mask_h, q4_bias_h, dp_g, dp_u, xs);
        word8_dual<Loader>(b, k_off + 24u, x_aligned16, pw_g.w, pw_u.w, q4_mask_h, q4_bias_h, dp_g, dp_u, xs);
        const float dg = (dp_g.x + dp_g.y) + (dp_g.z + dp_g.w);
        const float du = (dp_u.x + dp_u.y) + (dp_u.z + dp_u.w);
        const float sx = (xs.x + xs.y) + (xs.z + xs.w);
        acc_g = metal::fma(dg, ws_g, metal::fma(sx, wb_g, acc_g));
        acc_u = metal::fma(du, ws_u, metal::fma(sx, wb_u, acc_u));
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
        typedef typename Binding::store_t Store;

        const uint E = p.qs__op_e_dim;
        const uint I = p.qs__op_i_dim;
        const uint H = p.qs__op_h_dim;
        const uint topk = p.qs__op_topk;
        const uint slot = QS_BLOCK_IDX_Y();
        if (slot >= topk || I == 0u || H < 64u || (H & 63u) != 0u) return;

        const uint e = Loader::load_ind(b, slot);
        if (e >= E) return;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint row_in_sg = lane >> 3u;
        const uint lk = lane & 7u;
        const uint col = QS_BLOCK_IDX_X() * 8u + sgi * 4u + row_in_sg;
        const bool live_col = col < I;
        const uint col_safe = metal::min(col, I - 1u);

        const uint ng64 = H >> 6u;
        const uint nb = H >> 8u;
        const uint tail_g = ng64 - (nb << 2u);
        const size_t w_stride = size_t(H >> 3u);

        const size_t row_g = size_t(e) * size_t(2u * I) + size_t(col_safe);
        const size_t row_u = row_g + size_t(I);

        const device uint* w_base = reinterpret_cast<const device uint*>(b.qs__op_w_q);
        const device uint* w_g = w_base + row_g * w_stride;
        const device uint* w_u = w_base + row_u * w_stride;
        const size_t sb_g = row_g * size_t(ng64);
        const size_t sb_u = row_u * size_t(ng64);

        const bool x_aligned16 = Loader::is_x_aligned16(b);
        const bool w_aligned16 = (reinterpret_cast<ulong>(w_base) & 15ul) == 0ul;
        const ushort4 q4_mask_h = ushort4(0x6400u);
        const half4 q4_bias_h = half4(1024.0h);

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint bi = 0u; bi < nb; ++bi) {
                const size_t w_off = size_t(bi) * 32u + size_t(lk) * 4u;
                const size_t g_off = size_t(bi) * 4u + size_t(lk >> 1u);
                const uint4 pw_g = load_w4(w_g + w_off, w_aligned16);
                const uint4 pw_u = load_w4(w_u + w_off, w_aligned16);
                float ws_g = 0.0f, wb_g = 0.0f;
                float ws_u = 0.0f, wb_u = 0.0f;
                Loader::load_sb(b, sb_g + g_off, ws_g, wb_g);
                Loader::load_sb(b, sb_u + g_off, ws_u, wb_u);
                const size_t k_off = size_t(bi) * 256u + size_t(lk) * 32u;
                accum32_dual<Loader>(b, x_aligned16, pw_g, pw_u, ws_g, wb_g, ws_u, wb_u, k_off, q4_mask_h, q4_bias_h, acc_g, acc_u);
            }
            if (tail_g > 0u && lk < tail_g * 2u) {
                const size_t w_off = size_t(nb) * 32u + size_t(lk) * 4u;
                const size_t g_off = size_t(nb) * 4u + size_t(lk >> 1u);
                const uint4 pw_g = load_w4(w_g + w_off, w_aligned16);
                const uint4 pw_u = load_w4(w_u + w_off, w_aligned16);
                float ws_g = 0.0f, wb_g = 0.0f;
                float ws_u = 0.0f, wb_u = 0.0f;
                Loader::load_sb(b, sb_g + g_off, ws_g, wb_g);
                Loader::load_sb(b, sb_u + g_off, ws_u, wb_u);
                const size_t k_off = size_t(nb) * 256u + size_t(lk) * 32u;
                accum32_dual<Loader>(b, x_aligned16, pw_g, pw_u, ws_g, wb_g, ws_u, wb_u, k_off, q4_mask_h, q4_bias_h, acc_g, acc_u);
            }
        }

        acc_g += metal::simd_shuffle_xor(acc_g, ushort(1));
        acc_g += metal::simd_shuffle_xor(acc_g, ushort(2));
        acc_g += metal::simd_shuffle_xor(acc_g, ushort(4));
        acc_u += metal::simd_shuffle_xor(acc_u, ushort(1));
        acc_u += metal::simd_shuffle_xor(acc_u, ushort(2));
        acc_u += metal::simd_shuffle_xor(acc_u, ushort(4));

        if (lk == 0u && live_col) {
            Store::storeSwiglu(b, size_t(slot) * size_t(I) + size_t(col), acc_g, acc_u);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Composable M=1 Q4-G64 MoE Decode Stage 2 + Weighted TopK Sum + Shared Expert Gate Add
/// (`Binding::in_t` -> `Binding::store_t`).
/// Grid: `(ceilDiv(h_dim, 8), 1, 1)`, TG: `(64, 1, 1)`.
struct Q4G64MoeDecodeS2SumSharedCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint4 load_w4(const device uint* wp, bool w_aligned16) {
        return w_aligned16 ? *(const device uint4*)wp : uint4(wp[0], wp[1], wp[2], wp[3]);
    }

    template <typename Loader, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void word8(
        QS_CONST_REF(Bindings) b,
        size_t act_row_base,
        size_t k_idx,
        bool act_aligned16,
        uint uv,
        ushort4 q4_mask_h,
        half4 q4_bias_h,
        thread metal::float4& dp,
        thread metal::float4& xs
    ) {
        const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
        const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
        const metal::float4 w0 = metal::float4(as_type<half4>(nl | q4_mask_h) - q4_bias_h);
        const metal::float4 w1 = metal::float4(as_type<half4>(nh | q4_mask_h) - q4_bias_h);
        metal::float4 x0, x1;
        Loader::load_act8(b, act_row_base, k_idx, act_aligned16, x0, x1);
        dp = metal::fma(x0, w0, dp);
        dp = metal::fma(x1, w1, dp);
        xs += x0;
        xs += x1;
    }

    template <typename Loader, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void accum32(
        QS_CONST_REF(Bindings) b,
        size_t act_row_base,
        bool act_aligned16,
        uint4 pw,
        float ws,
        float wb,
        size_t k_off,
        ushort4 q4_mask_h,
        half4 q4_bias_h,
        thread float& acc
    ) {
        metal::float4 dp = metal::float4(0.0f);
        metal::float4 xs = metal::float4(0.0f);
        word8<Loader>(b, act_row_base, k_off + 0u, act_aligned16, pw.x, q4_mask_h, q4_bias_h, dp, xs);
        word8<Loader>(b, act_row_base, k_off + 8u, act_aligned16, pw.y, q4_mask_h, q4_bias_h, dp, xs);
        word8<Loader>(b, act_row_base, k_off + 16u, act_aligned16, pw.z, q4_mask_h, q4_bias_h, dp, xs);
        word8<Loader>(b, act_row_base, k_off + 24u, act_aligned16, pw.w, q4_mask_h, q4_bias_h, dp, xs);
        const float d = (dp.x + dp.y) + (dp.z + dp.w);
        const float sx = (xs.x + xs.y) + (xs.z + xs.w);
        acc = metal::fma(d, ws, metal::fma(sx, wb, acc));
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
        typedef typename Binding::store_t Store;

        const uint E = p.qs__op_e_dim;
        const uint H = p.qs__op_h_dim;
        const uint I = p.qs__op_i_dim;
        const uint topk = p.qs__op_topk;
        if (H == 0u || I < 64u || (I & 63u) != 0u) return;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint row_in_sg = lane >> 3u;
        const uint lk = lane & 7u;
        const uint col = QS_BLOCK_IDX_X() * 8u + sgi * 4u + row_in_sg;
        const bool live_col = col < H;
        const uint col_safe = metal::min(col, H - 1u);

        const uint ng64 = I >> 6u;
        const uint nb = I >> 8u;
        const uint tail_g = ng64 - (nb << 2u);
        const size_t w_stride = size_t(I >> 3u);

        const device uint* w_base = reinterpret_cast<const device uint*>(b.qs__op_w_q);
        const bool act_aligned16 = Loader::is_act_aligned16(b);
        const bool w_aligned16 = (reinterpret_cast<ulong>(w_base) & 15ul) == 0ul;
        const ushort4 q4_mask_h = ushort4(0x6400u);
        const half4 q4_bias_h = half4(1024.0h);

        float total = 0.0f;
        for (uint slot = 0u; slot < topk; ++slot) {
            const uint e = Loader::load_ind(b, slot);
            if (e >= E) continue;
            const float rw = Loader::load_score(b, slot);

            const size_t act_row_base = size_t(slot) * size_t(I);
            const size_t w_row_idx = size_t(e) * size_t(H) + size_t(col_safe);
            const device uint* w_row = w_base + w_row_idx * w_stride;
            const size_t sb_base = w_row_idx * size_t(ng64);

            float acc = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint bi = 0u; bi < nb; ++bi) {
                    const uint4 pw = load_w4(w_row + size_t(bi) * 32u + size_t(lk) * 4u, w_aligned16);
                    const size_t g_off = size_t(bi) * 4u + size_t(lk >> 1u);
                    float ws = 0.0f, wb = 0.0f;
                    Loader::load_sb(b, sb_base + g_off, ws, wb);
                    const size_t k_off = size_t(bi) * 256u + size_t(lk) * 32u;
                    accum32<Loader>(b, act_row_base, act_aligned16, pw, ws, wb, k_off, q4_mask_h, q4_bias_h, acc);
                }
                if (tail_g > 0u && lk < tail_g * 2u) {
                    const uint4 pw_t = load_w4(w_row + size_t(nb) * 32u + size_t(lk) * 4u, w_aligned16);
                    const size_t g_t = size_t(nb) * 4u + size_t(lk >> 1u);
                    float ws_t = 0.0f, wb_t = 0.0f;
                    Loader::load_sb(b, sb_base + g_t, ws_t, wb_t);
                    const size_t k_t = size_t(nb) * 256u + size_t(lk) * 32u;
                    accum32<Loader>(b, act_row_base, act_aligned16, pw_t, ws_t, wb_t, k_t, q4_mask_h, q4_bias_h, acc);
                }
            }

            acc += metal::simd_shuffle_xor(acc, ushort(1));
            acc += metal::simd_shuffle_xor(acc, ushort(2));
            acc += metal::simd_shuffle_xor(acc, ushort(4));
            total += rw * acc;
        }

        if (lk == 0u && live_col) {
            Store::storeSumShared(b, size_t(col), total);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_Q4_G64_MOE_DECODE_QKH_HPP
