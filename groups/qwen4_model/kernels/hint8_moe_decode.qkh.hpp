// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 HINT8 (Block-256 Rotated INT8) Small-M (M >= 1) MoE Decode Cores:
//   1. `Hint8MoeDecodeS1Core` (`qwen4_hint8_moe_decode_s1`):
//      Small-M HINT8 Stage 1 (`gate_up`) GEMV reading pre-rotated `x_rot [M, K]` bf16 and
//      `[E, N, K]` int8 weights with `[E, K/256, N]` f32 scales (`EBN` layout) into `[M * topk, N]` bf16.
//      Grid: `(ceilDiv(N, 8), topk, M)`, TG: `(64, 1, 1)` (2 SGs x 4 rows x 8 lanes/row).
//      Row-independent across `tok = blockIdx.z` -> 0-ULP bit-identical for all `M >= 1`.
//   2. `Hint8MoeDecodeS2WsumSharedCore` (`qwen4_hint8_moe_decode_s2_wsum_shared`):
//      Small-M HINT8 Stage 2 (`down`) GEMV + weighted top-k sum + inline `sigmoid(sg_logit) * sh_down`.
//      Grid: `(ceilDiv(H, 4), M, 1)`, TG: `(32, 1, 1)` (1 SG x 4 rows x 8 lanes/row; 512 TGs/tok @ H=2048).
//      Row-independent across `tok = blockIdx.y` -> 0-ULP bit-identical for all `M >= 1`.
//
// Zero SMEM, zero threadgroup barriers, zero private stack allocas, deterministic `simd_shuffle_xor(1,2,4)`.

#ifndef QS_QWEN4_MODEL_HINT8_MOE_DECODE_QKH_HPP
#define QS_QWEN4_MODEL_HINT8_MOE_DECODE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct Hint8MoeS1Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_ind(QS_CONST_REF(Bindings) b, uint slot) {
        return reinterpret_cast<const device uint*>(b.qs__op_inds)[slot];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_scale(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_w_s)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_x16(
        QS_CONST_REF(Bindings) b,
        size_t k_idx,
        thread metal::float4& x0,
        thread metal::float4& x1,
        thread metal::float4& x2,
        thread metal::float4& x3
    ) {
        const device uint4* xp = reinterpret_cast<const device uint4*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_x_rot) + k_idx);
        const uint4 u0 = xp[0];
        const uint4 u1 = xp[1];
        x0 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
        x1 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
        x2 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
        x3 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
    }
#endif
};

struct Hint8MoeS1Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[idx] = bfloat(v);
    }
#endif
};

struct Hint8MoeS2Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_rot[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_ind(QS_CONST_REF(Bindings) b, uint slot) {
        return reinterpret_cast<const device uint*>(b.qs__op_inds)[slot];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_score(QS_CONST_REF(Bindings) b, uint slot) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_scores)[slot]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_scale(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_w_s)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_act16(
        QS_CONST_REF(Bindings) b,
        size_t row_base,
        size_t k_idx,
        thread metal::float4& x0,
        thread metal::float4& x1,
        thread metal::float4& x2,
        thread metal::float4& x3
    ) {
        const device uint4* xp = reinterpret_cast<const device uint4*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_act_rot) + row_base + k_idx);
        const uint4 u0 = xp[0];
        const uint4 u1 = xp[1];
        x0 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
        x1 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
        x2 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
        x3 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
    }
#endif
};

struct Hint8MoeS2SharedStore {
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
        uint tok,
        size_t h_dim,
        size_t col,
        float total
    ) {
        const float sg_l = float(reinterpret_cast<const device bfloat*>(b.qs__op_sg_logit)[tok]);
        const float sg_w = 1.0f / (1.0f + metal::exp(-sg_l));
        const size_t out_idx = size_t(tok) * h_dim + col;
        const float sh = float(reinterpret_cast<const device bfloat*>(b.qs__op_sh_down)[out_idx]);
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[out_idx] = bfloat(total + sg_w * sh);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE float qs_hint8_dot16_u4(
    uint4 w4,
    metal::float4 x0,
    metal::float4 x1,
    metal::float4 x2,
    metal::float4 x3
) {
    const char4 c0 = as_type<char4>(w4.x);
    const char4 c1 = as_type<char4>(w4.y);
    const char4 c2 = as_type<char4>(w4.z);
    const char4 c3 = as_type<char4>(w4.w);
    const metal::float4 w0 = metal::float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const metal::float4 w1 = metal::float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const metal::float4 w2 = metal::float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const metal::float4 w3 = metal::float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
    return (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
}
#endif

/// Composable Small-M (M >= 1) HINT8 MoE Decode Stage 1 (`gate_up`, `[M, K] bf16 x [E, N, K] i8 -> [M * topk, N] bf16`).
/// Grid: `(ceilDiv(n_dim, 8), topk, m_rows)`, TG: `(64, 1, 1)` (8 rows/TG, 8 lanes/row, 32 elems/lane/blk).
struct Hint8MoeDecodeS1Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        #pragma clang fp reassociate(off)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint e_dim = p.qs__op_e_dim;
        const uint n_dim = p.qs__op_n_dim;
        const uint k_dim = p.qs__op_k_dim;
        const uint topk = p.qs__op_topk;

        const uint slot_in_tok = QS_BLOCK_IDX_Y();
        if (slot_in_tok >= topk) return;
        const uint tok = QS_BLOCK_IDX_Z();
        const uint slot = tok * topk + slot_in_tok;

        const uint tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const uint row_in_tg = tid >> 3;
        const uint lane_in_row = tid & 7u;
        const uint row = QS_BLOCK_IDX_X() * 8u + row_in_tg;
        if (row >= n_dim) return;

        const uint exp_id = Loader::load_ind(b, slot);
        if (exp_id >= e_dim) {
            if (lane_in_row == 0u) Store::store(b, size_t(slot) * size_t(n_dim) + size_t(row), 0.0f);
            return;
        }

        const uint nb = k_dim >> 8;
        const size_t global_row = size_t(exp_id) * size_t(n_dim) + size_t(row);
        const device int8_t* w_row = reinterpret_cast<const device int8_t*>(b.qs__op_w_q) + global_row * size_t(k_dim);
        const size_t s_exp_base = size_t(exp_id) * size_t(nb) * size_t(n_dim) + size_t(row);
        const size_t x_row_base = size_t(tok) * size_t(k_dim);

        float acc = 0.0f;
        for (uint blk = 0u; blk < nb; ++blk) {
            const size_t k_off = size_t(blk) * 256u + size_t(lane_in_row) * 32u;
            const device uint4* wp = reinterpret_cast<const device uint4*>(w_row + k_off);
            const uint4 w4_0 = wp[0];
            const uint4 w4_1 = wp[1];

            metal::float4 x0, x1, x2, x3;
            Loader::load_x16(b, x_row_base + k_off, x0, x1, x2, x3);
            const float d0 = qs_hint8_dot16_u4(w4_0, x0, x1, x2, x3);

            Loader::load_x16(b, x_row_base + k_off + 16u, x0, x1, x2, x3);
            const float d1 = qs_hint8_dot16_u4(w4_1, x0, x1, x2, x3);

            const float ws = Loader::load_scale(b, s_exp_base + size_t(blk) * size_t(n_dim));
            acc = metal::fma(d0 + d1, ws, acc);
        }

        acc += metal::simd_shuffle_xor(acc, ushort(1));
        acc += metal::simd_shuffle_xor(acc, ushort(2));
        acc += metal::simd_shuffle_xor(acc, ushort(4));

        if (lane_in_row == 0u) {
            Store::store(b, size_t(slot) * size_t(n_dim) + size_t(row), acc);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Composable Small-M (M >= 1) HINT8 MoE Decode Stage 2 + Weighted Sum + Inline Shared Gate.
/// Grid: `(ceilDiv(h_dim, 4), m_rows, 1)`, TG: `(32, 1, 1)` (4 rows/TG, 8 lanes/row -> 512 TGs/tok @ H=2048).
struct Hint8MoeDecodeS2WsumSharedCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        #pragma clang fp reassociate(off)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint e_dim = p.qs__op_e_dim;
        const uint h_dim = p.qs__op_h_dim;
        const uint i_dim = p.qs__op_i_dim;
        const uint topk = p.qs__op_topk;

        const uint tok = QS_BLOCK_IDX_Y();
        const uint slot_base = tok * topk;

        const uint tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const uint row_in_tg = tid >> 3;
        const uint lane_in_row = tid & 7u;
        const uint col = QS_BLOCK_IDX_X() * 4u + row_in_tg;
        if (col >= h_dim) return;

        const uint nb = i_dim >> 8;
        const device int8_t* w_base = reinterpret_cast<const device int8_t*>(b.qs__op_w_q);

        float total = 0.0f;
        for (uint s = 0u; s < topk; ++s) {
            const uint slot = slot_base + s;
            const uint exp_id = Loader::load_ind(b, slot);
            if (exp_id >= e_dim) continue;
            const float sc = Loader::load_score(b, slot);

            const size_t global_row = size_t(exp_id) * size_t(h_dim) + size_t(col);
            const device int8_t* w_row = w_base + global_row * size_t(i_dim);
            const size_t s_exp_base = size_t(exp_id) * size_t(nb) * size_t(h_dim) + size_t(col);
            const size_t act_row = size_t(slot) * size_t(i_dim);

            float acc = 0.0f;
            for (uint blk = 0u; blk < nb; ++blk) {
                const size_t k_off = size_t(blk) * 256u + size_t(lane_in_row) * 32u;
                const device uint4* wp = reinterpret_cast<const device uint4*>(w_row + k_off);
                const uint4 w4_0 = wp[0];
                const uint4 w4_1 = wp[1];

                metal::float4 x0, x1, x2, x3;
                Loader::load_act16(b, act_row, k_off, x0, x1, x2, x3);
                const float d0 = qs_hint8_dot16_u4(w4_0, x0, x1, x2, x3);

                Loader::load_act16(b, act_row, k_off + 16u, x0, x1, x2, x3);
                const float d1 = qs_hint8_dot16_u4(w4_1, x0, x1, x2, x3);

                const float ws = Loader::load_scale(b, s_exp_base + size_t(blk) * size_t(h_dim));
                acc = metal::fma(d0 + d1, ws, acc);
            }
            total = metal::fma(sc, acc, total);
        }

        total += metal::simd_shuffle_xor(total, ushort(1));
        total += metal::simd_shuffle_xor(total, ushort(2));
        total += metal::simd_shuffle_xor(total, ushort(4));

        if (lane_in_row == 0u) {
            Store::storeSumShared(b, tok, size_t(h_dim), size_t(col), total);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_HINT8_MOE_DECODE_QKH_HPP
