// SPDX-License-Identifier: Apache-2.0
// MoE routing with stock MLX's result (`MoeRouterTopkMlxCore`), one launch for:
//
//   gates  = softmax(logits, precise=True)          // bf16 in, f32 sums, bf16 out
//   inds   = argpartition(gates, kth=-k)[..., -k:]
//   scores = take_along_axis(gates, inds)
//   scores = scores / scores.sum()                  // bf16 sum
//
// - The probabilities are ranked after rounding to bf16, which makes ties. MLX runs argpartition as
//   a stable ascending sort, so of equal probabilities the highest expert index wins.
// - Outputs are in stock's order: ascending (probability, index).
// - MLX's block softmax gives thread `s * 32 + lane` the 4 logits at 4 times its index. One simdgroup
//   holds both of MLX's simdgroups (s = 0, 1 for 256 experts) and reduces them in the same order.
//
// Grid: (1, M, 1), TG: (32, 1, 1), no threadgroup memory. 1..256 experts, k 1..16.

#ifndef QS_QWEN4_MODEL_MOE_ROUTER_TOPK_MLX_QKH_HPP
#define QS_QWEN4_MODEL_MOE_ROUTER_TOPK_MLX_QKH_HPP

namespace qs_hooks {

struct MoeRouterLogitsBf16Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_logits[ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 load4(QS_CONST_REF(Bindings) b, size_t row_base, uint e, uint num_e) {
        const device bfloat* l = reinterpret_cast<const device bfloat*>(b.qs__op_logits) + row_base;
        float4 v = float4(-INFINITY);
        if (e + 4u <= num_e) return float4(float(l[e]), float(l[e + 1u]), float(l[e + 2u]), float(l[e + 3u]));
        if (e < num_e) v.x = float(l[e]);
        if (e + 1u < num_e) v.y = float(l[e + 1u]);
        if (e + 2u < num_e) v.z = float(l[e + 2u]);
        return v;
    }
#endif
};

struct MoeRouterIndsU32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)v;
        ctx.qs__op_inds[ctx.col_idx] = 0u;
        return 0u;
    }
};

struct MoeRouterScoresBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_scores[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store(QS_CONST_REF(Bindings) b, size_t at, uint expert, bfloat score) {
        reinterpret_cast<device uint*>(b.qs__op_inds)[at] = expert;
        reinterpret_cast<device bfloat*>(b.qs__op_scores)[at] = score;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct MoeRouterTopkMlxCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// Sort key of the 4 experts from `e`: bf16 probability bits, then the index. 0 is "no expert".
    static QS_DEVICE QS_FORCEINLINE uint4 keys(float4 p, uint e, uint num_e) {
        const uint4 idx = uint4(e, e + 1u, e + 2u, e + 3u);
        const uint4 bits = uint4(
            as_type<ushort>(static_cast<bfloat>(p.x)), as_type<ushort>(static_cast<bfloat>(p.y)),
            as_type<ushort>(static_cast<bfloat>(p.z)), as_type<ushort>(static_cast<bfloat>(p.w)));
        return metal::select(uint4(0u), ((bits + 1u) << 8u) | idx, idx < num_e);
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
        typedef typename Binding::store_t::node_t Store;

        const uint num_e = p.qs__op_num_experts;
        const uint topk = p.qs__op_topk;
        const uint row = QS_BLOCK_IDX_Y();
        const uint lane = QS_HW_LANE_ID() & 31u;
        const size_t row_base = size_t(row) * size_t(num_e);
        const uint e0 = lane * 4u;
        const uint e1 = 128u + e0;
        const float4 l0 = Loader::load4(b, row_base, e0, num_e);
        const float4 l1 = Loader::load4(b, row_base, e1, num_e);

        // IEEE-754 bit check for any NaN logit in the row (`max`/`simd_max` swallow NaN).
        // Out-of-range lanes are padded with `-INFINITY` (`0x7F800000u`), which is not `> 0x7F800000u`.
        const uint4 u0 = as_type<uint4>(l0) & 0x7FFFFFFFu;
        const uint4 u1 = as_type<uint4>(l1) & 0x7FFFFFFFu;
        const uint4 umax = metal::max(u0, u1);
        const uint lane_max_bits = metal::max(metal::max(umax.x, umax.y), metal::max(umax.z, umax.w));
        const bool has_nan = metal::simd_any(lane_max_bits > 0x7F800000u);

        const float m0 = metal::simd_max(metal::max(metal::max(l0.x, l0.y), metal::max(l0.z, l0.w)));
        const float m1 = metal::simd_max(metal::max(metal::max(l1.x, l1.y), metal::max(l1.z, l1.w)));
        const float top = has_nan ? NAN : metal::max(m0, m1);

        const float4 x0 = metal::fast::exp(l0 - top);
        const float4 x1 = metal::fast::exp(l1 - top);
        const float s0 = metal::simd_sum(((x0.x + x0.y) + x0.z) + x0.w);
        const float s1 = metal::simd_sum(((x1.x + x1.y) + x1.z) + x1.w);
        const float norm = has_nan ? NAN : (1.0f / (s0 + s1));

        uint4 k0 = keys(x0 * norm, e0, num_e);
        uint4 k1 = keys(x1 * norm, e1, num_e);
        uint mine = 0u;
        for (uint r = 0u; r < topk; ++r) {
            const uint4 m = metal::max(k0, k1);
            const uint best = metal::simd_max(metal::max(metal::max(m.x, m.y), metal::max(m.z, m.w)));
            k0 = metal::select(k0, uint4(0u), k0 == best);
            k1 = metal::select(k1, uint4(0u), k1 == best);
            if (lane == topk - 1u - r) mine = best;
        }

        // MLX's small row reduce: a bf16 sum in ascending order.
        const float prob = float(as_type<bfloat>(ushort((mine >> 8u) - 1u)));
        float total = 0.0f;
        for (uint j = 0u; j < topk; ++j) {
            total = float(static_cast<bfloat>(metal::simd_shuffle(prob, ushort(j)) + total));
        }
        if (lane < topk) {
            Store::store(b, size_t(row) * size_t(topk) + size_t(lane), mine & 255u, static_cast<bfloat>(prob / total));
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_MOE_ROUTER_TOPK_MLX_QKH_HPP
