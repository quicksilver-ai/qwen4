// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Tree-Aware Dense GQA SDPA (`DenseSdpaTreeD256Core`):
//   `qwen4_dense_sdpa_tree_d256_bf16` (compiled with `MathMode.mlx_safe` matching `kg_ops_sdpa`, 4352 B SMEM, 0 stack allocas).
//
// Matches Quicksilver's `qs_dense_sdpa_mlx_bf16` (Stock MLX `sdpa_vector` for D == 256)
// LINE-FOR-LINE (0-ULP bit-exact) for speculative verify trees AND linear chains (`1 <= SQ <= 16`)
// while reading directly from:
//   - persistent KV history `k_hist, v_hist [1, HKV, hist_kv_cap, 256]` for `0 <= k < kv_pos`, and
//   - candidate KV `k_cand, v_cand [1, HKV, cand_kv_cap, 256]` along each node's exact root-to-node
//     ancestor path encoded in `anc_masks[sq]` (bit `j == 1` iff candidate `j` lies on `root..sq`;
//     if `anc_masks[sq] == 0`, falls back to linear causal `0..sq`).
//
// Eliminates both per-layer `kvAppendPairBf16` (`k_cat`/`v_cat`) history copies AND `[1,1,M,total_kv]`
// BF16 dense tree masks, AND guarantees every tree/chain node produces the exact same BF16 output
// as running sequential `M=1` `qs.ops.sdpa` along that node's root-to-node path.
//
// Grid: `(SQ, HQ, 1)`, TG: `(1024, 1, 1)` (32 simdgroups x 32 lanes), SMEM: 4352 B.

#ifndef QS_QWEN4_MODEL_DENSE_SDPA_TREE_QKH_HPP
#define QS_QWEN4_MODEL_DENSE_SDPA_TREE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_math>
#include <metal_simdgroup>
#endif

namespace qs_hooks {

struct DenseSdpaTreeLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* qPtr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_q) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* kHistPtr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_k_hist) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* vHistPtr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_v_hist) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* kCandPtr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_k_cand) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* vCandPtr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_v_cand) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint loadAncMask(QS_CONST_REF(Bindings) b, uint sq) {
        return reinterpret_cast<const device uint*>(b.qs__op_anc_masks)[sq];
    }
#endif
};

struct DenseSdpaTreeStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store8(
        QS_CONST_REF(Bindings) b,
        size_t off,
        float o0,
        float o1,
        float o2,
        float o3,
        float o4,
        float o5,
        float o6,
        float o7
    ) {
        device bfloat* dst = reinterpret_cast<device bfloat*>(b.qs__op_out) + off;
        dst[0] = bfloat(o0);
        dst[1] = bfloat(o1);
        dst[2] = bfloat(o2);
        dst[3] = bfloat(o3);
        dst[4] = bfloat(o4);
        dst[5] = bfloat(o5);
        dst[6] = bfloat(o6);
        dst[7] = bfloat(o7);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct DenseSdpaTreeD256Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint sq = QS_BLOCK_IDX_X();
        const uint hq = QS_BLOCK_IDX_Y();
        if (sq >= p.qs__op_sq_len || hq >= p.qs__op_hq) return;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint gqa = p.qs__op_hq / p.qs__op_hkv;
        const uint hkv = hq / gqa;

        // Decode topological root-to-sq ancestor path into 2 x u32 nibble packs (0 stack allocas, SQ <= 16).
        const uint raw_mask = Loader::loadAncMask(b, sq);
        const uint mask = (raw_mask != 0u) ? raw_mask : ((1u << (sq + 1u)) - 1u);
        uint path_lo = 0u;
        uint path_hi = 0u;
        uint depth_len = 0u;
        uint rem_mask = mask;
        while (rem_mask != 0u) {
            const uint bit_idx = metal::ctz(rem_mask);
            if (depth_len < 8u) {
                path_lo |= (bit_idx & 0xFu) << (depth_len * 4u);
            } else if (depth_len < 16u) {
                path_hi |= (bit_idx & 0xFu) << ((depth_len - 8u) * 4u);
            }
            depth_len += 1u;
            rem_mask &= (rem_mask - 1u);
        }

        const uint kv_pos = p.qs__op_kv_pos;
        const uint max_k = kv_pos + depth_len;
        const uint d_base = lane * 8u;
        const float scale = as_type<float>(p.qs__op_scale_bits);

        const size_t q_off = (size_t(hq) * size_t(p.qs__op_sq_len) + size_t(sq)) * 256ul + size_t(d_base);
        const device bfloat* q_ptr = Loader::qPtr(b, q_off);
        const device bfloat* kh_base = Loader::kHistPtr(b, size_t(hkv) * size_t(p.qs__op_hist_kv_cap) * 256ul + size_t(d_base));
        const device bfloat* vh_base = Loader::vHistPtr(b, size_t(hkv) * size_t(p.qs__op_hist_kv_cap) * 256ul + size_t(d_base));
        const device bfloat* kc_base = Loader::kCandPtr(b, size_t(hkv) * size_t(p.qs__op_cand_kv_cap) * 256ul + size_t(d_base));
        const device bfloat* vc_base = Loader::vCandPtr(b, size_t(hkv) * size_t(p.qs__op_cand_kv_cap) * 256ul + size_t(d_base));

        // Exact scalarized register copy of `qs_dense_sdpa_mlx_bf16` (D == 256, zero local arrays).
        const float q0 = scale * float(q_ptr[0]);
        const float q1 = scale * float(q_ptr[1]);
        const float q2 = scale * float(q_ptr[2]);
        const float q3 = scale * float(q_ptr[3]);
        const float q4 = scale * float(q_ptr[4]);
        const float q5 = scale * float(q_ptr[5]);
        const float q6 = scale * float(q_ptr[6]);
        const float q7 = scale * float(q_ptr[7]);

        float o0 = 0.0f;
        float o1 = 0.0f;
        float o2 = 0.0f;
        float o3 = 0.0f;
        float o4 = 0.0f;
        float o5 = 0.0f;
        float o6 = 0.0f;
        float o7 = 0.0f;

        float max_score = -metal::numeric_limits<float>::max();
        float sum_exp_score = 0.0f;

        for (uint k = sgi; k < max_k; k += 32u) {
            const device bfloat* k_row;
            const device bfloat* v_row;
            if (k < kv_pos) {
                const size_t row_off = size_t(k) * 256ul;
                k_row = kh_base + row_off;
                v_row = vh_base + row_off;
            } else {
                const uint step = k - kv_pos;
                const uint cand_idx = (step < 8u)
                    ? ((path_lo >> (step * 4u)) & 0xFu)
                    : ((path_hi >> ((step - 8u) * 4u)) & 0xFu);
                const size_t row_off = size_t(cand_idx) * 256ul;
                k_row = kc_base + row_off;
                v_row = vc_base + row_off;
            }

            float score = 0.0f;
            score += q0 * float(k_row[0]);
            score += q1 * float(k_row[1]);
            score += q2 * float(k_row[2]);
            score += q3 * float(k_row[3]);
            score += q4 * float(k_row[4]);
            score += q5 * float(k_row[5]);
            score += q6 * float(k_row[6]);
            score += q7 * float(k_row[7]);
            score = metal::simd_sum(score);

            const float new_max = metal::max(max_score, score);
            const float factor = metal::fast::exp(max_score - new_max);
            const float exp_score = metal::fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;

            o0 = o0 * factor + exp_score * float(v_row[0]);
            o1 = o1 * factor + exp_score * float(v_row[1]);
            o2 = o2 * factor + exp_score * float(v_row[2]);
            o3 = o3 * factor + exp_score * float(v_row[3]);
            o4 = o4 * factor + exp_score * float(v_row[4]);
            o5 = o5 * factor + exp_score * float(v_row[5]);
            o6 = o6 * factor + exp_score * float(v_row[6]);
            o7 = o7 * factor + exp_score * float(v_row[7]);
        }

        threadgroup float* outputs = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* max_scores = reinterpret_cast<threadgroup float*>(smem + 4096u);
        threadgroup float* sum_exp_scores = reinterpret_cast<threadgroup float*>(smem + 4224u);

        if (lane == 0u) {
            max_scores[sgi] = max_score;
            sum_exp_scores[sgi] = sum_exp_score;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        max_score = max_scores[lane];
        const float new_max = metal::simd_max(max_score);
        const float factor = metal::fast::exp(max_score - new_max);
        sum_exp_score = metal::simd_sum(sum_exp_scores[lane] * factor);

        #define QS_DENSE_SDPA_TREE_REDUCE(oi) \
            outputs[lane * 32u + sgi] = oi; \
            threadgroup_barrier(metal::mem_flags::mem_threadgroup); \
            oi = metal::simd_sum(outputs[sgi * 32u + lane] * factor); \
            oi = (sum_exp_score == 0.0f) ? oi : (oi / sum_exp_score); \
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        QS_DENSE_SDPA_TREE_REDUCE(o0)
        QS_DENSE_SDPA_TREE_REDUCE(o1)
        QS_DENSE_SDPA_TREE_REDUCE(o2)
        QS_DENSE_SDPA_TREE_REDUCE(o3)
        QS_DENSE_SDPA_TREE_REDUCE(o4)
        QS_DENSE_SDPA_TREE_REDUCE(o5)
        QS_DENSE_SDPA_TREE_REDUCE(o6)
        QS_DENSE_SDPA_TREE_REDUCE(o7)
        #undef QS_DENSE_SDPA_TREE_REDUCE

        if (lane == 0u) {
            const size_t out_off = (size_t(hq) * size_t(p.qs__op_sq_len) + size_t(sq)) * 256ul + size_t(sgi * 8u);
            Store::store8(b, out_off, o0, o1, o2, o3, o4, o5, o6, o7);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_DENSE_SDPA_TREE_QKH_HPP
