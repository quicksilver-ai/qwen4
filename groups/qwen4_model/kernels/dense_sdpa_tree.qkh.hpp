// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Tree-Aware Dense GQA SDPA (`DenseSdpaTreeD256Core`):
//   `qwen4_dense_sdpa_tree_d256_bf16` (compiled with `MathMode.mlx_safe` matching `kg_ops_sdpa`,
//   16384 B conflict-free XOR-swizzled SMEM, 5 barriers, 0 stack allocas).
//
// Matches Quicksilver's `qs_dense_sdpa_mlx_bf16` (Stock MLX `sdpa_vector` for D == 256)
// LINE-FOR-LINE (0-ULP bit-exact on all finite inputs, plus Rule O4 NaN propagation) for
// speculative verify trees AND linear chains (`1 <= SQ <= 16`) while reading directly from:
//   - persistent KV history `k_hist, v_hist [1, HKV, hist_kv_cap, 256]` for `0 <= k < kv_pos`, and
//   - candidate KV `k_cand, v_cand [1, HKV, cand_kv_cap, 256]` along each node's exact root-to-node
//     ancestor path encoded in `anc_masks[sq]` (bit `j == 1` iff candidate `j` lies on `root..sq`;
//     if `anc_masks[sq] == 0`, falls back to linear causal `0..sq`).
//
// Eliminates both per-layer `kvAppendPairBf16` (`k_cat`/`v_cat`) history copies AND `[1,1,M,total_kv]`
// BF16 dense tree masks, AND guarantees every tree/chain node produces the exact same BF16 output
// as running sequential `M=1` `qs.ops.sdpa` along that node's root-to-node path.
//
// Grid: `(SQ, HQ, 1)`, TG: `(1024, 1, 1)` (32 simdgroups x 32 lanes, required by Rule O1 to preserve
// exact `BN=32` online-softmax reduction order vs `qs_dense_sdpa_mlx_bf16`), SMEM: 16384 B.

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
    static QS_DEVICE QS_FORCEINLINE const device vec<bfloat, 4>* qPtr4(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device vec<bfloat, 4>*>(reinterpret_cast<const device bfloat*>(b.qs__op_q) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device vec<bfloat, 4>* kHistPtr4(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device vec<bfloat, 4>*>(reinterpret_cast<const device bfloat*>(b.qs__op_k_hist) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device vec<bfloat, 4>* vHistPtr4(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device vec<bfloat, 4>*>(reinterpret_cast<const device bfloat*>(b.qs__op_v_hist) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device vec<bfloat, 4>* kCandPtr4(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device vec<bfloat, 4>*>(reinterpret_cast<const device bfloat*>(b.qs__op_k_cand) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device vec<bfloat, 4>* vCandPtr4(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device vec<bfloat, 4>*>(reinterpret_cast<const device bfloat*>(b.qs__op_v_cand) + off);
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
        device vec<bfloat, 4>* dst4 = reinterpret_cast<device vec<bfloat, 4>*>(
            reinterpret_cast<device bfloat*>(b.qs__op_out) + off
        );
        dst4[0] = vec<bfloat, 4>(bfloat(o0), bfloat(o1), bfloat(o2), bfloat(o3));
        dst4[1] = vec<bfloat, 4>(bfloat(o4), bfloat(o5), bfloat(o6), bfloat(o7));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct DenseSdpaTreeD256Core {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE bool isNanF32(float x) {
        return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
    }

    // Rule O4: propagate NaN rather than letting `metal::max` / `air.fmax` swallow it.
    static QS_DEVICE QS_FORCEINLINE float maxNanF32(float a, float b) {
        if (isNanF32(a) || isNanF32(b)) return a + b;
        return (a > b) ? a : b;
    }
#endif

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
        const device vec<bfloat, 4>* q_ptr4 = Loader::qPtr4(b, q_off);
        const device vec<bfloat, 4>* kh_base4 = Loader::kHistPtr4(b, size_t(hkv) * size_t(p.qs__op_hist_kv_cap) * 256ul + size_t(d_base));
        const device vec<bfloat, 4>* vh_base4 = Loader::vHistPtr4(b, size_t(hkv) * size_t(p.qs__op_hist_kv_cap) * 256ul + size_t(d_base));
        const device vec<bfloat, 4>* kc_base4 = Loader::kCandPtr4(b, size_t(hkv) * size_t(p.qs__op_cand_kv_cap) * 256ul + size_t(d_base));
        const device vec<bfloat, 4>* vc_base4 = Loader::vCandPtr4(b, size_t(hkv) * size_t(p.qs__op_cand_kv_cap) * 256ul + size_t(d_base));

        // Vectorized Q loads (2 x bfloat4 = 16 B) preserving exact register scalarization (0 allocas).
        const vec<bfloat, 4> qv0 = q_ptr4[0];
        const vec<bfloat, 4> qv1 = q_ptr4[1];
        const float q0 = scale * float(qv0[0]);
        const float q1 = scale * float(qv0[1]);
        const float q2 = scale * float(qv0[2]);
        const float q3 = scale * float(qv0[3]);
        const float q4 = scale * float(qv1[0]);
        const float q5 = scale * float(qv1[1]);
        const float q6 = scale * float(qv1[2]);
        const float q7 = scale * float(qv1[3]);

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
            const device vec<bfloat, 4>* k_row4;
            const device vec<bfloat, 4>* v_row4;
            if (k < kv_pos) {
                const size_t row_off4 = size_t(k) * 64ul; // 256 bfloats == 64 x bfloat4
                k_row4 = kh_base4 + row_off4;
                v_row4 = vh_base4 + row_off4;
            } else {
                const uint step = k - kv_pos;
                const uint cand_idx = (step < 8u)
                    ? ((path_lo >> (step * 4u)) & 0xFu)
                    : ((path_hi >> ((step - 8u) * 4u)) & 0xFu);
                const size_t row_off4 = size_t(cand_idx) * 64ul;
                k_row4 = kc_base4 + row_off4;
                v_row4 = vc_base4 + row_off4;
            }

            // Rule S4: vectorized 64-bit K/V loads (4 x bfloat4 vs 16 scalar bfloat loads/iter),
            // preserving the exact sequential FMA order of `qs_dense_sdpa_mlx_bf16` (0-ULP).
            const vec<bfloat, 4> kv0 = k_row4[0];
            const vec<bfloat, 4> kv1 = k_row4[1];
            const vec<bfloat, 4> vv0 = v_row4[0];
            const vec<bfloat, 4> vv1 = v_row4[1];

            float score = 0.0f;
            score += q0 * float(kv0[0]);
            score += q1 * float(kv0[1]);
            score += q2 * float(kv0[2]);
            score += q3 * float(kv0[3]);
            score += q4 * float(kv1[0]);
            score += q5 * float(kv1[1]);
            score += q6 * float(kv1[2]);
            score += q7 * float(kv1[3]);
            score = metal::simd_sum(score);

            const float new_max = maxNanF32(max_score, score);
            const float factor = metal::fast::exp(max_score - new_max);
            const float exp_score = metal::fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;

            o0 = o0 * factor + exp_score * float(vv0[0]);
            o1 = o1 * factor + exp_score * float(vv0[1]);
            o2 = o2 * factor + exp_score * float(vv0[2]);
            o3 = o3 * factor + exp_score * float(vv0[3]);
            o4 = o4 * factor + exp_score * float(vv1[0]);
            o5 = o5 * factor + exp_score * float(vv1[1]);
            o6 = o6 * factor + exp_score * float(vv1[2]);
            o7 = o7 * factor + exp_score * float(vv1[3]);
        }

        // Phase 1: publish per-simdgroup (max_score, sum_exp_score) in smem[0..256), then
        // reuse the full 16384 B SMEM as 4 conflict-free XOR-swizzled 32x32 transpose planes
        // (5 barriers total vs 17, 0 bank conflicts, 0-ULP identical simd_sum lane order).
        threadgroup float* outputs = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* max_scores = outputs;
        threadgroup float* sum_exp_scores = outputs + 32u;

        if (lane == 0u) {
            max_scores[sgi] = max_score;
            sum_exp_scores[sgi] = sum_exp_score;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup); // Barrier 1

        max_score = max_scores[lane];
        const float sum_exp_lane = sum_exp_scores[lane];
        const float simd_m = metal::simd_max(max_score);
        // Rule O4: propagate any NaN max_score across all 32 simdgroups.
        const float new_max = metal::simd_any(isNanF32(max_score))
            ? as_type<float>(0x7FC00000u)
            : simd_m;
        const float factor = metal::fast::exp(max_score - new_max);
        sum_exp_score = metal::simd_sum(sum_exp_lane * factor);

        // Barrier 2: finish reading max_scores/sum_exp_scores before writing outputs[0..3].
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // XOR-swizzled 32x32 transpose: for fixed sgi, `lane ^ sgi` is a bijection on 0..31
        // (zero 32-way SMEM bank conflicts on both write and read) while preserving exact lane mapping.
        const uint wr_idx = lane * 32u + (lane ^ sgi);
        const uint rd_idx = sgi * 32u + (sgi ^ lane);
        const bool sum_is_zero = (as_type<uint>(sum_exp_score) & 0x7FFFFFFFu) == 0u;

        // Batch 0: o0..o3
        outputs[0u * 1024u + wr_idx] = o0;
        outputs[1u * 1024u + wr_idx] = o1;
        outputs[2u * 1024u + wr_idx] = o2;
        outputs[3u * 1024u + wr_idx] = o3;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup); // Barrier 3

        o0 = metal::simd_sum(outputs[0u * 1024u + rd_idx] * factor);
        o1 = metal::simd_sum(outputs[1u * 1024u + rd_idx] * factor);
        o2 = metal::simd_sum(outputs[2u * 1024u + rd_idx] * factor);
        o3 = metal::simd_sum(outputs[3u * 1024u + rd_idx] * factor);
        threadgroup_barrier(metal::mem_flags::mem_threadgroup); // Barrier 4

        // Batch 1: o4..o7
        outputs[0u * 1024u + wr_idx] = o4;
        outputs[1u * 1024u + wr_idx] = o5;
        outputs[2u * 1024u + wr_idx] = o6;
        outputs[3u * 1024u + wr_idx] = o7;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup); // Barrier 5

        o4 = metal::simd_sum(outputs[0u * 1024u + rd_idx] * factor);
        o5 = metal::simd_sum(outputs[1u * 1024u + rd_idx] * factor);
        o6 = metal::simd_sum(outputs[2u * 1024u + rd_idx] * factor);
        o7 = metal::simd_sum(outputs[3u * 1024u + rd_idx] * factor);

        if (lane == 0u) {
            o0 = sum_is_zero ? o0 : (o0 / sum_exp_score);
            o1 = sum_is_zero ? o1 : (o1 / sum_exp_score);
            o2 = sum_is_zero ? o2 : (o2 / sum_exp_score);
            o3 = sum_is_zero ? o3 : (o3 / sum_exp_score);
            o4 = sum_is_zero ? o4 : (o4 / sum_exp_score);
            o5 = sum_is_zero ? o5 : (o5 / sum_exp_score);
            o6 = sum_is_zero ? o6 : (o6 / sum_exp_score);
            o7 = sum_is_zero ? o7 : (o7 / sum_exp_score);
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
