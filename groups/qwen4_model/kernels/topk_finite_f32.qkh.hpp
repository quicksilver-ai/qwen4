// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Two-Stage Deterministic F32 Top-K (K <= 64) + Non-Finite Detector:
//   1. `TopKFiniteF32Stage1Core` (`qwen4_topk_finite_f32_stage1`):
//      Single coalesced pass over `logits [M, V]` f32 per block (64 blocks/row, 256 threads/block).
//      Checks raw IEEE-754 exponent bits `((as_type<uint>(v) & 0x7F800000u) == 0x7F800000u)`
//      (immune to fast-math, catches NaN, +Inf, -Inf) setting monotone `nonfinite_flag[0] = 1u`.
//      Maintains exact descending Top-K (`K in 1..64`) in threadgroup SMEM with strict lowest-index
//      tie-breaking (`a.val > b.val || (a.val == b.val && a.idx < b.idx)`), matching CPU `candBetter`.
//      Grid: `(64, M, 1)`, TG: `(256, 1, 1)`, SMEM: 4160 B, zero private stack allocas.
//   2. `TopKFiniteF32Stage2Core` (`qwen4_topk_finite_f32_stage2`):
//      Merges the `64 * K` Stage-1 partial `(val, idx)` pairs per row into exact globally sorted
//      `out_val [M, K]` f32 and `out_idx [M, K]` i32.
//      Grid: `(M, 1, 1)`, TG: `(256, 1, 1)`, SMEM: 4160 B, zero private stack allocas.

#ifndef QS_QWEN4_MODEL_TOPK_FINITE_F32_QKH_HPP
#define QS_QWEN4_MODEL_TOPK_FINITE_F32_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct TopKFiniteF32Stage1Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_logits[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadLogit(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_logits)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uchar loadMask(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device uchar*>(b.qs__op_mask)[idx];
    }
#endif
};

struct TopKFiniteF32Stage1IdxStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)v;
        ctx.qs__op_part_idx[ctx.col_idx] = 0;
        return 0;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storePart(
        QS_CONST_REF(Bindings) b,
        size_t idx,
        float val,
        int tok_idx
    ) {
        reinterpret_cast<device float*>(b.qs__op_part_val)[idx] = val;
        reinterpret_cast<device int*>(b.qs__op_part_idx)[idx] = tok_idx;
    }
#endif
};

struct TopKFiniteF32Stage1FlagStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        (void)v;
        ctx.qs__op_nonfinite_flag[0] = 1u;
        return 1u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void setNonfinite(QS_CONST_REF(Bindings) b) {
        reinterpret_cast<device uint*>(b.qs__op_nonfinite_flag)[0] = 1u;
    }
#endif
};

struct TopKFiniteF32Stage2Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_part_val[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadPartVal(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_part_val)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int loadPartIdx(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device int*>(b.qs__op_part_idx)[idx];
    }
#endif
};

struct TopKFiniteF32Stage2Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)v;
        ctx.qs__op_out_idx[ctx.col_idx] = 0;
        return 0;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeOut(
        QS_CONST_REF(Bindings) b,
        size_t idx,
        float val,
        int tok_idx
    ) {
        reinterpret_cast<device float*>(b.qs__op_out_val)[idx] = val;
        reinterpret_cast<device int*>(b.qs__op_out_idx)[idx] = tok_idx;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE bool topkIsBetter(float av, uint ai, float bv, uint bi) {
    return (av > bv) || (av == bv && ai < bi);
}

static QS_DEVICE QS_FORCEINLINE void topkBitonicSort256(
    threadgroup float* s_sort_v,
    threadgroup uint* s_sort_i,
    uint tid
) {
    for (uint size = 2u; size <= 256u; size <<= 1u) {
        for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
            const uint ixj = tid ^ stride;
            if (ixj > tid) {
                const float av = s_sort_v[tid];
                const uint ai = s_sort_i[tid];
                const float bv = s_sort_v[ixj];
                const uint bi = s_sort_i[ixj];
                const bool want_better_at_tid = ((tid & size) == 0u);
                const bool do_swap = want_better_at_tid
                    ? topkIsBetter(bv, bi, av, ai)
                    : topkIsBetter(av, ai, bv, bi);
                if (do_swap) {
                    s_sort_v[tid] = bv;
                    s_sort_i[tid] = bi;
                    s_sort_v[ixj] = av;
                    s_sort_i[ixj] = ai;
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
}
#endif

/// Stage 1: per-block exact Top-K (`K in 1..64`) over `logits [M, V]` + raw IEEE-754 non-finite check.
/// Grid: `(64, M, 1)`, TG: `(256, 1, 1)`, SMEM: 4160 B.
struct TopKFiniteF32Stage1Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t::node_t PartStore;
        typedef typename Binding::store_t::epilogue_t FlagStore;

        const uint block_x = QS_BLOCK_IDX_X();
        const uint row = QS_BLOCK_IDX_Y();
        const uint k_req = p.qs__op_k_req;
        if (block_x >= 64u || row >= p.qs__op_m_rows || k_req == 0u || k_req > 64u) return;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgi * 32u + lane;
        const uint vocab = p.qs__op_vocab;
        const uint has_mask = p.qs__op_has_mask;
        const size_t row_base = size_t(row) * size_t(vocab);

        threadgroup float* s_sort_v = reinterpret_cast<threadgroup float*>(smem);
        threadgroup uint* s_sort_i = reinterpret_cast<threadgroup uint*>(smem + 1024u);
        threadgroup float* s_cand_v = reinterpret_cast<threadgroup float*>(smem + 2048u);
        threadgroup uint* s_cand_i = reinterpret_cast<threadgroup uint*>(smem + 3072u);
        threadgroup uint* s_sg_cnt = reinterpret_cast<threadgroup uint*>(smem + 4096u);
        threadgroup uint* s_sg_bad = reinterpret_cast<threadgroup uint*>(smem + 4128u);

        s_sort_v[tid] = -INFINITY;
        s_sort_i[tid] = 0x7FFFFFFFu;
        if (tid < 8u) {
            s_sg_cnt[tid] = 0u;
            s_sg_bad[tid] = 0u;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        bool bad = false;

        if (k_req == 1u) {
            float best_v = -INFINITY;
            uint best_i = 0x7FFFFFFFu;
            for (uint idx = block_x * 256u + tid; idx < vocab; idx += 16384u) {
                const float raw = Loader::loadLogit(b, row_base + size_t(idx));
                const uint bits = as_type<uint>(raw);
                if ((bits & 0x7F800000u) == 0x7F800000u) {
                    bad = true;
                } else if (topkIsBetter(raw, idx, best_v, best_i) &&
                           (has_mask == 0u || Loader::loadMask(b, size_t(idx)) == 0u)) {
                    best_v = raw;
                    best_i = idx;
                }
            }
            #pragma clang loop unroll(full)
            for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
                const float ov = metal::simd_shuffle_down(best_v, delta);
                const uint oi = metal::simd_shuffle_down(best_i, delta);
                if (topkIsBetter(ov, oi, best_v, best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            const bool sg_bad = metal::simd_any(bad);
            if (lane == 0u) {
                s_sort_v[sgi] = best_v;
                s_sort_i[sgi] = best_i;
                s_sg_bad[sgi] = sg_bad ? 1u : 0u;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                float rv = (lane < 8u) ? s_sort_v[lane] : -INFINITY;
                uint ri = (lane < 8u) ? s_sort_i[lane] : 0x7FFFFFFFu;
                const bool rbad = (lane < 8u) ? (s_sg_bad[lane] != 0u) : false;
                #pragma clang loop unroll(full)
                for (ushort delta = 4u; delta > 0u; delta >>= 1u) {
                    const float ov = metal::simd_shuffle_down(rv, delta);
                    const uint oi = metal::simd_shuffle_down(ri, delta);
                    if (topkIsBetter(ov, oi, rv, ri)) {
                        rv = ov;
                        ri = oi;
                    }
                }
                const bool tg_bad = metal::simd_any(rbad);
                if (lane == 0u) {
                    const size_t part_off = size_t(row) * 64u + size_t(block_x);
                    PartStore::storePart(b, part_off, rv, int(ri));
                    if (tg_bad) {
                        FlagStore::setNonfinite(b);
                    }
                }
            }
            return;
        }

        const uint cap = 256u - k_req;

        for (uint base = block_x * 256u; base < vocab; base += 16384u) {
            const float thresh_v = s_sort_v[k_req - 1u];
            const uint thresh_i = s_sort_i[k_req - 1u];
            const uint idx = base + tid;

            float v = -INFINITY;
            uint elem_i = 0x7FFFFFFFu;
            bool qual = false;
            if (idx < vocab) {
                const float raw = Loader::loadLogit(b, row_base + size_t(idx));
                const uint bits = as_type<uint>(raw);
                if ((bits & 0x7F800000u) == 0x7F800000u) {
                    bad = true;
                } else if (topkIsBetter(raw, idx, thresh_v, thresh_i) &&
                           (has_mask == 0u || Loader::loadMask(b, size_t(idx)) == 0u)) {
                    v = raw;
                    elem_i = idx;
                    qual = true;
                }
            }

            const uint lane_flag = qual ? 1u : 0u;
            const uint lane_off = metal::simd_prefix_exclusive_sum(lane_flag);
            const uint sg_tot = metal::simd_sum(lane_flag);
            if (lane == 0u) s_sg_cnt[sgi] = sg_tot;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            uint sg_off = 0u;
            uint n_qual = 0u;
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 8u; ++w) {
                const uint c = s_sg_cnt[w];
                if (w < sgi) sg_off += c;
                n_qual += c;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (n_qual == 0u) continue;

            if (qual) {
                const uint dst = sg_off + lane_off;
                s_cand_v[dst] = v;
                s_cand_i[dst] = elem_i;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint off = 0u; off < n_qual; off += cap) {
                if (tid >= k_req) {
                    const uint c_idx = off + (tid - k_req);
                    if (c_idx < n_qual) {
                        s_sort_v[tid] = s_cand_v[c_idx];
                        s_sort_i[tid] = s_cand_i[c_idx];
                    } else {
                        s_sort_v[tid] = -INFINITY;
                        s_sort_i[tid] = 0x7FFFFFFFu;
                    }
                }
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                topkBitonicSort256(s_sort_v, s_sort_i, tid);
            }
        }

        if (tid < k_req) {
            const size_t part_off = (size_t(row) * 64u + size_t(block_x)) * size_t(k_req) + size_t(tid);
            PartStore::storePart(b, part_off, s_sort_v[tid], int(s_sort_i[tid]));
        }

        const bool sg_bad = metal::simd_any(bad);
        if (lane == 0u) s_sg_bad[sgi] = sg_bad ? 1u : 0u;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const bool rbad = (lane < 8u) ? (s_sg_bad[lane] != 0u) : false;
            const bool tg_bad = metal::simd_any(rbad);
            if (lane == 0u && tg_bad) {
                FlagStore::setNonfinite(b);
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// Stage 2: merges 64 * K Stage-1 partials per row into exact sorted `out_val [M, K]` / `out_idx [M, K]`.
/// Grid: `(M, 1, 1)`, TG: `(256, 1, 1)`, SMEM: 4160 B.
struct TopKFiniteF32Stage2Core {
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

        const uint row = QS_BLOCK_IDX_X();
        const uint k_req = p.qs__op_k_req;
        if (row >= p.qs__op_m_rows || k_req == 0u || k_req > 64u) return;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgi * 32u + lane;
        const uint total_in = 64u * k_req;
        const size_t row_part_base = size_t(row) * size_t(total_in);

        threadgroup float* s_sort_v = reinterpret_cast<threadgroup float*>(smem);
        threadgroup uint* s_sort_i = reinterpret_cast<threadgroup uint*>(smem + 1024u);
        threadgroup float* s_cand_v = reinterpret_cast<threadgroup float*>(smem + 2048u);
        threadgroup uint* s_cand_i = reinterpret_cast<threadgroup uint*>(smem + 3072u);
        threadgroup uint* s_sg_cnt = reinterpret_cast<threadgroup uint*>(smem + 4096u);

        s_sort_v[tid] = -INFINITY;
        s_sort_i[tid] = 0x7FFFFFFFu;
        if (tid < 8u) s_sg_cnt[tid] = 0u;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (k_req == 1u) {
            float best_v = -INFINITY;
            uint best_i = 0x7FFFFFFFu;
            if (tid < 64u) {
                const uint pi = uint(Loader::loadPartIdx(b, row_part_base + size_t(tid)));
                if (pi != 0x7FFFFFFFu) {
                    best_v = Loader::loadPartVal(b, row_part_base + size_t(tid));
                    best_i = pi;
                }
            }
            #pragma clang loop unroll(full)
            for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
                const float ov = metal::simd_shuffle_down(best_v, delta);
                const uint oi = metal::simd_shuffle_down(best_i, delta);
                if (topkIsBetter(ov, oi, best_v, best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0u && sgi < 2u) {
                s_sort_v[sgi] = best_v;
                s_sort_i[sgi] = best_i;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float rv = s_sort_v[0];
                uint ri = s_sort_i[0];
                if (topkIsBetter(s_sort_v[1], s_sort_i[1], rv, ri)) {
                    rv = s_sort_v[1];
                    ri = s_sort_i[1];
                }
                Store::storeOut(b, size_t(row), rv, int(ri));
            }
            return;
        }

        const uint cap = 256u - k_req;

        for (uint base = 0u; base < total_in; base += 256u) {
            const float thresh_v = s_sort_v[k_req - 1u];
            const uint thresh_i = s_sort_i[k_req - 1u];
            const uint idx_in = base + tid;

            float v = -INFINITY;
            uint elem_i = 0x7FFFFFFFu;
            bool qual = false;
            if (idx_in < total_in) {
                const uint pi = uint(Loader::loadPartIdx(b, row_part_base + size_t(idx_in)));
                if (pi != 0x7FFFFFFFu) {
                    const float pv = Loader::loadPartVal(b, row_part_base + size_t(idx_in));
                    if (topkIsBetter(pv, pi, thresh_v, thresh_i)) {
                        v = pv;
                        elem_i = pi;
                        qual = true;
                    }
                }
            }

            const uint lane_flag = qual ? 1u : 0u;
            const uint lane_off = metal::simd_prefix_exclusive_sum(lane_flag);
            const uint sg_tot = metal::simd_sum(lane_flag);
            if (lane == 0u) s_sg_cnt[sgi] = sg_tot;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            uint sg_off = 0u;
            uint n_qual = 0u;
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 8u; ++w) {
                const uint c = s_sg_cnt[w];
                if (w < sgi) sg_off += c;
                n_qual += c;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (n_qual == 0u) continue;

            if (qual) {
                const uint dst = sg_off + lane_off;
                s_cand_v[dst] = v;
                s_cand_i[dst] = elem_i;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint off = 0u; off < n_qual; off += cap) {
                if (tid >= k_req) {
                    const uint c_idx = off + (tid - k_req);
                    if (c_idx < n_qual) {
                        s_sort_v[tid] = s_cand_v[c_idx];
                        s_sort_i[tid] = s_cand_i[c_idx];
                    } else {
                        s_sort_v[tid] = -INFINITY;
                        s_sort_i[tid] = 0x7FFFFFFFu;
                    }
                }
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                topkBitonicSort256(s_sort_v, s_sort_i, tid);
            }
        }

        if (tid < k_req) {
            const size_t out_off = size_t(row) * size_t(k_req) + size_t(tid);
            Store::storeOut(b, out_off, s_sort_v[tid], int(s_sort_i[tid]));
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_TOPK_FINITE_F32_QKH_HPP
