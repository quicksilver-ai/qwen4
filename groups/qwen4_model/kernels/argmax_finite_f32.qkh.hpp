// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Two-Stage Deterministic F32 Argmax + Non-Finite Detector:
//   1. `ArgmaxFiniteF32Stage1Core` (`qwen4_argmax_finite_f32_stage1`):
//      Strides across `logits [M, V]` f32, tracks strict lowest-index tie-breaking argmax AND
//      checks raw IEEE-754 exponent bits `((as_type<uint>(v) & 0x7F800000u) == 0x7F800000u)`
//      (immune to fast-math, catches NaN, +Inf, -Inf) setting monotone `nonfinite_flag[0] = 1u`.
//      Grid: `(64, M, 1)`, TG: `(256, 1, 1)`, SMEM: 96 B (1 barrier).
//   2. `ArgmaxFiniteF32Stage2Core` (`qwen4_argmax_finite_f32_stage2`):
//      Reduces the 64 partial `(val, idx)` pairs per row and writes `out_ids[dst_offset + row]`.
//      Grid: `(M, 1, 1)`, TG: `(64, 1, 1)`, SMEM: 16 B (1 barrier).
// Zero private stack allocas.

#ifndef QS_QWEN4_MODEL_ARGMAX_FINITE_F32_QKH_HPP
#define QS_QWEN4_MODEL_ARGMAX_FINITE_F32_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct ArgmaxFiniteF32Stage1Loader {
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

struct ArgmaxFiniteF32Stage1IdxStore {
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
        int best_idx
    ) {
        reinterpret_cast<device float*>(b.qs__op_part_val)[idx] = val;
        reinterpret_cast<device int*>(b.qs__op_part_idx)[idx] = best_idx;
    }
#endif
};

struct ArgmaxFiniteF32Stage1FlagStore {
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

struct ArgmaxFiniteF32Stage2Loader {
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

struct ArgmaxFiniteF32Stage2Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_ids[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeOutId(
        QS_CONST_REF(Bindings) b,
        size_t idx,
        int id
    ) {
        reinterpret_cast<device int*>(b.qs__op_out_ids)[idx] = id;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Stage 1: per-block argmax over `logits [M, V]` with raw IEEE-754 non-finite detection.
/// Grid: `(64, M, 1)`, TG: `(256, 1, 1)`, SMEM: 96 B.
struct ArgmaxFiniteF32Stage1Core {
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
        if (block_x >= 64u || row >= p.qs__op_m_rows) return;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgi * 32u + lane;
        const uint vocab = p.qs__op_vocab;
        const uint has_mask = p.qs__op_has_mask;
        const size_t row_base = size_t(row) * size_t(vocab);

        float best_v = -INFINITY;
        uint best_i = 0x7FFFFFFFu;
        bool bad = false;

        for (uint idx = block_x * 256u + tid; idx < vocab; idx += 16384u) {
            if (has_mask != 0u && Loader::loadMask(b, size_t(idx)) != 0u) continue;
            const float v = Loader::loadLogit(b, row_base + size_t(idx));
            const uint bits = as_type<uint>(v);
            if ((bits & 0x7F800000u) == 0x7F800000u) {
                bad = true;
            }
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }

        #pragma clang loop unroll(full)
        for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
            const float ov = metal::simd_shuffle_down(best_v, delta);
            const uint oi = metal::simd_shuffle_down(best_i, delta);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        const bool sg_bad = metal::simd_any(bad);

        threadgroup float* s_val = reinterpret_cast<threadgroup float*>(smem);
        threadgroup uint* s_idx = reinterpret_cast<threadgroup uint*>(smem + 32u);
        threadgroup uint* s_bad = reinterpret_cast<threadgroup uint*>(smem + 64u);
        if (lane == 0u) {
            s_val[sgi] = best_v;
            s_idx[sgi] = best_i;
            s_bad[sgi] = sg_bad ? 1u : 0u;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            float rv = (lane < 8u) ? s_val[lane] : -INFINITY;
            uint ri = (lane < 8u) ? s_idx[lane] : 0x7FFFFFFFu;
            const bool rbad = (lane < 8u) ? (s_bad[lane] != 0u) : false;

            #pragma clang loop unroll(full)
            for (ushort delta = 4u; delta > 0u; delta >>= 1u) {
                const float ov = metal::simd_shuffle_down(rv, delta);
                const uint oi = metal::simd_shuffle_down(ri, delta);
                if (ov > rv || (ov == rv && oi < ri)) {
                    rv = ov;
                    ri = oi;
                }
            }
            const bool tg_bad = metal::simd_any(rbad);
            if (lane == 0u) {
                const size_t part_idx = size_t(row) * 64u + size_t(block_x);
                PartStore::storePart(b, part_idx, rv, int(ri));
                if (tg_bad) {
                    FlagStore::setNonfinite(b);
                }
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// Stage 2: reduces 64 partial `(val, idx)` pairs per row into `out_ids[dst_offset + row]`.
/// Grid: `(M, 1, 1)`, TG: `(64, 1, 1)`, SMEM: 16 B.
struct ArgmaxFiniteF32Stage2Core {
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
        if (row >= p.qs__op_m_rows) return;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgi * 32u + lane;
        const size_t part_off = size_t(row) * 64u + size_t(tid);

        float best_v = Loader::loadPartVal(b, part_off);
        uint best_i = uint(Loader::loadPartIdx(b, part_off));

        #pragma clang loop unroll(full)
        for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
            const float ov = metal::simd_shuffle_down(best_v, delta);
            const uint oi = metal::simd_shuffle_down(best_i, delta);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }

        threadgroup float* s_val = reinterpret_cast<threadgroup float*>(smem);
        threadgroup uint* s_idx = reinterpret_cast<threadgroup uint*>(smem + 8u);
        if (lane == 0u) {
            s_val[sgi] = best_v;
            s_idx[sgi] = best_i;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (sgi == 0u && lane == 0u) {
            float rv = s_val[0];
            uint ri = s_idx[0];
            const float ov = s_val[1];
            const uint oi = s_idx[1];
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
            Store::storeOutId(b, size_t(p.qs__op_dst_offset) + size_t(row), int(ri));
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_ARGMAX_FINITE_F32_QKH_HPP
