// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Stage-1 Deterministic BF16 Argmax + Non-Finite Detector:
//   `ArgmaxFiniteBf16Stage1Core` (`qwen4_argmax_finite_bf16_stage1`):
//     Vectorized `uint4` (`8 x bfloat` = 16 B) coalesced scan over `logits [M, V]` bfloat16
//     (with safe scalar tail for `vocab % 8 != 0` and unaligned odd-vocab rows), checking
//     raw IEEE-754 BF16 exponent bits per lane `(h & 0x7F80u) == 0x7F80u` (immune to fast-math,
//     catches NaN, +Inf, -Inf) setting monotone `nonfinite_flag[0] = 1u`.
//     Strict lowest-index tie-breaking (`v > best_v || (v == best_v && idx < best_i)`) and
//     exact F32 `part_val` / I32 `part_idx` output so existing `ArgmaxFiniteF32Stage2Core`
//     reduces Stage-1 partials unchanged with 0-ULP bit-exact parity vs `ArgmaxFiniteF32`.
//     Grid: `(64, M, 1)`, TG: `(256, 1, 1)`, SMEM: 96 B (1 barrier). Zero private stack allocas.

#ifndef QS_QWEN4_MODEL_ARGMAX_FINITE_BF16_QKH_HPP
#define QS_QWEN4_MODEL_ARGMAX_FINITE_BF16_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct ArgmaxFiniteBf16Stage1Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return float(ctx.qs__op_logits[ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device ushort* logitsRowPtr(QS_CONST_REF(Bindings) b, size_t row_base) {
        return reinterpret_cast<const device ushort*>(b.qs__op_logits) + row_base;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uchar* maskPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uchar*>(b.qs__op_mask);
    }
#endif
};

struct ArgmaxFiniteBf16Stage1IdxStore {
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

struct ArgmaxFiniteBf16Stage1FlagStore {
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

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
struct ArgmaxBf16Helpers {
    static QS_DEVICE QS_FORCEINLINE void processLane(
        ushort h,
        uint idx,
        bool use_mask,
        const device uchar* mask_ptr,
        thread float& best_v,
        thread uint& best_i,
        thread bool& bad
    ) {
        if (use_mask && mask_ptr[idx] != 0u) return;
        if ((h & 0x7F80u) == 0x7F80u) {
            bad = true;
        }
        const float v = as_type<float>(uint(h) << 16u);
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    static QS_DEVICE QS_FORCEINLINE void processU32Pair(
        uint w,
        uint base_idx,
        bool use_mask,
        const device uchar* mask_ptr,
        thread float& best_v,
        thread uint& best_i,
        thread bool& bad
    ) {
        processLane(ushort(w & 0xFFFFu), base_idx, use_mask, mask_ptr, best_v, best_i, bad);
        processLane(ushort(w >> 16u), base_idx + 1u, use_mask, mask_ptr, best_v, best_i, bad);
    }
};
#endif

/// Stage 1: vectorized `uint4` per-block argmax over `logits [M, V]` bfloat16 with raw
/// IEEE-754 per-lane BF16 exponent non-finite detection.
/// Grid: `(64, M, 1)`, TG: `(256, 1, 1)`, SMEM: 96 B.
struct ArgmaxFiniteBf16Stage1Core {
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
        typedef ArgmaxBf16Helpers H;

        const uint block_x = QS_BLOCK_IDX_X();
        const uint row = QS_BLOCK_IDX_Y();
        if (block_x >= 64u || row >= p.qs__op_m_rows) return;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgi * 32u + lane;
        const uint vocab = p.qs__op_vocab;
        const bool use_mask = (p.qs__op_has_mask != 0u);
        const size_t row_base = size_t(row) * size_t(vocab);
        const device ushort* row_logits = Loader::logitsRowPtr(b, row_base);
        const device uchar* mask_ptr = Loader::maskPtr(b);

        float best_v = -INFINITY;
        uint best_i = 0x7FFFFFFFu;
        bool bad = false;

        if ((row_base & 7u) == 0u) {
            const uint vec_chunks = vocab >> 3u;
            const device uint4* row_vec = reinterpret_cast<const device uint4*>(row_logits);
            for (uint v_idx = block_x * 256u + tid; v_idx < vec_chunks; v_idx += 16384u) {
                const uint4 vec = row_vec[v_idx];
                const uint base_idx = v_idx << 3u;
                H::processU32Pair(vec.x, base_idx, use_mask, mask_ptr, best_v, best_i, bad);
                H::processU32Pair(vec.y, base_idx + 2u, use_mask, mask_ptr, best_v, best_i, bad);
                H::processU32Pair(vec.z, base_idx + 4u, use_mask, mask_ptr, best_v, best_i, bad);
                H::processU32Pair(vec.w, base_idx + 6u, use_mask, mask_ptr, best_v, best_i, bad);
            }
            const uint tail_start = vec_chunks << 3u;
            if (block_x == 0u) {
                const uint idx = tail_start + tid;
                if (idx < vocab) {
                    H::processLane(row_logits[idx], idx, use_mask, mask_ptr, best_v, best_i, bad);
                }
            }
        } else {
            for (uint idx = block_x * 256u + tid; idx < vocab; idx += 16384u) {
                H::processLane(row_logits[idx], idx, use_mask, mask_ptr, best_v, best_i, bad);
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

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_ARGMAX_FINITE_BF16_QKH_HPP
