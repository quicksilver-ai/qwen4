// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Two-Stage Deterministic F32 Top-K (K <= 64) + Non-Finite Detector:
//   1. `TopKFiniteF32Stage1Core`:
//      - `qwen4_topk_finite_f32_stage1_k1` (`TopKFiniteF32Stage1K1Loader`, SMEM: 96 B):
//        Dedicated minimal-SMEM, minimal-register `k_req == 1` top-1 path (1 barrier total, zero
//        bitonic sort code compiled in, S3/S8/S11).
//      - `qwen4_topk_finite_f32_stage1` (`TopKFiniteF32Stage1Loader`, SMEM: 4160 B):
//        Warp-register bitonic networks for `k_req in 2..64` (0 barriers in scan, 3 barriers total).
//      Single coalesced pass over `logits [M, V]` f32 per block (64 blocks/row, 256 threads/block)
//      with hoisted row/mask base pointers and 32-bit `uint` loop indexing (S2).
//      Checks raw IEEE-754 exponent bits `((as_type<uint>(v) & 0x7F800000u) == 0x7F800000u)`
//      (immune to fast-math, catches NaN, +Inf, -Inf) setting monotone `nonfinite_flag[0] = 1u`.
//      Strict lowest-index tie-breaking (`a.val > b.val || (a.val == b.val && a.idx < b.idx)`),
//      matching CPU `candBetter` 0-ULP bit-exact. Zero private stack allocas.
//   2. `TopKFiniteF32Stage2Core`:
//      - `qwen4_topk_finite_f32_stage2_k1` (`TopKFiniteF32Stage2K1Loader`, TG: 64, SMEM: 32 B):
//        Dedicated minimal-SMEM, minimal-register `k_req == 1` 2-SG merge (1 barrier total).
//      - `qwen4_topk_finite_f32_stage2` (`TopKFiniteF32Stage2Loader`, TG: 512, SMEM: 8192 B):
//        16-SG reversed-load bitonic merge for `k_req in 2..64` (4 barriers total).
//      Grid: `(M, 1, 1)`, zero private stack allocas.

#ifndef QS_QWEN4_MODEL_TOPK_FINITE_F32_QKH_HPP
#define QS_QWEN4_MODEL_TOPK_FINITE_F32_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct TopKFiniteF32Stage1Loader {
    QS_STATIC_CONSTEXPR bool kTop1Only = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_logits[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* logitsRowPtr(QS_CONST_REF(Bindings) b, size_t row_base) {
        return reinterpret_cast<const device float*>(b.qs__op_logits) + row_base;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uchar* maskPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uchar*>(b.qs__op_mask);
    }
#endif
};

struct TopKFiniteF32Stage1K1Loader {
    QS_STATIC_CONSTEXPR bool kTop1Only = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_logits[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* logitsRowPtr(QS_CONST_REF(Bindings) b, size_t row_base) {
        return reinterpret_cast<const device float*>(b.qs__op_logits) + row_base;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uchar* maskPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uchar*>(b.qs__op_mask);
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
    QS_STATIC_CONSTEXPR bool kTop1Only = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_part_val[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* partValRowPtr(QS_CONST_REF(Bindings) b, size_t row_base) {
        return reinterpret_cast<const device float*>(b.qs__op_part_val) + row_base;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* partIdxRowPtr(QS_CONST_REF(Bindings) b, size_t row_base) {
        return reinterpret_cast<const device int*>(b.qs__op_part_idx) + row_base;
    }
#endif
};

struct TopKFiniteF32Stage2K1Loader {
    QS_STATIC_CONSTEXPR bool kTop1Only = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_part_val[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* partValRowPtr(QS_CONST_REF(Bindings) b, size_t row_base) {
        return reinterpret_cast<const device float*>(b.qs__op_part_val) + row_base;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* partIdxRowPtr(QS_CONST_REF(Bindings) b, size_t row_base) {
        return reinterpret_cast<const device int*>(b.qs__op_part_idx) + row_base;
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
/// Stateless warp-register bitonic network helpers (grouped in a struct so sibling graphs
/// never emit `-Wunneeded-internal-declaration` warnings).
struct TopKBitonicHelpers {
    static QS_DEVICE QS_FORCEINLINE bool isBetter(float av, uint ai, float bv, uint bi) {
        return (av > bv) || (av == bv && ai < bi);
    }

    /// Full 32-lane in-register bitonic sort (`15` simd_shuffle_xor ops, 0 barriers, 0 SMEM).
    /// `ascending == false` -> descending (lane 0 best); `ascending == true` -> ascending (lane 31 best).
    static QS_DEVICE QS_FORCEINLINE void warpBitonicSort32(
        thread float& v,
        thread uint& i,
        uint lane,
        bool ascending
    ) {
        #pragma clang loop unroll(full)
        for (uint size = 2u; size <= 32u; size <<= 1u) {
            const bool dir_asc = ((lane & size) != 0u) ^ ascending;
            #pragma clang loop unroll(full)
            for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
                const float ov = metal::simd_shuffle_xor(v, ushort(stride));
                const uint oi = metal::simd_shuffle_xor(i, ushort(stride));
                const bool is_hi = (lane & stride) != 0u;
                const bool want_better = (is_hi == dir_asc);
                const bool take_other = want_better
                    ? isBetter(ov, oi, v, i)
                    : isBetter(v, i, ov, oi);
                if (take_other) {
                    v = ov;
                    i = oi;
                }
            }
        }
    }

    /// 5-step bitonic merge of an already-bitonic 32-lane sequence (`5` simd_shuffle_xor ops).
    /// `ascending == false` -> descending (lane 0 best); `ascending == true` -> ascending (lane 31 best).
    static QS_DEVICE QS_FORCEINLINE void warpBitonicMerge32(
        thread float& v,
        thread uint& i,
        uint lane,
        bool ascending
    ) {
        #pragma clang loop unroll(full)
        for (ushort stride = 16u; stride > 0u; stride >>= 1u) {
            const float ov = metal::simd_shuffle_xor(v, stride);
            const uint oi = metal::simd_shuffle_xor(i, stride);
            const bool is_hi = (lane & uint(stride)) != 0u;
            const bool want_better = (is_hi == ascending);
            const bool take_other = want_better
                ? isBetter(ov, oi, v, i)
                : isBetter(v, i, ov, oi);
            if (take_other) {
                v = ov;
                i = oi;
            }
        }
    }

    /// Merges sorted-descending 64-elem `(a0, a1)` with sorted-ascending 64-elem `(b_lo, b_hi)`
    /// into exact sorted-descending top-64 in `(a0, a1)` (`10` simd_shuffle_xor ops, 0 barriers).
    static QS_DEVICE QS_FORCEINLINE void warpMergeSorted64(
        thread float& a0,
        thread uint& ai0,
        thread float& a1,
        thread uint& ai1,
        float b_lo_v,
        uint b_lo_i,
        float b_hi_v,
        uint b_hi_i,
        uint lane
    ) {
        if (isBetter(b_lo_v, b_lo_i, a0, ai0)) {
            a0 = b_lo_v;
            ai0 = b_lo_i;
        }
        if (isBetter(b_hi_v, b_hi_i, a1, ai1)) {
            a1 = b_hi_v;
            ai1 = b_hi_i;
        }
        if (isBetter(a1, ai1, a0, ai0)) {
            const float tv = a0;
            const uint ti = ai0;
            a0 = a1;
            ai0 = ai1;
            a1 = tv;
            ai1 = ti;
        }
        warpBitonicMerge32(a0, ai0, lane, false);
        warpBitonicMerge32(a1, ai1, lane, false);
    }
};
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
        typedef TopKBitonicHelpers H;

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
        const device float* row_logits = Loader::logitsRowPtr(b, row_base);
        const device uchar* mask_ptr = Loader::maskPtr(b);

        bool bad = false;

        if constexpr (Loader::kTop1Only) {
            // Dedicated k_req == 1 path (SMEM: 96 B, 1 barrier, minimal register footprint, S3/S8/S11).
            threadgroup float* s_val = reinterpret_cast<threadgroup float*>(smem);
            threadgroup uint* s_idx = reinterpret_cast<threadgroup uint*>(smem + 32u);
            threadgroup uint* s_sg_bad = reinterpret_cast<threadgroup uint*>(smem + 64u);

            float best_v = -INFINITY;
            uint best_i = 0x7FFFFFFFu;
            for (uint idx = block_x * 256u + tid; idx < vocab; idx += 16384u) {
                const float raw = row_logits[idx];
                const uint bits = as_type<uint>(raw);
                if ((bits & 0x7F800000u) == 0x7F800000u) {
                    bad = true;
                } else if (H::isBetter(raw, idx, best_v, best_i) &&
                           (has_mask == 0u || mask_ptr[idx] == 0u)) {
                    best_v = raw;
                    best_i = idx;
                }
            }

            #pragma clang loop unroll(full)
            for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
                const float ov = metal::simd_shuffle_down(best_v, delta);
                const uint oi = metal::simd_shuffle_down(best_i, delta);
                if (H::isBetter(ov, oi, best_v, best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            const bool sg_bad = metal::simd_any(bad);
            if (lane == 0u) {
                s_val[sgi] = best_v;
                s_idx[sgi] = best_i;
                s_sg_bad[sgi] = sg_bad ? 1u : 0u;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (sgi == 0u) {
                float rv = (lane < 8u) ? s_val[lane] : -INFINITY;
                uint ri = (lane < 8u) ? s_idx[lane] : 0x7FFFFFFFu;
                const bool rbad = (lane < 8u) ? (s_sg_bad[lane] != 0u) : false;
                #pragma clang loop unroll(full)
                for (ushort delta = 4u; delta > 0u; delta >>= 1u) {
                    const float ov = metal::simd_shuffle_down(rv, delta);
                    const uint oi = metal::simd_shuffle_down(ri, delta);
                    if (H::isBetter(ov, oi, rv, ri)) {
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
        } else {
        // SMEM layout (4128 B used <= 4160 B):
        //   s_val[512]    @ 0    (2048 B: up to 8 SGs x 64 floats)
        //   s_idx[512]    @ 2048 (2048 B: up to 8 SGs x 64 uints)
        //   s_sg_bad[8]   @ 4096 (32 B)
        threadgroup float* s_val = reinterpret_cast<threadgroup float*>(smem);
        threadgroup uint* s_idx = reinterpret_cast<threadgroup uint*>(smem + 2048u);
        threadgroup uint* s_sg_bad = reinterpret_cast<threadgroup uint*>(smem + 4096u);

        // Fast warp-register path for k_req in 2..32 (0 barriers in scan loop, 3 barriers total).
        if (k_req <= 32u) {
            float v0 = -INFINITY;
            uint i0 = 0x7FFFFFFFu;
            const ushort thresh_lane = ushort(k_req - 1u);

            for (uint base = block_x * 256u; base < vocab; base += 16384u) {
                const float thresh_v = metal::simd_broadcast(v0, thresh_lane);
                const uint thresh_i = metal::simd_broadcast(i0, thresh_lane);
                const uint idx = base + tid;

                float cv = -INFINITY;
                uint ci = 0x7FFFFFFFu;
                bool qual = false;
                if (idx < vocab) {
                    const float raw = row_logits[idx];
                    const uint bits = as_type<uint>(raw);
                    if ((bits & 0x7F800000u) == 0x7F800000u) {
                        bad = true;
                    } else if (H::isBetter(raw, idx, thresh_v, thresh_i) &&
                               (has_mask == 0u || mask_ptr[idx] == 0u)) {
                        cv = raw;
                        ci = idx;
                        qual = true;
                    }
                }

                if (metal::simd_any(qual)) {
                    H::warpBitonicSort32(cv, ci, lane, true);
                    if (H::isBetter(cv, ci, v0, i0)) {
                        v0 = cv;
                        i0 = ci;
                    }
                    H::warpBitonicMerge32(v0, i0, lane, false);
                }
            }

            if (lane >= k_req) {
                v0 = -INFINITY;
                i0 = 0x7FFFFFFFu;
            }
            s_val[sgi * 32u + lane] = v0;
            s_idx[sgi * 32u + lane] = i0;
            const bool sg_bad = metal::simd_any(bad);
            if (lane == 0u) s_sg_bad[sgi] = sg_bad ? 1u : 0u;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint step = 4u; step >= 1u; step >>= 1u) {
                if (sgi < step) {
                    const uint partner = sgi + step;
                    const float ov = s_val[partner * 32u + (31u - lane)];
                    const uint oi = s_idx[partner * 32u + (31u - lane)];
                    if (H::isBetter(ov, oi, v0, i0)) {
                        v0 = ov;
                        i0 = oi;
                    }
                    H::warpBitonicMerge32(v0, i0, lane, false);
                    if (step > 1u) {
                        s_val[sgi * 32u + lane] = v0;
                        s_idx[sgi * 32u + lane] = i0;
                    }
                }
                if (step > 1u) {
                    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }

            if (sgi == 0u) {
                if (lane < k_req) {
                    const size_t part_off = (size_t(row) * 64u + size_t(block_x)) * size_t(k_req) + size_t(lane);
                    PartStore::storePart(b, part_off, v0, int(i0));
                }
                const bool rbad = (lane < 8u) ? (s_sg_bad[lane] != 0u) : false;
                const bool tg_bad = metal::simd_any(rbad);
                if (lane == 0u && tg_bad) {
                    FlagStore::setNonfinite(b);
                }
            }
            return;
        }

        // Fast 2-register warp path for k_req in 33..64 (0 barriers in scan loop, 3 barriers total).
        {
            float v0 = -INFINITY;
            uint i0 = 0x7FFFFFFFu;
            float v1 = -INFINITY;
            uint i1 = 0x7FFFFFFFu;
            const ushort thresh_lane = ushort(k_req - 33u);

            for (uint base = block_x * 256u; base < vocab; base += 16384u) {
                const float thresh_v = metal::simd_broadcast(v1, thresh_lane);
                const uint thresh_i = metal::simd_broadcast(i1, thresh_lane);
                const uint idx = base + tid;

                float cv = -INFINITY;
                uint ci = 0x7FFFFFFFu;
                bool qual = false;
                if (idx < vocab) {
                    const float raw = row_logits[idx];
                    const uint bits = as_type<uint>(raw);
                    if ((bits & 0x7F800000u) == 0x7F800000u) {
                        bad = true;
                    } else if (H::isBetter(raw, idx, thresh_v, thresh_i) &&
                               (has_mask == 0u || mask_ptr[idx] == 0u)) {
                        cv = raw;
                        ci = idx;
                        qual = true;
                    }
                }

                if (metal::simd_any(qual)) {
                    H::warpBitonicSort32(cv, ci, lane, true);
                    if (H::isBetter(cv, ci, v1, i1)) {
                        v1 = cv;
                        i1 = ci;
                    }
                    H::warpBitonicMerge32(v1, i1, lane, true);
                    if (H::isBetter(v1, i1, v0, i0)) {
                        const float tv = v0;
                        const uint ti = i0;
                        v0 = v1;
                        i0 = i1;
                        v1 = tv;
                        i1 = ti;
                    }
                    H::warpBitonicMerge32(v0, i0, lane, false);
                    H::warpBitonicMerge32(v1, i1, lane, false);
                }
            }

            if (32u + lane >= k_req) {
                v1 = -INFINITY;
                i1 = 0x7FFFFFFFu;
            }
            s_val[sgi * 64u + lane] = v0;
            s_idx[sgi * 64u + lane] = i0;
            s_val[sgi * 64u + 32u + lane] = v1;
            s_idx[sgi * 64u + 32u + lane] = i1;
            const bool sg_bad = metal::simd_any(bad);
            if (lane == 0u) s_sg_bad[sgi] = sg_bad ? 1u : 0u;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint step = 4u; step >= 1u; step >>= 1u) {
                if (sgi < step) {
                    const uint partner = sgi + step;
                    const float b_lo_v = s_val[partner * 64u + (63u - lane)];
                    const uint b_lo_i = s_idx[partner * 64u + (63u - lane)];
                    const float b_hi_v = s_val[partner * 64u + (31u - lane)];
                    const uint b_hi_i = s_idx[partner * 64u + (31u - lane)];
                    H::warpMergeSorted64(v0, i0, v1, i1, b_lo_v, b_lo_i, b_hi_v, b_hi_i, lane);
                    if (step > 1u) {
                        s_val[sgi * 64u + lane] = v0;
                        s_idx[sgi * 64u + lane] = i0;
                        s_val[sgi * 64u + 32u + lane] = v1;
                        s_idx[sgi * 64u + 32u + lane] = i1;
                    }
                }
                if (step > 1u) {
                    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }

            if (sgi == 0u) {
                const size_t part_base = (size_t(row) * 64u + size_t(block_x)) * size_t(k_req);
                PartStore::storePart(b, part_base + size_t(lane), v0, int(i0));
                if (32u + lane < k_req) {
                    PartStore::storePart(b, part_base + size_t(32u + lane), v1, int(i1));
                }
                const bool rbad = (lane < 8u) ? (s_sg_bad[lane] != 0u) : false;
                const bool tg_bad = metal::simd_any(rbad);
                if (lane == 0u && tg_bad) {
                    FlagStore::setNonfinite(b);
                }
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

/// Stage 2: merges 64 * K already-sorted Stage-1 partials per row into exact sorted
/// `out_val [M, K]` / `out_idx [M, K]`.
/// Grid: `(M, 1, 1)`, TG: `(64, 1, 1)` for `k_req == 1` or `(512, 1, 1)` for `k_req in 2..64`, SMEM: 8192 B.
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
        typedef TopKBitonicHelpers H;

        const uint row = QS_BLOCK_IDX_X();
        const uint k_req = p.qs__op_k_req;
        if (row >= p.qs__op_m_rows || k_req == 0u || k_req > 64u) return;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgi * 32u + lane;
        const size_t row_part_base = size_t(row) * size_t(64u * k_req);
        const device float* pv_row = Loader::partValRowPtr(b, row_part_base);
        const device int* pi_row = Loader::partIdxRowPtr(b, row_part_base);

        if constexpr (Loader::kTop1Only) {
            // Dedicated k_req == 1 merge (TG=(64,1,1), SMEM: 32 B, 1 barrier, minimal registers).
            threadgroup float* s_val = reinterpret_cast<threadgroup float*>(smem);
            threadgroup uint* s_idx = reinterpret_cast<threadgroup uint*>(smem + 16u);

            const uint pi = uint(pi_row[tid]);
            float best_v = (pi != 0x7FFFFFFFu) ? pv_row[tid] : -INFINITY;
            uint best_i = pi;

            #pragma clang loop unroll(full)
            for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
                const float ov = metal::simd_shuffle_down(best_v, delta);
                const uint oi = metal::simd_shuffle_down(best_i, delta);
                if (H::isBetter(ov, oi, best_v, best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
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
                if (H::isBetter(ov, oi, rv, ri)) {
                    rv = ov;
                    ri = oi;
                }
                Store::storeOut(b, size_t(row), rv, int(ri));
            }
            return;
        } else {
        // SMEM layout (8192 B):
        //   s_val[1024] @ 0    (4096 B: 16 SGs x 64 floats)
        //   s_idx[1024] @ 4096 (4096 B: 16 SGs x 64 uints)
        threadgroup float* s_val = reinterpret_cast<threadgroup float*>(smem);
        threadgroup uint* s_idx = reinterpret_cast<threadgroup uint*>(smem + 4096u);

        // 16-SG (512-thread) path for k_req in 2..32:
        // Each SG merges 4 already-sorted Stage-1 blocks (0 full sorts, 4 barriers total).
        if (k_req <= 32u) {
            float v0 = -INFINITY;
            uint i0 = 0x7FFFFFFFu;
            if (lane < k_req) {
                const uint off = sgi * k_req + lane;
                const uint pi = uint(pi_row[off]);
                if (pi != 0x7FFFFFFFu) {
                    v0 = pv_row[off];
                    i0 = pi;
                }
            }

            const ushort thresh_lane = ushort(k_req - 1u);
            #pragma clang loop unroll(full)
            for (uint bi_step = 1u; bi_step < 4u; ++bi_step) {
                const uint blk = sgi + bi_step * 16u;
                const float thresh_v = metal::simd_broadcast(v0, thresh_lane);
                const uint thresh_i = metal::simd_broadcast(i0, thresh_lane);
                const uint rev_j = 31u - lane;
                float bv = -INFINITY;
                uint bi = 0x7FFFFFFFu;
                if (rev_j < k_req) {
                    const uint off = blk * k_req + rev_j;
                    const uint pi = uint(pi_row[off]);
                    if (pi != 0x7FFFFFFFu) {
                        bv = pv_row[off];
                        bi = pi;
                    }
                }
                const float blk_max_v = metal::simd_broadcast(bv, ushort(31u));
                const uint blk_max_i = metal::simd_broadcast(bi, ushort(31u));
                if (H::isBetter(blk_max_v, blk_max_i, thresh_v, thresh_i)) {
                    if (H::isBetter(bv, bi, v0, i0)) {
                        v0 = bv;
                        i0 = bi;
                    }
                    H::warpBitonicMerge32(v0, i0, lane, false);
                }
            }

            if (lane >= k_req) {
                v0 = -INFINITY;
                i0 = 0x7FFFFFFFu;
            }
            s_val[sgi * 32u + lane] = v0;
            s_idx[sgi * 32u + lane] = i0;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint step = 8u; step >= 1u; step >>= 1u) {
                if (sgi < step) {
                    const uint partner = sgi + step;
                    const float ov = s_val[partner * 32u + (31u - lane)];
                    const uint oi = s_idx[partner * 32u + (31u - lane)];
                    if (H::isBetter(ov, oi, v0, i0)) {
                        v0 = ov;
                        i0 = oi;
                    }
                    H::warpBitonicMerge32(v0, i0, lane, false);
                    if (step > 1u) {
                        s_val[sgi * 32u + lane] = v0;
                        s_idx[sgi * 32u + lane] = i0;
                    }
                }
                if (step > 1u) {
                    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }

            if (sgi == 0u && lane < k_req) {
                const size_t out_off = size_t(row) * size_t(k_req) + size_t(lane);
                Store::storeOut(b, out_off, v0, int(i0));
            }
            return;
        }

        // 16-SG (512-thread) path for k_req in 33..64:
        // Each SG merges 4 already-sorted Stage-1 blocks (0 full sorts, 4 barriers total).
        {
            float v0 = -INFINITY;
            uint i0 = 0x7FFFFFFFu;
            float v1 = -INFINITY;
            uint i1 = 0x7FFFFFFFu;
            {
                const uint blk_base = sgi * k_req;
                const uint pi0 = uint(pi_row[blk_base + lane]);
                if (pi0 != 0x7FFFFFFFu) {
                    v0 = pv_row[blk_base + lane];
                    i0 = pi0;
                }
                if (32u + lane < k_req) {
                    const uint pi1 = uint(pi_row[blk_base + 32u + lane]);
                    if (pi1 != 0x7FFFFFFFu) {
                        v1 = pv_row[blk_base + 32u + lane];
                        i1 = pi1;
                    }
                }
            }

            const ushort thresh_lane = ushort(k_req - 33u);
            #pragma clang loop unroll(full)
            for (uint bi_step = 1u; bi_step < 4u; ++bi_step) {
                const uint blk = sgi + bi_step * 16u;
                const uint blk_base = blk * k_req;
                const float thresh_v = metal::simd_broadcast(v1, thresh_lane);
                const uint thresh_i = metal::simd_broadcast(i1, thresh_lane);

                const uint rev_lo = 63u - lane;
                float b_lo_v = -INFINITY;
                uint b_lo_i = 0x7FFFFFFFu;
                if (rev_lo < k_req) {
                    const uint pi = uint(pi_row[blk_base + rev_lo]);
                    if (pi != 0x7FFFFFFFu) {
                        b_lo_v = pv_row[blk_base + rev_lo];
                        b_lo_i = pi;
                    }
                }
                const uint rev_hi = 31u - lane;
                float b_hi_v = -INFINITY;
                uint b_hi_i = 0x7FFFFFFFu;
                {
                    const uint pi = uint(pi_row[blk_base + rev_hi]);
                    if (pi != 0x7FFFFFFFu) {
                        b_hi_v = pv_row[blk_base + rev_hi];
                        b_hi_i = pi;
                    }
                }

                const float blk_max_v = metal::simd_broadcast(b_hi_v, ushort(31u));
                const uint blk_max_i = metal::simd_broadcast(b_hi_i, ushort(31u));
                if (H::isBetter(blk_max_v, blk_max_i, thresh_v, thresh_i)) {
                    H::warpMergeSorted64(v0, i0, v1, i1, b_lo_v, b_lo_i, b_hi_v, b_hi_i, lane);
                }
            }

            if (32u + lane >= k_req) {
                v1 = -INFINITY;
                i1 = 0x7FFFFFFFu;
            }
            s_val[sgi * 64u + lane] = v0;
            s_idx[sgi * 64u + lane] = i0;
            s_val[sgi * 64u + 32u + lane] = v1;
            s_idx[sgi * 64u + 32u + lane] = i1;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint step = 8u; step >= 1u; step >>= 1u) {
                if (sgi < step) {
                    const uint partner = sgi + step;
                    const float b_lo_v = s_val[partner * 64u + (63u - lane)];
                    const uint b_lo_i = s_idx[partner * 64u + (63u - lane)];
                    const float b_hi_v = s_val[partner * 64u + (31u - lane)];
                    const uint b_hi_i = s_idx[partner * 64u + (31u - lane)];
                    H::warpMergeSorted64(v0, i0, v1, i1, b_lo_v, b_lo_i, b_hi_v, b_hi_i, lane);
                    if (step > 1u) {
                        s_val[sgi * 64u + lane] = v0;
                        s_idx[sgi * 64u + lane] = i0;
                        s_val[sgi * 64u + 32u + lane] = v1;
                        s_idx[sgi * 64u + 32u + lane] = i1;
                    }
                }
                if (step > 1u) {
                    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }

            if (sgi == 0u) {
                const size_t out_base = size_t(row) * size_t(k_req);
                Store::storeOut(b, out_base + size_t(lane), v0, int(i0));
                if (32u + lane < k_req) {
                    Store::storeOut(b, out_base + size_t(32u + lane), v1, int(i1));
                }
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

#endif // QS_QWEN4_MODEL_TOPK_FINITE_F32_QKH_HPP
