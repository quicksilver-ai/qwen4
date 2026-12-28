// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Stage-1 Deterministic BF16 Top-K (K <= 64) + Non-Finite Detector:
//   `TopKFiniteBf16Stage1Core`:
//     - `qwen4_topk_finite_bf16_stage1_k1` (`TopKFiniteBf16Stage1K1Loader`, SMEM: 96 B):
//       Dedicated minimal-SMEM, minimal-register `k_req == 1` top-1 path (1 barrier total,
//       zero bitonic sort code compiled in).
//     - `qwen4_topk_finite_bf16_stage1` (`TopKFiniteBf16Stage1Loader`, SMEM: 4160 B):
//       Warp-register bitonic networks for `k_req in 2..64` (0 barriers in scan, 3 barriers total).
//     Single coalesced `uint4` (`8 x bfloat` = 16 B) pass over `logits [M, V]` bfloat16 per block
//     (64 blocks/row, 256 threads/block) with safe scalar tail for `vocab % 8 != 0` and unaligned
//     odd-vocab rows. Checks raw IEEE-754 BF16 exponent bits per lane `(h & 0x7F80u) == 0x7F80u`
//     (immune to fast-math, catches NaN, +Inf, -Inf) setting monotone `nonfinite_flag[0] = 1u`.
//     Outputs exact F32 `part_val` / I32 `part_idx` so existing `TopKFiniteF32Stage2Core` reduces
//     Stage-1 partials unchanged with 0-ULP bit-exact parity vs `TopKFiniteF32`.
//     Zero private stack allocas.

#ifndef QS_QWEN4_MODEL_TOPK_FINITE_BF16_QKH_HPP
#define QS_QWEN4_MODEL_TOPK_FINITE_BF16_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct TopKFiniteBf16Stage1Loader {
    QS_STATIC_CONSTEXPR bool kTop1Only = false;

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

struct TopKFiniteBf16Stage1K1Loader {
    QS_STATIC_CONSTEXPR bool kTop1Only = true;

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

struct TopKFiniteBf16Stage1IdxStore {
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

struct TopKFiniteBf16Stage1FlagStore {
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
/// Stateless warp-register bitonic network & BF16 lane helpers (grouped in a struct so
/// sibling graphs never emit `-Wunneeded-internal-declaration` warnings).
struct TopKBf16BitonicHelpers {
    static QS_DEVICE QS_FORCEINLINE bool isBetter(float av, uint ai, float bv, uint bi) {
        return (av > bv) || (av == bv && ai < bi);
    }

    static QS_DEVICE QS_FORCEINLINE void processTop1Lane(
        ushort h,
        uint idx,
        bool use_mask,
        const device uchar* mask_ptr,
        thread float& best_v,
        thread uint& best_i,
        thread bool& bad
    ) {
        if ((h & 0x7F80u) == 0x7F80u) {
            bad = true;
        } else {
            const float raw = as_type<float>(uint(h) << 16u);
            if (isBetter(raw, idx, best_v, best_i) && (!use_mask || mask_ptr[idx] == 0u)) {
                best_v = raw;
                best_i = idx;
            }
        }
    }

    static QS_DEVICE QS_FORCEINLINE void processTop1Pair(
        uint w,
        uint base_idx,
        bool use_mask,
        const device uchar* mask_ptr,
        thread float& best_v,
        thread uint& best_i,
        thread bool& bad
    ) {
        processTop1Lane(ushort(w & 0xFFFFu), base_idx, use_mask, mask_ptr, best_v, best_i, bad);
        processTop1Lane(ushort(w >> 16u), base_idx + 1u, use_mask, mask_ptr, best_v, best_i, bad);
    }

    static QS_DEVICE QS_FORCEINLINE bool checkSublane(
        ushort h,
        uint idx,
        float thresh_v,
        uint thresh_i,
        bool use_mask,
        const device uchar* mask_ptr,
        thread bool& bad
    ) {
        if ((h & 0x7F80u) == 0x7F80u) {
            bad = true;
            return false;
        }
        const float raw = as_type<float>(uint(h) << 16u);
        return isBetter(raw, idx, thresh_v, thresh_i) && (!use_mask || mask_ptr[idx] == 0u);
    }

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

    static QS_DEVICE QS_FORCEINLINE void mergeSublane32(
        ushort h,
        uint idx,
        bool qual,
        uint lane,
        thread float& v0,
        thread uint& i0
    ) {
        if (metal::simd_any(qual)) {
            float cv = qual ? as_type<float>(uint(h) << 16u) : -INFINITY;
            uint ci = qual ? idx : 0x7FFFFFFFu;
            warpBitonicSort32(cv, ci, lane, true);
            if (isBetter(cv, ci, v0, i0)) {
                v0 = cv;
                i0 = ci;
            }
            warpBitonicMerge32(v0, i0, lane, false);
        }
    }

    static QS_DEVICE QS_FORCEINLINE void mergeSublane64(
        ushort h,
        uint idx,
        bool qual,
        uint lane,
        thread float& v0,
        thread uint& i0,
        thread float& v1,
        thread uint& i1
    ) {
        if (metal::simd_any(qual)) {
            float cv = qual ? as_type<float>(uint(h) << 16u) : -INFINITY;
            uint ci = qual ? idx : 0x7FFFFFFFu;
            warpBitonicSort32(cv, ci, lane, true);
            if (isBetter(cv, ci, v1, i1)) {
                v1 = cv;
                i1 = ci;
            }
            warpBitonicMerge32(v1, i1, lane, true);
            if (isBetter(v1, i1, v0, i0)) {
                const float tv = v0;
                const uint ti = i0;
                v0 = v1;
                i0 = i1;
                v1 = tv;
                i1 = ti;
            }
            warpBitonicMerge32(v0, i0, lane, false);
            warpBitonicMerge32(v1, i1, lane, false);
        }
    }
};
#endif

/// Stage 1: vectorized `uint4` per-block exact Top-K (`K in 1..64`) over `logits [M, V]`
/// bfloat16 + raw IEEE-754 per-lane BF16 exponent non-finite check.
/// Grid: `(64, M, 1)`, TG: `(256, 1, 1)`, SMEM: 96 B (`k1`) / 4160 B (`general`).
struct TopKFiniteBf16Stage1Core {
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
        typedef TopKBf16BitonicHelpers H;

        const uint block_x = QS_BLOCK_IDX_X();
        const uint row = QS_BLOCK_IDX_Y();
        const uint k_req = p.qs__op_k_req;
        if (block_x >= 64u || row >= p.qs__op_m_rows || k_req == 0u || k_req > 64u) return;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgi * 32u + lane;
        const uint vocab = p.qs__op_vocab;
        const bool use_mask = (p.qs__op_has_mask != 0u);
        const size_t row_base = size_t(row) * size_t(vocab);
        const device ushort* row_logits = Loader::logitsRowPtr(b, row_base);
        const device uchar* mask_ptr = Loader::maskPtr(b);

        bool bad = false;

        if constexpr (Loader::kTop1Only) {
            // Dedicated k_req == 1 path (SMEM: 96 B, 1 barrier, minimal register footprint).
            threadgroup float* s_val = reinterpret_cast<threadgroup float*>(smem);
            threadgroup uint* s_idx = reinterpret_cast<threadgroup uint*>(smem + 32u);
            threadgroup uint* s_sg_bad = reinterpret_cast<threadgroup uint*>(smem + 64u);

            float best_v = -INFINITY;
            uint best_i = 0x7FFFFFFFu;
            if ((row_base & 7u) == 0u) {
                const uint vec_chunks = vocab >> 3u;
                const device uint4* row_vec = reinterpret_cast<const device uint4*>(row_logits);
                for (uint v_idx = block_x * 256u + tid; v_idx < vec_chunks; v_idx += 16384u) {
                    const uint4 vec = row_vec[v_idx];
                    const uint base_idx = v_idx << 3u;
                    H::processTop1Pair(vec.x, base_idx, use_mask, mask_ptr, best_v, best_i, bad);
                    H::processTop1Pair(vec.y, base_idx + 2u, use_mask, mask_ptr, best_v, best_i, bad);
                    H::processTop1Pair(vec.z, base_idx + 4u, use_mask, mask_ptr, best_v, best_i, bad);
                    H::processTop1Pair(vec.w, base_idx + 6u, use_mask, mask_ptr, best_v, best_i, bad);
                }
                const uint tail_start = vec_chunks << 3u;
                if (block_x == 0u) {
                    const uint idx = tail_start + tid;
                    if (idx < vocab) {
                        H::processTop1Lane(row_logits[idx], idx, use_mask, mask_ptr, best_v, best_i, bad);
                    }
                }
            } else {
                for (uint idx = block_x * 256u + tid; idx < vocab; idx += 16384u) {
                    H::processTop1Lane(row_logits[idx], idx, use_mask, mask_ptr, best_v, best_i, bad);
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

            if ((row_base & 7u) == 0u) {
                const uint vec_chunks = vocab >> 3u;
                const device uint4* row_vec = reinterpret_cast<const device uint4*>(row_logits);
                for (uint v_base = block_x * 256u; v_base < vec_chunks; v_base += 16384u) {
                    const float thresh_v = metal::simd_broadcast(v0, thresh_lane);
                    const uint thresh_i = metal::simd_broadcast(i0, thresh_lane);
                    const uint v_idx = v_base + tid;
                    uint4 vec = uint4(0u);
                    uint qmask = 0u;
                    const uint base_idx = v_idx << 3u;
                    if (v_idx < vec_chunks) {
                        vec = row_vec[v_idx];
                        if (H::checkSublane(ushort(vec.x & 0xFFFFu), base_idx + 0u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 1u;
                        if (H::checkSublane(ushort(vec.x >> 16u),    base_idx + 1u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 2u;
                        if (H::checkSublane(ushort(vec.y & 0xFFFFu), base_idx + 2u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 4u;
                        if (H::checkSublane(ushort(vec.y >> 16u),    base_idx + 3u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 8u;
                        if (H::checkSublane(ushort(vec.z & 0xFFFFu), base_idx + 4u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 16u;
                        if (H::checkSublane(ushort(vec.z >> 16u),    base_idx + 5u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 32u;
                        if (H::checkSublane(ushort(vec.w & 0xFFFFu), base_idx + 6u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 64u;
                        if (H::checkSublane(ushort(vec.w >> 16u),    base_idx + 7u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 128u;
                    }
                    if (metal::simd_any(qmask != 0u)) {
                        for (uint j = 0u; j < 8u; ++j) {
                            const bool qual = (qmask & (1u << j)) != 0u;
                            const uint w = (j < 4u) ? ((j < 2u) ? vec.x : vec.y) : ((j < 6u) ? vec.z : vec.w);
                            const ushort h = ((j & 1u) == 0u) ? ushort(w & 0xFFFFu) : ushort(w >> 16u);
                            H::mergeSublane32(h, base_idx + j, qual, lane, v0, i0);
                        }
                    }
                }
                const uint tail_start = vec_chunks << 3u;
                if (tail_start < vocab && block_x == 0u && sgi == 0u) {
                    const float thresh_v = metal::simd_broadcast(v0, thresh_lane);
                    const uint thresh_i = metal::simd_broadcast(i0, thresh_lane);
                    const uint idx = tail_start + lane;
                    ushort h = 0u;
                    bool qual = false;
                    if (idx < vocab) {
                        h = row_logits[idx];
                        qual = H::checkSublane(h, idx, thresh_v, thresh_i, use_mask, mask_ptr, bad);
                    }
                    H::mergeSublane32(h, idx, qual, lane, v0, i0);
                }
            } else {
                for (uint base = block_x * 256u; base < vocab; base += 16384u) {
                    const float thresh_v = metal::simd_broadcast(v0, thresh_lane);
                    const uint thresh_i = metal::simd_broadcast(i0, thresh_lane);
                    const uint idx = base + tid;
                    ushort h = 0u;
                    bool qual = false;
                    if (idx < vocab) {
                        h = row_logits[idx];
                        qual = H::checkSublane(h, idx, thresh_v, thresh_i, use_mask, mask_ptr, bad);
                    }
                    H::mergeSublane32(h, idx, qual, lane, v0, i0);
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

            if ((row_base & 7u) == 0u) {
                const uint vec_chunks = vocab >> 3u;
                const device uint4* row_vec = reinterpret_cast<const device uint4*>(row_logits);
                for (uint v_base = block_x * 256u; v_base < vec_chunks; v_base += 16384u) {
                    const float thresh_v = metal::simd_broadcast(v1, thresh_lane);
                    const uint thresh_i = metal::simd_broadcast(i1, thresh_lane);
                    const uint v_idx = v_base + tid;
                    uint4 vec = uint4(0u);
                    uint qmask = 0u;
                    const uint base_idx = v_idx << 3u;
                    if (v_idx < vec_chunks) {
                        vec = row_vec[v_idx];
                        if (H::checkSublane(ushort(vec.x & 0xFFFFu), base_idx + 0u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 1u;
                        if (H::checkSublane(ushort(vec.x >> 16u),    base_idx + 1u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 2u;
                        if (H::checkSublane(ushort(vec.y & 0xFFFFu), base_idx + 2u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 4u;
                        if (H::checkSublane(ushort(vec.y >> 16u),    base_idx + 3u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 8u;
                        if (H::checkSublane(ushort(vec.z & 0xFFFFu), base_idx + 4u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 16u;
                        if (H::checkSublane(ushort(vec.z >> 16u),    base_idx + 5u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 32u;
                        if (H::checkSublane(ushort(vec.w & 0xFFFFu), base_idx + 6u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 64u;
                        if (H::checkSublane(ushort(vec.w >> 16u),    base_idx + 7u, thresh_v, thresh_i, use_mask, mask_ptr, bad)) qmask |= 128u;
                    }
                    if (metal::simd_any(qmask != 0u)) {
                        for (uint j = 0u; j < 8u; ++j) {
                            const bool qual = (qmask & (1u << j)) != 0u;
                            const uint w = (j < 4u) ? ((j < 2u) ? vec.x : vec.y) : ((j < 6u) ? vec.z : vec.w);
                            const ushort h = ((j & 1u) == 0u) ? ushort(w & 0xFFFFu) : ushort(w >> 16u);
                            H::mergeSublane64(h, base_idx + j, qual, lane, v0, i0, v1, i1);
                        }
                    }
                }
                const uint tail_start = vec_chunks << 3u;
                if (tail_start < vocab && block_x == 0u && sgi == 0u) {
                    const float thresh_v = metal::simd_broadcast(v1, thresh_lane);
                    const uint thresh_i = metal::simd_broadcast(i1, thresh_lane);
                    const uint idx = tail_start + lane;
                    ushort h = 0u;
                    bool qual = false;
                    if (idx < vocab) {
                        h = row_logits[idx];
                        qual = H::checkSublane(h, idx, thresh_v, thresh_i, use_mask, mask_ptr, bad);
                    }
                    H::mergeSublane64(h, idx, qual, lane, v0, i0, v1, i1);
                }
            } else {
                for (uint base = block_x * 256u; base < vocab; base += 16384u) {
                    const float thresh_v = metal::simd_broadcast(v1, thresh_lane);
                    const uint thresh_i = metal::simd_broadcast(i1, thresh_lane);
                    const uint idx = base + tid;
                    ushort h = 0u;
                    bool qual = false;
                    if (idx < vocab) {
                        h = row_logits[idx];
                        qual = H::checkSublane(h, idx, thresh_v, thresh_i, use_mask, mask_ptr, bad);
                    }
                    H::mergeSublane64(h, idx, qual, lane, v0, i0, v1, i1);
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

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_TOPK_FINITE_BF16_QKH_HPP
