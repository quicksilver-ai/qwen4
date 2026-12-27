// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from Apple MLX quantized.h (6-bit load_vector / qdot / qmv_fast_impl),
// Copyright © 2023-2026 Apple Inc. (MIT License, see THIRD-PARTY-MLX.txt).
// Composable Apple Metal 4.0 Q2 Pass-2 Top-32 Exact Affine Q6-G64 Rescore + Greedy Argmax
// (`Q2Top32RerankQ6G64Core`, 2,304 B SMEM, 0 private stack allocas, TG `(256, 1, 1)`).
//
// Consumes Pass-1 per-TG top-4 candidates `(out_v, out_i)` from `turbonax_nax_int8.q2_lm_head`,
// selects the exact global Top-32 candidates (lowest-index tie-breaking), evaluates those 32 rows
// with the exact 32-lane affine Q6-G64 dot product (`0-ULP` bit-identical to `RowExactAffineQmvCore`
// Q6-G64 + BF16 rounding), detects any non-finite rescored logit via raw IEEE-754 exponent bits,
// and writes the exact greedy argmax vocab ID to `top_ids[m]` (or `VOCAB` on any non-finite
// rescored logit or invalid shortlist so `gpu_token_ids.read` always fails closed, never token 0).
//
// Grid: `(1, M, 1)`, TG: `(256, 1, 1)` (8 simdgroups x 32 lanes), SMEM: 2,304 B.
// Requires `K >= 256`, `K % 256 == 0`, `NUM_TGS >= 8`.

#ifndef QS_QWEN4_MODEL_Q2_TOP32_RERANK_Q6_G64_QKH_HPP
#define QS_QWEN4_MODEL_Q2_TOP32_RERANK_Q6_G64_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_hooks {

struct Q2Top32RerankQ6G64Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_bf16[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* xPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_x_bf16);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint8_t* wqBytes(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uint8_t*>(b.qs__op_w_q);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* scalesPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_scales);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* biasesPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_biases);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadOutV(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_out_v)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int loadOutI(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device int*>(b.qs__op_out_i)[idx];
    }
#endif
};

struct Q2Top32RerankQ6G64Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_top_ids[ctx.row_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeTopId(QS_CONST_REF(Bindings) b, size_t row, int id) {
        reinterpret_cast<device int*>(b.qs__op_top_ids)[row] = id;
    }
#endif
};

struct Q2Top32RerankQ6G64FlagStore {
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

struct Q2Top32RerankQ6G64Core {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE bool isFiniteBits(float v) {
        return (as_type<uint>(v) & 0x7F800000u) < 0x7F800000u;
    }

    static QS_DEVICE QS_FORCEINLINE float dotQ6G64RowExact(
        const device bfloat* x_row,
        const device uint8_t* w_row,
        const device bfloat* s_row,
        const device bfloat* b_row,
        int k_dim,
        uint lane
    ) {
        const device bfloat* xp = x_row + size_t(lane) * 8u;
        const device uint8_t* ws = w_row + size_t(lane) * 6u;
        const device bfloat* sc = s_row + size_t(lane >> 3);
        const device bfloat* bs = b_row + size_t(lane >> 3);

        float acc = 0.0f;
        for (int k = 0; k < k_dim; k += 256) {
            const float a0 = float(xp[0]);
            const float a1 = float(xp[1]);
            const float a2 = float(xp[2]);
            const float a3 = float(xp[3]);
            float sum = a0 + a1 + a2 + a3;
            const float xv0 = a0;
            const float xv1 = a1 / 64.0f;
            const float xv2 = a2 / 16.0f;
            const float xv3 = a3 / 4.0f;

            const float b0 = float(xp[4]);
            const float b1 = float(xp[5]);
            const float b2 = float(xp[6]);
            const float b3 = float(xp[7]);
            sum += b0 + b1 + b2 + b3;
            const float xv4 = b0;
            const float xv5 = b1 / 64.0f;
            const float xv6 = b2 / 16.0f;
            const float xv7 = b3 / 4.0f;
            xp += 256;

            const float w0  = float(ws[0] & 0x3fu);
            const float w1  = float(ws[0] & 0xc0u);
            const float w2  = float(ws[1] & 0x0fu);
            const float w3  = float(ws[1] & 0xf0u);
            const float w4  = float(ws[2] & 0x03u);
            const float w5  = float(ws[2] & 0xfcu);
            const float w6  = float(ws[3] & 0x3fu);
            const float w7  = float(ws[3] & 0xc0u);
            const float w8  = float(ws[4] & 0x0fu);
            const float w9  = float(ws[4] & 0xf0u);
            const float w10 = float(ws[5] & 0x03u);
            const float w11 = float(ws[5] & 0xfcu);
            ws += 192;

            float d = 0.0f;
            d += w0 * xv0;
            d += w1 * xv1;
            d += w2 * (xv1 * 256.0f);
            d += w3 * xv2;
            d += w4 * (xv2 * 256.0f);
            d += w5 * xv3;
            d += w6 * xv4;
            d += w7 * xv5;
            d += w8 * (xv5 * 256.0f);
            d += w9 * xv6;
            d += w10 * (xv6 * 256.0f);
            d += w11 * xv7;

            const float sv = float(sc[0]);
            const float bv = float(bs[0]);
            acc += sv * d + sum * bv;
            sc += 4;
            bs += 4;
        }
        return metal::simd_sum(acc);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t::node_t IdStore;
        typedef typename Binding::store_t::epilogue_t FlagStore;

        constexpr uint TOPK32 = 32u;
        constexpr uint TG_SIZE = 256u;
        constexpr uint SIMD_SIZE = 32u;
        constexpr uint NSIMD = 8u;
        constexpr uint TOP_K_P1 = 4u;

        const uint m = uint(QS_BLOCK_IDX_Y());
        if (m >= p.qs__op_m_rows) return;

        const int VOCAB = int(p.qs__op_vocab);
        const int NUM_TGS = int(p.qs__op_num_tgs);
        const int K = int(p.qs__op_k_dim);
        const uint lane = uint(QS_HW_LANE_ID());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint tid = sgi * SIMD_SIZE + lane;
        const size_t row_off = size_t(m) * size_t(NUM_TGS);

        struct RerankQ6Smem {
            float sc_v[NSIMD * TOPK32];
            int sc_i[NSIMD * TOPK32];
            int tg_cand_ids[TOPK32];
            float tg_exact_v[TOPK32];
        };
        static_assert(sizeof(RerankQ6Smem) == 2304u, "RerankQ6Smem size");
        threadgroup RerankQ6Smem& sm = *reinterpret_cast<threadgroup RerankQ6Smem*>(smem_raw);

        // 1. Stride over Pass-1 candidates keeping sorted top-8 in scalar SSA registers (0 allocas).
        float lv0 = -INFINITY, lv1 = -INFINITY, lv2 = -INFINITY, lv3 = -INFINITY;
        float lv4 = -INFINITY, lv5 = -INFINITY, lv6 = -INFINITY, lv7 = -INFINITY;
        int li0 = VOCAB, li1 = VOCAB, li2 = VOCAB, li3 = VOCAB;
        int li4 = VOCAB, li5 = VOCAB, li6 = VOCAB, li7 = VOCAB;
        const size_t cand_base = row_off * size_t(TOP_K_P1);
        const uint total_cands = uint(NUM_TGS) * TOP_K_P1;

#define Q6_RERANK_INS(LV_, LI_)                                            \
        do {                                                               \
            const bool gt_ = (cv > (LV_)) || (cv == (LV_) && ci < (LI_));  \
            const float tv_ = (LV_);                                       \
            const int ti_ = (LI_);                                         \
            (LV_) = gt_ ? cv : tv_;                                        \
            (LI_) = gt_ ? ci : ti_;                                        \
            cv = gt_ ? tv_ : cv;                                           \
            ci = gt_ ? ti_ : ci;                                           \
        } while (0)

        for (uint i = tid; i < total_cands; i += TG_SIZE) {
            const float fv = Loader::loadOutV(b, cand_base + size_t(i));
            const int iv = Loader::loadOutI(b, cand_base + size_t(i));
            if (isFiniteBits(fv) && iv >= 0 && iv < VOCAB) {
                if (fv > lv7 || (fv == lv7 && iv < li7)) {
                    float cv = fv;
                    int ci = iv;
                    Q6_RERANK_INS(lv0, li0); Q6_RERANK_INS(lv1, li1);
                    Q6_RERANK_INS(lv2, li2); Q6_RERANK_INS(lv3, li3);
                    Q6_RERANK_INS(lv4, li4); Q6_RERANK_INS(lv5, li5);
                    Q6_RERANK_INS(lv6, li6); Q6_RERANK_INS(lv7, li7);
                }
            }
        }
#undef Q6_RERANK_INS

        // 2. Per-simdgroup top-32 extraction into threadgroup memory.
        for (uint r = 0u; r < TOPK32; ++r) {
            const float best = metal::simd_max(lv0);
            const uint best_idu = metal::simd_min((lv0 == best) ? uint(li0) : 0xFFFFFFFFu);
            const uint win = metal::simd_min((lv0 == best && uint(li0) == best_idu) ? lane : 64u);
            if (lane == 0u) {
                sm.sc_v[sgi * TOPK32 + r] = best;
                sm.sc_i[sgi * TOPK32 + r] = isFiniteBits(best) ? int(best_idu) : VOCAB;
            }
            if (lane == win) {
                lv0 = lv1; li0 = li1; lv1 = lv2; li1 = li2;
                lv2 = lv3; li2 = li3; lv3 = lv4; li3 = li4;
                lv4 = lv5; li4 = li5; lv5 = lv6; li5 = li6;
                lv6 = lv7; li6 = li7; lv7 = -INFINITY; li7 = VOCAB;
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // 3. Merge 8 x 32 candidates into global Top-32 in `sgi == 0`.
        if (sgi == 0u) {
            const float v2_0 = sm.sc_v[0u * SIMD_SIZE + lane];
            const float v2_1 = sm.sc_v[1u * SIMD_SIZE + lane];
            const float v2_2 = sm.sc_v[2u * SIMD_SIZE + lane];
            const float v2_3 = sm.sc_v[3u * SIMD_SIZE + lane];
            const float v2_4 = sm.sc_v[4u * SIMD_SIZE + lane];
            const float v2_5 = sm.sc_v[5u * SIMD_SIZE + lane];
            const float v2_6 = sm.sc_v[6u * SIMD_SIZE + lane];
            const float v2_7 = sm.sc_v[7u * SIMD_SIZE + lane];
            const int i2_0 = sm.sc_i[0u * SIMD_SIZE + lane];
            const int i2_1 = sm.sc_i[1u * SIMD_SIZE + lane];
            const int i2_2 = sm.sc_i[2u * SIMD_SIZE + lane];
            const int i2_3 = sm.sc_i[3u * SIMD_SIZE + lane];
            const int i2_4 = sm.sc_i[4u * SIMD_SIZE + lane];
            const int i2_5 = sm.sc_i[5u * SIMD_SIZE + lane];
            const int i2_6 = sm.sc_i[6u * SIMD_SIZE + lane];
            const int i2_7 = sm.sc_i[7u * SIMD_SIZE + lane];

            uint tk2 = 0u;
            float bv2 = -INFINITY;
            int bi2 = VOCAB;
            uint bs2 = 0xFFFFFFFFu;
#define Q6_RERANK_PICK(T_, V_, I_)                                                   \
            do {                                                                     \
                if ((tk2 & (1u << (T_))) == 0u) {                                    \
                    if ((V_) > bv2 || ((V_) == bv2 && (I_) < bi2)) {                 \
                        bv2 = (V_); bi2 = (I_); bs2 = (T_);                          \
                    }                                                                \
                }                                                                    \
            } while (0)
            Q6_RERANK_PICK(0u, v2_0, i2_0); Q6_RERANK_PICK(1u, v2_1, i2_1);
            Q6_RERANK_PICK(2u, v2_2, i2_2); Q6_RERANK_PICK(3u, v2_3, i2_3);
            Q6_RERANK_PICK(4u, v2_4, i2_4); Q6_RERANK_PICK(5u, v2_5, i2_5);
            Q6_RERANK_PICK(6u, v2_6, i2_6); Q6_RERANK_PICK(7u, v2_7, i2_7);

            for (uint r = 0u; r < TOPK32; ++r) {
                const float best = metal::simd_max(bv2);
                const uint best_idu = metal::simd_min((bv2 == best) ? uint(bi2) : 0xFFFFFFFFu);
                if (bs2 != 0xFFFFFFFFu && bv2 == best && uint(bi2) == best_idu) {
                    tk2 |= (1u << bs2);
                    bv2 = -INFINITY; bi2 = VOCAB; bs2 = 0xFFFFFFFFu;
                    Q6_RERANK_PICK(0u, v2_0, i2_0); Q6_RERANK_PICK(1u, v2_1, i2_1);
                    Q6_RERANK_PICK(2u, v2_2, i2_2); Q6_RERANK_PICK(3u, v2_3, i2_3);
                    Q6_RERANK_PICK(4u, v2_4, i2_4); Q6_RERANK_PICK(5u, v2_5, i2_5);
                    Q6_RERANK_PICK(6u, v2_6, i2_6); Q6_RERANK_PICK(7u, v2_7, i2_7);
                }
                if (lane == 0u) {
                    const bool valid = isFiniteBits(best) && (best_idu < uint(VOCAB));
                    sm.tg_cand_ids[r] = valid ? int(best_idu) : VOCAB;
                }
            }
#undef Q6_RERANK_PICK
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // 4. Exact 32-lane affine Q6-G64 rescore of all 32 candidates (4 passes x 8 SGs).
        //    Bit-identical to `RowExactAffineQmvCore` Q6-G64 + BF16 rounding.
        const device bfloat* x_row = Loader::xPtr(b) + size_t(m) * size_t(K);
        const device uint8_t* wq_all = Loader::wqBytes(b);
        const device bfloat* sc_all = Loader::scalesPtr(b);
        const device bfloat* bs_all = Loader::biasesPtr(b);
        const size_t w_row_bytes = size_t(K) * 3u / 4u;
        const size_t g_row_elems = size_t(K) / 64u;

        bool saw_nonfinite = false;
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint r = pass * NSIMD + sgi;
            const int cand_id = sm.tg_cand_ids[r];
            if (cand_id >= 0 && cand_id < VOCAB) {
                const float raw_v = dotQ6G64RowExact(
                    x_row,
                    wq_all + size_t(cand_id) * w_row_bytes,
                    sc_all + size_t(cand_id) * g_row_elems,
                    bs_all + size_t(cand_id) * g_row_elems,
                    K,
                    lane
                );
                if (lane == 0u) {
                    const float cval = float(bfloat(raw_v));
                    if (isFiniteBits(cval)) {
                        sm.tg_exact_v[r] = cval;
                    } else {
                        sm.tg_exact_v[r] = -INFINITY;
                        sm.tg_cand_ids[r] = -1;
                        saw_nonfinite = true;
                    }
                }
            } else {
                if (lane == 0u) {
                    sm.tg_exact_v[r] = -INFINITY;
                }
            }
        }
        if (lane == 0u && saw_nonfinite) {
            FlagStore::setNonfinite(b);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // 5. Final exact greedy argmax over the 32 rescored rows (lowest-index tie-breaking).
        //    Any non-finite rescored candidate or invalid shortlist writes `VOCAB` (never token 0).
        if (sgi != 0u) return;
        const float v = sm.tg_exact_v[lane];
        const int id = sm.tg_cand_ids[lane];
        const bool any_nf = metal::simd_any(id < 0);
        const float best = metal::simd_max(v);
        const uint best_idu = metal::simd_min((v == best) ? uint(id) : 0xFFFFFFFFu);
        if (lane == 0u) {
            IdStore::storeTopId(b, size_t(m), (!any_nf && isFiniteBits(best) && best_idu < uint(VOCAB)) ? int(best_idu) : VOCAB);
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_Q2_TOP32_RERANK_Q6_G64_QKH_HPP
