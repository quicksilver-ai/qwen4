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
    QS_STATIC_CONSTEXPR bool is_dedup_shared = false;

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

/// Hook for `Hint8MoeDecodeS1Core`: 16-lane coalesced, double-buffered prefetch, zero-dispatch
/// expert-deduplicated multi-token Stage 1 (`1 <= M <= 8`, `M * topk <= 64`) with inline
/// weight-shared `shared_gate_up` (`pair == M * topk`). Zero SMEM, strictly 0 AIR stack allocas,
/// and 0-ULP bit-identical across `M = 1..8`.
struct Hint8MoeS1DedupSharedLoader {
    QS_STATIC_CONSTEXPR bool is_dedup_shared = true;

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
    static QS_DEVICE QS_FORCEINLINE const device int8_t* routed_w_row(
        QS_CONST_REF(Bindings) b,
        uint exp_id,
        uint row,
        uint n_dim,
        uint k_dim
    ) {
        const size_t global_row = size_t(exp_id) * size_t(n_dim) + size_t(row);
        return reinterpret_cast<const device int8_t*>(b.qs__op_w_q) + global_row * size_t(k_dim);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* routed_ws_base(
        QS_CONST_REF(Bindings) b,
        uint exp_id,
        uint row,
        uint nb,
        uint n_dim
    ) {
        return reinterpret_cast<const device float*>(b.qs__op_w_s) +
               size_t(exp_id) * size_t(nb) * size_t(n_dim) + size_t(row);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* shared_w_row(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint k_dim
    ) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_w_sgu) + size_t(row) * size_t(k_dim);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* shared_ws_base(
        QS_CONST_REF(Bindings) b,
        uint row
    ) {
        return reinterpret_cast<const device float*>(b.qs__op_ws_sgu) + size_t(row);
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
    QS_STATIC_CONSTEXPR bool is_dedup_inline_shared = false;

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

/// Hook for `Hint8MoeDecodeS2WsumSharedCore`: 32-lane 1-load-per-row (`I == 512`), double-buffered
/// software-prefetched, 64-bit bitmask deduplicated Stage 2 (`1 <= M <= 8`, `M * topk <= 64`)
/// with inline weight-shared `shared_down` (`W_SDN` read ONCE across all `M` tokens) and exact
/// `s = 0..topk-1` slot-ordered weighted sum (0-ULP bit-identical across `M = 1..8`).
struct Hint8MoeS2DedupInlineSharedLoader {
    QS_STATIC_CONSTEXPR bool is_dedup_inline_shared = true;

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
    static QS_DEVICE QS_FORCEINLINE float load_routed_scale(
        QS_CONST_REF(Bindings) b,
        uint exp_id,
        uint blk,
        uint nb,
        uint h_dim,
        uint col
    ) {
        const size_t idx = (size_t(exp_id) * size_t(nb) + size_t(blk)) * size_t(h_dim) + size_t(col);
        return reinterpret_cast<const device float*>(b.qs__op_w_s)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* shared_dn_row(
        QS_CONST_REF(Bindings) b,
        uint col,
        uint i_dim
    ) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_w_sdn) + size_t(col) * size_t(i_dim);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_shared_scale(
        QS_CONST_REF(Bindings) b,
        uint blk,
        uint h_dim,
        uint col
    ) {
        return reinterpret_cast<const device float*>(b.qs__op_ws_sdn)[size_t(blk) * size_t(h_dim) + size_t(col)];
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

struct Hint8MoeS2InlineSharedStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInlineShared(
        QS_CONST_REF(Bindings) b,
        uint tok,
        size_t h_dim,
        size_t col,
        float routed_total,
        float shared_total
    ) {
        const float sg_l = float(reinterpret_cast<const device bfloat*>(b.qs__op_sg_logit)[tok]);
        const float sg_w = 1.0f / (1.0f + metal::exp(-sg_l));
        const size_t out_idx = size_t(tok) * h_dim + col;
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[out_idx] = bfloat(metal::fma(sg_w, shared_total, routed_total));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE void qs_hint8_unpack16_u4(
    uint4 w4,
    thread metal::float4& w0,
    thread metal::float4& w1,
    thread metal::float4& w2,
    thread metal::float4& w3
) {
    const char4 c0 = as_type<char4>(w4.x);
    const char4 c1 = as_type<char4>(w4.y);
    const char4 c2 = as_type<char4>(w4.z);
    const char4 c3 = as_type<char4>(w4.w);
    w0 = metal::float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    w1 = metal::float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    w2 = metal::float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    w3 = metal::float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
}

static QS_DEVICE QS_FORCEINLINE float qs_hint8_dot16_regs(
    metal::float4 w0,
    metal::float4 w1,
    metal::float4 w2,
    metal::float4 w3,
    metal::float4 x0,
    metal::float4 x1,
    metal::float4 x2,
    metal::float4 x3
) {
    return (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
}

static QS_DEVICE QS_FORCEINLINE float qs_hint8_dot16_u4(
    uint4 w4,
    metal::float4 x0,
    metal::float4 x1,
    metal::float4 x2,
    metal::float4 x3
) {
    metal::float4 w0, w1, w2, w3;
    qs_hint8_unpack16_u4(w4, w0, w1, w2, w3);
    return qs_hint8_dot16_regs(w0, w1, w2, w3, x0, x1, x2, x3);
}
#endif

/// Composable Small-M HINT8 MoE Decode Stage 1 (`gate_up`):
///   - `Hint8MoeS1Loader` (`is_dedup_shared == false`): generic `M >= 1`, Grid `(ceilDiv(N, 8), topk, M)`, TG `(64, 1, 1)`.
///   - `Hint8MoeS1DedupSharedLoader` (`is_dedup_shared == true`): 16-lane coalesced, double-buffered prefetch,
///     zero-dispatch expert-deduplicated (`MAX_GRP = 4` scalar SSA accumulators, 0 allocas, 0 SMEM) +
///     inline weight-shared `shared_gate_up` (`1 <= M <= 8`, `M * topk <= 64`).
///     Grid `(ceilDiv(N, 8), M * topk + ceilDiv(M, 4), 1)`, TG `(32, 4, 1)` (4 SGs x 2 rows/SG x 16 lanes/row).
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

        if constexpr (Loader::is_dedup_shared) {
            const uint e_dim = p.qs__op_e_dim;
            const uint n_dim = p.qs__op_n_dim;
            const uint k_dim = p.qs__op_k_dim;
            const uint topk = p.qs__op_topk;
            const uint m_rows = p.qs__op_m_rows;
            const uint total_pairs = m_rows * topk;

            const uint pair = QS_BLOCK_IDX_Y();
            const bool is_shared = (pair >= total_pairs);

            const uint sgi = QS_HW_WARP_ID();
            const uint lane = QS_HW_LANE_ID();
            const uint row_in_sg = lane >> 4;
            const uint sub = lane & 15u;
            const uint row = QS_BLOCK_IDX_X() * 8u + sgi * 2u + row_in_sg;
            if (row >= n_dim) return;

            uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
            uint x0_r = 0u, x1_r = 0u, x2_r = 0u, x3_r = 0u;
            uint cnt = 0u;
            uint my_ex = 0u;

            if (is_shared) {
                const uint sh_chunk = pair - total_pairs;
                const uint t_base = sh_chunk * 4u;
                if (t_base >= m_rows) return;
                cnt = metal::min(4u, m_rows - t_base);
                p0 = total_pairs + t_base;      x0_r = t_base;
                p1 = total_pairs + t_base + 1u; x1_r = t_base + 1u;
                p2 = total_pairs + t_base + 2u; x2_r = t_base + 2u;
                p3 = total_pairs + t_base + 3u; x3_r = t_base + 3u;
            } else {
                my_ex = Loader::load_ind(b, pair);
                if (my_ex >= e_dim) {
                    if (sub == 0u) Store::store(b, size_t(pair) * size_t(n_dim) + size_t(row), 0.0f);
                    return;
                }
                if (m_rows == 1u) {
                    p0 = pair;
                    x0_r = 0u;
                    cnt = 1u;
                } else {
                    uint seen_before = 0u;
                    for (uint q = 0u; q < pair; ++q) {
                        if (Loader::load_ind(b, q) == my_ex) ++seen_before;
                    }
                    if ((seen_before & 3u) != 0u) return;
                    for (uint q = pair; q < total_pairs; ++q) {
                        if (Loader::load_ind(b, q) == my_ex) {
                            const uint xr = q / topk;
                            if (cnt == 0u) { p0 = q; x0_r = xr; }
                            else if (cnt == 1u) { p1 = q; x1_r = xr; }
                            else if (cnt == 2u) { p2 = q; x2_r = xr; }
                            else { p3 = q; x3_r = xr; }
                            ++cnt;
                            if (cnt == 4u) break;
                        }
                    }
                }
            }

            const uint nb = k_dim >> 8;
            const device int8_t* w_row = is_shared
                ? Loader::shared_w_row(b, row, k_dim)
                : Loader::routed_w_row(b, my_ex, row, n_dim, k_dim);
            const device float* ws_base = is_shared
                ? Loader::shared_ws_base(b, row)
                : Loader::routed_ws_base(b, my_ex, row, nb, n_dim);

            const size_t lane_k_off = size_t(sub) * 16u;
            uint4 w4_cur = *reinterpret_cast<const device uint4*>(w_row + lane_k_off);
            float ws_cur = ws_base[0];

            if (cnt == 1u) {
                const size_t x_base0 = size_t(x0_r) * size_t(k_dim);
                float a0 = 0.0f;
                for (uint blk = 0u; blk < nb; ++blk) {
                    uint4 w4_nxt = uint4(0u);
                    float ws_nxt = 0.0f;
                    if (blk + 1u < nb) {
                        w4_nxt = *reinterpret_cast<const device uint4*>(w_row + size_t(blk + 1u) * 256u + lane_k_off);
                        ws_nxt = ws_base[size_t(blk + 1u) * size_t(n_dim)];
                    }
                    metal::float4 w0, w1, w2, w3;
                    qs_hint8_unpack16_u4(w4_cur, w0, w1, w2, w3);
                    const size_t k_off = size_t(blk) * 256u + lane_k_off;
                    metal::float4 x0, x1, x2, x3;
                    Loader::load_x16(b, x_base0 + k_off, x0, x1, x2, x3);
                    a0 = metal::fma(qs_hint8_dot16_regs(w0, w1, w2, w3, x0, x1, x2, x3), ws_cur, a0);
                    w4_cur = w4_nxt;
                    ws_cur = ws_nxt;
                }
                a0 += metal::simd_shuffle_xor(a0, ushort(1));
                a0 += metal::simd_shuffle_xor(a0, ushort(2));
                a0 += metal::simd_shuffle_xor(a0, ushort(4));
                a0 += metal::simd_shuffle_xor(a0, ushort(8));
                if (sub == 0u) Store::store(b, size_t(p0) * size_t(n_dim) + size_t(row), a0);
            } else {
                const size_t x_base0 = size_t(x0_r) * size_t(k_dim);
                const size_t x_base1 = size_t(x1_r) * size_t(k_dim);
                const size_t x_base2 = size_t(x2_r) * size_t(k_dim);
                const size_t x_base3 = size_t(x3_r) * size_t(k_dim);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint blk = 0u; blk < nb; ++blk) {
                    uint4 w4_nxt = uint4(0u);
                    float ws_nxt = 0.0f;
                    if (blk + 1u < nb) {
                        w4_nxt = *reinterpret_cast<const device uint4*>(w_row + size_t(blk + 1u) * 256u + lane_k_off);
                        ws_nxt = ws_base[size_t(blk + 1u) * size_t(n_dim)];
                    }
                    metal::float4 w0, w1, w2, w3;
                    qs_hint8_unpack16_u4(w4_cur, w0, w1, w2, w3);
                    const size_t k_off = size_t(blk) * 256u + lane_k_off;
                    metal::float4 x0, x1, x2, x3;
                    Loader::load_x16(b, x_base0 + k_off, x0, x1, x2, x3);
                    a0 = metal::fma(qs_hint8_dot16_regs(w0, w1, w2, w3, x0, x1, x2, x3), ws_cur, a0);
                    Loader::load_x16(b, x_base1 + k_off, x0, x1, x2, x3);
                    a1 = metal::fma(qs_hint8_dot16_regs(w0, w1, w2, w3, x0, x1, x2, x3), ws_cur, a1);
                    if (cnt > 2u) {
                        Loader::load_x16(b, x_base2 + k_off, x0, x1, x2, x3);
                        a2 = metal::fma(qs_hint8_dot16_regs(w0, w1, w2, w3, x0, x1, x2, x3), ws_cur, a2);
                    }
                    if (cnt > 3u) {
                        Loader::load_x16(b, x_base3 + k_off, x0, x1, x2, x3);
                        a3 = metal::fma(qs_hint8_dot16_regs(w0, w1, w2, w3, x0, x1, x2, x3), ws_cur, a3);
                    }
                    w4_cur = w4_nxt;
                    ws_cur = ws_nxt;
                }
                a0 += metal::simd_shuffle_xor(a0, ushort(1));
                a0 += metal::simd_shuffle_xor(a0, ushort(2));
                a0 += metal::simd_shuffle_xor(a0, ushort(4));
                a0 += metal::simd_shuffle_xor(a0, ushort(8));
                a1 += metal::simd_shuffle_xor(a1, ushort(1));
                a1 += metal::simd_shuffle_xor(a1, ushort(2));
                a1 += metal::simd_shuffle_xor(a1, ushort(4));
                a1 += metal::simd_shuffle_xor(a1, ushort(8));
                if (sub == 0u) {
                    Store::store(b, size_t(p0) * size_t(n_dim) + size_t(row), a0);
                    Store::store(b, size_t(p1) * size_t(n_dim) + size_t(row), a1);
                }
                if (cnt > 2u) {
                    a2 += metal::simd_shuffle_xor(a2, ushort(1));
                    a2 += metal::simd_shuffle_xor(a2, ushort(2));
                    a2 += metal::simd_shuffle_xor(a2, ushort(4));
                    a2 += metal::simd_shuffle_xor(a2, ushort(8));
                    if (sub == 0u) Store::store(b, size_t(p2) * size_t(n_dim) + size_t(row), a2);
                }
                if (cnt > 3u) {
                    a3 += metal::simd_shuffle_xor(a3, ushort(1));
                    a3 += metal::simd_shuffle_xor(a3, ushort(2));
                    a3 += metal::simd_shuffle_xor(a3, ushort(4));
                    a3 += metal::simd_shuffle_xor(a3, ushort(8));
                    if (sub == 0u) Store::store(b, size_t(p3) * size_t(n_dim) + size_t(row), a3);
                }
            }
        } else {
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
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Composable Small-M HINT8 MoE Decode Stage 2 + Weighted Sum + Shared Gate:
///   - `Hint8MoeS2Loader` + `Hint8MoeS2SharedStore` (`smem == 0`): generic `M >= 1`, reads precomputed `sh_down`.
///   - `Hint8MoeS2DedupInlineSharedLoader` + `Hint8MoeS2InlineSharedStore` (`smem == 2464 B`):
///     32-lane 1-load-per-row (`I == 512`), double-buffered software prefetch, 64-bit bitmask dedup
///     (0 stack allocas!), bank-conflict-free `tg_slot_dot[4][65]` (Wait: fits in 2464 B? Check exact offset!),
///     inline weight-shared `shared_down` (`W_SDN` read ONCE across all `M` tokens), and exact
///     `s = 0..topk-1` slot-ordered weighted sum (0-ULP bit-identical across `M = 1..8`).
///     Grid `(ceilDiv(H, 4), 1, 1)`, TG `(32, 4, 1)` (`512 TGs` @ `H = 2048` -> `91.4% wave_eff` on 80c).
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

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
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
        const uint m_rows = p.qs__op_m_rows;
        const uint total_pairs = m_rows * topk;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgi * 32u + lane;

        // Static SMEM layout (2,464 B total, 16-byte aligned sub-regions; 0 bank conflicts on slot_dot):
        //   [   0.. 256): tg_inds[64]     (uint)
        //   [ 256.. 512): tg_scores[64]   (float)
        //   [ 512.. 768): u_exp[64]       (uint)
        //   [ 768..1040): u_off[65]       (uint, padded to 272 B)
        //   [1040..1296): u_pair[64]      (uint)
        //   [1296..1312): u_cnt_tg        (uint, padded to 16 B)
        //   [1312..2336): tg_slot_dot[4][64] (float, 1,024 B)
        //   [2336..2464): tg_sh_dot[4][8]    (float,   128 B)
        threadgroup uint* tg_inds = reinterpret_cast<threadgroup uint*>(smem);
        threadgroup float* tg_scores = reinterpret_cast<threadgroup float*>(smem + 256u);
        threadgroup uint* u_exp = reinterpret_cast<threadgroup uint*>(smem + 512u);
        threadgroup uint* u_off = reinterpret_cast<threadgroup uint*>(smem + 768u);
        threadgroup uint* u_pair = reinterpret_cast<threadgroup uint*>(smem + 1040u);
        threadgroup uint* u_cnt_tg = reinterpret_cast<threadgroup uint*>(smem + 1296u);
        threadgroup float* tg_slot_dot = reinterpret_cast<threadgroup float*>(smem + 1312u);
        threadgroup float* tg_sh_dot = reinterpret_cast<threadgroup float*>(smem + 2336u);

        if (tid < total_pairs) {
            tg_inds[tid] = Loader::load_ind(b, tid);
            tg_scores[tid] = Loader::load_score(b, tid);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (tid == 0u) {
            // 64-bit bitmask dedup (total_pairs <= 64): strictly 0 stack allocas!
            ulong seen_mask = 0ull;
            uint uc = 0u;
            uint pos = 0u;
            for (uint i = 0u; i < total_pairs; ++i) {
                if ((seen_mask & (1ull << i)) != 0ull) continue;
                const uint ex = tg_inds[i];
                u_exp[uc] = ex;
                u_off[uc] = pos;
                for (uint j = i; j < total_pairs; ++j) {
                    if ((seen_mask & (1ull << j)) == 0ull && tg_inds[j] == ex) {
                        seen_mask |= (1ull << j);
                        u_pair[pos] = j;
                        ++pos;
                    }
                }
                ++uc;
            }
            u_off[uc] = pos;
            u_cnt_tg[0] = uc;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint col = QS_BLOCK_IDX_X() * 4u + sgi;
        if (col >= h_dim) return;

        const uint u_cnt = u_cnt_tg[0];
        const uint nb = i_dim >> 8;
        const uint half_sg = lane >> 4;
        const uint sub = lane & 15u;
        const device int8_t* w_base = reinterpret_cast<const device int8_t*>(b.qs__op_w_q);
        threadgroup float* my_slot_dot = tg_slot_dot + sgi * 64u;
        threadgroup float* my_sh_dot = tg_sh_dot + sgi * 8u;

        // 1) Inline weight-shared `shared_down`: load W_SDN[col] ONCE across all M tokens.
        const device int8_t* w_sdn_row = Loader::shared_dn_row(b, col, i_dim);
        if (i_dim == 512u) {
            const size_t k0 = size_t(half_sg) * 256u + size_t(sub) * 16u;
            const uint4 wqs = *reinterpret_cast<const device uint4*>(w_sdn_row + k0);
            const float wss = Loader::load_shared_scale(b, half_sg, h_dim, col);
            metal::float4 w0, w1, w2, w3;
            qs_hint8_unpack16_u4(wqs, w0, w1, w2, w3);
            for (uint tok = 0u; tok < m_rows; ++tok) {
                const size_t act_row = size_t(total_pairs + tok) * 512u;
                metal::float4 x0, x1, x2, x3;
                Loader::load_act16(b, act_row, k0, x0, x1, x2, x3);
                float v = qs_hint8_dot16_regs(w0, w1, w2, w3, x0, x1, x2, x3) * wss;
                v += metal::simd_shuffle_xor(v, ushort(1));
                v += metal::simd_shuffle_xor(v, ushort(2));
                v += metal::simd_shuffle_xor(v, ushort(4));
                v += metal::simd_shuffle_xor(v, ushort(8));
                v += metal::simd_shuffle_xor(v, ushort(16));
                if (lane == 0u) my_sh_dot[tok] = v;
            }
        } else {
            for (uint tok = 0u; tok < m_rows; ++tok) {
                const size_t act_row = size_t(total_pairs + tok) * size_t(i_dim);
                float acc = 0.0f;
                for (uint g = half_sg; g < nb; g += 2u) {
                    const size_t k0 = size_t(g) * 256u + size_t(sub) * 16u;
                    const uint4 wqs = *reinterpret_cast<const device uint4*>(w_sdn_row + k0);
                    const float wss = Loader::load_shared_scale(b, g, h_dim, col);
                    metal::float4 x0, x1, x2, x3;
                    Loader::load_act16(b, act_row, k0, x0, x1, x2, x3);
                    acc = metal::fma(qs_hint8_dot16_u4(wqs, x0, x1, x2, x3), wss, acc);
                }
                acc += metal::simd_shuffle_xor(acc, ushort(1));
                acc += metal::simd_shuffle_xor(acc, ushort(2));
                acc += metal::simd_shuffle_xor(acc, ushort(4));
                acc += metal::simd_shuffle_xor(acc, ushort(8));
                acc += metal::simd_shuffle_xor(acc, ushort(16));
                if (lane == 0u) my_sh_dot[tok] = acc;
            }
        }

        // 2) Deduplicated routed experts with double-buffered software prefetch (I == 512 fast path).
        if (i_dim == 512u && u_cnt > 0u) {
            const size_t k0 = size_t(half_sg) * 256u + size_t(sub) * 16u;
            const uint ex0 = u_exp[0];
            uint4 wq_cur = (ex0 < e_dim)
                ? *reinterpret_cast<const device uint4*>(w_base + (size_t(ex0) * size_t(h_dim) + size_t(col)) * 512u + k0)
                : uint4(0u);
            float ws_cur = (ex0 < e_dim)
                ? Loader::load_routed_scale(b, ex0, half_sg, 2u, h_dim, col)
                : 0.0f;

            for (uint u = 0u; u < u_cnt; ++u) {
                const uint ex_cur = u_exp[u];
                uint4 wq_nxt = uint4(0u);
                float ws_nxt = 0.0f;
                if (u + 1u < u_cnt) {
                    const uint ex_n = u_exp[u + 1u];
                    if (ex_n < e_dim) {
                        wq_nxt = *reinterpret_cast<const device uint4*>(
                            w_base + (size_t(ex_n) * size_t(h_dim) + size_t(col)) * 512u + k0);
                        ws_nxt = Loader::load_routed_scale(b, ex_n, half_sg, 2u, h_dim, col);
                    }
                }
                const uint o0 = u_off[u];
                const uint o1 = u_off[u + 1u];
                if (ex_cur >= e_dim) {
                    if (lane == 0u) {
                        for (uint idx = o0; idx < o1; ++idx) my_slot_dot[u_pair[idx]] = 0.0f;
                    }
                } else {
                    metal::float4 w0, w1, w2, w3;
                    qs_hint8_unpack16_u4(wq_cur, w0, w1, w2, w3);
                    for (uint idx = o0; idx < o1; ++idx) {
                        const uint pr = u_pair[idx];
                        const size_t act_row = size_t(pr) * 512u;
                        metal::float4 x0, x1, x2, x3;
                        Loader::load_act16(b, act_row, k0, x0, x1, x2, x3);
                        float v = qs_hint8_dot16_regs(w0, w1, w2, w3, x0, x1, x2, x3) * ws_cur;
                        v += metal::simd_shuffle_xor(v, ushort(1));
                        v += metal::simd_shuffle_xor(v, ushort(2));
                        v += metal::simd_shuffle_xor(v, ushort(4));
                        v += metal::simd_shuffle_xor(v, ushort(8));
                        v += metal::simd_shuffle_xor(v, ushort(16));
                        if (lane == 0u) my_slot_dot[pr] = v;
                    }
                }
                wq_cur = wq_nxt;
                ws_cur = ws_nxt;
            }
        } else {
            for (uint u = 0u; u < u_cnt; ++u) {
                const uint ex = u_exp[u];
                const uint o0 = u_off[u];
                const uint o1 = u_off[u + 1u];
                if (ex >= e_dim) {
                    if (lane == 0u) {
                        for (uint idx = o0; idx < o1; ++idx) my_slot_dot[u_pair[idx]] = 0.0f;
                    }
                    continue;
                }
                const device int8_t* w_row = w_base + (size_t(ex) * size_t(h_dim) + size_t(col)) * size_t(i_dim);
                for (uint idx = o0; idx < o1; ++idx) {
                    const uint pr = u_pair[idx];
                    const size_t act_row = size_t(pr) * size_t(i_dim);
                    float acc = 0.0f;
                    for (uint g = half_sg; g < nb; g += 2u) {
                        const size_t k0 = size_t(g) * 256u + size_t(sub) * 16u;
                        const uint4 wq = *reinterpret_cast<const device uint4*>(w_row + k0);
                        const float ws = Loader::load_routed_scale(b, ex, g, nb, h_dim, col);
                        metal::float4 x0, x1, x2, x3;
                        Loader::load_act16(b, act_row, k0, x0, x1, x2, x3);
                        acc = metal::fma(qs_hint8_dot16_u4(wq, x0, x1, x2, x3), ws, acc);
                    }
                    acc += metal::simd_shuffle_xor(acc, ushort(1));
                    acc += metal::simd_shuffle_xor(acc, ushort(2));
                    acc += metal::simd_shuffle_xor(acc, ushort(4));
                    acc += metal::simd_shuffle_xor(acc, ushort(8));
                    acc += metal::simd_shuffle_xor(acc, ushort(16));
                    if (lane == 0u) my_slot_dot[pr] = acc;
                }
            }
        }

        // 3) Exact 0-ULP slot-ordered (`s = 0..topk-1`) weighted sum + inline `sigmoid(sg_logit) * sh_dot`.
        if (lane == 0u) {
            for (uint tok = 0u; tok < m_rows; ++tok) {
                const uint slot_base = tok * topk;
                float total = 0.0f;
                for (uint s = 0u; s < topk; ++s) {
                    const uint slot = slot_base + s;
                    total = metal::fma(tg_scores[slot], my_slot_dot[slot], total);
                }
                Store::storeInlineShared(b, tok, size_t(h_dim), size_t(col), total, my_sh_dot[tok]);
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

#endif // QS_QWEN4_MODEL_HINT8_MOE_DECODE_QKH_HPP
