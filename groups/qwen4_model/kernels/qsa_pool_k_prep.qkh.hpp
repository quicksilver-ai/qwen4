// SPDX-License-Identifier: Apache-2.0
// Composable Qwen4 QSA Pooled-Key Preparation KGDAG (`QsaPoolKPrepCore`).
//
// Collapses the 6-op QSA block-pooling sequence into ONE zero-SMEM, zero-barrier, zero-alloca
// single-simdgroup-per-block KGDAG (`qwen4_qsa_pool_k_prep_bf16`):
//   cast(bf16->f32) -> reduceAxis(.mean, axis=1) -> cast(f32->bf16) ->
//   rmsNorm(idx_k_norm, eps, .fast_lossless) -> rope(rope_dims, neoX, log2_base, pos) ->
//   copyStrided(-> k_pool[nb_cached .. nb_cached + n_blocks])
//
// Layout & lane mapping (for served `hd == 128`, `rope_dims in {64, 128}`):
//   - Grid: `(ceilDiv(n_blocks, 8), 1, 1)`, TG: `(256, 1, 1)` (8 simdgroups = 8 blocks/TG)
//   - Each simdgroup handles one pooled block `b_idx = tgid.x * 8 + sgid`.
//   - Each lane `l in 0..31` owns the 4 strided channels `l, l+32, l+64, l+96`, so BOTH
//     `rope_dims == 64` (pairs `(l, l+32)`) and `rope_dims == 128` (pairs `(l, l+64)`, `(l+32, l+96)`)
//     execute 100% in-register with ZERO shuffles, ZERO threadgroup memory, and ZERO barriers.
//   - Matches `qs_rope_mlx_bf16` (`inv_freq = exp2(-float(i) / float(half_d) * log2_base)`,
//     `metal::fast::cos`/`sin`) and `qs.ops.rmsNorm(.fast_lossless)` (`bf16((v * inv) * w)`).

#ifndef QS_QWEN4_MODEL_QSA_POOL_K_PREP_QKH_HPP
#define QS_QWEN4_MODEL_QSA_POOL_K_PREP_QKH_HPP

namespace qs_hooks {

/// Loads and F32-averages `ratio` contiguous raw BF16 key rows for block `row_idx`, channel `col_idx`,
/// rounding the mean to BF16 (exact match to `cast -> reduceAxis(.mean) -> cast(bf16)`).
struct RawKBlockMeanLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 ratio = ctx.qs__op_ratio;
        const qs_u64 base = (qs_u64)ctx.row_idx * (qs_u64)ratio * 128ull + (qs_u64)ctx.col_idx;
        float sum = 0.0f;
        for (qs_u32 r = 0u; r < ratio; ++r) {
            sum += qs_bf16_to_f32(ctx.qs__op_k_cat[base + (qs_u64)r * 128ull]);
        }
        const float mean_f = sum / (float)ratio;
        return qs_bf16_to_f32(qs_f32_to_bf16_rne(mean_f));
    }
};

/// Stores one BF16-rounded pooled & rotated key element directly into `k_pool[(nb_cached + row_idx), col_idx]`.
struct PoolKStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 bv = qs_f32_to_bf16_rne(v);
        const qs_u64 dst_off = (qs_u64)(ctx.qs__op_nb_cached + ctx.row_idx) * 128ull + (qs_u64)ctx.col_idx;
        ctx.qs__op_k_pool[dst_off] = bv;
        return bv;
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// Pure 1-simdgroup-per-block (`hd == 128`, `rope_dims in {64, 128}`) QSA pool-K prep core.
/// Grid: `(ceilDiv(n_blocks, 8), 1, 1)`, TG: `(256, 1, 1)`.
struct PoolKPrepCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const qs_u32 sgid = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 b_idx = qs_tgid3.x * 8u + sgid;
        if (b_idx >= p.qs__op_n_blocks) return;

        typename Binding::Coord c0{};
        c0.row_idx = b_idx;
        c0.col_idx = lane;
        typename Binding::Coord c1 = c0;
        c1.col_idx = lane + 32u;
        typename Binding::Coord c2 = c0;
        c2.col_idx = lane + 64u;
        typename Binding::Coord c3 = c0;
        c3.col_idx = lane + 96u;

        // 1. Block mean (BF16-rounded via QsaRawKBlockMeanLoader)
        float v0 = Binding::eval_in(b, p, c0);
        float v1 = Binding::eval_in(b, p, c1);
        float v2 = Binding::eval_in(b, p, c2);
        float v3 = Binding::eval_in(b, p, c3);

        // 2. RMSNorm (`.fast_lossless` -> exact `qs_rms_norm_bf16` H=128 vec8 grouping):
        //    In `qs_rms_norm_bf16` (H=128, h_v8=16), lane `t in 0..15` processes 8 contiguous
        //    channels `x0 = x[8t..8t+3]`, `x1 = x[8t+4..8t+7]` as:
        //      `float4 sq = metal::fma(x1, x1, x0 * x0);`
        //      `sum_sq = (sq.x + sq.y) + (sq.z + sq.w);`
        //    with lanes `16..31` contributing `0.0f`, then `simd_sum(sum_sq)`.
        //    Lane `l` owns `v0=x[l]`, `v1=x[l+32]`, `v2=x[l+64]`, `v3=x[l+96]`, so every 8-lane
        //    group `8*g..8*g+7` (`g=0..3`) holds one contiguous 8-channel block in each `v0..v3`
        //    (`t = g, 4+g, 8+g, 12+g`). Computing the exact per-8-channel tree in-register and
        //    placing each `sum_sq` on lane `t in 0..15` (`0.0f` on `16..31`) guarantees 0-ULP
        //    bit-identical `ss` and `inv_rms` against `qs_rms_norm_bf16` for every BF16 input.
        const float v0_hi = metal::simd_shuffle_down(v0, 4u);
        const float v1_hi = metal::simd_shuffle_down(v1, 4u);
        const float v2_hi = metal::simd_shuffle_down(v2, 4u);
        const float v3_hi = metal::simd_shuffle_down(v3, 4u);
        float sq0 = metal::fma(v0_hi, v0_hi, v0 * v0);
        float sq1 = metal::fma(v1_hi, v1_hi, v1 * v1);
        float sq2 = metal::fma(v2_hi, v2_hi, v2 * v2);
        float sq3 = metal::fma(v3_hi, v3_hi, v3 * v3);
        sq0 = sq0 + metal::simd_shuffle_down(sq0, 1u);
        sq1 = sq1 + metal::simd_shuffle_down(sq1, 1u);
        sq2 = sq2 + metal::simd_shuffle_down(sq2, 1u);
        sq3 = sq3 + metal::simd_shuffle_down(sq3, 1u);
        sq0 = sq0 + metal::simd_shuffle_down(sq0, 2u);
        sq1 = sq1 + metal::simd_shuffle_down(sq1, 2u);
        sq2 = sq2 + metal::simd_shuffle_down(sq2, 2u);
        sq3 = sq3 + metal::simd_shuffle_down(sq3, 2u);
        const ushort src_lane = (ushort)((lane & 3u) << 3);
        const float g0 = metal::simd_shuffle(sq0, src_lane);
        const float g1 = metal::simd_shuffle(sq1, src_lane);
        const float g2 = metal::simd_shuffle(sq2, src_lane);
        const float g3 = metal::simd_shuffle(sq3, src_lane);
        const qs_u32 quad = lane >> 2;
        const float lane_ss = (quad == 0u) ? g0 : ((quad == 1u) ? g1 : ((quad == 2u) ? g2 : ((quad == 3u) ? g3 : 0.0f)));
        const float eps = as_type<float>(p.qs__op_eps_bits);
        const float ss = metal::simd_sum(lane_ss);
        const float inv_rms = metal::rsqrt(ss / 128.0f + eps);
        const float w0 = qs_bf16_to_f32(b.qs__op_norm_w[lane]);
        const float w1 = qs_bf16_to_f32(b.qs__op_norm_w[lane + 32u]);
        const float w2 = qs_bf16_to_f32(b.qs__op_norm_w[lane + 64u]);
        const float w3 = qs_bf16_to_f32(b.qs__op_norm_w[lane + 96u]);
        v0 = qs_bf16_to_f32(qs_f32_to_bf16_rne((v0 * inv_rms) * w0));
        v1 = qs_bf16_to_f32(qs_f32_to_bf16_rne((v1 * inv_rms) * w1));
        v2 = qs_bf16_to_f32(qs_f32_to_bf16_rne((v2 * inv_rms) * w2));
        v3 = qs_bf16_to_f32(qs_f32_to_bf16_rne((v3 * inv_rms) * w3));

        // 3. NeoX RoPE (`traditional == false`, `pos = pos_base + (nb_cached + b_idx) * ratio`)
        const qs_u32 rope_dims = p.qs__op_rope_dims;
        const float log2_base = as_type<float>(p.qs__op_log2_base_bits);
        const float pos = (float)(p.qs__op_pos_base + (p.qs__op_nb_cached + b_idx) * p.qs__op_ratio);
        if (rope_dims == 64u) {
            const float d_f = (float)lane / 32.0f;
            const float inv_freq = metal::exp2(-d_f * log2_base);
            const float th = pos * inv_freq;
            const float cs = metal::fast::cos(th);
            const float sn = metal::fast::sin(th);
            const float r0 = v0 * cs - v1 * sn;
            const float r1 = v0 * sn + v1 * cs;
            v0 = r0;
            v1 = r1;
        } else if (rope_dims == 128u) {
            const float d_f0 = (float)lane / 64.0f;
            const float inv_f0 = metal::exp2(-d_f0 * log2_base);
            const float th0 = pos * inv_f0;
            const float cs0 = metal::fast::cos(th0);
            const float sn0 = metal::fast::sin(th0);
            const float r0 = v0 * cs0 - v2 * sn0;
            const float r2 = v0 * sn0 + v2 * cs0;
            v0 = r0;
            v2 = r2;

            const float d_f1 = (float)(lane + 32u) / 64.0f;
            const float inv_f1 = metal::exp2(-d_f1 * log2_base);
            const float th1 = pos * inv_f1;
            const float cs1 = metal::fast::cos(th1);
            const float sn1 = metal::fast::sin(th1);
            const float r1 = v1 * cs1 - v3 * sn1;
            const float r3 = v1 * sn1 + v3 * cs1;
            v1 = r1;
            v3 = r3;
        }

        // 4. Direct BF16 store into `k_pool[nb_cached + b_idx, 0..127]`
        (void)Binding::eval_store(v0, b, p, c0);
        (void)Binding::eval_store(v1, b, p, c1);
        (void)Binding::eval_store(v2, b, p, c2);
        (void)Binding::eval_store(v3, b, p, c3);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_QSA_POOL_K_PREP_QKH_HPP
