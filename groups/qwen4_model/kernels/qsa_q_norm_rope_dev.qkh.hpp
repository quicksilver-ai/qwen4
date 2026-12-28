// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Fused QSA Indexer Query RMSNorm + Device-Position NeoX RoPE
// (`QsaQNormRopeDevCore`, 0 B SMEM, 0 stack allocas, 0 barriers, `.mlx_safe`).
//
// Collapses `stridedSlice(qsa_qk) -> rmsNorm(.fast_lossless) -> rope(.mlx)` for `M=1` QSA
// indexer queries (`hd == 128`, `rope_dims in {0, 64, 128}`) into ONE dispatch that reads the
// base RoPE position from device memory (`pos = pos_dev[0] + pos_delta`).
//
// Layout & 0-ULP parity:
//   - Grid: `(n_heads, 1, 1)`, TG: `(32, 1, 1)` (1 simdgroup per head).
//   - Lane `l in 0..31` owns channels `l, l+32, l+64, l+96`, executing the exact H=128 vec8
//     RMSNorm tree (`qs_rms_norm_bf16`, `.fast_lossless`) and NeoX RoPE (`qs_rope_mlx_bf16`,
//     `metal::exp2(-d_f * log2_base)` + `metal::fast::cos`/`sin`) 100% in registers.

#ifndef QS_QWEN4_MODEL_QSA_Q_NORM_ROPE_DEV_QKH_HPP
#define QS_QWEN4_MODEL_QSA_Q_NORM_ROPE_DEV_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct Qwen4QsaQNormRopeDevLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_q_in[(qs_u64)ctx.row_idx * 128ull + (qs_u64)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* posDevPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_pos_dev);
    }
#endif
};

struct Qwen4QsaQNormRopeDevStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 bv = qs_f32_to_bf16_rne(v);
        ctx.qs__op_q_out[(qs_u64)ctx.row_idx * 128ull + (qs_u64)ctx.col_idx] = bv;
        return bv;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Qwen4QsaQNormRopeDevCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        const qs_u32 h_idx = qs_tgid3.x;
        const qs_u32 lane = QS_HW_LANE_ID();
        if (h_idx >= p.qs__op_n_heads) return;

        typename Binding::Coord c0{};
        c0.row_idx = h_idx;
        c0.col_idx = lane;
        typename Binding::Coord c1 = c0;
        c1.col_idx = lane + 32u;
        typename Binding::Coord c2 = c0;
        c2.col_idx = lane + 64u;
        typename Binding::Coord c3 = c0;
        c3.col_idx = lane + 96u;

        float v0 = Binding::eval_in(b, p, c0);
        float v1 = Binding::eval_in(b, p, c1);
        float v2 = Binding::eval_in(b, p, c2);
        float v3 = Binding::eval_in(b, p, c3);

        // Exact `qs_rms_norm_bf16` H=128 vec8 grouping (0-ULP match to `qs.ops.rmsNorm(.fast_lossless)`).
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

        // NeoX RoPE (`traditional == false`, `pos = pos_dev[0] + pos_delta`).
        const qs_u32 rope_dims = p.qs__op_rope_dims;
        const float log2_base = as_type<float>(p.qs__op_log2_base_bits);
        const float pos = float(Loader::posDevPtr(b)[0] + int(p.qs__op_pos_delta));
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

#endif // QS_QWEN4_MODEL_QSA_Q_NORM_ROPE_DEV_QKH_HPP
