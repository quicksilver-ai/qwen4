// SPDX-License-Identifier: Apache-2.0
// Composable GDN Pre-Recurrence Preparation Cores (`GdnConvQkNormCore`, `GdnDecayBetaCore`).
//
// 1. `GdnConvQkNormCore`:
//    Fuses causal depthwise conv1d (`conv_k <= 4`) + persistent `conv_state_io` update +
//    SiLU activation + Q/K L2-normalization (`q_scale = 1/sqrt(DK)`, `k_scale = 1.0`, `eps = 1e-6`)
//    + Q/K/V split into ONE single zero-hazard GPU dispatch.
//    Grid: `(2 * HK + HV, 1, 1)`, TG: `(DK_TG, 1, 1)` (one head per TG, one channel per thread).
//
// 2. `GdnDecayBetaCore`:
//    Computes exact F32 log-decay `g = -exp(a_log[h]) * logaddexp(0, a[m, h] + dt_bias[h])`
//    and `beta = sigmoid(b[m, h])` for `turbonax.qwen4.shared.encodeGdnChunk`.
//    Grid: `(ceilDiv(M * HV, 256), 1, 1)`, TG: `(256, 1, 1)`.

#ifndef QS_QWEN4_MODEL_GDN_PREP_QKH_HPP
#define QS_QWEN4_MODEL_GDN_PREP_QKH_HPP

namespace qs_hooks {

static QS_DEVICE QS_FORCEINLINE float q4_gdn_bf16_to_f32(qs_bf16 v) {
    return qs_bf16_to_f32(v);
}

static QS_DEVICE QS_FORCEINLINE qs_bf16 q4_gdn_f32_to_bf16(float v) {
    return qs_f32_to_bf16_rne(v);
}

struct GdnQkvInputLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return q4_gdn_bf16_to_f32(ctx.qs__op_qkv_in[off]);
    }
};

struct GdnQkvSplitStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 bv = q4_gdn_f32_to_bf16(v);
        const qs_u64 off = (qs_u64)ctx.row_idx;
        if (ctx.group_idx == 0u) {
            ctx.qs__op_q_out[off] = bv;
        } else if (ctx.group_idx == 1u) {
            ctx.qs__op_k_out[off] = bv;
        } else {
            ctx.qs__op_v_out[off] = bv;
        }
        return bv;
    }
};

struct GdnAbInputLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 idx = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const float a_val = q4_gdn_bf16_to_f32(ctx.qs__op_a_in[idx]);
        const float dt_val = q4_gdn_bf16_to_f32(ctx.qs__op_dt_bias[ctx.col_idx]);
        const float alog = ctx.qs__op_a_log[ctx.col_idx];
        const float x = a_val + dt_val;
#if defined(__METAL_VERSION__)
        const float sp = (x > 20.0f) ? x : ((x < -20.0f) ? metal::precise::exp(x) : metal::precise::log(1.0f + metal::precise::exp(x)));
        return -metal::precise::exp(alog) * sp;
#else
        return -alog * x;
#endif
    }
};

struct GdnDecayBetaStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float g_val, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 idx = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const float b_val = q4_gdn_bf16_to_f32(ctx.qs__op_b_in[idx]);
#if defined(__METAL_VERSION__)
        const float beta = 1.0f / (1.0f + metal::precise::exp(-b_val));
#else
        const float beta = b_val;
#endif
        ctx.qs__op_g_out[idx] = g_val;
        ctx.qs__op_beta_out[idx] = beta;
        return g_val;
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// Fused GDN causal depthwise conv1d + state update + SiLU + Q/K L2-norm + Q/K/V split.
/// Grid: `(2 * hk + hv, 1, 1)`, TG: `(128, 1, 1)` (supports `dk <= 128`, `conv_k <= 4`).
struct GdnConvQkNormCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 hk = p.qs__op_hk;
        const qs_u32 hv = p.qs__op_hv;
        const qs_u32 dk = p.qs__op_dk;
        const qs_u32 conv_k = p.qs__op_conv_k;
        const float eps = p.qs__op_eps;
        const qs_u32 qkv_dim = (2u * hk + hv) * dk;

        const qs_u32 head_global = qs_tgid3.x;
        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const bool active = (tid < dk);

        qs_u32 kind = 2u; // 0=Q, 1=K, 2=V
        qs_u32 head_local = 0u;
        qs_u32 num_heads_out = hv;
        if (head_global < hk) {
            kind = 0u;
            head_local = head_global;
            num_heads_out = hk;
        } else if (head_global < 2u * hk) {
            kind = 1u;
            head_local = head_global - hk;
            num_heads_out = hk;
        } else {
            kind = 2u;
            head_local = head_global - 2u * hk;
            num_heads_out = hv;
        }
        const qs_u32 ch = head_global * dk + tid;

        // Load per-channel conv weights and persistent state [conv_k - 1, qkv_dim] into registers.
        float w[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float st[3] = { 0.0f, 0.0f, 0.0f };
        if (active) {
            for (qs_u32 k = 0u; k < conv_k && k < 4u; ++k) {
                w[k] = qs_hooks::q4_gdn_bf16_to_f32(b.qs__op_conv_w[(qs_u64)ch * (qs_u64)conv_k + (qs_u64)k]);
            }
            for (qs_u32 s = 0u; s + 1u < conv_k && s < 3u; ++s) {
                st[s] = qs_hooks::q4_gdn_bf16_to_f32(b.qs__op_conv_state_io[(qs_u64)s * (qs_u64)qkv_dim + (qs_u64)ch]);
            }
        }

        threadgroup float* tg_sq = reinterpret_cast<threadgroup float*>(smem);
        const float q_scale = metal::precise::rsqrt((float)dk);

        for (qs_u32 m = 0u; m < m_rows; ++m) {
            float val = 0.0f;
            if (active) {
                typename Binding::Coord lc{};
                lc.row_idx = m;
                lc.col_idx = ch;
                lc.row_len = qkv_dim;
                const float x_cur = Binding::eval_in(b, p, lc);

                float acc = 0.0f;
                if (conv_k == 1u) {
                    acc = x_cur * w[0];
                } else if (conv_k == 2u) {
                    acc = st[0] * w[0] + x_cur * w[1];
                    st[0] = x_cur;
                } else if (conv_k == 3u) {
                    acc = st[0] * w[0] + st[1] * w[1] + x_cur * w[2];
                    st[0] = st[1];
                    st[1] = x_cur;
                } else {
                    acc = st[0] * w[0] + st[1] * w[1] + st[2] * w[2] + x_cur * w[3];
                    st[0] = st[1];
                    st[1] = st[2];
                    st[2] = x_cur;
                }
                val = acc / (1.0f + metal::precise::exp(-acc));
            }

            if (kind < 2u) {
                const float sq_sum_sg = simd_sum(active ? (val * val) : 0.0f);
                if (QS_HW_LANE_ID() == 0u && QS_HW_WARP_ID() < 4u) {
                    tg_sq[QS_HW_WARP_ID()] = sq_sum_sg;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total_sq = 0.0f;
                const qs_u32 n_warps = (dk + 31u) / 32u;
                for (qs_u32 wi = 0u; wi < n_warps && wi < 4u; ++wi) total_sq += tg_sq[wi];
                const float inv = metal::precise::rsqrt(total_sq + eps) * ((kind == 0u) ? q_scale : 1.0f);
                val *= inv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (active) {
                const qs_u32 out_off = (m * num_heads_out + head_local) * dk + tid;
                typename Binding::Coord sc{};
                sc.row_idx = out_off;
                sc.group_idx = kind;
                (void)Binding::eval_store(val, b, p, sc);
            }
        }

        if (active) {
            for (qs_u32 s = 0u; s + 1u < conv_k && s < 3u; ++s) {
                b.qs__op_conv_state_io[(qs_u64)s * (qs_u64)qkv_dim + (qs_u64)ch] = qs_hooks::q4_gdn_f32_to_bf16(st[s]);
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// Fused GDN F32 log-decay `g` and `beta` preparation core (`Binding::eval_in -> Binding::eval_store`).
/// Grid: `(ceilDiv(m_rows * hv, 256), 1, 1)`, TG: `(256, 1, 1)`.
struct GdnDecayBetaCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 hv = p.qs__op_hv;
        const qs_u32 total = m_rows * hv;
        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const qs_u32 flat = qs_tgid3.x * 256u + tid;
        if (flat >= total) return;

        const qs_u32 m = flat / hv;
        const qs_u32 h = flat - m * hv;
        typename Binding::Coord coord{};
        coord.row_idx = m;
        coord.col_idx = h;
        coord.row_len = hv;
        const float g_val = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(g_val, b, p, coord);
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_GDN_PREP_QKH_HPP
