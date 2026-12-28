// SPDX-License-Identifier: Apache-2.0
// Composable GDN Pre-Recurrence Preparation Cores (`GdnConvQkNormCore`, `GdnDecayBetaCore`).
//
// 1. `GdnConvQkNormCore`:
//    Fuses causal depthwise conv1d (`conv_k <= 4`) + persistent `conv_state_io` update +
//    BF16-rounded SiLU activation + Q/K RMS-normalization matching `gdn_core_prework.metal`
//    (`conv = bf16(acc)`, `sig = bf16(sigmoid(conv))`, `act = bf16(conv * sig)`,
//    `inv = precise::rsqrt(sumsq / float(dk) + eps)`, `rms = bf16(act * inv)`,
//    `out = bf16(scale_bf16 * rms)` with `q_scale = bf16(1/dk)`, `k_scale = bf16(1/sqrt(dk))`).
//    Supports arbitrary `qkv_stride >= qkv_dim` (e.g. `12288` for joined `in_proj_qkvz`).
//    For served `dk == 128`: 1 simdgroup (32 lanes x 4 scalar-SSA channels per lane, 0 allocas,
//    exact `gdn_core_prework.metal` lane map so `simd_sum` reduction order is bit-equal).
//
// 2. `GdnDecayBetaCore`:
//    Computes exact F32 log-decay `g = -exp(a_log[h]) * logaddexp(0, a[m, h] + dt_bias[h])`
//    and BF16-rounded `beta = float(bf16(sigmoid(b[m, h])))` for `turbonax.qwen4.shared.encodeGdnChunk`.
//    Supports strided joined `[m, 2*hv]` `gdn_ab` via `(a_stride, b_stride, b_off)`.

#ifndef QS_QWEN4_MODEL_GDN_PREP_QKH_HPP
#define QS_QWEN4_MODEL_GDN_PREP_QKH_HPP

namespace qs_hooks {

static QS_DEVICE QS_FORCEINLINE float q4_gdn_bf16_to_f32(qs_bf16 v) {
    return qs_bf16_to_f32(v);
}

static QS_DEVICE QS_FORCEINLINE qs_bf16 q4_gdn_f32_to_bf16(float v) {
    return qs_f32_to_bf16_rne(v);
}

static QS_DEVICE QS_FORCEINLINE float q4_gdn_mlx_sigmoid_bf16_f32(qs_bf16 x) {
    const float xf = q4_gdn_bf16_to_f32(x);
#if defined(__METAL_VERSION__)
    // Exact MLX Metal `Sigmoid<bfloat16_t>` rounding (matches `gdn_prework.metal` TAB=0/1 &
    // `native_blocks.zig:bf16SigmoidBits` 65,536/65,536 bit-exact):
    //   `T y = T(1) / (T(1) + T(exp(abs(x)))); return (x < T(0)) ? y : T(1) - y;`
    if (metal::isnan(xf)) return xf;
    const qs_bf16 ex = q4_gdn_f32_to_bf16(metal::precise::exp(metal::fabs(xf)));
    const qs_bf16 den = q4_gdn_f32_to_bf16(1.0f + q4_gdn_bf16_to_f32(ex));
    const qs_bf16 y = q4_gdn_f32_to_bf16(1.0f / q4_gdn_bf16_to_f32(den));
    const qs_bf16 out = (xf < 0.0f) ? y : q4_gdn_f32_to_bf16(1.0f - q4_gdn_bf16_to_f32(y));
    return q4_gdn_bf16_to_f32(out);
#else
    return xf;
#endif
}

static QS_DEVICE QS_FORCEINLINE float q4_gdn_msv_log1p(float x) {
#if defined(__METAL_VERSION__)
    // Exact match to `kernels/gdn/log1p.metal` (`gdn_prework.metal:69`) on finite inputs;
    // guard non-finite `1.0f + x` so `+INF / +INF` never produces `NaN`.
    const float xp1 = 1.0f + x;
    if (!metal::isfinite(xp1)) return x;
    if (xp1 == metal::numeric_limits<float>::max()) return metal::numeric_limits<float>::max();
    if (xp1 == 1.0f) return x;
    return x * (metal::log(xp1) / (xp1 - 1.0f));
#else
    return x;
#endif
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
        const qs_u64 a_idx = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const float a_val = q4_gdn_bf16_to_f32(ctx.qs__op_a_in[a_idx]);
        const float dt_val = q4_gdn_bf16_to_f32(ctx.qs__op_dt_bias[ctx.col_idx]);
        const float alog = ctx.qs__op_a_log[ctx.col_idx];
        // Match served plugin `gdn.zig:3235` (`gdnPreworkFused(..., .g_dtype = .float32)`):
        // `apd = bf16(a + dt_bias)`, full F32 log-decay `g = -(exp(a_log) * softplus(apd))`
        // (never round `decay` to BF16: `TNX_GDN_PREWORK_BF16=1` is for lazy-commit `pk`/`pv` only).
        const float apd = q4_gdn_bf16_to_f32(q4_gdn_f32_to_bf16(a_val + dt_val));
#if defined(__METAL_VERSION__)
        const float sp = (apd > 20.0f) ? apd : ((apd < -20.0f) ? metal::precise::exp(apd) : metal::precise::log(1.0f + metal::precise::exp(apd)));
        return -(metal::precise::exp(alog) * sp);
#else
        return -alog * apd;
#endif
    }
};

struct GdnAbLinearInputLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 a_idx = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const float a_val = q4_gdn_bf16_to_f32(ctx.qs__op_a_in[a_idx]);
        const float dt_val = q4_gdn_bf16_to_f32(ctx.qs__op_dt_bias[ctx.col_idx]);
        const float alog = ctx.qs__op_a_log[ctx.col_idx];
        // Match `GdnAbInputLoader` (`M <= 12` / `M >= 64`) and `GdnDecode1DispCore`:
        // round `apd = bf16(a + dt_bias)` before F32 softplus and linear decay
        // `g = exp(-exp(A_log) * msv_log1p(exp(apd)))`, clamping softplus to `apd` for `apd > 20.0f`
        // so `exp(apd)` never overflows to `+INF -> NaN`.
        const float apd = q4_gdn_bf16_to_f32(q4_gdn_f32_to_bf16(a_val + dt_val));
#if defined(__METAL_VERSION__)
        const float sp = (apd > 20.0f) ? apd : q4_gdn_msv_log1p(metal::precise::exp(apd));
        const float ea = metal::precise::exp(alog);
        return metal::precise::exp(-(ea * sp));
#else
        return -alog * apd;
#endif
    }
};

// Overflow-safe exact F32 gate loader matching `turbonax` `gdn_f32_gate.qkh.hpp`
// (`GdnOq4eDecodeStepCore` M=1..16 and `GdnWyPrepV6Core(GateF32=true)` M>=64):
//   apd = float(a) + float(dt_bias)
//   e   = metal::precise::exp(apd)
//   sp  = (as_type<uint>(e) == 0x7F800000u) ? apd : log1p_exact(e)
//   g   = -(metal::precise::exp(a_log) * sp)
// Helpers live inside the struct so existing HINT8/HINT4L shaders emit 0-byte AIR diff.
struct GdnAbF32GateInputLoader {
    static QS_DEVICE QS_FORCEINLINE float log1p_exact(float x) {
#if defined(__METAL_VERSION__)
        const float xp1 = 1.0f + x;
        if (xp1 == metal::numeric_limits<float>::max()) {
            return metal::numeric_limits<float>::max();
        }
        if (xp1 == 1.0f) {
            return x;
        }
        return x * metal::precise::divide(metal::log(xp1), xp1 - 1.0f);
#else
        return x;
#endif
    }

    static QS_DEVICE QS_FORCEINLINE float softplus_f32_exact(float apd) {
#if defined(__METAL_VERSION__)
        const float e = metal::precise::exp(apd);
        return (as_type<uint>(e) == 0x7F800000u) ? apd : log1p_exact(e);
#else
        return apd;
#endif
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 a_idx = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const float a_val = q4_gdn_bf16_to_f32(ctx.qs__op_a_in[a_idx]);
        const float dt_val = q4_gdn_bf16_to_f32(ctx.qs__op_dt_bias[ctx.col_idx]);
        const float alog = ctx.qs__op_a_log[ctx.col_idx];
#if defined(__METAL_VERSION__)
        const float apd = a_val + dt_val;
        const float sp = softplus_f32_exact(apd);
        return -(metal::precise::exp(alog) * sp);
#else
        return -alog * (a_val + dt_val);
#endif
    }
};

struct GdnStockGLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_g_in[ctx.row_idx];
    }
};

struct GdnStockYStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return q4_gdn_f32_to_bf16(v);
    }
};

struct GdnStockStateF32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

#if defined(__METAL_VERSION__)
static QS_DEVICE QS_FORCEINLINE float4 q4_gdn_load_st4(const device qs_bf16* ptr, qs_u64 off) {
    return float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(ptr + off));
}
static QS_DEVICE QS_FORCEINLINE float4 q4_gdn_load_st4(const device float* ptr, qs_u64 off) {
    return *reinterpret_cast<const device float4*>(ptr + off);
}
static QS_DEVICE QS_FORCEINLINE void q4_gdn_store_st4(device qs_bf16* ptr, qs_u64 off, float4 v) {
    *reinterpret_cast<device metal::vec<bfloat, 4>*>(ptr + off) = metal::vec<bfloat, 4>(v);
}
static QS_DEVICE QS_FORCEINLINE void q4_gdn_store_st4(device float* ptr, qs_u64 off, float4 v) {
    *reinterpret_cast<device float4*>(ptr + off) = v;
}
#endif

struct GdnDecayBetaStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float g_val, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 b_idx = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.group_idx + (qs_u64)ctx.col_idx;
        const qs_u64 out_idx = (qs_u64)ctx.row_idx * (qs_u64)ctx.head_idx + (qs_u64)ctx.col_idx;
        const float beta = q4_gdn_mlx_sigmoid_bf16_f32(ctx.qs__op_b_in[b_idx]);
        ctx.qs__op_g_out[out_idx] = g_val;
        ctx.qs__op_beta_out[out_idx] = beta;
        return g_val;
    }
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__)
static QS_DEVICE QS_FORCEINLINE float4 q4_gdn_load_w4(const device qs_bf16* conv_w, qs_u32 ch, qs_u32 conv_k) {
    const qs_u64 base = (qs_u64)ch * (qs_u64)conv_k;
    return float4(
        (conv_k > 0u) ? qs_hooks::q4_gdn_bf16_to_f32(conv_w[base + 0u]) : 0.0f,
        (conv_k > 1u) ? qs_hooks::q4_gdn_bf16_to_f32(conv_w[base + 1u]) : 0.0f,
        (conv_k > 2u) ? qs_hooks::q4_gdn_bf16_to_f32(conv_w[base + 2u]) : 0.0f,
        (conv_k > 3u) ? qs_hooks::q4_gdn_bf16_to_f32(conv_w[base + 3u]) : 0.0f
    );
}

static QS_DEVICE QS_FORCEINLINE float3 q4_gdn_load_st3(const device qs_bf16* conv_st, qs_u32 ch, qs_u32 qkv_dim, qs_u32 conv_k) {
    return float3(
        (conv_k > 1u) ? qs_hooks::q4_gdn_bf16_to_f32(conv_st[0u * (qs_u64)qkv_dim + (qs_u64)ch]) : 0.0f,
        (conv_k > 2u) ? qs_hooks::q4_gdn_bf16_to_f32(conv_st[1u * (qs_u64)qkv_dim + (qs_u64)ch]) : 0.0f,
        (conv_k > 3u) ? qs_hooks::q4_gdn_bf16_to_f32(conv_st[2u * (qs_u64)qkv_dim + (qs_u64)ch]) : 0.0f
    );
}

static QS_DEVICE QS_FORCEINLINE void q4_gdn_store_st3(device qs_bf16* conv_st, qs_u32 ch, qs_u32 qkv_dim, qs_u32 conv_k, float3 st) {
    if (conv_k > 1u) conv_st[0u * (qs_u64)qkv_dim + (qs_u64)ch] = qs_hooks::q4_gdn_f32_to_bf16(st.x);
    if (conv_k > 2u) conv_st[1u * (qs_u64)qkv_dim + (qs_u64)ch] = qs_hooks::q4_gdn_f32_to_bf16(st.y);
    if (conv_k > 3u) conv_st[2u * (qs_u64)qkv_dim + (qs_u64)ch] = qs_hooks::q4_gdn_f32_to_bf16(st.z);
}

static QS_DEVICE QS_FORCEINLINE float q4_gdn_conv_silu_step(float x_cur, float4 w, thread float3& st, qs_u32 conv_k) {
    float acc = 0.0f;
    if (conv_k == 1u) {
        acc = x_cur * w.x;
    } else if (conv_k == 2u) {
        acc += st.x * w.x;
        acc += x_cur * w.y;
        st.x = x_cur;
    } else if (conv_k == 3u) {
        acc += st.x * w.x;
        acc += st.y * w.y;
        acc += x_cur * w.z;
        st.x = st.y;
        st.y = x_cur;
    } else {
        acc += st.x * w.x;
        acc += st.y * w.y;
        acc += st.z * w.z;
        acc += x_cur * w.w;
        st.x = st.y;
        st.y = st.z;
        st.z = x_cur;
    }
    const qs_bf16 conv_b = qs_hooks::q4_gdn_f32_to_bf16(acc);
    const float sig_f = qs_hooks::q4_gdn_mlx_sigmoid_bf16_f32(conv_b);
    const qs_bf16 act_b = qs_hooks::q4_gdn_f32_to_bf16(qs_hooks::q4_gdn_bf16_to_f32(conv_b) * sig_f);
    return qs_hooks::q4_gdn_bf16_to_f32(act_b);
}
#endif

/// Fused GDN causal depthwise conv1d + state update + BF16 SiLU + Q/K RMS-norm + Q/K/V split.
/// Grid: `(2 * hk + hv, 1, 1)`.
/// TG: `(32, 1, 1)` when `dk == 128` (4 scalar-SSA channels/lane matching `gdn_core_prework.metal`),
///     else `(alignUp32(dk), 1, 1)`.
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
        const qs_u32 qkv_stride = (p.qs__op_qkv_stride != 0u) ? p.qs__op_qkv_stride : qkv_dim;

        const qs_u32 head_global = qs_tgid3.x;
        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();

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

        const qs_bf16 q_scale_b = qs_hooks::q4_gdn_f32_to_bf16(1.0f / (float)dk);
        const qs_bf16 k_scale_b = qs_hooks::q4_gdn_f32_to_bf16(metal::precise::rsqrt((float)dk));
        const float scale_f = qs_hooks::q4_gdn_bf16_to_f32((kind == 0u) ? q_scale_b : k_scale_b);

        if (dk == 128u) {
            // Exact 32-lane x 4-channel scalar-SSA layout (0 stack allocas, matches `gdn_core_prework.metal`).
            const qs_u32 lane = QS_HW_LANE_ID();
            const qs_u32 ch0 = head_global * 128u + lane * 4u;
            const float4 w0 = q4_gdn_load_w4(b.qs__op_conv_w, ch0 + 0u, conv_k);
            const float4 w1 = q4_gdn_load_w4(b.qs__op_conv_w, ch0 + 1u, conv_k);
            const float4 w2 = q4_gdn_load_w4(b.qs__op_conv_w, ch0 + 2u, conv_k);
            const float4 w3 = q4_gdn_load_w4(b.qs__op_conv_w, ch0 + 3u, conv_k);
            float3 st0 = q4_gdn_load_st3(b.qs__op_conv_state_io, ch0 + 0u, qkv_dim, conv_k);
            float3 st1 = q4_gdn_load_st3(b.qs__op_conv_state_io, ch0 + 1u, qkv_dim, conv_k);
            float3 st2 = q4_gdn_load_st3(b.qs__op_conv_state_io, ch0 + 2u, qkv_dim, conv_k);
            float3 st3 = q4_gdn_load_st3(b.qs__op_conv_state_io, ch0 + 3u, qkv_dim, conv_k);

            for (qs_u32 m = 0u; m < m_rows; ++m) {
                typename Binding::Coord lc{};
                lc.row_idx = m;
                lc.row_len = qkv_stride;

                lc.col_idx = ch0 + 0u;
                const float a0 = q4_gdn_conv_silu_step(Binding::eval_in(b, p, lc), w0, st0, conv_k);
                lc.col_idx = ch0 + 1u;
                const float a1 = q4_gdn_conv_silu_step(Binding::eval_in(b, p, lc), w1, st1, conv_k);
                lc.col_idx = ch0 + 2u;
                const float a2 = q4_gdn_conv_silu_step(Binding::eval_in(b, p, lc), w2, st2, conv_k);
                lc.col_idx = ch0 + 3u;
                const float a3 = q4_gdn_conv_silu_step(Binding::eval_in(b, p, lc), w3, st3, conv_k);

                const qs_u32 out_base = (m * num_heads_out + head_local) * 128u + lane * 4u;
                typename Binding::Coord sc{};
                sc.group_idx = kind;

                if (kind < 2u) {
                    float sumsq = 0.0f;
                    sumsq += a0 * a0;
                    sumsq += a1 * a1;
                    sumsq += a2 * a2;
                    sumsq += a3 * a3;
                    sumsq = simd_sum(sumsq);
                    const float inv = metal::precise::rsqrt(sumsq / 128.0f + eps);

                    sc.row_idx = out_base + 0u;
                    (void)Binding::eval_store(scale_f * qs_hooks::q4_gdn_bf16_to_f32(qs_hooks::q4_gdn_f32_to_bf16(a0 * inv)), b, p, sc);
                    sc.row_idx = out_base + 1u;
                    (void)Binding::eval_store(scale_f * qs_hooks::q4_gdn_bf16_to_f32(qs_hooks::q4_gdn_f32_to_bf16(a1 * inv)), b, p, sc);
                    sc.row_idx = out_base + 2u;
                    (void)Binding::eval_store(scale_f * qs_hooks::q4_gdn_bf16_to_f32(qs_hooks::q4_gdn_f32_to_bf16(a2 * inv)), b, p, sc);
                    sc.row_idx = out_base + 3u;
                    (void)Binding::eval_store(scale_f * qs_hooks::q4_gdn_bf16_to_f32(qs_hooks::q4_gdn_f32_to_bf16(a3 * inv)), b, p, sc);
                } else {
                    sc.row_idx = out_base + 0u;
                    (void)Binding::eval_store(a0, b, p, sc);
                    sc.row_idx = out_base + 1u;
                    (void)Binding::eval_store(a1, b, p, sc);
                    sc.row_idx = out_base + 2u;
                    (void)Binding::eval_store(a2, b, p, sc);
                    sc.row_idx = out_base + 3u;
                    (void)Binding::eval_store(a3, b, p, sc);
                }
            }

            q4_gdn_store_st3(b.qs__op_conv_state_io, ch0 + 0u, qkv_dim, conv_k, st0);
            q4_gdn_store_st3(b.qs__op_conv_state_io, ch0 + 1u, qkv_dim, conv_k, st1);
            q4_gdn_store_st3(b.qs__op_conv_state_io, ch0 + 2u, qkv_dim, conv_k, st2);
            q4_gdn_store_st3(b.qs__op_conv_state_io, ch0 + 3u, qkv_dim, conv_k, st3);
            return;
        }

        // General path for synthetic tests with `dk != 128`.
        const bool active = (tid < dk);
        const qs_u32 ch = head_global * dk + tid;
        const float4 w = active ? q4_gdn_load_w4(b.qs__op_conv_w, ch, conv_k) : float4(0.0f);
        float3 st = active ? q4_gdn_load_st3(b.qs__op_conv_state_io, ch, qkv_dim, conv_k) : float3(0.0f);

        threadgroup float* tg_sq = reinterpret_cast<threadgroup float*>(smem);

        for (qs_u32 m = 0u; m < m_rows; ++m) {
            float val = 0.0f;
            if (active) {
                typename Binding::Coord lc{};
                lc.row_idx = m;
                lc.col_idx = ch;
                lc.row_len = qkv_stride;
                val = q4_gdn_conv_silu_step(Binding::eval_in(b, p, lc), w, st, conv_k);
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
                const float inv = metal::precise::rsqrt(total_sq / (float)dk + eps);
                val = scale_f * qs_hooks::q4_gdn_bf16_to_f32(qs_hooks::q4_gdn_f32_to_bf16(val * inv));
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
            q4_gdn_store_st3(b.qs__op_conv_state_io, ch, qkv_dim, conv_k, st);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// Fused GDN F32 log-decay `g` and BF16-rounded `beta` preparation core (`Binding::eval_in -> Binding::eval_store`).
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
        const qs_u32 a_stride = (p.qs__op_a_stride != 0u) ? p.qs__op_a_stride : hv;
        const qs_u32 b_stride = (p.qs__op_b_stride != 0u) ? p.qs__op_b_stride : hv;
        const qs_u32 b_off = p.qs__op_b_off;
        const qs_u32 total = m_rows * hv;
        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const qs_u32 flat = qs_tgid3.x * 256u + tid;
        if (flat >= total) return;

        const qs_u32 m = flat / hv;
        const qs_u32 h = flat - m * hv;
        typename Binding::Coord lc{};
        lc.row_idx = m;
        lc.col_idx = h;
        lc.row_len = a_stride;
        const float g_val = Binding::eval_in(b, p, lc);

        typename Binding::Coord sc{};
        sc.row_idx = m;
        sc.col_idx = h;
        sc.row_len = b_stride;
        sc.group_idx = b_off;
        sc.head_idx = hv;
        (void)Binding::eval_store(g_val, b, p, sc);
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Exact served-plugin `.stock` linear-decay GDN recurrence core (`13 <= M <= 63`, `DK == 128`, `DV == 128`).
/// Mirrors `kernels/gdn/gated_delta.fmt.metal` statement-for-statement (32-lane `simd_sum` over
/// contiguous 4-channel `s_idx = 4 * lane + i`, scalar SSA `st0..st3` with 0 stack allocas,
/// 0 bytes SMEM, direct BF16/F32 state read/write via swappable store hook).
/// Grid: `(1, 32, hv)`, TG: `(128, 1, 1)` (4 simdgroups = 4 `dv` rows per TG).
struct GdnStockLinearCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        constexpr qs_u32 DK = 128u;
        constexpr qs_u32 DV = 128u;

        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 hk = p.qs__op_hk;
        const qs_u32 hv = p.qs__op_hv;
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 dv_idx = qs_tgid3.y * 4u + QS_HW_WARP_ID();
        const qs_u32 hvi = qs_tgid3.z;
        if (hvi >= hv || dv_idx >= DV) return;
        const qs_u32 hki = hvi / (hv / hk);

        const qs_u64 k_stride = (qs_u64)hk * (qs_u64)DK;
        const qs_u64 v_stride = (qs_u64)hv * (qs_u64)DV;
        const device qs_bf16* q_ptr = b.qs__op_q_in + (qs_u64)hki * (qs_u64)DK + (qs_u64)(lane * 4u);
        const device qs_bf16* k_ptr = b.qs__op_k_in + (qs_u64)hki * (qs_u64)DK + (qs_u64)(lane * 4u);
        const device qs_bf16* v_ptr = b.qs__op_v_in + (qs_u64)hvi * (qs_u64)DV + (qs_u64)dv_idx;
        device qs_bf16* y_ptr = b.qs__op_y_out + (qs_u64)hvi * (qs_u64)DV + (qs_u64)dv_idx;

        const qs_u64 s_off = ((qs_u64)hvi * (qs_u64)DV + (qs_u64)dv_idx) * (qs_u64)DK + (qs_u64)(lane * 4u);
        const float4 st_init = qs_hooks::q4_gdn_load_st4(b.qs__op_state_io, s_off);
        float st0 = st_init.x;
        float st1 = st_init.y;
        float st2 = st_init.z;
        float st3 = st_init.w;

        for (qs_u32 t = 0u; t < m_rows; ++t) {
            const qs_u64 gb_off = (qs_u64)t * (qs_u64)hv + (qs_u64)hvi;
            typename Binding::Coord lc{};
            lc.row_idx = (qs_u32)gb_off;
            const float gc = Binding::eval_in(b, p, lc);
            const float bc = b.qs__op_beta_in[gb_off];
            const float vc = qs_hooks::q4_gdn_bf16_to_f32(*v_ptr);
            const float4 kv = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(k_ptr));

            float kv_mem = 0.0f;
            st0 = st0 * gc;
            kv_mem += st0 * kv.x;
            st1 = st1 * gc;
            kv_mem += st1 * kv.y;
            st2 = st2 * gc;
            kv_mem += st2 * kv.z;
            st3 = st3 * gc;
            kv_mem += st3 * kv.w;
            kv_mem = metal::simd_sum(kv_mem);

            const float delta = (vc - kv_mem) * bc;
            const float4 qv = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(q_ptr));

            float out = 0.0f;
            st0 = st0 + kv.x * delta;
            out += st0 * qv.x;
            st1 = st1 + kv.y * delta;
            out += st1 * qv.y;
            st2 = st2 + kv.z * delta;
            out += st2 * qv.z;
            st3 = st3 + kv.w * delta;
            out += st3 * qv.w;
            out = metal::simd_sum(out);

            if (lane == 0u) {
                typename Binding::Coord sc{};
                *y_ptr = Binding::eval_store(out, b, p, sc);
            }

            q_ptr += k_stride;
            k_ptr += k_stride;
            v_ptr += v_stride;
            y_ptr += v_stride;
        }

        qs_hooks::q4_gdn_store_st4(b.qs__op_state_io, s_off, float4(st0, st1, st2, st3));
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_GDN_PREP_QKH_HPP
