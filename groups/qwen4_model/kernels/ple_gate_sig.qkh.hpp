// SPDX-License-Identifier: Apache-2.0
// Composable Qwen4 PLE Signed-Sqrt-Sigmoid Gate Core (`PleGateSigCore`).
//
// Computes element-wise exact BF16 PLE gate activation:
//   g_sc     = bf16(float(gate_sum[i]) * inv_sqrt_h)
//   g_sqrt   = bf16(sqrt(max(|g_sc|, bf16(1e-6f))))
//   g_signed = bf16(g_sqrt * sign(g_sc))
//   g_sig    = bf16(sigmoid(g_signed))
//
// Grid: `(ceilDiv(count, 256), 1, 1)`, TG: `(256, 1, 1)`.

#ifndef QS_QWEN4_MODEL_PLE_GATE_SIG_QKH_HPP
#define QS_QWEN4_MODEL_PLE_GATE_SIG_QKH_HPP

namespace qs_hooks {

struct PleGateSigInputLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_gate_sum[(qs_u64)ctx.col_idx]);
    }
};

struct PleGateSigStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 bv = qs_f32_to_bf16_rne(v);
        ctx.qs__op_g_sig_out[(qs_u64)ctx.col_idx] = bv;
        return bv;
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// Element-wise Qwen4 PLE gate signed-sqrt-sigmoid activation (`Binding::eval_in -> Binding::eval_store`).
/// Grid: `(ceilDiv(count, 256), 1, 1)`, TG: `(256, 1, 1)`.
struct PleGateSigCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const qs_u32 count = p.qs__op_count;
        const float inv_sqrt_h = p.qs__op_inv_sqrt_h;
        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const qs_u32 flat = qs_tgid3.x * 256u + tid;
        if (flat >= count) return;

        typename Binding::Coord coord{};
        coord.col_idx = flat;
        const float gate_sum = Binding::eval_in(b, p, coord);
        const float g_sc = float(bfloat(gate_sum * inv_sqrt_h));
        if (metal::isnan(g_sc)) {
            (void)Binding::eval_store(g_sc, b, p, coord);
            return;
        }
        const float g_abs = metal::fabs(g_sc);
        const float g_floor = float(bfloat(1e-6f));
        const float g_max = metal::fmax(g_abs, g_floor);
        const float g_sqrt = float(bfloat(metal::precise::sqrt(g_max)));
        const float g_sign = (g_sc > 0.0f) ? 1.0f : ((g_sc < 0.0f) ? -1.0f : 0.0f);
        const float g_signed = float(bfloat(g_sqrt * g_sign));
        const float sig = (g_signed >= 0.0f)
            ? (1.0f / (1.0f + metal::precise::exp(-g_signed)))
            : (metal::precise::exp(g_signed) / (1.0f + metal::precise::exp(g_signed)));
        (void)Binding::eval_store(sig, b, p, coord);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_PLE_GATE_SIG_QKH_HPP
