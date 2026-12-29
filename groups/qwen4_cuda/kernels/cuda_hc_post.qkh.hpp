// SPDX-License-Identifier: Apache-2.0
// Composable CUDA Hyper-Connection Residual Write KGDAG Core (`CudaHcPostCore`).
//
// Exact 0-ULP match to `native_gr_postops.cu::post`:
//   - `GgmlScaleSigmoidInjectLoader`: `scale_zero_bias(sigmoid(scale_zero_bias(inject[c], scale)), 2.0f)`
//   - `HcFmaResidualStoreF32`:        `output[i] = fmaf(block_out[d], weight, residual[i])`
//
// Grid: `(ceilDiv(n_embd * hc, 256), 1, 1)`, Block: `(256, 1, 1)`.

#ifndef QS_QWEN4_CUDA_HC_POST_QKH_HPP
#define QS_QWEN4_CUDA_HC_POST_QKH_HPP

namespace qs_hooks {

struct GgmlScaleSigmoidInjectLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const float inj = ctx.qs__op_inject[ctx.group_idx];
        const float inv_hc = ctx.qs__op_inv_hc;
#if defined(__CUDA_ARCH__)
        // Exact 0-ULP match to native_gr_postops.cu::post (--use_fast_math: FTZ FMA + fast ex2/rcp).
        float scaled, neg_log2e, ex, denom, sig, weight;
        asm("fma.rn.ftz.f32 %0, %1, %2, 0f00000000;" : "=f"(scaled) : "f"(inv_hc), "f"(inj));
        asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(neg_log2e) : "f"(scaled));
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(neg_log2e));
        asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(denom) : "f"(ex));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(denom));
        asm("fma.rn.ftz.f32 %0, %1, 0f40000000, 0f00000000;" : "=f"(weight) : "f"(sig));
        return weight;
#else
        const float scaled = qs_fma(inv_hc, inj, 0.0f);
        const float sig = 1.0f / (1.0f + qs_exp_precise_f32(-scaled));
        return qs_fma(2.0f, sig, 0.0f);
#endif
    }
};

struct HcFmaResidualStoreF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float weight, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 i = ctx.col_idx;
        const qs_u32 d = ctx.row_idx;
        const float bo = ctx.qs__op_block_out[d];
        const float res = ctx.qs__op_residual[i];
#if defined(__CUDA_ARCH__)
        float y;
        asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(bo), "f"(weight), "f"(res));
#else
        const float y = qs_fma(bo, weight, res);
#endif
        ctx.qs__op_out[i] = y;
        return y;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct CudaHcPostCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 i = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        const qs_u32 n = p.qs__op_n_embd;
        const qs_u32 hc = p.qs__op_hc;
        if (i >= n * hc) return;

        const qs_u32 c = i / n;
        const qs_u32 d = i - c * n;
        typename Binding::Coord coord{};
        coord.col_idx = i;
        coord.row_idx = d;
        coord.group_idx = c;
        const float weight = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(weight, b, p, coord);
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_CUDA_HC_POST_QKH_HPP
