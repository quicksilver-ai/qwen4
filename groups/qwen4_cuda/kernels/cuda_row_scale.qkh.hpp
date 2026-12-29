// SPDX-License-Identifier: Apache-2.0
// Composable CUDA Per-Row Sigmoid Gate Scale KGDAG Core (`CudaRowScaleCore`).
//
// SM120 PDL-aware (`griddepcontrol.launch_dependents` + `griddepcontrol.wait`) row scaling:
//   - `FastSigmoidGateLoader`:   `__fdividef(1.0f, 1.0f + __expf(-gate[row]))`
//   - `InPlaceRowScaleStoreF32`: `out[row * n_embd + col] *= scale`
//
// Grid: `(ceilDiv(n_embd, 128), T, 1)`, Block: `(128, 1, 1)`.

#ifndef QS_QWEN4_CUDA_ROW_SCALE_QKH_HPP
#define QS_QWEN4_CUDA_ROW_SCALE_QKH_HPP

namespace qs_hooks {

struct FastSigmoidGateLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const float g = ctx.qs__op_gate[ctx.row_idx];
#if defined(__CUDA_ARCH__)
        return __fdividef(1.0f, 1.0f + __expf(-g));
#else
        return 1.0f / (1.0f + qs_exp_precise_f32(-g));
#endif
    }
};

struct InPlaceRowScaleStoreF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float scale, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const float y = ctx.qs__op_out[off] * scale;
        ctx.qs__op_out[off] = y;
        return y;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct CudaRowScaleCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
        const qs_u32 t = QS_BLOCK_IDX_Y();
        const qs_u32 i = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        const qs_u32 n = p.qs__op_n_embd;
        if (i >= n) return;

        typename Binding::Coord coord{};
        coord.row_idx = t;
        coord.col_idx = i;
        coord.row_len = n;
        const float gt = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(gt, b, p, coord);
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_CUDA_ROW_SCALE_QKH_HPP
