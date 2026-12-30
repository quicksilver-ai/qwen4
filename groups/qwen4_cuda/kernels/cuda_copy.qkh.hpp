// SPDX-License-Identifier: Apache-2.0
// Composable CUDA Typed Copy KGDAG Cores (`CudaCopyI32Core`, `CudaCopyF4Core`).
//
// Exact 0-ULP matches to `kernels.cu::copy_i32_kernel` and `kernels.cu::copy_f4_kernel`:
//   - `CudaCopyI32Core` + `DirectI32Loader` + `DirectI32Store` (used 50x/chunk in prefill)
//   - `CudaCopyF4Core`  + `Vec4U32Loader`   + `Vec4U32Store`   (128-bit grid-stride copy in MTP prefill)

#ifndef QS_QWEN4_CUDA_COPY_QKH_HPP
#define QS_QWEN4_CUDA_COPY_QKH_HPP

namespace qs_hooks {

struct DirectI32Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_src[ctx.col_idx];
    }
};

struct DirectI32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_dst[ctx.col_idx] = v;
        return v;
    }
};

struct DirectF32Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_src[(qs_u64)ctx.row_idx * 4u + (qs_u64)ctx.col_idx];
    }
};

struct DirectF32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_dst[(qs_u64)ctx.row_idx * 4u + (qs_u64)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct CudaCopyI32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 i = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        if (i >= p.qs__op_count) return;

        typename Binding::Coord coord{};
        coord.col_idx = i;
        const qs_i32 v = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(v, b, p, coord);
    }
};

struct CudaCopyF4Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 n4 = p.qs__op_n4;
        const qs_u32 stride =
#if defined(__CUDA_ARCH__)
            (qs_u32)gridDim.x * QS_BLOCK_DIM_X();
#else
            QS_BLOCK_DIM_X();
#endif
        for (qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X(); idx < n4; idx += stride) {
            typename Binding::Coord coord{};
            coord.row_idx = idx;
            for (qs_u32 lane = 0u; lane < 4u; ++lane) {
                coord.col_idx = lane;
                const float v = Binding::eval_in(b, p, coord);
                (void)Binding::eval_store(v, b, p, coord);
            }
        }
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_CUDA_COPY_QKH_HPP
