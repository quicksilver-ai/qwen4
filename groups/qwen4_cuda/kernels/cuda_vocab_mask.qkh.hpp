// SPDX-License-Identifier: Apache-2.0
// Composable CUDA Draft-Vocabulary Unmapped Slot Mask KGDAG Core (`CudaVocabMaskCore`).
//
// Exact 0-ULP match to `q5k_head.cu::mask_unmapped_kernel`:
//   - `NegativeMapIdLoader`: `map[i] < 0 ? 1 : 0`
//   - `NegInfMaskStoreF32`:  writes `-INFINITY` (`0xff800000`) when masked
//
// Grid: `(ceilDiv(count, 256), 1, 1)`, Block: `(256, 1, 1)`.

#ifndef QS_QWEN4_CUDA_VOCAB_MASK_QKH_HPP
#define QS_QWEN4_CUDA_VOCAB_MASK_QKH_HPP

namespace qs_hooks {

struct NegativeMapIdLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return (ctx.qs__op_vocab_map[ctx.col_idx] < 0) ? 1 : 0;
    }
};

struct NegInfMaskStoreF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(qs_i32 masked, QS_CONST_REF(CtxT) ctx) {
        if (masked != 0) {
#if defined(__CUDA_ARCH__)
            const float neg_inf = __int_as_float(0xff800000);
#else
            const float neg_inf = qs_bits_to_f32(0xff800000u);
#endif
            ctx.qs__op_logits[ctx.col_idx] = neg_inf;
            return neg_inf;
        }
        return 0.0f;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct CudaVocabMaskCore {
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
        const qs_i32 masked = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(masked, b, p, coord);
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_CUDA_VOCAB_MASK_QKH_HPP
