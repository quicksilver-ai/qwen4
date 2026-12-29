// SPDX-License-Identifier: Apache-2.0
// Composable CUDA MoE Weighted Expert Combine + Shared Residual KGDAG Core (`CudaMoeCombineCore`).
//
// SM120 PDL-aware exact FP32 reduction matching `native_moe.cu::combine` at 0-ULP:
//   - `MoeWeightedPlusSharedLoader`: `sum = parts[0]*w[0] + sum_{e=1..k-1} parts[e]*w[e] + shared`
//   - `MoeDirectStoreF32`:           `out[t * n_embd + col] = sum`
//
// Grid: `(ceilDiv(n_embd, 256), T, 1)`, Block: `(256, 1, 1)`.

#ifndef QS_QWEN4_CUDA_MOE_COMBINE_QKH_HPP
#define QS_QWEN4_CUDA_MOE_COMBINE_QKH_HPP

namespace qs_hooks {

struct MoeWeightedPlusSharedLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 tk = (qs_u64)ctx.row_idx;
        const qs_u64 col = (qs_u64)ctx.col_idx;
        const qs_u64 n = (qs_u64)ctx.row_len;
        const qs_u32 k = ctx.group_idx;
        const qs_u64 p_base = tk * (qs_u64)k * n + col;
        const qs_u64 w_base = tk * (qs_u64)k;
        float sum;
#if defined(__CUDA_ARCH__)
        // Exact 0-ULP match to native_moe.cu (--use_fast_math: FMUL.FTZ + FFMA.FTZ + FADD.FTZ).
        asm("mul.rn.ftz.f32 %0, %1, %2;"
            : "=f"(sum)
            : "f"(ctx.qs__op_parts[p_base]), "f"(ctx.qs__op_weights[w_base]));
        for (qs_u32 e = 1u; e < k; ++e) {
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;"
                : "=f"(sum)
                : "f"(ctx.qs__op_parts[p_base + (qs_u64)e * n]),
                  "f"(ctx.qs__op_weights[w_base + (qs_u64)e]),
                  "f"(sum));
        }
        if (ctx.qs__op_shared != 0) {
            asm("add.rn.ftz.f32 %0, %1, %2;"
                : "=f"(sum)
                : "f"(sum), "f"(ctx.qs__op_shared[tk * n + col]));
        }
#else
        sum = ctx.qs__op_parts[p_base] * ctx.qs__op_weights[w_base];
        for (qs_u32 e = 1u; e < k; ++e) {
            sum += ctx.qs__op_parts[p_base + (qs_u64)e * n] * ctx.qs__op_weights[w_base + (qs_u64)e];
        }
        if (ctx.qs__op_shared != 0) {
            sum += ctx.qs__op_shared[tk * n + col];
        }
#endif
        return sum;
    }
};

struct MoeDirectStoreF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        ctx.qs__op_out[off] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct CudaMoeCombineCore {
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
        const qs_u32 tk = QS_BLOCK_IDX_Y();
        const qs_u32 col = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        const qs_u32 n = p.qs__op_n_embd;
        if (col >= n) return;

        typename Binding::Coord coord{};
        coord.row_idx = tk;
        coord.col_idx = col;
        coord.row_len = n;
        coord.group_idx = p.qs__op_k_used;
        const float sum = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(sum, b, p, coord);
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_CUDA_MOE_COMBINE_QKH_HPP
