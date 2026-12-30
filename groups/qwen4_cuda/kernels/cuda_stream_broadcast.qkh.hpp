// SPDX-License-Identifier: Apache-2.0
// Composable CUDA Stream Broadcast / Residual-Add KGDAG Core (`CudaStreamBroadcastCore`).
//
// Composes two live served Qwen4 CUDA graphs from one core via swappable `Binding::in_t` hooks:
//   - `BroadcastCopyInHook`:        `R[t, s, c] = x[t, c]` (`broadcast_streams`)
//   - `AddStreamsBroadcastInHook`:  `R[t, s, c] = h[t, s, c] + e[t, c]` (`add_streams_broadcast`)
// and `Binding::store_t`:
//   - `DirectStreamStoreF32`:       writes `out[t * n_embd * hc + i]`
//
// Grid: `(ceilDiv(n_embd * hc, 256), T, 1)`, Block: `(256, 1, 1)`.

#ifndef QS_QWEN4_CUDA_STREAM_BROADCAST_QKH_HPP
#define QS_QWEN4_CUDA_STREAM_BROADCAST_QKH_HPP

namespace qs_hooks {

struct BroadcastCopyInHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 t = (qs_u64)ctx.row_idx;
        const qs_u64 i = (qs_u64)ctx.col_idx;
        const qs_u64 n = (qs_u64)ctx.row_len;
        return ctx.qs__op_src[t * n + (i % n)];
    }
};

struct AddStreamsBroadcastInHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 t = (qs_u64)ctx.row_idx;
        const qs_u64 i = (qs_u64)ctx.col_idx;
        const qs_u64 n = (qs_u64)ctx.row_len;
        const qs_u64 hc = (qs_u64)ctx.group_idx;
        return ctx.qs__op_h_in[t * n * hc + i] + ctx.qs__op_e_in[t * n + (i % n)];
    }
};

struct DirectStreamStoreF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 t = (qs_u64)ctx.row_idx;
        const qs_u64 i = (qs_u64)ctx.col_idx;
        const qs_u64 n = (qs_u64)ctx.row_len;
        const qs_u64 hc = (qs_u64)ctx.group_idx;
        ctx.qs__op_r_out[t * n * hc + i] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct CudaStreamBroadcastCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 t = QS_BLOCK_IDX_Y();
        const qs_u32 i = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        const qs_u32 n = p.qs__op_n_embd;
        const qs_u32 hc = p.qs__op_hc;
        if (i >= n * hc) return;

        typename Binding::Coord coord{};
        coord.row_idx = t;
        coord.col_idx = i;
        coord.row_len = n;
        coord.group_idx = hc;
        const float val = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(val, b, p, coord);
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_CUDA_STREAM_BROADCAST_QKH_HPP
