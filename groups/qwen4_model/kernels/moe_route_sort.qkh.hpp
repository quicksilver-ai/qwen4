// SPDX-License-Identifier: Apache-2.0
// Composable Deterministic MoE Routing CSR Sort Core (`MoeRouteSortCore`).
//
// Converts fused MoE router outputs `(r_inds [M*TOPK] u32, r_scores [M*TOPK] bf16/f32)`
// directly into CSR grouped-GEMM routing buffers:
//   - `expert_offsets [E+1] u32`
//   - `token_indices  [M*TOPK] u32`  (original token row `m = idx / TOPK`)
//   - `sorted_weights [M*TOPK] f32`  (matching sorted route weight)
// inside the active CommandBuffer (zero host drains, zero non-deterministic atomic ordering).
//
// Grid: (1, 1, 1), TG: (256, 1, 1). Supports `num_experts <= 512`.

#ifndef QS_QWEN4_MODEL_MOE_ROUTE_SORT_QKH_HPP
#define QS_QWEN4_MODEL_MOE_ROUTE_SORT_QKH_HPP

namespace qs_hooks {

struct MoeScoreBf16Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_r_scores[ctx.col_idx]);
    }
};

struct MoeScoreF32Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_r_scores[ctx.col_idx];
    }
};

struct MoeRouteCsrU32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(float /*score*/, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 out_pos = ctx.row_idx;
        const qs_u32 tok_row = ctx.col_idx;
        ctx.qs__op_token_indices[out_pos] = tok_row;
        return tok_row;
    }
};

struct MoeRouteCsrStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float score, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_sorted_weights[ctx.row_idx] = score;
        return score;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void write_offset(QS_CONST_REF(Bindings) b, qs_u32 idx, qs_u32 val) {
        b.qs__op_expert_offsets[idx] = val;
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// Deterministic single-TG MoE routing CSR sort (`Binding::eval_in -> Binding::eval_store`).
/// Grid: `(1, 1, 1)`, TG: `(256, 1, 1)`.
struct MoeRouteSortCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        constexpr qs_u32 MAX_E = 512u;
        const qs_u32 m_tokens = p.qs__op_m_tokens;
        const qs_u32 topk = p.qs__op_topk;
        const qs_u32 num_e = p.qs__op_num_experts;
        if (num_e == 0u || num_e > MAX_E || topk == 0u) return;

        const qs_u32 total = m_tokens * topk;
        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();

        threadgroup atomic_uint* tg_counts = reinterpret_cast<threadgroup atomic_uint*>(smem);
        threadgroup qs_u32* tg_offs = reinterpret_cast<threadgroup qs_u32*>(smem + MAX_E * 4u);

        for (qs_u32 e = tid; e < num_e; e += 256u) {
            atomic_store_explicit(&tg_counts[e], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device qs_u32* inds = b.qs__op_r_inds;
        for (qs_u32 idx = tid; idx < total; idx += 256u) {
            const qs_u32 e = inds[idx];
            if (e < num_e) {
                atomic_fetch_add_explicit(&tg_counts[e], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            qs_u32 acc = 0u;
            tg_offs[0] = 0u;
            b.qs__op_expert_offsets[0u] = 0u;
            for (qs_u32 e = 0u; e < num_e; ++e) {
                acc += atomic_load_explicit(&tg_counts[e], memory_order_relaxed);
                tg_offs[e + 1u] = acc;
                b.qs__op_expert_offsets[e + 1u] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Deterministic per-expert scan: disjoint expert ownership -> strictly ascending token order.
        for (qs_u32 e = tid; e < num_e; e += 256u) {
            const qs_u32 start = tg_offs[e];
            const qs_u32 end = tg_offs[e + 1u];
            if (start == end) continue;
            qs_u32 cursor = start;
            for (qs_u32 idx = 0u; idx < total; ++idx) {
                if (inds[idx] == e) {
                    typename Binding::Coord load_coord{};
                    load_coord.col_idx = idx;
                    const float sc = Binding::eval_in(b, p, load_coord);
                    typename Binding::Coord store_coord{};
                    store_coord.row_idx = cursor;
                    store_coord.col_idx = idx / topk;
                    (void)Binding::eval_store(sc, b, p, store_coord);
                    cursor += 1u;
                }
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_MOE_ROUTE_SORT_QKH_HPP
