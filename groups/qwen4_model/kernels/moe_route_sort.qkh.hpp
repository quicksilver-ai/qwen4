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

/// Deterministic O(P) parallel MoE routing CSR sort (`Binding::eval_in -> Binding::eval_store`).
/// Grid: `(1, 1, 1)`, TG: `(512, 1, 1)` (16 simdgroups for `E <= 256`, 8 simdgroups for `256 < E <= 512`).
/// Preserves strictly ascending `(idx = tok * topk + k)` order per expert with zero scatter atomics.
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
        const qs_u32 sg = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 tid = sg * 32u + lane;
        const device qs_u32* inds = b.qs__op_r_inds;

        // Small-count fast path (`total <= 128`, e.g. decode M=1..16): 1 simdgroup (TG=32),
        // zero only `num_e` entries (256 u32s instead of 4,096 atomic u32s), zero atomics,
        // parallel 32-lane SIMD prefix scan, and zero threadgroup_barrier.
        if (total <= 128u) {
            if (sg != 0u) return;
            threadgroup qs_u32* tg_offs = reinterpret_cast<threadgroup qs_u32*>(smem);
            for (qs_u32 e = lane; e < num_e; e += 32u) {
                tg_offs[e] = 0u;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            // Pass 1: exact per-expert counts with zero atomics (coalesce duplicate lanes in-wave).
            for (qs_u32 base = 0u; base < total; base += 32u) {
                const qs_u32 idx = base + lane;
                const qs_u32 my_ex = (idx < total) ? inds[idx] : 0xFFFFFFFFu;
                const bool valid = (my_ex < num_e);
                qs_u32 rank = 0u;
                qs_u32 tot = 0u;
                for (qs_u32 k = 0u; k < 32u; ++k) {
                    const qs_u32 other = metal::simd_shuffle(my_ex, (ushort)k);
                    if (valid && other == my_ex) {
                        tot += 1u;
                        if (k < lane) rank += 1u;
                    }
                }
                if (valid && rank == 0u) {
                    tg_offs[my_ex] += tot;
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            // Pass 2: 32-lane parallel SIMD exclusive/inclusive prefix scan -> expert_offsets.
            if (lane == 0u) b.qs__op_expert_offsets[0u] = 0u;
            qs_u32 running = 0u;
            for (qs_u32 base = 0u; base < num_e; base += 32u) {
                const qs_u32 e = base + lane;
                const qs_u32 c = (e < num_e) ? tg_offs[e] : 0u;
                const qs_u32 excl = metal::simd_prefix_exclusive_sum(c);
                const qs_u32 incl = excl + c;
                if (e < num_e) {
                    tg_offs[e] = running + excl;
                    b.qs__op_expert_offsets[e + 1u] = running + incl;
                }
                running += metal::simd_sum(c);
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            // Pass 3: deterministic strictly-ascending scatter (zero atomics).
            for (qs_u32 base = 0u; base < total; base += 32u) {
                const qs_u32 idx = base + lane;
                const qs_u32 my_ex = (idx < total) ? inds[idx] : 0xFFFFFFFFu;
                const bool valid = (my_ex < num_e);
                qs_u32 rank = 0u;
                qs_u32 tot = 0u;
                for (qs_u32 k = 0u; k < 32u; ++k) {
                    const qs_u32 other = metal::simd_shuffle(my_ex, (ushort)k);
                    if (valid && other == my_ex) {
                        tot += 1u;
                        if (k < lane) rank += 1u;
                    }
                }
                const qs_u32 base_pos = valid ? tg_offs[my_ex] : 0u;
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (valid && rank == 0u) {
                    tg_offs[my_ex] = base_pos + tot;
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

                if (valid) {
                    typename Binding::Coord load_coord{};
                    load_coord.col_idx = idx;
                    const float sc = Binding::eval_in(b, p, load_coord);
                    typename Binding::Coord store_coord{};
                    store_coord.row_idx = base_pos + rank;
                    store_coord.col_idx = idx / topk;
                    (void)Binding::eval_store(sc, b, p, store_coord);
                }
            }
            return;
        }

        // 16 KiB per-simdgroup histogram/offset table (16x256 when E<=256, 8x512 when E<=512)
        // + 2,052 B expert prefix table = 18,448 B total TG SRAM.
        const qs_u32 active_sgs = (num_e <= 256u) ? 16u : 8u;
        const qs_u32 e_stride = (num_e <= 256u) ? 256u : 512u;

        threadgroup atomic_uint* sg_cnt = reinterpret_cast<threadgroup atomic_uint*>(smem);
        threadgroup qs_u32* sg_off = reinterpret_cast<threadgroup qs_u32*>(smem);
        threadgroup qs_u32* tg_offs = reinterpret_cast<threadgroup qs_u32*>(smem + 16384u);

        for (qs_u32 i = tid; i < 4096u; i += 512u) {
            atomic_store_explicit(&sg_cnt[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Align per-simdgroup partition to 32 elements for coalesced loads & fast small-M decode.
        const qs_u32 per_sg = (((total + active_sgs - 1u) / active_sgs) + 31u) & ~31u;
        const qs_u32 s_lo = sg * per_sg;
        const qs_u32 s_hi = (sg < active_sgs && s_lo < total) ? metal::min(total, s_lo + per_sg) : s_lo;

        // Pass 1: per-simdgroup histogram across disjoint contiguous [s_lo, s_hi) ranges.
        if (sg < active_sgs) {
            const qs_u32 sg_base = sg * e_stride;
            for (qs_u32 idx = s_lo + lane; idx < s_hi; idx += 32u) {
                const qs_u32 e = inds[idx];
                if (e < num_e) {
                    atomic_fetch_add_explicit(&sg_cnt[sg_base + e], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: expert totals -> prefix scan -> per-simdgroup deterministic start offsets.
        if (tid < num_e) {
            qs_u32 sum_e = 0u;
            for (qs_u32 s = 0u; s < active_sgs; ++s) {
                sum_e += atomic_load_explicit(&sg_cnt[s * e_stride + tid], memory_order_relaxed);
            }
            tg_offs[tid] = sum_e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            qs_u32 acc = 0u;
            b.qs__op_expert_offsets[0u] = 0u;
            for (qs_u32 e = 0u; e < num_e; ++e) {
                const qs_u32 c = tg_offs[e];
                tg_offs[e] = acc;
                acc += c;
                b.qs__op_expert_offsets[e + 1u] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < num_e) {
            qs_u32 cur = tg_offs[tid];
            for (qs_u32 s = 0u; s < active_sgs; ++s) {
                const qs_u32 c = atomic_load_explicit(&sg_cnt[s * e_stride + tid], memory_order_relaxed);
                sg_off[s * e_stride + tid] = cur;
                cur += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: deterministic strictly-ascending parallel scatter (zero atomics).
        if (sg < active_sgs) {
            const qs_u32 sg_base = sg * e_stride;
            for (qs_u32 base = s_lo; base < s_hi; base += 32u) {
                const qs_u32 idx = base + lane;
                const qs_u32 my_ex = (idx < s_hi) ? inds[idx] : 0xFFFFFFFFu;
                const bool valid = (my_ex < num_e);

                qs_u32 rank = 0u;
                qs_u32 tot = 0u;
                for (qs_u32 k = 0u; k < 32u; ++k) {
                    const qs_u32 other = metal::simd_shuffle(my_ex, (ushort)k);
                    if (valid && other == my_ex) {
                        tot += 1u;
                        if (k < lane) rank += 1u;
                    }
                }

                const qs_u32 base_pos = valid ? sg_off[sg_base + my_ex] : 0u;
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (valid && rank == 0u) {
                    sg_off[sg_base + my_ex] = base_pos + tot;
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

                if (valid) {
                    typename Binding::Coord load_coord{};
                    load_coord.col_idx = idx;
                    const float sc = Binding::eval_in(b, p, load_coord);
                    typename Binding::Coord store_coord{};
                    store_coord.row_idx = base_pos + rank;
                    store_coord.col_idx = idx / topk;
                    (void)Binding::eval_store(sc, b, p, store_coord);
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
