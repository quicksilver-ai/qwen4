// SPDX-License-Identifier: Apache-2.0
// Composable Qwen4 Single-Sync Greedy Speculative-Tree Verifier & Commit Planner
// (`SpecVerifyGreedyCore`, `qwen4_spec_verify_greedy`, qwen4#207 item 2).
//
// Runs on 1 simdgroup (lane 0, grid=(1,1,1), TG=(32,1,1), 0 B SMEM, 0 stack allocas, 0 FP ops)
// right after `encodeArgmaxFiniteF32` inside a single-sync DFlash2 `StepScope`:
//   1. Checks `verify_nonfinite[0]` and bounds-checks every `verify_argmax[0..active_len)` against
//      `[0, vocab_size)`. On any violation sets `aborted_nonfinite = 1`, `out_n_path[0] = 0`,
//      `out_df2_pos[1] = 0`, and identity row indices so downstream commit dispatches mutate ZERO
//      live GPU state before the host fails closed with `error.NonFiniteLogits`.
//   2. Walks the SpecTree (`active_len <= 8`) greedily from root `0`, matching
//      `quickdraft.verifyGreedyWithOptions` (lowest-index child tie-break, EOS stop, remaining
//      output token budget) and `ToolGateState.applyToSpeculativeVerdict` (`think_end` cut) bit-for-bit.
//   3. Emits device-side commit and next-draft metadata (`out_path`, `out_n_path`, `out_conv_rows`,
//      `out_ple_rows`, `out_df2_pos`, `out_df2_draft_ids[0]`, `out_df2_q_pos`, `out_df2_attn_meta`,
//      and host-readable `out_meta[16]`).

#ifndef QS_QWEN4_MODEL_SPEC_VERIFY_GREEDY_QKH_HPP
#define QS_QWEN4_MODEL_SPEC_VERIFY_GREEDY_QKH_HPP

namespace qs_hooks {

struct SpecVerifyGreedyLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_verify_argmax[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 verifyNonfinite(QS_CONST_REF(Bindings) b) {
        return b.qs__op_verify_nonfinite[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_i32 verifyArgmax(QS_CONST_REF(Bindings) b, qs_u32 idx) {
        return b.qs__op_verify_argmax[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 treeToken(QS_CONST_REF(Bindings) b, qs_u32 idx) {
        return (qs_u32)b.qs__op_verify_in_i32[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_i32 treeParent(QS_CONST_REF(Bindings) b, qs_u32 idx) {
        return b.qs__op_verify_in_i32[8u + idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 eosToken(QS_CONST_REF(Bindings) b, qs_u32 idx) {
        return (qs_u32)b.qs__op_verify_in_i32[16u + idx];
    }
#endif
};

struct SpecVerifyGreedyStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_meta[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void writePath(QS_CONST_REF(Bindings) b, qs_u32 idx, qs_i32 val) {
        b.qs__op_out_path[idx] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_i32 readPath(QS_CONST_REF(Bindings) b, qs_u32 idx) {
        return b.qs__op_out_path[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void writeNPath(QS_CONST_REF(Bindings) b, qs_i32 val) {
        b.qs__op_out_n_path[0] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void writeConvRow(QS_CONST_REF(Bindings) b, qs_u32 idx, qs_i32 val) {
        b.qs__op_out_conv_rows[idx] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void writePleRow(QS_CONST_REF(Bindings) b, qs_u32 idx, qs_i32 val) {
        b.qs__op_out_ple_rows[idx] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void writeDf2Pos(QS_CONST_REF(Bindings) b, qs_u32 idx, qs_i32 val) {
        b.qs__op_out_df2_pos[idx] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void writeDf2DraftId0(QS_CONST_REF(Bindings) b, qs_i32 val) {
        b.qs__op_out_df2_draft_ids[0] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void writeDf2QPos(QS_CONST_REF(Bindings) b, qs_i32 val) {
        b.qs__op_out_df2_q_pos[0] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void writeDf2AttnMeta(QS_CONST_REF(Bindings) b, qs_u32 idx, qs_i32 val) {
        b.qs__op_out_df2_attn_meta[idx] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void writeMeta(QS_CONST_REF(Bindings) b, qs_u32 idx, qs_u32 val) {
        b.qs__op_out_meta[idx] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 readMeta(QS_CONST_REF(Bindings) b, qs_u32 idx) {
        return b.qs__op_out_meta[idx];
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct SpecVerifyGreedyCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        if (QS_HW_WARP_ID() != 0u || QS_HW_LANE_ID() != 0u) return;

        const qs_u32 active_len = p.qs__op_active_len;
        const qs_u32 vocab_size = p.qs__op_vocab_size;
        const qs_u32 n_eos = p.qs__op_n_eos;
        const qs_u32 rem_budget = p.qs__op_rem_budget;
        const qs_u32 max_tokens_rem = p.qs__op_max_tokens_rem;
        const qs_u32 think_end_tok = p.qs__op_think_end_tok;
        const qs_u32 base_pos = p.qs__op_base_pos;
        const qs_u32 ple_state_len = p.qs__op_ple_state_len;
        const qs_u32 df2_head = p.qs__op_df2_head;
        const qs_u32 df2_ctx_len = p.qs__op_df2_ctx_len;
        const qs_u32 df2_base_pos = p.qs__op_df2_base_pos;
        const qs_u32 df2_ring_cap = p.qs__op_df2_ring_cap;
        const qs_u32 df2_sw = p.qs__op_df2_sliding_window;
        const qs_u32 df2_q_len = p.qs__op_df2_q_len;
        const qs_u32 df2_attn_want = p.qs__op_df2_attn_want;

        bool bad_nf = (Loader::verifyNonfinite(b) != 0u);
        for (qs_u32 i = 0u; i < active_len; ++i) {
            const qs_i32 tid = Loader::verifyArgmax(b, i);
            if (tid < 0 || (qs_u32)tid >= vocab_size) {
                bad_nf = true;
            }
        }

        if (bad_nf) {
            Store::writeNPath(b, 0);
            for (qs_u32 i = 0u; i < active_len; ++i) {
                Store::writePath(b, i, 0);
            }
            Store::writeConvRow(b, 0u, 0);
            Store::writeConvRow(b, 1u, 1);
            Store::writeConvRow(b, 2u, 2);
            for (qs_u32 dr = 0u; dr < ple_state_len; ++dr) {
                Store::writePleRow(b, dr, (qs_i32)dr);
            }
            Store::writeDf2Pos(b, 0u, (qs_i32)base_pos);
            Store::writeDf2Pos(b, 1u, 0);
            Store::writeDf2DraftId0(b, 0);
            const qs_u32 cur_anchor = df2_base_pos + df2_ctx_len;
            Store::writeDf2QPos(b, (qs_i32)cur_anchor);
            const qs_u32 win_start = (cur_anchor >= (df2_sw - 1u)) ? (cur_anchor - (df2_sw - 1u)) : 0u;
            const qs_u32 skip = (df2_ctx_len > 0u && win_start > df2_base_pos)
                ? metal::min(df2_ctx_len, win_start - df2_base_pos)
                : 0u;
            const qs_u32 eff_len = df2_ctx_len - skip;
            const qs_u32 ctx_start = (eff_len > 0u) ? ((df2_head + skip) % df2_ring_cap) : 0u;
            const qs_u32 total_keys = eff_len + df2_q_len;
            const qs_u32 per_want = (total_keys + df2_attn_want - 1u) / df2_attn_want;
            const qs_u32 kps = metal::max(32u, ((per_want + 15u) / 16u) * 16u);
            Store::writeDf2AttnMeta(b, 0u, (qs_i32)ctx_start);
            Store::writeDf2AttnMeta(b, 1u, (qs_i32)eff_len);
            Store::writeDf2AttnMeta(b, 2u, (qs_i32)df2_ring_cap);
            Store::writeDf2AttnMeta(b, 3u, (qs_i32)kps);
            Store::writeDf2AttnMeta(b, 4u, (qs_i32)df2_sw);
            for (qs_u32 m = 0u; m < 16u; ++m) {
                Store::writeMeta(b, m, 0u);
            }
            Store::writeMeta(b, 7u, 1u);
            return;
        }

        // Exact greedy walk from root 0 (`quickdraft.verifyGreedyWithOptions`).
        Store::writePath(b, 0u, 0);
        qs_u32 k_commit = 1u;
        qs_u32 emitted_len = 0u;
        qs_u32 stopped_on_eos = 0u;
        qs_u32 bonus_token = 0u;
        const qs_u32 max_draft_accepts = (rem_budget > 0u) ? (rem_budget - 1u) : 0u;
        qs_u32 cur = 0u;

        for (qs_u32 step = 0u; step < active_len; ++step) {
            const qs_u32 want = (qs_u32)Loader::verifyArgmax(b, cur);
            bool want_is_eos = false;
            for (qs_u32 ei = 0u; ei < n_eos; ++ei) {
                if (Loader::eosToken(b, ei) == want) {
                    want_is_eos = true;
                    break;
                }
            }
            if (want_is_eos) {
                bonus_token = want;
                Store::writeMeta(b, 8u + emitted_len, want);
                emitted_len += 1u;
                stopped_on_eos = 1u;
                break;
            }
            if (emitted_len >= max_draft_accepts) {
                bonus_token = want;
                Store::writeMeta(b, 8u + emitted_len, want);
                emitted_len += 1u;
                break;
            }

            qs_u32 matched_child = 0u;
            for (qs_u32 ci = cur + 1u; ci < active_len; ++ci) {
                const qs_i32 par = Loader::treeParent(b, ci);
                const qs_u32 tok = Loader::treeToken(b, ci);
                if (par == (qs_i32)cur && tok == want) {
                    matched_child = ci;
                    break;
                }
            }
            if (matched_child != 0u) {
                Store::writeMeta(b, 8u + emitted_len, want);
                emitted_len += 1u;
                Store::writePath(b, k_commit, (qs_i32)matched_child);
                k_commit += 1u;
                cur = matched_child;
            } else {
                bonus_token = want;
                Store::writeMeta(b, 8u + emitted_len, want);
                emitted_len += 1u;
                break;
            }
        }

        // Exact `ToolGateState.applyToSpeculativeVerdict` truncation when waiting for `think_end`.
        qs_u32 hit_think_end = 0u;
        if (think_end_tok != 0xFFFFFFFFu) {
            const qs_u32 pre_emit_cnt = (stopped_on_eos != 0u)
                ? ((emitted_len > 0u) ? (emitted_len - 1u) : 0u)
                : metal::min(emitted_len, max_tokens_rem);
            const qs_u32 limit = metal::min(pre_emit_cnt, emitted_len);
            for (qs_u32 k = 0u; k < limit; ++k) {
                if (Store::readMeta(b, 8u + k) == think_end_tok) {
                    const qs_u32 keep = k + 1u;
                    hit_think_end = 1u;
                    if (keep < emitted_len) {
                        k_commit = keep;
                        bonus_token = Store::readMeta(b, 8u + k);
                        stopped_on_eos = 0u;
                        emitted_len = keep;
                        cur = (qs_u32)Store::readPath(b, keep - 1u);
                        hit_think_end = 2u;
                    }
                    break;
                }
            }
        }

        // Pad unused `out_path[k_commit..active_len)` with valid `out_path[k_commit - 1]` so
        // fixed-row tap gathers (`grid.y = active_len`) never read out-of-bounds indices.
        const qs_i32 pad_node = Store::readPath(b, k_commit - 1u);
        for (qs_u32 pi = k_commit; pi < active_len; ++pi) {
            Store::writePath(b, pi, pad_node);
        }
        Store::writeNPath(b, (qs_i32)k_commit);

        // GDN causal conv1d replay row indices (`3` rows).
        for (qs_u32 ci = 0u; ci < 3u; ++ci) {
            const qs_u32 idx = k_commit + ci;
            Store::writeConvRow(
                b,
                ci,
                (idx < 3u) ? (qs_i32)idx : (qs_i32)(3u + (qs_u32)Store::readPath(b, idx - 3u))
            );
        }

        // PLE rolling conv state gather row indices (`ple_state_len` rows).
        if (ple_state_len > 0u) {
            if (k_commit < ple_state_len) {
                const qs_u32 keep_old = ple_state_len - k_commit;
                for (qs_u32 dr = 0u; dr < keep_old; ++dr) {
                    Store::writePleRow(b, dr, (qs_i32)(k_commit + dr));
                }
                for (qs_u32 pi = 0u; pi < k_commit; ++pi) {
                    Store::writePleRow(b, keep_old + pi, (qs_i32)(ple_state_len + (qs_u32)Store::readPath(b, pi)));
                }
            } else {
                const qs_u32 start = k_commit - ple_state_len;
                for (qs_u32 dr = 0u; dr < ple_state_len; ++dr) {
                    Store::writePleRow(b, dr, (qs_i32)(ple_state_len + (qs_u32)Store::readPath(b, start + dr)));
                }
            }
        }

        // DFlash2 context ring append `pos_arr`, next-round anchor token, `q_pos`, and `attn_meta`.
        Store::writeDf2Pos(b, 0u, (qs_i32)base_pos);
        Store::writeDf2Pos(b, 1u, (qs_i32)k_commit);
        Store::writeDf2DraftId0(b, (qs_i32)bonus_token);

        const qs_u32 keep_in = metal::min(k_commit, df2_sw);
        const qs_u32 drop_in = k_commit - keep_in;
        const qs_u32 total_after = df2_ctx_len + keep_in;
        const qs_u32 evict_old = (total_after > df2_sw) ? (total_after - df2_sw) : 0u;
        const qs_u32 next_head = (df2_head + evict_old) % df2_ring_cap;
        const qs_u32 next_ctx_len = metal::min(total_after, df2_sw);
        const qs_u32 next_base_pos = df2_base_pos + evict_old + drop_in;
        const qs_u32 next_anchor = next_base_pos + next_ctx_len;
        Store::writeDf2QPos(b, (qs_i32)next_anchor);

        const qs_u32 win_start = (next_anchor >= (df2_sw - 1u)) ? (next_anchor - (df2_sw - 1u)) : 0u;
        const qs_u32 skip = (next_ctx_len > 0u && win_start > next_base_pos)
            ? metal::min(next_ctx_len, win_start - next_base_pos)
            : 0u;
        const qs_u32 eff_len = next_ctx_len - skip;
        const qs_u32 ctx_start = (eff_len > 0u) ? ((next_head + skip) % df2_ring_cap) : 0u;
        const qs_u32 total_keys = eff_len + df2_q_len;
        const qs_u32 per_want = (total_keys + df2_attn_want - 1u) / df2_attn_want;
        const qs_u32 kps = metal::max(32u, ((per_want + 15u) / 16u) * 16u);

        Store::writeDf2AttnMeta(b, 0u, (qs_i32)ctx_start);
        Store::writeDf2AttnMeta(b, 1u, (qs_i32)eff_len);
        Store::writeDf2AttnMeta(b, 2u, (qs_i32)df2_ring_cap);
        Store::writeDf2AttnMeta(b, 3u, (qs_i32)kps);
        Store::writeDf2AttnMeta(b, 4u, (qs_i32)df2_sw);

        Store::writeMeta(b, 0u, k_commit - 1u);
        Store::writeMeta(b, 1u, k_commit);
        Store::writeMeta(b, 2u, bonus_token);
        Store::writeMeta(b, 3u, stopped_on_eos);
        Store::writeMeta(b, 4u, hit_think_end);
        Store::writeMeta(b, 5u, emitted_len);
        Store::writeMeta(b, 6u, cur);
        Store::writeMeta(b, 7u, 0u);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_SPEC_VERIFY_GREEDY_QKH_HPP
