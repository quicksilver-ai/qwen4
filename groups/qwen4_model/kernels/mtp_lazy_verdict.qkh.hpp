// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Greedy Speculative Verdict + Lazy MTP Pre-Draft Metadata Core
// (`MtpLazyVerdictCore`, 0 B SMEM, 0 stack allocas, 0 FP ops, `.precise`).
//
// Evaluates Round N's linear greedy verification verdict on GPU directly from:
//   - `verify_argmax[0..active_len)` (target greedy argmax IDs)
//   - `draft_ids_in[0..active_len)`  (Round N verified sequence `[root, d_0, ..., d_{d_cur-1}]`)
//   - `verify_nonfinite[0]`          (target verify non-finite flag)
//   - `eos_ids[0..n_eos)`            (request EOS stop token IDs)
//
// Emits all device-resident control tables required by Round N's lazy MTP pre-draft chain
// (`d_next` sparse draft steps over immutable history `[0..p0)` + disjoint `lazy_nk[0..active_len+d_next)`):
//   - `out_next_draft_ids[0]` = `bonus_token` (or `0` on abort)
//   - `out_ctrl[0]`           = `bonus_row` in `0..active_len-1` (`0` on abort)
//   - `out_ctrl[64]`          = `abs_pos0 = pos_base + p0 + k_commit` (256 B aligned device RoPE base)
//   - `out_ctrl[128..136)`    = `[accepted, k_commit, bonus_token, eos_hit, aborted, 0, 0, 0]`
//   - `out_ancb[di]`          = `((1u << k_commit) - 1u) | (((1u << (di + 1u)) - 1u) << active_len)`
//   - `out_gids[di*64 + ...]` = per-step `ScoreDecodeExtra` gather indices (stride 64 i32 = 256 B)
//   - `out_vflags[di*64 + .]` = per-step `ScoreDecodeExtra` valid-block flags (stride 64 i32 = 256 B)
//
// Fail-closed safety: on `verify_nonfinite != 0` or any OOB `verify_argmax[i]`, sets `aborted = 1`,
// `k_commit = 0`, `out_vflags = 0`, `out_ancb = 1`, and safe zero indices so downstream lazy draft
// kernels never read OOB memory before host drains and refuses the round.
//
// Grid: `(1, 1, 1)`, TG: `(32, 1, 1)`.

#ifndef QS_QWEN4_MODEL_MTP_LAZY_VERDICT_QKH_HPP
#define QS_QWEN4_MODEL_MTP_LAZY_VERDICT_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct MtpLazyVerdictLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_verify_argmax[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* verifyArgmaxPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_verify_argmax);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* draftIdsInPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_draft_ids_in);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint* verifyNonfinitePtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uint*>(b.qs__op_verify_nonfinite);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint* eosIdsPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uint*>(b.qs__op_eos_ids);
    }
#endif
};

struct MtpLazyVerdictStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int* outNextDraftIdsPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device int*>(b.qs__op_out_next_draft_ids);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int* outCtrlPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device int*>(b.qs__op_out_ctrl);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device uint* outAncbPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device uint*>(b.qs__op_out_ancb);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int* outGidsPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device int*>(b.qs__op_out_gids);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int* outVflagsPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device int*>(b.qs__op_out_vflags);
    }
#endif
};

struct MtpLazyVerdictAncbStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return static_cast<qs_u32>(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device uint* outAncbPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device uint*>(b.qs__op_out_ancb);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct MtpLazyVerdictCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;

        if (QS_BLOCK_IDX_X() != 0u || QS_HW_WARP_ID() != 0u || QS_HW_LANE_ID() != 0u) return;

        const device int* verify_argmax = Loader::verifyArgmaxPtr(b);
        const device int* draft_ids_in = Loader::draftIdsInPtr(b);
        const device uint* verify_nonfinite = Loader::verifyNonfinitePtr(b);
        const device uint* eos_ids = Loader::eosIdsPtr(b);

        device int* out_next_draft_ids = qs_hooks::MtpLazyVerdictStore::outNextDraftIdsPtr(b);
        device int* out_ctrl = qs_hooks::MtpLazyVerdictStore::outCtrlPtr(b);
        device uint* out_ancb = qs_hooks::MtpLazyVerdictAncbStore::outAncbPtr(b);
        device int* out_gids = qs_hooks::MtpLazyVerdictStore::outGidsPtr(b);
        device int* out_vflags = qs_hooks::MtpLazyVerdictStore::outVflagsPtr(b);

        const uint active_len = p.qs__op_active_len;
        const uint d_next = p.qs__op_d_next;
        const uint p0 = p.qs__op_p0;
        const uint pos_base = p.qs__op_pos_base;
        const uint n_htail = p.qs__op_n_htail;
        const uint n_extra_max = p.qs__op_n_extra_max;
        const uint n_eos = p.qs__op_n_eos;
        const uint vocab_size = p.qs__op_vocab_size;

        uint accepted = 0u;
        uint k_commit = 0u;
        uint bonus_row = 0u;
        int bonus_token = 0;
        uint eos_hit = 0u;
        uint aborted = (verify_nonfinite[0] != 0u) ? 1u : 0u;

        if (aborted == 0u) {
            for (uint i = 0u; i < active_len; ++i) {
                const int pred = verify_argmax[i];
                if (pred < 0 || uint(pred) >= vocab_size) {
                    aborted = 1u;
                    break;
                }
                bool is_eos = false;
                for (uint e = 0u; e < n_eos; ++e) {
                    if (eos_ids[e] == uint(pred)) {
                        is_eos = true;
                        break;
                    }
                }
                if (is_eos) {
                    eos_hit = 1u;
                    accepted = i;
                    bonus_row = i;
                    bonus_token = pred;
                    k_commit = i + 1u;
                    break;
                }
                if (i + 1u < active_len) {
                    if (pred != draft_ids_in[i + 1u]) {
                        accepted = i;
                        bonus_row = i;
                        bonus_token = pred;
                        k_commit = i + 1u;
                        break;
                    }
                } else {
                    accepted = active_len - 1u;
                    bonus_row = active_len - 1u;
                    bonus_token = pred;
                    k_commit = active_len;
                }
            }
        }

        if (aborted != 0u) {
            out_next_draft_ids[0] = 0;
            out_ctrl[0] = 0;
            out_ctrl[64] = int(pos_base + p0 + 1u);
            out_ctrl[128] = 0;
            out_ctrl[129] = 0;
            out_ctrl[130] = 0;
            out_ctrl[131] = 0;
            out_ctrl[132] = 1;
            out_ctrl[133] = 0;
            out_ctrl[134] = 0;
            out_ctrl[135] = 0;
            for (uint di = 0u; di < d_next; ++di) {
                out_ancb[di] = 1u;
                for (uint bi = 0u; bi < n_extra_max; ++bi) {
                    out_vflags[di * 64u + bi] = 0;
                    const uint g_off = di * 64u + bi * 4u;
                    out_gids[g_off + 0u] = 0;
                    out_gids[g_off + 1u] = 0;
                    out_gids[g_off + 2u] = 0;
                    out_gids[g_off + 3u] = 0;
                }
            }
            return;
        }

        out_next_draft_ids[0] = bonus_token;
        out_ctrl[0] = int(bonus_row);
        out_ctrl[64] = int(pos_base + p0 + k_commit);
        out_ctrl[128] = int(accepted);
        out_ctrl[129] = int(k_commit);
        out_ctrl[130] = bonus_token;
        out_ctrl[131] = int(eos_hit);
        out_ctrl[132] = 0;
        out_ctrl[133] = 0;
        out_ctrl[134] = 0;
        out_ctrl[135] = 0;

        const uint commit_bits = (1u << k_commit) - 1u;
        const uint ht_plus_kc = n_htail + k_commit;
        for (uint di = 0u; di < d_next; ++di) {
            const uint draft_bits = ((1u << (di + 1u)) - 1u) << active_len;
            out_ancb[di] = commit_bits | draft_bits;
            const uint vis_len = ht_plus_kc + di + 1u;
            for (uint bi = 0u; bi < n_extra_max; ++bi) {
                const uint blk_end = (bi + 1u) * 4u;
                const uint vf_off = di * 64u + bi;
                const uint g_off = di * 64u + bi * 4u;
                if (blk_end <= vis_len) {
                    out_vflags[vf_off] = 1;
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint u = bi * 4u + j;
                        const uint gid = (u < ht_plus_kc) ? u : (n_htail + active_len + (u - ht_plus_kc));
                        out_gids[g_off + j] = int(gid);
                    }
                } else {
                    out_vflags[vf_off] = 0;
                    out_gids[g_off + 0u] = 0;
                    out_gids[g_off + 1u] = 0;
                    out_gids[g_off + 2u] = 0;
                    out_gids[g_off + 3u] = 0;
                }
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_MTP_LAZY_VERDICT_QKH_HPP
