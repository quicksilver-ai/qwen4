// SPDX-License-Identifier: Apache-2.0
// Loader hook that runs turbonax's `AttnOq4ePrepQkCore` for an MTP draft that is prepared ahead:
// the base rotation position is known only on the GPU, so row 0 rotates for
// `pos_dev[0] + rope_pos`. Everything else is the turbonax core and its store.
//
// Needs `qsa/qsa_oq4e_attn_decode_core.qkh.hpp` in front.

#ifndef QS_QWEN4_MODEL_MTP_OQ4E_PREP_QK_QKH_HPP
#define QS_QWEN4_MODEL_MTP_OQ4E_PREP_QK_QKH_HPP

namespace qs_hooks {

struct MtpOq4ePrepQkDynLoader {
    QS_STATIC_CONSTEXPR int kQh = AttnOq4ePrepQkLoader::kQh;
    QS_STATIC_CONSTEXPR int kKh = AttnOq4ePrepQkLoader::kKh;
    QS_STATIC_CONSTEXPR int kD = AttnOq4ePrepQkLoader::kD;
    QS_STATIC_CONSTEXPR int kRot = AttnOq4ePrepQkLoader::kRot;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_proj[ctx.col_idx];
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE int rotation_pos(QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p) {
        return int(p.qs__op_rope_pos) + int(b.qs__op_pos_dev[0]);
    }
};

} // namespace qs_hooks

#endif // QS_QWEN4_MODEL_MTP_OQ4E_PREP_QK_QKH_HPP
