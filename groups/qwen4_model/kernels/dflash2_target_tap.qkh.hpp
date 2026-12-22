// SPDX-License-Identifier: Apache-2.0
// Composable DFlash2 4-Stream Hyper-Connection Target Tap Core (`Dflash2TargetTapCore`).
//
// Collapses the 4 HC residual streams `[m_rows, hc_count, h_dim]` at each tapped trunk layer
// (default layers `[19, 23, 27, 31, 35]`) into the concatenated DFlash2 context feature buffer
// `[m_rows, num_taps * h_dim]` via swappable `Binding::in_t` stream reducers:
//   - `HcTapMeanLoader`: exact mean across all `hc_count` streams
//   - `HcTapSumLoader`:  exact sum across all `hc_count` streams
//   - `HcTapStream0Loader`: direct stream-0 extraction
// and `Binding::store_t`:
//   - `Dflash2TapStoreBf16`: writes slice into `[m_rows, tap_idx * h_dim + c]`
//
// Grid: (ceilDiv(m_rows * h_dim, 256), 1, 1), TG: (256, 1, 1).

#ifndef QS_QWEN4_MODEL_DFLASH2_TARGET_TAP_QKH_HPP
#define QS_QWEN4_MODEL_DFLASH2_TARGET_TAP_QKH_HPP

namespace qs_hooks {

static QS_DEVICE QS_FORCEINLINE float q4_tap_bf16_to_f32(qs_bf16 v) {
#if defined(__METAL_VERSION__)
    return float(as_type<bfloat>(v.bits));
#else
    return qs_bf16_to_f32(v);
#endif
}

struct HcTapMeanLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 m = ctx.row_idx;
        const qs_u32 c = ctx.col_idx;
        const qs_u32 hc = ctx.qs__op_hc_count;
        const qs_u32 H = ctx.qs__op_h_dim;
        const qs_u64 row_base = (qs_u64)m * (qs_u64)hc * (qs_u64)H;
        float acc = 0.0f;
        for (qs_u32 s = 0u; s < hc; ++s) {
            acc += q4_tap_bf16_to_f32(ctx.qs__op_h_streams[row_base + (qs_u64)s * (qs_u64)H + (qs_u64)c]);
        }
        return acc / (float)hc;
    }
};

struct HcTapSumLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 m = ctx.row_idx;
        const qs_u32 c = ctx.col_idx;
        const qs_u32 hc = ctx.qs__op_hc_count;
        const qs_u32 H = ctx.qs__op_h_dim;
        const qs_u64 row_base = (qs_u64)m * (qs_u64)hc * (qs_u64)H;
        float acc = 0.0f;
        for (qs_u32 s = 0u; s < hc; ++s) {
            acc += q4_tap_bf16_to_f32(ctx.qs__op_h_streams[row_base + (qs_u64)s * (qs_u64)H + (qs_u64)c]);
        }
        return acc;
    }
};

struct HcTapStream0Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 m = ctx.row_idx;
        const qs_u32 c = ctx.col_idx;
        const qs_u32 hc = ctx.qs__op_hc_count;
        const qs_u32 H = ctx.qs__op_h_dim;
        const qs_u64 row_base = (qs_u64)m * (qs_u64)hc * (qs_u64)H;
        return q4_tap_bf16_to_f32(ctx.qs__op_h_streams[row_base + (qs_u64)c]);
    }
};

struct Dflash2TapStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 m = ctx.row_idx;
        const qs_u32 c = ctx.col_idx;
        const qs_u32 H = ctx.row_len;
        const qs_u32 num_taps = ctx.qs__op_num_taps;
        const qs_u32 tap_idx = ctx.qs__op_tap_idx;
        const qs_u64 out_off = ((qs_u64)m * (qs_u64)num_taps + (qs_u64)tap_idx) * (qs_u64)H + (qs_u64)c;
#if defined(__METAL_VERSION__)
        qs_bf16 out;
        out.bits = as_type<ushort>(bfloat(v));
        ctx.qs__op_tap_out[out_off] = out;
        return out;
#else
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_tap_out[out_off] = out;
        return out;
#endif
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// Composable DFlash2 4-stream HC target-tap core (`Binding::eval_in -> Binding::eval_store`).
/// Grid: `(ceilDiv(m_rows * h_dim, 256), 1, 1)`, TG: `(256, 1, 1)`.
struct Dflash2TargetTapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 h_dim = p.qs__op_h_dim;
        const qs_u32 total = m_rows * h_dim;
        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const qs_u32 flat = qs_tgid3.x * 256u + tid;
        if (flat >= total) return;

        const qs_u32 m = flat / h_dim;
        const qs_u32 c = flat - m * h_dim;
        typename Binding::Coord coord{};
        coord.row_idx = m;
        coord.col_idx = c;
        coord.row_len = h_dim;
        const float val = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(val, b, p, coord);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_DFLASH2_TARGET_TAP_QKH_HPP
