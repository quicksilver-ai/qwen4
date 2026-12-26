// SPDX-License-Identifier: Apache-2.0
// Composable Qwen4 Branching-Tree PLE Dilated Conv + SiLU + Residual Add KGDAG (`PleTreeConvAddCore`).
//
// Clean 3-stage composable decomposition (`plugins/plugins/qwen4_hint8/src/mtp.zig:5320-5385`):
//   1. `PleTreeConvTapDotLoader` (.in):          `sum_f = sum_{k=0..K-1} float(conv_cat[tap_idx[r*K+k], c]) * float(conv_w[c, k])`
//   2. `PleBf16SiluActHook`      (.in.epilogue): `conv_act = bf16(silu(bf16(sum_f)))` (precise exp, 0-ULP)
//   3. `PleTreeConvResidualStore` (.store):      `out[r, c] = bf16(float(stream_in[r, c]) + float(bf16(float(gv[r, c]) + conv_act)))`
//   Core (`PleTreeConvAddCore`): pure 2D `(r, c)` thread scheduling (`Binding::eval_store(Binding::eval_in(...))`),
//   zero hardcoded math or activation inside the Core.
//
// Grid: `(ceilDiv(ch, 256), W, 1)`, TG: `(256, 1, 1)`. Zero allocas, zero outlined helpers.

#ifndef QS_QWEN4_MODEL_PLE_TREE_CONV_ADD_QKH_HPP
#define QS_QWEN4_MODEL_PLE_TREE_CONV_ADD_QKH_HPP

namespace qs_hooks {

struct PleTreeConvTapDotLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 r = ctx.row_idx;
        const qs_u32 c = ctx.col_idx;
        const qs_u32 ch = ctx.row_len;
        const qs_u32 k_size = ctx.qs__op_k_size;
        const qs_u64 w_base = (qs_u64)c * (qs_u64)k_size;
        const qs_u64 t_base = (qs_u64)r * (qs_u64)k_size;
        float acc = 0.0f;
        for (qs_u32 k = 0u; k < k_size; ++k) {
            const qs_i32 row = ctx.qs__op_tap_idx[t_base + (qs_u64)k];
            const float x_v = qs_bf16_to_f32(ctx.qs__op_conv_cat[(qs_u64)row * (qs_u64)ch + (qs_u64)c]);
            const float w_v = qs_bf16_to_f32(ctx.qs__op_conv_w[w_base + (qs_u64)k]);
            acc += x_v * w_v;
        }
        return acc;
    }
};

struct PleBf16SiluActHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float sum_f, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        const float conv_bf = qs_bf16_to_f32(qs_f32_to_bf16_rne(sum_f));
#if defined(__METAL_VERSION__)
        const float sig = (conv_bf >= 0.0f)
            ? (1.0f / (1.0f + metal::precise::exp(-conv_bf)))
            : (metal::precise::exp(conv_bf) / (1.0f + metal::precise::exp(conv_bf)));
#else
        const float sig = (conv_bf >= 0.0f)
            ? (1.0f / (1.0f + expf(-conv_bf)))
            : (expf(conv_bf) / (1.0f + expf(conv_bf)));
#endif
        return qs_bf16_to_f32(qs_f32_to_bf16_rne(conv_bf * sig));
    }
};

struct PleTreeConvTapDotFmaLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 r = ctx.row_idx;
        const qs_u32 c = ctx.col_idx;
        const qs_u32 ch = ctx.row_len;
        const qs_u32 k_size = ctx.qs__op_k_size;
        const qs_u64 w_base = (qs_u64)c * (qs_u64)k_size;
        const qs_u64 t_base = (qs_u64)r * (qs_u64)k_size;
        float acc = 0.0f;
        for (qs_u32 k = 0u; k < k_size; ++k) {
            const qs_i32 row = ctx.qs__op_tap_idx[t_base + (qs_u64)k];
            const float x_v = qs_bf16_to_f32(ctx.qs__op_conv_cat[(qs_u64)row * (qs_u64)ch + (qs_u64)c]);
            const float w_v = qs_bf16_to_f32(ctx.qs__op_conv_w[w_base + (qs_u64)k]);
#if defined(__METAL_VERSION__)
            acc = metal::fma(x_v, w_v, acc);
#else
            acc += x_v * w_v;
#endif
        }
        return acc;
    }
};

struct PleBf16SiluActParityHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float sum_f, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        const float conv_bf = qs_bf16_to_f32(qs_f32_to_bf16_rne(sum_f));
#if defined(__METAL_VERSION__)
        // Match linear `PleDilatedConvAddCore` (`ple_core.qkh.hpp:375-376`) bit-for-bit:
        // BF16-rounded sigmoid `bfloat(1 / (1 + metal::exp(-conv_bf)))` before `conv_bf * float(sig_bf)`.
        const float sig_bf = float(bfloat(1.0f / (1.0f + metal::exp(-conv_bf))));
#else
        const float sig_bf = qs_bf16_to_f32(qs_f32_to_bf16_rne(1.0f / (1.0f + expf(-conv_bf))));
#endif
        return qs_bf16_to_f32(qs_f32_to_bf16_rne(conv_bf * sig_bf));
    }
};

struct PleTreeConvResidualStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float conv_act, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 flat = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const float gv_v = qs_bf16_to_f32(ctx.qs__op_gv[flat]);
        const float addend = qs_bf16_to_f32(qs_f32_to_bf16_rne(gv_v + conv_act));
        const float st_v = qs_bf16_to_f32(ctx.qs__op_stream_in[flat]);
        const qs_bf16 res = qs_f32_to_bf16_rne(st_v + addend);
        ctx.qs__op_out[flat] = res;
        return res;
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// Pure 2D `(row, col)` element scheduler (`Binding::eval_store(Binding::eval_in(...))`).
/// All tap-dot gathering, BF16 SiLU activation, and residual store live in composable hooks.
/// Grid: `(ceilDiv(ch, 256), W, 1)`, TG: `(256, 1, 1)`.
struct PleTreeConvAddCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const qs_u32 r = qs_tgid3.y;
        const qs_u32 c = qs_tgid3.x * 256u + (QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());
        if (r >= p.qs__op_w_nodes || c >= p.qs__op_ch) return;

        typename Binding::Coord coord{};
        coord.row_idx = r;
        coord.col_idx = c;
        coord.row_len = p.qs__op_ch;
        const float act_val = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(act_val, b, p, coord);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_PLE_TREE_CONV_ADD_QKH_HPP
