// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Load-Time BF16 -> Affine Q4-G64 Quantizer (`QuantBf16ToQ4G64Core`).
//
// Quantizes contiguous BF16 `[rows, K]` (`K >= 64`, `K % 64 == 0`) to MLX-exact affine Q4-G64
// matching `turbonax.nax_bf16.q4_row_inv` (`w = ws * float(q) + wb`, 8 unsigned 4-bit nibbles
// packed LSB-first per `uint32_t`):
//   - `x_in   [rows, K]`    bf16 (flattened `[rows * K]`)
//   - `w_q    [rows, K/8]`  uint32
//   - `scales [rows, K/64]` bfloat16
//   - `biases [rows, K/64]` bfloat16
//
// Layout: 1 simdgroup (32 lanes) per 64-element group, 4 SGs/TG.
// Zero SMEM, zero barriers, zero private stack allocas.
// Grid: `(ceilDiv(total_groups, 4), 1, 1)`, TG: `(128, 1, 1)`.

#ifndef QS_QWEN4_MODEL_QUANT_BF16_TO_Q4_G64_QKH_HPP
#define QS_QWEN4_MODEL_QUANT_BF16_TO_Q4_G64_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct QuantBf16ToQ4G64Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadPair(
        QS_CONST_REF(Bindings) b,
        size_t elem_off,
        thread float& v0,
        thread float& v1
    ) {
        const device bfloat* xp = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) + elem_off;
        v0 = float(xp[0]);
        v1 = float(xp[1]);
    }
#endif
};

struct QuantBf16ToQ4G64Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_w_q[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeWord(
        QS_CONST_REF(Bindings) b,
        size_t word_idx,
        uint word
    ) {
        reinterpret_cast<device uint*>(b.qs__op_w_q)[word_idx] = word;
    }
#endif
};

struct QuantBf16ToQ4G64SbStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        (void)v;
        qs_bf16 z{};
        ctx.qs__op_scales[ctx.col_idx] = z;
        ctx.qs__op_biases[ctx.col_idx] = z;
        return z;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeScaleBias(
        QS_CONST_REF(Bindings) b,
        size_t group_idx,
        bfloat s_bf,
        bfloat b_bf
    ) {
        reinterpret_cast<device bfloat*>(b.qs__op_scales)[group_idx] = s_bf;
        reinterpret_cast<device bfloat*>(b.qs__op_biases)[group_idx] = b_bf;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Composable BF16 -> MLX-exact affine Q4-G64 quantizer (`Binding::in_t` -> `Binding::store_t`).
/// Grid: `(ceilDiv(total_groups, 4), 1, 1)`, TG: `(128, 1, 1)`.
struct QuantBf16ToQ4G64Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t::node_t WordStore;
        typedef typename Binding::store_t::epilogue_t SbStore;

        const uint lane = QS_HW_LANE_ID();
        const uint sgi = QS_HW_WARP_ID();
        const size_t g = size_t(QS_BLOCK_IDX_X()) * 4u + size_t(sgi);
        if (g >= size_t(p.qs__op_total_groups)) return;

        float v0 = 0.0f;
        float v1 = 0.0f;
        Loader::loadPair(b, g * 64u + size_t(lane * 2u), v0, v1);

        const float vmin = metal::simd_min(metal::min(v0, v1));
        const float vmax = metal::simd_max(metal::max(v0, v1));

        const bfloat b_bf = bfloat(vmin);
        const bfloat s_bf = bfloat((vmax - vmin) / 15.0f);
        const float bias = float(b_bf);
        const float scale = float(s_bf);
        const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        const uint q0 = uint(metal::clamp(metal::rint((v0 - bias) * inv_s), 0.0f, 15.0f));
        const uint q1 = uint(metal::clamp(metal::rint((v1 - bias) * inv_s), 0.0f, 15.0f));
        const uint byte_v = q0 | (q1 << 4u);

        const uint b1 = metal::simd_shuffle_down(byte_v, ushort(1));
        const uint b2 = metal::simd_shuffle_down(byte_v, ushort(2));
        const uint b3 = metal::simd_shuffle_down(byte_v, ushort(3));

        if ((lane & 3u) == 0u) {
            const uint word = byte_v | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            WordStore::storeWord(b, g * 8u + size_t(lane >> 2u), word);
        }
        if (lane == 0u) {
            SbStore::storeScaleBias(b, g, s_bf, b_bf);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_QUANT_BF16_TO_Q4_G64_QKH_HPP
