// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Load-Time RoPE Inverse-Frequency Core (`RopeInvFreqF32Core`).
//
// Computes `inv_freq[i] = 1.0f / pow(theta, (2*i) / (2*half_dim))` in IEEE FP32
// (`metal::precise::divide` + `metal::precise::pow`, compiled with `math_mode = "precise"`),
// matching Stock MLX 0.33.0's `1.0 / (base ** (mx.arange(0, dim, 2, float32) / dim))`
// bit-for-bit across every frequency index at model load time.
//
// Grid: `(ceil(half_dim / 32), 1, 1)`, TG: `(32, 1, 1)`. Zero SMEM, zero allocas, zero barriers.

#ifndef QS_QWEN4_ROPE_INV_FREQ_F32_QKH_HPP
#define QS_QWEN4_ROPE_INV_FREQ_F32_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct RopeInvFreqF32Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0.0f;
    }
};

struct RopeInvFreqF32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_f32[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeElem(QS_CONST_REF(Bindings) b, uint idx, float val) {
        device float* o = reinterpret_cast<device float*>(b.qs__op_out_f32);
        o[idx] = val;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct RopeInvFreqF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::store_t Store;

        const uint i = QS_BLOCK_IDX_X() * 32u + QS_HW_LANE_ID();
        if (i < p.qs__op_half_dim) {
            const float theta = as_type<float>(p.qs__op_theta_bits);
            const float exp_v = float(2u * i) / float(2u * p.qs__op_half_dim);
            const float pw = metal::precise::pow(theta, exp_v);
            Store::storeElem(b, i, metal::precise::divide(1.0f, pw));
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_ROPE_INV_FREQ_F32_QKH_HPP
