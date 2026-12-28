// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Fused oQ4e MTP Q/K Prep + Decoupled-Position MRoPE + KV Append +
// BF16 Gate Sigmoid (`MtpOq4ePrepQkCore`, 656 B SMEM, 0 private stack allocas).
//
// Exact 0-ULP counterpart of `turbonax_qsa.AttnOq4ePrepQkCore` with separate `rope_pos` and
// `kv_write_pos` so the MTP head (where `rope_pos = pos_base + live_len + d_idx` with
// `pos_base == 1`, while KV writes at `kv_write_pos = live_len + d_idx` on the zero-copy
// dense suffix or `kv_write_pos = d_idx` into `draft_{k,v}` on sparse) runs in ONE dispatch.
//
// Grid: `(HQ + KH = 18, q_len, 1)`, TG: `(64, 1, 1)`, SMEM: 656 B.

#ifndef QS_QWEN4_MODEL_MTP_OQ4E_PREP_QK_QKH_HPP
#define QS_QWEN4_MODEL_MTP_OQ4E_PREP_QK_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct MtpOq4ePrepQkLoader {
    QS_STATIC_CONSTEXPR int kQh = 16;
    QS_STATIC_CONSTEXPR int kKh = 2;
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kRot = 64;
    QS_STATIC_CONSTEXPR bool kUseDevicePos = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_proj[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* qProjPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_q_proj);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* kProjPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_k_proj);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* vProjPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_v_proj);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* qScalePtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_q_scale);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* kScalePtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_k_scale);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* invFreqPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_inv_freq);
    }
#endif
};

struct MtpOq4ePrepQkDynLoader {
    QS_STATIC_CONSTEXPR int kQh = 16;
    QS_STATIC_CONSTEXPR int kKh = 2;
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kRot = 64;
    QS_STATIC_CONSTEXPR bool kUseDevicePos = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_proj[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* qProjPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_q_proj);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* kProjPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_k_proj);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* vProjPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_v_proj);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* qScalePtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_q_scale);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* kScalePtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_k_scale);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* invFreqPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_inv_freq);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* posDevPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_pos_dev);
    }
#endif
};

struct MtpOq4ePrepQkStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return qs_f32_to_bf16(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* queriesPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_queries);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* kvKCachePtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_kv_k_cache);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* kvVCachePtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_kv_v_cache);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* gateSigPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_gate_sig);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct MtpOq4ePrepQkCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE bfloat sigmoid_mlx_bf16(bfloat gv) {
        const bfloat ax = bfloat(metal::fabs(float(gv)));
        const bfloat ex = bfloat(metal::precise::exp(float(ax)));
        const bfloat den = bfloat(1.0f + float(ex));
        const bfloat y = bfloat(1.0f / float(den));
        return (float(gv) < 0.0f) ? y : bfloat(1.0f - float(y));
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int kQh = Loader::kQh;
        constexpr int kKh = Loader::kKh;
        constexpr int kD = Loader::kD;
        constexpr int kRot = Loader::kRot;
        constexpr int SIMD_SIZE = 32;
        constexpr int N_READS = 4;

        const uint simd_lane_id = QS_HW_LANE_ID();
        const uint simd_group_id = QS_HW_WARP_ID();
        const uint lid = simd_group_id * 32u + simd_lane_id;
        const int h = int(QS_BLOCK_IDX_X());
        const int t = int(QS_BLOCK_IDX_Y());
        const int q_len = int(p.qs__op_q_len);
        int rope_pos = int(p.qs__op_rope_pos);
        if constexpr (Loader::kUseDevicePos) {
            rope_pos += Loader::posDevPtr(b)[0];
        }
        const int kv_write_pos = int(p.qs__op_kv_write_pos);
        const int kv_max_seq = int(p.qs__op_kv_max_seq);
        const float eps = as_type<float>(p.qs__op_eps_bits);
        if (h >= kQh + kKh || t >= q_len) return;
        const bool is_q = (h < kQh);

        threadgroup float* local_inv_mean = reinterpret_cast<threadgroup float*>(qs_smem);
        threadgroup float* local_sums = local_inv_mean + 4;
        threadgroup bfloat* normed = reinterpret_cast<threadgroup bfloat*>(local_sums + SIMD_SIZE);

        const device bfloat* q_proj = Loader::qProjPtr(b);
        const device bfloat* k_proj = Loader::kProjPtr(b);
        const device bfloat* v_proj = Loader::vProjPtr(b);
        const device float* q_scale = Loader::qScalePtr(b);
        const device float* k_scale = Loader::kScalePtr(b);
        const device float* inv_freq = Loader::invFreqPtr(b);

        device bfloat* queries = Store::queriesPtr(b);
        device bfloat* kv_k_cache = Store::kvKCachePtr(b);
        device bfloat* kv_v_cache = Store::kvVCachePtr(b);
        device bfloat* gate_sig = Store::gateSigPtr(b);

        const device bfloat* x = is_q
            ? (q_proj + size_t(t) * size_t(kQh * 2 * kD) + size_t(h) * size_t(2 * kD))
            : (k_proj + size_t(t) * size_t(kKh * kD) + size_t(h - kQh) * size_t(kD));
        const device float* w = is_q ? q_scale : k_scale;

        const device bfloat* x_lane = x + lid * N_READS;
        const device float* w_lane = w + lid * N_READS;
        const float tx0 = float(x_lane[0]);
        const float tx1 = float(x_lane[1]);
        const float tx2 = float(x_lane[2]);
        const float tx3 = float(x_lane[3]);
        float acc = 0.0f;
        acc += tx0 * tx0;
        acc += tx1 * tx1;
        acc += tx2 * tx2;
        acc += tx3 * tx3;
        acc = metal::simd_sum(acc);
        if (simd_group_id == 0u) {
            local_sums[simd_lane_id] = 0.0f;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (simd_lane_id == 0u) {
            local_sums[simd_group_id] = acc;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (simd_group_id == 0u) {
            acc = metal::simd_sum(local_sums[simd_lane_id]);
            if (simd_lane_id == 0u) {
                local_inv_mean[0] = metal::precise::rsqrt(acc / float(kD) + eps);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const float inv_mean = local_inv_mean[0];
        normed[lid * N_READS + 0u] = bfloat(w_lane[0] * float(tx0 * inv_mean));
        normed[lid * N_READS + 1u] = bfloat(w_lane[1] * float(tx1 * inv_mean));
        normed[lid * N_READS + 2u] = bfloat(w_lane[2] * float(tx2 * inv_mean));
        normed[lid * N_READS + 3u] = bfloat(w_lane[3] * float(tx3 * inv_mean));
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        constexpr int half_dim = kRot / 2;
        const float pos = float(rope_pos + t);
        device bfloat* x_out = is_q
            ? (queries + (size_t(h) * size_t(q_len) + size_t(t)) * size_t(kD))
            : (kv_k_cache + (size_t(h - kQh) * size_t(kv_max_seq) + size_t(kv_write_pos + t)) * size_t(kD));

        for (int slot = int(lid); slot < half_dim + kD - kRot; slot += 64) {
            if (slot >= half_dim) {
                const int pass_d = kRot + slot - half_dim;
                x_out[pass_d] = normed[pass_d];
                continue;
            }
            const int d = slot;
            const int pair_d = d + half_dim;
            const float angle = pos * inv_freq[d];
            const float c = metal::cos(angle);
            const float s = metal::sin(angle);
            const float xv = float(normed[d]);
            const float xp = float(normed[pair_d]);
            x_out[d] = bfloat(xv * c - xp * s);
            x_out[pair_d] = bfloat(xp * c + xv * s);
        }

        if (is_q) {
            const device bfloat* g_in = q_proj + size_t(t) * size_t(kQh * 2 * kD) +
                size_t(h) * size_t(2 * kD) + size_t(kD) + lid * N_READS;
            device bfloat* g_out = gate_sig + (size_t(t) * size_t(kQh) + size_t(h)) * size_t(kD) + lid * N_READS;
            g_out[0] = sigmoid_mlx_bf16(g_in[0]);
            g_out[1] = sigmoid_mlx_bf16(g_in[1]);
            g_out[2] = sigmoid_mlx_bf16(g_in[2]);
            g_out[3] = sigmoid_mlx_bf16(g_in[3]);
        } else {
            const int kv_h = h - kQh;
            const device bfloat* v_in = v_proj + (size_t(t) * size_t(kKh) + size_t(kv_h)) * size_t(kD) + lid * N_READS;
            device bfloat* v_out = kv_v_cache + (size_t(kv_h) * size_t(kv_max_seq) + size_t(kv_write_pos + t)) * size_t(kD) + lid * N_READS;
            v_out[0] = v_in[0];
            v_out[1] = v_in[1];
            v_out[2] = v_in[2];
            v_out[3] = v_in[3];
        }
#else
        (void)b;
        (void)p;
        (void)qs_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_MTP_OQ4E_PREP_QK_QKH_HPP
