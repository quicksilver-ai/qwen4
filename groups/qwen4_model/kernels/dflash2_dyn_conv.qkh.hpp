// SPDX-License-Identifier: Apache-2.0
// Composable DFlash2 Grouped Dynamic Convolution Cores (`Dflash2DynConvCore` &
// `Dflash2DynConvRmsNormCore`) for `quicksilver-ai/qwen4`.
//
// Matches Qwen4 0.2.1 `dflash2.zig` `DYN_CONV_V2_SOURCE` and `DYN_CONV_FINISH_RMSNORM_V2_SOURCE`
// bit-for-bit (0-ULP):
//   - `Dflash2DynConvCore`: grouped dynamic causal conv (`KS`, `GS`) with swappable
//     `Binding::in_t` (`Dflash2ZeroAccLoader` for stage 0 vs `Dflash2ResAccLoader` for stage 1)
//     and `Binding::store_t` (`Dflash2Bf16Store`).
//   - `Dflash2DynConvRmsNormCore`: fused stage-1 dynamic conv + residual add + RMSNorm
//     (`res_out` + `norm_out = norm_w[c] * bfloat(float(res_out) * inv_rms)`) with swappable
//     `Binding::in_t` (`Dflash2ResAccLoader`) and `Binding::store_t` (`Dflash2ResRmsNormStore`).

#ifndef QS_QWEN4_MODEL_DFLASH2_DYN_CONV_QKH_HPP
#define QS_QWEN4_MODEL_DFLASH2_DYN_CONV_QKH_HPP

namespace qs_hooks {

/// `Binding::in_t` accumulator initializer for Stage 0 (`acc = 0.0f`).
struct Dflash2ZeroAccLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0.0f;
    }
};

/// `Binding::in_t` accumulator initializer for Stage 1 (`acc = float(res[idx])`).
struct Dflash2ResAccLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        return float(as_type<bfloat>(ctx.qs__op_res[ctx.col_idx].bits));
#else
        return qs_bf16_to_f32(ctx.qs__op_res[ctx.col_idx]);
#endif
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bool row_in_bounds(
        QS_CONST_REF(Bindings) b,
        uint bi,
        uint pos,
        uint B,
        uint LB
    ) {
        (void)b;
        return bi < B && pos < LB;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint map_row(
        QS_CONST_REF(Bindings) b,
        uint bi,
        uint pos,
        uint LB
    ) {
        (void)b;
        return bi * LB + pos;
    }
#endif
};

/// `Binding::in_t` accumulator initializer for packed-ragged multi-request Stage 1 + RMSNorm.
/// Reads `res[idx]` identically to `Dflash2ResAccLoader` and carries `req_table` (`[B, 4]` u32:
/// `{place, row0, rows, pos}`) so `Dflash2DynConvRmsNormCore` maps `(bi, pos) -> t = row0 + pos`.
struct Dflash2ResAccRaggedLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        return float(as_type<bfloat>(ctx.qs__op_res[ctx.col_idx].bits));
#else
        return qs_bf16_to_f32(ctx.qs__op_res[ctx.col_idx]);
#endif
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bool row_in_bounds(
        QS_CONST_REF(Bindings) b,
        uint bi,
        uint pos,
        uint B,
        uint LB
    ) {
        (void)LB;
        return bi < B && pos < b.qs__op_req_table[bi * 4u + 2u];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint map_row(
        QS_CONST_REF(Bindings) b,
        uint bi,
        uint pos,
        uint LB
    ) {
        (void)LB;
        return b.qs__op_req_table[bi * 4u + 1u] + pos;
    }
#endif
};

/// `Binding::store_t` BF16 output store for standalone `Dflash2DynConvCore`.
struct Dflash2Bf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        qs_bf16 out;
        out.bits = as_type<ushort>(bfloat(v));
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
#else
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
#endif
    }
};

/// `Binding::store_t` fused residual + RMSNorm BF16 store matching `DYN_CONV_FINISH_RMSNORM_V2_SOURCE`
/// (`norm_out[off] = norm_w[c] * bfloat(rvf * inv)`).
struct Dflash2ResRmsNormStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        qs_bf16 out;
        out.bits = as_type<ushort>(bfloat(v));
        ctx.qs__op_res_out[ctx.col_idx] = out;
        return out;
#else
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_res_out[ctx.col_idx] = out;
        return out;
#endif
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float store_res(
        QS_CONST_REF(Bindings) b,
        size_t off,
        float acc
    ) {
        device bfloat* res_out = reinterpret_cast<device bfloat*>(b.qs__op_res_out);
        const bfloat rv = bfloat(acc);
        res_out[off] = rv;
        return float(rv);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_normed(
        QS_CONST_REF(Bindings) b,
        size_t off,
        uint col,
        float rvf,
        float inv
    ) {
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        device bfloat* norm_out = reinterpret_cast<device bfloat*>(b.qs__op_norm_out);
        norm_out[off] = norm_w[col] * bfloat(rvf * inv);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Composable DFlash2 Grouped Dynamic Convolution Core (`DYN_CONV_V2_SOURCE`).
/// Grid: `(ceilDiv(lb_dim * h_dim, 256), b_dim, 1)`, TG: `(256, 1, 1)`.
struct Dflash2DynConvCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint B = p.qs__op_b_dim;
        const uint LB = p.qs__op_lb_dim;
        const uint H = p.qs__op_h_dim;
        const uint KS = p.qs__op_ks_dim;
        const uint GS = p.qs__op_gs_dim;
        const uint STAGE = p.qs__op_stage;

        const uint tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const uint j = qs_tgid3.x * 256u + tid;
        const uint bi = qs_tgid3.y;
        if (bi >= B || j >= LB * H) return;

        const uint pos = j / H;
        const uint c = j - pos * H;
        const uint t = bi * LB + pos;
        const uint i = t * H + c;
        const uint G = H / GS;
        const uint g = c / GS;

        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device bfloat* base = reinterpret_cast<const device bfloat*>(b.qs__op_base_w);
        const device bfloat* dyn_flat = reinterpret_cast<const device bfloat*>(b.qs__op_dyn_flat);

        typename Binding::Coord coord{};
        coord.col_idx = i;
        float acc = Binding::eval_in(b, p, coord);
        for (uint tap = 0u; tap < KS; ++tap) {
            const float v = (pos >= tap) ? float(x[size_t(t - tap) * size_t(H) + size_t(c)]) : 0.0f;
            const float bw = float(base[size_t(STAGE * KS + tap) * size_t(H) + size_t(c)]);
            const float dw = float(dyn_flat[(size_t(t * 2u + STAGE) * size_t(KS) + size_t(tap)) * size_t(G) + size_t(g)]);
            acc += bw * v + dw * v;
        }
        (void)Binding::eval_store(acc, b, p, coord);
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Composable Fused Stage-1 Dynamic Conv + Residual + RMSNorm Core (`DYN_CONV_FINISH_RMSNORM_V2_SOURCE`).
/// Grid: `(1, lb_dim, b_dim)`, TG: `(ceilDiv(h_dim, 4), 1, 1)` (max 1024 threads, H <= 4096).
struct Dflash2DynConvRmsNormCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t InLoader;
        typedef typename Binding::store_t Store;
        constexpr uint N_READS = 4u;

        const uint B = p.qs__op_b_dim;
        const uint LB = p.qs__op_lb_dim;
        const uint H = p.qs__op_h_dim;
        const uint KS = p.qs__op_ks_dim;
        const uint GS = p.qs__op_gs_dim;
        const float eps = as_type<float>(p.qs__op_eps_bits);

        const uint pos = qs_tgid3.y;
        const uint bi = qs_tgid3.z;
        if (!InLoader::row_in_bounds(b, bi, pos, B, LB)) return;

        const uint t = InLoader::map_row(b, bi, pos, LB);
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint lid = sg * 32u + lane;
        const uint G = H / GS;

        const size_t row_off = size_t(t) * size_t(H);
        const size_t dyn_stage_base = size_t(t * 2u + 1u) * size_t(KS) * size_t(G);

        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device bfloat* base = reinterpret_cast<const device bfloat*>(b.qs__op_base_w);
        const device bfloat* dyn_flat = reinterpret_cast<const device bfloat*>(b.qs__op_dyn_flat);

        threadgroup float* local_sums = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* local_inv_mean = reinterpret_cast<threadgroup float*>(smem + 128u);

        float4 thread_x = float4(0.0f);
        float sq_acc = 0.0f;
        const uint c0 = lid * N_READS;
        typename Binding::Coord coord{};
        for (uint i = 0u; i < N_READS; ++i) {
            const uint c = c0 + i;
            if (c < H) {
                const uint g = c / GS;
                coord.col_idx = (qs_u32)(row_off + size_t(c));
                float acc = Binding::eval_in(b, p, coord);
                for (uint tap = 0u; tap < KS; ++tap) {
                    const float v = (pos >= tap) ? float(x[size_t(t - tap) * size_t(H) + size_t(c)]) : 0.0f;
                    const float bw = float(base[size_t(KS + tap) * size_t(H) + size_t(c)]);
                    const float dw = float(dyn_flat[dyn_stage_base + size_t(tap) * size_t(G) + size_t(g)]);
                    acc += bw * v + dw * v;
                }
                const float rvf = Store::store_res(b, row_off + size_t(c), acc);
                thread_x[i] = rvf;
                sq_acc += rvf * rvf;
            }
        }

        sq_acc = metal::simd_sum(sq_acc);
        if (sg == 0u) local_sums[lane] = 0.0f;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (lane == 0u) local_sums[sg] = sq_acc;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = metal::simd_sum(local_sums[lane]);
            if (lane == 0u) {
                local_inv_mean[0] = metal::precise::rsqrt(tot / float(H) + eps);
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const float inv = local_inv_mean[0];
        for (uint i = 0u; i < N_READS; ++i) {
            const uint c = c0 + i;
            if (c < H) {
                Store::store_normed(b, row_off + size_t(c), c, thread_x[i], inv);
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

#endif // QS_QWEN4_MODEL_DFLASH2_DYN_CONV_QKH_HPP
