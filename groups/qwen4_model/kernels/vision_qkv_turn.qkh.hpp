// SPDX-License-Identifier: Apache-2.0
// Splits the joined Q/K/V of a vision encoder block and turns Q and K by the place of their patch (#504).
// Port of `apply_rotary_pos_emb_vision` of MLX-VLM (`models/qwen3_vl/vision.py`, MIT); see THIRD-PARTY-VISION.txt.
//
//   qkv   [patches, 3, 16, 72] bf16
//   turns [patches, 36, 2]     f32, cosine and sine of each pair; pair `p` of a head is value `p` and value `p + 36`
//   q, k, v [patches, 16, 72]  bf16; V is copied
//
// Computed in f32 and rounded to bf16 once, as the reference does.
// A thread owns 4 pairs of one head in Q, K and V: 144 threads per patch, laid end to end over the threadgroups.

#ifndef QS_QWEN4_MODEL_VISION_QKV_TURN_QKH_HPP
#define QS_QWEN4_MODEL_VISION_QKV_TURN_QKH_HPP

namespace qs_hooks {

// Both take a place in units of 4 values.
struct VisionQkvTurnLoader {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat4 load_v4(QS_CONST_REF(Bindings) b, qs_u32 at) {
        return reinterpret_cast<const device bfloat4*>(b.qs__op_qkv)[at];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4x2 load_turns(QS_CONST_REF(Bindings) b, qs_u32 at) {
        const device float2* turns = reinterpret_cast<const device float2*>(b.qs__op_turns) + at * 4u;
        return float4x2(turns[0], turns[1], turns[2], turns[3]);
    }
#endif
};

struct VisionQkvTurnStore {
#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE bfloat4 round_v4(float4 v) {
        return as_type<bfloat4>(ushort4(
            qs_f32_to_bf16_rne(v.x).bits,
            qs_f32_to_bf16_rne(v.y).bits,
            qs_f32_to_bf16_rne(v.z).bits,
            qs_f32_to_bf16_rne(v.w).bits));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q(QS_CONST_REF(Bindings) b, qs_u32 at, float4 v) {
        reinterpret_cast<device bfloat4*>(b.qs__op_q)[at] = round_v4(v);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_k(QS_CONST_REF(Bindings) b, qs_u32 at, float4 v) {
        reinterpret_cast<device bfloat4*>(b.qs__op_k)[at] = round_v4(v);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_v(QS_CONST_REF(Bindings) b, qs_u32 at, bfloat4 v) {
        reinterpret_cast<device bfloat4*>(b.qs__op_v)[at] = v;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct VisionQkvTurnCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        const qs_u32 index = QS_BLOCK_IDX_X() * 256u + QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const qs_u32 patch = index / 144u;
        if (patch >= p.qs__op_patches) return;
        const qs_u32 in_patch = index - patch * 144u;
        const qs_u32 head = in_patch / 9u;
        const qs_u32 quad = in_patch - head * 9u;

        // In units of 4 values: a head has 18, one of Q, K and V has 288.
        const qs_u32 in_heads = head * 18u + quad;
        const qs_u32 src = patch * 864u + in_heads;
        const qs_u32 dst = patch * 288u + in_heads;

        const float4x2 turns = Loader::load_turns(b, patch * 9u + quad);
        const float4 cs = float4(turns[0].x, turns[1].x, turns[2].x, turns[3].x);
        const float4 sn = float4(turns[0].y, turns[1].y, turns[2].y, turns[3].y);

        const float4 q_low = float4(Loader::load_v4(b, src));
        const float4 q_high = float4(Loader::load_v4(b, src + 9u));
        Store::store_q(b, dst, q_low * cs - q_high * sn);
        Store::store_q(b, dst + 9u, q_high * cs + q_low * sn);

        const float4 k_low = float4(Loader::load_v4(b, src + 288u));
        const float4 k_high = float4(Loader::load_v4(b, src + 297u));
        Store::store_k(b, dst, k_low * cs - k_high * sn);
        Store::store_k(b, dst + 9u, k_high * cs + k_low * sn);

        Store::store_v(b, dst, Loader::load_v4(b, src + 576u));
        Store::store_v(b, dst + 9u, Loader::load_v4(b, src + 585u));
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_VISION_QKV_TURN_QKH_HPP
