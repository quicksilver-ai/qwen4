// SPDX-License-Identifier: Apache-2.0
// Composable Qwen4 Joined Q/K/V/IdxQK Single-Pass Vectorized Split Core (`QkviSplitCore`).
//
// Reads a single joined projection output `qkvi [M, 9856] bf16` (`q_proj(8192) | k_proj(512) |
// v_proj(512) | idx_qk(640)`) in 16-byte `uint4` (8 BF16s/thread) coalesced loads and writes all
// 6 downstream tensors in ONE zero-alloca pass:
//   - `q_raw      [M, 16, 256] bf16` (even 256-elem blocks of cols `0..8192`)
//   - `q_gate     [M, 16, 256] bf16` (odd  256-elem blocks of cols `0..8192`)
//   - `k_raw      [M,  2, 256] bf16` (cols `8192..8704`)
//   - `v_raw      [M,  2, 256] bf16` (cols `8704..9216`)
//   - `qsa_qk_raw [M, 640]     bf16` (cols `9216..9856`)
//   - `qsa_k_raw  [M, 128]     bf16` (cols `9728..9856`, last 128 cols of `idx_qk`)
//
// Grid: `(5, M, 1)`, TG: `(256, 1, 1)` -> 1280 threads/row covering all `9856 / 8 = 1232` `uint4`s
// with zero division/modulo and 100% coalesced 16-byte loads & stores.

#ifndef QS_QWEN4_MODEL_QKVI_SPLIT_QKH_HPP
#define QS_QWEN4_MODEL_QKVI_SPLIT_QKH_HPP

namespace qs_hooks {

struct QkviSplitInputLoader {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_v4(
        QS_CONST_REF(Bindings) b,
        qs_u32 row,
        qs_u32 c_v
    ) {
        const device uint4* src = reinterpret_cast<const device uint4*>(b.qs__op_qkvi) + (size_t)row * 1232u;
        return src[c_v];
    }
#endif
};

struct QkviSplitStore {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_v4(
        QS_CONST_REF(Bindings) b,
        qs_u32 row,
        qs_u32 c_v,
        uint4 val
    ) {
        if (c_v < 1024u) {
            const qs_u32 blk = c_v >> 5;
            const qs_u32 in_blk = c_v & 31u;
            const qs_u32 head = blk >> 1;
            const size_t dst_v = ((size_t)row * 16u + (size_t)head) * 32u + (size_t)in_blk;
            device uint4* dst = ((blk & 1u) == 0u)
                ? reinterpret_cast<device uint4*>(b.qs__op_q_raw)
                : reinterpret_cast<device uint4*>(b.qs__op_q_gate);
            dst[dst_v] = val;
            return;
        }
        if (c_v < 1088u) {
            reinterpret_cast<device uint4*>(b.qs__op_k_raw)[(size_t)row * 64u + (size_t)(c_v - 1024u)] = val;
            return;
        }
        if (c_v < 1152u) {
            reinterpret_cast<device uint4*>(b.qs__op_v_raw)[(size_t)row * 64u + (size_t)(c_v - 1088u)] = val;
            return;
        }
        const qs_u32 idx_v = c_v - 1152u;
        reinterpret_cast<device uint4*>(b.qs__op_qsa_qk_raw)[(size_t)row * 80u + (size_t)idx_v] = val;
        if (idx_v >= 64u) {
            reinterpret_cast<device uint4*>(b.qs__op_qsa_k_raw)[(size_t)row * 16u + (size_t)(idx_v - 64u)] = val;
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Single-pass vectorized split of joined `[M, 9856]` Q/K/V/IdxQK output (`Binding::in_t` -> `Binding::store_t`).
/// Grid: `(5, M, 1)`, TG: `(256, 1, 1)`.
struct QkviSplitCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const qs_u32 row = QS_BLOCK_IDX_Y();
        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const qs_u32 c_v = QS_BLOCK_IDX_X() * 256u + tid;
        if (row >= p.qs__op_m_rows || c_v >= 1232u) return;

        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        const uint4 val = Loader::load_v4(b, row, c_v);
        Store::store_v4(b, row, c_v, val);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_QKVI_SPLIT_QKH_HPP
