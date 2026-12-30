// SPDX-License-Identifier: Apache-2.0
// Composable Qwen4 Speculative-Tree Commit Gather KGDAGs (`RowGather2dCore`, `KvPathGatherAppendCore`).
//
// Replaces ~230 tiny `copyStrided` dispatches during branching speculative-tree commit with two
// bit-exact, zero-float-conversion, zero-alloca composable 2D KGDAGs:
//
// 1. `qwen4_row_gather_bf16` (`RowGather2dCore` + `IndexedRowBf16Loader` + `ContigRowBf16Store`)
//    and `qwen4_row_gather_f32` (`RowGather2dCore` + `IndexedRowF32Loader` + `ContigRowF32Store`):
//    Gathers `n_rows` arbitrary rows from `src [src_rows, width]` indexed by `row_idx [n_rows]` (i32)
//    into contiguous `dst [n_rows, width]` (native BF16 or F32, never re-labeled) in 1 dispatch.
//    Grid: `(ceilDiv(width, 256), n_rows, 1)`, TG: `(256, 1, 1)`.
//
// 2. `qwen4_kv_path_gather_append_bf16` (`KvPathGatherAppendCore` + `KvPathGatherLoader` + `KvCacheAppendStore`):
//    In 1 dispatch per Full-Attention layer, gathers `k_commit` accepted tree nodes indexed by `path [k_commit]` (i32):
//      - `cand_k [1, hkv, active_len, hd]` BF16 -> `kv_k_dst [1, hkv, ctx_win, hd]` at `[base_pos .. base_pos + k_commit)`
//      - `cand_v [1, hkv, active_len, hd]` BF16 -> `kv_v_dst [1, hkv, ctx_win, hd]` at `[base_pos .. base_pos + k_commit)`
//      - `cand_kraw [active_len, qsa_hd]`  BF16 -> `kraw_dst [k_commit, qsa_hd]` BF16
//    Packs `(K.bits | (V.bits << 16))` or `kraw.bits` in a bit-exact `qs_u32` payload (zero float round-trip).
//    Grid: `(ceilDiv(hkv * hd + qsa_hd, 256), k_commit, 1)`, TG: `(256, 1, 1)`.

#ifndef QS_QWEN4_MODEL_SPEC_COMMIT_GATHER_QKH_HPP
#define QS_QWEN4_MODEL_SPEC_COMMIT_GATHER_QKH_HPP

namespace qs_hooks {

struct IndexedRowBf16Loader {
    typedef qs_bf16 value_t;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_i32 sr = ctx.qs__op_row_idx[ctx.row_idx];
        return ctx.qs__op_src[(qs_u64)sr * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx];
    }
};

struct ContigRowBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_dst[(qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx] = v;
        return v;
    }
};

struct IndexedRowF32Loader {
    typedef float value_t;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_i32 sr = ctx.qs__op_row_idx[ctx.row_idx];
        return ctx.qs__op_src[(qs_u64)sr * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx];
    }
};

struct ContigRowF32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_dst[(qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx] = v;
        return v;
    }
};

struct KvPathGatherLoader {
    QS_STATIC_CONSTEXPR bool use_device_k_commit = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 node = (qs_u32)ctx.qs__op_path[ctx.row_idx];
        const qs_u32 kv_elems = ctx.row_len;
        if (ctx.col_idx < kv_elems) {
            const qs_u32 hd = ctx.head_idx;
            const qs_u32 h = ctx.col_idx / hd;
            const qs_u32 d = ctx.col_idx - h * hd;
            const qs_u64 off = ((qs_u64)h * (qs_u64)ctx.qs__op_active_len + (qs_u64)node) * (qs_u64)hd + (qs_u64)d;
            const qs_bf16 kv = ctx.qs__op_cand_k[off];
            const qs_bf16 vv = ctx.qs__op_cand_v[off];
            return (qs_u32)kv.bits | ((qs_u32)vv.bits << 16u);
        }
        const qs_u32 d = ctx.col_idx - kv_elems;
        const qs_u64 off = (qs_u64)node * (qs_u64)ctx.group_idx + (qs_u64)d;
        const qs_bf16 rv = ctx.qs__op_cand_kraw[off];
        return (qs_u32)rv.bits;
    }
};

/// Device-driven `k_commit` variant of `KvPathGatherLoader` (`qwen4_kv_path_gather_append_dyn_bf16`):
/// reads `k_commit = n_path[0]` from device memory and clamps against `p.qs__op_k_commit` (`active_len`).
struct KvPathGatherDynLoader {
    QS_STATIC_CONSTEXPR bool use_device_k_commit = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 raw_node = (qs_u32)ctx.qs__op_path[ctx.row_idx];
        const qs_u32 node = (raw_node < ctx.qs__op_active_len) ? raw_node : 0u;
        const qs_u32 kv_elems = ctx.row_len;
        if (ctx.col_idx < kv_elems) {
            const qs_u32 hd = ctx.head_idx;
            const qs_u32 h = ctx.col_idx / hd;
            const qs_u32 d = ctx.col_idx - h * hd;
            const qs_u64 off = ((qs_u64)h * (qs_u64)ctx.qs__op_active_len + (qs_u64)node) * (qs_u64)hd + (qs_u64)d;
            const qs_bf16 kv = ctx.qs__op_cand_k[off];
            const qs_bf16 vv = ctx.qs__op_cand_v[off];
            return (qs_u32)kv.bits | ((qs_u32)vv.bits << 16u);
        }
        const qs_u32 d = ctx.col_idx - kv_elems;
        const qs_u64 off = (qs_u64)node * (qs_u64)ctx.group_idx + (qs_u64)d;
        const qs_bf16 rv = ctx.qs__op_cand_kraw[off];
        return (qs_u32)rv.bits;
    }
};

struct KvCacheAppendStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 kv_elems = ctx.row_len;
        if (ctx.col_idx < kv_elems) {
            const qs_u32 hd = ctx.head_idx;
            const qs_u32 h = ctx.col_idx / hd;
            const qs_u32 d = ctx.col_idx - h * hd;
            const qs_u64 off = ((qs_u64)h * (qs_u64)ctx.qs__op_ctx_win + (qs_u64)(ctx.qs__op_base_pos + ctx.row_idx)) * (qs_u64)hd + (qs_u64)d;
            qs_bf16 kv;
            kv.bits = (qs_u16)(v & 0xFFFFu);
            qs_bf16 vv;
            vv.bits = (qs_u16)(v >> 16u);
            ctx.qs__op_kv_k_dst[off] = kv;
            ctx.qs__op_kv_v_dst[off] = vv;
            return kv;
        }
        const qs_u32 d = ctx.col_idx - kv_elems;
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.group_idx + (qs_u64)d;
        qs_bf16 rv;
        rv.bits = (qs_u16)(v & 0xFFFFu);
        ctx.qs__op_kraw_dst[off] = rv;
        return rv;
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// Pure 2D `(row, col)` scheduler for indexed row gather (`Binding::eval_in -> Binding::eval_store`).
/// Supports native BF16 (`IndexedRowBf16Loader`) and native F32 (`IndexedRowF32Loader`) without re-labeling.
/// Grid: `(ceilDiv(width, 256), n_rows, 1)`, TG: `(256, 1, 1)`.
struct RowGather2dCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t::value_t ValT;
        const qs_u32 r = qs_tgid3.y;
        const qs_u32 c = qs_tgid3.x * 256u + (QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());
        if (r >= p.qs__op_n_rows || c >= p.qs__op_width) return;

        typename Binding::Coord coord{};
        coord.row_idx = r;
        coord.col_idx = c;
        coord.row_len = p.qs__op_width;
        const ValT v = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(v, b, p, coord);
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Pure 2D `(pi, elem)` scheduler for fused Full-Attention KV + QSA `kraw` path gather & cache append.
/// Grid: `(ceilDiv(hkv * hd + qsa_hd, 256), k_commit, 1)`, TG: `(256, 1, 1)`.
struct KvPathGatherAppendCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const qs_u32 pi = qs_tgid3.y;
        const qs_u32 elem = qs_tgid3.x * 256u + (QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());
        const qs_u32 kv_elems = p.qs__op_hkv * p.qs__op_hd;
        const qs_u32 total_elems = kv_elems + p.qs__op_qsa_hd;
        if constexpr (Binding::in_t::use_device_k_commit) {
            const qs_i32 kc_raw = b.qs__op_n_path[0];
            if (kc_raw <= 0) return;
            const qs_u32 k_lim = ((qs_u32)kc_raw < p.qs__op_k_commit) ? (qs_u32)kc_raw : p.qs__op_k_commit;
            if (pi >= k_lim || elem >= total_elems) return;
        } else {
            if (pi >= p.qs__op_k_commit || elem >= total_elems) return;
        }

        typename Binding::Coord coord{};
        coord.row_idx = pi;
        coord.col_idx = elem;
        coord.row_len = kv_elems;
        coord.head_idx = p.qs__op_hd;
        coord.group_idx = p.qs__op_qsa_hd;
        const qs_u32 packed = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(packed, b, p, coord);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_SPEC_COMMIT_GATHER_QKH_HPP
