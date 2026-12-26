// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 GPU Page-Table Prefault Core (`GpuPrefaultPagesCore`).
//
// Reads one `uint32` word per 16 KiB Apple Silicon page (`src_u32[page_idx * 4096]`) across
// any resident arena (`weights_arena`, `ple_arena`, `state_arena`, `scratch_arena`) at model
// load time so XNU/Metal maps every 16 KiB GPU page-table entry (`IOPT`) before Request #1.
//
// Each simdgroup reduces its 32 page reads with `simd_xor` and lane 0 writes one `uint32` to
// `out_sink[block_x * 8 + warp_id]` (zero atomics, zero SMEM, zero barriers, zero races,
// impossible for LLVM/AIR to DCE).
// Grid: `(ceil(num_pages / 256), 1, 1)`, TG: `(256, 1, 1)`.

#ifndef QS_QWEN4_GPU_PREFAULT_PAGES_QKH_HPP
#define QS_QWEN4_GPU_PREFAULT_PAGES_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct GpuPrefaultPagesLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_src_u32[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint loadPageWord(QS_CONST_REF(Bindings) b, size_t page_idx) {
        const device uint* p = reinterpret_cast<const device uint*>(b.qs__op_src_u32);
        return p[page_idx * size_t(4096u)];
    }
#endif
};

struct GpuPrefaultPagesStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_sink[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeSink(QS_CONST_REF(Bindings) b, size_t slot, uint val) {
        device uint* o = reinterpret_cast<device uint*>(b.qs__op_out_sink);
        o[slot] = val;
    }
#endif
};

struct GpuWriteTouchPagesLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0u;
    }
};

struct GpuWriteTouchPagesStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_dst_u32[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void writePageZero(QS_CONST_REF(Bindings) b, size_t page_idx) {
        device uint* dst = reinterpret_cast<device uint*>(b.qs__op_dst_u32);
        dst[page_idx * size_t(4096u)] = 0u;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct GpuPrefaultPagesCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint lane = QS_HW_LANE_ID();
        const uint warp = QS_HW_WARP_ID();
        const uint tid = warp * 32u + lane;
        const size_t page_idx = size_t(QS_BLOCK_IDX_X()) * 256u + size_t(tid);
        const uint v = (page_idx < size_t(p.qs__op_num_pages)) ? Loader::loadPageWord(b, page_idx) : 0u;
        const uint x = metal::simd_xor(v);
        if (lane == 0u) {
            Store::storeSink(b, size_t(QS_BLOCK_IDX_X()) * 8u + size_t(warp), x);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Writes one zero `uint32` word per 16 KiB Apple Silicon page (`dst_u32[page_idx * 4096] = 0`)
/// to fault demand-zero physical pages for `scratch_arena` and unread KV/QSA/DFlash2 tails with
/// 4,096x less write traffic than a full-buffer `fillU32` (`qwen4#72`).
/// Grid: `(ceil(num_pages / 256), 1, 1)`, TG: `(256, 1, 1)`.
struct GpuWriteTouchPagesCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::store_t Store;

        const uint lane = QS_HW_LANE_ID();
        const uint warp = QS_HW_WARP_ID();
        const uint tid = warp * 32u + lane;
        const size_t page_idx = size_t(QS_BLOCK_IDX_X()) * 256u + size_t(tid);
        if (page_idx < size_t(p.qs__op_num_pages)) {
            Store::writePageZero(b, page_idx);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_GPU_PREFAULT_PAGES_QKH_HPP
