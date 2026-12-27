// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 HINT4L G16-U64 -> INT8 Unpack Core (`Hint4lUnpackG16U64Core`).
//
// Exact port of TurboNAX `UNPACK_V4=3` (`turbonax/src/hint4l/moe.metal:418-568`):
// Unpacks HINT4L 4-bit weights `[total_rows, K / 2] uint8` + packed 4-bit micro-scales
// `[total_rows, K / 256] uint64` (16 4-bit micro-scales per u64, 1 per 16 weights) into
// row-major `[total_rows, K] int8` using `threadgroup ushort lut_u16[4096]` (8 KB, 2 nibbles
// per lookup), `simd_shuffle` `uint2` micro-scale broadcast, 32 chunks16/thread (8192 chunks/TG),
// and software-pipelined `pw_nxt`/`mu_nxt` prefetch.
//
// Zero private stack allocas. Grid: `(ceil((total_rows * (K / 16)) / 8192), 1, 1)`, TG: `(256, 1, 1)`.

#ifndef QS_QWEN4_HINT4L_UNPACK_G16_U64_QKH_HPP
#define QS_QWEN4_HINT4L_UNPACK_G16_U64_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant int8_t QWEN4_HINT4_LUT_G16[256] = {
     -36,  -27,  -21,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   21,   27,   36,
     -42,  -32,  -25,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   25,   32,   42,
     -48,  -36,  -28,  -22,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   22,   28,   36,   48,
     -54,  -41,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   32,   41,   54,
     -60,  -45,  -35,  -28,  -21,  -14,   -9,   -3,    3,    9,   14,   21,   28,   35,   45,   60,
     -66,  -50,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   50,   66,
     -72,  -55,  -43,  -33,  -25,  -17,  -10,   -3,    3,   10,   17,   25,   33,   43,   55,   72,
     -78,  -59,  -46,  -36,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   36,   46,   59,   78,
     -83,  -64,  -50,  -39,  -29,  -20,  -12,   -4,    4,   12,   20,   29,   39,   50,   64,   83,
     -90,  -68,  -54,  -42,  -31,  -22,  -13,   -4,    4,   13,   22,   31,   42,   54,   68,   90,
    -100,  -71,  -57,  -44,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   44,   57,   71,  100,
     -94,  -78,  -61,  -47,  -35,  -25,  -15,   -5,    5,   15,   25,   35,   47,   61,   78,   94,
    -110,  -76,  -64,  -50,  -37,  -26,  -15,   -5,    5,   15,   26,   37,   50,   64,   76,  110,
    -104,  -84,  -68,  -53,  -40,  -28,  -16,   -5,    5,   16,   28,   40,   53,   68,   84,  104,
    -117,  -88,  -73,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   73,   88,  117,
    -127,  -91,  -75,  -58,  -44,  -31,  -18,   -6,    6,   18,   31,   44,   58,   75,   91,  127
};
#endif

struct Hint4lUnpackG16U64Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_pack[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint2 loadPack16(QS_CONST_REF(Bindings) b, size_t idx16) {
        const device uint2* w = reinterpret_cast<const device uint2*>(b.qs__op_w_pack);
        return w[idx16];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE ulong loadMScaleU64(QS_CONST_REF(Bindings) b, size_t word_idx) {
        const device ulong* ms = reinterpret_cast<const device ulong*>(b.qs__op_m_scales);
        return ms[word_idx];
    }
#endif
};

struct Hint4lUnpackG16U64Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeI8x16(QS_CONST_REF(Bindings) b, size_t idx16, uint4 val) {
        device uint4* q = reinterpret_cast<device uint4*>(b.qs__op_q_out);
        q[idx16] = val;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct Hint4lUnpackG16U64Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint lane = QS_HW_LANE_ID();
        const uint tid = QS_HW_WARP_ID() * 32u + lane;
        const size_t total_chunks16 = size_t(p.qs__op_total_rows) * (size_t(p.qs__op_k_dim) >> 4);
        constexpr uint CHUNKS16_PER_THREAD = 32u;
        constexpr size_t CHUNKS16_PER_TG = 256u * CHUNKS16_PER_THREAD;
        const size_t total_blocks = (total_chunks16 + CHUNKS16_PER_TG - 1u) / CHUNKS16_PER_TG;
        const size_t grid_stride = (p.qs__op_grid_blocks > 0u) ? size_t(p.qs__op_grid_blocks) : total_blocks;

        // 8 KB 2-nibble pair LUT (`UNPACK_V4=3`): built once per TG and reused across persistent blocks.
        threadgroup ushort* lut_u16 = reinterpret_cast<threadgroup ushort*>(smem);
        {
            const uint lo_nib = tid & 0xFu;
            const uint hi_nib = tid >> 4;
#pragma clang loop unroll(full)
            for (uint m = 0u; m < 16u; ++m) {
                const uint base_m = m << 4;
                const uchar v0 = uchar(qs_hooks::QWEN4_HINT4_LUT_G16[base_m | lo_nib]);
                const uchar v1 = uchar(qs_hooks::QWEN4_HINT4_LUT_G16[base_m | hi_nib]);
                lut_u16[(m << 8) | tid] = ushort(v0) | (ushort(v1) << 8);
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const ushort sg_half = ushort(lane >> 4);
        const uint m_sh = (lane & 15u) << 2;

        for (size_t blk = size_t(QS_BLOCK_IDX_X()); blk < total_blocks; blk += grid_stride) {
            const size_t base16 = blk * CHUNKS16_PER_TG + size_t(tid);
            const size_t sg_base16 = base16 - size_t(lane);
            const bool fast_full = (sg_base16 + size_t(CHUNKS16_PER_THREAD - 1u) * 256u + 31u) < total_chunks16;

            if (fast_full) {
                uint2 pw_cur = Loader::loadPack16(b, base16);
                const size_t m_word0 = sg_base16 >> 4;
                uint2 mu_cur = (lane < 2u) ? as_type<uint2>(Loader::loadMScaleU64(b, m_word0 + lane)) : uint2(0u);
#pragma clang loop unroll_count(4)
                for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                    const size_t idx16 = base16 + size_t(u) * 256u;
                    uint2 pw_nxt = uint2(0u);
                    uint2 mu_nxt = uint2(0u);
                    if (u + 1u < CHUNKS16_PER_THREAD) {
                        const size_t nxt16 = idx16 + 256u;
                        pw_nxt = Loader::loadPack16(b, nxt16);
                        const size_t m_word_nxt = (sg_base16 + size_t(u + 1u) * 256u) >> 4;
                        mu_nxt = (lane < 2u) ? as_type<uint2>(Loader::loadMScaleU64(b, m_word_nxt + lane)) : uint2(0u);
                    }
                    const uint2 mu_bcast = metal::simd_shuffle(mu_cur, sg_half);
                    const ulong m64 = as_type<ulong>(mu_bcast);
                    const uint m4 = uint((m64 >> m_sh) & 0xFul);
                    const threadgroup ushort* t = lut_u16 + (m4 << 8);
                    const uint a_w = pw_cur.x;
                    const uint b_w = pw_cur.y;
                    const uint p0 = uint(t[a_w & 0xFFu]) | (uint(t[(a_w >> 8) & 0xFFu]) << 16);
                    const uint p1 = uint(t[(a_w >> 16) & 0xFFu]) | (uint(t[a_w >> 24]) << 16);
                    const uint p2 = uint(t[b_w & 0xFFu]) | (uint(t[(b_w >> 8) & 0xFFu]) << 16);
                    const uint p3 = uint(t[(b_w >> 16) & 0xFFu]) | (uint(t[b_w >> 24]) << 16);
                    Store::storeI8x16(b, idx16, uint4(p0, p1, p2, p3));
                    pw_cur = pw_nxt;
                    mu_cur = mu_nxt;
                }
            } else {
                for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                    const size_t idx16 = base16 + size_t(u) * 256u;
                    const bool valid = (idx16 < total_chunks16);
                    const uint2 pw = valid ? Loader::loadPack16(b, idx16) : uint2(0u);
                    const ulong m64 = valid ? Loader::loadMScaleU64(b, idx16 >> 4) : 0ul;
                    const uint m4 = uint((m64 >> ((idx16 & 15u) << 2)) & 0xFul);
                    const threadgroup ushort* t = lut_u16 + (m4 << 8);
                    const uint a_w = pw.x;
                    const uint b_w = pw.y;
                    const uint p0 = uint(t[a_w & 0xFFu]) | (uint(t[(a_w >> 8) & 0xFFu]) << 16);
                    const uint p1 = uint(t[(a_w >> 16) & 0xFFu]) | (uint(t[a_w >> 24]) << 16);
                    const uint p2 = uint(t[b_w & 0xFFu]) | (uint(t[(b_w >> 8) & 0xFFu]) << 16);
                    const uint p3 = uint(t[(b_w >> 16) & 0xFFu]) | (uint(t[b_w >> 24]) << 16);
                    if (valid) Store::storeI8x16(b, idx16, uint4(p0, p1, p2, p3));
                }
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

#endif // QS_QWEN4_HINT4L_UNPACK_G16_U64_QKH_HPP
