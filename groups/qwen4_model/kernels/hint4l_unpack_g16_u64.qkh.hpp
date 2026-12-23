// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 HINT4L G16-U64 -> INT8 Unpack Core (`Hint4lUnpackG16U64Core`).
//
// Unpacks HINT4L 4-bit weights `[total_rows, K / 2] uint8` + packed 4-bit micro-scales
// `[total_rows, K / 256] uint64` (16 4-bit micro-scales per u64, 1 per 16 weights) into
// row-major `[total_rows, K] int8` using the exact `HINT4_LUT_G16[256]` table from
// `davidtai/turbonax` (`src/hint4l/lut.metal:13-29`).
//
// Each thread decodes 16 weights (`uint2` packed 4-bit + 4-bit micro-scale -> `uint4` 16 int8s).
// Zero private stack allocas, zero threadgroup barriers, zero shared memory.
// Grid: `(ceil((total_rows * (K / 16)) / 256), 1, 1)`, TG: `(256, 1, 1)`.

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
    static QS_DEVICE QS_FORCEINLINE uint loadMScale4(QS_CONST_REF(Bindings) b, size_t idx16) {
        const device uchar* ms = reinterpret_cast<const device uchar*>(b.qs__op_m_scales);
        const uint mb = uint(ms[idx16 >> 1]);
        return ((idx16 & 1u) == 0u) ? (mb & 0xFu) : (mb >> 4);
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
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const size_t total_chunks16 = size_t(p.qs__op_total_rows) * (size_t(p.qs__op_k_dim) >> 4);
        const size_t idx16 = size_t(QS_BLOCK_IDX_X()) * 256u + size_t(tid);
        if (idx16 >= total_chunks16) return;

        const uint2 pw = Loader::loadPack16(b, idx16);
        const uint m4 = Loader::loadMScale4(b, idx16);
        const constant uchar* lut = reinterpret_cast<const constant uchar*>(qs_hooks::QWEN4_HINT4_LUT_G16) + (m4 << 4);

        const uint a = pw.x;
        const uint c = pw.y;
        const uint p0 = uint(lut[a & 0xFu]) |
                        (uint(lut[(a >> 4) & 0xFu]) << 8) |
                        (uint(lut[(a >> 8) & 0xFu]) << 16) |
                        (uint(lut[(a >> 12) & 0xFu]) << 24);
        const uint p1 = uint(lut[(a >> 16) & 0xFu]) |
                        (uint(lut[(a >> 20) & 0xFu]) << 8) |
                        (uint(lut[(a >> 24) & 0xFu]) << 16) |
                        (uint(lut[a >> 28]) << 24);
        const uint p2 = uint(lut[c & 0xFu]) |
                        (uint(lut[(c >> 4) & 0xFu]) << 8) |
                        (uint(lut[(c >> 8) & 0xFu]) << 16) |
                        (uint(lut[(c >> 12) & 0xFu]) << 24);
        const uint p3 = uint(lut[(c >> 16) & 0xFu]) |
                        (uint(lut[(c >> 20) & 0xFu]) << 8) |
                        (uint(lut[(c >> 24) & 0xFu]) << 16) |
                        (uint(lut[c >> 28]) << 24);
        Store::storeI8x16(b, idx16, uint4(p0, p1, p2, p3));
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_HINT4L_UNPACK_G16_U64_QKH_HPP
