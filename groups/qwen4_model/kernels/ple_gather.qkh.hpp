// SPDX-License-Identifier: Apache-2.0
// Composable Qwen4 Zero-Copy GPU PLE N-Gram Table Gather Core (`PleGatherCore`).
//
// 100% composable KGDAG matching Qwen4 0.2.1 `ple_gpu_gather.zig` bit-for-bit (0-ULP):
//   - ONE shared `PleGatherCore` (1 simdgroup = 32 lanes per `(t_flat, head)` row, 4 SGs/TG = 128 threads):
//       1. Lane 0 resolves `row_id` via `Binding::in_t::resolve_row_id(...)` and broadcasts across 32 lanes
//       2. All 32 lanes decode and write `[dim]` BF16 values via `Binding::store_t::decode_and_store(...)`
//   - Swappable `Binding::in_t` n-gram hash loaders:
//       * `PleHostToksHashLoader`: unpacked `[total_tokens, ngram_size]` tree/linear token windows
//       * `PleDeviceIdsHashLoader`: lazy device `ids_2d [B, W] int32` + `prev_hist [B, ngram_sz - 1] uint32`
//   - Swappable `Binding::store_t` row-format decoders (consuming single-owner LUTs from `davidtai/turbonax`):
//       * `PleDecodeBf16Store`       (`fmt=0`: raw BF16 table)
//       * `PleDecodeHint4lG16Store`  (`fmt=1`: 72 B/row L4G16-B128F, `qs_hint4_lut_g16[256]`)
//       * `PleDecodeHint4xlG16M8Store` (`fmt=2`: 76 B/row L4G16M8-B128F, `qs_hint4_lut_g16_m8[4096]`)
//       * `PleDecodeQ4G32Store`      (`fmt=3`: 80 B/row interleaved MLX affine Q4-G32/G64:
//                                     64 B packed u4 + 8 B bf16 scales[4] + 8 B bf16 biases[4])
//
// Resident table is wrapped as `uint64 [pages, 512]` (8 B/elem) so 11–32 GiB tables stay below
// Quicksilver's `op_contract.index_limit` (`maxInt(u32)` elements = 32 GiB).
//
// Grid: (ceilDiv(total_tokens * n_heads, 4), 1, 1), TG: (128, 1, 1).

#ifndef QS_QWEN4_MODEL_PLE_GATHER_QKH_HPP
#define QS_QWEN4_MODEL_PLE_GATHER_QKH_HPP

namespace qs_hooks {

#if defined(__METAL_VERSION__)
static inline ushort q4_ple_u16(const device uchar* b, ulong o) {
    return ushort(b[o]) | ushort(ushort(b[o + 1ul]) << 8);
}

static inline uint q4_ple_u32(const device uchar* b, ulong o) {
    return uint(b[o]) | (uint(b[o + 1ul]) << 8) | (uint(b[o + 2ul]) << 16) | (uint(b[o + 3ul]) << 24);
}
#endif

/// `Binding::in_t` loader for unpacked `[total_tokens, ngram_size]` tree or linear token windows.
/// Reads `params_i64` layout:
///   [0]=total_toks, [1]=n_heads, [2]=heads_per_ngram, [3]=ngram_size, [4]=eos,
///   [5]=dim, [6]=row_bytes, [7]=format_code,
///   [8..16)=multipliers, [16..48)=vocab, [48..80)=offsets.
struct PleHostToksHashLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_toks[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE ulong resolve_row_id(
        QS_CONST_REF(Bindings) b,
        ulong t_flat,
        ulong h,
        ulong hpn,
        ulong ngram_sz,
        uint eos
    ) {
        const device long* params = reinterpret_cast<const device long*>(b.qs__op_params_i64);
        const device uint* toks = reinterpret_cast<const device uint*>(b.qs__op_toks);

        const ulong tok_base = t_flat * ngram_sz;
        ulong mixed = ulong(toks[tok_base]) * ulong(params[8]);
        bool cut = false;
        const ulong order = 2ul + h / hpn;
        for (ulong pos = 1ul; pos < order; ++pos) {
            const uint ptok = toks[tok_base + pos];
            cut = cut || (ptok == eos);
            mixed ^= ulong(cut ? eos : ptok) * ulong(params[8ul + pos]);
        }
        const long vocab = params[16ul + h];
        long r = long(mixed) % vocab;
        if (r < 0l) r += vocab;
        return ulong(r + params[48ul + h]);
    }
#endif
};

/// `Binding::in_t` loader for lazy batched draft from unevaluated device `ids_2d [B, W] int32`
/// and `prev_hist [B, ngram_sz - 1] uint32` (`params_i64[80] = W`).
struct PleDeviceIdsHashLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_ids_2d[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE ulong resolve_row_id(
        QS_CONST_REF(Bindings) b,
        ulong t_flat,
        ulong h,
        ulong hpn,
        ulong ngram_sz,
        uint eos
    ) {
        const device long* params = reinterpret_cast<const device long*>(b.qs__op_params_i64);
        const device int* ids_2d = reinterpret_cast<const device int*>(b.qs__op_ids_2d);
        const device uint* prev_hist = reinterpret_cast<const device uint*>(b.qs__op_prev_hist);

        const ulong w_len = ulong(params[80]);
        const ulong b_idx = t_flat / w_len;
        const ulong ti = t_flat % w_len;
        const ulong ctx_len = ngram_sz - 1ul;
        const ulong id_base = b_idx * w_len;
        const ulong prev_base = b_idx * ctx_len;

        const uint tok0 = uint(ids_2d[id_base + ti]);
        ulong mixed = ulong(tok0) * ulong(params[8]);
        bool cut = false;
        const ulong order = 2ul + h / hpn;
        for (ulong pos = 1ul; pos < order; ++pos) {
            const uint ptok = (ti >= pos)
                ? uint(ids_2d[id_base + ti - pos])
                : prev_hist[prev_base + ctx_len + ti - pos];
            cut = cut || (ptok == eos);
            mixed ^= ulong(cut ? eos : ptok) * ulong(params[8ul + pos]);
        }
        const long vocab = params[16ul + h];
        long r = long(mixed) % vocab;
        if (r < 0l) r += vocab;
        return ulong(r + params[48ul + h]);
    }
#endif
};

/// `Binding::store_t` raw BF16 row copy (`fmt=0`).
struct PleDecodeBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        qs_bf16 out;
        out.bits = (qs_u16)v;
        ctx.qs__op_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void decode_and_store(
        QS_CONST_REF(Bindings) b,
        ulong row_off,
        ulong out_base,
        uint dim,
        uint lane
    ) {
        const device uchar* tb = reinterpret_cast<const device uchar*>(b.qs__op_table);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);
        for (uint i = lane; i < dim; i += 32u) {
            const ushort q16 = q4_ple_u16(tb, row_off + ulong(i) * 2ul);
            out[out_base + ulong(i)] = as_type<bfloat>(q16);
        }
    }
#endif
};

/// `Binding::store_t` HINT4L L4G16-B128F 72 B/row decoder (`fmt=1`), consuming
/// single-owner `qs_hint4_lut_g16[256]` from `davidtai/turbonax`.
struct PleDecodeHint4lG16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        qs_bf16 out;
        out.bits = (qs_u16)v;
        ctx.qs__op_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void decode_and_store(
        QS_CONST_REF(Bindings) b,
        ulong row_off,
        ulong out_base,
        uint dim,
        uint lane
    ) {
        const device uchar* tb = reinterpret_cast<const device uchar*>(b.qs__op_table);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);
        uint sel_word = 0u;
        uint sc_bits = 0u;
        if (lane == 0u) {
            sel_word = q4_ple_u32(tb, row_off + 64ul);
            sc_bits = q4_ple_u32(tb, row_off + 68ul);
        }
        sel_word = simd_broadcast(sel_word, ushort(0));
        sc_bits = simd_broadcast(sc_bits, ushort(0));
        const float sc = as_type<float>(sc_bits);
        for (uint i = lane; i < dim; i += 32u) {
            const uint g = i >> 4;
            const uint cb = uint(tb[row_off + ulong(i >> 1)]);
            const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4);
            const uint lr = (sel_word >> (4u * g)) & 0xFu;
            const int8_t lv_i8 = qs_hint4_lut_g16[(lr << 4) + code];
            const uint u = as_type<uint>(sc * float(lv_i8));
            const ushort q16 = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            out[out_base + ulong(i)] = as_type<bfloat>(q16);
        }
    }
#endif
};

/// `Binding::store_t` HINT4XL L4G16M8-B128F 76 B/row decoder (`fmt=2`), consuming
/// single-owner `qs_hint4_lut_g16_m8[4096]` from `davidtai/turbonax`.
struct PleDecodeHint4xlG16M8Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        qs_bf16 out;
        out.bits = (qs_u16)v;
        ctx.qs__op_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void decode_and_store(
        QS_CONST_REF(Bindings) b,
        ulong row_off,
        ulong out_base,
        uint dim,
        uint lane
    ) {
        const device uchar* tb = reinterpret_cast<const device uchar*>(b.qs__op_table);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);
        uint sc_bits = 0u;
        if (lane == 0u) {
            sc_bits = q4_ple_u32(tb, row_off + 72ul);
        }
        sc_bits = simd_broadcast(sc_bits, ushort(0));
        const float sc = as_type<float>(sc_bits);
        for (uint i = lane; i < dim; i += 32u) {
            const uint g = i >> 4;
            const uint cb = uint(tb[row_off + ulong(i >> 1)]);
            const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4);
            const uint lr = uint(tb[row_off + 64ul + ulong(g)]);
            const int8_t lv_i8 = qs_hint4_lut_g16_m8[(lr << 4) + code];
            const uint u = as_type<uint>(sc * float(lv_i8));
            const ushort q16 = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            out[out_base + ulong(i)] = as_type<bfloat>(q16);
        }
    }
#endif
};

/// `Binding::store_t` MLX affine Q4-G32/G64 80 B/row interleaved decoder (`fmt=3`):
///   `[0..64)` packed 4-bit nibbles (16 x u32, low nibble = even elem, high nibble = odd elem),
///   `[64..72)` 4 x bf16 scales (`g = i >> 5`, `g in 0..3`),
///   `[72..80)` 4 x bf16 biases (`g = i >> 5`, `g in 0..3`).
/// Decodes `bfloat(float(code) * float(scale_bf16[g]) + float(bias_bf16[g]))` (0-ULP MLX affine).
struct PleDecodeQ4G32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        qs_bf16 out;
        out.bits = (qs_u16)v;
        ctx.qs__op_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void decode_and_store(
        QS_CONST_REF(Bindings) b,
        ulong row_off,
        ulong out_base,
        uint dim,
        uint lane
    ) {
        const device uchar* tb = reinterpret_cast<const device uchar*>(b.qs__op_table);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);
        uint s01 = 0u;
        uint s23 = 0u;
        uint b01 = 0u;
        uint b23 = 0u;
        if (lane == 0u) {
            s01 = q4_ple_u32(tb, row_off + 64ul);
            s23 = q4_ple_u32(tb, row_off + 68ul);
            b01 = q4_ple_u32(tb, row_off + 72ul);
            b23 = q4_ple_u32(tb, row_off + 76ul);
        }
        s01 = simd_broadcast(s01, ushort(0));
        s23 = simd_broadcast(s23, ushort(0));
        b01 = simd_broadcast(b01, ushort(0));
        b23 = simd_broadcast(b23, ushort(0));
        for (uint i = lane; i < dim; i += 32u) {
            const uint g = i >> 5;
            const ushort s_bits = (g < 2u)
                ? ushort((s01 >> (16u * g)) & 0xFFFFu)
                : ushort((s23 >> (16u * (g - 2u))) & 0xFFFFu);
            const ushort b_bits = (g < 2u)
                ? ushort((b01 >> (16u * g)) & 0xFFFFu)
                : ushort((b23 >> (16u * (g - 2u))) & 0xFFFFu);
            const float sc = float(as_type<bfloat>(s_bits));
            const float bi = float(as_type<bfloat>(b_bits));
            const uint cb = uint(tb[row_off + ulong(i >> 1)]);
            const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4);
            const uint u = as_type<uint>(float(code) * sc + bi);
            const ushort q16 = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            out[out_base + ulong(i)] = as_type<bfloat>(q16);
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Single composable zero-copy GPU PLE n-gram gather core.
/// Grid: `(ceilDiv(total_tokens * n_heads, 4), 1, 1)`, TG: `(128, 1, 1)` (4 simdgroups/TG).
struct PleGatherCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t HashLoader;
        typedef typename Binding::store_t RowDecoder;

        const uint sg_local = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const ulong sg_global = ulong(qs_tgid3.x) * 4ul + ulong(sg_local);

        const device long* params = reinterpret_cast<const device long*>(b.qs__op_params_i64);
        const ulong total_toks = ulong(params[0]);
        const ulong nh = ulong(params[1]);
        if (sg_global >= total_toks * nh) return;

        const ulong t_flat = sg_global / nh;
        const ulong h = sg_global % nh;
        const ulong hpn = ulong(params[2]);
        const ulong ngram_sz = ulong(params[3]);
        const uint eos = uint(params[4]);
        const uint dim = uint(params[5]);
        const ulong row_bytes = ulong(params[6]);

        uint row_lo = 0u;
        uint row_hi = 0u;
        if (lane == 0u) {
            const ulong row_id = HashLoader::resolve_row_id(b, t_flat, h, hpn, ngram_sz, eos);
            row_lo = uint(row_id);
            row_hi = uint(row_id >> 32);
        }
        row_lo = simd_broadcast(row_lo, ushort(0));
        row_hi = simd_broadcast(row_hi, ushort(0));
        const ulong row_id = (ulong(row_hi) << 32) | ulong(row_lo);

        const ulong row_off = row_id * row_bytes;
        const ulong out_base = (t_flat * nh + h) * ulong(dim);
        RowDecoder::decode_and_store(b, row_off, out_base, dim, lane);
        (void)p;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_PLE_GATHER_QKH_HPP
