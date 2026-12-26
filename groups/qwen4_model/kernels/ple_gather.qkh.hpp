// SPDX-License-Identifier: Apache-2.0
// Composable Qwen4 Zero-Copy GPU PLE N-Gram Table Gather Core (`PleGatherCore`).
//
// 100% composable KGDAG matching Qwen4 0.2.1 `ple_gpu_gather.zig` bit-for-bit (0-ULP):
//   - ONE shared `PleGatherCore` (4 SGs/TG = 128 threads):
//       1. Parallel hash + 64-bit modulo across lanes `0 .. sg_cnt - 1` (`rows_per_sg in {1, 4, 8, 32}`)
//          using 32-bit `(t_flat, h)` coordinate division (zero lane-0 serial 64-bit modulo bottleneck).
//       2. All 32 lanes cooperatively decode & store `[dim]` BF16 values via coalesced vector loads
//          and stores (zero duplicate byte loads across nibble pairs / group selectors).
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
// Grid: (ceilDiv(ceilDiv(total_tokens * n_heads, rows_per_sg), 4), 1, 1), TG: (128, 1, 1).

#ifndef QS_QWEN4_MODEL_PLE_GATHER_QKH_HPP
#define QS_QWEN4_MODEL_PLE_GATHER_QKH_HPP

namespace qs_hooks {

#if defined(__METAL_VERSION__)
/// Grouped in a struct so unused fallback helpers never trigger `-Wunneeded-internal-declaration`.
struct PleByteLoad {
    static QS_DEVICE QS_FORCEINLINE ushort u16(const device uchar* b, uint o) {
        return ushort(b[o]) | ushort(ushort(b[o + 1u]) << 8);
    }

    static QS_DEVICE QS_FORCEINLINE uint u32(const device uchar* b, uint o) {
        return uint(b[o]) | (uint(b[o + 1u]) << 8) | (uint(b[o + 2u]) << 16) | (uint(b[o + 3u]) << 24);
    }

    static QS_DEVICE QS_FORCEINLINE ushort f32_to_bf16_rne(float x) {
        // Hardware RNE f32->bf16 preserves NaN (never overflows 0x7FFFFFFF qNaN to 0x8000 -0.0, F12).
        return as_type<ushort>(bfloat(x));
    }
};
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
        uint t_flat,
        uint h,
        uint hpn,
        uint ngram_sz,
        uint eos
    ) {
        const device long* params = reinterpret_cast<const device long*>(b.qs__op_params_i64);
        const device uint* toks = reinterpret_cast<const device uint*>(b.qs__op_toks);

        const device uint* tok_row = toks + ulong(t_flat) * ulong(ngram_sz);
        ulong mixed = ulong(tok_row[0]) * ulong(params[8]);
        bool cut = false;
        const uint order = 2u + h / hpn;
        for (uint pos = 1u; pos < order; ++pos) {
            const uint ptok = tok_row[pos];
            cut = cut || (ptok == eos);
            mixed ^= ulong(cut ? eos : ptok) * ulong(params[8u + pos]);
        }
        const long vocab = params[16u + h];
        long r = long(mixed) % vocab;
        if (r < 0l) r += vocab;
        return ulong(r + params[48u + h]);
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
        uint t_flat,
        uint h,
        uint hpn,
        uint ngram_sz,
        uint eos
    ) {
        const device long* params = reinterpret_cast<const device long*>(b.qs__op_params_i64);
        const device int* ids_2d = reinterpret_cast<const device int*>(b.qs__op_ids_2d);
        const device uint* prev_hist = reinterpret_cast<const device uint*>(b.qs__op_prev_hist);

        const uint w_len = uint(params[80]);
        const uint b_idx = t_flat / w_len;
        const uint ti = t_flat - b_idx * w_len;
        const uint ctx_len = ngram_sz - 1u;
        const device int* id_row = ids_2d + ulong(b_idx) * ulong(w_len);
        const device uint* prev_row = prev_hist + ulong(b_idx) * ulong(ctx_len);

        const uint tok0 = uint(id_row[ti]);
        ulong mixed = ulong(tok0) * ulong(params[8]);
        bool cut = false;
        const uint order = 2u + h / hpn;
        for (uint pos = 1u; pos < order; ++pos) {
            const uint ptok = (ti >= pos)
                ? uint(id_row[ti - pos])
                : prev_row[ctx_len + ti - pos];
            cut = cut || (ptok == eos);
            mixed ^= ulong(cut ? eos : ptok) * ulong(params[8u + pos]);
        }
        const long vocab = params[16u + h];
        long r = long(mixed) % vocab;
        if (r < 0l) r += vocab;
        return ulong(r + params[48u + h]);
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
        const device uchar* row_ptr = reinterpret_cast<const device uchar*>(b.qs__op_table) + row_off;
        device bfloat* out_ptr = reinterpret_cast<device bfloat*>(b.qs__op_out) + out_base;
        if ((row_off & 7ul) == 0ul && (out_base & 3ul) == 0ul && (dim & 3u) == 0u) {
            const device uint2* src64 = reinterpret_cast<const device uint2*>(row_ptr);
            device uint2* dst64 = reinterpret_cast<device uint2*>(out_ptr);
            const uint n4 = dim >> 2;
            for (uint i4 = lane; i4 < n4; i4 += 32u) {
                dst64[i4] = src64[i4];
            }
            return;
        }
        if ((row_off & 1ul) == 0ul) {
            const device ushort* src16 = reinterpret_cast<const device ushort*>(row_ptr);
            for (uint i = lane; i < dim; i += 32u) {
                out_ptr[i] = as_type<bfloat>(src16[i]);
            }
            return;
        }
        for (uint i = lane; i < dim; i += 32u) {
            const ushort q16 = PleByteLoad::u16(row_ptr, i << 1);
            out_ptr[i] = as_type<bfloat>(q16);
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
        const device uchar* row_ptr = reinterpret_cast<const device uchar*>(b.qs__op_table) + row_off;
        device bfloat* out_ptr = reinterpret_cast<device bfloat*>(b.qs__op_out) + out_base;
        if (dim == 128u && (row_off & 7ul) == 0ul && (out_base & 3ul) == 0ul) {
            uint2 meta = uint2(0u, 0u);
            if (lane == 0u) {
                meta = *reinterpret_cast<const device uint2*>(row_ptr + 64u);
            }
            const uint sel_word = simd_broadcast(meta.x, ushort(0));
            const float sc = as_type<float>(simd_broadcast(meta.y, ushort(0)));
            const uint p16 = uint(reinterpret_cast<const device ushort*>(row_ptr)[lane]);
            const uint g = lane >> 2;
            const uint lr_off = ((sel_word >> (4u * g)) & 0xFu) << 4;
            const ushort4 q4 = ushort4(
                PleByteLoad::f32_to_bf16_rne(sc * float(qs_hint4_lut_g16[lr_off + (p16 & 0xFu)])),
                PleByteLoad::f32_to_bf16_rne(sc * float(qs_hint4_lut_g16[lr_off + ((p16 >> 4) & 0xFu)])),
                PleByteLoad::f32_to_bf16_rne(sc * float(qs_hint4_lut_g16[lr_off + ((p16 >> 8) & 0xFu)])),
                PleByteLoad::f32_to_bf16_rne(sc * float(qs_hint4_lut_g16[lr_off + (p16 >> 12)]))
            );
            reinterpret_cast<device ushort4*>(out_ptr)[lane] = q4;
            return;
        }
        uint sel_word = 0u;
        uint sc_bits = 0u;
        if (lane == 0u) {
            sel_word = PleByteLoad::u32(row_ptr, 64u);
            sc_bits = PleByteLoad::u32(row_ptr, 68u);
        }
        sel_word = simd_broadcast(sel_word, ushort(0));
        sc_bits = simd_broadcast(sc_bits, ushort(0));
        const float sc = as_type<float>(sc_bits);
        for (uint i = lane; i < dim; i += 32u) {
            const uint g = i >> 4;
            const uint cb = uint(row_ptr[i >> 1]);
            const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4);
            const uint lr = (sel_word >> (4u * g)) & 0xFu;
            const int8_t lv_i8 = qs_hint4_lut_g16[(lr << 4) + code];
            out_ptr[i] = as_type<bfloat>(PleByteLoad::f32_to_bf16_rne(sc * float(lv_i8)));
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
        const device uchar* row_ptr = reinterpret_cast<const device uchar*>(b.qs__op_table) + row_off;
        device bfloat* out_ptr = reinterpret_cast<device bfloat*>(b.qs__op_out) + out_base;
        if (dim == 128u && (row_off & 3ul) == 0ul && (out_base & 3ul) == 0ul) {
            const uint mw = (lane < 3u)
                ? reinterpret_cast<const device uint*>(row_ptr + 64u)[lane]
                : 0u;
            const uint lr0123 = simd_broadcast(mw, ushort(0));
            const uint lr4567 = simd_broadcast(mw, ushort(1));
            const float sc = as_type<float>(simd_broadcast(mw, ushort(2)));
            const uint p16 = uint(reinterpret_cast<const device ushort*>(row_ptr)[lane]);
            const uint g = lane >> 2;
            const uint lr = (g < 4u)
                ? ((lr0123 >> (8u * g)) & 0xFFu)
                : ((lr4567 >> (8u * (g - 4u))) & 0xFFu);
            const uint lr_off = lr << 4;
            const ushort4 q4 = ushort4(
                PleByteLoad::f32_to_bf16_rne(sc * float(qs_hint4_lut_g16_m8[lr_off + (p16 & 0xFu)])),
                PleByteLoad::f32_to_bf16_rne(sc * float(qs_hint4_lut_g16_m8[lr_off + ((p16 >> 4) & 0xFu)])),
                PleByteLoad::f32_to_bf16_rne(sc * float(qs_hint4_lut_g16_m8[lr_off + ((p16 >> 8) & 0xFu)])),
                PleByteLoad::f32_to_bf16_rne(sc * float(qs_hint4_lut_g16_m8[lr_off + (p16 >> 12)]))
            );
            reinterpret_cast<device ushort4*>(out_ptr)[lane] = q4;
            return;
        }
        uint sc_bits = 0u;
        if (lane == 0u) {
            sc_bits = PleByteLoad::u32(row_ptr, 72u);
        }
        sc_bits = simd_broadcast(sc_bits, ushort(0));
        const float sc = as_type<float>(sc_bits);
        for (uint i = lane; i < dim; i += 32u) {
            const uint g = i >> 4;
            const uint cb = uint(row_ptr[i >> 1]);
            const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4);
            const uint lr = uint(row_ptr[64u + g]);
            const int8_t lv_i8 = qs_hint4_lut_g16_m8[(lr << 4) + code];
            out_ptr[i] = as_type<bfloat>(PleByteLoad::f32_to_bf16_rne(sc * float(lv_i8)));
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
        const device uchar* row_ptr = reinterpret_cast<const device uchar*>(b.qs__op_table) + row_off;
        device bfloat* out_ptr = reinterpret_cast<device bfloat*>(b.qs__op_out) + out_base;
        if (dim == 128u && (row_off & 3ul) == 0ul && (out_base & 3ul) == 0ul) {
            const uint mw = (lane < 4u)
                ? reinterpret_cast<const device uint*>(row_ptr + 64u)[lane]
                : 0u;
            const uint s01 = simd_broadcast(mw, ushort(0));
            const uint s23 = simd_broadcast(mw, ushort(1));
            const uint b01 = simd_broadcast(mw, ushort(2));
            const uint b23 = simd_broadcast(mw, ushort(3));
            const uint g = lane >> 3;
            const ushort s_bits = (g < 2u)
                ? ushort((s01 >> (16u * g)) & 0xFFFFu)
                : ushort((s23 >> (16u * (g - 2u))) & 0xFFFFu);
            const ushort b_bits = (g < 2u)
                ? ushort((b01 >> (16u * g)) & 0xFFFFu)
                : ushort((b23 >> (16u * (g - 2u))) & 0xFFFFu);
            const float sc = float(as_type<bfloat>(s_bits));
            const float bi = float(as_type<bfloat>(b_bits));
            const uint p16 = uint(reinterpret_cast<const device ushort*>(row_ptr)[lane]);
            const ushort4 q4 = ushort4(
                PleByteLoad::f32_to_bf16_rne(float(p16 & 0xFu) * sc + bi),
                PleByteLoad::f32_to_bf16_rne(float((p16 >> 4) & 0xFu) * sc + bi),
                PleByteLoad::f32_to_bf16_rne(float((p16 >> 8) & 0xFu) * sc + bi),
                PleByteLoad::f32_to_bf16_rne(float(p16 >> 12) * sc + bi)
            );
            reinterpret_cast<device ushort4*>(out_ptr)[lane] = q4;
            return;
        }
        uint s01 = 0u;
        uint s23 = 0u;
        uint b01 = 0u;
        uint b23 = 0u;
        if (lane == 0u) {
            s01 = PleByteLoad::u32(row_ptr, 64u);
            s23 = PleByteLoad::u32(row_ptr, 68u);
            b01 = PleByteLoad::u32(row_ptr, 72u);
            b23 = PleByteLoad::u32(row_ptr, 76u);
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
            const uint cb = uint(row_ptr[i >> 1]);
            const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4);
            out_ptr[i] = as_type<bfloat>(PleByteLoad::f32_to_bf16_rne(float(code) * sc + bi));
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Single composable zero-copy GPU PLE n-gram gather core.
/// Grid: `(ceilDiv(ceilDiv(total_tokens * n_heads, rows_per_sg), 4), 1, 1)`, TG: `(128, 1, 1)` (4 SGs/TG).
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

        const device long* params = reinterpret_cast<const device long*>(b.qs__op_params_i64);
        const uint total_toks = uint(params[0]);
        const uint nh = uint(params[1]);
        const uint total_rows = total_toks * nh;

        // Batch rows per simdgroup on larger steps so all active lanes execute hash + 64-bit
        // signed modulo in parallel (`32x` SIMD utilization at prefill, full core fan-out at decode).
        const uint rows_per_sg = (total_rows >= 4096u) ? 32u
            : ((total_rows >= 512u) ? 8u
            : ((total_rows >= 64u) ? 4u : 1u));
        const uint sg_base = (uint(qs_tgid3.x) * 4u + sg_local) * rows_per_sg;
        if (sg_base >= total_rows) return;
        const uint sg_cnt = (total_rows - sg_base < rows_per_sg) ? (total_rows - sg_base) : rows_per_sg;

        const uint hpn = uint(params[2]);
        const uint ngram_sz = uint(params[3]);
        const uint eos = uint(params[4]);
        const uint dim = uint(params[5]);
        const ulong row_bytes = ulong(params[6]);

        uint my_lo = 0u;
        uint my_hi = 0u;
        if (lane < sg_cnt) {
            const uint r_global = sg_base + lane;
            const uint t_flat = r_global / nh;
            const uint h = r_global - t_flat * nh;
            const ulong row_id = HashLoader::resolve_row_id(b, t_flat, h, hpn, ngram_sz, eos);
            my_lo = uint(row_id);
            my_hi = uint(row_id >> 32);
        }

        for (uint ri = 0u; ri < sg_cnt; ++ri) {
            const uint row_lo = simd_shuffle(my_lo, ushort(ri));
            const uint row_hi = simd_shuffle(my_hi, ushort(ri));
            const ulong row_id = (ulong(row_hi) << 32) | ulong(row_lo);
            const ulong row_off = row_id * row_bytes;
            const ulong out_base = ulong(sg_base + ri) * ulong(dim);
            RowDecoder::decode_and_store(b, row_off, out_base, dim, lane);
        }
        (void)p;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_MODEL_PLE_GATHER_QKH_HPP
