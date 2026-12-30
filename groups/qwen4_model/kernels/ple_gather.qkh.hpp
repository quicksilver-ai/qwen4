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
//       * `PleDecodeBf16Store`          (`fmt=0`: raw BF16 table)
//       * `PleDecodeHint4lG16Store`     (`fmt=1`: 72 B/row L4G16-B128F, `qs_hint4_lut_g16[256]`)
//       * `PleDecodeHint4xlG16M8Store`  (`fmt=2`: 76 B/row L4G16M8-B128F, `qs_hint4_lut_g16_m8[4096]`)
//       * `PleDecodeQ4G32Store`         (`fmt=3`: 80 B/row interleaved MLX affine Q4-G32/G64:
//                                        64 B packed u4 + 8 B bf16 scales[4] + 8 B bf16 biases[4])
//       * `PleDecodeHint4v2S16D16Store` (`fmt=4`: 76 B/row L4G16M8-B128F-V2, zero-LUT halfbits-s384-o192-ns16-nd16-b13-d18-abs)
//
// Resident table is wrapped as `uint64 [pages, 512]` (8 B/elem) so 11–32 GiB tables stay below
// Quicksilver's `op_contract.index_limit` (`maxInt(u32)` elements = 32 GiB).
//
// Grid: (ceilDiv(total_tokens * n_heads, 4), 1, 1), TG: (128, 1, 1).

#ifndef QS_QWEN4_MODEL_PLE_GATHER_QKH_HPP
#define QS_QWEN4_MODEL_PLE_GATHER_QKH_HPP

namespace qs_hooks {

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

        const ulong tok_base = ulong(t_flat) * ulong(ngram_sz);
        ulong mixed = ulong(toks[tok_base]) * ulong(params[8]);
        bool cut = false;
        const uint order = 2u + (((hpn & (hpn - 1u)) == 0u) ? (h >> metal::ctz(hpn)) : (h / hpn));
        for (uint pos = 1u; pos < order; ++pos) {
            const uint ptok = toks[tok_base + ulong(pos)];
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
        uint b_idx;
        uint ti;
        if ((w_len & (w_len - 1u)) == 0u) {
            const uint w_shift = metal::ctz(w_len);
            b_idx = t_flat >> w_shift;
            ti = t_flat & (w_len - 1u);
        } else {
            b_idx = t_flat / w_len;
            ti = t_flat % w_len;
        }
        const uint ctx_len = ngram_sz - 1u;
        const uint id_base = b_idx * w_len;
        const ulong prev_base = ulong(b_idx) * ulong(ctx_len);

        const uint tok0 = uint(ids_2d[id_base + ti]);
        ulong mixed = ulong(tok0) * ulong(params[8]);
        bool cut = false;
        const uint order = 2u + (((hpn & (hpn - 1u)) == 0u) ? (h >> metal::ctz(hpn)) : (h / hpn));
        for (uint pos = 1u; pos < order; ++pos) {
            const uint ptok = (ti >= pos)
                ? uint(ids_2d[id_base + ti - pos])
                : prev_hist[prev_base + ulong(ctx_len + ti - pos)];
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
    static QS_DEVICE QS_FORCEINLINE ushort load_u16_unaligned(const device uchar* b, ulong o) {
        return ushort(b[o]) | ushort(ushort(b[o + 1ul]) << 8);
    }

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
        if (dim == 128u && (row_off & 7ul) == 0ul) {
            const vec<bfloat, 4> v = *reinterpret_cast<const device vec<bfloat, 4>*>(tb + row_off + ulong(lane * 8u));
            *reinterpret_cast<device vec<bfloat, 4>*>(out + out_base + ulong(lane * 4u)) = v;
            return;
        }
        for (uint i = lane; i < dim; i += 32u) {
            const ushort q16 = load_u16_unaligned(tb, row_off + ulong(i) * 2ul);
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
    static QS_DEVICE QS_FORCEINLINE uint load_u32_unaligned(const device uchar* b, ulong o) {
        return uint(b[o]) | (uint(b[o + 1ul]) << 8) | (uint(b[o + 2ul]) << 16) | (uint(b[o + 3ul]) << 24);
    }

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
            if ((row_off & 7ul) == 0ul) {
                const uint2 meta = *reinterpret_cast<const device uint2*>(tb + row_off + 64ul);
                sel_word = meta.x;
                sc_bits = meta.y;
            } else {
                sel_word = load_u32_unaligned(tb, row_off + 64ul);
                sc_bits = load_u32_unaligned(tb, row_off + 68ul);
            }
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
            out[out_base + ulong(i)] = bfloat(sc * float(lv_i8));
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
    static QS_DEVICE QS_FORCEINLINE uint load_u32_unaligned(const device uchar* b, ulong o) {
        return uint(b[o]) | (uint(b[o + 1ul]) << 8) | (uint(b[o + 2ul]) << 16) | (uint(b[o + 3ul]) << 24);
    }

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
            sc_bits = ((row_off & 3ul) == 0ul)
                ? *reinterpret_cast<const device uint*>(tb + row_off + 72ul)
                : load_u32_unaligned(tb, row_off + 72ul);
        }
        sc_bits = simd_broadcast(sc_bits, ushort(0));
        const float sc = as_type<float>(sc_bits);
        for (uint i = lane; i < dim; i += 32u) {
            const uint g = i >> 4;
            const uint cb = uint(tb[row_off + ulong(i >> 1)]);
            const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4);
            const uint lr = uint(tb[row_off + 64ul + ulong(g)]);
            const int8_t lv_i8 = qs_hint4_lut_g16_m8[(lr << 4) + code];
            out[out_base + ulong(i)] = bfloat(sc * float(lv_i8));
        }
    }
#endif
};

/// `Binding::store_t` MLX affine Q4-G32/G64 80 B/row interleaved decoder (`fmt=3`):
///   `[0..64)` packed 4-bit nibbles (16 x u32, low nibble = even elem, high nibble = odd elem),
///   `[64..72)` 4 x bf16 scales (`g = i >> 5`, `g in 0..3`),
///   `[72..80)` 4 x bf16 biases (`g = i >> 5`, `g in 0..3`).
/// Decodes `bfloat(float(code) * float(scale_bf16[g]) + float(bias_bf16[g]))` (0-ULP MLX affine, Rule F12 NaN-safe).
struct PleDecodeQ4G32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        qs_bf16 out;
        out.bits = (qs_u16)v;
        ctx.qs__op_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE ushort load_u16_unaligned(const device uchar* b, ulong o) {
        return ushort(b[o]) | ushort(ushort(b[o + 1ul]) << 8);
    }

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

        // Vectorized served fast path (dim == 128, 8-byte-aligned row_off, e.g. 80 B/row):
        //   - Lane 0 loads all 4 bf16 scales + 4 bf16 biases via 2 x uint2 (16 B) and broadcasts.
        //   - Each lane reads 1 x ushort (4 contiguous nibbles, 64 B coalesced across 32 lanes,
        //     zero duplicate byte reads), decodes 4 values in the same group `g = lane >> 3`
        //     with hardware `bfloat(...)` (Rule F12 NaN-safe), and writes 1 x `vec<bfloat, 4>`.
        if (dim == 128u && (row_off & 7ul) == 0ul) {
            uint2 s_vec = uint2(0u);
            uint2 b_vec = uint2(0u);
            if (lane == 0u) {
                const device uint2* sb_ptr = reinterpret_cast<const device uint2*>(tb + row_off + 64ul);
                s_vec = sb_ptr[0];
                b_vec = sb_ptr[1];
            }
            const uint s01 = simd_broadcast(s_vec.x, ushort(0));
            const uint s23 = simd_broadcast(s_vec.y, ushort(0));
            const uint b01 = simd_broadcast(b_vec.x, ushort(0));
            const uint b23 = simd_broadcast(b_vec.y, ushort(0));

            const uint g = lane >> 3;
            const uint g_shift = (g & 1u) << 4;
            const ushort s_bits = ushort(((g < 2u ? s01 : s23) >> g_shift) & 0xFFFFu);
            const ushort b_bits = ushort(((g < 2u ? b01 : b23) >> g_shift) & 0xFFFFu);
            const float sc = float(as_type<bfloat>(s_bits));
            const float bi = float(as_type<bfloat>(b_bits));

            const ushort packed = *reinterpret_cast<const device ushort*>(tb + row_off + ulong(lane * 2u));
            const uint c0 = uint(packed & 0xFu);
            const uint c1 = uint((packed >> 4) & 0xFu);
            const uint c2 = uint((packed >> 8) & 0xFu);
            const uint c3 = uint(packed >> 12);

            const vec<bfloat, 4> out4(
                bfloat(float(c0) * sc + bi),
                bfloat(float(c1) * sc + bi),
                bfloat(float(c2) * sc + bi),
                bfloat(float(c3) * sc + bi)
            );
            *reinterpret_cast<device vec<bfloat, 4>*>(out + out_base + ulong(lane * 4u)) = out4;
            return;
        }

        // General fallback for non-128 dim or non-8B-aligned custom row_bytes.
        for (uint i = lane; i < dim; i += 32u) {
            const uint g = i >> 5;
            const ushort s_bits = load_u16_unaligned(tb, row_off + 64ul + ulong(g * 2u));
            const ushort b_bits = load_u16_unaligned(tb, row_off + 72ul + ulong(g * 2u));
            const float sc = float(as_type<bfloat>(s_bits));
            const float bi = float(as_type<bfloat>(b_bits));
            const uint cb = uint(tb[row_off + ulong(i >> 1)]);
            const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4);
            out[out_base + ulong(i)] = bfloat(float(code) * sc + bi);
        }
    }
#endif
};

/// `Binding::store_t` HINT4v2 L4G16M8-B128F-V2 76 B/row decoder (`fmt=4`), zero LUT memory.
/// Exact `halfbits-s384-o192-ns16-nd16-b13-d18-abs` formula lifted verbatim from `Hint4HalfBitsS16D16Levels`:
///   `h = float(half_from_bits(((code & 7) * 384 + 192) | ((code & 8) << 12)))`
///   `lv = rint(fma(h, s, d))`, `out = bfloat(sc * lv)`.
struct PleDecodeHint4v2S16D16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        qs_bf16 out;
        out.bits = (qs_u16)v;
        ctx.qs__op_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE uint load_u32_unaligned(const device uchar* b, ulong o) {
        return uint(b[o]) | (uint(b[o + 1ul]) << 8) | (uint(b[o + 2ul]) << 16) | (uint(b[o + 3ul]) << 24);
    }

    static QS_DEVICE QS_FORCEINLINE void decode_sd(uint sel, thread float& s, thread float& d) {
        constexpr float kScale = 0x1.0f06b0p+14f;
        constexpr float kShift = 0x1.4a1c1ep+0f;
        s = float((sel & 0xFu) + 13u) * kScale;
        d = metal::fma(float(sel >> 4u), 2.0f * kShift, -15.0f * kShift);
    }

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
        uint sel_lo = 0u;
        uint sel_hi = 0u;
        uint sc_bits = 0u;
        if (lane == 0u) {
            if ((row_off & 3ul) == 0ul) {
                const device uint* meta = reinterpret_cast<const device uint*>(tb + row_off + 64ul);
                sel_lo = meta[0];
                sel_hi = meta[1];
                sc_bits = meta[2];
            } else {
                sel_lo = load_u32_unaligned(tb, row_off + 64ul);
                sel_hi = load_u32_unaligned(tb, row_off + 68ul);
                sc_bits = load_u32_unaligned(tb, row_off + 72ul);
            }
        }
        sel_lo = simd_broadcast(sel_lo, ushort(0));
        sel_hi = simd_broadcast(sel_hi, ushort(0));
        sc_bits = simd_broadcast(sc_bits, ushort(0));
        const float sc = as_type<float>(sc_bits);

        if (dim == 128u && (row_off & 1ul) == 0ul) {
            const uint g = lane >> 2u;
            const uint sel = (((g < 4u) ? sel_lo : sel_hi) >> ((g & 3u) * 8u)) & 0xFFu;
            float s, d;
            decode_sd(sel, s, d);

            const ushort packed = *reinterpret_cast<const device ushort*>(tb + row_off + ulong(lane * 2u));
            const uint4 codes(
                uint(packed & 0xFu),
                uint((packed >> 4u) & 0xFu),
                uint((packed >> 8u) & 0xFu),
                uint(packed >> 12u)
            );
            const ushort4 h_bits = ushort4(((codes & 7u) * 384u + 192u) | ((codes & 8u) << 12u));
            const float4 lv = float4(int4(metal::rint(metal::fma(float4(as_type<half4>(h_bits)), s, d))));
            const vec<bfloat, 4> out4(
                bfloat(sc * lv.x),
                bfloat(sc * lv.y),
                bfloat(sc * lv.z),
                bfloat(sc * lv.w)
            );
            *reinterpret_cast<device vec<bfloat, 4>*>(out + out_base + ulong(lane * 4u)) = out4;
            return;
        }

        for (uint i = lane; i < dim; i += 32u) {
            const uint g = i >> 4u;
            const uint cb = uint(tb[row_off + ulong(i >> 1u)]);
            const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4u);
            const uint sel = (((g < 4u) ? sel_lo : sel_hi) >> ((g & 3u) * 8u)) & 0xFFu;
            float s, d;
            decode_sd(sel, s, d);
            const ushort h_bits = ushort(((code & 7u) * 384u + 192u) | ((code & 8u) << 12u));
            const float lv = float(int(metal::rint(metal::fma(float(as_type<half>(h_bits)), s, d))));
            out[out_base + ulong(i)] = bfloat(sc * lv);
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
        const uint sg_global = qs_tgid3.x * 4u + sg_local;

        const device long* params = reinterpret_cast<const device long*>(b.qs__op_params_i64);
        const uint total_toks = uint(params[0]);
        const uint nh = uint(params[1]);
        if (sg_global >= total_toks * nh) return;

        // 32-bit power-of-2 fast path (`nh = 16` served), with 32-bit fallback for non-pow2 `nh`.
        uint t_flat;
        uint h;
        if ((nh & (nh - 1u)) == 0u) {
            const uint nh_shift = metal::ctz(nh);
            t_flat = sg_global >> nh_shift;
            h = sg_global & (nh - 1u);
        } else {
            t_flat = sg_global / nh;
            h = sg_global % nh;
        }
        const uint hpn = uint(params[2]);
        const uint ngram_sz = uint(params[3]);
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
        const ulong out_base = ulong(sg_global) * ulong(dim);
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
