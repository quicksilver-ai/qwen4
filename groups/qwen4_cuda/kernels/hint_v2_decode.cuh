// SPDX-License-Identifier: Apache-2.0
// Zero-LUT Blackwell / Universal SM75+ CUDA HINT2–HINT8 v2 decoder, H256 FWHT,
// b256-plane unpacker, HINT2 G8 20-byte split-plane selector unpacker, and
// L4G16M8-B128F-V2 (76 B/row) PLE helper.
//
// Canonical spec: davidtai/turbonax `origin/pr-311` (`docs/formats/hint-v2.md`,
// `tools/quantize/formats/formula_lut.py`, `tools/quantize/formats/block_lut.py`,
// `docs/formats/hint8.md`).
//
// NON-NEGOTIABLE NUMERICS CONTRACT:
// - Compile with strict IEEE-754 math (NEVER `--use_fast_math`).
// - Use exact hex constants from `hint-v2.md` / `formula_lut.py`.
// - All decoded levels are exact `int8_t` in `[-127, 127]` with 0 mismatches across
//   all 30,848 (selector, code) pairs (HINT2: 128, HINT3: 2,048, HINT4: 4,096,
//   HINT5: 8,192, HINT6: 16,384).

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace qwen4_hint {

// Exact `hint8.md` binary32 constants.
constexpr uint32_t kH256InvSqrtBits = 0x3D800000u;  // 1.0f / 16.0f = 0.0625f
constexpr uint32_t kScaleFloorBits  = 0x1E3CE508u;  // 1e-20f

// ----------------------------------------------------------------------------
// Portable strict-IEEE scalar helpers (SM75+ device & host).
// ----------------------------------------------------------------------------

__device__ __host__ __forceinline__ float uint_bits_to_f32(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

__device__ __host__ __forceinline__ uint32_t f32_to_uint_bits(float f) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(f);
#else
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

__device__ __host__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return uint_bits_to_f32(static_cast<uint32_t>(b) << 16);
}

__device__ __host__ __forceinline__ uint16_t f32_to_bf16_bits_rne(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
#else
    uint32_t u = f32_to_uint_bits(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
#endif
}

__device__ __host__ __forceinline__ float half_bits_to_f32(uint16_t bits16) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(bits16));
#else
    uint32_t sign = (static_cast<uint32_t>(bits16) & 0x8000u) << 16;
    uint32_t exp  = (static_cast<uint32_t>(bits16) >> 10) & 0x1Fu;
    uint32_t frac = static_cast<uint32_t>(bits16) & 0x03FFu;
    uint32_t out_bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            out_bits = sign;
        } else {
            // Subnormal half -> normal f32
            exp = 1;
            while ((frac & 0x0400u) == 0) {
                frac <<= 1;
                exp -= 1;
            }
            frac &= 0x03FFu;
            out_bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        out_bits = sign | 0x7F800000u | (frac << 13);
    } else {
        out_bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return uint_bits_to_f32(out_bits);
#endif
}

__device__ __forceinline__ float ieee_mul_rn(float a, float b) {
    return __fmul_rn(a, b);
}

__device__ __forceinline__ float ieee_div_rn(float a, float b) {
    return __fdiv_rn(a, b);
}

template <typename OutT>
__device__ __forceinline__ OutT convert_out_rn(float x);

template <>
__device__ __forceinline__ float convert_out_rn<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ __nv_bfloat16 convert_out_rn<__nv_bfloat16>(float x) {
    return __ushort_as_bfloat16(f32_to_bf16_bits_rne(x));
}

// ----------------------------------------------------------------------------
// Canonical width-parameterized HINT2–HINT8 v2 constants (`formula_lut.py`).
// ----------------------------------------------------------------------------

template <int Bits>
struct HintV2Params;

template <>
struct HintV2Params<2> {
    static constexpr int bits = 2;
    static constexpr uint32_t step = 1792u;
    static constexpr uint32_t off = 1536u;
    static constexpr uint32_t b = 3u;
    static constexpr uint32_t ns = 4u;
    static constexpr uint32_t nd = 8u;
    static constexpr uint32_t group_size = 8u;
    static constexpr uint32_t groups_per_block = 32u;
    static constexpr uint32_t code_bytes_per_block = 64u;
    static constexpr uint32_t mscales_bytes_per_block = 20u;
    static constexpr uint32_t mag_mask = 1u;
    static constexpr uint32_t sign_shift = 1u;
    static constexpr uint32_t sel_m_mask = 3u;
    static constexpr uint32_t sel_k_shift = 2u;
    static constexpr float k_scale = 0x1.77b426p+15f;
    static constexpr float k_shift = 0x1.623c24p+2f;
};

template <>
struct HintV2Params<3> {
    static constexpr int bits = 3;
    static constexpr uint32_t step = 672u;
    static constexpr uint32_t off = 320u;
    static constexpr uint32_t b = 10u;
    static constexpr uint32_t ns = 16u;
    static constexpr uint32_t nd = 16u;
    static constexpr uint32_t group_size = 16u;
    static constexpr uint32_t groups_per_block = 16u;
    static constexpr uint32_t code_bytes_per_block = 96u;
    static constexpr uint32_t mscales_bytes_per_block = 16u;
    static constexpr uint32_t mag_mask = 3u;
    static constexpr uint32_t sign_shift = 2u;
    static constexpr uint32_t sel_m_mask = 15u;
    static constexpr uint32_t sel_k_shift = 4u;
    static constexpr float k_scale = 0x1.9225a0p+14f;
    static constexpr float k_shift = 0x1.be8cfap+0f;
};

template <>
struct HintV2Params<4> {
    static constexpr int bits = 4;
    static constexpr uint32_t step = 384u;
    static constexpr uint32_t off = 192u;
    static constexpr uint32_t b = 13u;
    static constexpr uint32_t ns = 16u;
    static constexpr uint32_t nd = 16u;
    static constexpr uint32_t group_size = 16u;
    static constexpr uint32_t groups_per_block = 16u;
    static constexpr uint32_t code_bytes_per_block = 128u;
    static constexpr uint32_t mscales_bytes_per_block = 16u;
    static constexpr uint32_t mag_mask = 7u;
    static constexpr uint32_t sign_shift = 3u;
    static constexpr uint32_t sel_m_mask = 15u;
    static constexpr uint32_t sel_k_shift = 4u;
    static constexpr float k_scale = 0x1.0f06b0p+14f;
    static constexpr float k_shift = 0x1.4a1c1ep+0f;
};

template <>
struct HintV2Params<5> {
    static constexpr int bits = 5;
    static constexpr uint32_t step = 212u;
    static constexpr uint32_t off = 80u;
    static constexpr uint32_t b = 17u;
    static constexpr uint32_t ns = 16u;
    static constexpr uint32_t nd = 16u;
    static constexpr uint32_t group_size = 16u;
    static constexpr uint32_t groups_per_block = 16u;
    static constexpr uint32_t code_bytes_per_block = 160u;
    static constexpr uint32_t mscales_bytes_per_block = 16u;
    static constexpr uint32_t mag_mask = 15u;
    static constexpr uint32_t sign_shift = 4u;
    static constexpr uint32_t sel_m_mask = 15u;
    static constexpr uint32_t sel_k_shift = 4u;
    static constexpr float k_scale = 0x1.7e9caap+13f;
    static constexpr float k_shift = 0x1.cfb9c8p-1f;
};

template <>
struct HintV2Params<6> {
    static constexpr int bits = 6;
    static constexpr uint32_t step = 104u;
    static constexpr uint32_t off = 40u;
    static constexpr uint32_t b = 18u;
    static constexpr uint32_t ns = 16u;
    static constexpr uint32_t nd = 16u;
    static constexpr uint32_t group_size = 16u;
    static constexpr uint32_t groups_per_block = 16u;
    static constexpr uint32_t code_bytes_per_block = 192u;
    static constexpr uint32_t mscales_bytes_per_block = 16u;
    static constexpr uint32_t mag_mask = 31u;
    static constexpr uint32_t sign_shift = 5u;
    static constexpr uint32_t sel_m_mask = 15u;
    static constexpr uint32_t sel_k_shift = 4u;
    static constexpr float k_scale = 0x1.7f7e50p+13f;
    static constexpr float k_shift = 0x1.4099bap-1f;
};

template <>
struct HintV2Params<8> {
    static constexpr int bits = 8;
    static constexpr uint32_t group_size = 256u;
    static constexpr uint32_t groups_per_block = 1u;
    static constexpr uint32_t code_bytes_per_block = 256u;
    static constexpr uint32_t mscales_bytes_per_block = 0u;
};

// ----------------------------------------------------------------------------
// Zero-LUT level decoder (`decode_sd` + `decode_level_sd` + `decode_level`).
// ----------------------------------------------------------------------------

template <int Bits>
__device__ __host__ __forceinline__ void decode_sd(uint32_t sel, float& s, float& d) {
    using P = HintV2Params<Bits>;
    const uint32_t m = sel & P::sel_m_mask;
    const uint32_t k = sel >> P::sel_k_shift;
    s = static_cast<float>(m + P::b) * P::k_scale;
    constexpr float d_step = 2.0f * P::k_shift;
    constexpr float d_base = -static_cast<float>(P::nd - 1u) * P::k_shift;
    d = fmaf(static_cast<float>(k), d_step, d_base);
}

template <int Bits>
__device__ __host__ __forceinline__ int8_t decode_level_sd(uint32_t code, float s, float d) {
    using P = HintV2Params<Bits>;
    const uint32_t t = code & P::mag_mask;
    const uint32_t sign = ((code >> P::sign_shift) & 1u) << 15;
    const uint16_t bits16 = static_cast<uint16_t>((t * P::step + P::off) | sign);
    const float h = half_bits_to_f32(bits16);
    const float v = fmaf(h, s, d);
#ifdef __CUDA_ARCH__
    return static_cast<int8_t>(__float2int_rn(v));
#else
    return static_cast<int8_t>(lrintf(v));
#endif
}

template <int Bits>
__device__ __host__ __forceinline__ int8_t decode_level(uint32_t code, uint32_t sel) {
    float s, d;
    decode_sd<Bits>(sel, s, d);
    return decode_level_sd<Bits>(code, s, d);
}

// ----------------------------------------------------------------------------
// Selector unpacker for HINT2 G8 20-byte split-plane (`pack_mscales_g8_m5`).
// ----------------------------------------------------------------------------
// Layout per 256-weight block (32 G8 groups g8 in 0..31):
//   bytes [0..16):  32 x 4-bit low nibbles (even g8 low nibble, odd g8 high nibble)
//   bytes [16..20): 32 x 1-bit top shift bit (u32 LE bitmask; bit g8 = group g8)

__device__ __host__ __forceinline__ uint32_t unpack_g8_m5_sel(const uint8_t* mscales_blk, uint32_t g8) {
    const uint8_t lo_byte = mscales_blk[g8 >> 1];
    const uint32_t lo = ((g8 & 1u) == 0u) ? static_cast<uint32_t>(lo_byte & 0xFu)
                                          : static_cast<uint32_t>(lo_byte >> 4);
    const uint8_t hi_byte = mscales_blk[16u + (g8 >> 3)];
    const uint32_t hi = static_cast<uint32_t>((hi_byte >> (g8 & 7u)) & 1u);
    return lo | (hi << 4);
}

// Pack 4 int8 values into one int32 word for `__dp4a` / vectorized SMEM store.
__device__ __host__ __forceinline__ int32_t pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(a)) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
    return static_cast<int32_t>(u);
}

// ----------------------------------------------------------------------------
// Warp-cooperative / lane-strided `b256-plane` 8-weight unpacker (`g8 in 0..31`).
// ----------------------------------------------------------------------------
// Unpacks weights `[g8 * 8 .. g8 * 8 + 7]` of a 256-weight block directly into
// two `int32_t` (`2 x int8x4`) words (`w0` = weights 0..3, `w1` = weights 4..7).
//
// Exploits the intentional middle-byte swap in the 2-bit plane (`block_lut.py`):
//   For G16 group `g = g8 >> 1`, `half = g8 & 1`:
//     byte `4*g + half`     holds weights `[half*8 + 0 .. half*8 + 3]`
//     byte `4*g + 2 + half` holds weights `[half*8 + 4 .. half*8 + 7]`
//   For 4-bit plane:
//     bytes `8*g + 4*half .. +3` hold weights `[half*8 + 0 .. half*8 + 7]` (even lo, odd hi)
//   For 1-bit plane:
//     byte  `2*g + half`    holds bits `0..7` for weights `[half*8 + 0 .. half*8 + 7]`

template <int Bits>
__device__ __host__ __forceinline__ void unpack_group8_i32x2(
    const uint8_t* codes_blk,
    const uint8_t* mscales_blk,
    uint32_t g8,
    int32_t& w0,
    int32_t& w1
) {
    const uint32_t g = g8 >> 1;
    const uint32_t half = g8 & 1u;

    if constexpr (Bits == 8) {
#ifdef __CUDA_ARCH__
        const int2 v = *reinterpret_cast<const int2*>(codes_blk + g8 * 8u);
        w0 = v.x;
        w1 = v.y;
#else
        const int8_t* p = reinterpret_cast<const int8_t*>(codes_blk) + g8 * 8u;
        w0 = pack_i8x4(p[0], p[1], p[2], p[3]);
        w1 = pack_i8x4(p[4], p[5], p[6], p[7]);
#endif
        return;
    } else if constexpr (Bits == 2) {
        const uint32_t sel = unpack_g8_m5_sel(mscales_blk, g8);
        float s, d;
        decode_sd<2>(sel, s, d);
        const uint8_t b0 = codes_blk[4u * g + half];
        const uint8_t b1 = codes_blk[4u * g + 2u + half];
        w0 = pack_i8x4(
            decode_level_sd<2>((b0 >> 0) & 3u, s, d),
            decode_level_sd<2>((b0 >> 2) & 3u, s, d),
            decode_level_sd<2>((b0 >> 4) & 3u, s, d),
            decode_level_sd<2>((b0 >> 6) & 3u, s, d)
        );
        w1 = pack_i8x4(
            decode_level_sd<2>((b1 >> 0) & 3u, s, d),
            decode_level_sd<2>((b1 >> 2) & 3u, s, d),
            decode_level_sd<2>((b1 >> 4) & 3u, s, d),
            decode_level_sd<2>((b1 >> 6) & 3u, s, d)
        );
    } else if constexpr (Bits == 3) {
        const uint32_t sel = static_cast<uint32_t>(mscales_blk[g]);
        float s, d;
        decode_sd<3>(sel, s, d);
        const uint8_t lo0 = codes_blk[4u * g + half];
        const uint8_t lo1 = codes_blk[4u * g + 2u + half];
        const uint8_t hi  = codes_blk[64u + 2u * g + half];
        w0 = pack_i8x4(
            decode_level_sd<3>(((lo0 >> 0) & 3u) | (((hi >> 0) & 1u) << 2), s, d),
            decode_level_sd<3>(((lo0 >> 2) & 3u) | (((hi >> 1) & 1u) << 2), s, d),
            decode_level_sd<3>(((lo0 >> 4) & 3u) | (((hi >> 2) & 1u) << 2), s, d),
            decode_level_sd<3>(((lo0 >> 6) & 3u) | (((hi >> 3) & 1u) << 2), s, d)
        );
        w1 = pack_i8x4(
            decode_level_sd<3>(((lo1 >> 0) & 3u) | (((hi >> 4) & 1u) << 2), s, d),
            decode_level_sd<3>(((lo1 >> 2) & 3u) | (((hi >> 5) & 1u) << 2), s, d),
            decode_level_sd<3>(((lo1 >> 4) & 3u) | (((hi >> 6) & 1u) << 2), s, d),
            decode_level_sd<3>(((lo1 >> 6) & 3u) | (((hi >> 7) & 1u) << 2), s, d)
        );
    } else if constexpr (Bits == 4) {
        const uint32_t sel = static_cast<uint32_t>(mscales_blk[g]);
        float s, d;
        decode_sd<4>(sel, s, d);
        const uint8_t* p = codes_blk + 8u * g + 4u * half;
        w0 = pack_i8x4(
            decode_level_sd<4>(p[0] & 0xFu, s, d),
            decode_level_sd<4>(p[0] >> 4,   s, d),
            decode_level_sd<4>(p[1] & 0xFu, s, d),
            decode_level_sd<4>(p[1] >> 4,   s, d)
        );
        w1 = pack_i8x4(
            decode_level_sd<4>(p[2] & 0xFu, s, d),
            decode_level_sd<4>(p[2] >> 4,   s, d),
            decode_level_sd<4>(p[3] & 0xFu, s, d),
            decode_level_sd<4>(p[3] >> 4,   s, d)
        );
    } else if constexpr (Bits == 5) {
        const uint32_t sel = static_cast<uint32_t>(mscales_blk[g]);
        float s, d;
        decode_sd<5>(sel, s, d);
        const uint8_t* p = codes_blk + 8u * g + 4u * half;
        const uint8_t hi = codes_blk[128u + 2u * g + half];
        w0 = pack_i8x4(
            decode_level_sd<5>((p[0] & 0xFu) | (((hi >> 0) & 1u) << 4), s, d),
            decode_level_sd<5>((p[0] >> 4)   | (((hi >> 1) & 1u) << 4), s, d),
            decode_level_sd<5>((p[1] & 0xFu) | (((hi >> 2) & 1u) << 4), s, d),
            decode_level_sd<5>((p[1] >> 4)   | (((hi >> 3) & 1u) << 4), s, d)
        );
        w1 = pack_i8x4(
            decode_level_sd<5>((p[2] & 0xFu) | (((hi >> 4) & 1u) << 4), s, d),
            decode_level_sd<5>((p[2] >> 4)   | (((hi >> 5) & 1u) << 4), s, d),
            decode_level_sd<5>((p[3] & 0xFu) | (((hi >> 6) & 1u) << 4), s, d),
            decode_level_sd<5>((p[3] >> 4)   | (((hi >> 7) & 1u) << 4), s, d)
        );
    } else if constexpr (Bits == 6) {
        const uint32_t sel = static_cast<uint32_t>(mscales_blk[g]);
        float s, d;
        decode_sd<6>(sel, s, d);
        const uint8_t* p = codes_blk + 8u * g + 4u * half;
        const uint8_t hi0 = codes_blk[128u + 4u * g + half];
        const uint8_t hi1 = codes_blk[128u + 4u * g + 2u + half];
        w0 = pack_i8x4(
            decode_level_sd<6>((p[0] & 0xFu) | (((hi0 >> 0) & 3u) << 4), s, d),
            decode_level_sd<6>((p[0] >> 4)   | (((hi0 >> 2) & 3u) << 4), s, d),
            decode_level_sd<6>((p[1] & 0xFu) | (((hi0 >> 4) & 3u) << 4), s, d),
            decode_level_sd<6>((p[1] >> 4)   | (((hi0 >> 6) & 3u) << 4), s, d)
        );
        w1 = pack_i8x4(
            decode_level_sd<6>((p[2] & 0xFu) | (((hi1 >> 0) & 3u) << 4), s, d),
            decode_level_sd<6>((p[2] >> 4)   | (((hi1 >> 2) & 3u) << 4), s, d),
            decode_level_sd<6>((p[3] & 0xFu) | (((hi1 >> 4) & 3u) << 4), s, d),
            decode_level_sd<6>((p[3] >> 4)   | (((hi1 >> 6) & 3u) << 4), s, d)
        );
    }
}

template <int Bits>
__device__ __host__ __forceinline__ void unpack_group16(
    const uint8_t* codes_blk,
    const uint8_t* mscales_blk,
    uint32_t g,
    int8_t out16[16]
) {
    int32_t words[4];
    unpack_group8_i32x2<Bits>(codes_blk, mscales_blk, 2u * g + 0u, words[0], words[1]);
    unpack_group8_i32x2<Bits>(codes_blk, mscales_blk, 2u * g + 1u, words[2], words[3]);
    int32_t* dst = reinterpret_cast<int32_t*>(out16);
    dst[0] = words[0];
    dst[1] = words[1];
    dst[2] = words[2];
    dst[3] = words[3];
}

template <int Bits>
__device__ __host__ __forceinline__ void unpack_block_256(
    const uint8_t* codes_blk,
    const uint8_t* mscales_blk,
    int8_t out_256[256]
) {
    for (uint32_t g = 0; g < 16u; ++g) {
        unpack_group16<Bits>(codes_blk, mscales_blk, g, out_256 + g * 16u);
    }
}

// ----------------------------------------------------------------------------
// Exact `splitmix64` sign flip and warp-register `H256` signed FWHT (`hint8.md`).
// ----------------------------------------------------------------------------

__device__ __host__ __forceinline__ float splitmix64_sign(uint32_t k) {
    uint64_t z = static_cast<uint64_t>(k) + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? -1.0f : 1.0f;
}

// Warp-cooperative H256 signed Walsh-Hadamard transform (32 lanes x 8 contiguous values).
// On entry: lane `l` holds `v[0..7]` corresponding to columns `blk_k0 + l*8 + 0..7`.
// On exit:  lane `l` holds the exact H256-transformed values scaled by `0x3D800000` (1/16).
__device__ __forceinline__ void fwht_h256_warp(float v[8], uint32_t blk_k0, uint32_t lane) {
    // 1. Exact splitmix64(k) sign flip.
    const uint32_t base_k = blk_k0 + lane * 8u;
    #pragma unroll
    for (uint32_t r = 0; r < 8u; ++r) {
        v[r] = v[r] * splitmix64_sign(base_k + r);
    }

    // 2. Butterfly stages j = 0, 1, 2 (in-register, zero shuffles).
    // Stage j = 0 (stride 1).
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float p = v[i];
        const float r = v[i + 1];
        v[i]     = p + r;
        v[i + 1] = p - r;
    }
    // Stage j = 1 (stride 2).
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float p0 = v[i],     r0 = v[i + 2];
        const float p1 = v[i + 1], r1 = v[i + 3];
        v[i]     = p0 + r0;
        v[i + 2] = p0 - r0;
        v[i + 1] = p1 + r1;
        v[i + 3] = p1 - r1;
    }
    // Stage j = 2 (stride 4).
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float p = v[i];
        const float r = v[i + 4];
        v[i]     = p + r;
        v[i + 4] = p - r;
    }

    // Stages j = 3, 4, 5, 6, 7 (strides 8, 16, 32, 64, 128 -> lane xor 1, 2, 4, 8, 16).
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        const bool is_hi = (lane & mask) != 0u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[r], mask);
            v[r] = is_hi ? (peer - v[r]) : (v[r] + peer);
        }
    }

    // 3. Multiply once after the last butterfly stage by exact `0x3D800000` (1/16).
    const float inv_sqrt_256 = uint_bits_to_f32(kH256InvSqrtBits);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        v[r] = ieee_mul_rn(v[r], inv_sqrt_256);
    }
}

// ----------------------------------------------------------------------------
// Zero-LUT `L4G16M8-B128F-V2` (76 B/row) PLE row decoder helper (`qwen4#327`).
// ----------------------------------------------------------------------------
// Row layout (128 values, no rotation):
//   bytes [0..64):  64 code bytes (even k low nibble, odd k high nibble)
//   bytes [64..72): 8 selector bytes (`uint8_t`, 1 per 16-value group)
//   bytes [72..76): f32 little-endian row scale

constexpr uint32_t kPleV2RowValues = 128u;
constexpr uint32_t kPleV2RowBytes  = 76u;

__device__ __host__ __forceinline__ float load_f32_unaligned_le(const uint8_t* p) {
    const uint32_t u = static_cast<uint32_t>(p[0]) |
                       (static_cast<uint32_t>(p[1]) << 8) |
                       (static_cast<uint32_t>(p[2]) << 16) |
                       (static_cast<uint32_t>(p[3]) << 24);
    return uint_bits_to_f32(u);
}

// Decodes 4 consecutive elements `[4*sub4 .. 4*sub4 + 3]` of a 76-byte `L4G16M8-B128F-V2` row
// (`sub4 in 0..31`; all 4 elements share one 16-value group `g = sub4 >> 2`).
__device__ __host__ __forceinline__ void decode_ple_v2_4(
    const uint8_t* row_bytes,
    uint32_t sub4,
    float row_scale,
    float out4[4]
) {
    const uint32_t g = sub4 >> 2;
    const uint32_t sel = static_cast<uint32_t>(row_bytes[64u + g]);
    float s, d;
    decode_sd<4>(sel, s, d);
    const uint8_t b0 = row_bytes[2u * sub4 + 0u];
    const uint8_t b1 = row_bytes[2u * sub4 + 1u];
    const int8_t q0 = decode_level_sd<4>(b0 & 0xFu, s, d);
    const int8_t q1 = decode_level_sd<4>(b0 >> 4,   s, d);
    const int8_t q2 = decode_level_sd<4>(b1 & 0xFu, s, d);
    const int8_t q3 = decode_level_sd<4>(b1 >> 4,   s, d);
#ifdef __CUDA_ARCH__
    out4[0] = ieee_mul_rn(row_scale, static_cast<float>(q0));
    out4[1] = ieee_mul_rn(row_scale, static_cast<float>(q1));
    out4[2] = ieee_mul_rn(row_scale, static_cast<float>(q2));
    out4[3] = ieee_mul_rn(row_scale, static_cast<float>(q3));
#else
    out4[0] = row_scale * static_cast<float>(q0);
    out4[1] = row_scale * static_cast<float>(q1);
    out4[2] = row_scale * static_cast<float>(q2);
    out4[3] = row_scale * static_cast<float>(q3);
#endif
}

// ----------------------------------------------------------------------------
// Shared strict-IEEE H256 signed FWHT + NaN-propagating INT8 quantizer helper.
// Single owner used by both `hint_fwht256_quant.cu` and `hint_ops.cu` (#358 B8/N2).
// ----------------------------------------------------------------------------

#ifdef __CUDACC__
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ float ieee_rsqrt_rn(float x) {
    return __fdiv_rn(1.0f, __fsqrt_rn(x));
}

__device__ __forceinline__ float max_nan_prop(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return (a > b) ? a : b;
}

__device__ __forceinline__ void fwht256_quant_warp_store(
    float v[8],
    uint32_t blk_k0,
    uint32_t lane,
    int8_t* __restrict__ x_q_dst,
    float* __restrict__ x_s_bm_dst,
    float* __restrict__ x_s_rm_dst
) {
    fwht_h256_warp(v, blk_k0, lane);

    float amax = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        amax = max_nan_prop(amax, fabsf(v[r]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = max_nan_prop(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    const float floor_s = uint_bits_to_f32(kScaleFloorBits);
    const float s = max_nan_prop(ieee_div_rn(amax, 127.0f), floor_s);
    const float inv = ieee_div_rn(1.0f, s);

    int8_t q[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int32_t qi = __float2int_rn(ieee_mul_rn(v[r], inv));
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        q[r] = static_cast<int8_t>(qi);
    }

    int2 packed;
    packed.x = pack_i8x4(q[0], q[1], q[2], q[3]);
    packed.y = pack_i8x4(q[4], q[5], q[6], q[7]);
    *reinterpret_cast<int2*>(x_q_dst) = packed;

    if (lane == 0u) {
        if (x_s_bm_dst != nullptr) *x_s_bm_dst = s;
        if (x_s_rm_dst != nullptr) *x_s_rm_dst = s;
    }
}
#endif

// ----------------------------------------------------------------------------
// Optional SM80+ / Blackwell PTX INT8 MMA helper (`mma.sync.aligned.m16n8k32`).
// ----------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const int32_t c[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}
#endif

// ----------------------------------------------------------------------------
// Precomputed exact HINT4 (Bits==4) 256x16 int8 LUT (4x uint32 per selector).
// Verified bit-exact against `decode_sd<4>` + `decode_level_sd<4>`.
// ----------------------------------------------------------------------------
#ifdef __CUDACC__
static __device__ const uint4 kHint4Lut[256] = {
    {0xfffaf4efu, 0x1f140a04u, 0xdbe0e5eau, 0xbbc5cfd5u},
    {0x00fbf5efu, 0x22170c06u, 0xd9dfe4eau, 0xb7c2cdd4u},
    {0x02fcf6f0u, 0x261a0e07u, 0xd8dee4eau, 0xb3bfcbd2u},
    {0x03fdf6f0u, 0x2a1d1109u, 0xd6dde3e9u, 0xafbcc9d0u},
    {0x04fef7f0u, 0x2e20130bu, 0xd5dce3e9u, 0xabb9c6ceu},
    {0x06fff7f0u, 0x3223150du, 0xd4dbe2e9u, 0xa8b6c4ccu},
    {0x0700f8f0u, 0x3626170fu, 0xd2dae1e9u, 0xa4b3c2cbu},
    {0x0801f9f1u, 0x392a1a10u, 0xd1d9e1e9u, 0xa0b0c0c9u},
    {0x0a02f9f1u, 0x3d2d1c12u, 0xcfd8e0e8u, 0x9cadbdc7u},
    {0x0b02faf1u, 0x41301e14u, 0xced7e0e8u, 0x98aabbc5u},
    {0x0d03faf1u, 0x45332016u, 0xcdd6dfe8u, 0x94a7b9c4u},
    {0x0e04fbf1u, 0x49362318u, 0xcbd5dee8u, 0x91a4b7c2u},
    {0x0f05fcf2u, 0x4d392519u, 0xcad4dee8u, 0x8da1b4c0u},
    {0x1106fcf2u, 0x503c271bu, 0xc9d3dde7u, 0x899eb2beu},
    {0x1207fdf2u, 0x543f291du, 0xc7d2dde7u, 0x859ab0bcu},
    {0x1408fdf2u, 0x58422c1fu, 0xc6d1dce7u, 0x8197aebbu},
    {0x01fcf7f2u, 0x21170c06u, 0xdde2e7edu, 0xbdc8d2d8u},
    {0x03fdf8f2u, 0x251a0f08u, 0xdce1e7ecu, 0xbac5d0d6u},
    {0x04fef8f2u, 0x291d110au, 0xdae0e6ecu, 0xb6c2cdd4u},
    {0x05fff9f2u, 0x2d20130cu, 0xd9dfe6ecu, 0xb2bfcbd3u},
    {0x0700f9f3u, 0x3023150eu, 0xd8dee5ecu, 0xaebbc9d1u},
    {0x0801faf3u, 0x3426180fu, 0xd6dde5ecu, 0xaab8c7cfu},
    {0x0a02fbf3u, 0x38291a11u, 0xd5dce4ebu, 0xa6b5c4cdu},
    {0x0b03fbf3u, 0x3c2c1c13u, 0xd3dbe3ebu, 0xa2b2c2ccu},
    {0x0c04fcf3u, 0x402f1e15u, 0xd2dae3ebu, 0x9fafc0cau},
    {0x0e05fcf4u, 0x44322117u, 0xd1d9e2ebu, 0x9bacbec8u},
    {0x0f06fdf4u, 0x48352318u, 0xcfd8e2ebu, 0x97a9bbc6u},
    {0x1107fef4u, 0x4b38251au, 0xced7e1eau, 0x93a6b9c4u},
    {0x1208fef4u, 0x4f3b271cu, 0xccd6e0eau, 0x8fa3b7c3u},
    {0x1309fff4u, 0x533e2a1eu, 0xcbd5e0eau, 0x8ba0b5c1u},
    {0x150afff5u, 0x57412c1fu, 0xcad4dfeau, 0x889db2bfu},
    {0x160b00f5u, 0x5b442e21u, 0xc8d3dfeau, 0x849ab0bdu},
    {0x04fffaf4u, 0x24190f09u, 0xe0e5eaefu, 0xc0cad5dbu},
    {0x0500faf5u, 0x281c110bu, 0xdee4e9efu, 0xbcc7d2d9u},
    {0x0701fbf5u, 0x2b1f140du, 0xdde3e9efu, 0xb8c4d0d7u},
    {0x0802fbf5u, 0x2f23160eu, 0xdce2e8efu, 0xb4c1ced5u},
    {0x0903fcf5u, 0x33261810u, 0xdae1e8eeu, 0xb1beccd3u},
    {0x0b04fdf5u, 0x37291a12u, 0xd9e0e7eeu, 0xadbbc9d2u},
    {0x0c05fdf6u, 0x3b2c1d14u, 0xd7dfe7eeu, 0xa9b8c7d0u},
    {0x0e06fef6u, 0x3f2f1f16u, 0xd6dee6eeu, 0xa5b5c5ceu},
    {0x0f07fef6u, 0x42322117u, 0xd5dde5eeu, 0xa1b2c3ccu},
    {0x1008fff6u, 0x46352319u, 0xd3dce5edu, 0x9dafc0cbu},
    {0x120900f6u, 0x4a38261bu, 0xd2dbe4edu, 0x9aacbec9u},
    {0x130a00f7u, 0x4e3b281du, 0xd0dae4edu, 0x96a9bcc7u},
    {0x150b01f7u, 0x523e2a1eu, 0xcfd9e3edu, 0x92a6bac5u},
    {0x160c01f7u, 0x56412c20u, 0xced8e2edu, 0x8ea3b7c3u},
    {0x170d02f7u, 0x59442f22u, 0xccd7e2ecu, 0x8aa0b5c2u},
    {0x190e02f7u, 0x5d473124u, 0xcbd6e1ecu, 0x869db3c0u},
    {0x0601fcf7u, 0x261c120cu, 0xe2e7edf2u, 0xc3cdd7ddu},
    {0x0802fdf7u, 0x2a1f140du, 0xe1e6ecf2u, 0xbfcad5dbu},
    {0x0903fdf7u, 0x2e22160fu, 0xe0e6ebf1u, 0xbbc7d3dau},
    {0x0b04fef8u, 0x32251811u, 0xdee5ebf1u, 0xb7c4d0d8u},
    {0x0c05fff8u, 0x36281b13u, 0xdde4eaf1u, 0xb3c1ced6u},
    {0x0d06fff8u, 0x392b1d15u, 0xdbe3eaf1u, 0xafbeccd4u},
    {0x0f0700f8u, 0x3d2e1f16u, 0xdae2e9f1u, 0xabbbcad2u},
    {0x100800f8u, 0x41312118u, 0xd9e1e8f0u, 0xa8b8c7d1u},
    {0x120901f9u, 0x4534241au, 0xd7e0e8f0u, 0xa4b4c5cfu},
    {0x130a01f9u, 0x4937261cu, 0xd6dfe7f0u, 0xa0b1c3cdu},
    {0x140b02f9u, 0x4d3a281du, 0xd4dee7f0u, 0x9caec1cbu},
    {0x160c03f9u, 0x513d2a1fu, 0xd3dde6f0u, 0x98abbecau},
    {0x170d03f9u, 0x54402d21u, 0xd2dce6efu, 0x94a8bcc8u},
    {0x190e04fau, 0x58442f23u, 0xd0dbe5efu, 0x91a5bac6u},
    {0x1a0f04fau, 0x5c473125u, 0xcfdae4efu, 0x8da2b8c4u},
    {0x1b1005fau, 0x604a3326u, 0xcdd9e4efu, 0x899fb5c2u},
    {0x0904fffau, 0x291f140eu, 0xe5eaeff4u, 0xc5cfdae0u},
    {0x0a05fffau, 0x2d221610u, 0xe4e9eff4u, 0xc1ccd7deu},
    {0x0c0600fau, 0x31251912u, 0xe2e8eef4u, 0xbdc9d5dcu},
    {0x0d0701fau, 0x34281b14u, 0xe1e7edf4u, 0xbac6d3dau},
    {0x0f0801fau, 0x382b1d15u, 0xdfe6edf4u, 0xb6c3d1d9u},
    {0x100902fbu, 0x3c2e1f17u, 0xdee5ecf3u, 0xb2c0ced7u},
    {0x110a02fbu, 0x40312219u, 0xdde4ecf3u, 0xaebdccd5u},
    {0x130b03fbu, 0x4434241bu, 0xdbe3ebf3u, 0xaabacad3u},
    {0x140c03fbu, 0x4837261cu, 0xdae2eaf3u, 0xa6b7c8d1u},
    {0x160d04fbu, 0x4b3a281eu, 0xd8e1eaf3u, 0xa3b4c5d0u},
    {0x170e05fcu, 0x4f3d2b20u, 0xd7e0e9f2u, 0x9fb1c3ceu},
    {0x180f05fcu, 0x53402d22u, 0xd6dfe9f2u, 0x9baec1ccu},
    {0x1a1006fcu, 0x57432f24u, 0xd4dee8f2u, 0x97abbfcau},
    {0x1b1106fcu, 0x5b463125u, 0xd3dde7f2u, 0x93a8bcc9u},
    {0x1c1207fcu, 0x5f493427u, 0xd1dce7f2u, 0x8fa5bac7u},
    {0x1e1308fdu, 0x624c3629u, 0xd0dbe6f1u, 0x8ca2b8c5u},
    {0x0c0601fcu, 0x2b211711u, 0xe7edf2f7u, 0xc8d2dce2u},
    {0x0d0702fcu, 0x2f241913u, 0xe6ecf1f7u, 0xc4cfdae1u},
    {0x0e0802fdu, 0x33271b14u, 0xe5ebf1f7u, 0xc0ccd8dfu},
    {0x100903fdu, 0x372a1e16u, 0xe3eaf0f6u, 0xbcc9d6ddu},
    {0x110a04fdu, 0x3b2d2018u, 0xe2e9eff6u, 0xb8c6d3dbu},
    {0x130b04fdu, 0x3f30221au, 0xe1e8eff6u, 0xb4c3d1d9u},
    {0x140c05fdu, 0x4233241bu, 0xdfe7eef6u, 0xb1c0cfd8u},
    {0x150d05feu, 0x4636271du, 0xdee6eef6u, 0xadbdcdd6u},
    {0x170e06feu, 0x4a39291fu, 0xdce5edf5u, 0xa9bacad4u},
    {0x180f07feu, 0x4e3d2b21u, 0xdbe4ecf5u, 0xa5b7c8d2u},
    {0x1a1007feu, 0x52402d23u, 0xdae3ecf5u, 0xa1b4c6d0u},
    {0x1b1108feu, 0x56433024u, 0xd8e2ebf5u, 0x9db1c4cfu},
    {0x1c1208ffu, 0x59463226u, 0xd7e1ebf5u, 0x9aadc1cdu},
    {0x1e1309ffu, 0x5d493428u, 0xd5e0eaf4u, 0x96aabfcbu},
    {0x1f140affu, 0x614c362au, 0xd4dfe9f4u, 0x92a7bdc9u},
    {0x20150affu, 0x654f392cu, 0xd3dee9f4u, 0x8ea4bbc8u},
    {0x0e0904ffu, 0x2e241913u, 0xeaeff4fau, 0xcad5dfe5u},
    {0x100a04ffu, 0x32271c15u, 0xe9eef4f9u, 0xc6d2dde3u},
    {0x110b05ffu, 0x362a1e17u, 0xe7edf3f9u, 0xc3cedae1u},
    {0x120c06ffu, 0x3a2d2019u, 0xe6ecf3f9u, 0xbfcbd8e0u},
    {0x140d0600u, 0x3d30221bu, 0xe5ebf2f9u, 0xbbc8d6deu},
    {0x150e0700u, 0x4133251cu, 0xe3eaf1f9u, 0xb7c5d4dcu},
    {0x170f0700u, 0x4536271eu, 0xe2e9f1f8u, 0xb3c2d1dau},
    {0x18100800u, 0x49392920u, 0xe0e8f0f8u, 0xafbfcfd8u},
    {0x19110900u, 0x4d3c2b22u, 0xdfe7f0f8u, 0xacbccdd7u},
    {0x1b120900u, 0x513f2e23u, 0xdee6eff8u, 0xa8b9cbd5u},
    {0x1c130a01u, 0x54423025u, 0xdce5eef8u, 0xa4b6c8d3u},
    {0x1d140a01u, 0x58453227u, 0xdbe4eef7u, 0xa0b3c6d1u},
    {0x1f150b01u, 0x5c483429u, 0xd9e3edf7u, 0x9cb0c4cfu},
    {0x20160c01u, 0x604b372bu, 0xd8e2edf7u, 0x98adc2ceu},
    {0x22170c01u, 0x644e392cu, 0xd7e1ecf7u, 0x95aabfccu},
    {0x23180d02u, 0x68513b2eu, 0xd5e0ebf7u, 0x91a7bdcau},
    {0x110c0601u, 0x31261c16u, 0xedf2f7fcu, 0xcdd7e1e7u},
    {0x120d0701u, 0x34291e18u, 0xebf1f6fcu, 0xc9d4dfe6u},
    {0x140e0802u, 0x382c201au, 0xeaf0f6fcu, 0xc5d1dde4u},
    {0x150f0802u, 0x3c2f231bu, 0xe8eff5fcu, 0xc1cedbe2u},
    {0x16100902u, 0x4032251du, 0xe7eef5fbu, 0xbdcbd8e0u},
    {0x18110902u, 0x4435271fu, 0xe6edf4fbu, 0xbac8d6dfu},
    {0x19120a02u, 0x48392921u, 0xe4ecf3fbu, 0xb6c5d4ddu},
    {0x1b130b03u, 0x4b3c2c22u, 0xe3ebf3fbu, 0xb2c2d2dbu},
    {0x1c140b03u, 0x4f3f2e24u, 0xe2eaf2fbu, 0xaebfcfd9u},
    {0x1d150c03u, 0x53423026u, 0xe0e9f2fau, 0xaabccdd7u},
    {0x1f160c03u, 0x57453228u, 0xdfe8f1fau, 0xa6b9cbd6u},
    {0x20170d03u, 0x5b48352au, 0xdde7f0fau, 0xa3b6c9d4u},
    {0x21180e04u, 0x5f4b372bu, 0xdce6f0fau, 0x9fb3c6d2u},
    {0x23190e04u, 0x624e392du, 0xdbe5effau, 0x9bb0c4d0u},
    {0x241a0f04u, 0x66513b2fu, 0xd9e4eff9u, 0x97adc2ceu},
    {0x261b0f04u, 0x6a543e31u, 0xd8e3eef9u, 0x93a9c0cdu},
    {0x130e0904u, 0x33291f19u, 0xeff4faffu, 0xcfdae4eau},
    {0x150f0a04u, 0x372c211au, 0xeef3f9ffu, 0xccd7e2e8u},
    {0x16100a04u, 0x3b2f231cu, 0xecf2f8feu, 0xc8d4e0e6u},
    {0x18110b04u, 0x3f32251eu, 0xebf1f8feu, 0xc4d1dde5u},
    {0x19120b05u, 0x43352820u, 0xeaf0f7feu, 0xc0cedbe3u},
    {0x1a130c05u, 0x46382a21u, 0xe8eff7feu, 0xbccbd9e1u},
    {0x1c140d05u, 0x4a3b2c23u, 0xe7eef6feu, 0xb8c7d7dfu},
    {0x1d150d05u, 0x4e3e2e25u, 0xe5edf5fdu, 0xb5c4d4deu},
    {0x1e160e05u, 0x52413127u, 0xe4ecf5fdu, 0xb1c1d2dcu},
    {0x20170e06u, 0x56443329u, 0xe3ebf4fdu, 0xadbed0dau},
    {0x21180f06u, 0x5a47352au, 0xe1eaf4fdu, 0xa9bbced8u},
    {0x23191006u, 0x5d4a372cu, 0xe0e9f3fdu, 0xa5b8cbd6u},
    {0x241a1006u, 0x614d3a2eu, 0xdfe8f2fcu, 0xa1b5c9d5u},
    {0x251b1106u, 0x65503c30u, 0xdde7f2fcu, 0x9eb2c7d3u},
    {0x271c1107u, 0x69533e32u, 0xdce6f1fcu, 0x9aafc5d1u},
    {0x281d1207u, 0x6d574033u, 0xdae5f1fcu, 0x96acc2cfu},
    {0x16110c06u, 0x362b211bu, 0xf2f7fc01u, 0xd2dce7edu},
    {0x17120c07u, 0x3a2e231du, 0xf0f6fc01u, 0xced9e4ebu},
    {0x19130d07u, 0x3d32261fu, 0xeff5fb01u, 0xcad6e2e9u},
    {0x1a140d07u, 0x41352820u, 0xeef4fa01u, 0xc6d3e0e7u},
    {0x1b150e07u, 0x45382a22u, 0xecf3fa00u, 0xc3d0dee5u},
    {0x1d160f07u, 0x493b2c24u, 0xebf2f900u, 0xbfcddbe4u},
    {0x1e170f08u, 0x4d3e2f26u, 0xe9f1f900u, 0xbbcad9e2u},
    {0x20181008u, 0x51413128u, 0xe8f0f800u, 0xb7c7d7e0u},
    {0x21191008u, 0x54443329u, 0xe7eff700u, 0xb3c4d5deu},
    {0x221a1108u, 0x5847352bu, 0xe5eef700u, 0xafc1d2ddu},
    {0x241b1208u, 0x5c4a382du, 0xe4edf6ffu, 0xacbed0dbu},
    {0x251c1209u, 0x604d3a2fu, 0xe3ecf6ffu, 0xa8bbced9u},
    {0x271d1309u, 0x64503c31u, 0xe1ebf5ffu, 0xa4b8ccd7u},
    {0x281e1309u, 0x68533e32u, 0xe0eaf4ffu, 0xa0b5c9d5u},
    {0x291f1409u, 0x6b564134u, 0xdee9f4ffu, 0x9cb2c7d4u},
    {0x2b201509u, 0x6f594336u, 0xdde8f3feu, 0x98afc5d2u},
    {0x19130e09u, 0x382e241eu, 0xf4faff04u, 0xd5dfe9efu},
    {0x1a140f09u, 0x3c31261fu, 0xf3f9fe04u, 0xd1dce7edu},
    {0x1b150f09u, 0x40342821u, 0xf2f8fe03u, 0xcdd9e5ecu},
    {0x1d16100au, 0x44372a23u, 0xf0f7fd03u, 0xc9d6e2eau},
    {0x1e17110au, 0x483a2d25u, 0xeff6fc03u, 0xc5d3e0e8u},
    {0x1f18110au, 0x4c3d2f27u, 0xedf5fc03u, 0xc1d0dee6u},
    {0x2119120au, 0x4f403128u, 0xecf4fb03u, 0xbecddce5u},
    {0x221a120au, 0x5343332au, 0xebf3fb02u, 0xbacad9e3u},
    {0x241b130bu, 0x5746362cu, 0xe9f2fa02u, 0xb6c7d7e1u},
    {0x251c140bu, 0x5b49382eu, 0xe8f1f902u, 0xb2c3d5dfu},
    {0x261d140bu, 0x5f4c3a30u, 0xe6f0f902u, 0xaec0d3ddu},
    {0x281e150bu, 0x634f3c31u, 0xe5eff802u, 0xaabdd0dcu},
    {0x291f150bu, 0x66533f33u, 0xe4eef801u, 0xa7bacedau},
    {0x2b20160cu, 0x6a564135u, 0xe2edf701u, 0xa3b7ccd8u},
    {0x2c21170cu, 0x6e594337u, 0xe1ecf601u, 0x9fb4cad6u},
    {0x2d22170cu, 0x725c4538u, 0xe0ebf601u, 0x9bb1c7d4u},
    {0x1b16110cu, 0x3b312620u, 0xf7fc0106u, 0xd7e1ecf2u},
    {0x1c17110cu, 0x3f342922u, 0xf6fb0106u, 0xd3deeaf0u},
    {0x1e18120cu, 0x43372b24u, 0xf4fa0006u, 0xcfdbe7eeu},
    {0x1f19130cu, 0x463a2d26u, 0xf3f9ff06u, 0xccd8e5ecu},
    {0x211a130cu, 0x4a3d2f27u, 0xf1f8ff06u, 0xc8d5e3ebu},
    {0x221b140du, 0x4e403229u, 0xf0f7fe05u, 0xc4d2e1e9u},
    {0x231c140du, 0x5243342bu, 0xeff6fe05u, 0xc0cfdee7u},
    {0x251d150du, 0x5646362du, 0xedf5fd05u, 0xbcccdce5u},
    {0x261e160du, 0x5a49382fu, 0xecf4fd05u, 0xb8c9dae4u},
    {0x281f160du, 0x5d4c3b30u, 0xeaf3fc05u, 0xb5c6d8e2u},
    {0x2920170eu, 0x614f3d32u, 0xe9f2fb04u, 0xb1c3d5e0u},
    {0x2a21170eu, 0x65523f34u, 0xe8f1fb04u, 0xadc0d3deu},
    {0x2c22180eu, 0x69554136u, 0xe6f0fa04u, 0xa9bdd1dcu},
    {0x2d23190eu, 0x6d584437u, 0xe5effa04u, 0xa5bacfdbu},
    {0x2f24190eu, 0x715b4639u, 0xe4eef904u, 0xa1b7ccd9u},
    {0x30251a0fu, 0x745e483bu, 0xe2edf803u, 0x9eb4cad7u},
    {0x1e19130eu, 0x3d332923u, 0xfaff0409u, 0xdae4eef4u},
    {0x1f1a140eu, 0x41362b25u, 0xf8fe0309u, 0xd6e1ecf3u},
    {0x201a150fu, 0x45392d26u, 0xf7fd0309u, 0xd2deeaf1u},
    {0x221b150fu, 0x493c3028u, 0xf5fc0208u, 0xcedbe8efu},
    {0x231c160fu, 0x4d3f322au, 0xf4fb0108u, 0xcad8e5edu},
    {0x251d160fu, 0x5142342cu, 0xf3fa0108u, 0xc7d5e3ebu},
    {0x261e170fu, 0x5545362eu, 0xf1f90008u, 0xc3d2e1eau},
    {0x271f1810u, 0x5848392fu, 0xf0f80008u, 0xbfcfdfe8u},
    {0x29201810u, 0x5c4c3b31u, 0xeef7ff07u, 0xbbccdce6u},
    {0x2a211910u, 0x604f3d33u, 0xedf6ff07u, 0xb7c9dae4u},
    {0x2c221910u, 0x64523f35u, 0xecf5fe07u, 0xb3c6d8e3u},
    {0x2d231a10u, 0x68554236u, 0xeaf4fd07u, 0xafc3d6e1u},
    {0x2e241a11u, 0x6c584438u, 0xe9f3fd07u, 0xacc0d3dfu},
    {0x30251b11u, 0x6f5b463au, 0xe7f2fc06u, 0xa8bcd1ddu},
    {0x31261c11u, 0x735e483cu, 0xe6f1fc06u, 0xa4b9cfdbu},
    {0x33271c11u, 0x77614b3eu, 0xe5f0fb06u, 0xa0b6cddau},
    {0x201b1611u, 0x40362b25u, 0xfc01060cu, 0xdce7f1f7u},
    {0x221c1711u, 0x44392e27u, 0xfb00060bu, 0xd8e4eff5u},
    {0x231d1711u, 0x483c3029u, 0xf9ff050bu, 0xd5e1ecf3u},
    {0x241e1811u, 0x4c3f322bu, 0xf8fe050bu, 0xd1ddeaf2u},
    {0x261f1812u, 0x4f42342du, 0xf7fd040bu, 0xcddae8f0u},
    {0x27201912u, 0x5345372eu, 0xf5fc030bu, 0xc9d7e6eeu},
    {0x29211912u, 0x57483930u, 0xf4fb030au, 0xc5d4e3ecu},
    {0x2a221a12u, 0x5b4b3b32u, 0xf2fa020au, 0xc1d1e1eau},
    {0x2b231b12u, 0x5f4e3d34u, 0xf1f9020au, 0xbecedfe9u},
    {0x2d241b13u, 0x63514035u, 0xf0f8010au, 0xbacbdde7u},
    {0x2e251c13u, 0x66544237u, 0xeef7000au, 0xb6c8dae5u},
    {0x30261c13u, 0x6a574439u, 0xedf60009u, 0xb2c5d8e3u},
    {0x31271d13u, 0x6e5a463bu, 0xebf5ff09u, 0xaec2d6e2u},
    {0x32281e13u, 0x725d493du, 0xeaf4ff09u, 0xaabfd4e0u},
    {0x34291e14u, 0x76604b3eu, 0xe9f3fe09u, 0xa7bcd1deu},
    {0x352a1f14u, 0x7a634d40u, 0xe7f2fe09u, 0xa3b9cfdcu},
    {0x231e1913u, 0x43382e28u, 0xff04090eu, 0xdfe9f4fau},
    {0x241f1914u, 0x463b302au, 0xfd03080eu, 0xdbe6f1f8u},
    {0x26201a14u, 0x4a3e332cu, 0xfc02080eu, 0xd7e3eff6u},
    {0x27211a14u, 0x4e41352du, 0xfb01070eu, 0xd3e0edf4u},
    {0x28221b14u, 0x5245372fu, 0xf900070du, 0xd0ddebf2u},
    {0x2a231b14u, 0x56483931u, 0xf8ff060du, 0xccdae8f1u},
    {0x2b241c15u, 0x5a4b3c33u, 0xf6fe050du, 0xc8d7e6efu},
    {0x2d251d15u, 0x5e4e3e34u, 0xf5fd050du, 0xc4d4e4edu},
    {0x2e261d15u, 0x61514036u, 0xf4fc040du, 0xc0d1e2ebu},
    {0x2f271e15u, 0x65544238u, 0xf2fb040cu, 0xbccedfe9u},
    {0x31281e15u, 0x6957453au, 0xf1fa030cu, 0xb8cbdde8u},
    {0x32291f16u, 0x6d5a473cu, 0xeff9020cu, 0xb5c8dbe6u},
    {0x342a2016u, 0x715d493du, 0xeef8020cu, 0xb1c5d9e4u},
    {0x352b2016u, 0x75604b3fu, 0xedf7010cu, 0xadc2d6e2u},
    {0x362c2116u, 0x78634e41u, 0xebf6010bu, 0xa9bfd4e1u},
    {0x382d2116u, 0x7c665043u, 0xeaf5000bu, 0xa5bcd2dfu},
    {0x25201b16u, 0x453b312bu, 0x01060c11u, 0xe1ecf6fcu},
    {0x27211c16u, 0x493e332cu, 0x00050b11u, 0xdee9f4fau},
    {0x28221c16u, 0x4d41352eu, 0xfe040a10u, 0xdae6f2f9u},
    {0x2a231d17u, 0x51443730u, 0xfd030a10u, 0xd6e3eff7u},
    {0x2b241d17u, 0x55473a32u, 0xfc020910u, 0xd2e0edf5u},
    {0x2c251e17u, 0x584a3c34u, 0xfa010910u, 0xceddebf3u},
    {0x2e261f17u, 0x5c4d3e35u, 0xf9000810u, 0xcadae9f1u},
    {0x2f271f17u, 0x60504037u, 0xf8ff070fu, 0xc7d6e6f0u},
    {0x31282018u, 0x64534339u, 0xf6fe070fu, 0xc3d3e4eeu},
    {0x32292018u, 0x6856453bu, 0xf5fe060fu, 0xbfd0e2ecu},
    {0x332a2118u, 0x6c59473cu, 0xf3fd060fu, 0xbbcde0eau},
    {0x352b2218u, 0x6f5c493eu, 0xf2fc050fu, 0xb7cadde8u},
    {0x362c2218u, 0x735f4c40u, 0xf1fb040eu, 0xb3c7dbe7u},
    {0x372d2319u, 0x77624e42u, 0xeffa040eu, 0xb0c4d9e5u},
    {0x392e2319u, 0x7b665044u, 0xeef9030eu, 0xacc1d7e3u},
    {0x3a2f2419u, 0x7f695245u, 0xecf8030eu, 0xa8bed4e1u},
};

// Exact 7-instruction PTX `prmt.b32` 4-bit nibble decoder (verified 0 mismatches across all
// 256 x 65536 = 16,777,216 selector/code combinations). Uses `prmt.b32` bit-3 sign-extension
// of `0x80` (`0x80` -> bit3=0, `0xFF` -> bit3=1) to construct the upper/lower-table byte mask.
__device__ __forceinline__ int32_t dec4_prmt_asm(uint4 tbl, uint32_t p) {
    const uint32_t s = p & 0x7777u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    uint32_t m0;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(m0) : "r"(0x80808080u), "r"(0x80808080u), "r"(p));
    const uint32_t mask = (m0 & 0x01010101u) * 0xFFu;
#else
    const uint32_t mask = (((p & 0x0008u) >> 3) | ((p & 0x0080u) << 1) | ((p & 0x0800u) << 5) | ((p & 0x8000u) << 9)) * 0xFFu;
#endif
    return static_cast<int32_t>((__byte_perm(tbl.x, tbl.y, s) & ~mask) | (__byte_perm(tbl.z, tbl.w, s) & mask));
}

// ----------------------------------------------------------------------------
// Precomputed exact HINT3 (Bits==3) 256x8 int8 LUT (2x uint32 per selector, 2 KiB).
// Verified 0-ULP bit-exact against `decode_sd<3>` + `decode_level_sd<3>` across all 2,048 pairs.
// ----------------------------------------------------------------------------
static __device__ const uint2 kHint3Lut[256] = {
    {0x0efff5ebu, 0xbeccd7e1u}, {0x1202f7ebu, 0xbacad5e0u}, {0x1604f8ecu, 0xb6c7d4e0u}, {0x1a07faecu, 0xb2c5d2dfu},
    {0x1e0afbedu, 0xadc2d1dfu}, {0x220cfdedu, 0xa9c0cfdeu}, {0x260ffeeeu, 0xa5bdcddeu}, {0x2a1100eeu, 0xa1baccddu},
    {0x2e1401efu, 0x9db8caddu}, {0x321603efu, 0x99b5c9ddu}, {0x361904f0u, 0x95b3c7dcu}, {0x3a1b06f0u, 0x91b0c6dcu},
    {0x3e1e07f1u, 0x8daec4dbu}, {0x422109f1u, 0x89abc3dbu}, {0x46230af2u, 0x85a9c1dau}, {0x4a260cf2u, 0x81a6c0dau},
    {0x1203f9eeu, 0xc1d0dae4u}, {0x1605faefu, 0xbdcdd9e4u}, {0x1a08fcefu, 0xb9cbd7e3u}, {0x1e0bfdf0u, 0xb5c8d6e3u},
    {0x220dfff0u, 0xb1c6d4e2u}, {0x261000f1u, 0xadc3d2e2u}, {0x2a1202f1u, 0xa9c0d1e1u}, {0x2e1503f2u, 0xa5becfe1u},
    {0x321705f2u, 0xa1bbcee0u}, {0x361a06f3u, 0x9db9cce0u}, {0x3a1c08f3u, 0x99b6cbe0u}, {0x3e1f09f4u, 0x95b4c9dfu},
    {0x42210bf4u, 0x91b1c8dfu}, {0x46240cf5u, 0x8dafc6deu}, {0x4a270ef5u, 0x89acc5deu}, {0x4e290ff6u, 0x85aac3ddu},
    {0x1506fcf2u, 0xc5d3dee8u}, {0x1909fef2u, 0xc1d1dce7u}, {0x1d0bfff3u, 0xbdcedbe7u}, {0x210e01f3u, 0xb8ccd9e6u},
    {0x251102f4u, 0xb4c9d8e6u}, {0x291304f4u, 0xb0c7d6e5u}, {0x2d1605f5u, 0xacc4d4e5u}, {0x311807f5u, 0xa8c1d3e4u},
    {0x351b08f6u, 0xa4bfd1e4u}, {0x391d0af6u, 0xa0bcd0e3u}, {0x3d200bf7u, 0x9cbacee3u}, {0x41220df7u, 0x98b7cde3u},
    {0x45250ef8u, 0x94b5cbe2u}, {0x492810f8u, 0x90b2cae2u}, {0x4d2a11f9u, 0x8cb0c8e1u}, {0x512d13f9u, 0x88adc7e1u},
    {0x190a00f5u, 0xc8d7e1ebu}, {0x1d0c01f6u, 0xc4d4e0ebu}, {0x210f03f6u, 0xc0d2deeau}, {0x251104f7u, 0xbccfddeau},
    {0x291406f7u, 0xb8cddbe9u}, {0x2d1707f8u, 0xb4cad9e9u}, {0x311909f8u, 0xb0c7d8e8u}, {0x351c0af9u, 0xacc5d6e8u},
    {0x391e0cf9u, 0xa8c2d5e7u}, {0x3d210dfau, 0xa4c0d3e7u}, {0x41230ffau, 0xa0bdd2e6u}, {0x452610fbu, 0x9cbbd0e6u},
    {0x492812fbu, 0x98b8cfe6u}, {0x4d2b13fcu, 0x94b6cde5u}, {0x512e15fcu, 0x90b3cce5u}, {0x553016fdu, 0x8cb0cae4u},
    {0x1c0d03f9u, 0xccdae5efu}, {0x201005f9u, 0xc8d8e3eeu}, {0x241206fau, 0xc3d5e2eeu}, {0x281508fau, 0xbfd3e0edu},
    {0x2c1809fbu, 0xbbd0deedu}, {0x301a0bfbu, 0xb7cdddecu}, {0x341d0cfcu, 0xb3cbdbecu}, {0x381f0efcu, 0xafc8daebu},
    {0x3c220ffdu, 0xabc6d8ebu}, {0x402411fdu, 0xa7c3d7eau}, {0x442712feu, 0xa3c1d5eau}, {0x482914feu, 0x9fbed4e9u},
    {0x4c2c15ffu, 0x9bbcd2e9u}, {0x502f17ffu, 0x97b9d1e8u}, {0x54311800u, 0x93b7cfe8u}, {0x58341a00u, 0x8fb4cee8u},
    {0x201106fcu, 0xcfdee8f2u}, {0x241308fdu, 0xcbdbe7f2u}, {0x28160afdu, 0xc7d9e5f1u}, {0x2c180bfeu, 0xc3d6e3f1u},
    {0x301b0dfeu, 0xbfd4e2f0u}, {0x341e0effu, 0xbbd1e0f0u}, {0x382010ffu, 0xb7cedfefu}, {0x3c231100u, 0xb3ccddefu},
    {0x40251300u, 0xafc9dceeu}, {0x44281401u, 0xabc7daeeu}, {0x482a1601u, 0xa7c4d9edu}, {0x4c2d1702u, 0xa3c2d7edu},
    {0x502f1902u, 0x9fbfd6ecu}, {0x54321a03u, 0x9bbdd4ecu}, {0x58351c03u, 0x97bad3ebu}, {0x5c371d04u, 0x93b7d1ebu},
    {0x23140a00u, 0xd3e1ecf6u}, {0x27170c00u, 0xcedfeaf5u}, {0x2b190d01u, 0xcadce9f5u}, {0x2f1c0f01u, 0xc6dae7f4u},
    {0x331f1002u, 0xc2d7e5f4u}, {0x37211202u, 0xbed4e4f3u}, {0x3b241303u, 0xbad2e2f3u}, {0x3f261503u, 0xb6cfe1f2u},
    {0x43291604u, 0xb2cddff2u}, {0x472b1804u, 0xaecadef1u}, {0x4b2e1905u, 0xaac8dcf1u}, {0x4f301b05u, 0xa6c5dbf0u},
    {0x53331c06u, 0xa2c3d9f0u}, {0x57351e06u, 0x9ec0d8efu}, {0x5b381f07u, 0x9abed6efu}, {0x5f3b2107u, 0x96bbd5eeu},
    {0x27180d03u, 0xd6e5eff9u}, {0x2b1a0f04u, 0xd2e2eef9u}, {0x2f1d1104u, 0xcee0ecf8u}, {0x331f1205u, 0xcaddeaf8u},
    {0x37221405u, 0xc6dbe9f7u}, {0x3b251506u, 0xc2d8e7f7u}, {0x3f271706u, 0xbed5e6f6u}, {0x432a1807u, 0xbad3e4f6u},
    {0x472c1a07u, 0xb6d0e3f5u}, {0x4b2f1b08u, 0xb2cee1f5u}, {0x4f311d08u, 0xaecbe0f4u}, {0x53341e09u, 0xaac9def4u},
    {0x57362009u, 0xa6c6ddf3u}, {0x5b39210au, 0xa2c4dbf3u}, {0x5f3c230au, 0x9ec1daf2u}, {0x633e240bu, 0x9abed8f2u},
    {0x2a1b1107u, 0xd9e8f3fdu}, {0x2e1e1207u, 0xd5e6f1fcu}, {0x32201408u, 0xd1e3effcu}, {0x36231608u, 0xcde1eefbu},
    {0x3a251709u, 0xc9deecfbu}, {0x3e281909u, 0xc5dbebfau}, {0x422b1a0au, 0xc1d9e9fau}, {0x462d1c0au, 0xbdd6e8f9u},
    {0x4a301d0bu, 0xb9d4e6f9u}, {0x4e321f0bu, 0xb5d1e5f8u}, {0x5235200cu, 0xb1cfe3f8u}, {0x5637220cu, 0xadcce2f7u},
    {0x5a3a230du, 0xa9cae0f7u}, {0x5e3c250du, 0xa5c7dff6u}, {0x623f260eu, 0xa1c4ddf6u}, {0x6642280eu, 0x9dc2dcf5u},
    {0x2d1f140au, 0xddecf600u}, {0x3221160bu, 0xd9e9f400u}, {0x3624170bu, 0xd5e7f3ffu}, {0x3a26190cu, 0xd1e4f1ffu},
    {0x3e291b0cu, 0xcde1f0feu}, {0x422c1c0du, 0xc9dfeefeu}, {0x462e1e0du, 0xc5dcedfdu}, {0x4a311f0eu, 0xc1daebfdu},
    {0x4e33210eu, 0xbdd7eafcu}, {0x5236220fu, 0xb9d5e8fcu}, {0x5638240fu, 0xb5d2e7fbu}, {0x5a3b2510u, 0xb1d0e5fbu},
    {0x5e3d2710u, 0xadcde4fau}, {0x62402811u, 0xa9cbe2fau}, {0x66422a11u, 0xa5c8e1f9u}, {0x6a452b12u, 0xa1c5dff9u},
    {0x3122180eu, 0xe0effa04u}, {0x3525190eu, 0xdcedf803u}, {0x39271b0fu, 0xd8eaf603u}, {0x3d2a1d0fu, 0xd4e8f502u},
    {0x412c1e10u, 0xd0e5f302u}, {0x452f2010u, 0xcce2f201u}, {0x49322111u, 0xc8e0f001u}, {0x4d342311u, 0xc4ddef00u},
    {0x51372412u, 0xc0dbed00u}, {0x55392612u, 0xbcd8ecffu}, {0x593c2713u, 0xb8d6eaffu}, {0x5d3e2913u, 0xb4d3e9feu},
    {0x61412a14u, 0xb0d1e7feu}, {0x65432c14u, 0xaccee6fdu}, {0x69462d15u, 0xa8cbe4fdu}, {0x6d492f15u, 0xa4c9e3fcu},
    {0x34261b11u, 0xe4f3fd07u}, {0x38281d12u, 0xe0f0fb07u}, {0x3d2b1e12u, 0xdceefa06u}, {0x412d2013u, 0xd8ebf806u},
    {0x45302213u, 0xd4e8f705u}, {0x49332314u, 0xd0e6f505u}, {0x4d352514u, 0xcce3f404u}, {0x51382615u, 0xc8e1f204u},
    {0x553a2815u, 0xc4def103u}, {0x593d2916u, 0xc0dcef03u}, {0x5d3f2b16u, 0xbcd9ee02u}, {0x61422c17u, 0xb8d7ec02u},
    {0x65442e17u, 0xb4d4eb01u}, {0x69472f18u, 0xb0d1e901u}, {0x6d493118u, 0xaccfe800u}, {0x714c3218u, 0xa8cce600u},
    {0x38291f15u, 0xe7f6000bu}, {0x3c2c2015u, 0xe3f4ff0au}, {0x402e2216u, 0xdff1fd0au}, {0x44312316u, 0xdbeffc09u},
    {0x48332517u, 0xd7ecfa09u}, {0x4c362717u, 0xd3e9f908u}, {0x50392818u, 0xcfe7f708u}, {0x543b2a18u, 0xcbe4f607u},
    {0x583e2b19u, 0xc7e2f407u}, {0x5c402d19u, 0xc3dff306u}, {0x60432e1au, 0xbfddf106u}, {0x6445301au, 0xbbdaf005u},
    {0x6848311au, 0xb7d8ee05u}, {0x6c4a331bu, 0xb3d5ed04u}, {0x704d341bu, 0xafd2eb04u}, {0x7450361cu, 0xabd0ea03u},
    {0x3b2d2218u, 0xebfa040eu}, {0x3f2f2419u, 0xe7f7020eu}, {0x43322519u, 0xe3f5010du}, {0x4834271au, 0xdff2ff0du},
    {0x4c37281au, 0xdbeffe0cu}, {0x50392a1bu, 0xd7edfc0cu}, {0x543c2c1bu, 0xd3eafb0bu}, {0x583f2d1cu, 0xcfe8f90bu},
    {0x5c412f1cu, 0xcbe5f80au}, {0x6044301du, 0xc7e3f60au}, {0x6446321du, 0xc3e0f509u}, {0x6849331du, 0xbfdef309u},
    {0x6c4b351eu, 0xbbdbf208u}, {0x704e361eu, 0xb7d8f008u}, {0x7450381fu, 0xb3d6ef07u}, {0x7853391fu, 0xafd3ed07u},
    {0x3f30261cu, 0xeefd0712u}, {0x4333271cu, 0xeafb0611u}, {0x4735291du, 0xe6f80411u}, {0x4b382a1du, 0xe2f50310u},
    {0x4f3a2c1eu, 0xdef30110u}, {0x533d2e1eu, 0xdaf0000fu}, {0x57402f1fu, 0xd6eefe0fu}, {0x5b42311fu, 0xd2ebfd0eu},
    {0x5f453220u, 0xcee9fb0eu}, {0x63473420u, 0xcae6fa0du}, {0x674a3520u, 0xc6e4f80du}, {0x6b4c3721u, 0xc2e1f70cu},
    {0x6f4f3821u, 0xbedff50cu}, {0x73513a22u, 0xbadcf40bu}, {0x77543b22u, 0xb6d9f20bu}, {0x7b563d23u, 0xb2d7f10au},
    {0x4234291fu, 0xf2010b15u}, {0x46362b20u, 0xeefe0915u}, {0x4a392c20u, 0xeafc0814u}, {0x4e3b2e21u, 0xe6f90614u},
    {0x533e2f21u, 0xe2f60513u}, {0x57403122u, 0xdef40313u}, {0x5b433322u, 0xdaf10212u}, {0x5f463423u, 0xd6ef0012u},
    {0x63483623u, 0xd2ecff11u}, {0x674b3723u, 0xceeafd11u}, {0x6b4d3924u, 0xcae7fc10u}, {0x6f503a24u, 0xc6e5fa10u},
    {0x73523c25u, 0xc2e2f90fu}, {0x77553d25u, 0xbedff70fu}, {0x7b573f26u, 0xbaddf60eu}, {0x7f5a4026u, 0xb6daf40eu},
};

// Exact 3-op carry-free SWAR bit scatter: maps 8 high bits `hi8` (b0..b7) to bit-2 of each nibble
// (`0x44444444` mask) so PTX `prmt.b32` (`__byte_perm`) indexes all 8 HINT3 levels in 1 instruction.
__device__ __forceinline__ uint32_t dec3_hi8_to_bit2(uint32_t hi8) {
    uint32_t x = (hi8 & 0x0Fu) | ((hi8 & 0xF0u) << 12);
    x = (x & 0x00030003u) | ((x & 0x000C000Cu) << 6);
    return (x * 0x24u) & 0x44444444u;
}

// Exact 4-`prmt` G16 decoder for HINT3 `b256-plane` (`raw4` = 4B 2-bit low plane, `hi16` = 2B 1-bit high plane).
__device__ __forceinline__ void dec3_g16_prmt(
    uint2 tbl, uint32_t raw4, uint32_t hi16,
    int32_t& w0, int32_t& w1, int32_t& w2, int32_t& w3
) {
    const uint32_t p0 = raw4 & 0x00FF00FFu;
    const uint32_t t0 = (p0 & 0x000F000Fu) | ((p0 & 0x00F000F0u) << 4);
    const uint32_t s0 = (t0 & 0x03030303u) | ((t0 & 0x0C0C0C0Cu) << 2);
    const uint32_t p1 = (raw4 >> 8) & 0x00FF00FFu;
    const uint32_t t1 = (p1 & 0x000F000Fu) | ((p1 & 0x00F000F0u) << 4);
    const uint32_t s1 = (t1 & 0x03030303u) | ((t1 & 0x0C0C0C0Cu) << 2);
    const uint32_t sel0 = s0 | dec3_hi8_to_bit2(hi16 & 0xFFu);
    const uint32_t sel1 = s1 | dec3_hi8_to_bit2(hi16 >> 8);
    w0 = static_cast<int32_t>(__byte_perm(tbl.x, tbl.y, sel0));
    w1 = static_cast<int32_t>(__byte_perm(tbl.x, tbl.y, sel0 >> 16));
    w2 = static_cast<int32_t>(__byte_perm(tbl.x, tbl.y, sel1));
    w3 = static_cast<int32_t>(__byte_perm(tbl.x, tbl.y, sel1 >> 16));
}

// Precomputed exact HINT5 (Bits==5) 256x32 int8 LUT (2x uint4 per selector, 8 KiB).
// Verified 0-ULP bit-exact against `decode_sd<5>` + `decode_level_sd<5>` across all 8,192 pairs.
static __device__ const uint4 kHint5Lut[256][2] = {
    {{0xfbf9f6f3u, 0x060301feu, 0x15100b08u, 0x2f251f1au}, {0xeaeceff1u, 0xdfe2e4e7u, 0xd0d5dadcu, 0xb6c0c5cbu}},
    {{0xfcf9f6f3u, 0x070401ffu, 0x17110d0au, 0x3228221cu}, {0xe9eceff1u, 0xdee1e3e6u, 0xced4d8dbu, 0xb3bdc3c8u}},
    {{0xfcf9f6f4u, 0x080502ffu, 0x19130e0bu, 0x362b251fu}, {0xe8ebeef1u, 0xdde0e3e6u, 0xccd2d7dau, 0xafbac0c6u}},
    {{0xfdfaf7f4u, 0x09060300u, 0x1b150f0cu, 0x392d2721u}, {0xe8ebeef1u, 0xdcdfe2e5u, 0xcad0d5d8u, 0xacb7bec4u}},
    {{0xfdfaf7f4u, 0x0a070401u, 0x1d16110eu, 0x3d302a23u}, {0xe7ebeef1u, 0xdadee1e4u, 0xc8ced4d7u, 0xa8b4bbc1u}},
    {{0xfefbf7f4u, 0x0c080501u, 0x1f18120fu, 0x40332d26u}, {0xe7eaeef1u, 0xd9dde0e4u, 0xc6cdd2d6u, 0xa5b1b8bfu}},
    {{0xfefbf7f4u, 0x0d090602u, 0x211a1410u, 0x44362f28u}, {0xe6eaeef1u, 0xd8dcdfe3u, 0xc4cbd1d5u, 0xa1aeb6bdu}},
    {{0xfffbf8f4u, 0x0e0a0603u, 0x231c1512u, 0x4739322au}, {0xe6eaedf1u, 0xd7dbdee2u, 0xc2c9d0d3u, 0x9eacb3bau}},
    {{0xfffcf8f4u, 0x0f0b0703u, 0x251d1713u, 0x4b3c352du}, {0xe5e9edf1u, 0xd6dadee1u, 0xc0c8ced2u, 0x9aa9b0b8u}},
    {{0x00fcf8f4u, 0x100c0804u, 0x271f1814u, 0x4e3f372fu}, {0xe5e9edf1u, 0xd5d9dde1u, 0xbec6cdd1u, 0x96a6aeb6u}},
    {{0x01fcf8f4u, 0x110d0905u, 0x29211a15u, 0x52423a31u}, {0xe4e8edf1u, 0xd4d8dce0u, 0xbcc4cbcfu, 0x93a3abb3u}},
    {{0x01fdf8f4u, 0x120e0a05u, 0x2b221b17u, 0x55453c34u}, {0xe4e8ecf1u, 0xd2d7dbdfu, 0xbac2caceu, 0x8fa0a8b1u}},
    {{0x02fdf9f4u, 0x140f0b06u, 0x2d241c18u, 0x59483f36u}, {0xe3e8ecf1u, 0xd1d6dadfu, 0xb8c1c8cdu, 0x8c9da6afu}},
    {{0x02fdf9f4u, 0x15100b07u, 0x2f261e19u, 0x5d4b4238u}, {0xe3e7ecf1u, 0xd0d5d9deu, 0xb6bfc7ccu, 0x889aa3acu}},
    {{0x03fef9f4u, 0x16110c07u, 0x31281f1bu, 0x604e443bu}, {0xe2e7ecf1u, 0xcfd4d9ddu, 0xb4bdc5cau, 0x8597a0aau}},
    {{0x03fef9f4u, 0x17120d08u, 0x3329211cu, 0x6451473du}, {0xe2e7ecf1u, 0xced3d8ddu, 0xb2bbc4c9u, 0x81949ea8u}},
    {{0xfdfaf8f5u, 0x08050200u, 0x17110d0au, 0x3026211cu}, {0xebeef1f3u, 0xe1e3e6e9u, 0xd2d7dcdeu, 0xb8c2c7cdu}},
    {{0xfefbf8f5u, 0x09060300u, 0x19130e0cu, 0x3429241eu}, {0xebeef0f3u, 0xe0e2e5e8u, 0xd0d5daddu, 0xb5bfc5cau}},
    {{0xfefbf8f5u, 0x0a070401u, 0x1b15100du, 0x372c2621u}, {0xeaedf0f3u, 0xdfe1e4e7u, 0xced4d9dcu, 0xb1bcc2c8u}},
    {{0xfffcf8f5u, 0x0b080502u, 0x1d17110eu, 0x3b2f2923u}, {0xeaedf0f3u, 0xdde0e4e7u, 0xccd2d7dau, 0xadb9bfc6u}},
    {{0xfffcf9f5u, 0x0c090602u, 0x1f18130fu, 0x3f322c25u}, {0xe9edf0f3u, 0xdce0e3e6u, 0xcad0d6d9u, 0xaab6bdc3u}},
    {{0x00fcf9f6u, 0x0d0a0703u, 0x211a1411u, 0x42352e28u}, {0xe9ecf0f3u, 0xdbdfe2e5u, 0xc8ced4d8u, 0xa6b3bac1u}},
    {{0x00fdf9f6u, 0x0e0b0704u, 0x231c1612u, 0x4638312au}, {0xe8eceff3u, 0xdadee1e5u, 0xc6cdd3d6u, 0xa3b0b7bfu}},
    {{0x01fdf9f6u, 0x100c0804u, 0x251d1713u, 0x493b342cu}, {0xe8ebeff3u, 0xd9dde0e4u, 0xc4cbd1d5u, 0x9fadb5bcu}},
    {{0x01fdfaf6u, 0x110d0905u, 0x271f1815u, 0x4d3e362fu}, {0xe7ebeff3u, 0xd8dcdfe3u, 0xc2c9d0d4u, 0x9caab2bau}},
    {{0x02fefaf6u, 0x120e0a06u, 0x29211a16u, 0x50413931u}, {0xe7ebeff3u, 0xd7dbdfe3u, 0xc0c8cfd3u, 0x98a7afb8u}},
    {{0x02fefaf6u, 0x130f0b07u, 0x2b231b17u, 0x54443c33u}, {0xe6eaeef3u, 0xd5dadee2u, 0xbec6cdd1u, 0x95a4adb5u}},
    {{0x03fffaf6u, 0x14100c07u, 0x2d241d19u, 0x57473e36u}, {0xe6eaeef3u, 0xd4d9dde1u, 0xbcc4ccd0u, 0x91a2aab3u}},
    {{0x03fffaf6u, 0x15110c08u, 0x2f261e1au, 0x5b4a4138u}, {0xe5eaeef3u, 0xd3d8dce1u, 0xb9c2cacfu, 0x8e9fa8b1u}},
    {{0x04fffbf6u, 0x16120d09u, 0x3128201bu, 0x5e4d443au}, {0xe5e9eef2u, 0xd2d7dbe0u, 0xb7c1c9cdu, 0x8a9ca5aeu}},
    {{0x0400fbf6u, 0x18130e09u, 0x3329211cu, 0x6250463du}, {0xe4e9eef2u, 0xd1d6dadfu, 0xb5bfc7ccu, 0x8799a2acu}},
    {{0x0500fbf6u, 0x19140f0au, 0x352b231eu, 0x6553493fu}, {0xe4e8edf2u, 0xd0d5dadfu, 0xb3bdc6cbu, 0x8396a0a9u}},
    {{0xfffcfaf7u, 0x09070402u, 0x18130f0cu, 0x3228231eu}, {0xedf0f2f5u, 0xe3e5e8ebu, 0xd4d9dde0u, 0xbac4c9ceu}},
    {{0xfffdfaf7u, 0x0b080502u, 0x1b15100du, 0x362b2620u}, {0xedeff2f5u, 0xe1e4e7eau, 0xd2d7dcdfu, 0xb6c1c6ccu}},
    {{0x00fdfaf7u, 0x0c090603u, 0x1d17120fu, 0x392e2822u}, {0xeceff2f5u, 0xe0e3e6e9u, 0xd0d5daddu, 0xb3bec4cau}},
    {{0x00fdfaf7u, 0x0d0a0704u, 0x1f181310u, 0x3d312b25u}, {0xeceff2f5u, 0xdfe2e5e8u, 0xced4d9dcu, 0xafbbc1c7u}},
    {{0x01fefbf7u, 0x0e0b0804u, 0x211a1511u, 0x40342e27u}, {0xebeef2f5u, 0xdee1e5e8u, 0xcbd2d8dbu, 0xacb8bec5u}},
    {{0x02fefbf7u, 0x0f0c0805u, 0x231c1613u, 0x44373029u}, {0xebeef1f5u, 0xdde0e4e7u, 0xc9d0d6dau, 0xa8b5bcc3u}},
    {{0x02fefbf7u, 0x100d0906u, 0x251e1714u, 0x473a332cu}, {0xeaeef1f5u, 0xdcdfe3e6u, 0xc7cfd5d8u, 0xa5b2b9c0u}},
    {{0x03fffbf7u, 0x110e0a06u, 0x271f1915u, 0x4b3d362eu}, {0xe9edf1f5u, 0xdbdee2e6u, 0xc5cdd3d7u, 0xa1afb7beu}},
    {{0x03fffbf7u, 0x130f0b07u, 0x29211a16u, 0x4e403830u}, {0xe9edf1f5u, 0xdadde1e5u, 0xc3cbd2d6u, 0x9eacb4bcu}},
    {{0x0400fcf8u, 0x14100c08u, 0x2b231c18u, 0x52433b33u}, {0xe8ecf0f5u, 0xd8dce0e4u, 0xc1c9d0d4u, 0x9aa9b1b9u}},
    {{0x0400fcf8u, 0x15110c08u, 0x2d241d19u, 0x56463d35u}, {0xe8ecf0f4u, 0xd7dbe0e4u, 0xbfc8cfd3u, 0x97a6afb7u}},
    {{0x0500fcf8u, 0x16120d09u, 0x2f261f1au, 0x59494037u}, {0xe7ecf0f4u, 0xd6dadfe3u, 0xbdc6cdd2u, 0x93a3acb5u}},
    {{0x0501fcf8u, 0x17130e0au, 0x3128201cu, 0x5d4c433au}, {0xe7ebf0f4u, 0xd5d9dee2u, 0xbbc4ccd0u, 0x8fa0a9b2u}},
    {{0x0601fcf8u, 0x18140f0au, 0x332a221du, 0x604f453cu}, {0xe6ebf0f4u, 0xd4d8dde2u, 0xb9c3cbcfu, 0x8c9da7b0u}},
    {{0x0601fdf8u, 0x1915100bu, 0x352b231eu, 0x6452483eu}, {0xe6ebeff4u, 0xd3d7dce1u, 0xb7c1c9ceu, 0x889aa4aeu}},
    {{0x0702fdf8u, 0x1b16110cu, 0x372d2420u, 0x67554b41u}, {0xe5eaeff4u, 0xd2d6dbe0u, 0xb5bfc8cdu, 0x8598a1abu}},
    {{0x01fefbf9u, 0x0b090603u, 0x1a15110eu, 0x342a2520u}, {0xeff2f4f7u, 0xe4e7eaecu, 0xd5dbdfe2u, 0xbcc6cbd0u}},
    {{0x01fefcf9u, 0x0c0a0704u, 0x1c17120fu, 0x382d2722u}, {0xeef1f4f7u, 0xe3e6e9ecu, 0xd3d9dee1u, 0xb8c3c8ceu}},
    {{0x02fffcf9u, 0x0e0b0805u, 0x1e181310u, 0x3b302a24u}, {0xeef1f4f7u, 0xe2e5e8ebu, 0xd1d7dcdfu, 0xb5c0c6cbu}},
    {{0x02fffcf9u, 0x0f0c0805u, 0x201a1512u, 0x3f332d27u}, {0xedf0f4f7u, 0xe1e4e7eau, 0xcfd6dbdeu, 0xb1bdc3c9u}},
    {{0x0300fcf9u, 0x100d0906u, 0x221c1613u, 0x42362f29u}, {0xedf0f3f7u, 0xe0e3e6eau, 0xcdd4d9ddu, 0xaebac0c7u}},
    {{0x0300fdf9u, 0x110e0a07u, 0x241e1814u, 0x4639322bu}, {0xecf0f3f7u, 0xdfe2e6e9u, 0xcbd2d8dbu, 0xaab7bec4u}},
    {{0x0400fdf9u, 0x120f0b07u, 0x261f1916u, 0x493c352eu}, {0xeceff3f7u, 0xdee1e5e8u, 0xc9d0d6dau, 0xa6b4bbc2u}},
    {{0x0401fdf9u, 0x13100c08u, 0x28211b17u, 0x4d3f3730u}, {0xebeff3f6u, 0xdce0e4e8u, 0xc7cfd5d9u, 0xa3b1b8c0u}},
    {{0x0501fdf9u, 0x14110d09u, 0x2a231c18u, 0x50423a32u}, {0xebeff3f6u, 0xdbdfe3e7u, 0xc5cdd4d7u, 0x9faeb6bdu}},
    {{0x0501fdf9u, 0x16120d09u, 0x2d241e1au, 0x54453d35u}, {0xeaeef2f6u, 0xdadee2e6u, 0xc3cbd2d6u, 0x9cabb3bbu}},
    {{0x0602fef9u, 0x17120e0au, 0x2f261f1bu, 0x57483f37u}, {0xeaeef2f6u, 0xd9dde1e6u, 0xc1cad1d5u, 0x98a8b0b9u}},
    {{0x0602fef9u, 0x18130f0bu, 0x3128201cu, 0x5b4b4239u}, {0xe9eef2f6u, 0xd8dce1e5u, 0xbfc8cfd4u, 0x95a5aeb6u}},
    {{0x0703fefau, 0x1914100bu, 0x332a221du, 0x5e4e453cu}, {0xe9edf2f6u, 0xd7dbe0e4u, 0xbdc6ced2u, 0x91a2abb4u}},
    {{0x0803fefau, 0x1a15110cu, 0x352b231fu, 0x6250473eu}, {0xe8edf1f6u, 0xd6dadfe4u, 0xbbc4ccd1u, 0x8e9fa9b2u}},
    {{0x0803fefau, 0x1b16120du, 0x372d2520u, 0x66534a40u}, {0xe8ecf1f6u, 0xd4d9dee3u, 0xb9c3cbd0u, 0x8a9ca6afu}},
    {{0x0904fffau, 0x1c17120eu, 0x392f2621u, 0x69564c43u}, {0xe7ecf1f6u, 0xd3d8dde2u, 0xb7c1c9ceu, 0x8799a3adu}},
    {{0x0300fdfbu, 0x0d0a0805u, 0x1c171210u, 0x362c2721u}, {0xf1f3f6f9u, 0xe6e9eceeu, 0xd7dce1e4u, 0xbec7cdd2u}},
    {{0x0300fdfbu, 0x0e0b0906u, 0x1e191411u, 0x392f2924u}, {0xf0f3f6f9u, 0xe5e8ebedu, 0xd5dbe0e2u, 0xbac4cad0u}},
    {{0x0401fefbu, 0x0f0c0907u, 0x201a1512u, 0x3d322c26u}, {0xf0f3f6f9u, 0xe4e7eaedu, 0xd3d9dee1u, 0xb6c2c7cdu}},
    {{0x0401fefbu, 0x100d0a07u, 0x221c1714u, 0x40352f28u}, {0xeff2f5f8u, 0xe3e6e9ecu, 0xd1d7dde0u, 0xb3bfc5cbu}},
    {{0x0501fefbu, 0x120e0b08u, 0x241e1815u, 0x4438312bu}, {0xeff2f5f8u, 0xe2e5e8ebu, 0xcfd6dbdeu, 0xafbcc2c9u}},
    {{0x0502fefbu, 0x130f0c09u, 0x261f1a16u, 0x473b342du}, {0xeef2f5f8u, 0xe1e4e7ebu, 0xcdd4daddu, 0xacb9bfc6u}},
    {{0x0602fffbu, 0x14100d09u, 0x28211b17u, 0x4b3e362fu}, {0xeef1f5f8u, 0xdfe3e7eau, 0xcbd2d8dcu, 0xa8b6bdc4u}},
    {{0x0602fffbu, 0x15110e0au, 0x2a231c19u, 0x4f413932u}, {0xedf1f5f8u, 0xdee2e6e9u, 0xc9d0d7dbu, 0xa5b3bac2u}},
    {{0x0703fffbu, 0x16120e0bu, 0x2c251e1au, 0x52443c34u}, {0xedf0f4f8u, 0xdde1e5e9u, 0xc7cfd5d9u, 0xa1b0b8bfu}},
    {{0x0703fffbu, 0x17130f0bu, 0x2e261f1bu, 0x56463e36u}, {0xecf0f4f8u, 0xdce0e4e8u, 0xc5cdd4d8u, 0x9eadb5bdu}},
    {{0x0804fffbu, 0x1814100cu, 0x3028211du, 0x59494139u}, {0xecf0f4f8u, 0xdbdfe3e7u, 0xc3cbd2d7u, 0x9aaab2bbu}},
    {{0x080400fbu, 0x1a15110du, 0x322a221eu, 0x5d4c443bu}, {0xebeff4f8u, 0xdadee2e7u, 0xc1cad1d5u, 0x97a7b0b8u}},
    {{0x090400fbu, 0x1b16120du, 0x342b241fu, 0x604f463du}, {0xebeff3f8u, 0xd9dde2e6u, 0xbfc8d0d4u, 0x93a4adb6u}},
    {{0x090500fbu, 0x1c17130eu, 0x362d2521u, 0x64524940u}, {0xeaeff3f8u, 0xd7dce1e5u, 0xbdc6ced3u, 0x90a1aab4u}},
    {{0x0a0500fbu, 0x1d18130fu, 0x382f2722u, 0x67554c42u}, {0xe9eef3f8u, 0xd6dbe0e5u, 0xbbc4cdd1u, 0x8c9ea8b1u}},
    {{0x0a0500fcu, 0x1e19140fu, 0x3a312823u, 0x6b584e44u}, {0xe9eef3f8u, 0xd5dadfe4u, 0xb9c3cbd0u, 0x889ba5afu}},
    {{0x0402fffcu, 0x0f0c0a07u, 0x1e191412u, 0x382e2823u}, {0xf3f5f8fau, 0xe8ebedf0u, 0xd9dee3e5u, 0xbfc9cfd4u}},
    {{0x0502fffdu, 0x100d0a08u, 0x201a1613u, 0x3b312b26u}, {0xf2f5f8fau, 0xe7eaecefu, 0xd7dde1e4u, 0xbcc6ccd1u}},
    {{0x050200fdu, 0x110e0b08u, 0x221c1714u, 0x3f342e28u}, {0xf2f4f7fau, 0xe6e9ecefu, 0xd5dbe0e3u, 0xb8c3c9cfu}},
    {{0x060300fdu, 0x120f0c09u, 0x241e1815u, 0x4237302au}, {0xf1f4f7fau, 0xe5e8ebeeu, 0xd3d9dee2u, 0xb5c0c7cdu}},
    {{0x060300fdu, 0x13100d0au, 0x26201a17u, 0x463a332du}, {0xf0f4f7fau, 0xe4e7eaedu, 0xd1d7dde0u, 0xb1bdc4cau}},
    {{0x070400fdu, 0x15110e0au, 0x28211b18u, 0x493c362fu}, {0xf0f3f7fau, 0xe2e6e9edu, 0xcfd6dcdfu, 0xaebac1c8u}},
    {{0x070400fdu, 0x16120f0bu, 0x2a231d19u, 0x4d3f3831u}, {0xeff3f7fau, 0xe1e5e8ecu, 0xcdd4dadeu, 0xaab8bfc6u}},
    {{0x080401fdu, 0x17130f0cu, 0x2c251e1bu, 0x50423b34u}, {0xeff3f6fau, 0xe0e4e8ebu, 0xcbd2d9dcu, 0xa7b5bcc3u}},
    {{0x090501fdu, 0x1814100cu, 0x2e26201cu, 0x54453e36u}, {0xeef2f6fau, 0xdfe3e7ebu, 0xc9d1d7dbu, 0xa3b2b9c1u}},
    {{0x090501fdu, 0x1915110du, 0x3028211du, 0x57484038u}, {0xeef2f6fau, 0xdee2e6eau, 0xc7cfd6dau, 0x9fafb7bfu}},
    {{0x0a0501fdu, 0x1a16120eu, 0x322a231eu, 0x5b4b433bu}, {0xedf2f6fau, 0xdde1e5e9u, 0xc5cdd4d8u, 0x9cacb4bcu}},
    {{0x0a0601fdu, 0x1b17130eu, 0x342c2420u, 0x5f4e463du}, {0xedf1f6fau, 0xdce0e4e9u, 0xc3cbd3d7u, 0x98a9b1bau}},
    {{0x0b0602fdu, 0x1d18140fu, 0x362d2621u, 0x6251483fu}, {0xecf1f5fau, 0xdadfe3e8u, 0xc1cad1d6u, 0x95a6afb8u}},
    {{0x0b0702fdu, 0x1e191410u, 0x382f2722u, 0x66544b42u}, {0xecf0f5fau, 0xd9dee3e7u, 0xbfc8d0d5u, 0x91a3acb5u}},
    {{0x0c0702fdu, 0x1f1a1510u, 0x3a312824u, 0x69574d44u}, {0xebf0f5fau, 0xd8dde2e6u, 0xbdc6ced3u, 0x8ea0a9b3u}},
    {{0x0c0702fdu, 0x201b1611u, 0x3c322a25u, 0x6d5a5046u}, {0xebf0f5fau, 0xd7dce1e6u, 0xbbc5cdd2u, 0x8a9da7b1u}},
    {{0x060401feu, 0x110e0b09u, 0x201a1613u, 0x39302a25u}, {0xf4f7fafcu, 0xeaedeff2u, 0xdbe0e5e7u, 0xc1cbd0d6u}},
    {{0x070401feu, 0x120f0c09u, 0x221c1715u, 0x3d322d27u}, {0xf4f7f9fcu, 0xe9eceef1u, 0xd9dee3e6u, 0xbec8ced3u}},
    {{0x070401feu, 0x13100d0au, 0x241e1916u, 0x4135302au}, {0xf3f6f9fcu, 0xe8ebedf0u, 0xd7dde2e5u, 0xbac5cbd1u}},
    {{0x080502feu, 0x14110e0bu, 0x26201a17u, 0x4438322cu}, {0xf3f6f9fcu, 0xe6eaedf0u, 0xd5dbe0e3u, 0xb7c2c8cfu}},
    {{0x080502ffu, 0x15120f0cu, 0x28211c19u, 0x483b352eu}, {0xf2f6f9fcu, 0xe5e9ecefu, 0xd3d9dfe2u, 0xb3bfc6ccu}},
    {{0x090502ffu, 0x1613100cu, 0x2a231d1au, 0x4b3e3731u}, {0xf2f5f9fcu, 0xe4e8ebeeu, 0xd1d8dde1u, 0xafbcc3cau}},
    {{0x090602ffu, 0x1814100du, 0x2c251f1bu, 0x4f413a33u}, {0xf1f5f8fcu, 0xe3e7eaeeu, 0xcfd6dcdfu, 0xacb9c0c8u}},
    {{0x0a0602ffu, 0x1915110eu, 0x2e26201cu, 0x52443d35u}, {0xf1f4f8fcu, 0xe2e6e9edu, 0xcdd4dadeu, 0xa8b6bec5u}},
    {{0x0a0603ffu, 0x1a16120eu, 0x3028221eu, 0x56473f38u}, {0xf0f4f8fcu, 0xe1e5e8ecu, 0xcbd2d9ddu, 0xa5b3bbc3u}},
    {{0x0b0703ffu, 0x1b17130fu, 0x322a231fu, 0x594a423au}, {0xf0f4f8fcu, 0xe0e4e8ecu, 0xc9d1d8dcu, 0xa1b0b9c1u}},
    {{0x0b0703ffu, 0x1c181410u, 0x342c2420u, 0x5d4d453cu}, {0xeff3f8fcu, 0xdee3e7ebu, 0xc7cfd6dau, 0x9eaeb6beu}},
    {{0x0c0803ffu, 0x1d191510u, 0x362d2622u, 0x6050473fu}, {0xeff3f7fcu, 0xdde2e6eau, 0xc5cdd5d9u, 0x9aabb3bcu}},
    {{0x0c0803ffu, 0x1e1a1511u, 0x382f2723u, 0x64534a41u}, {0xeef3f7fcu, 0xdce1e5eau, 0xc3ccd3d8u, 0x97a8b1bau}},
    {{0x0d0804ffu, 0x201b1612u, 0x3a312924u, 0x67564d43u}, {0xeef2f7fcu, 0xdbe0e4e9u, 0xc1cad2d6u, 0x93a5aeb7u}},
    {{0x0d0904ffu, 0x211c1712u, 0x3c322a25u, 0x6b594f46u}, {0xedf2f7fbu, 0xdadfe3e8u, 0xbec8d0d5u, 0x90a2abb5u}},
    {{0x0e0904ffu, 0x221d1813u, 0x3e342c27u, 0x6e5c5248u}, {0xedf2f6fbu, 0xd9dee3e8u, 0xbcc6cfd4u, 0x8c9fa9b3u}},
    {{0x08050300u, 0x12100d0bu, 0x221c1815u, 0x3b312c27u}, {0xf6f9fbfeu, 0xeceef1f4u, 0xdde2e6e9u, 0xc3cdd2d7u}},
    {{0x08060300u, 0x14110e0bu, 0x241e1916u, 0x3f342f29u}, {0xf6f8fbfeu, 0xebedf0f3u, 0xdbe0e5e8u, 0xbfcacfd5u}},
    {{0x09060300u, 0x15120f0cu, 0x26201b18u, 0x4237312bu}, {0xf5f8fbfeu, 0xe9eceff2u, 0xd9dee4e6u, 0xbcc7cdd3u}},
    {{0x0a060300u, 0x1613100du, 0x28211c19u, 0x463a342eu}, {0xf5f8fbfeu, 0xe8ebeef2u, 0xd7dde2e5u, 0xb8c4cad0u}},
    {{0x0a070400u, 0x1714110du, 0x2a231e1au, 0x493d3730u}, {0xf4f7fbfeu, 0xe7eaeef1u, 0xd5dbe1e4u, 0xb5c1c8ceu}},
    {{0x0b070400u, 0x1815110eu, 0x2c251f1cu, 0x4d403932u}, {0xf4f7fafeu, 0xe6e9edf0u, 0xd3d9dfe3u, 0xb1bec5ccu}},
    {{0x0b080400u, 0x1916120fu, 0x2e27201du, 0x50433c35u}, {0xf3f7fafeu, 0xe5e8ecf0u, 0xd0d8dee1u, 0xaebbc2c9u}},
    {{0x0c080400u, 0x1a17130fu, 0x3028221eu, 0x54463f37u}, {0xf3f6fafeu, 0xe4e7ebefu, 0xced6dce0u, 0xaab8c0c7u}},
    {{0x0c080401u, 0x1c181410u, 0x322a231fu, 0x58494139u}, {0xf2f6fafeu, 0xe3e6eaeeu, 0xccd4dbdfu, 0xa7b5bdc5u}},
    {{0x0d090501u, 0x1d191511u, 0x342c2521u, 0x5b4c443cu}, {0xf2f6fafeu, 0xe1e5e9edu, 0xcad2d9ddu, 0xa3b2bac2u}},
    {{0x0d090501u, 0x1e1a1611u, 0x362d2622u, 0x5f4f473eu}, {0xf1f5f9feu, 0xe0e4e9edu, 0xc8d1d8dcu, 0xa0afb8c0u}},
    {{0x0e090501u, 0x1f1b1612u, 0x382f2823u, 0x62524940u}, {0xf0f5f9fdu, 0xdfe3e8ecu, 0xc6cfd6dbu, 0x9cacb5beu}},
    {{0x0e0a0501u, 0x201c1713u, 0x3a312925u, 0x66554c43u}, {0xf0f4f9fdu, 0xdee2e7ebu, 0xc4cdd5dau, 0x98a9b2bbu}},
    {{0x0f0a0501u, 0x211d1813u, 0x3c332b26u, 0x69584e45u}, {0xeff4f9fdu, 0xdde1e6ebu, 0xc2ccd4d8u, 0x95a6b0b9u}},
    {{0x0f0a0601u, 0x221e1914u, 0x3e342c27u, 0x6d5b5147u}, {0xeff4f8fdu, 0xdce1e5eau, 0xc0cad2d7u, 0x91a4adb7u}},
    {{0x100b0601u, 0x241f1a15u, 0x40362e29u, 0x705e544au}, {0xeef3f8fdu, 0xdbe0e4e9u, 0xbec8d1d6u, 0x8ea1aab4u}},
    {{0x0a070502u, 0x14120f0cu, 0x231e1a17u, 0x3d332e29u}, {0xf8fbfd00u, 0xeef0f3f5u, 0xdee4e8ebu, 0xc5cfd4d9u}},
    {{0x0a080502u, 0x1513100du, 0x25201b18u, 0x4136312bu}, {0xf8fafd00u, 0xeceff2f5u, 0xdce2e7eau, 0xc1ccd1d7u}},
    {{0x0b080502u, 0x1714110eu, 0x27221c1au, 0x4439332du}, {0xf7fafd00u, 0xebeef1f4u, 0xdae0e5e8u, 0xbec9cfd5u}},
    {{0x0b080502u, 0x1815120eu, 0x29231e1bu, 0x483c3630u}, {0xf6fafd00u, 0xeaedf0f3u, 0xd8dfe4e7u, 0xbac6ccd2u}},
    {{0x0c090502u, 0x1916120fu, 0x2b251f1cu, 0x4b3f3832u}, {0xf6f9fc00u, 0xe9eceff3u, 0xd6dde2e6u, 0xb7c3c9d0u}},
    {{0x0c090602u, 0x1a171310u, 0x2d27211du, 0x4f423b34u}, {0xf5f9fc00u, 0xe8ebeff2u, 0xd4dbe1e4u, 0xb3c0c7ceu}},
    {{0x0d090602u, 0x1b181410u, 0x3028221fu, 0x52453e37u}, {0xf5f8fc00u, 0xe7eaeef1u, 0xd2d9e0e3u, 0xb0bdc4cbu}},
    {{0x0d0a0602u, 0x1c191511u, 0x322a2420u, 0x56484039u}, {0xf4f8fc00u, 0xe6e9edf1u, 0xd0d8dee2u, 0xacbac1c9u}},
    {{0x0e0a0602u, 0x1d1a1612u, 0x342c2521u, 0x594b433bu}, {0xf4f8fcffu, 0xe4e8ecf0u, 0xced6dde1u, 0xa8b7bfc7u}},
    {{0x0e0a0602u, 0x1f1b1713u, 0x362e2723u, 0x5d4e463eu}, {0xf3f7fbffu, 0xe3e7ebefu, 0xccd4dbdfu, 0xa5b4bcc4u}},
    {{0x0f0b0702u, 0x201c1713u, 0x382f2824u, 0x60514840u}, {0xf3f7fbffu, 0xe2e6eaefu, 0xcad3dadeu, 0xa1b1b9c2u}},
    {{0x100b0703u, 0x211d1814u, 0x3a312a25u, 0x64544b42u}, {0xf2f7fbffu, 0xe1e5eaeeu, 0xc8d1d8ddu, 0x9eaeb7c0u}},
    {{0x100c0703u, 0x221e1915u, 0x3c332b26u, 0x68574e45u}, {0xf2f6fbffu, 0xe0e4e9edu, 0xc6cfd7dbu, 0x9aabb4bdu}},
    {{0x110c0703u, 0x231f1a15u, 0x3e342c28u, 0x6b5a5047u}, {0xf1f6fbffu, 0xdfe3e8edu, 0xc4cdd5dau, 0x97a8b2bbu}},
    {{0x110c0803u, 0x241f1b16u, 0x40362e29u, 0x6f5c5349u}, {0xf1f6faffu, 0xdee2e7ecu, 0xc2ccd4d9u, 0x93a5afb9u}},
    {{0x120d0803u, 0x25201c17u, 0x42382f2au, 0x725f564cu}, {0xf0f5faffu, 0xdce1e6ebu, 0xc0cad2d7u, 0x90a2acb6u}},
    {{0x0c090604u, 0x1613110eu, 0x25201b19u, 0x3f35302au}, {0xfafcff02u, 0xeff2f5f7u, 0xe0e6eaedu, 0xc7d0d6dbu}},
    {{0x0c090704u, 0x1714120fu, 0x27221d1au, 0x4238322du}, {0xf9fcff02u, 0xeef1f4f7u, 0xdee4e9ebu, 0xc3ced3d9u}},
    {{0x0d0a0704u, 0x18151310u, 0x29231e1bu, 0x463b352fu}, {0xf9fcff02u, 0xedf0f3f6u, 0xdce2e7eau, 0xbfcbd0d6u}},
    {{0x0d0a0704u, 0x1a161310u, 0x2b25201du, 0x493e3831u}, {0xf8fbfe02u, 0xeceff2f5u, 0xdae0e6e9u, 0xbcc8ced4u}},
    {{0x0e0a0704u, 0x1b171411u, 0x2d27211eu, 0x4d413a34u}, {0xf8fbfe01u, 0xebeef1f4u, 0xd8dfe4e7u, 0xb8c5cbd2u}},
    {{0x0e0b0704u, 0x1c181512u, 0x2f28231fu, 0x51443d36u}, {0xf7fbfe01u, 0xeaedf0f4u, 0xd6dde3e6u, 0xb5c2c9cfu}},
    {{0x0f0b0804u, 0x1d191612u, 0x312a2421u, 0x54474038u}, {0xf7fafe01u, 0xe8ecf0f3u, 0xd4dbe1e5u, 0xb1bfc6cdu}},
    {{0x0f0c0804u, 0x1e1a1713u, 0x332c2622u, 0x584a423bu}, {0xf6fafe01u, 0xe7ebeff2u, 0xd2dae0e4u, 0xaebcc3cbu}},
    {{0x100c0804u, 0x1f1b1814u, 0x352e2723u, 0x5b4d453du}, {0xf6fafd01u, 0xe6eaeef2u, 0xd0d8dee2u, 0xaab9c1c8u}},
    {{0x100c0804u, 0x201c1814u, 0x372f2824u, 0x5f50473fu}, {0xf5f9fd01u, 0xe5e9edf1u, 0xced6dde1u, 0xa7b6bec6u}},
    {{0x110d0804u, 0x221d1915u, 0x39312a26u, 0x62524a42u}, {0xf5f9fd01u, 0xe4e8ecf0u, 0xccd4dce0u, 0xa3b3bbc4u}},
    {{0x110d0904u, 0x231e1a16u, 0x3b332b27u, 0x66554d44u}, {0xf4f8fd01u, 0xe3e7ebf0u, 0xcad3dadeu, 0xa0b0b9c1u}},
    {{0x120d0904u, 0x241f1b16u, 0x3d342d28u, 0x69584f46u}, {0xf4f8fd01u, 0xe2e6ebefu, 0xc8d1d9ddu, 0x9cadb6bfu}},
    {{0x120e0904u, 0x25201c17u, 0x3f362e2au, 0x6d5b5249u}, {0xf3f8fc01u, 0xe0e5eaeeu, 0xc6cfd7dcu, 0x99aab3bdu}},
    {{0x130e0905u, 0x26211d18u, 0x4238302bu, 0x705e554bu}, {0xf3f7fc01u, 0xdfe4e9eeu, 0xc4ced6dbu, 0x95a7b1bau}},
    {{0x130e0a05u, 0x27221d18u, 0x443a312cu, 0x7461574du}, {0xf2f7fc01u, 0xdee3e8edu, 0xc2ccd4d9u, 0x92a4aeb8u}},
    {{0x0d0b0806u, 0x18151310u, 0x27221d1bu, 0x4137312cu}, {0xfcfe0104u, 0xf1f4f6f9u, 0xe2e7eceeu, 0xc8d2d8ddu}},
    {{0x0e0b0806u, 0x19161411u, 0x29231f1cu, 0x443a342fu}, {0xfbfe0103u, 0xf0f3f6f8u, 0xe0e6eaedu, 0xc5cfd5dau}},
    {{0x0e0c0906u, 0x1a171411u, 0x2b25201du, 0x483d3731u}, {0xfbfe0003u, 0xeff2f5f8u, 0xdee4e9ecu, 0xc1ccd2d8u}},
    {{0x0f0c0906u, 0x1b181512u, 0x2d27221eu, 0x4b403933u}, {0xfafd0003u, 0xeef1f4f7u, 0xdce2e8ebu, 0xbec9d0d6u}},
    {{0x100c0906u, 0x1c191613u, 0x2f292320u, 0x4f433c36u}, {0xfafd0003u, 0xedf0f3f6u, 0xdae0e6e9u, 0xbac6cdd3u}},
    {{0x100d0906u, 0x1e1a1713u, 0x312a2421u, 0x52463f38u}, {0xf9fc0003u, 0xebeff2f6u, 0xd8dfe5e8u, 0xb7c4cad1u}},
    {{0x110d0906u, 0x1f1b1814u, 0x332c2622u, 0x5648413au}, {0xf9fc0003u, 0xeaeef1f5u, 0xd6dde3e7u, 0xb3c1c8cfu}},
    {{0x110d0a06u, 0x201c1815u, 0x352e2724u, 0x594b443du}, {0xf8fcff03u, 0xe9edf1f4u, 0xd4dbe2e5u, 0xb0bec5ccu}},
    {{0x120e0a06u, 0x211d1915u, 0x372f2925u, 0x5d4e473fu}, {0xf7fbff03u, 0xe8ecf0f4u, 0xd2dae0e4u, 0xacbbc2cau}},
    {{0x120e0a06u, 0x221e1a16u, 0x39312a26u, 0x61514941u}, {0xf7fbff03u, 0xe7ebeff3u, 0xd0d8dfe3u, 0xa9b8c0c8u}},
    {{0x130e0a06u, 0x231f1b17u, 0x3b332c28u, 0x64544c44u}, {0xf6fbff03u, 0xe6eaeef2u, 0xced6dde2u, 0xa5b5bdc5u}},
    {{0x130f0a06u, 0x24201c17u, 0x3d352d29u, 0x68574f46u}, {0xf6faff03u, 0xe5e9edf2u, 0xccd4dce0u, 0xa1b2bac3u}},
    {{0x140f0b06u, 0x26211d18u, 0x3f362f2au, 0x6b5a5148u}, {0xf5fafe03u, 0xe3e8ecf1u, 0xcad3dadfu, 0x9eafb8c1u}},
    {{0x14100b06u, 0x27221d19u, 0x4138302bu, 0x6f5d544bu}, {0xf5f9fe03u, 0xe2e7ecf0u, 0xc8d1d9deu, 0x9aacb5beu}},
    {{0x15100b06u, 0x28231e1au, 0x433a322du, 0x7260574du}, {0xf4f9fe03u, 0xe1e6ebf0u, 0xc6cfd8dcu, 0x97a9b3bcu}},
    {{0x15100b06u, 0x29241f1au, 0x453b332eu, 0x7663594fu}, {0xf4f9fe03u, 0xe0e5eaefu, 0xc4ced6dbu, 0x93a6b0bau}},
    {{0x0f0d0a07u, 0x1a171412u, 0x29241f1cu, 0x4239332eu}, {0xfd000305u, 0xf3f6f8fbu, 0xe4e9eef0u, 0xcad4d9dfu}},
    {{0x100d0a07u, 0x1b181513u, 0x2b25201eu, 0x463c3630u}, {0xfd000305u, 0xf2f5f7fau, 0xe2e7ecefu, 0xc7d1d7dcu}},
    {{0x100d0a07u, 0x1c191613u, 0x2d27221fu, 0x4a3e3933u}, {0xfcff0205u, 0xf1f4f7f9u, 0xe0e6ebeeu, 0xc3ced4dau}},
    {{0x110e0b08u, 0x1d1a1714u, 0x2f292320u, 0x4d413b35u}, {0xfcff0205u, 0xf0f3f6f9u, 0xdee4e9ecu, 0xc0cbd1d8u}},
    {{0x110e0b08u, 0x1e1b1815u, 0x312a2522u, 0x51443e37u}, {0xfbff0205u, 0xeef2f5f8u, 0xdce2e8ebu, 0xbcc8cfd5u}},
    {{0x120e0b08u, 0x1f1c1915u, 0x332c2623u, 0x5447413au}, {0xfbfe0205u, 0xedf1f4f7u, 0xdae1e6eau, 0xb9c5ccd3u}},
    {{0x120f0b08u, 0x211d1916u, 0x352e2824u, 0x584a433cu}, {0xfafe0105u, 0xecf0f3f7u, 0xd8dfe5e9u, 0xb5c2cad1u}},
    {{0x130f0b08u, 0x221e1a17u, 0x37302925u, 0x5b4d463eu}, {0xfafe0105u, 0xebeff2f6u, 0xd6dde4e7u, 0xb1bfc7ceu}},
    {{0x13100c08u, 0x231f1b17u, 0x39312b27u, 0x5f504841u}, {0xf9fd0105u, 0xeaeef2f5u, 0xd4dbe2e6u, 0xaebcc4ccu}},
    {{0x14100c08u, 0x24201c18u, 0x3b332c28u, 0x62534b43u}, {0xf9fd0105u, 0xe9edf1f5u, 0xd2dae1e5u, 0xaabac2cau}},
    {{0x14100c08u, 0x25211d19u, 0x3d352e29u, 0x66564e45u}, {0xf8fc0105u, 0xe8ecf0f4u, 0xd0d8dfe3u, 0xa7b7bfc7u}},
    {{0x15110c08u, 0x26221e19u, 0x3f362f2bu, 0x69595048u}, {0xf8fc0005u, 0xe6ebeff3u, 0xced6dee2u, 0xa3b4bcc5u}},
    {{0x15110d08u, 0x27231e1au, 0x4138302cu, 0x6d5c534au}, {0xf7fc0005u, 0xe5eaeef3u, 0xccd5dce1u, 0xa0b1bac3u}},
    {{0x16110d08u, 0x29241f1bu, 0x433a322du, 0x705f564cu}, {0xf7fb0005u, 0xe4e9edf2u, 0xcad3dbdfu, 0x9caeb7c0u}},
    {{0x17120d08u, 0x2a25201bu, 0x453c332fu, 0x7462584fu}, {0xf6fb0005u, 0xe3e8edf1u, 0xc8d1d9deu, 0x99abb4beu}},
    {{0x17120d08u, 0x2b26211cu, 0x473d3530u, 0x78655b51u}, {0xf6fb0004u, 0xe2e7ecf1u, 0xc6cfd8ddu, 0x95a8b2bcu}},
    {{0x110e0c09u, 0x1c191614u, 0x2b25211eu, 0x443a3530u}, {0xff020507u, 0xf5f7fafdu, 0xe6ebeff2u, 0xccd6dbe0u}},
    {{0x120f0c09u, 0x1d1a1714u, 0x2d27221fu, 0x483d3832u}, {0xff020407u, 0xf4f6f9fcu, 0xe4e9eef1u, 0xc8d3d9deu}},
    {{0x120f0c09u, 0x1e1b1815u, 0x2f292421u, 0x4b403a35u}, {0xfe010407u, 0xf2f5f8fbu, 0xe2e8edf0u, 0xc5d0d6dcu}},
    {{0x13100c09u, 0x1f1c1916u, 0x312a2522u, 0x4f433d37u}, {0xfe010407u, 0xf1f4f8fbu, 0xe0e6ebeeu, 0xc1cdd3d9u}},
    {{0x13100d09u, 0x201d1a16u, 0x332c2723u, 0x52464039u}, {0xfd000407u, 0xf0f3f7fau, 0xdee4eaedu, 0xbecad1d7u}},
    {{0x14100d09u, 0x211e1a17u, 0x352e2825u, 0x5649423cu}, {0xfd000307u, 0xeff2f6f9u, 0xdce2e8ecu, 0xbac7ced5u}},
    {{0x14110d09u, 0x221f1b18u, 0x37302a26u, 0x5a4c453eu}, {0xfc000307u, 0xeef1f5f9u, 0xdae1e7eau, 0xb7c4cbd2u}},
    {{0x15110d0au, 0x24201c18u, 0x39312b27u, 0x5d4f4840u}, {0xfcff0307u, 0xedf0f4f8u, 0xd8dfe5e9u, 0xb3c1c9d0u}},
    {{0x15110d0au, 0x25211d19u, 0x3b332c29u, 0x61524a43u}, {0xfbff0307u, 0xeceff3f7u, 0xd6dde4e8u, 0xb0bec6ceu}},
    {{0x16120e0au, 0x26221e1au, 0x3d352e2au, 0x64554d45u}, {0xfbff0307u, 0xeaeef3f7u, 0xd3dce2e6u, 0xacbbc3cbu}},
    {{0x16120e0au, 0x27231f1au, 0x3f362f2bu, 0x68585047u}, {0xfafe0207u, 0xe9eef2f6u, 0xd1dae1e5u, 0xa9b8c1c9u}},
    {{0x17120e0au, 0x28241f1bu, 0x4138312cu, 0x6b5b524au}, {0xfafe0207u, 0xe8edf1f5u, 0xcfd8e0e4u, 0xa5b5bec7u}},
    {{0x17130e0au, 0x2925201cu, 0x433a322eu, 0x6f5e554cu}, {0xf9fd0206u, 0xe7ecf0f5u, 0xcdd6dee3u, 0xa2b2bbc4u}},
    {{0x18130f0au, 0x2a26211cu, 0x453c342fu, 0x7261574eu}, {0xf8fd0206u, 0xe6ebeff4u, 0xcbd5dde1u, 0x9eb0b9c2u}},
    {{0x18140f0au, 0x2c27221du, 0x473d3530u, 0x76645a51u}, {0xf8fd0206u, 0xe5eaeef3u, 0xc9d3dbe0u, 0x9aadb6c0u}},
    {{0x19140f0au, 0x2d28231eu, 0x493f3732u, 0x79675d53u}, {0xf7fc0106u, 0xe4e9eef2u, 0xc7d1dadfu, 0x97aab4bdu}},
    {{0x13100e0bu, 0x1d1b1815u, 0x2c272320u, 0x463c3732u}, {0x01040609u, 0xf7f9fcfeu, 0xe8edf1f4u, 0xced8dde2u}},
    {{0x13110e0bu, 0x1f1c1916u, 0x2e292421u, 0x4a3f3a34u}, {0x01030609u, 0xf5f8fbfeu, 0xe5ebf0f3u, 0xcad5dae0u}},
    {{0x14110e0bu, 0x201d1a17u, 0x302b2623u, 0x4d423c36u}, {0x00030609u, 0xf4f7fafdu, 0xe3e9eef1u, 0xc7d2d8deu}},
    {{0x14110e0bu, 0x211e1b18u, 0x322c2724u, 0x51453f39u}, {0x00030609u, 0xf3f6f9fcu, 0xe1e8edf0u, 0xc3cfd5dbu}},
    {{0x15120e0bu, 0x221f1b18u, 0x352e2825u, 0x5448423bu}, {0xff020509u, 0xf2f5f8fcu, 0xdfe6ebefu, 0xc0ccd2d9u}},
    {{0x15120f0bu, 0x23201c19u, 0x37302a26u, 0x584b443du}, {0xfe020509u, 0xf1f4f8fbu, 0xdde4eaedu, 0xbcc9d0d7u}},
    {{0x16120f0bu, 0x24211d1au, 0x39312b28u, 0x5b4e4740u}, {0xfe020509u, 0xf0f3f7fau, 0xdbe2e9ecu, 0xb9c6cdd4u}},
    {{0x17130f0bu, 0x25221e1au, 0x3b332d29u, 0x5f514942u}, {0xfd010509u, 0xeff2f6fau, 0xd9e1e7ebu, 0xb5c3cad2u}},
    {{0x17130f0bu, 0x26231f1bu, 0x3d352e2au, 0x62544c44u}, {0xfd010509u, 0xedf1f5f9u, 0xd7dfe6eau, 0xb2c0c8d0u}},
    {{0x1814100bu, 0x2824201cu, 0x3f37302cu, 0x66574f47u}, {0xfc000408u, 0xecf0f4f8u, 0xd5dde4e8u, 0xaebdc5cdu}},
    {{0x1814100cu, 0x2925201cu, 0x4138312du, 0x695a5149u}, {0xfc000408u, 0xebeff4f8u, 0xd3dce3e7u, 0xaabac3cbu}},
    {{0x1914100cu, 0x2a26211du, 0x433a332eu, 0x6d5d544bu}, {0xfb000408u, 0xeaeef3f7u, 0xd1dae1e6u, 0xa7b7c0c9u}},
    {{0x1915100cu, 0x2b27221eu, 0x453c3430u, 0x7160574eu}, {0xfbff0408u, 0xe9edf2f6u, 0xcfd8e0e4u, 0xa3b4bdc6u}},
    {{0x1a15100cu, 0x2c28231eu, 0x473d3531u, 0x74635950u}, {0xfaff0408u, 0xe8ecf1f6u, 0xcdd6dee3u, 0xa0b1bbc4u}},
    {{0x1a15110cu, 0x2d29241fu, 0x493f3732u, 0x78665c52u}, {0xfaff0308u, 0xe7ebf0f5u, 0xcbd5dde2u, 0x9caeb8c2u}},
    {{0x1b16110cu, 0x2e2a2520u, 0x4b413833u, 0x7b685f55u}, {0xf9fe0308u, 0xe5eaeff4u, 0xc9d3dce0u, 0x99abb5bfu}},
    {{0x15120f0du, 0x1f1d1a17u, 0x2e292422u, 0x483e3933u}, {0x0306080bu, 0xf8fbfe00u, 0xe9eff3f6u, 0xd0dadfe4u}},
    {{0x1512100du, 0x201e1b18u, 0x302b2623u, 0x4b413b36u}, {0x0205080bu, 0xf7fafd00u, 0xe7edf2f4u, 0xccd7dce2u}},
    {{0x1613100du, 0x211f1c19u, 0x322c2724u, 0x4f443e38u}, {0x0205080bu, 0xf6f9fcffu, 0xe5ebf0f3u, 0xc9d4dadfu}},
    {{0x1613100du, 0x23201c19u, 0x342e2926u, 0x5347413au}, {0x0104080bu, 0xf5f8fbfeu, 0xe3e9eff2u, 0xc5d1d7ddu}},
    {{0x1713100du, 0x24201d1au, 0x36302a27u, 0x564a433du}, {0x0104070bu, 0xf4f7fafeu, 0xe1e8edf1u, 0xc1ced4dbu}},
    {{0x1714100du, 0x25211e1bu, 0x38322c28u, 0x5a4d463fu}, {0x0004070au, 0xf3f6f9fdu, 0xdfe6ecefu, 0xbecbd2d8u}},
    {{0x1814110du, 0x26221f1bu, 0x3a332d2au, 0x5d504941u}, {0x0003070au, 0xf2f5f9fcu, 0xdde4eaeeu, 0xbac8cfd6u}},
    {{0x1815110du, 0x2723201cu, 0x3c352f2bu, 0x61534b44u}, {0xff03070au, 0xf0f4f8fcu, 0xdbe3e9edu, 0xb7c5ccd4u}},
    {{0x1915110du, 0x2824211du, 0x3e37302cu, 0x64564e46u}, {0xff03060au, 0xeff3f7fbu, 0xd9e1e8ebu, 0xb3c2cad1u}},
    {{0x1915110du, 0x2925211du, 0x4038312du, 0x68595148u}, {0xfe02060au, 0xeef2f6fau, 0xd7dfe6eau, 0xb0bfc7cfu}},
    {{0x1a16120du, 0x2b26221eu, 0x423a332fu, 0x6b5c534bu}, {0xfe02060au, 0xedf1f5f9u, 0xd5dde5e9u, 0xacbcc4cdu}},
    {{0x1a16120du, 0x2c27231fu, 0x443c3430u, 0x6f5e564du}, {0xfd01060au, 0xecf0f4f9u, 0xd3dce3e7u, 0xa9b9c2cau}},
    {{0x1b16120du, 0x2d28241fu, 0x473e3631u, 0x7261584fu}, {0xfd01060au, 0xebeff4f8u, 0xd1dae2e6u, 0xa5b6bfc8u}},
    {{0x1b17120eu, 0x2e292520u, 0x493f3733u, 0x76645b52u}, {0xfc01050au, 0xeaeef3f7u, 0xcfd8e0e5u, 0xa2b3bcc6u}},
    {{0x1c17120eu, 0x2f2a2621u, 0x4b413934u, 0x79675e54u}, {0xfc00050au, 0xe8edf2f7u, 0xcdd7dfe4u, 0x9eb0bac3u}},
    {{0x1c18130eu, 0x302b2621u, 0x4d433a35u, 0x7d6a6057u}, {0xfb00050au, 0xe7ecf1f6u, 0xcbd5dde2u, 0x9badb7c1u}},
    {{0x1614110fu, 0x211e1c19u, 0x302b2624u, 0x4a403b35u}, {0x05070a0du, 0xfafdff02u, 0xebf0f5f8u, 0xd1dbe1e6u}},
    {{0x1714110fu, 0x221f1d1au, 0x322c2825u, 0x4d433d38u}, {0x04070a0du, 0xf9fcff01u, 0xe9eff3f6u, 0xced8dee4u}},
    {{0x1815120fu, 0x23201d1au, 0x342e2926u, 0x5146403au}, {0x04070a0cu, 0xf8fbfe01u, 0xe7edf2f5u, 0xcad5dbe1u}},
    {{0x1815120fu, 0x24211e1bu, 0x36302b28u, 0x5449423cu}, {0x0306090cu, 0xf7fafd00u, 0xe5ebf1f4u, 0xc7d3d9dfu}},
    {{0x1915120fu, 0x26221f1cu, 0x38322c29u, 0x584c453fu}, {0x0306090cu, 0xf6f9fcffu, 0xe3eaeff2u, 0xc3d0d6ddu}},
    {{0x1916120fu, 0x2723201cu, 0x3a332e2au, 0x5b4f4841u}, {0x0205090cu, 0xf4f8fbffu, 0xe1e8eef1u, 0xc0cdd3dau}},
    {{0x1a16120fu, 0x2824211du, 0x3c352f2bu, 0x5f524a43u}, {0x0205090cu, 0xf3f7fafeu, 0xdfe6ecf0u, 0xbccad1d8u}},
    {{0x1a16130fu, 0x2925221eu, 0x3e37302du, 0x62544d46u}, {0x0105080cu, 0xf2f6fafdu, 0xdde4ebeeu, 0xb9c7ced6u}},
    {{0x1b17130fu, 0x2a26221fu, 0x4038322eu, 0x66575048u}, {0x0104080cu, 0xf1f5f9fdu, 0xdbe3e9edu, 0xb5c4cbd3u}},
    {{0x1b17130fu, 0x2b27231fu, 0x423a332fu, 0x6a5a524au}, {0x0004080cu, 0xf0f4f8fcu, 0xd9e1e8ecu, 0xb2c1c9d1u}},
    {{0x1c18130fu, 0x2c282420u, 0x443c3531u, 0x6d5d554du}, {0xff04080cu, 0xeff3f7fbu, 0xd7dfe6ebu, 0xaebec6cfu}},
    {{0x1c18140fu, 0x2e292521u, 0x463e3632u, 0x7160584fu}, {0xff03080cu, 0xeef2f6fbu, 0xd5dee5e9u, 0xabbbc4ccu}},
    {{0x1d18140fu, 0x2f2a2621u, 0x483f3833u, 0x74635a51u}, {0xfe03070cu, 0xecf1f5fau, 0xd3dce4e8u, 0xa7b8c1cau}},
    {{0x1d19140fu, 0x302b2722u, 0x4a413934u, 0x78665d54u}, {0xfe03070cu, 0xebf0f5f9u, 0xd1dae2e7u, 0xa3b5bec8u}},
    {{0x1e19140fu, 0x312c2723u, 0x4c433b36u, 0x7b696056u}, {0xfd02070cu, 0xeaeff4f9u, 0xcfd8e1e5u, 0xa0b2bcc5u}},
    {{0x1e19140fu, 0x322d2823u, 0x4e453c37u, 0x7f6c6258u}, {0xfd02070cu, 0xe9eef3f8u, 0xcdd7dfe4u, 0x9cafb9c3u}},
};

// Exact PTX `prmt.b32` + `lop3` 5-bit decoder (verified 0 mismatches across all 256 x 32 = 8,192
// selector/code pairs and 128,000 random b256-plane weights). Reuses `s` and `m3` across both halves.
__device__ __forceinline__ int32_t dec5_prmt_asm(uint4 lo_tbl, uint4 hi_tbl, uint32_t p, uint32_t hi4) {
    const uint32_t s = p & 0x7777u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    uint32_t m0;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(m0) : "r"(0x80808080u), "r"(0x80808080u), "r"(p));
    const uint32_t m3 = (m0 & 0x01010101u) * 0xFFu;
#else
    const uint32_t m3 = (((p & 0x0008u) >> 3) | ((p & 0x0080u) << 1) | ((p & 0x0800u) << 5) | ((p & 0x8000u) << 9)) * 0xFFu;
#endif
    const uint32_t m4 = (((hi4 & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
    const uint32_t lo_v = (__byte_perm(lo_tbl.x, lo_tbl.y, s) & ~m3) | (__byte_perm(lo_tbl.z, lo_tbl.w, s) & m3);
    const uint32_t hi_v = (__byte_perm(hi_tbl.x, hi_tbl.y, s) & ~m3) | (__byte_perm(hi_tbl.z, hi_tbl.w, s) & m3);
    return static_cast<int32_t>((lo_v & ~m4) | (hi_v & m4));
}

__device__ __forceinline__ void dec5_g16_prmt(
    uint4 lo_tbl, uint4 hi_tbl, uint2 pk, uint32_t hi16,
    int32_t& w0, int32_t& w1, int32_t& w2, int32_t& w3
) {
    w0 = dec5_prmt_asm(lo_tbl, hi_tbl, pk.x & 0xFFFFu, hi16 & 0xFu);
    w1 = dec5_prmt_asm(lo_tbl, hi_tbl, pk.x >> 16,     (hi16 >> 4) & 0xFu);
    w2 = dec5_prmt_asm(lo_tbl, hi_tbl, pk.y & 0xFFFFu, (hi16 >> 8) & 0xFu);
    w3 = dec5_prmt_asm(lo_tbl, hi_tbl, pk.y >> 16,     hi16 >> 12);
}
#endif

}  // namespace qwen4_hint
