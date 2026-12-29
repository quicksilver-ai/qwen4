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
        const int8_t* p = reinterpret_cast<const int8_t*>(codes_blk) + g8 * 8u;
        w0 = pack_i8x4(p[0], p[1], p[2], p[3]);
        w1 = pack_i8x4(p[4], p[5], p[6], p[7]);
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

}  // namespace qwen4_hint
