// SPDX-License-Identifier: Apache-2.0
// Exhaustive standalone 0-ULP CUDA parity test suite for HINT2–HINT8 v2 (SM75+ / Blackwell).
//
// Build & run on GPU box (strict IEEE, NO `--use_fast_math`):
//   RTX 5090 / PRO 6000 (sm_120a):
//     nvcc -std=c++20 -O3 -arch=sm_120a -I groups/qwen4_cuda/kernels \
//       groups/qwen4_cuda/kernels/test_hint2_8_parity.cu -o /tmp/test_hint2_8_parity && /tmp/test_hint2_8_parity
//   DGX Spark GB10 (sm_121a):
//     nvcc -std=c++20 -O3 -arch=sm_121a -I groups/qwen4_cuda/kernels \
//       groups/qwen4_cuda/kernels/test_hint2_8_parity.cu -o /tmp/test_hint2_8_parity && /tmp/test_hint2_8_parity
//   Universal WMMA portability check (any sm_75+ GPU):
//     nvcc -std=c++20 -O3 -arch=sm_75 -I groups/qwen4_cuda/kernels \
//       groups/qwen4_cuda/kernels/test_hint2_8_parity.cu -o /tmp/test_hint2_8_parity && /tmp/test_hint2_8_parity
//
// Tests covered (ALL 0-ULP / bit-exact):
//   (a) All 30,848 (sel, code) pairs across HINT2..HINT6 vs exact f64 HalfBitsShiftLut oracle.
//   (b) Full b256-plane + HINT2 G8 20-byte split-plane roundtrip across HINT2..HINT8.
//   (c) H256 FWHT + I8-H256-B256F quantizer (F32 & BF16 inputs, edge cases incl. all-zero floor).
//   (d) Dense GEMV (M=1,4,8,16), universal WMMA INT8 (M=16,17,64,65,256), and SM80+ mma.sync
//       INT8 (M=16,17,64,65,256) across Bits={4,5,6,8} (F32 & BF16) + cross-M row invariance.
//   (e) MoE GEMV (M=1,4,8), universal WMMA INT8, and SM80+ mma.sync INT8 (M=32,128) across
//       Bits={2,3,4,5,6,8} + mixed `--down-bits` (HINT4->HINT2 and HINT5->HINT3).
//   (f) Zero-LUT L4G16M8-B128F-V2 (76 B/row) PLE gather (BF16 & F32 outputs).

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "hint_v2_decode.cuh"
#include "hint_fwht256_quant.cu"
#include "hint_dense.cu"
#include "hint_moe.cu"
#include "hint_ple_v2.cu"
#include "hint_ops.cu"

using namespace qwen4_hint;

#define CHECK_CUDA(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

// ----------------------------------------------------------------------------
// Host reference oracles (exact f64 HalfBitsShiftLut, b256-plane, H256, B256F).
// ----------------------------------------------------------------------------

static double half_bits_to_f64(uint16_t bits16) {
    return static_cast<double>(half_bits_to_f32(bits16));
}

struct FormulaSpec {
    int bits;
    uint32_t step;
    uint32_t off;
    uint32_t ns;
    uint32_t nd;
    uint32_t b;
    int dm_bp;
};

static constexpr FormulaSpec kSpecs[] = {
    {2, 1792, 1536,  4,  8,  3, 44},
    {3,  672,  320, 16, 16, 10, 26},
    {4,  384,  192, 16, 16, 13, 18},
    {5,  212,   80, 16, 16, 17, 12},
    {6,  104,   40, 16, 16, 18,  8},
};

// Exact float64 `HalfBitsShiftLut.table()` from `turbonax:tools/quantize/formats/formula_lut.py`.
static std::vector<int8_t> build_f64_table(const FormulaSpec& sp) {
    fesetround(FE_TONEAREST);
    const uint32_t n_levels = 1u << sp.bits;
    const uint32_t n_mag    = 1u << (sp.bits - 1);
    const uint32_t rows     = sp.ns * sp.nd;
    const double dm         = static_cast<double>(sp.dm_bp) / 100.0;
    const double h_max      = half_bits_to_f64(static_cast<uint16_t>((n_mag - 1u) * sp.step + sp.off));

    std::vector<double> u(n_levels);
    for (uint32_t c = 0; c < n_levels; ++c) {
        const uint32_t t = c & (n_mag - 1u);
        const uint16_t bits16 = static_cast<uint16_t>((t * sp.step + sp.off) | (((c >> (sp.bits - 1)) & 1u) << 15));
        u[c] = half_bits_to_f64(bits16) / h_max;
    }

    std::vector<int8_t> tbl(rows * n_levels);
    for (uint32_t k = 0; k < sp.nd; ++k) {
        const double d = dm * (2.0 * static_cast<double>(k) - static_cast<double>(sp.nd - 1u)) /
                         static_cast<double>(sp.nd - 1u);
        for (uint32_t m = 0; m < sp.ns; ++m) {
            const double s = static_cast<double>(m + sp.b) / static_cast<double>(sp.ns - 1u + sp.b);
            const uint32_t row = k * sp.ns + m;
            for (uint32_t c = 0; c < n_levels; ++c) {
                const double x = (s * u[c] + d) * (126.8 / (1.0 + dm));
                const long q = std::lrint(x);
                if (q < -127 || q > 127) {
                    fprintf(stderr, "FATAL: f64 level out of [-127,127]: bits=%d row=%u c=%u q=%ld\n",
                            sp.bits, row, c, q);
                    exit(1);
                }
                tbl[row * n_levels + c] = static_cast<int8_t>(q);
            }
        }
    }
    return tbl;
}

static const FormulaSpec& spec_for_bits(int bits) {
    for (const auto& s : kSpecs) {
        if (s.bits == bits) return s;
    }
    fprintf(stderr, "unsupported bits=%d\n", bits);
    exit(1);
}

// Exact host `b256-plane` packer matching `turbonax:tools/quantize/formats/block_lut.py`.
static void pack_2b_plane(const uint8_t codes_256[256], uint8_t out_64[64]) {
    for (int g = 0; g < 16; ++g) {
        const uint8_t* w = codes_256 + g * 16;
        out_64[4 * g + 0] = static_cast<uint8_t>((w[0] & 3) | ((w[1] & 3) << 2) | ((w[2] & 3) << 4) | ((w[3] & 3) << 6));
        out_64[4 * g + 1] = static_cast<uint8_t>((w[8] & 3) | ((w[9] & 3) << 2) | ((w[10] & 3) << 4) | ((w[11] & 3) << 6));
        out_64[4 * g + 2] = static_cast<uint8_t>((w[4] & 3) | ((w[5] & 3) << 2) | ((w[6] & 3) << 4) | ((w[7] & 3) << 6));
        out_64[4 * g + 3] = static_cast<uint8_t>((w[12] & 3) | ((w[13] & 3) << 2) | ((w[14] & 3) << 4) | ((w[15] & 3) << 6));
    }
}

static void pack_4b_plane(const uint8_t codes_256[256], uint8_t out_128[128]) {
    for (int i = 0; i < 128; ++i) {
        out_128[i] = static_cast<uint8_t>((codes_256[2 * i] & 0xF) | ((codes_256[2 * i + 1] & 0xF) << 4));
    }
}

static void pack_1b_plane(const uint8_t bits_256[256], uint8_t out_32[32]) {
    for (int g = 0; g < 16; ++g) {
        const uint8_t* w = bits_256 + g * 16;
        uint8_t lo = 0, hi = 0;
        for (int j = 0; j < 8; ++j) {
            lo |= static_cast<uint8_t>((w[j] & 1) << j);
            hi |= static_cast<uint8_t>((w[8 + j] & 1) << j);
        }
        out_32[2 * g + 0] = lo;
        out_32[2 * g + 1] = hi;
    }
}

static void pack_block_b256_plane(const uint8_t codes_256[256], int bits, uint8_t* out_blk) {
    if (bits == 2) {
        pack_2b_plane(codes_256, out_blk);
    } else if (bits == 3) {
        uint8_t lo[256], hi[256];
        for (int i = 0; i < 256; ++i) {
            lo[i] = codes_256[i] & 3;
            hi[i] = (codes_256[i] >> 2) & 1;
        }
        pack_2b_plane(lo, out_blk);
        pack_1b_plane(hi, out_blk + 64);
    } else if (bits == 4) {
        pack_4b_plane(codes_256, out_blk);
    } else if (bits == 5) {
        uint8_t lo[256], hi[256];
        for (int i = 0; i < 256; ++i) {
            lo[i] = codes_256[i] & 15;
            hi[i] = (codes_256[i] >> 4) & 1;
        }
        pack_4b_plane(lo, out_blk);
        pack_1b_plane(hi, out_blk + 128);
    } else if (bits == 6) {
        uint8_t lo[256], hi[256];
        for (int i = 0; i < 256; ++i) {
            lo[i] = codes_256[i] & 15;
            hi[i] = (codes_256[i] >> 4) & 3;
        }
        pack_4b_plane(lo, out_blk);
        pack_2b_plane(hi, out_blk + 128);
    }
}

static void pack_mscales_g8_m5_block(const uint8_t sel_32[32], uint8_t out_20[20]) {
    for (int i = 0; i < 16; ++i) {
        out_20[i] = static_cast<uint8_t>((sel_32[2 * i] & 0xF) | ((sel_32[2 * i + 1] & 0xF) << 4));
    }
    for (int b = 0; b < 4; ++b) {
        uint8_t mask = 0;
        for (int j = 0; j < 8; ++j) {
            mask |= static_cast<uint8_t>(((sel_32[b * 8 + j] >> 4) & 1) << j);
        }
        out_20[16 + b] = mask;
    }
}

// Generate random packed weight matrix `[rows, K]` and return exact decoded `int8_t [rows, K]`.
struct PackedMatrix {
    std::vector<uint8_t> codes;
    std::vector<uint8_t> mscales;
    std::vector<int8_t> ref_i8;
};

static PackedMatrix make_random_packed_weights(int rows, int K, int bits, std::mt19937& rng) {
    const int nb = K / 256;
    PackedMatrix pm;
    pm.ref_i8.resize(static_cast<size_t>(rows) * K);

    if (bits == 8) {
        pm.codes.resize(static_cast<size_t>(rows) * K);
        std::uniform_int_distribution<int> dist(-127, 127);
        for (size_t i = 0; i < pm.ref_i8.size(); ++i) {
            int8_t v = static_cast<int8_t>(dist(rng));
            pm.ref_i8[i] = v;
            pm.codes[i] = static_cast<uint8_t>(v);
        }
        return pm;
    }

    const auto& sp = spec_for_bits(bits);
    const auto tbl = build_f64_table(sp);
    const uint32_t n_levels = 1u << bits;
    const uint32_t n_rows_lut = sp.ns * sp.nd;
    const int code_blk_bytes = 32 * bits;
    const int ms_blk_bytes = (bits == 2) ? 20 : 16;
    const int gs = (bits == 2) ? 8 : 16;
    const int ng = 256 / gs;

    pm.codes.resize(static_cast<size_t>(rows) * nb * code_blk_bytes);
    pm.mscales.resize(static_cast<size_t>(rows) * nb * ms_blk_bytes);

    std::uniform_int_distribution<int> code_dist(0, static_cast<int>(n_levels) - 1);
    std::uniform_int_distribution<int> sel_dist(0, static_cast<int>(n_rows_lut) - 1);

    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t c256[256];
            uint8_t sel[32];
            for (int g = 0; g < ng; ++g) {
                sel[g] = static_cast<uint8_t>(sel_dist(rng));
            }
            for (int i = 0; i < 256; ++i) {
                c256[i] = static_cast<uint8_t>(code_dist(rng));
                pm.ref_i8[static_cast<size_t>(r) * K + b * 256 + i] = tbl[sel[i / gs] * n_levels + c256[i]];
            }
            uint8_t* dst_c = pm.codes.data() + (static_cast<size_t>(r) * nb + b) * code_blk_bytes;
            uint8_t* dst_m = pm.mscales.data() + (static_cast<size_t>(r) * nb + b) * ms_blk_bytes;
            pack_block_b256_plane(c256, bits, dst_c);
            if (bits == 2) {
                pack_mscales_g8_m5_block(sel, dst_m);
            } else {
                memcpy(dst_m, sel, 16);
            }
        }
    }
    return pm;
}

// ----------------------------------------------------------------------------
// Test (a): Exhaustive 30,848 (sel, code) pairs on GPU.
// ----------------------------------------------------------------------------

template <int Bits>
__global__ void test_decode_all_pairs_kernel(int8_t* out_tbl) {
    using P = HintV2Params<Bits>;
    const uint32_t n_levels = 1u << Bits;
    const uint32_t total = P::ns * P::nd * n_levels;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t sel  = idx / n_levels;
    const uint32_t code = idx % n_levels;
    out_tbl[idx] = decode_level<Bits>(code, sel);
}

template <int Bits>
static int check_all_pairs_width() {
    const auto& sp = spec_for_bits(Bits);
    const auto ref = build_f64_table(sp);
    const size_t n = ref.size();

    int8_t* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_out, n));
    test_decode_all_pairs_kernel<Bits><<<static_cast<unsigned>((n + 255) / 256), 256>>>(d_out);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int8_t> got(n);
    CHECK_CUDA(cudaMemcpy(got.data(), d_out, n, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_out));

    int bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (got[i] != ref[i]) {
            if (bad < 5) {
                fprintf(stderr, "  FAIL HINT%d idx=%zu got=%d ref=%d\n", Bits, i, got[i], ref[i]);
            }
            bad++;
        }
    }
    printf("[a] HINT%d decode_level: %zu pairs, mismatches=%d\n", Bits, n, bad);
    return bad;
}

static int run_test_a_all_pairs() {
    int bad = 0;
    bad += check_all_pairs_width<2>();
    bad += check_all_pairs_width<3>();
    bad += check_all_pairs_width<4>();
    bad += check_all_pairs_width<5>();
    bad += check_all_pairs_width<6>();
    return bad;
}

// ----------------------------------------------------------------------------
// Test (b): Full b256-plane + HINT2 G8 20-byte roundtrip (unpack_block_256 + warp unpack).
// ----------------------------------------------------------------------------

template <int Bits>
__global__ void test_unpack_block_kernel(
    const uint8_t* codes,
    const uint8_t* mscales,
    int8_t* out_single,
    int8_t* out_warp,
    int n_blocks
) {
    using P = HintV2Params<Bits>;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= n_blocks) return;
    const uint8_t* c_blk = codes + static_cast<size_t>(b) * P::code_bytes_per_block;
    const uint8_t* m_blk = (Bits == 8) ? nullptr : (mscales + static_cast<size_t>(b) * P::mscales_bytes_per_block);

    if (threadIdx.x == 0) {
        unpack_block_256<Bits>(c_blk, m_blk, out_single + static_cast<size_t>(b) * 256);
    }
    const uint32_t lane = threadIdx.x;
    if (lane < 32u) {
        int32_t w0, w1;
        unpack_group8_i32x2<Bits>(c_blk, m_blk, lane, w0, w1);
        *reinterpret_cast<int2*>(out_warp + static_cast<size_t>(b) * 256 + lane * 8u) = make_int2(w0, w1);
    }
}

template <int Bits>
static int check_unpack_width(std::mt19937& rng) {
    const int n_blocks = 32;
    const int K = n_blocks * 256;
    auto pm = make_random_packed_weights(1, K, Bits, rng);

    uint8_t* d_c = nullptr;
    uint8_t* d_m = nullptr;
    int8_t* d_o1 = nullptr;
    int8_t* d_o2 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_c, pm.codes.size()));
    CHECK_CUDA(cudaMemcpy(d_c, pm.codes.data(), pm.codes.size(), cudaMemcpyHostToDevice));
    if (!pm.mscales.empty()) {
        CHECK_CUDA(cudaMalloc(&d_m, pm.mscales.size()));
        CHECK_CUDA(cudaMemcpy(d_m, pm.mscales.data(), pm.mscales.size(), cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaMalloc(&d_o1, K));
    CHECK_CUDA(cudaMalloc(&d_o2, K));

    test_unpack_block_kernel<Bits><<<n_blocks, 32>>>(d_c, d_m, d_o1, d_o2, n_blocks);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int8_t> got1(K), got2(K);
    CHECK_CUDA(cudaMemcpy(got1.data(), d_o1, K, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got2.data(), d_o2, K, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_c));
    if (d_m) CHECK_CUDA(cudaFree(d_m));
    CHECK_CUDA(cudaFree(d_o1));
    CHECK_CUDA(cudaFree(d_o2));

    int bad = 0;
    for (int i = 0; i < K; ++i) {
        if (got1[i] != pm.ref_i8[i] || got2[i] != pm.ref_i8[i]) {
            if (bad < 5) {
                fprintf(stderr, "  FAIL unpack HINT%d i=%d single=%d warp=%d ref=%d\n",
                        Bits, i, got1[i], got2[i], pm.ref_i8[i]);
            }
            bad++;
        }
    }
    printf("[b] HINT%d b256-plane + mscales roundtrip: %d weights, mismatches=%d\n", Bits, K, bad);
    return bad;
}

static int run_test_b_roundtrip(std::mt19937& rng) {
    int bad = 0;
    bad += check_unpack_width<2>(rng);
    bad += check_unpack_width<3>(rng);
    bad += check_unpack_width<4>(rng);
    bad += check_unpack_width<5>(rng);
    bad += check_unpack_width<6>(rng);
    bad += check_unpack_width<8>(rng);
    return bad;
}

// ----------------------------------------------------------------------------
// Test (c): H256 FWHT + I8-H256-B256F quantizer (F32 & BF16).
// ----------------------------------------------------------------------------

static void cpu_fwht256_quant(
    const std::vector<float>& x,
    int M, int K,
    std::vector<int8_t>& x_q,
    std::vector<float>& x_s_bm,
    std::vector<float>& x_s_rm
) {
    fesetround(FE_TONEAREST);
    const int nb = K / 256;
    x_q.resize(static_cast<size_t>(M) * K);
    x_s_bm.resize(static_cast<size_t>(nb) * M);
    x_s_rm.resize(static_cast<size_t>(M) * nb);

    const float inv_sqrt_256 = uint_bits_to_f32(kH256InvSqrtBits);
    const float floor_s      = uint_bits_to_f32(kScaleFloorBits);

    for (int m = 0; m < M; ++m) {
        for (int blk = 0; blk < nb; ++blk) {
            float buf[256];
            const uint32_t k0 = static_cast<uint32_t>(blk) * 256u;
            for (int i = 0; i < 256; ++i) {
                buf[i] = x[static_cast<size_t>(m) * K + k0 + i] * splitmix64_sign(k0 + static_cast<uint32_t>(i));
            }
            for (int j = 0; j < 8; ++j) {
                const int stride = 1 << j;
                for (int base = 0; base < 256; base += 2 * stride) {
                    for (int i = 0; i < stride; ++i) {
                        const float p = buf[base + i];
                        const float r = buf[base + i + stride];
                        buf[base + i]          = p + r;
                        buf[base + i + stride] = p - r;
                    }
                }
            }
            float amax = 0.0f;
            for (int i = 0; i < 256; ++i) {
                buf[i] = buf[i] * inv_sqrt_256;
                amax = std::fmax(amax, std::fabs(buf[i]));
            }
            const float s = std::fmax(amax / 127.0f, floor_s);
            const float inv = 1.0f / s;
            for (int i = 0; i < 256; ++i) {
                long qi = std::lrintf(buf[i] * inv);
                if (qi < -127) qi = -127;
                if (qi > 127) qi = 127;
                x_q[static_cast<size_t>(m) * K + k0 + i] = static_cast<int8_t>(qi);
            }
            x_s_bm[static_cast<size_t>(blk) * M + m] = s;
            x_s_rm[static_cast<size_t>(m) * nb + blk] = s;
        }
    }
}

static int run_test_c_fwht(std::mt19937& rng) {
    int bad = 0;
    const int Ms[] = {1, 7, 16, 65};
    const int Ks[] = {256, 512, 2048};
    std::normal_distribution<float> nd(0.0f, 1.5f);

    for (int M : Ms) {
        for (int K : Ks) {
            const int nb = K / 256;
            std::vector<float> h_x_f32(static_cast<size_t>(M) * K);
            std::vector<uint16_t> h_x_bf16(static_cast<size_t>(M) * K);
            std::vector<float> h_x_bf16_as_f32(static_cast<size_t>(M) * K);
            for (size_t i = 0; i < h_x_f32.size(); ++i) {
                h_x_f32[i] = nd(rng);
                h_x_bf16[i] = f32_to_bf16_bits_rne(h_x_f32[i]);
                h_x_bf16_as_f32[i] = bf16_bits_to_f32(h_x_bf16[i]);
            }
            // Edge case: force row 0 block 0 to all zeros to verify exact 1e-20f scale floor.
            for (int i = 0; i < 256; ++i) {
                h_x_f32[i] = 0.0f;
                h_x_bf16[i] = 0u;
                h_x_bf16_as_f32[i] = 0.0f;
            }

            std::vector<int8_t> ref_q_f32, ref_q_bf16;
            std::vector<float> ref_bm_f32, ref_rm_f32, ref_bm_bf16, ref_rm_bf16;
            cpu_fwht256_quant(h_x_f32, M, K, ref_q_f32, ref_bm_f32, ref_rm_f32);
            cpu_fwht256_quant(h_x_bf16_as_f32, M, K, ref_q_bf16, ref_bm_bf16, ref_rm_bf16);

            float* d_xf = nullptr;
            __nv_bfloat16* d_xb = nullptr;
            int8_t* d_q = nullptr;
            float* d_sbm = nullptr;
            float* d_srm = nullptr;
            CHECK_CUDA(cudaMalloc(&d_xf, h_x_f32.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_xb, h_x_bf16.size() * sizeof(uint16_t)));
            CHECK_CUDA(cudaMalloc(&d_q, h_x_f32.size()));
            CHECK_CUDA(cudaMalloc(&d_sbm, static_cast<size_t>(nb) * M * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_srm, static_cast<size_t>(M) * nb * sizeof(float)));

            CHECK_CUDA(cudaMemcpy(d_xf, h_x_f32.data(), h_x_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_xb, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

            dim3 grid(nb, (M + kFwhtWarpsPerCta - 1) / kFwhtWarpsPerCta, 1);
            dim3 block(32, kFwhtWarpsPerCta, 1);

            // F32 path
            hint_fwht256_quant_f32_kernel<<<grid, block>>>(d_xf, d_q, d_sbm, d_srm, M, K);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<int8_t> got_q(h_x_f32.size());
            std::vector<float> got_bm(static_cast<size_t>(nb) * M), got_rm(static_cast<size_t>(M) * nb);
            CHECK_CUDA(cudaMemcpy(got_q.data(), d_q, got_q.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_bm.data(), d_sbm, got_bm.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_rm.data(), d_srm, got_rm.size() * sizeof(float), cudaMemcpyDeviceToHost));

            int q_bad = 0, s_bad = 0;
            for (size_t i = 0; i < got_q.size(); ++i) if (got_q[i] != ref_q_f32[i]) q_bad++;
            for (size_t i = 0; i < got_bm.size(); ++i) {
                if (f32_to_uint_bits(got_bm[i]) != f32_to_uint_bits(ref_bm_f32[i])) s_bad++;
                if (f32_to_uint_bits(got_rm[i]) != f32_to_uint_bits(ref_rm_f32[i])) s_bad++;
            }

            // BF16 path
            hint_fwht256_quant_bf16_kernel<<<grid, block>>>(d_xb, d_q, d_sbm, d_srm, M, K);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(got_q.data(), d_q, got_q.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_bm.data(), d_sbm, got_bm.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_rm.data(), d_srm, got_rm.size() * sizeof(float), cudaMemcpyDeviceToHost));

            for (size_t i = 0; i < got_q.size(); ++i) if (got_q[i] != ref_q_bf16[i]) q_bad++;
            for (size_t i = 0; i < got_bm.size(); ++i) {
                if (f32_to_uint_bits(got_bm[i]) != f32_to_uint_bits(ref_bm_bf16[i])) s_bad++;
                if (f32_to_uint_bits(got_rm[i]) != f32_to_uint_bits(ref_rm_bf16[i])) s_bad++;
            }

            CHECK_CUDA(cudaFree(d_xf));
            CHECK_CUDA(cudaFree(d_xb));
            CHECK_CUDA(cudaFree(d_q));
            CHECK_CUDA(cudaFree(d_sbm));
            CHECK_CUDA(cudaFree(d_srm));

            if (q_bad || s_bad) {
                fprintf(stderr, "  FAIL FWHT M=%d K=%d q_bad=%d s_bad=%d\n", M, K, q_bad, s_bad);
            }
            bad += q_bad + s_bad;
        }
    }
    printf("[c] H256 FWHT + I8-H256-B256F (F32 & BF16, 12 shapes + 0-floor): mismatches=%d\n", bad);
    return bad;
}

// ----------------------------------------------------------------------------
// Test (d): Dense GEMV, universal WMMA INT8, and SM80+ mma.sync INT8 (Bits 4,5,6,8).
// ----------------------------------------------------------------------------

static std::vector<float> cpu_dense_b256f(
    const std::vector<int8_t>& x_q,
    const std::vector<float>& x_s_bm,
    const std::vector<int8_t>& w_i8,
    const std::vector<float>& w_s_bm,
    int M, int N, int K
) {
    const int nb = K / 256;
    std::vector<float> out(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int g = 0; g < nb; ++g) {
                int32_t dot = 0;
                const int8_t* xp = x_q.data() + static_cast<size_t>(m) * K + g * 256;
                const int8_t* wp = w_i8.data() + static_cast<size_t>(n) * K + g * 256;
                for (int i = 0; i < 256; ++i) {
                    dot += static_cast<int32_t>(xp[i]) * static_cast<int32_t>(wp[i]);
                }
                const float xs = x_s_bm[static_cast<size_t>(g) * M + m];
                const float ws = w_s_bm[static_cast<size_t>(g) * N + n];
                const float p_g = xs * ws;
                acc = std::fmaf(static_cast<float>(dot), p_g, acc);
            }
            out[static_cast<size_t>(m) * N + n] = acc;
        }
    }
    return out;
}

template <int Bits>
static void launch_dense_f32(
    int mode,  // 0=gemv, 1=wmma, 2=tc
    const int8_t* x_q, const float* x_s,
    const uint8_t* wc, const uint8_t* wm, const float* ws,
    float* y, int M, int N, int K
);

#define INSTANTIATE_DENSE_DISPATCH(BITS)                                                           \
    template <>                                                                                    \
    void launch_dense_f32<BITS>(                                                                   \
        int mode, const int8_t* x_q, const float* x_s,                                             \
        const uint8_t* wc, const uint8_t* wm, const float* ws,                                     \
        float* y, int M, int N, int K                                                              \
    ) {                                                                                            \
        if (mode == 0) {                                                                           \
            dim3 g((N + 3) / 4, (M + 15) / 16, 1);                                                 \
            hint_dense_gemv_w##BITS##_f32<<<g, 128>>>(x_q, x_s, wc, wm, ws, y, M, N, K);           \
        } else if (mode == 1) {                                                                    \
            dim3 g((N + 63) / 64, (M + 63) / 64, 1);                                               \
            hint_dense_gemm_wmma_w##BITS##_f32<<<g, 256>>>(x_q, x_s, wc, wm, ws, y, M, N, K);      \
        } else if (mode == 2) {                                                                    \
            dim3 g((N + 63) / 64, (M + 63) / 64, 1);                                               \
            hint_dense_gemm_tc_w##BITS##_f32<<<g, 256>>>(x_q, x_s, wc, wm, ws, y, M, N, K);        \
        } else if (mode == 3) {                                                                    \
            dim3 g((N + 31) / 32, 1, 1);                                                           \
            hint_dense_verify_tc_w##BITS##_f32<<<g, 64>>>(x_q, x_s, wc, wm, ws, y, M, N, K);       \
        } else {                                                                                   \
            dim3 g((N + 15) / 16, 1, 1);                                                           \
            hint_dense_verify_tc_ks2_w##BITS##_f32<<<g, 64>>>(x_q, x_s, wc, wm, ws, y, M, N, K);   \
        }                                                                                          \
    }

INSTANTIATE_DENSE_DISPATCH(4)
INSTANTIATE_DENSE_DISPATCH(5)
INSTANTIATE_DENSE_DISPATCH(6)
INSTANTIATE_DENSE_DISPATCH(8)

template <int Bits>
static void launch_dense_bf16(
    int mode,
    const int8_t* x_q, const float* x_s,
    const uint8_t* wc, const uint8_t* wm, const float* ws,
    __nv_bfloat16* y, int M, int N, int K
);

#define INSTANTIATE_DENSE_BF16_DISPATCH(BITS)                                                      \
    template <>                                                                                    \
    void launch_dense_bf16<BITS>(                                                                  \
        int mode, const int8_t* x_q, const float* x_s,                                             \
        const uint8_t* wc, const uint8_t* wm, const float* ws,                                     \
        __nv_bfloat16* y, int M, int N, int K                                                      \
    ) {                                                                                            \
        if (mode == 0) {                                                                           \
            dim3 g((N + 3) / 4, (M + 15) / 16, 1);                                                 \
            hint_dense_gemv_w##BITS##_bf16<<<g, 128>>>(x_q, x_s, wc, wm, ws, y, M, N, K);          \
        } else if (mode == 1) {                                                                    \
            dim3 g((N + 63) / 64, (M + 63) / 64, 1);                                               \
            hint_dense_gemm_wmma_w##BITS##_bf16<<<g, 256>>>(x_q, x_s, wc, wm, ws, y, M, N, K);     \
        } else if (mode == 2) {                                                                    \
            dim3 g((N + 63) / 64, (M + 63) / 64, 1);                                               \
            hint_dense_gemm_tc_w##BITS##_bf16<<<g, 256>>>(x_q, x_s, wc, wm, ws, y, M, N, K);       \
        } else if (mode == 3) {                                                                    \
            dim3 g((N + 31) / 32, 1, 1);                                                           \
            hint_dense_verify_tc_w##BITS##_bf16<<<g, 64>>>(x_q, x_s, wc, wm, ws, y, M, N, K);      \
        } else {                                                                                   \
            dim3 g((N + 15) / 16, 1, 1);                                                           \
            hint_dense_verify_tc_ks2_w##BITS##_bf16<<<g, 64>>>(x_q, x_s, wc, wm, ws, y, M, N, K);  \
        }                                                                                          \
    }

INSTANTIATE_DENSE_BF16_DISPATCH(4)
INSTANTIATE_DENSE_BF16_DISPATCH(5)
INSTANTIATE_DENSE_BF16_DISPATCH(6)
INSTANTIATE_DENSE_BF16_DISPATCH(8)

template <int Bits>
static int check_dense_width(std::mt19937& rng) {
    struct Shape { int M, N, K; bool run_gemv; bool run_gemm; };
    const Shape shapes[] = {
        {  1, 131,  512, true,  true},
        {  4, 128, 1024, true,  true},
        {  8,  67,  768, true,  true},
        { 16, 192, 2048, true,  true},
        { 17, 131, 2048, false, true},
        { 64, 128,  512, false, true},
        { 65, 131, 1024, false, true},
        {256, 131,  512, false, true},
    };
    std::uniform_int_distribution<int> q_dist(-127, 127);
    std::uniform_real_distribution<float> s_dist(1e-4f, 0.25f);

    int bad = 0;
    for (const auto& sh : shapes) {
        const int M = sh.M, N = sh.N, K = sh.K, nb = K / 256;
        auto pm = make_random_packed_weights(N, K, Bits, rng);

        std::vector<int8_t> x_q(static_cast<size_t>(M) * K);
        for (auto& v : x_q) v = static_cast<int8_t>(q_dist(rng));
        std::vector<float> x_s(static_cast<size_t>(nb) * M);
        for (auto& v : x_s) v = s_dist(rng);
        std::vector<float> w_s(static_cast<size_t>(nb) * N);
        for (auto& v : w_s) v = s_dist(rng);
        // Inject large alternating-sign canceling block scales on row 0 (B9) so any K-block
        // accumulation-order discrepancy between GEMV, WMMA, mma.sync, and CPU is caught at 0-ULP.
        if (nb >= 4) {
            for (int g = 0; g < nb; ++g) {
                x_s[static_cast<size_t>(g) * M + 0] = (g & 1) ? -12.5f : 12.5f;
            }
        }

        const auto ref_f32 = cpu_dense_b256f(x_q, x_s, pm.ref_i8, w_s, M, N, K);

        int8_t* d_xq = nullptr;
        float *d_xs = nullptr, *d_ws = nullptr, *d_yf = nullptr;
        uint8_t *d_wc = nullptr, *d_wm = nullptr;
        __nv_bfloat16* d_yb = nullptr;
        CHECK_CUDA(cudaMalloc(&d_xq, x_q.size()));
        CHECK_CUDA(cudaMalloc(&d_xs, x_s.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ws, w_s.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_wc, pm.codes.size()));
        if (!pm.mscales.empty()) CHECK_CUDA(cudaMalloc(&d_wm, pm.mscales.size()));
        CHECK_CUDA(cudaMalloc(&d_yf, ref_f32.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_yb, ref_f32.size() * sizeof(uint16_t)));

        CHECK_CUDA(cudaMemcpy(d_xq, x_q.data(), x_q.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_xs, x_s.data(), x_s.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ws, w_s.data(), w_s.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wc, pm.codes.data(), pm.codes.size(), cudaMemcpyHostToDevice));
        if (d_wm) CHECK_CUDA(cudaMemcpy(d_wm, pm.mscales.data(), pm.mscales.size(), cudaMemcpyHostToDevice));

        std::vector<float> got_f(ref_f32.size());
        std::vector<uint16_t> got_b(ref_f32.size());
        std::vector<float> row0_by_mode[5];
        const char* mode_names[5] = {"gemv", "wmma", "mma.sync", "verify_tc", "verify_tc_ks2"};

        for (int mode = 0; mode < 5; ++mode) {
            if (mode == 0 && !sh.run_gemv) continue;
            if ((mode == 1 || mode == 2) && !sh.run_gemm) continue;
            if ((mode == 3 || mode == 4) && (M < 1 || M > 8)) continue;
#if !defined(__CUDA_ARCH__)
            // Run verify_tc only on SM80+ GPUs
            cudaDeviceProp dp{};
            cudaGetDeviceProperties(&dp, 0);
            if ((mode == 3 || mode == 4) && dp.major < 8) continue;
#endif

            launch_dense_f32<Bits>(mode, d_xq, d_xs, d_wc, d_wm, d_ws, d_yf, M, N, K);
            launch_dense_bf16<Bits>(mode, d_xq, d_xs, d_wc, d_wm, d_ws, d_yb, M, N, K);
            CHECK_CUDA(cudaDeviceSynchronize());

            CHECK_CUDA(cudaMemcpy(got_f.data(), d_yf, got_f.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_b.data(), d_yb, got_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            row0_by_mode[mode].assign(got_f.begin(), got_f.begin() + N);

            int f_bad = 0, b_bad = 0;
            for (size_t i = 0; i < ref_f32.size(); ++i) {
                if (f32_to_uint_bits(got_f[i]) != f32_to_uint_bits(ref_f32[i])) f_bad++;
                if (got_b[i] != f32_to_bf16_bits_rne(ref_f32[i])) b_bad++;
            }
            if (f_bad || b_bad) {
                fprintf(stderr, "  FAIL dense HINT%d %s M=%d N=%d K=%d f32_bad=%d bf16_bad=%d\n",
                        Bits, mode_names[mode], M, N, K, f_bad, b_bad);
            }
            bad += f_bad + b_bad;
        }

        // Cross-M row invariance: run M=1 on row 0 and assert bit-identical match with M=16 GEMV/WMMA/mma.sync.
        if (M == 16) {
            std::vector<float> x_s_m1(nb);
            for (int g = 0; g < nb; ++g) x_s_m1[g] = x_s[static_cast<size_t>(g) * M + 0];
            float *d_xs1 = nullptr, *d_y1 = nullptr;
            CHECK_CUDA(cudaMalloc(&d_xs1, nb * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_y1, N * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_xs1, x_s_m1.data(), nb * sizeof(float), cudaMemcpyHostToDevice));
            launch_dense_f32<Bits>(0, d_xq, d_xs1, d_wc, d_wm, d_ws, d_y1, 1, N, K);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> got_m1(N);
            CHECK_CUDA(cudaMemcpy(got_m1.data(), d_y1, N * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaFree(d_xs1));
            CHECK_CUDA(cudaFree(d_y1));
            for (int mode = 0; mode < 3; ++mode) {
                for (int n = 0; n < N; ++n) {
                    if (f32_to_uint_bits(got_m1[n]) != f32_to_uint_bits(row0_by_mode[mode][n])) {
                        bad++;
                    }
                }
            }
        }

        CHECK_CUDA(cudaFree(d_xq));
        CHECK_CUDA(cudaFree(d_xs));
        CHECK_CUDA(cudaFree(d_ws));
        CHECK_CUDA(cudaFree(d_wc));
        if (d_wm) CHECK_CUDA(cudaFree(d_wm));
        CHECK_CUDA(cudaFree(d_yf));
        CHECK_CUDA(cudaFree(d_yb));
    }
    printf("[d] Dense HINT%d (GEMV + WMMA + mma.sync, F32 & BF16, 6 shapes): mismatches=%d\n", Bits, bad);
    return bad;
}

static int run_test_d_dense(std::mt19937& rng) {
    int bad = 0;
    bad += check_dense_width<4>(rng);
    bad += check_dense_width<5>(rng);
    bad += check_dense_width<6>(rng);
    bad += check_dense_width<8>(rng);
    return bad;
}

// ----------------------------------------------------------------------------
// Test (e): Grouped MoE GEMV, WMMA, and mma.sync (Bits 2..8 + mixed --down-bits).
// ----------------------------------------------------------------------------

template <int Bits>
static void launch_moe_f32(
    int mode,  // 0=gemv, 1=wmma, 2=tc
    const int8_t* x_q, const float* x_s,
    const uint8_t* wc, const uint8_t* wm, const float* ws,
    const int32_t* expert_ids, const int32_t* x_row_ids,
    const int32_t* tile_exp, const int32_t* tile_start, const int32_t* tile_cnt,
    const int32_t* sorted_xr, const int32_t* sorted_out,
    float* y, int num_pairs, int num_tiles, int N, int K, int xs_sr, int xs_sb
);

#define INSTANTIATE_MOE_DISPATCH(BITS)                                                             \
    template <>                                                                                    \
    void launch_moe_f32<BITS>(                                                                     \
        int mode, const int8_t* x_q, const float* x_s,                                             \
        const uint8_t* wc, const uint8_t* wm, const float* ws,                                     \
        const int32_t* expert_ids, const int32_t* x_row_ids,                                       \
        const int32_t* tile_exp, const int32_t* tile_start, const int32_t* tile_cnt,               \
        const int32_t* sorted_xr, const int32_t* sorted_out,                                       \
        float* y, int num_pairs, int num_tiles, int N, int K, int xs_sr, int xs_sb                 \
    ) {                                                                                            \
        if (mode == 0) {                                                                           \
            dim3 g((N + 3) / 4, num_pairs, 1);                                                     \
            hint_moe_gemv_w##BITS##_f32<<<g, 128>>>(                                               \
                x_q, x_s, wc, wm, ws, expert_ids, x_row_ids, y, num_pairs, N, K, xs_sr, xs_sb);    \
        } else if (mode == 1) {                                                                    \
            dim3 g((N + 63) / 64, num_tiles, 1);                                                   \
            hint_moe_gemm_wmma_w##BITS##_f32<<<g, 256>>>(                                          \
                x_q, x_s, wc, wm, ws, tile_exp, tile_start, tile_cnt, sorted_xr, sorted_out,       \
                y, num_tiles, N, K, xs_sr, xs_sb);                                                 \
        } else {                                                                                   \
            dim3 g((N + 63) / 64, num_tiles, 1);                                                   \
            hint_moe_gemm_tc_w##BITS##_f32<<<g, 256>>>(                                            \
                x_q, x_s, wc, wm, ws, tile_exp, tile_start, tile_cnt, sorted_xr, sorted_out,       \
                y, num_tiles, N, K, xs_sr, xs_sb);                                                 \
        }                                                                                          \
    }

INSTANTIATE_MOE_DISPATCH(2)
INSTANTIATE_MOE_DISPATCH(3)
INSTANTIATE_MOE_DISPATCH(4)
INSTANTIATE_MOE_DISPATCH(5)
INSTANTIATE_MOE_DISPATCH(6)
INSTANTIATE_MOE_DISPATCH(8)

template <int Bits>
static int check_moe_width(std::mt19937& rng, int M_tokens, int topk, int E, int N, int K, const char* tag) {
    const int num_pairs = M_tokens * topk;
    const int nb = K / 256;
    auto pm = make_random_packed_weights(E * N, K, Bits, rng);

    std::uniform_int_distribution<int> q_dist(-127, 127);
    std::uniform_real_distribution<float> s_dist(1e-4f, 0.25f);
    std::uniform_int_distribution<int> e_dist(0, E - 1);

    std::vector<int8_t> x_q(static_cast<size_t>(M_tokens) * K);
    for (auto& v : x_q) v = static_cast<int8_t>(q_dist(rng));
    // Test row-major x_s `[M_tokens, nb]` (xs_sr = nb, xs_sb = 1).
    std::vector<float> x_s(static_cast<size_t>(M_tokens) * nb);
    for (auto& v : x_s) v = s_dist(rng);
    // Expert scales are row-major `[E, N, nb]`.
    std::vector<float> w_s(static_cast<size_t>(E) * N * nb);
    for (auto& v : w_s) v = s_dist(rng);

    std::vector<int32_t> expert_ids(num_pairs), x_row_ids(num_pairs);
    for (int t = 0; t < M_tokens; ++t) {
        for (int k = 0; k < topk; ++k) {
            const int p = t * topk + k;
            expert_ids[p] = e_dist(rng);
            x_row_ids[p] = t;
        }
    }

    // Build sorted expert tiles (`BM = 64`).
    std::vector<std::vector<int>> buckets(E);
    for (int p = 0; p < num_pairs; ++p) buckets[expert_ids[p]].push_back(p);
    std::vector<int32_t> tile_exp, tile_start, tile_cnt, sorted_xr, sorted_out;
    for (int e = 0; e < E; ++e) {
        const auto& b = buckets[e];
        for (size_t off = 0; off < b.size(); off += 64) {
            const int cnt = static_cast<int>(std::min<size_t>(64, b.size() - off));
            tile_exp.push_back(e);
            tile_start.push_back(static_cast<int32_t>(sorted_xr.size()));
            tile_cnt.push_back(cnt);
            for (int i = 0; i < cnt; ++i) {
                const int p = b[off + i];
                sorted_xr.push_back(x_row_ids[p]);
                sorted_out.push_back(p);
            }
        }
    }
    const int num_tiles = static_cast<int>(tile_exp.size());

    // Exact CPU reference.
    std::vector<float> ref(static_cast<size_t>(num_pairs) * N, 0.0f);
    for (int p = 0; p < num_pairs; ++p) {
        const int e = expert_ids[p];
        const int xr = x_row_ids[p];
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            const size_t w_row = static_cast<size_t>(e) * N + n;
            for (int g = 0; g < nb; ++g) {
                int32_t dot = 0;
                const int8_t* xp = x_q.data() + static_cast<size_t>(xr) * K + g * 256;
                const int8_t* wp = pm.ref_i8.data() + w_row * K + g * 256;
                for (int i = 0; i < 256; ++i) dot += static_cast<int32_t>(xp[i]) * static_cast<int32_t>(wp[i]);
                const float xs = x_s[static_cast<size_t>(xr) * nb + g];
                const float ws = w_s[w_row * nb + g];
                acc = std::fmaf(static_cast<float>(dot), xs * ws, acc);
            }
            ref[static_cast<size_t>(p) * N + n] = acc;
        }
    }

    int8_t* d_xq = nullptr;
    float *d_xs = nullptr, *d_ws = nullptr, *d_y = nullptr;
    uint8_t *d_wc = nullptr, *d_wm = nullptr;
    int32_t *d_eid = nullptr, *d_xrid = nullptr, *d_te = nullptr, *d_ts = nullptr, *d_tc = nullptr, *d_sxr = nullptr, *d_sout = nullptr;

    CHECK_CUDA(cudaMalloc(&d_xq, x_q.size()));
    CHECK_CUDA(cudaMalloc(&d_xs, x_s.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ws, w_s.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wc, pm.codes.size()));
    if (!pm.mscales.empty()) CHECK_CUDA(cudaMalloc(&d_wm, pm.mscales.size()));
    CHECK_CUDA(cudaMalloc(&d_y, ref.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_eid, expert_ids.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_xrid, x_row_ids.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_te, tile_exp.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ts, tile_start.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tc, tile_cnt.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sxr, sorted_xr.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sout, sorted_out.size() * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpy(d_xq, x_q.data(), x_q.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xs, x_s.data(), x_s.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ws, w_s.data(), w_s.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wc, pm.codes.data(), pm.codes.size(), cudaMemcpyHostToDevice));
    if (d_wm) CHECK_CUDA(cudaMemcpy(d_wm, pm.mscales.data(), pm.mscales.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_eid, expert_ids.data(), expert_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xrid, x_row_ids.data(), x_row_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_te, tile_exp.data(), tile_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ts, tile_start.data(), tile_start.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tc, tile_cnt.data(), tile_cnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sxr, sorted_xr.data(), sorted_xr.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sout, sorted_out.data(), sorted_out.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<float> got(ref.size());
    const char* mode_names[3] = {"gemv", "wmma", "mma.sync"};
    int bad = 0;
    for (int mode = 0; mode < 3; ++mode) {
        CHECK_CUDA(cudaMemset(d_y, 0, ref.size() * sizeof(float)));
        launch_moe_f32<Bits>(mode, d_xq, d_xs, d_wc, d_wm, d_ws, d_eid, d_xrid,
                             d_te, d_ts, d_tc, d_sxr, d_sout, d_y, num_pairs, num_tiles, N, K, nb, 1);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int mbad = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (f32_to_uint_bits(got[i]) != f32_to_uint_bits(ref[i])) mbad++;
        }
        if (mbad) {
            fprintf(stderr, "  FAIL MoE %s HINT%d %s M=%d N=%d K=%d bad=%d\n",
                    tag, Bits, mode_names[mode], M_tokens, N, K, mbad);
        }
        bad += mbad;
    }

    // Also test `hint_moe_group_small_kernel` + `hint_moe_gemv_grouped` + `hint_moe_verify_tc` on decode/verify (num_pairs <= 64)
    if (num_pairs <= 64 && topk == 8) {
        int32_t *d_uexp = nullptr, *d_uoff = nullptr, *d_upair = nullptr, *d_ucnt = nullptr;
        CHECK_CUDA(cudaMalloc(&d_uexp, 64 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_uoff, 65 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_upair, 64 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ucnt, sizeof(int32_t)));
        hint_moe_group_small_kernel<<<1, 256>>>(d_eid, d_uexp, d_uoff, d_upair, d_ucnt, num_pairs);

        CHECK_CUDA(cudaMemset(d_y, 0, ref.size() * sizeof(float)));
        if constexpr (Bits == 2) hint_moe_verify_tc_w2_f32<<<dim3((N+31)/32, num_pairs, 1), 64>>>(d_xq, d_xs, d_wc, d_wm, d_ws, d_uexp, d_uoff, d_upair, d_ucnt, d_y, N, K, 3, nb, 1);
        else if constexpr (Bits == 3) hint_moe_verify_tc_w3_f32<<<dim3((N+31)/32, num_pairs, 1), 64>>>(d_xq, d_xs, d_wc, d_wm, d_ws, d_uexp, d_uoff, d_upair, d_ucnt, d_y, N, K, 3, nb, 1);
        else if constexpr (Bits == 4) hint_moe_verify_tc_w4_f32<<<dim3((N+31)/32, num_pairs, 1), 64>>>(d_xq, d_xs, d_wc, d_wm, d_ws, d_uexp, d_uoff, d_upair, d_ucnt, d_y, N, K, 3, nb, 1);
        else if constexpr (Bits == 5) hint_moe_verify_tc_w5_f32<<<dim3((N+31)/32, num_pairs, 1), 64>>>(d_xq, d_xs, d_wc, d_wm, d_ws, d_uexp, d_uoff, d_upair, d_ucnt, d_y, N, K, 3, nb, 1);
        else if constexpr (Bits == 6) hint_moe_verify_tc_w6_f32<<<dim3((N+31)/32, num_pairs, 1), 64>>>(d_xq, d_xs, d_wc, d_wm, d_ws, d_uexp, d_uoff, d_upair, d_ucnt, d_y, N, K, 3, nb, 1);
        else if constexpr (Bits == 8) hint_moe_verify_tc_w8_f32<<<dim3((N+31)/32, num_pairs, 1), 64>>>(d_xq, d_xs, d_wc, d_wm, d_ws, d_uexp, d_uoff, d_upair, d_ucnt, d_y, N, K, 3, nb, 1);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int vbad = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (f32_to_uint_bits(got[i]) != f32_to_uint_bits(ref[i])) vbad++;
        }
        if (vbad) fprintf(stderr, "  FAIL MoE %s HINT%d verify_tc M=%d N=%d K=%d bad=%d\n", tag, Bits, M_tokens, N, K, vbad);
        bad += vbad;
        CHECK_CUDA(cudaFree(d_uexp)); CHECK_CUDA(cudaFree(d_uoff)); CHECK_CUDA(cudaFree(d_upair)); CHECK_CUDA(cudaFree(d_ucnt));
    }

    CHECK_CUDA(cudaFree(d_xq)); CHECK_CUDA(cudaFree(d_xs)); CHECK_CUDA(cudaFree(d_ws));
    CHECK_CUDA(cudaFree(d_wc)); if (d_wm) CHECK_CUDA(cudaFree(d_wm)); CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_eid)); CHECK_CUDA(cudaFree(d_xrid));
    CHECK_CUDA(cudaFree(d_te)); CHECK_CUDA(cudaFree(d_ts)); CHECK_CUDA(cudaFree(d_tc));
    CHECK_CUDA(cudaFree(d_sxr)); CHECK_CUDA(cudaFree(d_sout));
    return bad;
}

static int run_test_e_moe(std::mt19937& rng) {
    int bad = 0;
    // Uniform widths across decode (M=1,4,8) & prefill (M=32,128).
    bad += check_moe_width<2>(rng,   1, 4, 8,  67, 512, "decode-M1");
    bad += check_moe_width<2>(rng,  32, 4, 6, 128, 512, "prefill-M32");
    bad += check_moe_width<3>(rng,   4, 4, 8, 131, 512, "decode-M4");
    bad += check_moe_width<3>(rng, 128, 2, 4,  96, 512, "prefill-M128");
    bad += check_moe_width<4>(rng,   8, 8, 8, 128, 512, "decode-M8-k8");
    bad += check_moe_width<2>(rng,   8, 8, 8, 131, 512, "decode-M8-k8");
    bad += check_moe_width<8>(rng,   8, 8, 8, 128, 512, "decode-M8-k8");
    bad += check_moe_width<3>(rng,   4, 8, 8, 131, 512, "decode-M4-k8");
    bad += check_moe_width<5>(rng,   4, 8, 8,  96, 512, "decode-M4-k8");
    bad += check_moe_width<6>(rng,   8, 8, 8, 128, 512, "decode-M8-k8");
    bad += check_moe_width<4>(rng,  32, 4, 6, 128, 512, "prefill-M32");
    bad += check_moe_width<5>(rng,   4, 4, 8,  96, 512, "decode-M4");
    bad += check_moe_width<5>(rng,  32, 4, 6, 128, 512, "prefill-M32");
    bad += check_moe_width<6>(rng,   8, 4, 8, 128, 512, "decode-M8");
    bad += check_moe_width<6>(rng,  32, 4, 6, 128, 512, "prefill-M32");
    bad += check_moe_width<8>(rng,   4, 4, 8, 128, 512, "decode-M4");
    bad += check_moe_width<8>(rng, 128, 2, 4,  96, 512, "prefill-M128");

    // Mixed --down-bits chains: HINT4 gate_up -> HINT2 down, HINT5 gate_up -> HINT3 down.
    bad += check_moe_width<4>(rng,  16, 4, 8, 256, 512, "mixed-gateup-HINT4");
    bad += check_moe_width<2>(rng,  16, 4, 8, 512, 256, "mixed-down-HINT2");
    bad += check_moe_width<5>(rng,  32, 4, 8, 256, 512, "mixed-gateup-HINT5");
    bad += check_moe_width<3>(rng,  32, 4, 8, 512, 256, "mixed-down-HINT3");
    printf("[e] MoE HINT2..HINT8 + mixed --down-bits (GEMV + WMMA + mma.sync): mismatches=%d\n", bad);
    return bad;
}

// ----------------------------------------------------------------------------
// Test (f): Zero-LUT `L4G16M8-B128F-V2` (76 B/row) PLE gather.
// ----------------------------------------------------------------------------

static int run_test_f_ple(std::mt19937& rng) {
    const auto tbl4 = build_f64_table(spec_for_bits(4));
    const int n_table_rows = 256;
    const int n_gather = 67;

    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> sc_dist(-2.5f, 2.5f);
    std::uniform_int_distribution<int> rid_dist(0, n_table_rows - 1);

    std::vector<uint8_t> table(static_cast<size_t>(n_table_rows) * kPleV2RowBytes);
    for (int r = 0; r < n_table_rows; ++r) {
        uint8_t* p = table.data() + static_cast<size_t>(r) * kPleV2RowBytes;
        for (int i = 0; i < 72; ++i) p[i] = static_cast<uint8_t>(byte_dist(rng));
        const float sc = (r == 0) ? 0.0f : sc_dist(rng);
        memcpy(p + 72, &sc, 4);
    }

    std::vector<int64_t> row_ids(n_gather);
    for (int i = 0; i < n_gather; ++i) row_ids[i] = rid_dist(rng);
    row_ids[0] = 0;   // zero-scale edge case
    row_ids[1] = -1;  // negative sentinel -> zero row

    std::vector<float> ref_f32(static_cast<size_t>(n_gather) * 128, 0.0f);
    std::vector<uint16_t> ref_bf16(static_cast<size_t>(n_gather) * 128, 0u);
    for (int i = 0; i < n_gather; ++i) {
        if (row_ids[i] < 0) continue;
        const uint8_t* p = table.data() + static_cast<size_t>(row_ids[i]) * kPleV2RowBytes;
        float sc = 0.0f;
        memcpy(&sc, p + 72, 4);
        for (int k = 0; k < 128; ++k) {
            const uint8_t cb = p[k >> 1];
            const uint32_t code = (k & 1) ? (cb >> 4) : (cb & 0xF);
            const uint32_t sel  = p[64 + (k >> 4)];
            const float val = sc * static_cast<float>(tbl4[sel * 16 + code]);
            ref_f32[static_cast<size_t>(i) * 128 + k] = val;
            ref_bf16[static_cast<size_t>(i) * 128 + k] = f32_to_bf16_bits_rne(val);
        }
    }

    uint8_t* d_tbl = nullptr;
    int64_t* d_ids = nullptr;
    float* d_out_f = nullptr;
    __nv_bfloat16* d_out_b = nullptr;
    CHECK_CUDA(cudaMalloc(&d_tbl, table.size()));
    CHECK_CUDA(cudaMalloc(&d_ids, row_ids.size() * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_out_f, ref_f32.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_b, ref_bf16.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMemcpy(d_tbl, table.data(), table.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids, row_ids.data(), row_ids.size() * sizeof(int64_t), cudaMemcpyHostToDevice));

    dim3 grid((n_gather + 3) / 4, 1, 1);
    hint_ple_v2_gather_f32_kernel<<<grid, 128>>>(d_tbl, d_ids, d_out_f, n_gather);
    hint_ple_v2_gather_bf16_kernel<<<grid, 128>>>(d_tbl, d_ids, d_out_b, n_gather);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> got_f(ref_f32.size());
    std::vector<uint16_t> got_b(ref_bf16.size());
    CHECK_CUDA(cudaMemcpy(got_f.data(), d_out_f, got_f.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_b.data(), d_out_b, got_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    int bad = 0;
    for (size_t i = 0; i < ref_f32.size(); ++i) {
        if (f32_to_uint_bits(got_f[i]) != f32_to_uint_bits(ref_f32[i])) bad++;
        if (got_b[i] != ref_bf16[i]) bad++;
    }
    CHECK_CUDA(cudaFree(d_tbl));
    CHECK_CUDA(cudaFree(d_ids));
    CHECK_CUDA(cudaFree(d_out_f));
    CHECK_CUDA(cudaFree(d_out_b));

    printf("[f] PLE L4G16M8-B128F-V2 (76 B/row, F32 & BF16, %d rows): mismatches=%d\n", n_gather, bad);
    return bad;
}

// ----------------------------------------------------------------------------
// Test (g): `hint_ops.cu` determinism & race-freedom regression tests (B2/B3/B9):
//   1. `hint_qsa_topk512_kernel` with complete > 512 (nb_total=1024, kv_pos=4096):
//      strictly ascending order, exact match vs CPU reference, bit-identical across 10 runs.
//   2. `hint_ple_gate_gv_norm_f32_kernel` (M=16, H=2048, HC=4): bit-identical across 8 runs
//      and matches independent FP64 CPU reference (catches smem[0..1] race).
//   3. `hint_gdn_recurrence_norm_gate_f32_kernel` (M=16, HV=32, HK=16): bit-identical across
//      8 runs and matches independent FP64 CPU reference (catches s_red[0..3] race).
// ----------------------------------------------------------------------------

static int run_test_g_ops_determinism_and_races(std::mt19937& rng) {
    int bad = 0;

    // (g1) QSA topk512 determinism (>512 blocks, includes ties & negative scores).
    {
        const int M = 8;
        const int nb_total = 1024;
        const int kv_pos = 4080;  // complete = (4080 + m + 1) >> 2 in {1020..1022} <= nb_total, > 512
        const int topk = 512;
        std::uniform_real_distribution<float> sd(0.0f, 5.0f);  // QSA scores are ReLU-summed >= 0.0f
        std::vector<float> scores(static_cast<size_t>(M) * nb_total);
        for (auto& v : scores) v = sd(rng);
        // Inject exact duplicate ties on row 0 to stress tie-breaking determinism.
        for (int b = 100; b < 140; ++b) scores[b] = 1.25f;

        float* d_scores = nullptr;
        int32_t* d_top = nullptr;
        CHECK_CUDA(cudaMalloc(&d_scores, scores.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_top, static_cast<size_t>(M) * topk * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int32_t> first_run(static_cast<size_t>(M) * topk);
        std::vector<int32_t> cur_run(static_cast<size_t>(M) * topk);
        int qsa_bad = 0;
        for (int rep = 0; rep < 10; ++rep) {
            CHECK_CUDA(cudaMemset(d_top, 0xFF, static_cast<size_t>(M) * topk * sizeof(int32_t)));
            qwen4_hint_ops::hint_qsa_topk512_kernel<<<M, 256>>>(d_scores, d_top, M, kv_pos, nb_total, topk);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(cur_run.data(), d_top, cur_run.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (rep == 0) {
                first_run = cur_run;
                for (int m = 0; m < M; ++m) {
                    const int complete = (kv_pos + m + 1) >> 2;
                    // Verify strictly ascending indices & valid range.
                    for (int k = 0; k < topk; ++k) {
                        const int32_t idx = cur_run[m * topk + k];
                        if (idx < 0 || idx >= complete) qsa_bad++;
                        if (k > 0 && idx <= cur_run[m * topk + k - 1]) qsa_bad++;
                    }
                    // Verify selected set has exact top-512 threshold vs CPU sort.
                    std::vector<float> s_sorted(scores.begin() + m * nb_total, scores.begin() + m * nb_total + complete);
                    std::sort(s_sorted.begin(), s_sorted.end(), std::greater<float>());
                    const float thresh = s_sorted[topk - 1];
                    int above = 0, equal = 0;
                    for (int k = 0; k < topk; ++k) {
                        const float sv = scores[m * nb_total + cur_run[m * topk + k]];
                        if (sv < thresh) qsa_bad++;
                        else if (sv > thresh) above++;
                        else equal++;
                    }
                    int want_above = 0;
                    for (int b = 0; b < complete; ++b) if (scores[m * nb_total + b] > thresh) want_above++;
                    if (above != want_above || above + equal != topk) qsa_bad++;
                }
            } else if (cur_run != first_run) {
                qsa_bad++;
            }
        }
        CHECK_CUDA(cudaFree(d_scores));
        CHECK_CUDA(cudaFree(d_top));
        printf("[g1] QSA topk512 (>512 blocks, 10 runs, tie stress): mismatches=%d\n", qsa_bad);
        bad += qsa_bad;
    }

    // (g2) PLE gate gv/gvn race stress test (M=16, H=2048, HC=4) vs independent FP64 CPU oracle.
    {
        const int M = 16, H = 2048, HC = 4;
        const float eps = 1e-6f;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> R(static_cast<size_t>(M) * HC * H), key(static_cast<size_t>(M) * HC * H), val(static_cast<size_t>(M) * H);
        std::vector<uint16_t> nk(HC * H), nq(HC * H), nc(HC * H);
        for (auto& v : R) v = nd(rng);
        for (auto& v : key) v = nd(rng);
        for (auto& v : val) v = nd(rng);
        for (auto& v : nk) v = f32_to_bf16_bits_rne(nd(rng) * 0.25f);
        for (auto& v : nq) v = f32_to_bf16_bits_rne(nd(rng) * 0.25f);
        for (auto& v : nc) v = f32_to_bf16_bits_rne(nd(rng) * 0.25f);

        // FP64 CPU reference.
        std::vector<double> ref_gv(R.size()), ref_gvn(R.size());
        for (int m = 0; m < M; ++m) {
            for (int s = 0; s < HC; ++s) {
                const size_t off = (static_cast<size_t>(m) * HC + s) * H;
                const size_t woff = static_cast<size_t>(s) * H;
                double ssk = 0.0, ssq = 0.0, ssv = 0.0;
                for (int d = 0; d < H; ++d) {
                    const double kr = key[off + d], qr = R[off + d], vr = val[static_cast<size_t>(m) * H + d];
                    ssk += kr * kr; ssq += qr * qr; ssv += vr * vr;
                }
                const double rk = 1.0 / std::sqrt(ssk / H + eps);
                const double rq = 1.0 / std::sqrt(ssq / H + eps);
                const double rv = 1.0 / std::sqrt(ssv / H + eps);
                double dot = 0.0;
                for (int d = 0; d < H; ++d) {
                    const double wk = 1.0 + static_cast<double>(bf16_bits_to_f32(nk[woff + d]));
                    const double wq = 1.0 + static_cast<double>(bf16_bits_to_f32(nq[woff + d]));
                    dot += (key[off + d] * rk * wk) * (R[off + d] * rq * wq);
                }
                const double g_sc = dot / std::sqrt(static_cast<double>(H));
                const double g_sqrt = std::sqrt(std::max(std::abs(g_sc), 1.0e-6));
                const double g_sign = (g_sc > 0.0) ? 1.0 : ((g_sc < 0.0) ? -1.0 : 0.0);
                const double g = 1.0 / (1.0 + std::exp(-(g_sqrt * g_sign)));
                double ssg = 0.0;
                for (int d = 0; d < H; ++d) {
                    const double gv = g * val[static_cast<size_t>(m) * H + d];
                    ref_gv[off + d] = gv;
                    ssg += gv * gv;
                }
                const double rg = 1.0 / std::sqrt(ssg / H + eps);
                for (int d = 0; d < H; ++d) {
                    const double wc = 1.0 + static_cast<double>(bf16_bits_to_f32(nc[woff + d]));
                    ref_gvn[off + d] = ref_gv[off + d] * rg * wc;
                }
            }
        }

        float *d_R = nullptr, *d_k = nullptr, *d_v = nullptr, *d_gv = nullptr, *d_gvn = nullptr;
        uint16_t *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_R, R.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_k, key.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, val.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_nk, nk.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_nq, nq.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_nc, nc.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_gv, R.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_gvn, R.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_R, R.data(), R.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_k, key.data(), key.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, val.data(), val.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nk, nk.data(), nk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nq, nq.data(), nq.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nc, nc.data(), nc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        std::vector<float> gv0(R.size()), gvn0(R.size()), gvc(R.size()), gvnc(R.size());
        int ple_bad = 0;
        double max_err = 0.0;
        for (int rep = 0; rep < 8; ++rep) {
            qwen4_hint_ops::hint_ple_gate_gv_norm_f32_kernel<<<dim3(HC, M, 1), 256>>>(
                d_R, d_k, d_v, d_nk, d_nq, d_nc, d_gv, d_gvn, M, H, HC, eps, 1);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(gvc.data(), d_gv, gvc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gvnc.data(), d_gvn, gvnc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (rep == 0) {
                gv0 = gvc; gvn0 = gvnc;
                for (size_t i = 0; i < R.size(); ++i) {
                    max_err = std::max(max_err, std::abs(static_cast<double>(gvc[i]) - ref_gv[i]));
                    max_err = std::max(max_err, std::abs(static_cast<double>(gvnc[i]) - ref_gvn[i]));
                }
                if (!(max_err < 1e-4)) ple_bad++;
            } else {
                for (size_t i = 0; i < R.size(); ++i) {
                    if (f32_to_uint_bits(gvc[i]) != f32_to_uint_bits(gv0[i]) ||
                        f32_to_uint_bits(gvnc[i]) != f32_to_uint_bits(gvn0[i])) {
                        ple_bad++;
                        break;
                    }
                }
            }
        }
        CHECK_CUDA(cudaFree(d_R)); CHECK_CUDA(cudaFree(d_k)); CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_nk)); CHECK_CUDA(cudaFree(d_nq)); CHECK_CUDA(cudaFree(d_nc));
        CHECK_CUDA(cudaFree(d_gv)); CHECK_CUDA(cudaFree(d_gvn));
        printf("[g2] PLE gate gv/gvn (M=%d, 8 runs, FP64 oracle): max_err=%.2e mismatches=%d\n", M, max_err, ple_bad);
        bad += ple_bad;
    }

    // (g3) GDN recurrence race stress test (M=16, HV=32, HK=16) vs independent FP64 CPU oracle.
    {
        const int M = 16, C = 8192, HK = 16, HV = 32;
        const float eps = 1e-6f;
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<float> qkv(static_cast<size_t>(M) * C), z_in(static_cast<size_t>(M) * 4096);
        std::vector<float> a_in(static_cast<size_t>(M) * HV), b_in(static_cast<size_t>(M) * HV);
        std::vector<float> a_log(HV), state_init(static_cast<size_t>(HV) * 16384);
        std::vector<uint16_t> dt_bias(HV), norm_w(128);
        for (auto& v : qkv) v = nd(rng);
        for (auto& v : z_in) v = nd(rng);
        for (auto& v : a_in) v = nd(rng);
        for (auto& v : b_in) v = nd(rng);
        for (auto& v : a_log) v = -2.0f + nd(rng);
        for (auto& v : state_init) v = nd(rng) * 0.1f;
        for (auto& v : dt_bias) v = f32_to_bf16_bits_rne(nd(rng));
        for (auto& v : norm_w) v = f32_to_bf16_bits_rne(1.0f + nd(rng) * 0.1f);

        // FP64 CPU reference for hv=0..HV-1.
        std::vector<double> ref_y(static_cast<size_t>(M) * 4096, 0.0);
        for (int hv = 0; hv < HV; ++hv) {
            const int hk = hv / (HV / HK);
            std::vector<double> S(16384);
            for (int k = 0; k < 16384; ++k) S[k] = state_init[static_cast<size_t>(hv) * 16384 + k];
            const double exp_alog = std::exp(static_cast<double>(a_log[hv]));
            const double dtb = static_cast<double>(bf16_bits_to_f32(dt_bias[hv]));
            for (int m = 0; m < M; ++m) {
                const double x_sp = static_cast<double>(a_in[m * HV + hv]) + dtb;
                const double sp = (x_sp > 20.0) ? x_sp : std::log1p(std::exp(x_sp));
                const double decay = std::exp(-exp_alog * sp);
                const double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(b_in[m * HV + hv])));
                const float* qr = qkv.data() + static_cast<size_t>(m) * C + hk * 128;
                const float* kr = qkv.data() + static_cast<size_t>(m) * C + 2048 + hk * 128;
                const float* vr = qkv.data() + static_cast<size_t>(m) * C + 4096 + hv * 128;
                const float* zr = z_in.data() + static_cast<size_t>(m) * 4096 + hv * 128;
                double y_col[128];
                double ss = 0.0;
                for (int j = 0; j < 128; ++j) {
                    double pred = 0.0;
                    for (int i = 0; i < 128; ++i) {
                        S[i * 128 + j] *= decay;
                        pred += S[i * 128 + j] * static_cast<double>(kr[i]);
                    }
                    const double delta = (static_cast<double>(vr[j]) - pred) * beta;
                    double yv = 0.0;
                    for (int i = 0; i < 128; ++i) {
                        S[i * 128 + j] += static_cast<double>(kr[i]) * delta;
                        yv += S[i * 128 + j] * static_cast<double>(qr[i]);
                    }
                    y_col[j] = yv;
                    ss += yv * yv;
                }
                const double inv_r = 1.0 / std::sqrt(ss / 128.0 + eps);
                for (int j = 0; j < 128; ++j) {
                    const double zv = static_cast<double>(zr[j]);
                    const double sig = 1.0 / (1.0 + std::exp(-zv));
                    const double nw = static_cast<double>(bf16_bits_to_f32(norm_w[j]));
                    ref_y[static_cast<size_t>(m) * 4096 + hv * 128 + j] = (y_col[j] * inv_r * nw) * sig;
                }
            }
        }

        float *d_qkv = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr, *d_al = nullptr, *d_st = nullptr, *d_y = nullptr;
        uint16_t *d_dtb = nullptr, *d_nw = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qkv, qkv.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_z, z_in.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_a, a_in.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_b, b_in.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_al, a_log.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dtb, dt_bias.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_nw, norm_w.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_st, state_init.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y, ref_y.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_qkv, qkv.data(), qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_z, z_in.data(), z_in.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_a, a_in.data(), a_in.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, b_in.data(), b_in.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_al, a_log.data(), a_log.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dtb, dt_bias.data(), dt_bias.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nw, norm_w.data(), norm_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        std::vector<float> y0(ref_y.size()), yc(ref_y.size());
        int gdn_bad = 0;
        double max_err = 0.0;
        for (int rep = 0; rep < 8; ++rep) {
            CHECK_CUDA(cudaMemcpy(d_st, state_init.data(), state_init.size() * sizeof(float), cudaMemcpyHostToDevice));
            qwen4_hint_ops::hint_gdn_recurrence_norm_gate_f32_kernel<<<HV, 512>>>(
                d_qkv, d_z, d_a, d_b, d_al, d_dtb, d_nw, d_st, d_y, M, C, HK, HV, eps);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(yc.data(), d_y, yc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (rep == 0) {
                y0 = yc;
                for (size_t i = 0; i < ref_y.size(); ++i) {
                    max_err = std::max(max_err, std::abs(static_cast<double>(yc[i]) - ref_y[i]));
                }
                if (!(max_err < 1e-4)) gdn_bad++;
            } else {
                for (size_t i = 0; i < ref_y.size(); ++i) {
                    if (f32_to_uint_bits(yc[i]) != f32_to_uint_bits(y0[i])) {
                        gdn_bad++;
                        break;
                    }
                }
            }
        }
        CHECK_CUDA(cudaFree(d_qkv)); CHECK_CUDA(cudaFree(d_z)); CHECK_CUDA(cudaFree(d_a)); CHECK_CUDA(cudaFree(d_b));
        CHECK_CUDA(cudaFree(d_al)); CHECK_CUDA(cudaFree(d_dtb)); CHECK_CUDA(cudaFree(d_nw));
        CHECK_CUDA(cudaFree(d_st)); CHECK_CUDA(cudaFree(d_y));
        printf("[g3] GDN recurrence (M=%d, HV=%d, 8 runs, FP64 oracle): max_err=%.2e mismatches=%d\n", M, HV, max_err, gdn_bad);
        bad += gdn_bad;
    }

    return bad;
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("=== qwen4 CUDA HINT2-8 0-ULP Parity Suite on %s (sm_%d%d) ===\n",
           prop.name, prop.major, prop.minor);

    std::mt19937 rng(20261229u);
    int total_bad = 0;
    total_bad += run_test_a_all_pairs();
    total_bad += run_test_b_roundtrip(rng);
    total_bad += run_test_c_fwht(rng);
    total_bad += run_test_d_dense(rng);
    total_bad += run_test_e_moe(rng);
    total_bad += run_test_f_ple(rng);
    total_bad += run_test_g_ops_determinism_and_races(rng);

    if (total_bad != 0) {
        fprintf(stderr, "FAIL: total_mismatches=%d\n", total_bad);
        return 1;
    }
    printf("PASS: 0 mismatches (0-ULP bit-exact across all 30,848 pairs, b256-plane, H256, Dense, MoE, PLE, ops determinism/races)\n");
    return 0;
}
