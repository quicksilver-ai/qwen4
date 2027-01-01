// SPDX-License-Identifier: Apache-2.0
//! Single-owner CUDA kernel-group unit catalog for `qwen4-cuda` (`sm_120a`).
//!
//! Maps every AOT `.cubin` translation unit compiled by `scripts/build-cuda-cubins.sh`
//! into Quicksilver's six canonical backend kernel groups (`cuda_matmul`, `cuda_moe`,
//! `cuda_attn`, `cuda_recurrent`, `cuda_drafter`, `cuda_sampling`) with explicit,
//! zero-default math-mode (`fast_math` vs `strict_ieee`), provenance, and launch policies.

const std = @import("std");

pub const KernelGroup = enum {
    cuda_matmul,
    cuda_moe,
    cuda_attn,
    cuda_recurrent,
    cuda_drafter,
    cuda_sampling,

    pub fn packageName(self: KernelGroup) []const u8 {
        return switch (self) {
            .cuda_matmul => "quickgroup-cuda-matmul",
            .cuda_moe => "quickgroup-cuda-moe",
            .cuda_attn => "quickgroup-cuda-attn",
            .cuda_recurrent => "quickgroup-cuda-recurrent",
            .cuda_drafter => "quickgroup-cuda-drafter",
            .cuda_sampling => "quickgroup-cuda-sampling",
        };
    }
};

pub const MathMode = enum {
    strict_ieee,
    fast_math,
};

pub const LaunchPolicy = enum {
    plain,
    pdl,
    cluster8_pdl,
    mixed,
};

pub const Provenance = enum {
    basalt_mit,
    strata_mit,
    ggml_mit,
    infernix_apache2,
    ninfer_apache2,
    ingine_batch_apache2,
    quicksilver_apache2,
};

/// Zero-default specification for one AOT-compiled CUDA `.cubin` translation unit.
pub const CubinUnitSpec = struct {
    stem: []const u8,
    group: KernelGroup,
    upstream_rel_path: []const u8,
    math_mode: MathMode,
    launch_policy: LaunchPolicy,
    provenance: Provenance,
    min_arch: []const u8,
    role_summary: []const u8,

    pub fn cubinFilename(self: CubinUnitSpec, buf: []u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}.cubin", .{self.stem});
    }
};

pub const DEFAULT_ARCH: []const u8 = "sm_120a";

/// Complete 41-unit catalog matching `scripts/build-cuda-cubins.sh` (13 fast_math + 28 strict_ieee).
pub const CUBIN_UNITS = [_]CubinUnitSpec{
    // ── cuda_matmul (dense projections, HC FP8, bit-plane INT8, W8A8, BF16, MMQ) ──
    .{
        .stem = "native_bf16",
        .group = .cuda_matmul,
        .upstream_rel_path = "src/kernels/cuda/native_bf16.cu",
        .math_mode = .fast_math,
        .launch_policy = .pdl,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "BF16 MMVF / paired router+gate projections",
    },
    .{
        .stem = "native_mmvq",
        .group = .cuda_matmul,
        .upstream_rel_path = "src/kernels/cuda/native_mmvq.cu",
        .math_mode = .fast_math,
        .launch_policy = .pdl,
        .provenance = .ggml_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Q8_1 activation quantization and Q8_0/Q2_0 MMVQ decode",
    },
    .{
        .stem = "dense_sk",
        .group = .cuda_matmul,
        .upstream_rel_path = "src/models/qwen4exp/kernels/dense_sk.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .pdl,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Split-K INT8 bit-plane dense decode/verify projections",
    },
    .{
        .stem = "dense_w8a8",
        .group = .cuda_matmul,
        .upstream_rel_path = "src/models/qwen4exp/kernels/dense_w8a8.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .pdl,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Per-row INT8 activation quantization for W8A8 GEMMs",
    },
    .{
        .stem = "hc_fp8_mix",
        .group = .cuda_matmul,
        .upstream_rel_path = "src/models/qwen4exp/kernels/hc_fp8_mix.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .mixed,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Fused FP8 Hyper-Connection norm/down/inject/up-mix (decode & prefill)",
    },
    .{
        .stem = "shared_expert",
        .group = .cuda_matmul,
        .upstream_rel_path = "src/models/qwen4exp/kernels/shared_expert.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .mixed,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Shared expert Q8P chain and sigmoid-scale residual combine",
    },
    .{
        .stem = "gemm",
        .group = .cuda_matmul,
        .upstream_rel_path = "src/models/qwen4exp/prefill/gemm.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "BF16/FP32 prefill GEMMs (router, PLE projections, indexer)",
    },
    .{
        .stem = "fp8_gemm",
        .group = .cuda_matmul,
        .upstream_rel_path = "src/kernels/cuda/fp8_gemm.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "SM120 FP8 E4M3 Tensor Core prefill GEMMs (HC down/up)",
    },
    .{
        .stem = "i8_gemm",
        .group = .cuda_matmul,
        .upstream_rel_path = "src/prefill/i8_gemm.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "SM120 INT8 Tensor Core prefill GEMMs (dense W8A8 projections)",
    },
    .{
        .stem = "quantize_act",
        .group = .cuda_matmul,
        .upstream_rel_path = "src/kernels/cuda/quantize_act.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Prefill activation quantization to INT8 / FP8 planes",
    },
    .{
        .stem = "iq_kernels",
        .group = .cuda_matmul,
        .upstream_rel_path = "src/kernels/cuda/iq_kernels.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .ggml_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Q8_0 token embedding row gather (VRAM hot table + pinned host table)",
    },

    // ── cuda_moe (router, NVFP4 TMA decode, zero-drain prefill count/scan/place + flat GEMM) ──
    .{
        .stem = "native_router",
        .group = .cuda_moe,
        .upstream_rel_path = "src/models/qwen4exp/kernels/native_router.cu",
        .math_mode = .fast_math,
        .launch_policy = .pdl,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Softmax top-8 router selection and decode work-plan builder",
    },
    .{
        .stem = "native_moe",
        .group = .cuda_moe,
        .upstream_rel_path = "src/models/qwen4exp/kernels/native_moe.cu",
        .math_mode = .fast_math,
        .launch_policy = .mixed,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "MoE decode row prep (moe_rows_f16 plain) and weighted sum combine",
    },
    .{
        .stem = "s2_expert_grouped",
        .group = .cuda_moe,
        .upstream_rel_path = "src/models/qwen4exp/kernels/s2_expert_grouped.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .pdl,
        .provenance = .ingine_batch_apache2,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "SM120 TMA NVFP4 grouped expert gate_up_tma_bulk and down_tma_128",
    },
    .{
        .stem = "moe_tile",
        .group = .cuda_moe,
        .upstream_rel_path = "src/kernels/cuda/moe_tile.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Expert routing tile utilities and index staging",
    },
    .{
        .stem = "moe_fused",
        .group = .cuda_moe,
        .upstream_rel_path = "src/models/qwen4exp/prefill/moe_fused.cu",
        .math_mode = .fast_math,
        .launch_policy = .plain,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Zero-drain GPU MoE prefill count / prefix-scan / scatter-place",
    },
    .{
        .stem = "moe_fp4",
        .group = .cuda_moe,
        .upstream_rel_path = "src/prefill/moe_fp4.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .infernix_apache2,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Single-launch 256-expert NVFP4 prefill plan_blocks + flat GEMM",
    },

    // ── cuda_attn (QSA indexer, top-k selection, sparse/dense decode & prefill SDPA) ──
    .{
        .stem = "native_qsa",
        .group = .cuda_attn,
        .upstream_rel_path = "src/models/qwen4exp/kernels/native_qsa.cu",
        .math_mode = .fast_math,
        .launch_policy = .mixed,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "QSA Q/K/V post-ops, RoPE, INT8 KV append, and 1024-dim norms",
    },
    .{
        .stem = "native_qsa_indexer",
        .group = .cuda_attn,
        .upstream_rel_path = "src/models/qwen4exp/kernels/native_qsa_indexer.cu",
        .math_mode = .fast_math,
        .launch_policy = .mixed,
        .provenance = .ninfer_apache2,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "QSA BF16 indexer pool update, scorer, and commit-layers",
    },
    .{
        .stem = "qsa_dec_fused",
        .group = .cuda_attn,
        .upstream_rel_path = "src/models/qwen4exp/kernels/qsa_dec_fused.cu",
        .math_mode = .fast_math,
        .launch_policy = .pdl,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Fused QSA sparse/dense decode attention over INT8 KV cache",
    },
    .{
        .stem = "qsa_dec_attn",
        .group = .cuda_attn,
        .upstream_rel_path = "src/models/qwen4exp/kernels/qsa_dec_attn.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Split-KV QSA decode attention combine and fallback paths",
    },
    .{
        .stem = "qsa_select",
        .group = .cuda_attn,
        .upstream_rel_path = "src/models/qwen4exp/kernels/qsa_select.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .pdl,
        .provenance = .ninfer_apache2,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Strict-IEEE QSA top-k block selection",
    },
    .{
        .stem = "qsa_topk_part",
        .group = .cuda_attn,
        .upstream_rel_path = "src/models/qwen4exp/kernels/qsa_topk_part.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .pdl,
        .provenance = .ninfer_apache2,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Strict-IEEE partitioned radix top-k for long-context QSA",
    },
    .{
        .stem = "qsa_prompt_union",
        .group = .cuda_attn,
        .upstream_rel_path = "src/models/qwen4exp/kernels/qsa_prompt_union.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Chunked prefill QSA block-union index builder",
    },

    // ── cuda_recurrent (GDN fused decode chain, chunked prefill GDN, PLE, verify/commit) ──
    .{
        .stem = "mid_chain_a3b",
        .group = .cuda_recurrent,
        .upstream_rel_path = "src/models/qwen4exp/kernels/mid_chain_a3b.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .pdl,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Fused GDN decode/verify chain (qkv+gate, conv1d, recurrence, out-proj)",
    },
    .{
        .stem = "gdn_prompt",
        .group = .cuda_recurrent,
        .upstream_rel_path = "src/kernels/cuda/gdn_prompt.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Chunked prefill GDN WY recurrence and state carry",
    },
    .{
        .stem = "gdn_window",
        .group = .cuda_recurrent,
        .upstream_rel_path = "src/kernels/cuda/gdn_window.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .pdl,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Multi-slot segmented GDN gates, conv1d, split recurrence, and gated norm (B=1..16)",
    },
    .{
        .stem = "native_gr_postops",
        .group = .cuda_recurrent,
        .upstream_rel_path = "src/models/qwen4exp/kernels/native_gr_postops.cu",
        .math_mode = .fast_math,
        .launch_policy = .pdl,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "GDN/recurrent gate-norm post-ops and residual helpers",
    },
    .{
        .stem = "native_ple_postops",
        .group = .cuda_recurrent,
        .upstream_rel_path = "src/models/qwen4exp/kernels/native_ple_postops.cu",
        .math_mode = .fast_math,
        .launch_policy = .pdl,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Per-Layer Embedding (PLE) conv1d + gate-sigmoid + stream add",
    },
    .{
        .stem = "verify_kernels",
        .group = .cuda_recurrent,
        .upstream_rel_path = "src/models/qwen4exp/kernels/verify_kernels.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Speculative verify staging, GDN/MTP state commit, and stream broadcasts",
    },
    .{
        .stem = "kernels",
        .group = .cuda_recurrent,
        .upstream_rel_path = "src/models/qwen4exp/prefill/kernels.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Strict-IEEE prefill utilities (copy_i32, norms, SwiGLU, PLE/QSA glue)",
    },

    // ── cuda_drafter (MTP batched MMQ Q8_0 prompt prefill & Q8_1 quantizer) ──
    .{
        .stem = "mmq_q8_0",
        .group = .cuda_drafter,
        .upstream_rel_path = "src/prefill/mmq/instances/mmq_q8_0.cu",
        .math_mode = .fast_math,
        .launch_policy = .plain,
        .provenance = .ggml_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Batched MMQ Q8_0 Tensor Core GEMM for MTP draft_kv prompt prefill",
    },
    .{
        .stem = "quantize",
        .group = .cuda_drafter,
        .upstream_rel_path = "src/prefill/mmq/quantize.cu",
        .math_mode = .fast_math,
        .launch_policy = .plain,
        .provenance = .ggml_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "MMQ Q8_1 D4 activation quantizer (block=128) for MTP prefill",
    },

    // ── cuda_sampling (2-stage bit-plane INT8 LM head, Q5K head, cluster-8 greedy) ──
    .{
        .stem = "i8p_head",
        .group = .cuda_sampling,
        .upstream_rel_path = "src/models/qwen4exp/kernels/i8p_head.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .mixed,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "INT8 bit-plane LM head load-time packer + 2-stage screen & exact rows",
    },
    .{
        .stem = "q5k_head",
        .group = .cuda_sampling,
        .upstream_rel_path = "src/models/qwen4exp/kernels/q5k_head.cu",
        .math_mode = .fast_math,
        .launch_policy = .pdl,
        .provenance = .basalt_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "Draft vocabulary / quantized LM head projection",
    },
    .{
        .stem = "sampler",
        .group = .cuda_sampling,
        .upstream_rel_path = "src/kernels/cuda/sampler.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .cluster8_pdl,
        .provenance = .strata_mit,
        .min_arch = DEFAULT_ARCH,
        .role_summary = "SM90/120 Cluster-8 greedy argmax sampler",
    },

    // ── HINT2–HINT8 v2 universal SM75+ / Blackwell strict-IEEE units (quicksilver-ai/qwen4#358) ──
    .{
        .stem = "hint_fwht256_quant",
        .group = .cuda_matmul,
        .upstream_rel_path = "groups/qwen4_cuda/kernels/hint_fwht256_quant.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .quicksilver_apache2,
        .min_arch = "sm_75",
        .role_summary = "Strict-IEEE H256 signed FWHT and I8-H256-B256F activation quantizer (F32/BF16)",
    },
    .{
        .stem = "hint_dense",
        .group = .cuda_matmul,
        .upstream_rel_path = "groups/qwen4_cuda/kernels/hint_dense.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .quicksilver_apache2,
        .min_arch = "sm_75",
        .role_summary = "Width-parameterized HINT4-HINT8 dense GEMV, universal SM75+ WMMA INT8, and SM80+ mma.sync GEMM",
    },
    .{
        .stem = "hint_moe",
        .group = .cuda_moe,
        .upstream_rel_path = "groups/qwen4_cuda/kernels/hint_moe.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .quicksilver_apache2,
        .min_arch = "sm_75",
        .role_summary = "Width-parameterized HINT2-HINT8 grouped MoE GEMV, universal SM75+ WMMA INT8, and SM80+ mma.sync GEMM",
    },
    .{
        .stem = "hint_ple_v2",
        .group = .cuda_recurrent,
        .upstream_rel_path = "groups/qwen4_cuda/kernels/hint_ple_v2.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .quicksilver_apache2,
        .min_arch = "sm_75",
        .role_summary = "Zero-LUT L4G16M8-B128F-V2 (76 B/row) PLE n-gram gather + F32/BF16 decode",
    },
    .{
        .stem = "hint_ops",
        .group = .cuda_recurrent,
        .upstream_rel_path = "groups/qwen4_cuda/kernels/hint_ops.cu",
        .math_mode = .strict_ieee,
        .launch_policy = .plain,
        .provenance = .quicksilver_apache2,
        .min_arch = "sm_75",
        .role_summary = "Strict-IEEE HINT2-8 model ops (HC, PLE gate/conv, GDN, QSA INT8-KV, MoE router/SwiGLU/combine, argmax)",
    },
};

pub const FAST_MATH_UNIT_COUNT: usize = 13;
pub const STRICT_IEEE_UNIT_COUNT: usize = 28;

pub fn findUnit(stem: []const u8) ?CubinUnitSpec {
    for (CUBIN_UNITS) |u| {
        if (std.mem.eql(u8, u.stem, stem)) return u;
    }
    return null;
}

pub fn countByGroup(group: KernelGroup) usize {
    var n: usize = 0;
    for (CUBIN_UNITS) |u| {
        if (u.group == group) n += 1;
    }
    return n;
}

pub fn countByMathMode(mode: MathMode) usize {
    var n: usize = 0;
    for (CUBIN_UNITS) |u| {
        if (u.math_mode == mode) n += 1;
    }
    return n;
}
