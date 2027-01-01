// SPDX-License-Identifier: Apache-2.0
//! Declarative CUDA SM120 Fusion Graph & Multi-Stream Schedule descriptors (`qwen4-cuda`).
//!
//! Captures the exact fusion boundaries, per-kernel launch policies (`plain` vs `pdl` vs
//! `cluster8_pdl`), and multi-stream CUDA Graph fork/join lane topology verified at 0-ULP
//! parity on RTX 5090 (SM120) so `routes/cuda`, `cuda_contracts.zig`, and `cuda_executor.zig`
//! share ONE single-owner specification.

const std = @import("std");
const units = @import("units.zig");

pub const MAX_GRAPH_LANES: u8 = 3;

pub const Regime = enum {
    decode_m1,
    verify_m2_8,
    prefill,
    mtp_draft,
    mtp_prefill,
    commit,
};

pub const FusionGraphId = enum {
    hc_fp8_decode_read,
    hc_fp8_prefill_read,
    gdn_mid_chain_decode,
    gdn_chunked_prefill,
    qsa_3way_overlap_decode,
    qsa_chunked_prefill,
    moe_nvfp4_shared_overlap_decode,
    moe_nvfp4_zero_drain_prefill,
    ple_fused_postop,
    lm_head_i8p_screen_cluster_greedy,
    mtp_q8_0_batched_prefill,
    mtp_q2_0_decode_draft,
    async_window_commit,
    hint_v2_dense_decode_prefill,
    hint_v2_moe_decode_prefill,
    hint_v2_ple_gather,
};

/// Single-owner concurrency rule for a multi-stream CUDA Graph fork/join span.
pub const LaneOverlapRule = struct {
    name: []const u8,
    lane: u8,
    disable_pdl_on_lane: bool,
    first_kernel_plain_after_join: bool,
    fork_anchor: []const u8,
    join_anchor: []const u8,
    extra_wait_anchor: ?[]const u8,
};

/// Declarative specification of one Qwen4 CUDA fusion graph.
pub const FusionGraphSpec = struct {
    id: FusionGraphId,
    name: []const u8,
    group: units.KernelGroup,
    regime: Regime,
    uses_cuda_graph: bool,
    uses_pdl: bool,
    uses_tma: bool,
    zero_cpu_drains: bool,
    unit_stems: []const []const u8,
    overlap_rules: []const LaneOverlapRule,
};

pub const SHARED_EXPERT_OVERLAP = [_]LaneOverlapRule{
    .{
        .name = "shared_expert_vs_routed_nvfp4",
        .lane = 1,
        // `q8p_chain` uses 48.8 KiB SMEM; keeping PDL off on Lane 1 prevents SM contention
        // against `gate_up_tma_bulk` (69.8 KiB) and `down_tma_128` (90.4 KiB) on Lane 0.
        .disable_pdl_on_lane = true,
        // `moe_rows_f16` runs ~0.8 us plain vs ~6.2 us with PDL.
        .first_kernel_plain_after_join = false,
        .fork_anchor = "before_bf16_mmvf_pair",
        .join_anchor = "before_shared_add_combine",
        .extra_wait_anchor = "after_bf16_mmvf_pair_before_sigmoid_scale",
    },
};

pub const QSA_3WAY_OVERLAP = [_]LaneOverlapRule{
    .{
        .name = "qsa_indexer_and_topk",
        .lane = 1,
        .disable_pdl_on_lane = false,
        .first_kernel_plain_after_join = false,
        .fork_anchor = "after_hc_attn_read",
        .join_anchor = "before_qsa_dec_fused",
        .extra_wait_anchor = null,
    },
    .{
        .name = "qsa_kv_proj_and_post",
        .lane = 2,
        .disable_pdl_on_lane = false,
        .first_kernel_plain_after_join = false,
        .fork_anchor = "after_hc_attn_read",
        .join_anchor = "before_qsa_dec_fused",
        .extra_wait_anchor = null,
    },
};

pub const FUSION_GRAPHS = [_]FusionGraphSpec{
    .{
        .id = .hc_fp8_decode_read,
        .name = "cuda_hc_fp8_decode_read",
        .group = .cuda_matmul,
        .regime = .decode_m1,
        .uses_cuda_graph = true,
        .uses_pdl = true,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{"hc_fp8_mix"},
        .overlap_rules = &.{},
    },
    .{
        .id = .hc_fp8_prefill_read,
        .name = "cuda_hc_fp8_prefill_read",
        .group = .cuda_matmul,
        .regime = .prefill,
        .uses_cuda_graph = false,
        .uses_pdl = false,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "hc_fp8_mix", "fp8_gemm", "quantize_act" },
        .overlap_rules = &.{},
    },
    .{
        .id = .gdn_mid_chain_decode,
        .name = "cuda_gdn_mid_chain_decode",
        .group = .cuda_recurrent,
        .regime = .decode_m1,
        .uses_cuda_graph = true,
        .uses_pdl = true,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "mid_chain_a3b", "gdn_window", "dense_sk", "native_gr_postops" },
        .overlap_rules = &.{},
    },
    .{
        .id = .gdn_chunked_prefill,
        .name = "cuda_gdn_chunked_prefill",
        .group = .cuda_recurrent,
        .regime = .prefill,
        .uses_cuda_graph = false,
        .uses_pdl = false,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "i8_gemm", "dense_w8a8", "gdn_prompt", "kernels" },
        .overlap_rules = &.{},
    },
    .{
        .id = .qsa_3way_overlap_decode,
        .name = "cuda_qsa_3way_overlap_decode",
        .group = .cuda_attn,
        .regime = .decode_m1,
        .uses_cuda_graph = true,
        .uses_pdl = true,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "dense_sk", "native_qsa", "native_qsa_indexer", "qsa_select", "qsa_topk_part", "qsa_dec_fused", "qsa_dec_attn" },
        .overlap_rules = &QSA_3WAY_OVERLAP,
    },
    .{
        .id = .qsa_chunked_prefill,
        .name = "cuda_qsa_chunked_prefill",
        .group = .cuda_attn,
        .regime = .prefill,
        .uses_cuda_graph = false,
        .uses_pdl = false,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "i8_gemm", "gemm", "native_qsa", "native_qsa_indexer", "qsa_prompt_union", "kernels" },
        .overlap_rules = &.{},
    },
    .{
        .id = .moe_nvfp4_shared_overlap_decode,
        .name = "cuda_moe_nvfp4_shared_overlap_decode",
        .group = .cuda_moe,
        .regime = .decode_m1,
        .uses_cuda_graph = true,
        .uses_pdl = true,
        .uses_tma = true,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "native_bf16", "native_router", "native_moe", "s2_expert_grouped", "shared_expert" },
        .overlap_rules = &SHARED_EXPERT_OVERLAP,
    },
    .{
        .id = .moe_nvfp4_zero_drain_prefill,
        .name = "cuda_moe_nvfp4_zero_drain_prefill",
        .group = .cuda_moe,
        .regime = .prefill,
        .uses_cuda_graph = false,
        .uses_pdl = false,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "gemm", "moe_fused", "moe_fp4", "moe_tile", "i8_gemm", "kernels" },
        .overlap_rules = &.{},
    },
    .{
        .id = .ple_fused_postop,
        .name = "cuda_ple_fused_postop",
        .group = .cuda_recurrent,
        .regime = .decode_m1,
        .uses_cuda_graph = true,
        .uses_pdl = true,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "native_ple_postops", "gemm", "kernels" },
        .overlap_rules = &.{},
    },
    .{
        .id = .lm_head_i8p_screen_cluster_greedy,
        .name = "cuda_lm_head_i8p_screen_cluster_greedy",
        .group = .cuda_sampling,
        .regime = .decode_m1,
        .uses_cuda_graph = true,
        .uses_pdl = true,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "i8p_head", "sampler" },
        .overlap_rules = &.{},
    },
    .{
        .id = .mtp_q8_0_batched_prefill,
        .name = "cuda_mtp_q8_0_batched_prefill",
        .group = .cuda_drafter,
        .regime = .mtp_prefill,
        .uses_cuda_graph = false,
        .uses_pdl = false,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "iq_kernels", "mmq_q8_0", "quantize", "hc_fp8_mix", "native_qsa", "verify_kernels" },
        .overlap_rules = &.{},
    },
    .{
        .id = .mtp_q2_0_decode_draft,
        .name = "cuda_mtp_q2_0_decode_draft",
        .group = .cuda_drafter,
        .regime = .mtp_draft,
        .uses_cuda_graph = true,
        .uses_pdl = true,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "iq_kernels", "native_mmvq", "hc_fp8_mix", "native_qsa", "qsa_dec_fused", "native_router", "q5k_head", "sampler" },
        .overlap_rules = &.{},
    },
    .{
        .id = .async_window_commit,
        .name = "cuda_async_window_commit",
        .group = .cuda_recurrent,
        .regime = .commit,
        .uses_cuda_graph = false,
        .uses_pdl = false,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "verify_kernels", "native_qsa_indexer" },
        .overlap_rules = &.{},
    },
    .{
        .id = .hint_v2_dense_decode_prefill,
        .name = "cuda_hint_v2_dense_decode_prefill",
        .group = .cuda_matmul,
        .regime = .prefill,
        .uses_cuda_graph = true,
        .uses_pdl = false,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "hint_fwht256_quant", "hint_dense" },
        .overlap_rules = &.{},
    },
    .{
        .id = .hint_v2_moe_decode_prefill,
        .name = "cuda_hint_v2_moe_decode_prefill",
        .group = .cuda_moe,
        .regime = .prefill,
        .uses_cuda_graph = true,
        .uses_pdl = false,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{ "hint_fwht256_quant", "hint_moe" },
        .overlap_rules = &.{},
    },
    .{
        .id = .hint_v2_ple_gather,
        .name = "cuda_hint_v2_ple_gather",
        .group = .cuda_recurrent,
        .regime = .decode_m1,
        .uses_cuda_graph = true,
        .uses_pdl = false,
        .uses_tma = false,
        .zero_cpu_drains = true,
        .unit_stems = &.{"hint_ple_v2"},
        .overlap_rules = &.{},
    },
};

pub fn findGraph(id: FusionGraphId) FusionGraphSpec {
    for (FUSION_GRAPHS) |g| {
        if (g.id == id) return g;
    }
    unreachable;
}
