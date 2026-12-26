// SPDX-License-Identifier: Apache-2.0
//! `routes/rdna` — Native AMD RDNA (gfx1151 Strix Halo & gfx1201 R9700) Direct-ROCr HSA
//! execution route for `quicksilver-ai/qwen4` (quicksilver-ai/qwen4#9, #207, #310).
//!
//! Single-owner fail-closed `(TensorRole, WeightFormat)` -> HSACO kernel binding table:
//! every prefill and decode GEMM/MoE/LM-head tensor must match an entry in `resolveRoleKernel`
//! or checkpoint open refuses it fail-closed (`error.UnsupportedTensorFormat`).

const std = @import("std");
const config = @import("../../config.zig");
const types = @import("../types.zig");

pub const RDNA_KERNEL_GROUPS = [_][]const u8{
    "quickgroup_rdna_matmul",
    "quickgroup_rdna_attn",
    "quickgroup_rdna_moe",
    "quickgroup_rdna_recurrent",
    "quickgroup_rdna_sampling",
    "quickgroup_rdna_drafter",
    "quickgroup_formats",
};

pub const QWEN4_MODEL_GRAPHS = [_][]const u8{
    "qwen4_ple_gather_host_bf16",
    "qwen4_ple_gather_dev_bf16",
    "qwen4_dflash2_dyn_conv_stage0",
    "qwen4_dflash2_dyn_conv_stage1",
    "qwen4_dflash2_dyn_conv_rmsnorm",
};

/// Lossless native GGUF weight formats recognized by the RDNA contract table.
pub const WeightFormat = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q8_0 = 8,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    iq4_nl = 20,
    iq4_xs = 23,
    bf16 = 30,
};

/// Every matrix/projection role dispatched by the Qwen4 AMD RDNA executor.
pub const TensorRole = enum {
    hc_dn,
    hc_up,
    qsa_q,
    qsa_k,
    qsa_v,
    qsa_out,
    gdn_in,
    gdn_ba,
    gdn_out,
    indexer_q,
    indexer_k,
    ple_key,
    ple_val,
    router,
    moe_gu,
    moe_dn,
    shexp_gu,
    shexp_dn,
    lm_head,
};

pub const RoleKernelPair = struct {
    prefill: [:0]const u8,
    decode: [:0]const u8,
};

/// Authoritative fail-closed table mapping `(TensorRole, WeightFormat)` to the exact
/// AOT HSACO kernel pair `(prefill, decode)`. Returns `null` for any unsupported pair;
/// callers MUST refuse checkpoints containing unlisted `(role, format)` combinations.
pub fn resolveRoleKernel(role: TensorRole, fmt: WeightFormat) ?RoleKernelPair {
    return switch (role) {
        .hc_dn => switch (fmt) {
            .q8_0 => .{ .prefill = "pf_gemm_hc_dn_c512", .decode = "k_gemv_q8_b8_k8192" },
            else => null,
        },
        .hc_up => switch (fmt) {
            .q8_0 => .{ .prefill = "pf_gemm_hc_up_c512", .decode = "k_hc_up_mix_b8" },
            else => null,
        },
        .qsa_q, .qsa_k, .qsa_v => switch (fmt) {
            .q4_0 => .{ .prefill = "pf_gemm_qsa_in_c512", .decode = "k_gemv_q4_0_b8_fast" },
            else => null,
        },
        .qsa_out => switch (fmt) {
            .q4_0 => .{ .prefill = "pf_gemm_out_c512", .decode = "k_gemv_q4_0_b8_fast" },
            else => null,
        },
        .gdn_in => switch (fmt) {
            .q4_0 => .{ .prefill = "pf_gemm_gdn_in_c512", .decode = "k_gemv_q4_0_b8_fast" },
            else => null,
        },
        .gdn_ba => switch (fmt) {
            .q8_0 => .{ .prefill = "pf_gemm_gdn_ba_c512", .decode = "k_gemv_q8_b8_fast" },
            else => null,
        },
        .gdn_out => switch (fmt) {
            .q4_0 => .{ .prefill = "pf_gemm_out_c512", .decode = "k_gemv_q4_0_b8_fast" },
            else => null,
        },
        .indexer_q, .indexer_k => switch (fmt) {
            .bf16 => .{ .prefill = "pf_gemm_bf16_indexer_c512", .decode = "qs_fusion_gemv_bf16_f32" },
            else => null,
        },
        .ple_key, .ple_val => switch (fmt) {
            .bf16 => .{ .prefill = "pf_gemm_bf16_ple_c512", .decode = "qs_fusion_gemv_bf16_f32" },
            else => null,
        },
        .router => switch (fmt) {
            .bf16 => .{ .prefill = "pf_gemm_bf16_router_c512", .decode = "qs_fusion_gemv_bf16_f32" },
            else => null,
        },
        .moe_gu => switch (fmt) {
            .iq4_xs => .{ .prefill = "pf_gemm_moe_gu_iq4xs_c512", .decode = "k_moe_gu_iq4xs_b8_sr_q8" },
            .q4_k => .{ .prefill = "pf_gemm_moe_gu_q4k_c512", .decode = "k_moe_gu_q4k_b8_sr_q8" },
            .q5_k => .{ .prefill = "pf_gemm_moe_gu_q5k_c512", .decode = "k_moe_gu_q5k_b8_sr_q8" },
            else => null,
        },
        .moe_dn => switch (fmt) {
            .q5_k => .{ .prefill = "pf_gemm_moe_dn_q5k_c512", .decode = "k_moe_dn_q5k_b8_pipe" },
            .q6_k => .{ .prefill = "pf_gemm_moe_dn_q6k_c512", .decode = "k_moe_dn_q6k_b8_pipe" },
            else => null,
        },
        .shexp_gu => switch (fmt) {
            .q4_0 => .{ .prefill = "pf_gemm_shexp_gu_c512", .decode = "k_shexp_gu_q4_0_b8" },
            else => null,
        },
        .shexp_dn => switch (fmt) {
            .q4_0 => .{ .prefill = "pf_gemm_shexp_dn_c512", .decode = "k_gemv_q4_0_b8_k512" },
            else => null,
        },
        .lm_head => switch (fmt) {
            .q4_0 => .{ .prefill = "k_gemv_q4_0_b8_fast", .decode = "k_gemv_q4_0_b8_fast" },
            .q8_0 => .{ .prefill = "k_gemv_q8_b8_fast", .decode = "k_gemv_q8_b8_fast" },
            else => null,
        },
    };
}

pub const LayerTensorFormats = struct {
    in_proj: WeightFormat = .q4_0,
    out_proj: WeightFormat = .q4_0,
    moe_gu: WeightFormat = .q4_k,
    moe_dn: WeightFormat = .q5_k,
    shexp_gu: WeightFormat = .q4_0,
    shexp_dn: WeightFormat = .q4_0,
};

/// Validates that `cfg` is a legal AMD RDNA GGUF Qwen4 pack and produces its route summary.
/// Refuses non-GGUF (`hint8`/`oq4e`) packs and unaligned hidden dimensions fail-closed.
pub fn validateAndSummarize(
    cfg: config.Config,
    context_window: u32,
    memory_budget_bytes: u64,
) types.ValidationError!types.RouteManifestSummary {
    if (cfg.pack_format != .rdna_gguf) {
        return error.RoutePackMismatch;
    }
    if (cfg.hidden_size == 0 or (cfg.hidden_size % 256) != 0) {
        return error.InvalidLayerGeometry;
    }
    const slot_budget = try types.checkMemoryBudget(cfg, context_window, memory_budget_bytes);
    return .{
        .active_route = .rdna_gguf,
        .pack_format = cfg.pack_format,
        .num_layers = cfg.num_hidden_layers,
        .full_attn_layers = slot_budget.full_attn_layers,
        .gdn_layers = slot_budget.gdn_layers,
        .uses_int8_activations = true, // 40-byte F32-scale Q8_1 activation blocks
        .uses_fwht256 = false,
        .uses_sigtab_bf16_gates = false,
        .uses_q4_row_invariant = false,
        .turbonax_groups = &RDNA_KERNEL_GROUPS,
        .qwen4_model_graphs = &QWEN4_MODEL_GRAPHS,
        .slot_budget = slot_budget,
    };
}

/// Resolves layer kernel bindings directly from the layer's actual GGUF tensor formats,
/// failing closed with `error.UnsupportedTensorFormat` if any tensor format is not supported.
pub fn layerPlanForFormats(
    cfg: config.Config,
    layer_idx: u32,
    is_prefill: bool,
    fmts: LayerTensorFormats,
) error{UnsupportedTensorFormat}!types.LayerGraphBinding {
    const kind = types.layerKindFor(cfg, layer_idx);
    const has_ple = cfg.isPleLayer(layer_idx);
    const is_full = cfg.isFullAttnLayer(layer_idx);
    const is_moe = cfg.isMoe();

    const in_pair = resolveRoleKernel(if (is_full) .qsa_q else .gdn_in, fmts.in_proj) orelse
        return error.UnsupportedTensorFormat;
    const out_pair = resolveRoleKernel(if (is_full) .qsa_out else .gdn_out, fmts.out_proj) orelse
        return error.UnsupportedTensorFormat;
    // Validate shared-expert tensors on both dense and MoE layers (Qwen4 MoE always carries shared experts).
    const shexp_gu_pair = resolveRoleKernel(.shexp_gu, fmts.shexp_gu) orelse
        return error.UnsupportedTensorFormat;
    _ = resolveRoleKernel(.shexp_dn, fmts.shexp_dn) orelse
        return error.UnsupportedTensorFormat;
    const mlp_pair = if (is_moe) blk: {
        const gu = resolveRoleKernel(.moe_gu, fmts.moe_gu) orelse return error.UnsupportedTensorFormat;
        _ = resolveRoleKernel(.moe_dn, fmts.moe_dn) orelse return error.UnsupportedTensorFormat;
        break :blk gu;
    } else shexp_gu_pair;

    return .{
        .layer_idx = layer_idx,
        .kind = kind,
        .has_ple = has_ple,
        .qkv_graph = if (is_prefill) in_pair.prefill else in_pair.decode,
        .attn_or_gdn_graph = if (is_full)
            (if (is_prefill) "k_qsa_attn_pf" else "k_qsa_attn")
        else
            (if (is_prefill) "pf_gdn_scan" else "k_delta128_b8_fast"),
        .o_proj_graph = if (is_prefill) out_pair.prefill else out_pair.decode,
        .mlp_or_moe_graph = if (is_prefill) mlp_pair.prefill else mlp_pair.decode,
        .epilogue_graph = if (is_full)
            "k_qsa_combine"
        else
            "qs_fmt_quant_q8_1_f32",
    };
}

/// Canonical Qwen4 Q4_K_M GGUF layer plan for static config-only inspection (before GGUF header load).
/// Actual GPU execution MUST call `layerPlanForFormats` / `resolveRoleKernel` with the real
/// per-tensor GGUF types from the checkpoint header and fail closed on any unsupported type.
pub fn layerPlan(cfg: config.Config, layer_idx: u32, is_prefill: bool) types.LayerGraphBinding {
    return layerPlanForFormats(cfg, layer_idx, is_prefill, .{
        .in_proj = .q4_0,
        .out_proj = .q4_0,
        .moe_gu = if (layer_idx < 8) .iq4_xs else .q4_k,
        .moe_dn = .q5_k,
        .shexp_gu = .q4_0,
        .shexp_dn = .q4_0,
    }) catch unreachable;
}
