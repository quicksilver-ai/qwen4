// SPDX-License-Identifier: Apache-2.0
//! `routes/oq4e` — Standard BF16 non-INT8 MLX affine (`q4_g64`/`q8_g64`/BF16) execution route
//! for `quicksilver-ai/qwen4`, based on `mlx-serve` `qwen4_exp` (e.g. `Qwen4-35B-A3B-oQ4e-mtp`).
//!
//! Zero MLX, zero FWHT-256, INT8 only in the sparse attention of prompts above 2,051 tokens: binds 100% composable KGDAG graphs from
//! `davidtai/turbonax` (`nax_bf16` dense/narrow/MoE + `Q4G64RowInvariantGemvCore` + exact
//! `sigtab[65536]` BF16 gates/SwiGLU, `attn` BF16 NAX/Lane/QSA, `qwen4` shared/bf16) and
//! `groups/qwen4_model` (`PleGatherCore`, `Dflash2DynConvCore`).

const std = @import("std");
const config = @import("../../config.zig");
const route = @import("../../route.zig");
const types = @import("../types.zig");

pub const TURBONAX_GROUPS = [_][]const u8{
    "turbonax_nax_bf16",
    "turbonax_attn",
    "turbonax_qwen4",
};

pub const QWEN4_MODEL_GRAPHS = [_][]const u8{
    "qwen4_ple_gather_host_bf16",
    "qwen4_ple_gather_dev_bf16",
    "qwen4_dflash2_dyn_conv_stage0",
    "qwen4_dflash2_dyn_conv_stage1",
    "qwen4_dflash2_dyn_conv_rmsnorm",
};

/// Validates that `cfg` is a legal BF16 affine (`oQ4e`/`oQ8e`/BF16) Qwen4 pack and produces
/// its route summary. Refuses HINT8/HINT4L packs (`error.RoutePackMismatch`), unsupported
/// bit-widths (only 2, 4, 8 for affine), and unsupported group sizes (only 64).
pub fn validateAndSummarize(
    cfg: config.Config,
    context_window: u32,
    memory_budget_bytes: u64,
) types.ValidationError!types.RouteManifestSummary {
    if (cfg.pack_format != .oq4e or cfg.hint8.enabled) {
        return error.RoutePackMismatch;
    }
    if (cfg.affine.enabled) {
        if (cfg.affine.bits != 4 and cfg.affine.bits != 6 and cfg.affine.bits != 8 and cfg.affine.bits != 2) {
            return error.UnsupportedQuantBits;
        }
        if (cfg.affine.group_size != 32 and cfg.affine.group_size != 64 and cfg.affine.group_size != 128) {
            return error.UnsupportedGroupSize;
        }
        if (cfg.hidden_size == 0 or (cfg.hidden_size % cfg.affine.group_size) != 0) {
            return error.InvalidLayerGeometry;
        }
    } else {
        if (cfg.hidden_size == 0) return error.InvalidLayerGeometry;
    }
    const slot_budget = try types.checkMemoryBudget(cfg, context_window, memory_budget_bytes);
    return .{
        .active_route = .oq4e,
        .pack_format = cfg.pack_format,
        .num_layers = cfg.num_hidden_layers,
        .full_attn_layers = slot_budget.full_attn_layers,
        .gdn_layers = slot_budget.gdn_layers,
        .uses_int8_activations = false,
        .uses_fwht256 = false,
        .uses_sigtab_bf16_gates = true,
        .uses_q4_row_invariant = cfg.affine.enabled and cfg.affine.bits == 4,
        .turbonax_groups = &TURBONAX_GROUPS,
        .qwen4_model_graphs = &QWEN4_MODEL_GRAPHS,
        .slot_budget = slot_budget,
    };
}

/// Returns the deterministic composable KGDAG graph bindings for layer `layer_idx`
/// on the `oq4e` BF16 affine route (decode/verify uses row-invariant Q4-G64 GEMV or narrow
/// NAX; prefill uses BM=64 dense NAX BF16 with swappable affine weight loaders).
pub fn layerPlan(cfg: config.Config, layer_idx: u32, is_prefill: bool) types.LayerGraphBinding {
    const kind = types.layerKindFor(cfg, layer_idx);
    const has_ple = cfg.isPleLayer(layer_idx);
    const is_full = cfg.isFullAttnLayer(layer_idx);
    const is_moe = cfg.isMoe();

    const linear_graph: []const u8 = if (!cfg.affine.enabled)
        (if (is_prefill) "nax_bf16_gemm_nt_bf16" else "nax_bf16_narrow_nt_bf16")
    else switch (cfg.affine.bits) {
        4 => if (is_prefill) "nax_bf16_gemm_q4_g64_bf16" else "nax_bf16_q4_g64_row_inv_bf16",
        8 => "nax_bf16_gemm_q8_g64_bf16",
        2 => "nax_bf16_gemm_q2_g64_bf16",
        else => "nax_bf16_gemm_nt_bf16",
    };

    const moe_graph: []const u8 = if (!cfg.affine.enabled)
        "nax_bf16_moe_nt_bf16"
    else
        "nax_bf16_moe_q4_g64_bf16";

    return .{
        .layer_idx = layer_idx,
        .kind = kind,
        .has_ple = has_ple,
        .qkv_graph = linear_graph,
        .attn_or_gdn_graph = if (is_full)
            (if (is_prefill) "nax_prefill_bf16_dk256_wn2" else "attn_qsa_gather_sdpa_decode_partial")
        else
            "qwen4_gdn_chunk_inplace",
        .o_proj_graph = linear_graph,
        .mlp_or_moe_graph = if (is_moe) moe_graph else linear_graph,
        .epilogue_graph = if (is_full)
            "nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16"
        else
            "nax_bf16_sigtab_swiglu_bf16",
    };
}
