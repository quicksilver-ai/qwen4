// SPDX-License-Identifier: Apache-2.0
//! Shared execution-route contract implemented by both `routes/hint8` (INT8 NAX + HINT4L)
//! and `routes/oq4e` (BF16 non-INT8 MLX affine `q4_g64`/`q8_g64`/BF16).
//!
//! Guarantees that both routes expose the exact same layer topology, memory accounting,
//! weight-manifest validation, and KGDAG graph-binding inventory to `src/engine.zig`.

const std = @import("std");
const config = @import("../config.zig");
const route = @import("../route.zig");
const kv_cache = @import("../kv_cache.zig");

pub const LayerKind = enum {
    gdn_moe,
    full_attn_moe,
    gdn_dense,
    full_attn_dense,
};

pub const LayerGraphBinding = struct {
    layer_idx: u32,
    kind: LayerKind,
    has_ple: bool,
    qkv_graph: []const u8,
    attn_or_gdn_graph: []const u8,
    o_proj_graph: []const u8,
    mlp_or_moe_graph: []const u8,
    epilogue_graph: []const u8,
};

pub const RouteManifestSummary = struct {
    active_route: route.ActiveRoute,
    pack_format: route.PackFormat,
    num_layers: u32,
    full_attn_layers: u32,
    gdn_layers: u32,
    uses_int8_activations: bool,
    uses_fwht256: bool,
    uses_sigtab_bf16_gates: bool,
    uses_q4_row_invariant: bool,
    turbonax_groups: []const []const u8,
    qwen4_model_graphs: []const []const u8,
    slot_budget: kv_cache.SlotBudget,
};

pub const MAX_GDN_LAYERS: u32 = 128;

pub const ValidationError = error{
    RoutePackMismatch,
    UnsupportedQuantBits,
    UnsupportedGroupSize,
    UnsupportedBlockSize,
    UnsupportedHadamard,
    InvalidLayerGeometry,
    TooManyGdnLayers,
    MemoryBudgetExceeded,
};

/// Validates that a single active slot's KV + GDN + QSA budget fits inside `memory_budget_bytes`
/// (0 means unlimited / caller-managed) and that the model's GDN layer count fits within the
/// fixed per-layer ping-pong tracking bound (`MAX_GDN_LAYERS`).
pub fn checkMemoryBudget(cfg: config.Config, context_window: u32, memory_budget_bytes: u64) ValidationError!kv_cache.SlotBudget {
    const budget = kv_cache.estimateSlotBudget(cfg, context_window);
    if (budget.gdn_layers > MAX_GDN_LAYERS) {
        return error.TooManyGdnLayers;
    }
    if (memory_budget_bytes != 0 and budget.totalBytes() > memory_budget_bytes) {
        return error.MemoryBudgetExceeded;
    }
    return budget;
}

pub fn layerKindFor(cfg: config.Config, layer_idx: u32) LayerKind {
    const is_full = cfg.isFullAttnLayer(layer_idx);
    const is_moe = cfg.isMoe();
    if (is_full) {
        return if (is_moe) .full_attn_moe else .full_attn_dense;
    }
    return if (is_moe) .gdn_moe else .gdn_dense;
}
