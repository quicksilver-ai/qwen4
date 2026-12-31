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
const served_model = @import("../shared/served_model.zig");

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
};

pub const MAX_GDN_LAYERS: u32 = 128;

pub const ValidationError = error{
    RoutePackMismatch,
    ModelValueNotServed,
    InvalidLayerGeometry,
    TooManyGdnLayers,
};

/// Counts the layers. Refuses a value that `served_model` does not serve, and more GDN layers than the fixed per-layer
/// ping-pong tracking holds (`MAX_GDN_LAYERS`).
pub fn checkSizes(cfg: config.Config) ValidationError!kv_cache.LayerCounts {
    if (served_model.firstUnserved(&cfg) != null) return error.ModelValueNotServed;
    const counts = kv_cache.countLayers(cfg);
    if (counts.gdn_layers > MAX_GDN_LAYERS) return error.TooManyGdnLayers;
    return counts;
}

pub fn layerKindFor(cfg: config.Config, layer_idx: u32) LayerKind {
    const is_full = cfg.isFullAttnLayer(layer_idx);
    const is_moe = cfg.isMoe();
    if (is_full) {
        return if (is_moe) .full_attn_moe else .full_attn_dense;
    }
    return if (is_moe) .gdn_moe else .gdn_dense;
}
