// SPDX-License-Identifier: Apache-2.0
//! Unified dispatcher over `quicksilver-ai/qwen4` execution routes (`hint8` and `oq4e`).

pub const types = @import("types.zig");
pub const weights = @import("weights.zig");
pub const decoder_profile = @import("decoder_profile.zig");
pub const forward_plan = @import("forward_plan.zig");
pub const forward_dataflow = @import("forward_dataflow.zig");
pub const gpu_step = @import("gpu_step.zig");
pub const hint8 = @import("hint8/plan.zig");
pub const oq4e = @import("oq4e/plan.zig");
pub const rdna = @import("rdna/plan.zig");
pub const rdna_hint = @import("rdna/hint_policy.zig");
pub const cuda = @import("cuda/plan.zig");

const std = @import("std");
const config = @import("../config.zig");
const route = @import("../route.zig");
const served_model = @import("../shared/served_model.zig");

pub fn validateAndSummarizeRoute(
    active: route.ActiveRoute,
    cfg: config.Config,
) types.ValidationError!types.RouteManifestSummary {
    return switch (active) {
        .hint8 => hint8.validateAndSummarize(cfg),
        .rdna_hint => {
            if (!rdna.isSupportedGeometry(cfg)) return error.InvalidLayerGeometry;
            return hint8.validateAndSummarize(cfg);
        },
        .oq4e => oq4e.validateAndSummarize(cfg),
        .rdna_gguf => rdna.validateAndSummarize(cfg),
        .cuda => cuda.validateAndSummarize(cfg),
    };
}

/// The value that `validateAndSummarizeRoute` refused, as text in `buf`. Empty if it was none of the served values.
pub fn refusedValue(active: route.ActiveRoute, cfg: config.Config, buf: []u8) []const u8 {
    if (active == .rdna_gguf or active == .rdna_hint) return rdna.unsupportedValue(cfg, buf);
    const value = served_model.firstUnserved(&cfg) orelse return "";
    return std.fmt.bufPrint(buf, "config.json: {f}", .{value}) catch "";
}

pub fn layerPlanForRoute(
    active: route.ActiveRoute,
    cfg: config.Config,
    layer_idx: u32,
    is_prefill: bool,
) types.LayerGraphBinding {
    return switch (active) {
        .hint8, .rdna_hint => hint8.layerPlan(cfg, layer_idx, is_prefill),
        .oq4e => oq4e.layerPlan(cfg, layer_idx, is_prefill),
        .rdna_gguf => rdna.layerPlan(cfg, layer_idx, is_prefill),
        .cuda => cuda.layerPlan(cfg, layer_idx, is_prefill),
    };
}

test {
    _ = decoder_profile;
    _ = gpu_step;
    _ = forward_dataflow;
    _ = cuda;
}
