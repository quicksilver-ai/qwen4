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
pub const cuda = @import("cuda/plan.zig");

const config = @import("../config.zig");
const route = @import("../route.zig");

pub fn validateAndSummarizeRoute(
    active: route.ActiveRoute,
    cfg: config.Config,
) types.ValidationError!types.RouteManifestSummary {
    return switch (active) {
        .hint8 => hint8.validateAndSummarize(cfg),
        .oq4e => oq4e.validateAndSummarize(cfg),
        .rdna_gguf => rdna.validateAndSummarize(cfg),
        .cuda_basalt => cuda.validateAndSummarize(cfg),
    };
}

pub fn layerPlanForRoute(
    active: route.ActiveRoute,
    cfg: config.Config,
    layer_idx: u32,
    is_prefill: bool,
) types.LayerGraphBinding {
    return switch (active) {
        .hint8 => hint8.layerPlan(cfg, layer_idx, is_prefill),
        .oq4e => oq4e.layerPlan(cfg, layer_idx, is_prefill),
        .rdna_gguf => rdna.layerPlan(cfg, layer_idx, is_prefill),
        .cuda_basalt => cuda.layerPlan(cfg, layer_idx, is_prefill),
    };
}

test {
    _ = decoder_profile;
    _ = gpu_step;
    _ = forward_dataflow;
    _ = cuda;
}
