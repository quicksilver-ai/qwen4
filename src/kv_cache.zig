// SPDX-License-Identifier: Apache-2.0
//! How many layers of each kind a model has. Their memory is part of `memory_plan.zig`.

const std = @import("std");
const config = @import("config.zig");

pub const LayerCounts = struct {
    /// Layers with a K and V cache.
    full_attn_layers: u32 = 0,
    /// Layers with recurrent state.
    gdn_layers: u32 = 0,
};

pub fn countLayers(cfg: config.Config) LayerCounts {
    var out: LayerCounts = .{};
    for (0..cfg.num_hidden_layers) |li| {
        if (cfg.isFullAttnLayer(@intCast(li))) out.full_attn_layers += 1 else out.gdn_layers += 1;
    }
    return out;
}

test "kv_cache: a 40-layer Qwen4 has 10 full attention and 30 GDN layers" {
    const counts = countLayers(.{ .num_hidden_layers = 40, .full_attention_interval = 4 });
    try std.testing.expectEqual(LayerCounts{ .full_attn_layers = 10, .gdn_layers = 30 }, counts);
}
