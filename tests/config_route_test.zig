// SPDX-License-Identifier: Apache-2.0
//! Integration tests for Qwen4 config/route matrix + schema-2 recipe files on disk.

const std = @import("std");
const qwen4 = @import("qwen4");
const route = qwen4.route;
const config = qwen4.config;

const testing = std.testing;

const recipe_files = [_][]const u8{
    "recipes/metal/default.yaml",
    "recipes/metal/apple10.yaml",
    "recipes/metal/apple10-m5-ultra-512.yaml",
    "recipes/metal/apple10@hint8.yaml",
    "recipes/metal/apple10@oq4e.yaml",
};

test "recipes: all 5 schema-2 Metal recipes exist, declare schema: 2, omit math_order and min_*/max_*" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    for (recipe_files) |rel| {
        const bytes = try cwd.readFileAlloc(io, rel, testing.allocator, .limited(64 * 1024));
        defer testing.allocator.free(bytes);
        try testing.expect(std.mem.indexOf(u8, bytes, "schema: 2") != null);
        try testing.expect(std.mem.indexOf(u8, bytes, "target:") != null);
        try testing.expect(std.mem.indexOf(u8, bytes, "serve:") != null);
        // Rule #1049: math_order is a Device knob, never a recipe field.
        try testing.expect(std.mem.indexOf(u8, bytes, "math_order") == null);
        // Rule #826: devmatch forbids min_*/max_* range predicates.
        try testing.expect(std.mem.indexOf(u8, bytes, "min_memory_gb") == null);
        try testing.expect(std.mem.indexOf(u8, bytes, "max_memory_gb") == null);
    }
}

test "routes x packs: end-to-end auto selection and fail-closed cross-route pin refusal" {
    const hint8_cfg = try config.parseConfigJson(testing.allocator,
        \\{"model_type":"qwen4_moe","vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8"}}
    );
    const oq4e_cfg = try config.parseConfigJson(testing.allocator,
        \\{"model_type":"qwen4_moe","vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"quantization":{"bits":4,"group_size":64}}
    );

    const opt_auto = try route.parseOptionsJson(testing.allocator, "");
    const opt_hint8 = try route.parseOptionsJson(testing.allocator, "{\"route\":\"hint8\"}");
    const opt_oq4e = try route.parseOptionsJson(testing.allocator, "{\"route\":\"oq4e\"}");

    try testing.expectEqual(route.ActiveRoute.hint8, try route.resolveRoute(opt_auto.route, hint8_cfg.pack_format));
    try testing.expectEqual(route.ActiveRoute.hint8, try route.resolveRoute(opt_hint8.route, hint8_cfg.pack_format));
    try testing.expectError(error.RoutePackMismatch, route.resolveRoute(opt_oq4e.route, hint8_cfg.pack_format));

    try testing.expectEqual(route.ActiveRoute.oq4e, try route.resolveRoute(opt_auto.route, oq4e_cfg.pack_format));
    try testing.expectEqual(route.ActiveRoute.oq4e, try route.resolveRoute(opt_oq4e.route, oq4e_cfg.pack_format));
    try testing.expectError(error.RoutePackMismatch, route.resolveRoute(opt_hint8.route, oq4e_cfg.pack_format));
}
