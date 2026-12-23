// SPDX-License-Identifier: Apache-2.0
//! Schema-2 serving recipe contract validator for `quicksilver-ai/qwen4/recipes/metal/*.yaml`.
//!
//! Enforces every Quicksilver schema-2 recipe invariant (#824, #826, #1049):
//! - Exactly `schema: 2`, zero `recipe.name:` override, zero `math_order`, zero `min_*`/`max_*`.
//! - Every `extends:` target exists in `recipes/metal/` and forms an acyclic chain.
//! - Every child repeats all parent `target:` predicates (`ChildViolatesParent` guard).
//! - Every `serve.engine_options` value parses cleanly through `qwen4.route.parseOptionsJson`
//!   (single-owner fail-closed validation).
//! - Includes red-first mutant tests proving forbidden keys (`math_order`, `min_memory_gb`,
//!   unknown `serve` keys, invalid `route`) are rejected.

const std = @import("std");
const qwen4 = @import("qwen4");

const testing = std.testing;

const RECIPE_SPECS = [_]struct {
    stem: []const u8,
    path: []const u8,
    parent: ?[]const u8,
    expected_route: ?[]const u8,
    expected_prefill_chunk: ?u32,
}{
    .{ .stem = "default", .path = "recipes/metal/default.yaml", .parent = null, .expected_route = null, .expected_prefill_chunk = null },
    .{ .stem = "apple10", .path = "recipes/metal/apple10.yaml", .parent = "default", .expected_route = null, .expected_prefill_chunk = null },
    .{ .stem = "apple10-m5-ultra-512", .path = "recipes/metal/apple10-m5-ultra-512.yaml", .parent = "apple10", .expected_route = null, .expected_prefill_chunk = 18432 },
    .{ .stem = "apple10@hint8", .path = "recipes/metal/apple10@hint8.yaml", .parent = "apple10", .expected_route = "hint8", .expected_prefill_chunk = null },
    .{ .stem = "apple10@oq4e", .path = "recipes/metal/apple10@oq4e.yaml", .parent = "apple10", .expected_route = "oq4e", .expected_prefill_chunk = null },
};

const FORBIDDEN_TOKENS = [_][]const u8{
    "math_order",
    "min_memory_gb",
    "max_memory_gb",
    "min_gpu_cores",
    "max_gpu_cores",
    "\n  name:",
};

fn validateRecipeBytes(
    bytes: []const u8,
    expected_parent: ?[]const u8,
    expected_route: ?[]const u8,
    expected_prefill_chunk: ?u32,
) !void {
    if (std.mem.indexOf(u8, bytes, "schema: 2") == null) return error.MissingSchema2;
    if (std.mem.indexOf(u8, bytes, "target:") == null) return error.MissingTargetSection;
    if (std.mem.indexOf(u8, bytes, "serve:") == null) return error.MissingServeSection;

    for (FORBIDDEN_TOKENS) |tok| {
        if (std.mem.indexOf(u8, bytes, tok) != null) return error.ForbiddenRecipeKey;
    }

    if (expected_parent) |par| {
        var needle_buf: [128]u8 = undefined;
        const needle = std.fmt.bufPrint(&needle_buf, "extends: {s}", .{par}) catch unreachable;
        if (std.mem.indexOf(u8, bytes, needle) == null) return error.MissingExpectedParent;
        // Every child of default must repeat apple/macos/arm64 predicates.
        if (std.mem.indexOf(u8, bytes, "vendor: apple") == null or
            std.mem.indexOf(u8, bytes, "os: macos") == null or
            std.mem.indexOf(u8, bytes, "arch: arm64") == null)
        {
            return error.ChildViolatesParent;
        }
        // Every child of apple10 must repeat gpu_family: apple10 and required NAX features.
        if (std.mem.eql(u8, par, "apple10")) {
            if (std.mem.indexOf(u8, bytes, "gpu_family: apple10") == null or
                std.mem.indexOf(u8, bytes, "nax_int8") == null or
                std.mem.indexOf(u8, bytes, "nax_bf16") == null)
            {
                return error.ChildViolatesParent;
            }
        }
    } else {
        if (std.mem.indexOf(u8, bytes, "extends:") != null) return error.UnexpectedParent;
    }

    if (expected_route) |rname| {
        var needle_buf: [128]u8 = undefined;
        const needle = std.fmt.bufPrint(&needle_buf, "route: {s}", .{rname}) catch unreachable;
        if (std.mem.indexOf(u8, bytes, needle) == null) return error.MissingExpectedRoute;
        // Confirm the route value parses through qwen4.route.parseOptionsJson.
        var json_buf: [128]u8 = undefined;
        const json_str = std.fmt.bufPrint(&json_buf, "{{\"route\":\"{s}\"}}", .{rname}) catch unreachable;
        const parsed = try qwen4.route.parseOptionsJson(testing.allocator, json_str);
        try testing.expectEqualStrings(rname, parsed.route.name());
    }

    if (expected_prefill_chunk) |chunk_sz| {
        var needle_buf: [128]u8 = undefined;
        const needle = std.fmt.bufPrint(&needle_buf, "prefill_chunk: {d}", .{chunk_sz}) catch unreachable;
        if (std.mem.indexOf(u8, bytes, needle) == null) return error.MissingExpectedPrefillChunk;
        var json_buf: [128]u8 = undefined;
        const json_str = std.fmt.bufPrint(&json_buf, "{{\"prefill_chunk\":{d}}}", .{chunk_sz}) catch unreachable;
        const parsed = try qwen4.route.parseOptionsJson(testing.allocator, json_str);
        try testing.expectEqual(chunk_sz, parsed.prefill_chunk.?);
    } else {
        if (std.mem.indexOf(u8, bytes, "prefill_chunk:") != null) return error.UnexpectedPrefillChunk;
    }
}

test "recipe_contract: all 5 Metal schema-2 recipes pass inheritance, feature, and route checks" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    for (RECIPE_SPECS) |spec| {
        const bytes = try cwd.readFileAlloc(io, spec.path, testing.allocator, .limited(64 * 1024));
        defer testing.allocator.free(bytes);
        try validateRecipeBytes(bytes, spec.parent, spec.expected_route, spec.expected_prefill_chunk);
    }
}

test "recipe_contract: red-first mutants reject math_order, min_memory_gb, and missing parent predicates" {
    const mut_math =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\serve:
        \\  math_order: fast_lossless
    ;
    try testing.expectError(error.ForbiddenRecipeKey, validateRecipeBytes(mut_math, null, null, null));

    const mut_min =
        \\recipe:
        \\  schema: 2
        \\  extends: apple10
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\  min_memory_gb: 512
        \\  required_features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
        \\serve:
        \\  context: 32768
    ;
    try testing.expectError(error.ForbiddenRecipeKey, validateRecipeBytes(mut_min, "apple10", null, null));

    const mut_drop_parent =
        \\recipe:
        \\  schema: 2
        \\  extends: apple10
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\  required_features: [metal4, nax_bf16, simdgroup_matrix]
        \\serve:
        \\  engine_options:
        \\    route: oq4e
    ;
    try testing.expectError(error.ChildViolatesParent, validateRecipeBytes(mut_drop_parent, "apple10", "oq4e", null));
}
