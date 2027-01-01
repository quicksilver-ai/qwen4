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
const qs = @import("quicksilver");
const qd = qs.quickdevice;

const testing = std.testing;

const RECIPE_SPECS = [_]struct {
    stem: []const u8,
    path: []const u8,
    parent: ?[]const u8,
    expected_route: ?[]const u8,
    expected_prefill_chunk: ?u32,
    expected_draft_model: ?[]const u8,
}{
    .{ .stem = "default", .path = "recipes/metal/default.yaml", .parent = null, .expected_route = null, .expected_prefill_chunk = null, .expected_draft_model = null },
    .{ .stem = "apple10", .path = "recipes/metal/apple10.yaml", .parent = "default", .expected_route = null, .expected_prefill_chunk = null, .expected_draft_model = "Qwen4-35B-A3B-Dflash2" },
    .{ .stem = "apple10-m5-ultra-512", .path = "recipes/metal/apple10-m5-ultra-512.yaml", .parent = "apple10", .expected_route = null, .expected_prefill_chunk = 18432, .expected_draft_model = null },
    .{ .stem = "apple10@hint8", .path = "recipes/metal/apple10@hint8.yaml", .parent = "apple10", .expected_route = "hint8", .expected_prefill_chunk = null, .expected_draft_model = "Qwen4-35B-A3B-Dflash2" },
    .{ .stem = "apple10@oq4e", .path = "recipes/metal/apple10@oq4e.yaml", .parent = "apple10", .expected_route = "oq4e", .expected_prefill_chunk = null, .expected_draft_model = "" },
    .{ .stem = "apple10-m5-ultra-512@hint8", .path = "recipes/metal/apple10-m5-ultra-512@hint8.yaml", .parent = "apple10@hint8", .expected_route = "hint8", .expected_prefill_chunk = 18432, .expected_draft_model = null },
    .{ .stem = "apple10-m5-ultra-512@oq4e", .path = "recipes/metal/apple10-m5-ultra-512@oq4e.yaml", .parent = "apple10@oq4e", .expected_route = "oq4e", .expected_prefill_chunk = 18432, .expected_draft_model = null },
};

const RDNA_RECIPE_SPECS = [_]struct {
    stem: []const u8,
    path: []const u8,
    parent: ?[]const u8,
    expected_route: ?[]const u8,
    expected_prefill_chunk: ?u32,
}{
    .{ .stem = "default", .path = "recipes/rdna4/default.yaml", .parent = null, .expected_route = "auto", .expected_prefill_chunk = 512 },
    .{ .stem = "gfx1151-strix-halo", .path = "recipes/rdna4/gfx1151-strix-halo.yaml", .parent = "default", .expected_route = "auto", .expected_prefill_chunk = 0 },
    .{ .stem = "gfx1201-r9700", .path = "recipes/rdna4/gfx1201-r9700.yaml", .parent = "default", .expected_route = "auto", .expected_prefill_chunk = 0 },
};

const CUDA_RECIPE_SPECS = [_]struct {
    stem: []const u8,
    path: []const u8,
    parent: ?[]const u8,
    expected_route: ?[]const u8,
    expected_prefill_chunk: ?u32,
}{
    .{ .stem = "default", .path = "recipes/cuda/default.yaml", .parent = null, .expected_route = "cuda", .expected_prefill_chunk = null },
    .{ .stem = "default@hint8", .path = "recipes/cuda/default@hint8.yaml", .parent = "default", .expected_route = "cuda", .expected_prefill_chunk = null },
    .{ .stem = "default@nvfp4", .path = "recipes/cuda/default@nvfp4.yaml", .parent = "default", .expected_route = "cuda", .expected_prefill_chunk = null },
    .{ .stem = "sm120-rtx5090", .path = "recipes/cuda/sm120-rtx5090.yaml", .parent = "default", .expected_route = "cuda", .expected_prefill_chunk = null },
    .{ .stem = "sm120-rtx5090@hint8", .path = "recipes/cuda/sm120-rtx5090@hint8.yaml", .parent = "default@hint8", .expected_route = "cuda", .expected_prefill_chunk = null },
    .{ .stem = "sm120-rtx5090@nvfp4", .path = "recipes/cuda/sm120-rtx5090@nvfp4.yaml", .parent = "default@nvfp4", .expected_route = "cuda", .expected_prefill_chunk = null },
    .{ .stem = "sm120-rtx-pro-6000", .path = "recipes/cuda/sm120-rtx-pro-6000.yaml", .parent = "default", .expected_route = "cuda", .expected_prefill_chunk = null },
    .{ .stem = "sm120-rtx-pro-6000@hint8", .path = "recipes/cuda/sm120-rtx-pro-6000@hint8.yaml", .parent = "default@hint8", .expected_route = "cuda", .expected_prefill_chunk = null },
    .{ .stem = "sm120-rtx-pro-6000@nvfp4", .path = "recipes/cuda/sm120-rtx-pro-6000@nvfp4.yaml", .parent = "default@nvfp4", .expected_route = "cuda", .expected_prefill_chunk = null },
    .{ .stem = "sm121-gb10", .path = "recipes/cuda/sm121-gb10.yaml", .parent = "default", .expected_route = "cuda", .expected_prefill_chunk = null },
    .{ .stem = "sm121-gb10@hint8", .path = "recipes/cuda/sm121-gb10@hint8.yaml", .parent = "default@hint8", .expected_route = "cuda", .expected_prefill_chunk = null },
    .{ .stem = "sm121-gb10@nvfp4", .path = "recipes/cuda/sm121-gb10@nvfp4.yaml", .parent = "default@nvfp4", .expected_route = "cuda", .expected_prefill_chunk = null },
};

const FORBIDDEN_TOKENS = [_][]const u8{
    "math_order",
    "min_memory_gb",
    "max_memory_gb",
    "min_gpu_cores",
    "max_gpu_cores",
    "\n  name:",
    "\noptions:",
};

fn validateRecipeBytes(
    bytes: []const u8,
    expected_parent: ?[]const u8,
    expected_route: ?[]const u8,
    expected_prefill_chunk: ?u32,
    expected_draft_model: ?[]const u8,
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
        // Every child of a Metal parent repeats apple/macos/arm64; RDNA repeats amd/linux/x86_64/wave32;
        // CUDA repeats nvidia/linux/x86_64/fp4/fp8/tma/tensor_cores.
        const is_rdna = std.mem.indexOf(u8, bytes, "vendor: amd") != null;
        const is_cuda = std.mem.indexOf(u8, bytes, "vendor: nvidia") != null;
        if (is_rdna) {
            if (std.mem.indexOf(u8, bytes, "os: linux") == null or
                std.mem.indexOf(u8, bytes, "arch: x86_64") == null or
                std.mem.indexOf(u8, bytes, "wave32") == null)
            {
                return error.ChildViolatesParent;
            }
        } else if (is_cuda) {
            const is_chip_specific = std.mem.indexOf(u8, bytes, "device_id:") != null;
            const has_arch = std.mem.indexOf(u8, bytes, "arch: x86_64") != null or
                std.mem.indexOf(u8, bytes, "arch: arm64") != null;
            if (std.mem.indexOf(u8, bytes, "os: linux") == null or
                (is_chip_specific and !has_arch) or
                std.mem.indexOf(u8, bytes, "fp4") == null or
                std.mem.indexOf(u8, bytes, "fp8") == null or
                std.mem.indexOf(u8, bytes, "tma") == null or
                std.mem.indexOf(u8, bytes, "tensor_cores") == null)
            {
                return error.ChildViolatesParent;
            }
        } else {
            if (std.mem.indexOf(u8, bytes, "vendor: apple") == null or
                std.mem.indexOf(u8, bytes, "os: macos") == null or
                std.mem.indexOf(u8, bytes, "arch: arm64") == null)
            {
                return error.ChildViolatesParent;
            }
        }
        // Every child of apple10 (or apple10@*) must repeat gpu_family: apple10 and required NAX features.
        if (std.mem.startsWith(u8, par, "apple10")) {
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
        if (chunk_sz == 0) {
            try testing.expectEqual(@as(?u32, null), parsed.prefill_chunk);
        } else {
            try testing.expectEqual(chunk_sz, parsed.prefill_chunk.?);
        }
    } else {
        if (std.mem.indexOf(u8, bytes, "prefill_chunk:") != null) return error.UnexpectedPrefillChunk;
    }

    // qsrv resolves `./` and `../` option values against the recipe file and refuses a missing path, so
    // such a value would stop every user without the folder. A plain name goes to the engine unchanged.
    if (std.mem.indexOf(u8, bytes, "draft_model: ./") != null or
        std.mem.indexOf(u8, bytes, "draft_model: ../") != null) return error.DraftModelRelativeToRecipe;
    if (expected_draft_model) |dm| {
        var needle_buf: [160]u8 = undefined;
        // An empty value switches off the draft model of the parent.
        const needle = std.fmt.bufPrint(&needle_buf, "draft_model: {s}\n", .{if (dm.len > 0) dm else "\"\""}) catch unreachable;
        if (std.mem.indexOf(u8, bytes, needle) == null) return error.MissingExpectedDraftModel;
        var json_buf: [160]u8 = undefined;
        const json_str = std.fmt.bufPrint(&json_buf, "{{\"draft_model\":\"{s}\"}}", .{dm}) catch unreachable;
        var parsed = try qwen4.route.parseOptionsJson(testing.allocator, json_str);
        defer parsed.deinit(testing.allocator);
        try testing.expectEqualStrings(dm, parsed.draft_model orelse "");
    } else {
        if (std.mem.indexOf(u8, bytes, "draft_model:") != null) return error.UnexpectedDraftModel;
    }
}

test "recipe_contract: all 7 Metal schema-2 recipes pass inheritance, feature, route, and flat single-base quant checks" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    for (RECIPE_SPECS) |spec| {
        const bytes = try cwd.readFileAlloc(io, spec.path, testing.allocator, .limited(64 * 1024));
        defer testing.allocator.free(bytes);
        try validateRecipeBytes(bytes, spec.parent, spec.expected_route, spec.expected_prefill_chunk, spec.expected_draft_model);
        // Flat single-base quant rule (#208): every base-tier `@<quant>` extends `apple10` directly,
        // and every `apple10-m5-ultra-512@<quant>` extends its matching `apple10@<quant>` directly
        // (no sideways multi-hop chains across quants, and no `@int8`/`@bf16` precision recipe variants).
        if (std.mem.startsWith(u8, spec.stem, "apple10@")) {
            try testing.expectEqualStrings("apple10", spec.parent.?);
        } else if (std.mem.startsWith(u8, spec.stem, "apple10-m5-ultra-512@")) {
            const suffix = spec.stem["apple10-m5-ultra-512@".len..];
            var par_buf: [64]u8 = undefined;
            const expected_par = std.fmt.bufPrint(&par_buf, "apple10@{s}", .{suffix}) catch unreachable;
            try testing.expectEqualStrings(expected_par, spec.parent.?);
        }
    }
}

fn parsePrefillChunkFromRecipeYaml(bytes: []const u8) !u32 {
    const key = "prefill_chunk:";
    const idx = std.mem.indexOf(u8, bytes, key) orelse return error.MissingExpectedPrefillChunk;
    const rest = std.mem.trimStart(u8, bytes[idx + key.len ..], " \t");
    const end = std.mem.indexOfAny(u8, rest, "\r\n# ") orelse rest.len;
    return try std.fmt.parseInt(u32, rest[0..end], 10);
}

test "recipe_contract: all three M5 Ultra 512 recipes agree dynamically on prefill_chunk" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const base_bytes = try cwd.readFileAlloc(io, "recipes/metal/apple10-m5-ultra-512.yaml", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(base_bytes);
    const hint8_bytes = try cwd.readFileAlloc(io, "recipes/metal/apple10-m5-ultra-512@hint8.yaml", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(hint8_bytes);
    const oq4e_bytes = try cwd.readFileAlloc(io, "recipes/metal/apple10-m5-ultra-512@oq4e.yaml", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(oq4e_bytes);

    const base_chunk = try parsePrefillChunkFromRecipeYaml(base_bytes);
    const hint8_chunk = try parsePrefillChunkFromRecipeYaml(hint8_bytes);
    const oq4e_chunk = try parsePrefillChunkFromRecipeYaml(oq4e_bytes);
    try testing.expectEqual(base_chunk, hint8_chunk);
    try testing.expectEqual(base_chunk, oq4e_chunk);
}

test "recipe_contract: all 3 AMD RDNA and 2 NVIDIA CUDA schema-2 recipes pass inheritance, feature, and route checks" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    for (RDNA_RECIPE_SPECS) |spec| {
        const bytes = try cwd.readFileAlloc(io, spec.path, testing.allocator, .limited(64 * 1024));
        defer testing.allocator.free(bytes);
        try validateRecipeBytes(bytes, spec.parent, spec.expected_route, spec.expected_prefill_chunk, null);
    }
    for (CUDA_RECIPE_SPECS) |spec| {
        const bytes = try cwd.readFileAlloc(io, spec.path, testing.allocator, .limited(64 * 1024));
        defer testing.allocator.free(bytes);
        try validateRecipeBytes(bytes, spec.parent, spec.expected_route, spec.expected_prefill_chunk, null);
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
    try testing.expectError(error.ForbiddenRecipeKey, validateRecipeBytes(mut_math, null, null, null, null));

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
    try testing.expectError(error.ForbiddenRecipeKey, validateRecipeBytes(mut_min, "apple10", null, null, null));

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
    try testing.expectError(error.ChildViolatesParent, validateRecipeBytes(mut_drop_parent, "apple10", "oq4e", null, null));

    // A `draft_model` that qsrv would resolve against the recipe file.
    inline for (.{ "./", "../" }) |prefix| {
        try testing.expectError(error.DraftModelRelativeToRecipe, validateRecipeBytes(
            "recipe:\n  schema: 2\ntarget:\n  vendor: apple\n  os: macos\n  arch: arm64\n" ++
                "  required_features: [simdgroup_matrix]\nserve:\n  engine_options:\n    draft_model: " ++ prefix ++ "Draft\n",
            null,
            null,
            null,
            prefix ++ "Draft",
        ));
    }
}

test "recipe_contract: real quickdevice.recipes.loadRecipes + seal + selectChain on recipes/ (M5 Ultra, Apple10 variants, M3 Max)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var conflict: qd.devmatch.SealConflict = undefined;
    var set = try qd.recipes.loadRecipes(testing.allocator, io, &.{"recipes"}, "serve", &conflict);
    defer set.deinit(testing.allocator);

    // Exact 18 recipes (7 Metal + 3 RDNA4 + 8 CUDA) sealed with zero skipped entries and zero conflicts.
    try testing.expectEqual(@as(usize, 22), set.recipes.len);
    try testing.expectEqual(@as(usize, 0), set.skipped.len);

    // 1. M5 Ultra 512 GiB (apple10 + metal4 + nax_int8 + nax_bf16 + simdgroup_matrix):
    var m5_ultra = try qd.testProfile(testing.allocator, .{
        .vendor = qd.Vendor.apple,
        .os = qd.Os.macos,
        .arch = qd.Arch.arm64,
        .gpu_family = "apple10",
        .vram_gb = 512,
        .total_memory_bytes = @as(u64, 512) * 1024 * 1024 * 1024,
        .unified_memory = true,
        .endpoints = &[_][]const u8{"metal"},
        .features = &[_][]const u8{ "metal4", "nax_int8", "nax_bf16", "simdgroup_matrix" },
    }, .metal);
    defer m5_ultra.deinit(testing.allocator);

    // Default chain: default -> apple10 -> apple10-m5-ultra-512
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &m5_ultra, "metal", null, null, &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 3), sel.chain.len);
        try testing.expectEqualStrings("metal/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("metal/apple10", set.recipes[sel.chain[1]].name);
        try testing.expectEqualStrings("metal/apple10-m5-ultra-512", set.recipes[sel.chain[2]].name);
        // Without a variant, a HINT pack uses the draft model in its folder, and all Metal base recipes use automatic context (0).
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[0]].payload_raw, "context: 0") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[1]].payload_raw, "context: 0") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "context: 0") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[1]].payload_raw, "draft_model: Qwen4-35B-A3B-Dflash2") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "draft_model:") == null);
    }

    // Variant `hint4l` is removed from recipes and fails closed.
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        try testing.expectError(
            error.VariantNotFound,
            qd.recipes.selectChain(testing.allocator, &set, &m5_ultra, "metal", null, "hint4l", &diag),
        );
    }

    // Variant `hint8` on M5 Ultra 512 GiB selects `apple10-m5-ultra-512@hint8` (`prefill_chunk: 18432` + `route: hint8`; it inherits `draft_model` from `apple10@hint8`).
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &m5_ultra, "metal", null, "hint8", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 4), sel.chain.len);
        try testing.expectEqualStrings("metal/apple10@hint8", set.recipes[sel.chain[2]].name);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "draft_model: Qwen4-35B-A3B-Dflash2") != null);
        try testing.expectEqualStrings("metal/apple10-m5-ultra-512@hint8", set.recipes[sel.chain[3]].name);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "prefill_chunk: 18432") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "route: hint8") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "draft_model:") == null);
    }

    // Variant `oq4e` on M5 Ultra 512 GiB selects `apple10-m5-ultra-512@oq4e` (`prefill_chunk: 18432` + `route: oq4e`, no draft model).
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &m5_ultra, "metal", null, "oq4e", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 4), sel.chain.len);
        try testing.expectEqualStrings("metal/apple10@oq4e", set.recipes[sel.chain[2]].name);
        try testing.expectEqualStrings("metal/apple10-m5-ultra-512@oq4e", set.recipes[sel.chain[3]].name);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "prefill_chunk: 18432") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "route: oq4e") != null);
        // It drafts with the MTP head in the pack, so it switches off the draft model of `apple10`.
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "draft_model: \"\"") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "draft_model:") == null);
    }

    // 1b. Non-512 Apple10 (M5 Max 128 GiB): variants resolve to `apple10@hint8` / `apple10@oq4e`.
    var m5_max = try qd.testProfile(testing.allocator, .{
        .vendor = qd.Vendor.apple,
        .os = qd.Os.macos,
        .arch = qd.Arch.arm64,
        .gpu_family = "apple10",
        .vram_gb = 128,
        .total_memory_bytes = @as(u64, 128) * 1024 * 1024 * 1024,
        .unified_memory = true,
        .endpoints = &[_][]const u8{"metal"},
        .features = &[_][]const u8{ "metal4", "nax_int8", "nax_bf16", "simdgroup_matrix" },
    }, .metal);
    defer m5_max.deinit(testing.allocator);

    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &m5_max, "metal", null, "hint8", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 3), sel.chain.len);
        try testing.expectEqualStrings("metal/apple10@hint8", set.recipes[sel.chain[2]].name);
    }
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &m5_max, "metal", null, "oq4e", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 3), sel.chain.len);
        try testing.expectEqualStrings("metal/apple10@oq4e", set.recipes[sel.chain[2]].name);
    }

    // 2. Non-Apple10 Apple Silicon (M3 Max 64 GiB, no NAX):
    //    default chain resolves to `metal/default`, and forcing `metal/apple10@hint8` fails closed.
    var m3_max = try qd.testProfile(testing.allocator, .{
        .vendor = qd.Vendor.apple,
        .os = qd.Os.macos,
        .arch = qd.Arch.arm64,
        .gpu_family = "apple9",
        .vram_gb = 64,
        .total_memory_bytes = @as(u64, 64) * 1024 * 1024 * 1024,
        .unified_memory = true,
        .endpoints = &[_][]const u8{"metal"},
        .features = &[_][]const u8{"simdgroup_matrix"},
    }, .metal);
    defer m3_max.deinit(testing.allocator);

    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &m3_max, "metal", null, null, &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 1), sel.chain.len);
        try testing.expectEqualStrings("metal/default", set.recipes[sel.chain[0]].name);
    }
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        try testing.expectError(
            error.AttestedFeatureNotObserved,
            qd.recipes.selectChain(testing.allocator, &set, &m3_max, "metal", "metal/apple10@hint8", null, &diag),
        );
    }

    // 3. AMD Strix Halo (gfx1151, RDNA 3.5, 128 GiB unified, Linux x86_64):
    //    default chain resolves to `rdna4/default -> rdna4/gfx1151-strix-halo`.
    var strix_halo = try qd.testProfile(testing.allocator, .{
        .vendor = qd.Vendor.amd,
        .os = qd.Os.linux,
        .arch = qd.Arch.x86_64,
        .gpu_family = "gfx1151",
        .vram_gb = 128,
        .total_memory_bytes = @as(u64, 128) * 1024 * 1024 * 1024,
        .unified_memory = true,
        .endpoints = &[_][]const u8{"rdna4"},
        .features = &[_][]const u8{ "rdna35", "wmma_bf16", "wmma_int8", "wave32" },
    }, .host);
    defer strix_halo.deinit(testing.allocator);

    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &strix_halo, "rdna4", null, null, &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 2), sel.chain.len);
        try testing.expectEqualStrings("rdna4/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("rdna4/gfx1151-strix-halo", set.recipes[sel.chain[1]].name);
    }

    // 3b. Real-silicon Strix Halo where Linux MemTotal exposes 125 GiB after BIOS carveout:
    //     MUST still auto-select `rdna4/default -> rdna4/gfx1151-strix-halo`.
    var strix_halo_125g = try qd.testProfile(testing.allocator, .{
        .vendor = qd.Vendor.amd,
        .os = qd.Os.linux,
        .arch = qd.Arch.x86_64,
        .gpu_family = "gfx1151",
        .vram_gb = 125,
        .total_memory_bytes = @as(u64, 125) * 1024 * 1024 * 1024,
        .unified_memory = true,
        .endpoints = &[_][]const u8{"rdna4"},
        .features = &[_][]const u8{ "rdna35", "wmma_bf16", "wmma_int8", "wave32" },
    }, .host);
    defer strix_halo_125g.deinit(testing.allocator);

    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &strix_halo_125g, "rdna4", null, null, &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 2), sel.chain.len);
        try testing.expectEqualStrings("rdna4/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("rdna4/gfx1151-strix-halo", set.recipes[sel.chain[1]].name);
    }

    // 4. AMD Radeon R9700 (gfx1201, RDNA 4, 32 GiB discrete, Linux x86_64):
    //    default chain resolves to `rdna4/default -> rdna4/gfx1201-r9700`.
    //    Features match `quickdevice/src/probe.zig` (`rdna4`, `wmma_bf16`, `wmma_fp8`, `wave32`).
    var r9700 = try qd.testProfile(testing.allocator, .{
        .vendor = qd.Vendor.amd,
        .os = qd.Os.linux,
        .arch = qd.Arch.x86_64,
        .gpu_family = "gfx1201",
        .vram_gb = 32,
        .total_memory_bytes = @as(u64, 32) * 1024 * 1024 * 1024,
        .unified_memory = false,
        .endpoints = &[_][]const u8{"rdna4"},
        .features = &[_][]const u8{ "rdna4", "wmma_bf16", "wmma_fp8", "wave32" },
    }, .host);
    defer r9700.deinit(testing.allocator);

    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &r9700, "rdna4", null, null, &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 2), sel.chain.len);
        try testing.expectEqualStrings("rdna4/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("rdna4/gfx1201-r9700", set.recipes[sel.chain[1]].name);
    }

    // 4b. 16 GiB gfx1201 (RX 9070 / 9070 XT) MUST NOT select the 32 GiB R9700 recipe (`memory_gb: 32`).
    var rx9070 = try qd.testProfile(testing.allocator, .{
        .vendor = qd.Vendor.amd,
        .os = qd.Os.linux,
        .arch = qd.Arch.x86_64,
        .gpu_family = "gfx1201",
        .vram_gb = 16,
        .total_memory_bytes = @as(u64, 16) * 1024 * 1024 * 1024,
        .unified_memory = false,
        .endpoints = &[_][]const u8{"rdna4"},
        .features = &[_][]const u8{ "rdna4", "wmma_bf16", "wmma_fp8", "wave32" },
    }, .host);
    defer rx9070.deinit(testing.allocator);

    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &rx9070, "rdna4", null, null, &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 1), sel.chain.len);
        try testing.expectEqualStrings("rdna4/default", set.recipes[sel.chain[0]].name);
    }

    // NVIDIA RTX 5090 (sm_120, 32 GiB discrete) selects `cuda/default` -> `cuda/sm120-rtx5090`.
    var rtx5090 = try qd.testProfile(testing.allocator, .{
        .device_id = "nvidia-rtx-5090",
        .vendor = qd.Vendor.nvidia,
        .os = qd.Os.linux,
        .arch = qd.Arch.x86_64,
        .gpu_family = "sm_120",
        .vram_gb = 32,
        .total_memory_bytes = @as(u64, 32) * 1024 * 1024 * 1024,
        .unified_memory = false,
        .endpoints = &[_][]const u8{"cuda"},
        .features = &[_][]const u8{ "fp4", "fp8", "bf16", "fp16", "int8", "tma", "tensor_cores", "flash_attn" },
    }, .host);
    defer rtx5090.deinit(testing.allocator);

    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &rtx5090, "cuda", null, null, &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 2), sel.chain.len);
        try testing.expectEqualStrings("cuda/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("cuda/sm120-rtx5090", set.recipes[sel.chain[1]].name);
    }
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &rtx5090, "cuda", null, "hint8", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 3), sel.chain.len);
        try testing.expectEqualStrings("cuda/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("cuda/default@hint8", set.recipes[sel.chain[1]].name);
        try testing.expectEqualStrings("cuda/sm120-rtx5090@hint8", set.recipes[sel.chain[2]].name);
    }
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &rtx5090, "cuda", null, "nvfp4", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 3), sel.chain.len);
        try testing.expectEqualStrings("cuda/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("cuda/default@nvfp4", set.recipes[sel.chain[1]].name);
        try testing.expectEqualStrings("cuda/sm120-rtx5090@nvfp4", set.recipes[sel.chain[2]].name);
    }

    // NVIDIA RTX PRO 6000 Blackwell (sm_120, 96 GiB discrete) selects `cuda/default` -> `cuda/sm120-rtx-pro-6000`.
    var rtx6000 = try qd.testProfile(testing.allocator, .{
        .device_id = "nvidia-rtx-pro-6000",
        .vendor = qd.Vendor.nvidia,
        .os = qd.Os.linux,
        .arch = qd.Arch.x86_64,
        .gpu_family = "sm_120",
        .vram_gb = 96,
        .total_memory_bytes = @as(u64, 96) * 1024 * 1024 * 1024,
        .unified_memory = false,
        .endpoints = &[_][]const u8{"cuda"},
        .features = &[_][]const u8{ "fp4", "fp8", "bf16", "fp16", "int8", "tma", "tensor_cores", "flash_attn" },
    }, .host);
    defer rtx6000.deinit(testing.allocator);

    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &rtx6000, "cuda", null, null, &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 2), sel.chain.len);
        try testing.expectEqualStrings("cuda/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("cuda/sm120-rtx-pro-6000", set.recipes[sel.chain[1]].name);
    }
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &rtx6000, "cuda", null, "hint8", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 3), sel.chain.len);
        try testing.expectEqualStrings("cuda/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("cuda/default@hint8", set.recipes[sel.chain[1]].name);
        try testing.expectEqualStrings("cuda/sm120-rtx-pro-6000@hint8", set.recipes[sel.chain[2]].name);
    }
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &rtx6000, "cuda", null, "nvfp4", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 3), sel.chain.len);
        try testing.expectEqualStrings("cuda/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("cuda/default@nvfp4", set.recipes[sel.chain[1]].name);
        try testing.expectEqualStrings("cuda/sm120-rtx-pro-6000@nvfp4", set.recipes[sel.chain[2]].name);
    }

    // NVIDIA GB10 DGX Spark (sm_121, 128 GiB unified) selects `cuda/default` -> `cuda/sm121-gb10`.
    var gb10_spark = try qd.testProfile(testing.allocator, .{
        .device_id = "nvidia-gb10",
        .vendor = qd.Vendor.nvidia,
        .os = qd.Os.linux,
        .arch = qd.Arch.arm64,
        .gpu_family = "sm_121",
        .vram_gb = 128,
        .total_memory_bytes = @as(u64, 128) * 1024 * 1024 * 1024,
        .unified_memory = true,
        .endpoints = &[_][]const u8{"cuda"},
        .features = &[_][]const u8{ "fp4", "fp8", "bf16", "fp16", "int8", "tma", "tensor_cores", "flash_attn" },
    }, .host);
    defer gb10_spark.deinit(testing.allocator);

    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &gb10_spark, "cuda", null, null, &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 2), sel.chain.len);
        try testing.expectEqualStrings("cuda/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("cuda/sm121-gb10", set.recipes[sel.chain[1]].name);
    }
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &gb10_spark, "cuda", null, "hint8", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 3), sel.chain.len);
        try testing.expectEqualStrings("cuda/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("cuda/default@hint8", set.recipes[sel.chain[1]].name);
        try testing.expectEqualStrings("cuda/sm121-gb10@hint8", set.recipes[sel.chain[2]].name);
    }
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &gb10_spark, "cuda", null, "nvfp4", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 3), sel.chain.len);
        try testing.expectEqualStrings("cuda/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("cuda/default@nvfp4", set.recipes[sel.chain[1]].name);
        try testing.expectEqualStrings("cuda/sm121-gb10@nvfp4", set.recipes[sel.chain[2]].name);
    }
}

test "recipe_contract: exported qs_engine_options_schema_v1 validates every recipe serve.engine_options" {
    const os = qwen4.route.options_schema;
    const alloc = testing.allocator;

    const needed = qwen4.engine_entry.qs_engine_options_schema_v1(null, 0);
    try testing.expect(needed > 0 and needed <= os.MAX_OPTIONS_SCHEMA_BYTES);
    const schema_json = try alloc.alloc(u8, needed);
    defer alloc.free(schema_json);
    try testing.expectEqual(needed, qwen4.engine_entry.qs_engine_options_schema_v1(schema_json.ptr, schema_json.len));

    var diag: os.OptionsDiagnostic = .{};
    var schema = try os.parseOptionsSchemaJson(alloc, schema_json, &diag);
    defer schema.deinit();
    try testing.expect(!schema.newer_format);

    for (RECIPE_SPECS) |spec| {
        if (spec.expected_route) |r| {
            const j = try std.fmt.allocPrint(alloc, "{{\"route\":\"{s}\"}}", .{r});
            defer alloc.free(j);
            try os.validateOptionsJson(alloc, &schema, j, &diag);
        }
        if (spec.expected_prefill_chunk) |c| {
            const j = try std.fmt.allocPrint(alloc, "{{\"prefill_chunk\":{d}}}", .{c});
            defer alloc.free(j);
            try os.validateOptionsJson(alloc, &schema, j, &diag);
        }
        if (spec.expected_draft_model) |dm| {
            const j = try std.fmt.allocPrint(alloc, "{{\"draft_model\":\"{s}\"}}", .{dm});
            defer alloc.free(j);
            try os.validateOptionsJson(alloc, &schema, j, &diag);
        }
    }
    for (RDNA_RECIPE_SPECS) |spec| {
        if (spec.expected_route) |r| {
            const j = try std.fmt.allocPrint(alloc, "{{\"route\":\"{s}\"}}", .{r});
            defer alloc.free(j);
            try os.validateOptionsJson(alloc, &schema, j, &diag);
        }
        if (spec.expected_prefill_chunk) |c| {
            const j = try std.fmt.allocPrint(alloc, "{{\"prefill_chunk\":{d}}}", .{c});
            defer alloc.free(j);
            try os.validateOptionsJson(alloc, &schema, j, &diag);
        }
    }
    for (CUDA_RECIPE_SPECS) |spec| {
        if (spec.expected_route) |r| {
            const j = try std.fmt.allocPrint(alloc, "{{\"route\":\"{s}\"}}", .{r});
            defer alloc.free(j);
            try os.validateOptionsJson(alloc, &schema, j, &diag);
        }
        if (spec.expected_prefill_chunk) |c| {
            const j = try std.fmt.allocPrint(alloc, "{{\"prefill_chunk\":{d}}}", .{c});
            defer alloc.free(j);
            try os.validateOptionsJson(alloc, &schema, j, &diag);
        }
    }

    // Validate orthogonal self-registered precision flags (#208) against exported schema.
    try os.validateOptionsJson(alloc, &schema, "{\"prefill_precision\":\"auto\",\"kv_cache\":\"auto\",\"decode_precision\":\"auto\"}", &diag);
    try os.validateOptionsJson(alloc, &schema, "{\"prefill_precision\":\"int8\",\"kv_cache\":\"bf16\",\"decode_precision\":\"int8\"}", &diag);
    try os.validateOptionsJson(alloc, &schema, "{\"prefill_precision\":\"bf16\",\"kv_cache\":\"bf16\",\"decode_precision\":\"bf16\"}", &diag);
    // `kv_cache=q8_5` is removed from valid schema choices until Q8.5 KV kernels exist (fails closed).
    try testing.expectError(
        error.InvalidOptions,
        os.validateOptionsJson(alloc, &schema, "{\"prefill_precision\":\"bf16\",\"kv_cache\":\"q8_5\",\"decode_precision\":\"bf16\"}", &diag),
    );
}

test "recipe_contract: #482 optional Metal weight packs, recipe serve.weight lists, and README pins stay aligned" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    const NGRAM_HINT4_BYTES: u64 = 12_160_333_974;
    const DFLASH2_BYTES: u64 = 790_343_913;
    const SHARED_P4_COMPANION_BYTES: u64 = NGRAM_HINT4_BYTES + DFLASH2_BYTES;

    const WEIGHT_SPECS = [_]struct {
        name: []const u8,
        repo: []const u8,
        rev: []const u8,
        pack_bytes: u64,
        has_shared_companions: bool,
    }{
        .{ .name = "Qwen4-35B-A3B-HINT8", .repo = "OpensourceWTF/Qwen4-35B-A3B-HINT8", .rev = "33e1953eea1c03cbdd2507a8c7a9e7dcf354733e", .pack_bytes = 37_899_242_700, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-HINT8-E6-P4", .repo = "OpensourceWTF/Qwen4-35B-A3B-HINT8-E6-P4", .rev = "af1a230adad268b7dd09280396f1784ea4eeaa2a", .pack_bytes = 31_859_444_053, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-HINT8-E5-P4", .repo = "OpensourceWTF/Qwen4-35B-A3B-HINT8-E5-P4", .rev = "1a55f0241ae08e93a86e020f49bf0232deb8a4b5", .pack_bytes = 27_832_794_552, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-HINT8-E4-P4", .repo = "OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4", .rev = "951b82ce2a7571938b63b17fbb8461137d8c3778", .pack_bytes = 23_806_188_982, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-HINT6-E4-P4", .repo = "OpensourceWTF/Qwen4-35B-A3B-HINT6-E4-P4", .rev = "85c114213158f2c414cfbef60491a881179f28f3", .pack_bytes = 23_377_710_236, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-HINT5-E3-P4", .repo = "OpensourceWTF/Qwen4-35B-A3B-HINT5-E3-P4", .rev = "0808bea032702fa289858c996fa128a702f09834", .pack_bytes = 19_065_112_655, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-HINT4-E2-P4", .repo = "OpensourceWTF/Qwen4-35B-A3B-HINT4-E2-P4", .rev = "1cdc99e8daf9b0177284c9a9e5583adc8ac050b2", .pack_bytes = 15_255_872_690, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-oQ4e-mtp", .repo = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", .rev = "b2ba2a33a33b9885ec2795ad418bcf54735499d1", .pack_bytes = 35_220_943_064, .has_shared_companions = false },
    };

    const qpk_yaml = try cwd.readFileAlloc(io, "quickpack.yaml", testing.allocator, .limited(256 * 1024));
    defer testing.allocator.free(qpk_yaml);
    const readme = @embedFile("README.md");
    const apple10 = try cwd.readFileAlloc(io, "recipes/metal/apple10.yaml", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(apple10);
    const apple10_oq4e = try cwd.readFileAlloc(io, "recipes/metal/apple10@oq4e.yaml", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(apple10_oq4e);

    for (WEIGHT_SPECS) |spec| {
        const expected_size: u64 = spec.pack_bytes + if (spec.has_shared_companions) SHARED_P4_COMPANION_BYTES else 0;
        const expected_endpoints: []const u8 = if (std.mem.endsWith(u8, spec.name, "-P4")) "[metal, cuda]" else "[metal]";
        const header = try std.fmt.allocPrint(
            testing.allocator,
            "  {s}:\n    source: hf://{s}@{s}\n    optional: true\n    size: {d}\n    endpoints: {s}\n    files:\n",
            .{ spec.name, spec.repo, spec.rev, expected_size, expected_endpoints },
        );
        defer testing.allocator.free(header);
        const start = std.mem.indexOf(u8, qpk_yaml, header) orelse return error.MissingOptionalWeightDecl;
        const tail = qpk_yaml[start + header.len ..];
        const next_entry = std.mem.indexOf(u8, tail, "\n  Qwen4-") orelse tail.len;
        const block = tail[0..next_entry];
        if (spec.has_shared_companions) {
            try testing.expect(std.mem.indexOf(u8, block, "      quickpack.yaml: \"") != null);
        }
        try testing.expect(std.mem.indexOf(u8, readme, spec.rev) != null);
    }

    // Retired pre-quickpack.yaml HF revisions must not linger in README.md or quickpack.yaml.
    const retired_revs = [_][]const u8{
        "4132d660c075b73da88725980f35269bf9a6d6a1",
        "079217480b682c3eca2f890efc8b9d639494fba8",
        "3331e3f58cceb328142d3118116b4259376ecc60",
        "afca1cd1b0638bc652f1fed06256f9a12c2b0061",
        "bbc9e82c670b70e37d3c521369e1ef21ea2dcebb",
        "2da0eee26887e1beee001b9bd0890d2572dd51a3",
        "d68926072ff1f4d31e46d73707b72d0e779e8249",
    };
    for (retired_revs) |old_rev| {
        try testing.expect(std.mem.indexOf(u8, qpk_yaml, old_rev) == null);
        try testing.expect(std.mem.indexOf(u8, readme, old_rev) == null);
    }

    // apple10.yaml offers the P4 ladder largest-recommended-first; apple10@oq4e.yaml pins oQ4e.
    const expected_apple10_weights =
        \\  weight:
        \\    - Qwen4-35B-A3B-HINT8-E4-P4
        \\    - Qwen4-35B-A3B-HINT6-E4-P4
        \\    - Qwen4-35B-A3B-HINT5-E3-P4
        \\    - Qwen4-35B-A3B-HINT4-E2-P4
    ;
    try testing.expect(std.mem.indexOf(u8, apple10, expected_apple10_weights) != null);
    try testing.expect(std.mem.indexOf(u8, apple10_oq4e, "  weight: Qwen4-35B-A3B-oQ4e-mtp\n") != null);

    // CUDA default recipe offers the P4 ladder (HINT8-E4-P4 first); RTX 5090 pins single HINT8-E4-P4
    // with exact memory_gb: 32; @nvfp4 keeps Qwen4-35B-A3B-NVFP4 by name.
    const cuda_default = try cwd.readFileAlloc(io, "recipes/cuda/default.yaml", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(cuda_default);
    const cuda_5090 = try cwd.readFileAlloc(io, "recipes/cuda/sm120-rtx5090.yaml", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(cuda_5090);
    const cuda_nvfp4 = try cwd.readFileAlloc(io, "recipes/cuda/default@nvfp4.yaml", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(cuda_nvfp4);
    const expected_cuda_weight_decl =
        \\  Qwen4-35B-A3B-NVFP4:
        \\    source: hf://jesdga/Qwen4-35B-A3B-Basalt@e986e975935d96b01f491dd9f9bf4ca9dce112d5
        \\    optional: true
        \\    size: 34384278057
        \\    endpoints: [cuda]
        \\    files:
        \\      LICENSE: "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a"
        \\      Qwen4-35B-A3B-NVFP4.basalt: "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0"
    ;
    try testing.expect(std.mem.indexOf(u8, qpk_yaml, expected_cuda_weight_decl) != null);
    try testing.expect(std.mem.indexOf(u8, cuda_default, expected_apple10_weights) != null);
    try testing.expect(std.mem.indexOf(u8, cuda_5090, "  memory_gb: 32\n") != null);
    try testing.expect(std.mem.indexOf(u8, cuda_5090, "  weight: Qwen4-35B-A3B-HINT8-E4-P4\n") != null);
    try testing.expect(std.mem.indexOf(u8, cuda_nvfp4, "  weight: Qwen4-35B-A3B-NVFP4\n") != null);

    // README leads with the 3-command flow (`qpk install -g qsrv`, `qpk install -g qwen4`, `qsrv qwen4`).
    try testing.expect(std.mem.indexOf(u8, readme, "qpk install -g qsrv\nqpk install -g qwen4\nqsrv qwen4\n") != null);
}
