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
    .{ .stem = "default", .path = "recipes/metal/default.yaml", .parent = null, .expected_route = "auto", .expected_prefill_chunk = 0, .expected_draft_model = null },
    .{ .stem = "apple10", .path = "recipes/metal/apple10.yaml", .parent = "default", .expected_route = null, .expected_prefill_chunk = null, .expected_draft_model = "Qwen4-35B-A3B-Dflash2" },
    .{ .stem = "apple10-m5-ultra-512", .path = "recipes/metal/apple10-m5-ultra-512.yaml", .parent = "apple10", .expected_route = null, .expected_prefill_chunk = 18432, .expected_draft_model = null },
    .{ .stem = "apple10@hint8", .path = "recipes/metal/apple10@hint8.yaml", .parent = "apple10", .expected_route = "hint8", .expected_prefill_chunk = null, .expected_draft_model = "Qwen4-35B-A3B-Dflash2" },
    .{ .stem = "apple10@oq4e", .path = "recipes/metal/apple10@oq4e.yaml", .parent = "default", .expected_route = "oq4e", .expected_prefill_chunk = null, .expected_draft_model = null },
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
    .{ .stem = "gfx1151-strix-halo@hint8", .path = "recipes/rdna4/gfx1151-strix-halo@hint8.yaml", .parent = "gfx1151-strix-halo", .expected_route = "hint8", .expected_prefill_chunk = 0 },
    .{ .stem = "gfx1201-r9700", .path = "recipes/rdna4/gfx1201-r9700.yaml", .parent = "default", .expected_route = "auto", .expected_prefill_chunk = 0 },
    .{ .stem = "gfx1201-r9700@hint8", .path = "recipes/rdna4/gfx1201-r9700@hint8.yaml", .parent = "gfx1201-r9700", .expected_route = "hint8", .expected_prefill_chunk = 0 },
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
        // Every child of a Metal parent repeats apple/macos/arm64; every child of an RDNA parent repeats amd/linux/x86_64/wave32.
        const is_rdna = std.mem.indexOf(u8, bytes, "vendor: amd") != null;
        if (is_rdna) {
            if (std.mem.indexOf(u8, bytes, "os: linux") == null or
                std.mem.indexOf(u8, bytes, "arch: x86_64") == null or
                std.mem.indexOf(u8, bytes, "wave32") == null)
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
        // Flat route-variant parent rule (#208, quicksilver#2455):
        // - `apple10@hint8` extends `apple10` (shares Apple10's hint8 kernel choices).
        // - `apple10@oq4e` extends `default` directly so zero hint8-only options leak into oQ4e.
        // - `apple10-m5-ultra-512@<quant>` extends its matching `apple10@<quant>` directly
        //   (so all `@<quant>` recipes sit on one chain and satisfy `quickdevice` seal rule 3).
        if (std.mem.eql(u8, spec.stem, "apple10@hint8")) {
            try testing.expectEqualStrings("apple10", spec.parent.?);
        } else if (std.mem.eql(u8, spec.stem, "apple10@oq4e")) {
            try testing.expectEqualStrings("default", spec.parent.?);
        } else if (std.mem.startsWith(u8, spec.stem, "apple10-m5-ultra-512@")) {
            const suffix = spec.stem["apple10-m5-ultra-512@".len..];
            var par_buf: [64]u8 = undefined;
            const expected_par = std.fmt.bufPrint(&par_buf, "apple10@{s}", .{suffix}) catch unreachable;
            try testing.expectEqualStrings(expected_par, spec.parent.?);
        }
    }
}

/// Parses top-level scalar `key: value` entries directly under `serve:` (skipping comments,
/// `engine_options:`, `defaults:`, and `weight:`).
fn parseServeTopScalars(allocator: std.mem.Allocator, bytes: []const u8) ![]RecipeKv {
    var out: std.ArrayList(RecipeKv) = .empty;
    errdefer out.deinit(allocator);

    var in_serve = false;
    var serve_indent: usize = 0;
    var field_indent: ?usize = null;
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        const trimmed = std.mem.trim(u8, line, " \t");
        if (trimmed.len == 0 or trimmed[0] == '#') continue;
        const indent = line.len - std.mem.trimStart(u8, line, " ").len;
        if (!in_serve) {
            if (std.mem.eql(u8, trimmed, "serve:")) {
                in_serve = true;
                serve_indent = indent;
            }
            continue;
        }
        if (indent <= serve_indent) break;
        if (field_indent == null) field_indent = indent;
        if (indent != field_indent.?) continue;
        const colon = std.mem.indexOfScalar(u8, trimmed, ':') orelse continue;
        const key = std.mem.trim(u8, trimmed[0..colon], " \t");
        var val = std.mem.trim(u8, trimmed[colon + 1 ..], " \t");
        if (std.mem.indexOf(u8, val, " #")) |ci| {
            val = std.mem.trimEnd(u8, val[0..ci], " \t");
        }
        if (val.len == 0) continue; // nested block (`engine_options:`, `defaults:`, `weight:` list)
        try out.append(allocator, .{ .key = key, .val = val, .has_comment_above = false });
    }
    return out.toOwnedSlice(allocator);
}

test "recipe_contract: M5 Ultra 512 recipes agree dynamically on all shared machine overrides" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const base_bytes = try cwd.readFileAlloc(io, "recipes/metal/apple10-m5-ultra-512.yaml", a, .limited(64 * 1024));
    const hint8_bytes = try cwd.readFileAlloc(io, "recipes/metal/apple10-m5-ultra-512@hint8.yaml", a, .limited(64 * 1024));
    const oq4e_bytes = try cwd.readFileAlloc(io, "recipes/metal/apple10-m5-ultra-512@oq4e.yaml", a, .limited(64 * 1024));

    // All three M5 Ultra recipes agree on prefill_chunk (parsed via comment-skipping YAML helper).
    const base_eo = try parseEngineOptionsKv(a, base_bytes);
    const hint8_eo = try parseEngineOptionsKv(a, hint8_bytes);
    const oq4e_eo = try parseEngineOptionsKv(a, oq4e_bytes);

    var hint8_eo_map = std.StringHashMap([]const u8).init(a);
    for (hint8_eo) |kv| try hint8_eo_map.put(kv.key, kv.val);
    var oq4e_eo_map = std.StringHashMap([]const u8).init(a);
    for (oq4e_eo) |kv| try oq4e_eo_map.put(kv.key, kv.val);

    // Every engine_options key in plain apple10-m5-ultra-512.yaml (except `route`) must appear
    // with the exact same value in apple10-m5-ultra-512@hint8.yaml, so adding a 7th Ultra override
    // cannot silently be dropped from `--variant hint8`.
    try testing.expect(base_eo.len > 0);
    for (base_eo) |kv| {
        if (std.mem.eql(u8, kv.key, "route")) continue;
        const got = hint8_eo_map.get(kv.key) orelse {
            std.debug.print("apple10-m5-ultra-512@hint8.yaml is missing Ultra engine_options.{s}\n", .{kv.key});
            return error.MissingUltraMirrorOption;
        };
        try testing.expectEqualStrings(kv.val, got);
        if (std.mem.eql(u8, kv.key, "prefill_chunk")) {
            const oq_got = oq4e_eo_map.get("prefill_chunk") orelse return error.MissingExpectedPrefillChunk;
            try testing.expectEqualStrings(kv.val, oq_got);
        }
    }

    // Every non-zero top-level `serve:` scalar of plain apple10-m5-ultra-512.yaml (except `weight`)
    // must match BOTH apple10-m5-ultra-512@hint8.yaml and apple10-m5-ultra-512@oq4e.yaml
    // (`context: 0` is already inherited from `default`).
    const base_serve = try parseServeTopScalars(a, base_bytes);
    const hint8_serve = try parseServeTopScalars(a, hint8_bytes);
    const oq4e_serve = try parseServeTopScalars(a, oq4e_bytes);
    var hint8_serve_map = std.StringHashMap([]const u8).init(a);
    for (hint8_serve) |kv| try hint8_serve_map.put(kv.key, kv.val);
    var oq4e_serve_map = std.StringHashMap([]const u8).init(a);
    for (oq4e_serve) |kv| try oq4e_serve_map.put(kv.key, kv.val);

    for (base_serve) |kv| {
        if (std.mem.eql(u8, kv.key, "weight")) continue;
        if (std.mem.eql(u8, kv.key, "context") and std.mem.eql(u8, kv.val, "0")) continue;
        const got = hint8_serve_map.get(kv.key) orelse {
            std.debug.print("apple10-m5-ultra-512@hint8.yaml is missing Ultra serve.{s}\n", .{kv.key});
            return error.MissingUltraMirrorOption;
        };
        try testing.expectEqualStrings(kv.val, got);
        const oq_got = oq4e_serve_map.get(kv.key) orelse {
            std.debug.print("apple10-m5-ultra-512@oq4e.yaml is missing Ultra serve.{s}\n", .{kv.key});
            return error.MissingUltraMirrorOption;
        };
        try testing.expectEqualStrings(kv.val, oq_got);
    }
}

test "recipe_contract: all 3 AMD RDNA schema-2 recipes pass inheritance, feature, and route checks" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    for (RDNA_RECIPE_SPECS) |spec| {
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

    // Exact 12 recipes (7 Metal + 5 RDNA4) sealed with zero skipped entries and zero conflicts.
    try testing.expectEqual(@as(usize, 12), set.recipes.len);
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
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "max_concurrent: 32") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[1]].payload_raw, "draft_model: Qwen4-35B-A3B-Dflash2") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "draft_model:") == null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "group_rows: 128") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "group_draft_rows: 128") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "group_draft_requests: 32") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "group_q2_head: true") != null);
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
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "max_concurrent: 32") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "prefill_chunk: 18432") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "route: hint8") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "draft_model:") == null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "group_rows: 128") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "group_draft_rows: 128") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "group_draft_requests: 32") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[3]].payload_raw, "group_q2_head: true") != null);
    }

    // Variant `oq4e` on M5 Ultra 512 GiB selects `default -> apple10@oq4e -> apple10-m5-ultra-512@oq4e`
    // (`prefill_chunk: 18432` + `route: oq4e`, zero hint8-only options or draft_model inherited).
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &m5_ultra, "metal", null, "oq4e", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 3), sel.chain.len);
        try testing.expectEqualStrings("metal/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("metal/apple10@oq4e", set.recipes[sel.chain[1]].name);
        try testing.expectEqualStrings("metal/apple10-m5-ultra-512@oq4e", set.recipes[sel.chain[2]].name);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "max_concurrent: 32") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "prefill_chunk: 18432") != null);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "route: oq4e") != null);
        for (sel.chain) |idx| {
            try testing.expect(std.mem.indexOf(u8, set.recipes[idx].payload_raw, "draft_model:") == null);
            try testing.expect(std.mem.indexOf(u8, set.recipes[idx].payload_raw, "group_") == null);
        }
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
        try testing.expectEqual(@as(usize, 2), sel.chain.len);
        try testing.expectEqualStrings("metal/default", set.recipes[sel.chain[0]].name);
        try testing.expectEqualStrings("metal/apple10@oq4e", set.recipes[sel.chain[1]].name);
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
    // Variant `hint8` on Strix Halo selects `rdna4/default -> rdna4/gfx1151-strix-halo -> rdna4/gfx1151-strix-halo@hint8`.
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &strix_halo, "rdna4", null, "hint8", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 3), sel.chain.len);
        try testing.expectEqualStrings("rdna4/gfx1151-strix-halo@hint8", set.recipes[sel.chain[2]].name);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "route: hint8") != null);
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
    // Variant `hint8` on R9700 selects `rdna4/default -> rdna4/gfx1201-r9700 -> rdna4/gfx1201-r9700@hint8`.
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(testing.allocator, &set, &r9700, "rdna4", null, "hint8", &diag);
        defer sel.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 3), sel.chain.len);
        try testing.expectEqualStrings("rdna4/gfx1201-r9700@hint8", set.recipes[sel.chain[2]].name);
        try testing.expect(std.mem.indexOf(u8, set.recipes[sel.chain[2]].payload_raw, "route: hint8") != null);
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
    // 16 GiB RX 9070 also fails closed on `--variant hint8` (only 32 GiB R9700 and Strix Halo define `@hint8`).
    {
        var diag: qd.recipes.SelectDiagnostic = .{};
        try testing.expectError(
            error.VariantNotFound,
            qd.recipes.selectChain(testing.allocator, &set, &rx9070, "rdna4", null, "hint8", &diag),
        );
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

test "recipe_contract: #482 optional Metal and AMD RDNA weight packs and README pins stay aligned" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    const NGRAM_HINT4_BYTES: u64 = 12_160_333_974;
    const DFLASH2_BYTES: u64 = 790_343_913;
    const SHARED_P4_COMPANION_BYTES: u64 = NGRAM_HINT4_BYTES + DFLASH2_BYTES;

    const WEIGHT_SPECS = [_]struct {
        name: []const u8,
        source: []const u8,
        rev: []const u8,
        endpoints: []const u8,
        pack_bytes: u64,
        has_shared_companions: bool,
    }{
        .{ .name = "Qwen4-35B-A3B-HINT8", .source = "hf://OpensourceWTF/Qwen4-35B-A3B-HINT8@33e1953eea1c03cbdd2507a8c7a9e7dcf354733e", .rev = "33e1953eea1c03cbdd2507a8c7a9e7dcf354733e", .endpoints = "[metal]", .pack_bytes = 37_899_242_700, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-HINT8-E6-P4", .source = "hf://OpensourceWTF/Qwen4-35B-A3B-HINT8-E6-P4@af1a230adad268b7dd09280396f1784ea4eeaa2a", .rev = "af1a230adad268b7dd09280396f1784ea4eeaa2a", .endpoints = "[metal, rdna4]", .pack_bytes = 31_859_444_053, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-HINT8-E5-P4", .source = "hf://OpensourceWTF/Qwen4-35B-A3B-HINT8-E5-P4@1a55f0241ae08e93a86e020f49bf0232deb8a4b5", .rev = "1a55f0241ae08e93a86e020f49bf0232deb8a4b5", .endpoints = "[metal, rdna4]", .pack_bytes = 27_832_794_552, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-HINT8-E4-P4", .source = "hf://OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4@951b82ce2a7571938b63b17fbb8461137d8c3778", .rev = "951b82ce2a7571938b63b17fbb8461137d8c3778", .endpoints = "[metal, rdna4]", .pack_bytes = 23_806_188_982, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-HINT6-E4-P4", .source = "hf://OpensourceWTF/Qwen4-35B-A3B-HINT6-E4-P4@85c114213158f2c414cfbef60491a881179f28f3", .rev = "85c114213158f2c414cfbef60491a881179f28f3", .endpoints = "[metal, rdna4]", .pack_bytes = 23_377_710_236, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-HINT5-E3-P4", .source = "hf://OpensourceWTF/Qwen4-35B-A3B-HINT5-E3-P4@0808bea032702fa289858c996fa128a702f09834", .rev = "0808bea032702fa289858c996fa128a702f09834", .endpoints = "[metal, rdna4]", .pack_bytes = 19_065_112_655, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-HINT4-E2-P4", .source = "hf://OpensourceWTF/Qwen4-35B-A3B-HINT4-E2-P4@1cdc99e8daf9b0177284c9a9e5583adc8ac050b2", .rev = "1cdc99e8daf9b0177284c9a9e5583adc8ac050b2", .endpoints = "[metal, rdna4]", .pack_bytes = 15_255_872_690, .has_shared_companions = true },
        .{ .name = "Qwen4-35B-A3B-oQ4e-mtp", .source = "hf://mlx-community/Qwen4-35B-A3B-oQ4e-mtp@b2ba2a33a33b9885ec2795ad418bcf54735499d1", .rev = "b2ba2a33a33b9885ec2795ad418bcf54735499d1", .endpoints = "[metal]", .pack_bytes = 35_220_943_064, .has_shared_companions = false },
        .{ .name = "Qwen4-35B-A3B-UD-Q4_K_M", .source = "hf://unsloth/Qwen4-35B-A3B-GGUF//UD-Q4_K_M@e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda", .rev = "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda", .endpoints = "[rdna4]", .pack_bytes = 35_197_923_089, .has_shared_companions = false },
    };

    const qpk_yaml = try cwd.readFileAlloc(io, "quickpack.yaml", testing.allocator, .limited(256 * 1024));
    defer testing.allocator.free(qpk_yaml);
    const readme = @embedFile("README.md");

    for (WEIGHT_SPECS) |spec| {
        const expected_size: u64 = spec.pack_bytes + if (spec.has_shared_companions) SHARED_P4_COMPANION_BYTES else 0;
        const header = try std.fmt.allocPrint(
            testing.allocator,
            "  {s}:\n    source: {s}\n    optional: true\n    size: {d}\n    endpoints: {s}\n    files:\n",
            .{ spec.name, spec.source, expected_size, spec.endpoints },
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

    // Verify UD-Q4_K_M GGUF shards + pinned tokenizer/chat_template files in quickpack.yaml.
    try testing.expect(std.mem.indexOf(u8, qpk_yaml, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf: \"d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433\"") != null);
    try testing.expect(std.mem.indexOf(u8, qpk_yaml, "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf: \"419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4\"") != null);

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

    // README leads with the 3-command flow (`qpk install -g qsrv`, `qpk install -g qwen4`, `qsrv qwen4`).
    try testing.expect(std.mem.indexOf(u8, readme, "qpk install -g qsrv\nqpk install -g qwen4\nqsrv qwen4\n") != null);
}

/// The packs that `qsrv qwen4` offers, in order: HINT8-E4-P4, or the next smaller one if it does not fit.
const DEFAULT_PACKS = [_][]const u8{
    "Qwen4-35B-A3B-HINT8-E4-P4",
    "Qwen4-35B-A3B-HINT6-E4-P4",
    "Qwen4-35B-A3B-HINT5-E3-P4",
    "Qwen4-35B-A3B-HINT4-E2-P4",
};

/// The names in `serve.weight`, one or a list. None if the recipe has no `weight`.
fn recipeWeights(a: std.mem.Allocator, bytes: []const u8) ![]const []const u8 {
    const key = "\n  weight:";
    const at = std.mem.indexOf(u8, bytes, key) orelse return &.{};
    var names: std.ArrayList([]const u8) = .empty;
    var lines = std.mem.splitScalar(u8, bytes[at + key.len ..], '\n');
    const one = std.mem.trim(u8, lines.first(), " ");
    if (one.len > 0) {
        try names.append(a, one);
    } else while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "    - ")) break;
        try names.append(a, line["    - ".len..]);
    }
    return names.items;
}

/// The packs of a recipe: its own, or those of the next recipe that it extends.
fn effectiveWeights(a: std.mem.Allocator, specs: anytype, stem: []const u8) ![]const []const u8 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var next: ?[]const u8 = stem;
    while (next) |name| {
        const spec = for (specs) |s| {
            if (std.mem.eql(u8, s.stem, name)) break s;
        } else return error.UnknownParent;
        const own = try recipeWeights(a, try std.Io.Dir.cwd().readFileAlloc(io, spec.path, a, .limited(64 * 1024)));
        if (own.len > 0) return own;
        next = spec.parent;
    }
    return &.{};
}

fn expectWeights(want: []const []const u8, got: []const []const u8) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try testing.expectEqualStrings(w, g);
}

test "recipe_contract: every recipe offers HINT8-E4-P4 first, and after it only smaller HINT packs" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    for (RECIPE_SPECS) |spec| {
        errdefer std.debug.print("recipe metal/{s}\n", .{spec.stem});
        const want: []const []const u8 = if (std.mem.eql(u8, spec.stem, "default"))
            &.{} // A Mac without the matrix units of an M5: no pack runs there.
        else if (std.mem.endsWith(u8, spec.stem, "@oq4e"))
            &.{"Qwen4-35B-A3B-oQ4e-mtp"}
        else
            &DEFAULT_PACKS;
        try expectWeights(want, try effectiveWeights(a, &RECIPE_SPECS, spec.stem));
    }
    for (RDNA_RECIPE_SPECS) |spec| {
        errdefer std.debug.print("recipe rdna4/{s}\n", .{spec.stem});
        const want: []const []const u8 = if (std.mem.eql(u8, spec.stem, "default"))
            &.{} // An AMD GPU that nobody has tested.
        else if (std.mem.eql(u8, spec.stem, "gfx1151-strix-halo"))
            &DEFAULT_PACKS
        else
            DEFAULT_PACKS[0..1]; // On the R9700, qsrv would skip HINT8-E4-P4 in a list; the recipe says why.
        try expectWeights(want, try effectiveWeights(a, &RDNA_RECIPE_SPECS, spec.stem));
    }
}

/// Single-owner non-kernel allowlist comes directly from `qwen4.route.NON_KERNEL_OPTIONS`.
const NON_KERNEL_OPTIONS = qwen4.route.NON_KERNEL_OPTIONS;

fn isNonKernelOption(name: []const u8) bool {
    return qwen4.route.isNonKernelOption(name);
}

const RecipeKv = struct {
    key: []const u8,
    val: []const u8,
    has_comment_above: bool,
};

/// Parses top-level `key: value` entries inside `serve.engine_options:` from a schema-2 recipe file
/// (or `payload_raw` of a loaded `quickdevice` recipe). Tracks whether each key is preceded by a
/// plain-words comment line (`# ...`).
fn parseEngineOptionsKv(allocator: std.mem.Allocator, bytes: []const u8) ![]RecipeKv {
    var out: std.ArrayList(RecipeKv) = .empty;
    errdefer out.deinit(allocator);

    var in_eo = false;
    var eo_indent: usize = 0;
    var prev_was_comment = false;
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        const trimmed = std.mem.trim(u8, line, " \t");
        if (trimmed.len == 0) {
            prev_was_comment = false;
            continue;
        }
        const indent = line.len - std.mem.trimStart(u8, line, " ").len;
        if (!in_eo) {
            if (std.mem.eql(u8, trimmed, "engine_options:")) {
                in_eo = true;
                eo_indent = indent;
                prev_was_comment = false;
            }
            continue;
        }
        if (trimmed[0] == '#') {
            if (indent > eo_indent) prev_was_comment = true;
            continue;
        }
        if (indent <= eo_indent) {
            break;
        }
        const colon = std.mem.indexOfScalar(u8, trimmed, ':') orelse continue;
        const key = std.mem.trim(u8, trimmed[0..colon], " \t");
        var val = std.mem.trim(u8, trimmed[colon + 1 ..], " \t");
        if (std.mem.indexOf(u8, val, " #")) |ci| {
            val = std.mem.trimEnd(u8, val[0..ci], " \t");
        }
        try out.append(allocator, .{
            .key = key,
            .val = val,
            .has_comment_above = prev_was_comment,
        });
        prev_was_comment = false;
    }
    return out.toOwnedSlice(allocator);
}

/// Converts a single YAML scalar from `serve.engine_options` to a JSON literal string for
/// validation through `qwen4.route.parseOptionsJson`.
fn yamlScalarToJson(allocator: std.mem.Allocator, val: []const u8) ![]u8 {
    if (val.len >= 2 and val[0] == '"' and val[val.len - 1] == '"') {
        return allocator.dupe(u8, val);
    }
    if (std.mem.eql(u8, val, "true") or std.mem.eql(u8, val, "false")) {
        return allocator.dupe(u8, val);
    }
    if (std.fmt.parseInt(i64, val, 10)) |_| {
        return allocator.dupe(u8, val);
    } else |_| {}
    return std.fmt.allocPrint(allocator, "\"{s}\"", .{val});
}

/// Returns the route names whose kernel-choice options must appear in the resolved inheritance
/// chain of a shipped recipe.
fn requiredRoutesForRecipe(full_name: []const u8) ![]const []const u8 {
    if (std.mem.eql(u8, full_name, "metal/default")) return &.{"oq4e"}; // base Metal (non-Apple10): precision + route + prefill_chunk
    if (std.mem.eql(u8, full_name, "metal/apple10") or
        std.mem.eql(u8, full_name, "metal/apple10-m5-ultra-512"))
    {
        return &.{ "hint8", "oq4e" };
    }
    if (std.mem.eql(u8, full_name, "metal/apple10@hint8") or
        std.mem.eql(u8, full_name, "metal/apple10-m5-ultra-512@hint8"))
    {
        return &.{"hint8"};
    }
    if (std.mem.eql(u8, full_name, "metal/apple10@oq4e") or
        std.mem.eql(u8, full_name, "metal/apple10-m5-ultra-512@oq4e"))
    {
        return &.{"oq4e"};
    }
    if (std.mem.eql(u8, full_name, "rdna4/default") or
        std.mem.eql(u8, full_name, "rdna4/gfx1151-strix-halo") or
        std.mem.eql(u8, full_name, "rdna4/gfx1201-r9700"))
    {
        return &.{"rdna_gguf"};
    }
    if (std.mem.eql(u8, full_name, "rdna4/gfx1151-strix-halo@hint8") or
        std.mem.eql(u8, full_name, "rdna4/gfx1201-r9700@hint8"))
    {
        return &.{"rdna_hint"};
    }
    return error.UnknownRecipeName;
}

/// Asserts that every option declared in a route-pinned chain applies to that pinned route
/// (`ENGINE_OPTIONS.applies_to`), preventing off-route leakage such as `hint8` keys in `@oq4e`.
fn assertNoOffRouteOptionsInPinnedChain(
    allocator: std.mem.Allocator,
    recipe_name: []const u8,
    chain_payloads: []const []const u8,
    option_specs: []const qwen4.route.options_schema.OptionSpec,
    pinned_route: []const u8,
) !void {
    for (chain_payloads) |payload| {
        const kvs = try parseEngineOptionsKv(allocator, payload);
        defer allocator.free(kvs);
        for (kvs) |kv| {
            const spec = for (option_specs) |opt| {
                if (std.mem.eql(u8, opt.name, kv.key)) break opt;
            } else {
                std.debug.print("recipe {s}: unknown option '{s}'\n", .{ recipe_name, kv.key });
                return error.UnknownEngineOption;
            };
            if (!optionAppliesToRoutes(spec, &.{pinned_route})) {
                std.debug.print("recipe {s}: off-route option '{s}' in route-pinned chain for '{s}'\n", .{ recipe_name, kv.key, pinned_route });
                return error.OffRouteOptionInPinnedChain;
            }
        }
    }
}

fn optionAppliesToRoutes(opt: qwen4.route.options_schema.OptionSpec, routes: []const []const u8) bool {
    if (opt.applies_to.len == 0) return true;
    for (routes) |r| {
        for (opt.applies_to) |a| {
            if (std.mem.eql(u8, r, a)) return true;
        }
    }
    return false;
}

fn assertKernelOptionsCovered(
    allocator: std.mem.Allocator,
    recipe_name: []const u8,
    chain_payloads: []const []const u8,
    option_specs: []const qwen4.route.options_schema.OptionSpec,
    routes: []const []const u8,
) !void {
    var resolved: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer resolved.deinit(allocator);

    for (chain_payloads) |payload| {
        const kvs = try parseEngineOptionsKv(allocator, payload);
        defer allocator.free(kvs);
        for (kvs) |kv| {
            if (!kv.has_comment_above) {
                std.debug.print("recipe {s}: engine_options.{s} is missing a plain-words comment above it\n", .{ recipe_name, kv.key });
                return error.MissingOptionComment;
            }
            try resolved.put(allocator, kv.key, kv.val);
        }
    }

    for (option_specs) |opt| {
        if (isNonKernelOption(opt.name)) continue;
        if (!optionAppliesToRoutes(opt, routes)) continue;
        if (!resolved.contains(opt.name)) {
            std.debug.print("recipe {s}: missing kernel-choice option '{s}' in resolved inheritance chain\n", .{ recipe_name, opt.name });
            return error.MissingKernelChoiceInRecipe;
        }
    }
}

fn findRecipeIndexByName(set: *const qd.recipes.RecipeSet, full_name: []const u8) ?usize {
    for (set.recipes, 0..) |r, idx| {
        if (std.mem.eql(u8, r.name, full_name)) return idx;
    }
    return null;
}

fn buildMergedOptionsJson(
    allocator: std.mem.Allocator,
    chain_payloads: []const []const u8,
) ![]u8 {
    var merged: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer merged.deinit(allocator);
    for (chain_payloads) |payload| {
        const kvs = try parseEngineOptionsKv(allocator, payload);
        defer allocator.free(kvs);
        for (kvs) |kv| {
            try merged.put(allocator, kv.key, kv.val);
        }
    }
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try buf.append(allocator, '{');
    var first = true;
    var it = merged.iterator();
    while (it.next()) |e| {
        if (!first) try buf.append(allocator, ',');
        first = false;
        const jval = try yamlScalarToJson(allocator, e.value_ptr.*);
        defer allocator.free(jval);
        try buf.appendSlice(allocator, "\"");
        try buf.appendSlice(allocator, e.key_ptr.*);
        try buf.appendSlice(allocator, "\":");
        try buf.appendSlice(allocator, jval);
    }
    try buf.append(allocator, '}');
    return buf.toOwnedSlice(allocator);
}

test "recipe_contract: every kernel-choice option of ENGINE_OPTIONS stands in the resolved chain of every shipped recipe of its route" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    // 1. Every NON_KERNEL_OPTIONS entry must actually exist in ENGINE_OPTIONS (no stale names).
    for (NON_KERNEL_OPTIONS) |non_k| {
        var found = false;
        for (qwen4.route.ENGINE_OPTIONS) |opt| {
            if (std.mem.eql(u8, opt.name, non_k)) {
                found = true;
                break;
            }
        }
        try testing.expect(found);
    }

    // 2. Load and seal all 12 shipped recipes with quickdevice.
    var conflict: qd.devmatch.SealConflict = undefined;
    var set = try qd.recipes.loadRecipes(a, io, &.{"recipes"}, "serve", &conflict);
    defer set.deinit(a);
    try testing.expectEqual(@as(usize, 12), set.recipes.len);

    // 3. Walk every shipped recipe's full inheritance chain (root -> ... -> recipe).
    for (set.recipes) |*rec| {
        var rev_chain: std.ArrayList([]const u8) = .empty;
        var cur: ?*const qd.recipes.LoadedRecipe = rec;
        while (cur) |r| {
            try rev_chain.append(a, r.payload_raw);
            if (r.extends) |parent_name| {
                const pidx = findRecipeIndexByName(&set, parent_name) orelse return error.UnknownParent;
                cur = &set.recipes[pidx];
            } else {
                cur = null;
            }
        }
        // Reverse into root -> child order.
        std.mem.reverse([]const u8, rev_chain.items);

        // Every kernel-choice option applicable to this recipe's route(s) is present and commented.
        const req_routes = try requiredRoutesForRecipe(rec.name);
        try assertKernelOptionsCovered(a, rec.name, rev_chain.items, &qwen4.route.ENGINE_OPTIONS, req_routes);

        // Every route-pinned variant (both Metal and AMD RDNA4) must carry zero off-route options
        // (placement rule, quicksilver#2455).
        if (rec.variant != null and req_routes.len == 1) {
            try assertNoOffRouteOptionsInPinnedChain(a, rec.name, rev_chain.items, &qwen4.route.ENGINE_OPTIONS, req_routes[0]);
        }

        // The merged serve.engine_options JSON parses cleanly through qwen4.route.parseOptionsJson.
        const merged_json = try buildMergedOptionsJson(a, rev_chain.items);
        var opts = try qwen4.route.parseOptionsJson(a, merged_json);
        defer opts.deinit(a);

        // Option B check: every shipped recipe produces ZERO missing-key warnings on every route it serves.
        var warn_buf: [2048]u8 = undefined;
        for (req_routes) |rr_name| {
            const active_r = std.meta.stringToEnum(qwen4.route.ActiveRoute, rr_name).?;
            try testing.expectEqualStrings("", qwen4.route.formatMissingKernelChoicesWarning(opts.route, opts.present, active_r, &warn_buf));
            if (opts.route != .auto) {
                var off_buf: [256]u8 = @splat(0);
                try qwen4.route.checkPinnedOffRoute(opts.route, opts.present, active_r, &off_buf, null);
            }
        }

        // Every route-specific precision and group option combination resolves without refusal.
        var diag_buf: [256]u8 = undefined;
        var why: []const u8 = "";
        if (std.mem.eql(u8, rec.name, "metal/apple10") or
            std.mem.eql(u8, rec.name, "metal/apple10-m5-ultra-512") or
            std.mem.eql(u8, rec.name, "metal/apple10@hint8") or
            std.mem.eql(u8, rec.name, "metal/apple10-m5-ultra-512@hint8"))
        {
            var hint_cfg: qwen4.config.Config = .{};
            hint_cfg.hint8.expert_format = .hint4v2_s16d16;
            _ = try qwen4.routes.decoder_profile.DecoderProfile.resolveAndValidatePrecision(.hint8, hint_cfg, opts, &diag_buf);
            const grp = try qwen4.step_kernels.resolveGroupOptions(.hint8, opts.group, &why);
            if (std.mem.eql(u8, rec.name, "metal/apple10") or std.mem.eql(u8, rec.name, "metal/apple10@hint8")) {
                // Base Apple10 values match today's exact engine defaults (zero launch changes).
                try testing.expectEqual(qwen4.route.DEFAULT_PREFILL_ROUTER, opts.effectivePrefillRouter());
                try testing.expectEqual(qwen4.step_kernels.BatchGroupPolicy.DEFAULT_HINT8_GROUP_ROWS, grp.rows);
                try testing.expectEqual(qwen4.step_kernels.BatchGroupPolicy.DRAFT_GROUP_MAX_ROWS, grp.draft_rows);
                try testing.expectEqual(qwen4.step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_REQUESTS, grp.draft_requests);
                try testing.expectEqual(qwen4.step_kernels.GroupDense.DEFAULT_SERVED, grp.dense);
                try testing.expectEqual(qwen4.step_kernels.GroupHcPolicy.DEFAULT_SERVED, grp.hc);
                try testing.expectEqual(qwen4.step_kernels.GroupExperts.DEFAULT_SERVED, grp.experts);
                try testing.expectEqual(qwen4.step_kernels.Q2LmHeadPolicy.GROUP_Q2_HEAD_SERVED, grp.q2_head);
                try testing.expectEqual(qwen4.step_kernels.GroupGdnQuantPolicy.DEFAULT_SERVED, grp.gdn_quant);
            }
        }
        if (std.mem.eql(u8, rec.name, "metal/default") or
            std.mem.eql(u8, rec.name, "metal/apple10") or
            std.mem.eql(u8, rec.name, "metal/apple10-m5-ultra-512") or
            std.mem.eql(u8, rec.name, "metal/apple10@oq4e") or
            std.mem.eql(u8, rec.name, "metal/apple10-m5-ultra-512@oq4e"))
        {
            var oq_cfg: qwen4.config.Config = .{};
            oq_cfg.pack_format = .oq4e;
            _ = try qwen4.routes.decoder_profile.DecoderProfile.resolveAndValidatePrecision(.oq4e, oq_cfg, opts, &diag_buf);
            _ = try qwen4.step_kernels.resolveGroupOptions(.oq4e, opts.group, &why);
        }
        if (std.mem.startsWith(u8, rec.name, "rdna4/")) {
            if (!std.mem.endsWith(u8, rec.name, "@hint8")) {
                var gguf_cfg: qwen4.config.Config = .{};
                gguf_cfg.pack_format = .rdna_gguf;
                _ = try qwen4.routes.decoder_profile.DecoderProfile.resolveAndValidatePrecision(.rdna_gguf, gguf_cfg, opts, &diag_buf);
            }
            var rh_cfg: qwen4.config.Config = .{};
            rh_cfg.hint8.expert_format = .hint4v2_s16d16;
            _ = try qwen4.routes.decoder_profile.DecoderProfile.resolveAndValidatePrecision(.rdna_hint, rh_cfg, opts, &diag_buf);
        }
    }

    // 4. Red-first mutants:
    // (a) A new kernel-choice option in ENGINE_OPTIONS without a line in the recipes fails red.
    const default_idx = findRecipeIndexByName(&set, "metal/default").?;
    const apple10_idx = findRecipeIndexByName(&set, "metal/apple10").?;
    const chain = [_][]const u8{ set.recipes[default_idx].payload_raw, set.recipes[apple10_idx].payload_raw };
    const extra_spec = [_]qwen4.route.options_schema.OptionSpec{.{
        .name = "new_kernel_knob",
        .kind = .boolean,
        .default_json = "false",
        .applies_to = &.{"hint8"},
        .help = "Mutant kernel option not listed in any recipe.",
    }};
    try testing.expectError(
        error.MissingKernelChoiceInRecipe,
        assertKernelOptionsCovered(a, "metal/apple10", &chain, &extra_spec, &.{"hint8"}),
    );

    // (b) Dropping an existing kernel choice (`group_experts`) from apple10 fails red.
    const dropped = try std.mem.replaceOwned(u8, a, set.recipes[apple10_idx].payload_raw, "group_experts: regdirect", "group_experts_removed: regdirect");
    const bad_chain = [_][]const u8{ set.recipes[default_idx].payload_raw, dropped };
    try testing.expectError(
        error.MissingKernelChoiceInRecipe,
        assertKernelOptionsCovered(a, "metal/apple10", &bad_chain, &qwen4.route.ENGINE_OPTIONS, &.{"hint8"}),
    );

    // (c) Removing the plain-words comment above a kernel-choice line fails red.
    const uncommented =
        \\serve:
        \\  engine_options:
        \\    route: auto
    ;
    try testing.expectError(
        error.MissingOptionComment,
        assertKernelOptionsCovered(a, "metal/default", &.{uncommented}, &.{qwen4.route.ENGINE_OPTIONS[0]}, &.{"hint8"}),
    );

    // (d) Off-route leakage mutant: adding a hint8-only option onto an oQ4e-pinned chain fails red.
    const oq4e_idx = findRecipeIndexByName(&set, "metal/apple10@oq4e").?;
    const leaked = try std.fmt.allocPrint(a, "{s}\n    # mutant\n    group_experts: regdirect\n", .{set.recipes[oq4e_idx].payload_raw});
    try testing.expectError(
        error.OffRouteOptionInPinnedChain,
        assertNoOffRouteOptionsInPinnedChain(a, "metal/apple10@oq4e", &.{ set.recipes[default_idx].payload_raw, leaked }, &qwen4.route.ENGINE_OPTIONS, "oq4e"),
    );

    // (e) Unknown recipe name returns error.UnknownRecipeName rather than panicking.
    try testing.expectError(error.UnknownRecipeName, requiredRoutesForRecipe("metal/nonexistent"));
}

test "recipe_contract: real selectChain + schema validation matrix across target devices and project-over-package extends" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const os = qwen4.route.options_schema;

    var conflict: qd.devmatch.SealConflict = undefined;
    var set = try qd.recipes.loadRecipes(a, io, &.{"recipes"}, "serve", &conflict);
    defer set.deinit(a);

    const schema_len = os.copyOutOptionsSchemaJson(&qwen4.route.ENGINE_OPTIONS, null, 0);
    const schema_buf = try a.alloc(u8, schema_len);
    try testing.expectEqual(schema_len, os.copyOutOptionsSchemaJson(&qwen4.route.ENGINE_OPTIONS, schema_buf.ptr, schema_buf.len));
    var sdiag: os.OptionsDiagnostic = .{};
    var schema = try os.parseOptionsSchemaJson(a, schema_buf, &sdiag);
    defer schema.deinit();

    const DeviceCase = struct {
        label: []const u8,
        vendor: qd.Vendor,
        os: qd.Os,
        arch: qd.Arch,
        gpu_family: []const u8,
        vram_gb: u32,
        unified: bool,
        endpoint: []const u8,
        features: []const []const u8,
        origin_kind: enum { metal, host },
        variant: ?[]const u8,
        expected_leaf: []const u8,
    };

    const metal_apple10_feats = &[_][]const u8{ "metal4", "nax_int8", "nax_bf16", "simdgroup_matrix" };
    const metal_apple9_feats = &[_][]const u8{"simdgroup_matrix"};
    const strix_feats = &[_][]const u8{ "rdna35", "wmma_bf16", "wmma_int8", "wave32" };
    const r9700_feats = &[_][]const u8{ "rdna4", "wmma_bf16", "wmma_fp8", "wave32" };

    const matrix = [_]DeviceCase{
        // M5 Max 48 / 96 / 128 GiB: plain, @hint8, @oq4e
        .{ .label = "M5 Max 48 plain", .vendor = .apple, .os = .macos, .arch = .arm64, .gpu_family = "apple10", .vram_gb = 48, .unified = true, .endpoint = "metal", .features = metal_apple10_feats, .origin_kind = .metal, .variant = null, .expected_leaf = "metal/apple10" },
        .{ .label = "M5 Max 96 plain", .vendor = .apple, .os = .macos, .arch = .arm64, .gpu_family = "apple10", .vram_gb = 96, .unified = true, .endpoint = "metal", .features = metal_apple10_feats, .origin_kind = .metal, .variant = null, .expected_leaf = "metal/apple10" },
        .{ .label = "M5 Max 128 plain", .vendor = .apple, .os = .macos, .arch = .arm64, .gpu_family = "apple10", .vram_gb = 128, .unified = true, .endpoint = "metal", .features = metal_apple10_feats, .origin_kind = .metal, .variant = null, .expected_leaf = "metal/apple10" },
        .{ .label = "M5 Max 96 @hint8", .vendor = .apple, .os = .macos, .arch = .arm64, .gpu_family = "apple10", .vram_gb = 96, .unified = true, .endpoint = "metal", .features = metal_apple10_feats, .origin_kind = .metal, .variant = "hint8", .expected_leaf = "metal/apple10@hint8" },
        .{ .label = "M5 Max 96 @oq4e", .vendor = .apple, .os = .macos, .arch = .arm64, .gpu_family = "apple10", .vram_gb = 96, .unified = true, .endpoint = "metal", .features = metal_apple10_feats, .origin_kind = .metal, .variant = "oq4e", .expected_leaf = "metal/apple10@oq4e" },
        // M5 Ultra 512 GiB: plain, @hint8, @oq4e
        .{ .label = "M5 Ultra 512 plain", .vendor = .apple, .os = .macos, .arch = .arm64, .gpu_family = "apple10", .vram_gb = 512, .unified = true, .endpoint = "metal", .features = metal_apple10_feats, .origin_kind = .metal, .variant = null, .expected_leaf = "metal/apple10-m5-ultra-512" },
        .{ .label = "M5 Ultra 512 @hint8", .vendor = .apple, .os = .macos, .arch = .arm64, .gpu_family = "apple10", .vram_gb = 512, .unified = true, .endpoint = "metal", .features = metal_apple10_feats, .origin_kind = .metal, .variant = "hint8", .expected_leaf = "metal/apple10-m5-ultra-512@hint8" },
        .{ .label = "M5 Ultra 512 @oq4e", .vendor = .apple, .os = .macos, .arch = .arm64, .gpu_family = "apple10", .vram_gb = 512, .unified = true, .endpoint = "metal", .features = metal_apple10_feats, .origin_kind = .metal, .variant = "oq4e", .expected_leaf = "metal/apple10-m5-ultra-512@oq4e" },
        // M3 Max 64 GiB (Apple9): plain -> metal/default only
        .{ .label = "M3 Max 64 plain", .vendor = .apple, .os = .macos, .arch = .arm64, .gpu_family = "apple9", .vram_gb = 64, .unified = true, .endpoint = "metal", .features = metal_apple9_feats, .origin_kind = .metal, .variant = null, .expected_leaf = "metal/default" },
        // AMD Strix Halo 128 GiB: plain, @hint8
        .{ .label = "Strix Halo plain", .vendor = .amd, .os = .linux, .arch = .x86_64, .gpu_family = "gfx1151", .vram_gb = 128, .unified = true, .endpoint = "rdna4", .features = strix_feats, .origin_kind = .host, .variant = null, .expected_leaf = "rdna4/gfx1151-strix-halo" },
        .{ .label = "Strix Halo @hint8", .vendor = .amd, .os = .linux, .arch = .x86_64, .gpu_family = "gfx1151", .vram_gb = 128, .unified = true, .endpoint = "rdna4", .features = strix_feats, .origin_kind = .host, .variant = "hint8", .expected_leaf = "rdna4/gfx1151-strix-halo@hint8" },
        // AMD Radeon R9700 32 GiB: plain, @hint8
        .{ .label = "R9700 plain", .vendor = .amd, .os = .linux, .arch = .x86_64, .gpu_family = "gfx1201", .vram_gb = 32, .unified = false, .endpoint = "rdna4", .features = r9700_feats, .origin_kind = .host, .variant = null, .expected_leaf = "rdna4/gfx1201-r9700" },
        .{ .label = "R9700 @hint8", .vendor = .amd, .os = .linux, .arch = .x86_64, .gpu_family = "gfx1201", .vram_gb = 32, .unified = false, .endpoint = "rdna4", .features = r9700_feats, .origin_kind = .host, .variant = "hint8", .expected_leaf = "rdna4/gfx1201-r9700@hint8" },
    };

    for (matrix) |dc| {
        errdefer std.debug.print("device matrix case failed: {s}\n", .{dc.label});
        const eps = [_][]const u8{dc.endpoint};
        var prof = try qd.testProfile(a, .{
            .vendor = dc.vendor,
            .os = dc.os,
            .arch = dc.arch,
            .gpu_family = dc.gpu_family,
            .vram_gb = dc.vram_gb,
            .total_memory_bytes = @as(u64, dc.vram_gb) * 1024 * 1024 * 1024,
            .unified_memory = dc.unified,
            .endpoints = &eps,
            .features = dc.features,
        }, if (dc.origin_kind == .metal) .metal else .host);
        defer prof.deinit(a);

        var sel_diag: qd.recipes.SelectDiagnostic = .{};
        var sel = try qd.recipes.selectChain(a, &set, &prof, dc.endpoint, null, dc.variant, &sel_diag);
        defer sel.deinit(a);
        try testing.expect(sel.chain.len >= 1);
        const leaf_name = set.recipes[sel.chain[sel.chain.len - 1]].name;
        try testing.expectEqualStrings(dc.expected_leaf, leaf_name);

        var payloads: std.ArrayList([]const u8) = .empty;
        for (sel.chain) |idx| try payloads.append(a, set.recipes[idx].payload_raw);

        const req_routes = try requiredRoutesForRecipe(leaf_name);
        try assertKernelOptionsCovered(a, leaf_name, payloads.items, &qwen4.route.ENGINE_OPTIONS, req_routes);
        if (dc.variant != null and req_routes.len == 1) {
            try assertNoOffRouteOptionsInPinnedChain(a, leaf_name, payloads.items, &qwen4.route.ENGINE_OPTIONS, req_routes[0]);
        }
        const merged_json = try buildMergedOptionsJson(a, payloads.items);
        try os.validateOptionsJson(a, &schema, merged_json, &sdiag);
        var parsed = try qwen4.route.parseOptionsJson(a, merged_json);
        defer parsed.deinit(a);
        // Zero Option B missing-key warnings on every real target device × shipped recipe chain.
        var wbuf: [2048]u8 = undefined;
        for (req_routes) |rr_name| {
            const active_r = std.meta.stringToEnum(qwen4.route.ActiveRoute, rr_name).?;
            try testing.expectEqualStrings("", qwen4.route.formatMissingKernelChoicesWarning(parsed.route, parsed.present, active_r, &wbuf));
        }
    }

    // Project-over-package extends test (quicksilver#2455): a user project adds a new
    // `@custom` variant extending package `metal/apple10` (only setting `context: 65536`),
    // seals cleanly, selects with `--variant custom`, and inherits every hint8 kernel choice.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "recipes/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "recipes/metal/apple10@custom.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: apple10
        \\  description: "Project custom context override"
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\  required_features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
        \\serve:
        \\  context: 65536
        \\
        ,
    });
    const proj_recipes = try tmp.dir.realPathFileAlloc(io, "recipes", a);
    var layered_conflict: qd.devmatch.SealConflict = undefined;
    var layered = try qd.recipes.loadRecipesLayered(a, io, &.{}, &.{"recipes"}, &.{proj_recipes}, "serve", &layered_conflict, null, null);
    defer layered.deinit(a);
    try testing.expectEqual(@as(usize, 13), layered.recipes.len);

    var m5_max96 = try qd.testProfile(a, .{
        .vendor = .apple,
        .os = .macos,
        .arch = .arm64,
        .gpu_family = "apple10",
        .vram_gb = 96,
        .total_memory_bytes = @as(u64, 96) * 1024 * 1024 * 1024,
        .unified_memory = true,
        .endpoints = &[_][]const u8{"metal"},
        .features = metal_apple10_feats,
    }, .metal);
    defer m5_max96.deinit(a);

    var cdiag: qd.recipes.SelectDiagnostic = .{};
    var csel = try qd.recipes.selectChain(a, &layered, &m5_max96, "metal", null, "custom", &cdiag);
    defer csel.deinit(a);
    try testing.expectEqual(@as(usize, 3), csel.chain.len);
    try testing.expectEqualStrings("metal/default", layered.recipes[csel.chain[0]].name);
    try testing.expectEqualStrings("metal/apple10", layered.recipes[csel.chain[1]].name);
    try testing.expectEqualStrings("metal/apple10@custom", layered.recipes[csel.chain[2]].name);
    try testing.expectEqual(qd.RecipeSource.project, layered.recipes[csel.chain[2]].source);

    var cpayloads: std.ArrayList([]const u8) = .empty;
    for (csel.chain) |idx| try cpayloads.append(a, layered.recipes[idx].payload_raw);
    try assertKernelOptionsCovered(a, "metal/apple10@custom", cpayloads.items, &qwen4.route.ENGINE_OPTIONS, &.{ "hint8", "oq4e" });
    const cjson = try buildMergedOptionsJson(a, cpayloads.items);
    try os.validateOptionsJson(a, &schema, cjson, &sdiag);
    var cparsed = try qwen4.route.parseOptionsJson(a, cjson);
    defer cparsed.deinit(a);
    var cwbuf: [2048]u8 = undefined;
    try testing.expectEqualStrings("", qwen4.route.formatMissingKernelChoicesWarning(cparsed.route, cparsed.present, .hint8, &cwbuf));
    try testing.expectEqualStrings("", qwen4.route.formatMissingKernelChoicesWarning(cparsed.route, cparsed.present, .oq4e, &cwbuf));
}

/// Single reference helper for tests: resolves a shipped recipe chain from `recipes/` and returns
/// its merged `serve.engine_options` JSON (no second default table copy in tests).
fn loadShippedChainMergedJson(allocator: std.mem.Allocator, io: std.Io, leaf_name: []const u8) ![]u8 {
    var conflict: qd.devmatch.SealConflict = undefined;
    var set = try qd.recipes.loadRecipes(allocator, io, &.{"recipes"}, "serve", &conflict);
    defer set.deinit(allocator);
    const leaf_idx = findRecipeIndexByName(&set, leaf_name) orelse return error.UnknownRecipeName;
    var rev_chain: std.ArrayList([]const u8) = .empty;
    defer rev_chain.deinit(allocator);
    var cur: ?*const qd.recipes.LoadedRecipe = &set.recipes[leaf_idx];
    while (cur) |r| {
        try rev_chain.append(allocator, r.payload_raw);
        if (r.extends) |parent_name| {
            const pidx = findRecipeIndexByName(&set, parent_name) orelse return error.UnknownParent;
            cur = &set.recipes[pidx];
        } else {
            cur = null;
        }
    }
    std.mem.reverse([]const u8, rev_chain.items);
    return buildMergedOptionsJson(allocator, rev_chain.items);
}

test "recipe_contract: Option B per-key missing warning, pinned off-route refusal, and route-auto off-route log" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    const BaseCase = struct {
        leaf: []const u8,
        active: qwen4.route.ActiveRoute,
        expected_base: []const u8,
    };
    const bases = [_]BaseCase{
        .{ .leaf = "metal/apple10", .active = .hint8, .expected_base = "metal/apple10" },
        .{ .leaf = "metal/apple10@hint8", .active = .hint8, .expected_base = "metal/apple10@hint8" },
        .{ .leaf = "metal/apple10@oq4e", .active = .oq4e, .expected_base = "metal/apple10@oq4e" },
        .{ .leaf = "metal/default", .active = .oq4e, .expected_base = "metal/default" },
        .{ .leaf = "rdna4/default", .active = .rdna_gguf, .expected_base = "rdna4/default" },
        .{ .leaf = "rdna4/gfx1151-strix-halo@hint8", .active = .rdna_hint, .expected_base = "rdna4/default" },
    };

    var warn_buf: [2048]u8 = undefined;
    for (bases) |bc| {
        const merged = try loadShippedChainMergedJson(a, io, bc.leaf);
        var full_opts = try qwen4.route.parseOptionsJson(a, merged);
        defer full_opts.deinit(a);
        // Full shipped recipe has zero missing-key warnings.
        try testing.expectEqualStrings("", qwen4.route.formatMissingKernelChoicesWarning(full_opts.route, full_opts.present, bc.active, &warn_buf));

        // Dropping ANY single applicable kernel-choice key produces a loud Option B warning naming
        // engine_options.<key>, its default, and the exact "extend <base> in a new file, do not copy it" advice.
        for (qwen4.route.ENGINE_OPTIONS, 0..) |spec, i| {
            if (!qwen4.route.isKernelChoiceOption(spec.name)) continue;
            if (!qwen4.route.optionAppliesToRoute(spec, bc.active)) continue;
            var dropped = full_opts.present;
            dropped.unset(i);
            const msg = qwen4.route.formatMissingKernelChoicesWarning(full_opts.route, dropped, bc.active, &warn_buf);
            const expected_key = try std.fmt.allocPrint(a, "engine_options.{s} (default {s})", .{ spec.name, spec.default_json });
            const expected_advice = try std.fmt.allocPrint(a, "extend {s} in a new file, do not copy it", .{bc.expected_base});
            try testing.expect(std.mem.indexOf(u8, msg, "WARNING: missing kernel choice(s)") != null);
            try testing.expect(std.mem.indexOf(u8, msg, expected_key) != null);
            try testing.expect(std.mem.indexOf(u8, msg, expected_advice) != null);
        }
    }

    // Direct C ABI `{}` caller emits loud Option B warning for every applicable kernel choice.
    const empty_opts = try qwen4.route.parseOptionsJson(a, "{}");
    const empty_warn = qwen4.route.formatMissingKernelChoicesWarning(empty_opts.route, empty_opts.present, .hint8, &warn_buf);
    try testing.expect(std.mem.indexOf(u8, empty_warn, "engine_options.group_hc_min_rows") != null);
    try testing.expect(std.mem.indexOf(u8, empty_warn, "extend metal/apple10 in a new file, do not copy it") != null);

    // Pinned off-route refusal (`route: oq4e` + hint8-only option) fails closed naming engine_options.<key>.
    const pinned_bad = try qwen4.route.parseOptionsJson(a, "{\"route\":\"oq4e\",\"group_experts\":\"regdirect\"}");
    var off_buf: [256]u8 = @splat(0);
    var off_why: []const u8 = "";
    try testing.expectError(error.OffRouteOptionRefused, qwen4.route.checkPinnedOffRoute(pinned_bad.route, pinned_bad.present, .oq4e, &off_buf, &off_why));
    try testing.expect(std.mem.indexOf(u8, off_why, "engine_options.group_experts") != null);
    try testing.expect(std.mem.indexOf(u8, off_why, "oq4e") != null);
    // Tiny buffer still yields a non-empty fallback diagnostic via why_out (N2).
    var tiny_buf: [16]u8 = @splat(0);
    var tiny_why: []const u8 = "";
    try testing.expectError(error.OffRouteOptionRefused, qwen4.route.checkPinnedOffRoute(pinned_bad.route, pinned_bad.present, .oq4e, &tiny_buf, &tiny_why));
    try testing.expect(tiny_why.len > 0);

    // Route-auto (`metal/apple10` serving `oq4e`) logs one startup line listing unused hint8 keys and does NOT refuse.
    const apple10_json = try loadShippedChainMergedJson(a, io, "metal/apple10");
    var apple10_opts = try qwen4.route.parseOptionsJson(a, apple10_json);
    defer apple10_opts.deinit(a);
    try qwen4.route.checkPinnedOffRoute(apple10_opts.route, apple10_opts.present, .oq4e, &off_buf, null);
    var auto_buf: [1024]u8 = undefined;
    const auto_msg = qwen4.route.formatAutoOffRoute(apple10_opts.route, apple10_opts.present, .oq4e, &auto_buf);
    try testing.expect(std.mem.startsWith(u8, auto_msg, "qwen4: not used on oq4e: "));
    try testing.expect(std.mem.indexOf(u8, auto_msg, "engine_options.group_experts") != null);
    try testing.expect(std.mem.indexOf(u8, auto_msg, "engine_options.hint8_fused_router_rows") != null);
    // Serving `oq4e` via `metal/apple10` emits ZERO missing-key warnings (all 5 oq4e keys live in `default.yaml`).
    try testing.expectEqualStrings("", qwen4.route.formatMissingKernelChoicesWarning(apple10_opts.route, apple10_opts.present, .oq4e, &warn_buf));
}

test "recipe_contract: Batch 1 speed-border parsing, fused-router bitmask validation, and step_forms agreement" {
    const a = testing.allocator;
    const sk = qwen4.step_kernels;
    const sf = qwen4.step_forms;

    // 1. Default fused-router row sets preserve M=3 standalone on `.hint8` and 1..8 on packed HINT.
    const def_h8_mask = try sk.MoeServingPolicy.parseHint8FusedRouterRowsMask(sk.MoeServingPolicy.HINT8_FUSED_ROUTER_ROWS_DEFAULT);
    const def_pk_mask = try sk.MoeServingPolicy.parsePackedFusedRouterRowsMask(sk.MoeServingPolicy.PACKED_FUSED_ROUTER_ROWS_DEFAULT);
    try testing.expectEqual(sk.MoeServingPolicy.HINT8_FUSED_ROUTER_MASK_DEFAULT, def_h8_mask);
    try testing.expectEqual(sk.MoeServingPolicy.PACKED_FUSED_ROUTER_MASK_DEFAULT, def_pk_mask);
    try testing.expectEqual(@as(u32, 0), try sk.MoeServingPolicy.parseHint8FusedRouterRowsMask(""));
    try testing.expectEqual(@as(u32, 0), try sk.MoeServingPolicy.parsePackedFusedRouterRowsMask(""));

    // 2. Out-of-proven-range integers & invalid fused-router strings fail closed naming engine_options.<key>.
    var diag: qwen4.route.options_schema.OptionsDiagnostic = .{};
    for ([_]struct { json: []const u8, err: anyerror, key: []const u8 }{
        .{ .json = "{\"group_hc_min_rows\":16}", .err = error.InvalidGroupHcMinRowsValue, .key = "group_hc_min_rows" },
        .{ .json = "{\"group_hc_min_rows\":129}", .err = error.InvalidGroupHcMinRowsValue, .key = "group_hc_min_rows" },
        .{ .json = "{\"group_regdirect_min_m\":23}", .err = error.InvalidGroupRegdirectMinMValue, .key = "group_regdirect_min_m" },
        .{ .json = "{\"group_regdirect_min_m\":129}", .err = error.InvalidGroupRegdirectMinMValue, .key = "group_regdirect_min_m" },
        .{ .json = "{\"group_q2_head_min_m\":15}", .err = error.InvalidGroupQ2HeadMinMValue, .key = "group_q2_head_min_m" },
        .{ .json = "{\"group_q2_head_min_m\":129}", .err = error.InvalidGroupQ2HeadMinMValue, .key = "group_q2_head_min_m" },
        .{ .json = "{\"hint8_unified_max_m\":5}", .err = error.InvalidHint8UnifiedMaxMValue, .key = "hint8_unified_max_m" },
        .{ .json = "{\"hint8_fused_router_rows\":\"5\"}", .err = error.InvalidHint8FusedRouterRowsValue, .key = "hint8_fused_router_rows" },
        .{ .json = "{\"packed_fused_router_rows\":\"9\"}", .err = error.InvalidPackedFusedRouterRowsValue, .key = "packed_fused_router_rows" },
    }) |tc| {
        try testing.expectError(tc.err, qwen4.route.parseOptionsJsonWithDiag(a, tc.json, &diag));
        try testing.expectEqualStrings(tc.key, diag.key());
    }
    for ([_][]const u8{
        "\"0\"",
        "\"17\"",
        "\"1,1\"",
        "\"1, 2\"",
        "\"1,\"",
        "\",1\"",
        "\"1,,2\"",
        "\"abc\"",
        "\"-1\"",
    }) |bad_val| {
        const j_h8 = try std.fmt.allocPrint(a, "{{\"hint8_fused_router_rows\":{s}}}", .{bad_val});
        defer a.free(j_h8);
        try testing.expectError(error.InvalidHint8FusedRouterRowsValue, qwen4.route.parseOptionsJsonWithDiag(a, j_h8, &diag));
        try testing.expectEqualStrings("hint8_fused_router_rows", diag.key());

        const j_pk = try std.fmt.allocPrint(a, "{{\"packed_fused_router_rows\":{s}}}", .{bad_val});
        defer a.free(j_pk);
        try testing.expectError(error.InvalidPackedFusedRouterRowsValue, qwen4.route.parseOptionsJsonWithDiag(a, j_pk, &diag));
        try testing.expectEqualStrings("packed_fused_router_rows", diag.key());
    }

    // 3. Moving Batch 1 borders within their proven legal ranges shifts `step_forms.of()` and `step_kernels` policies in lockstep.
    const custom_opts = try qwen4.route.parseOptionsJson(
        a,
        "{\"group_experts\":\"regdirect\",\"group_hc_min_rows\":20,\"group_regdirect_min_m\":32,\"group_q2_head\":true,\"group_q2_head_min_m\":24,\"hint8_unified_max_m\":2,\"hint8_fused_router_rows\":\"1,2\",\"packed_fused_router_rows\":\"1,2,4\"}",
    );
    var why: []const u8 = "";
    const resolved = try sk.resolveGroupOptions(.hint8, custom_opts.group, &why);
    try testing.expectEqual(@as(u32, 20), resolved.borders.group_hc_min_rows);
    try testing.expectEqual(@as(u32, 32), resolved.borders.group_regdirect_min_m);
    try testing.expectEqual(@as(u32, 24), resolved.borders.group_q2_head_min_m);
    try testing.expectEqual(@as(u32, 2), resolved.borders.hint8_unified_max_m);
    try testing.expect(sk.MoeServingPolicy.useUnifiedMoe(.hint8, 2, resolved.borders.hint8_unified_max_m));
    try testing.expect(!sk.MoeServingPolicy.useUnifiedMoe(.hint8, 3, resolved.borders.hint8_unified_max_m));
    try testing.expectEqual(@as(u32, 2), sk.MoeServingPolicy.maxUnifiedM(.hint8, resolved.borders.hint8_unified_max_m));
    try testing.expect(sk.MoeServingPolicy.useFusedRouterInS1(.hint8, 2, resolved.borders));
    try testing.expect(!sk.MoeServingPolicy.useFusedRouterInS1(.hint8, 3, resolved.borders));
    try testing.expect(!sk.MoeServingPolicy.useFusedRouterInS1(.hint8, 4, resolved.borders));
    try testing.expect(sk.MoeServingPolicy.useFusedRouterInS1(.hint4v2_s16d16, 4, resolved.borders));
    try testing.expect(!sk.MoeServingPolicy.useFusedRouterInS1(.hint4v2_s16d16, 3, resolved.borders));
    // oQ4e always stays M==1 only (kernel-group Form-1 contract, unaffected by HINT borders).
    try testing.expect(sk.MoeServingPolicy.useFusedRouterInS1(.oq4e, 1, resolved.borders));
    try testing.expect(!sk.MoeServingPolicy.useFusedRouterInS1(.oq4e, 2, resolved.borders));

    const open_cfg: sf.OpenConfig = .{
        .active_route = .hint8,
        .cfg = qwen4.served_capture.makeConfig(),
        .group_opts = resolved,
        .max_concurrent = 32,
        .supports_nax = true,
    };
    const h8_gdn: sf.LayerClass = .{
        .hc_kind = .hint8_jhs,
        .moe_pack = .hint8,
        .shared_is_hint8 = true,
        .gdn_has_joined_qkvz = true,
        .gdn_has_ab_t = true,
        .gdn_out_hint_trunk = true,
    };
    const h4v2_gdn: sf.LayerClass = .{
        .hc_kind = .hint8_jhs,
        .moe_pack = .hint4v2_s16d16,
        .shared_is_hint8 = true,
        .gdn_has_joined_qkvz = true,
        .gdn_has_ab_t = true,
        .gdn_out_hint_trunk = true,
    };
    const final_lc: sf.LayerClass = .{
        .is_final_mixer = true,
        .hc_kind = .hint8_jhs,
        .lm_head_kind = .hint8,
        .has_q2_lm_head = true,
    };
    // HC border moved to 20: 19 stays unified rounds, 20 switches to wide BM32.
    try testing.expectEqual(sf.HcForm.hint_unified_rounds, sf.of(open_cfg, .{ .regime = .decode_batch, .rows = 19, .emit_logits = true, .layer_class = h8_gdn }).ok.hc);
    try testing.expectEqual(sf.HcForm.group_wide_bm32, sf.of(open_cfg, .{ .regime = .decode_batch, .rows = 20, .emit_logits = true, .layer_class = h8_gdn }).ok.hc);
    // RegDirect border moved to 32: 24 stays chunked unified, 32 switches to RegDirect 1-pass.
    try testing.expectEqual(sf.MoeForm.unified_chunked, sf.of(open_cfg, .{ .regime = .decode_batch, .rows = 24, .emit_logits = true, .layer_class = h4v2_gdn }).ok.moe);
    try testing.expectEqual(sf.MoeForm.group_regdirect_1pass, sf.of(open_cfg, .{ .regime = .decode_batch, .rows = 32, .emit_logits = true, .layer_class = h4v2_gdn }).ok.moe);
    // Group Q2 LM head border moved to 24: 23 stays hint_gemv_bf16, 24 switches to q2_group_m64.
    try testing.expectEqual(sf.LmHeadForm.hint_gemv_bf16, sf.of(open_cfg, .{ .regime = .decode_batch, .rows = 23, .emit_logits = true, .layer_class = final_lc }).ok.lm_head);
    try testing.expectEqual(sf.LmHeadForm.q2_group_m64, sf.of(open_cfg, .{ .regime = .decode_batch, .rows = 24, .emit_logits = true, .layer_class = final_lc }).ok.lm_head);
    // HINT8 unified max M moved to 2 + fused router is {1,2}: M=2 stays unified+fused, M=3 falls to hint8_small_m.
    const r2 = sf.of(open_cfg, .{ .regime = .decode_batch, .rows = 2, .emit_logits = true, .layer_class = h8_gdn }).ok;
    try testing.expectEqual(sf.MoeForm.unified_single, r2.moe);
    try testing.expectEqual(sf.RouterForm.fused_in_s1, r2.router);
    const r3 = sf.of(open_cfg, .{ .regime = .decode_batch, .rows = 3, .emit_logits = true, .layer_class = h8_gdn }).ok;
    try testing.expectEqual(sf.MoeForm.hint8_small_m, r3.moe);
    try testing.expectEqual(sf.RouterForm.decode_bf16, r3.router);
    // Packed HINT fused router is {1,2,4}: M=3 stays unified with standalone router, M=4 uses fused_in_s1.
    const p3 = sf.of(open_cfg, .{ .regime = .decode_batch, .rows = 3, .emit_logits = true, .layer_class = h4v2_gdn }).ok;
    try testing.expectEqual(sf.MoeForm.unified_single, p3.moe);
    try testing.expectEqual(sf.RouterForm.decode_bf16, p3.router);
    const p4 = sf.of(open_cfg, .{ .regime = .decode_batch, .rows = 4, .emit_logits = true, .layer_class = h4v2_gdn }).ok;
    try testing.expectEqual(sf.MoeForm.unified_single, p4.moe);
    try testing.expectEqual(sf.RouterForm.fused_in_s1, p4.router);

    // 4. Explicit `Caps` borders win over `open_cfg.group_opts.borders` even when `Caps` holds default values (no heuristic!).
    const explicit_default_caps: sf.Caps = .{};
    try testing.expectEqual(
        sf.HcForm.group_wide_bm32,
        sf.ofWithCaps(open_cfg, .{ .regime = .decode_batch, .rows = 17, .emit_logits = true, .layer_class = h8_gdn }, explicit_default_caps).ok.hc,
    );
    try testing.expectEqual(
        sf.MoeForm.group_regdirect_1pass,
        sf.ofWithCaps(open_cfg, .{ .regime = .decode_batch, .rows = 24, .emit_logits = true, .layer_class = h4v2_gdn }, explicit_default_caps).ok.moe,
    );
    try testing.expectEqual(
        sf.LmHeadForm.q2_group_m64,
        sf.ofWithCaps(open_cfg, .{ .regime = .decode_batch, .rows = 16, .emit_logits = true, .layer_class = final_lc }, explicit_default_caps).ok.lm_head,
    );
    try testing.expectEqual(
        sf.MoeForm.unified_single,
        sf.ofWithCaps(open_cfg, .{ .regime = .decode_batch, .rows = 4, .emit_logits = true, .layer_class = h8_gdn }, explicit_default_caps).ok.moe,
    );
}
