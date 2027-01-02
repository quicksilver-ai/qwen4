// SPDX-License-Identifier: Apache-2.0
//! Tests for C-ABI `QsModelVtable` contract (`vtable.zig`) and fail-closed
//! weight/scale/bias/PLE layout validators (`routes/weights.zig`).

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const vt = qwen4.vtable;
const weights = qwen4.routes.weights;

const HINT8_CFG =
    \\{
    \\  "model_type": "qwen4_moe",
    \\  "hidden_size": 2048,
    \\  "num_hidden_layers": 40,
    \\  "num_attention_heads": 16,
    \\  "num_key_value_heads": 2,
    \\  "head_dim": 256,
    \\  "vocab_size": 248320,
    \\  "max_position_embeddings": 262144,
    \\  "full_attention_interval": 4,
    \\  "num_experts": 256,
    \\  "num_experts_per_tok": 8,
    \\  "moe_intermediate_size": 512,
    \\  "shared_expert_intermediate_size": 512,
    \\  "linear_num_key_heads": 16,
    \\  "linear_num_value_heads": 32,
    \\  "linear_key_head_dim": 128,
    \\  "linear_value_head_dim": 128,
    \\  "linear_conv_kernel_dim": 4,
    \\  "num_nextn_predict_layers": 1,
    \\  "hint4l_quant": { "expert_format": "hint4l-g16", "trunk_format": "hint8", "block_size": 256, "hadamard": 256 }
    \\}
;

const OQ4E_CFG =
    \\{
    \\  "model_type": "qwen4_moe",
    \\  "hidden_size": 2048,
    \\  "num_hidden_layers": 40,
    \\  "num_attention_heads": 16,
    \\  "num_key_value_heads": 2,
    \\  "head_dim": 256,
    \\  "vocab_size": 248320,
    \\  "max_position_embeddings": 262144,
    \\  "full_attention_interval": 4,
    \\  "num_experts": 256,
    \\  "num_experts_per_tok": 8,
    \\  "moe_intermediate_size": 512,
    \\  "shared_expert_intermediate_size": 512,
    \\  "linear_num_key_heads": 16,
    \\  "linear_num_value_heads": 32,
    \\  "linear_key_head_dim": 128,
    \\  "linear_value_head_dim": 128,
    \\  "linear_conv_kernel_dim": 4,
    \\  "num_nextn_predict_layers": 1,
    \\  "quantization": { "bits": 4, "group_size": 64 }
    \\}
;

fn dummyLog(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
fn dummyWake(_: *anyopaque) callconv(.c) void {}

test "vtable: exported C-ABI validates and probes both hint8 and oq4e fail-closed" {
    const tbl = vt.loadVtableV3();
    try testing.expect(tbl.validate());
    try testing.expectEqualStrings("qwen4", tbl.nameSlice());

    var verdict: vt.Verdict = .{};
    try testing.expect(tbl.probe.?(vt.Str.of("/tmp/m"), vt.Str.of(HINT8_CFG), &verdict));
    try testing.expect(verdict.isOk());

    try testing.expect(tbl.probe.?(vt.Str.of("/tmp/m"), vt.Str.of(OQ4E_CFG), &verdict));
    try testing.expect(verdict.isOk());

    try testing.expect(!tbl.probe.?(vt.Str.of("/tmp/m"), vt.Str.of("{\"model_type\":\"llama\"}"), &verdict));
    try testing.expectEqual(vt.Verdict.Code.unsupported, verdict.code);
}

test "vtable: open, load_bytes, cross-route refusal, slot lifecycle, memory_stats, and report_json" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CFG });

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir_path);

    var dummy_ctx: u8 = 0;
    const host: vt.Host = .{
        .ctx = @ptrCast(&dummy_ctx),
        .log = dummyLog,
        .wake = dummyWake,
    };

    const ptr = vt.loadVtableV3();

    // load_bytes + context_for
    const open_args: vt.Open = .{
        .model_dir = vt.Str.of(dir_path),
        .model_type = vt.Str.of("qwen4_moe"),
        .config_json = vt.Str.of(HINT8_CFG),
        .context = 32768,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = vt.Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };
    // The folder has no weights, so there is no size to report. A guess would pass a check that the real load fails (#176).
    var bytes: u64 = 0;
    const no_size = ptr.load_bytes.?(&open_args, &bytes);
    try testing.expectEqual(vt.Verdict.Code.failed, no_size.code);
    try testing.expect(std.mem.indexOf(u8, no_size.whySlice(), "no weights") != null);

    var ctx_out: u32 = 0;
    try testing.expect(ptr.context_for.?(&open_args, &ctx_out).isOk());
    try testing.expectEqual(@as(u32, 32768), ctx_out);

    // Cross-route fail-closed refusal: oq4e on hint8 pack
    var bad_args = open_args;
    bad_args.options_json = vt.Str.of("{\"route\":\"oq4e\"}");
    var info: vt.QsModelInfo = .{};
    var verdict: vt.Verdict = .{};
    try testing.expect(ptr.open.?(&bad_args, &info, &verdict) == null);
    try testing.expectEqual(vt.Verdict.Code.unsupported, verdict.code);
    // Both ways into the model say which route and pack do not match, and which variant to use.
    const wrong_route = "qwen4: route=oq4e refused HINT8/HINT4L/HINT4v2 pack (use --variant hint8, or route=auto)";
    try testing.expectEqualStrings(wrong_route, verdict.whySlice());
    const no_bytes = ptr.load_bytes.?(&bad_args, &bytes);
    try testing.expectEqual(vt.Verdict.Code.unsupported, no_bytes.code);
    try testing.expectEqualStrings(wrong_route, no_bytes.whySlice());

    // Valid open -> alloc_slot -> memory_stats -> report_json -> rewind_slot -> free_slot -> close
    const model = ptr.open.?(&open_args, &info, &verdict) orelse return error.TestUnexpectedResult;
    defer ptr.close.?(model);
    try testing.expect(verdict.isOk());
    try testing.expectEqual(@as(u32, 248320), info.vocab_size);
    try testing.expectEqual(@as(u32, 512), info.prefill_chunk_size);
    try testing.expectEqual(@as(u32, 2), info.max_concurrent);
    try testing.expect(std.mem.indexOf(u8, info.startupSlice(), "route=hint8") != null);

    var slot0: u64 = 99;
    var cached: u32 = 99;
    const hint: vt.CacheHint = .{};
    try testing.expect(ptr.alloc_slot.?(model, 1, .{}, &hint, &slot0, &cached).isOk());
    try testing.expectEqual(@as(u64, 0), slot0);
    try testing.expectEqual(@as(u32, 0), cached);

    var mem: vt.Memory = .{ .active = 9, .cache = 9, .peak = 9 };
    ptr.memory_stats.?(model, &mem);
    try testing.expectEqual(@as(u64, 0), mem.active + mem.cache + mem.peak);

    var rep_buf: [1024]u8 = undefined;
    const n_props = ptr.report_json.?(model, .props, &rep_buf, rep_buf.len);
    try testing.expect(std.mem.indexOf(u8, rep_buf[0..@min(n_props, rep_buf.len)], "\"route\":\"hint8\"") != null);
    const n_metrics = ptr.report_json.?(model, .metrics, &rep_buf, rep_buf.len);
    try testing.expect(std.mem.indexOf(u8, rep_buf[0..@min(n_metrics, rep_buf.len)], "\"active_slots\":1") != null);

    try testing.expectEqual(vt.Verdict.Code.ok, ptr.rewind_slot.?(model, slot0, 0).code);
    ptr.free_slot.?(model, slot0, 0, 0);
}

test "routes/weights: full Q4/HINT8/HINT4L shape checks, PLE wrap" {
    // Q4-G64 full weight/scales/biases validation (cold-review item 10)
    try weights.validateAffineQ4G64(4096, 2048, .{ 4096, 256 }, .u32, .{ 4096, 32 }, .bf16, .{ 4096, 32 }, .bf16);
    try testing.expectError(
        error.ScaleShapeMismatch,
        weights.validateAffineQ4G64(4096, 2048, .{ 4096, 256 }, .u32, .{ 4096, 16 }, .bf16, .{ 4096, 32 }, .bf16),
    );
    try testing.expectError(
        error.BiasDtypeMismatch,
        weights.validateAffineQ4G64(4096, 2048, .{ 4096, 256 }, .u32, .{ 4096, 32 }, .bf16, .{ 4096, 32 }, .f16),
    );

    // 3D Q4-G64 MoE gate-up + down validation
    try weights.validateAffineQ4G64Moe(
        256,
        2048,
        512,
        .{ 256, 1024, 256 },
        .{ 256, 1024, 32 },
        .{ 256, 1024, 32 },
        .{ 256, 2048, 64 },
        .{ 256, 2048, 8 },
        .{ 256, 2048, 8 },
    );
    try testing.expectError(
        error.InvalidDimensions,
        weights.validateAffineQ4G64Moe(
            256,
            2048,
            512,
            .{ 256, 1024, 128 }, // wrong K/8
            .{ 256, 1024, 32 },
            .{ 256, 1024, 32 },
            .{ 256, 2048, 64 },
            .{ 256, 2048, 8 },
            .{ 256, 2048, 8 },
        ),
    );

    // HINT8-B256F & HINT4L-G16 MoE validation
    try weights.validateHint8B256f(4096, 2048, .{ 4096, 2048 }, .i8, .{ 8, 4096 }, .f32);
    try testing.expectError(
        error.ScaleShapeMismatch,
        weights.validateHint8B256f(4096, 2048, .{ 4096, 2048 }, .i8, .{ 4, 4096 }, .f32),
    );
    try weights.validateHint4lMoe(256, 1024, 2048, .{ 256, 1024, 1024 }, .u8, .{ 256, 8, 1024 }, .f32);
    // Real-checkpoint [E, N, K/256] HINT4L scale layout is also accepted and transposed on load.
    try weights.validateHint4lMoe(256, 1024, 2048, .{ 256, 1024, 1024 }, .u8, .{ 256, 1024, 8 }, .f32);

    // Resident PLE uint64 [pages, 512] zero-copy wrap (single-owner qs.Tensor.shape[0]: i32 page limit, #127)
    try testing.expectEqual(weights.MAX_PLE_WRAP_PAGES, qwen4.metal_weights.MAX_PLE_WRAP_PAGES);
    try testing.expectEqual(@as(u64, 2800000), try weights.validatePleTableWrap(2800000 * 4096));
    // Real HINT8 BF16 table (160,003,584 rows x 256 B = 38.15 GiB = 10,000,224 pages) accepted.
    try testing.expectEqual(@as(u64, 10_000_224), try weights.validatePleTableWrap(160_003_584 * 256));
    try testing.expectEqual(weights.MAX_PLE_WRAP_PAGES, try weights.validatePleTableWrap(weights.MAX_PLE_WRAP_BYTES));
    try testing.expectError(error.PleTablePageAlignment, weights.validatePleTableWrap(4097));
    try testing.expectError(error.PleTableExceedsPageIndexLimit, weights.validatePleTableWrap(weights.MAX_PLE_WRAP_BYTES + weights.PLE_WRAP_PAGE_BYTES));
}

fn extractQuickpackVersion(yaml: []const u8) ![]const u8 {
    var in_package = false;
    var lines = std.mem.splitScalar(u8, yaml, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (std.mem.eql(u8, line, "package:")) {
            in_package = true;
            continue;
        }
        if (in_package and line.len > 0 and line[0] != ' ' and line[0] != '\t' and line[0] != '#') {
            in_package = false;
        }
        if (!in_package) continue;
        const trimmed = std.mem.trimStart(u8, line, " \t");
        if (std.mem.startsWith(u8, trimmed, "version:")) {
            const val = std.mem.trim(u8, trimmed["version:".len..], " \t\"'");
            if (val.len > 0) return val;
        }
    }
    return error.MissingQuickpackVersion;
}

fn extractZonVersion(zon: []const u8) ![]const u8 {
    const marker = ".version = \"";
    const idx = std.mem.indexOf(u8, zon, marker) orelse return error.MissingZonVersion;
    const rest = zon[idx + marker.len ..];
    const end = std.mem.indexOfScalar(u8, rest, '"') orelse return error.MissingZonVersion;
    if (end == 0) return error.MissingZonVersion;
    return rest[0..end];
}

/// The lines under `libs:` of a quickpack.yaml, without comments.
const LibLines = struct {
    rest: std.mem.SplitIterator(u8, .scalar),

    fn init(quickpack_yaml: []const u8) !LibLines {
        const marker = "\nlibs:\n";
        const start = (std.mem.indexOf(u8, quickpack_yaml, marker) orelse return error.MissingLibs) + marker.len;
        return .{ .rest = std.mem.splitScalar(u8, quickpack_yaml[start..], '\n') };
    }

    fn next(self: *LibLines) ?[]const u8 {
        while (self.rest.next()) |line| {
            if (line.len == 0 or std.mem.startsWith(u8, line, "  #")) continue;
            return if (std.mem.startsWith(u8, line, "  ")) line else null;
        }
        return null;
    }
};

/// The first package under `libs:` that is not at `.quickpack/libs/<name>` in build.zig.zon.
fn libWithoutPath(quickpack_yaml: []const u8, zon: []const u8) !?[]const u8 {
    var count: usize = 0;
    var lines = try LibLines.init(quickpack_yaml);
    while (lines.next()) |line| {
        if (line[2] == ' ') continue;
        const name = std.mem.trim(u8, line, " :");
        var buf: [256]u8 = undefined;
        const path = try std.fmt.bufPrint(&buf, ".path = \".quickpack/libs/{s}\"", .{name});
        if (std.mem.indexOf(u8, zon, path) == null) return name;
        count += 1;
    }
    if (std.mem.count(u8, zon, ".path = \"") != count) return error.PathWithoutLib;
    return null;
}

test "qwen4: every package has one place, the same in every way to build" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const qpk_yaml = try cwd.readFileAlloc(io, "quickpack.yaml", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(qpk_yaml);
    const zon = try cwd.readFileAlloc(io, "build.zig.zon", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(zon);
    if (try libWithoutPath(qpk_yaml, zon)) |name| {
        std.debug.print("build.zig.zon: '{s}' of quickpack.yaml is not at .quickpack/libs/{s}\n", .{ name, name });
        return error.LibWithoutPath;
    }

    // qpk puts a package with this adapter in one place in a checkout and in another one in a user's build.
    const lock = try cwd.readFileAlloc(io, "quickpack.lock", testing.allocator, .limited(1024 * 1024));
    defer testing.allocator.free(lock);
    try testing.expect(std.mem.indexOf(u8, lock, "\nsections:\n") != null);
    try testing.expectEqual(null, std.mem.indexOf(u8, lock, "adapter: monorepo_closure"));

    const libs = "\nlibs:\n  a:\n    source: github\n  # c\n  b-c:\n    source: github\nweights:\n  d:\n";
    const a = ".own_a = .{ .path = \".quickpack/libs/a\" },\n";
    const b = ".own_b_c = .{ .path = \".quickpack/libs/b-c\" },\n";
    try testing.expectEqual(null, try libWithoutPath(libs, a ++ b));
    try testing.expectEqualStrings("b-c", (try libWithoutPath(libs, a)).?);
    try testing.expectEqualStrings("a", (try libWithoutPath(libs, b ++ ".own_a = .{ .path = \".quickpack/libs/a/packages/a\" },\n")).?);
    try testing.expectError(error.PathWithoutLib, libWithoutPath(libs, a ++ b ++ ".own_d = .{ .path = \".quickpack/libs/d\" },\n"));
}

/// The first package under `libs:` without `source_only: true`.
fn libWithoutSourceOnly(quickpack_yaml: []const u8) !?[]const u8 {
    var name: ?[]const u8 = null;
    var lines = try LibLines.init(quickpack_yaml);
    while (lines.next()) |line| {
        if (line[2] != ' ') {
            if (name) |before| return before;
            name = std.mem.trim(u8, line, " :");
        } else if (std.mem.eql(u8, line, "    source_only: true")) {
            name = null;
        }
    }
    return name;
}

test "qwen4: who installs the ready-built engine gets none of the packages that qwen4 compiles" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const qpk_yaml = try std.Io.Dir.cwd().readFileAlloc(io, "quickpack.yaml", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(qpk_yaml);
    if (try libWithoutSourceOnly(qpk_yaml)) |name| {
        std.debug.print("quickpack.yaml: '{s}' has no `source_only: true`\n", .{name});
        return error.LibWithoutSourceOnly;
    }

    const good = "package:\n  name: qwen4\n\nlibs:\n  a:\n    source_only: true\n  # b\n  b:\n    source_only: true\n\nweights:\n  c:\n";
    try testing.expectEqual(null, try libWithoutSourceOnly(good));
    try testing.expectEqualStrings("a", (try libWithoutSourceOnly("\nlibs:\n  a:\n    source: github\n  b:\n    source_only: true\n")).?);
    try testing.expectEqualStrings("b", (try libWithoutSourceOnly("\nlibs:\n  a:\n    source_only: true\n  b:\n    source: github\nweights:\n")).?);
}

test "qwen4: version matches across src/vtable.zig, quickpack.yaml, and build.zig.zon" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();

    const qpk_yaml = try cwd.readFileAlloc(io, "quickpack.yaml", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(qpk_yaml);
    const zon = try cwd.readFileAlloc(io, "build.zig.zon", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(zon);

    const qpk_ver = try extractQuickpackVersion(qpk_yaml);
    const zon_ver = try extractZonVersion(zon);

    try testing.expectEqualStrings(vt.qwen4_version, qpk_ver);
    try testing.expectEqualStrings(vt.qwen4_version, zon_ver);
    try testing.expectEqualStrings(vt.qwen4_version, vt.vtable.versionSlice());

    // Sanity check: parser rejects missing or mismatched versions.
    try testing.expectError(error.MissingQuickpackVersion, extractQuickpackVersion("package:\n  name: qwen4\n"));
    try testing.expectError(error.MissingZonVersion, extractZonVersion(".{ .name = .qwen4 }"));
    try testing.expect(!std.mem.eql(u8, vt.qwen4_version, try extractQuickpackVersion("package:\n  name: qwen4\n  version: 0.0.0\n")));
}
