// SPDX-License-Identifier: Apache-2.0
//! The published packs, as `tests/data/pack_manifests/` lists them, through the loader without weights. Each must give
//! the kernels the same dtypes and shapes as the small pack that the GPU tests write, whatever form its files have.

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const turbonax_hc = @import("turbonax_hc");
const hint = @import("hint_pack_layout.zig");
const oq4e = @import("oq4e_pack_layout.zig");

const Allocator = std.mem.Allocator;
const mw = qwen4.model_weights;
const ckpt = qwen4.checkpoint_loader;
const M5_ULTRA: mw.ServeLimits = .{ .profile = .{ .arch_size = 'd', .gpu_cores = 80 }, .max_rows = 18432 };

const VOCAB = 248320;
const EXPERTS = 256;

fn readFile(a: Allocator, path: []const u8) ![]const u8 {
    errdefer std.debug.print("{s}: not readable; a pinned pack needs a manifest, see scripts/update-pack-manifests.sh\n", .{path});
    return std.Io.Dir.cwd().readFileAlloc(std.Io.Threaded.global_single_threaded.io(), path, a, .limited(1024 * 1024));
}

fn readManifest(a: Allocator, pack: []const u8) ![]const u8 {
    return readFile(a, try std.fmt.allocPrint(a, "tests/data/pack_manifests/{s}.tsv", .{pack}));
}

fn emptyIndex(a: Allocator) ckpt.CheckpointIndex {
    return .{
        .allocator = a,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .ple_shard_count = 0,
        .skipped_vision_count = 0,
        .has_mtp_tensors = true,
        .has_dflash2_tensors = false,
    };
}

fn put(idx: *ckpt.CheckpointIndex, a: Allocator, name: []const u8, dtype: []const u8, dims: []const u64) !void {
    var shape: [8]u64 = @splat(0);
    @memcpy(shape[0..dims.len], dims);
    try idx.tensors.put(a, name, .{ .shard_index = 0, .file_offset = 0, .entry = .{
        .name = name,
        .dtype = dtype,
        .shape = shape,
        .ndim = @intCast(dims.len),
        .data_start = 0,
        .data_end = hint.byteLen(.{ .name = name, .dtype = dtype, .shape = dims }),
    } });
}

/// The numbers of "0-2,4"; one 0 for "-", a name without a number.
fn numbers(a: Allocator, text: []const u8) ![]const u64 {
    if (std.mem.eql(u8, text, "-")) return &.{0};
    var out: std.ArrayList(u64) = .empty;
    var parts = std.mem.splitScalar(u8, text, ',');
    while (parts.next()) |part| {
        const dash = std.mem.indexOfScalar(u8, part, '-') orelse part.len;
        const first = try std.fmt.parseInt(u64, part[0..dash], 10);
        const last = if (dash == part.len) first else try std.fmt.parseInt(u64, part[dash + 1 ..], 10);
        for (first..last + 1) |n| try out.append(a, n);
    }
    return out.items;
}

fn manifestIndex(a: Allocator, manifest: []const u8) !ckpt.CheckpointIndex {
    var idx = emptyIndex(a);
    var lines = std.mem.tokenizeScalar(u8, manifest, '\n');
    while (lines.next()) |line| {
        if (line[0] == '#') continue;
        var f = std.mem.splitScalar(u8, line, '\t');
        const template = f.next().?;
        const layers = try numbers(a, f.next().?);
        const shards = try numbers(a, f.next().?);
        const dtype = f.next().?;
        var dims: std.ArrayList(u64) = .empty;
        var ds = std.mem.splitScalar(u8, f.next().?, 'x');
        while (ds.next()) |d| try dims.append(a, try std.fmt.parseInt(u64, d, 10));
        for (layers) |layer| for (shards) |shard| {
            var name = try std.mem.replaceOwned(u8, a, template, "layers.L.", try std.fmt.allocPrint(a, "layers.{d}.", .{layer}));
            for ([_][]const u8{ "shard_", "shards." }) |s| {
                name = try std.mem.replaceOwned(u8, a, name, try std.fmt.allocPrint(a, "{s}S", .{s}), try std.fmt.allocPrint(a, "{s}{d}", .{ s, shard }));
            }
            try put(&idx, a, name, dtype, dims.items);
        };
    }
    return idx;
}

fn plan(a: Allocator, idx: *const ckpt.CheckpointIndex, config_json: []const u8, route: qwen4.route.ActiveRoute) !mw.PlannedWeights {
    const cfg = try qwen4.config.parseConfigJson(a, config_json);
    var quant: ?qwen4.config.QuantMap = if (route == .oq4e) try qwen4.config.parseQuantConfig(a, config_json) else null;
    var refusal: mw.Refusal = .{};
    errdefer std.debug.print("refusal: {s}\n", .{refusal.slice()});
    return mw.planServableWeightsDetailed(a, idx, cfg, route, if (quant) |*q| q else null, M5_ULTRA, .{ .refusal = &refusal });
}

/// One line for each tensor in `v`: where it is, its dtype and its shape.
fn describe(out: *std.ArrayList(u8), a: Allocator, path: []const u8, v: anytype) Allocator.Error!void {
    const T = @TypeOf(v);
    if (T == qs.Tensor) return out.print(a, "{s}: {s} {any}\n", .{ path, @tagName(v.dtype), v.shape[0..v.ndim] });
    switch (@typeInfo(T)) {
        .optional => if (v) |x| try describe(out, a, path, x),
        .@"struct" => |s| inline for (s.field_names) |name| {
            try describe(out, a, try std.fmt.allocPrint(a, "{s}.{s}", .{ path, name }), @field(v, name));
        },
        .@"union" => switch (v) {
            inline else => |x, tag| try describe(out, a, try std.fmt.allocPrint(a, "{s}.{s}", .{ path, @tagName(tag) }), x),
        },
        else => {},
    }
}

/// The first four layers hold every kind of layer: full attention on 3, the PLE on 1.
fn describeModel(a: Allocator, w: *const mw.LoadedQwen4Weights) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try describe(&out, a, "embed_tokens", w.embed_tokens);
    try describe(&out, a, "lm_head", w.lm_head);
    try describe(&out, a, "final_mixer", w.final_mixer);
    for (w.layers[0..4], 0..) |layer, li| try describe(&out, a, try std.fmt.allocPrint(a, "layers.{d}", .{li}), layer);
    return out.items;
}

fn expectShape(want: []const i32, t: qs.Tensor) !void {
    try testing.expectEqualSlices(i32, want, t.shape[0..t.ndim]);
}

/// The contract of the norm kernel for 9 to 1024 rows takes two axes only; the published packs store one.
fn expectNormKernelTakes(norm: qs.Tensor) !void {
    const contract = &turbonax_hc.legacy_hc.SMALLM_NORM_QUANT_CONTRACT;
    const ROWS = 17;
    var facts: qs.op_contract.Facts(turbonax_hc.legacy_hc.SmallMNormQuantArg) = .init(.{
        .h_in = (try qs.Tensor.initContiguous(null, 0, null, &.{ ROWS, 4, 2048 }, .bfloat16)).facts(),
        .norm_w = norm.facts(),
        .inj_w = null,
        .prev_out = null,
        .prev_inj = null,
        .h_next = null,
        .inv_rms = (try qs.Tensor.initContiguous(null, 0, null, &.{ ROWS, 4 }, .float32)).facts(),
        .xq = (try qs.Tensor.initContiguous(null, 0, null, &.{ ROWS, 8192 }, .int8)).facts(),
        .xs = (try qs.Tensor.initContiguous(null, 0, null, &.{ 32, ROWS }, .float32)).facts(),
        .inj_part = null,
    });
    // Without weights there are no buffers, and the contract refuses two arguments in one buffer.
    for ([_]turbonax_hc.legacy_hc.SmallMNormQuantArg{ .h_in, .norm_w, .inv_rms, .xq, .xs }, 1..) |arg, id| facts.getPtr(arg).*.?.buffer_id = @intCast(id);
    _ = try qs.op_contract.validate(contract, .metal, &facts, {});
}

const HintPack = struct { name: []const u8, kind: hint.ExpertKind, trunk: hint.TrunkKind = .hint8, section: []const u8 };
const HINT_PACKS = [_]HintPack{
    .{ .name = "Qwen4-35B-A3B-HINT8-E6-P4", .kind = .hint6v2_s16d16, .section = hint.HINT6V2_S16D16_SECTION },
    .{ .name = "Qwen4-35B-A3B-HINT8-E5-P4", .kind = .hint5v2_s16d16, .section = hint.HINT5V2_S16D16_SECTION },
    .{ .name = "Qwen4-35B-A3B-HINT8-E4-P4", .kind = .hint4v2_s16d16, .section = hint.HINT4V2_S16D16_SECTION },
    .{ .name = "Qwen4-35B-A3B-HINT6-E4-P4", .kind = .hint4v2_s16d16, .trunk = .hint6v2_s16d16, .section = hint.HINT6_E4_P4_SECTION },
    .{ .name = "Qwen4-35B-A3B-HINT5-E3-P4", .kind = .hint3v2_s16d16, .trunk = .hint5v2_s16d16, .section = hint.HINT5_E3_P4_SECTION },
    .{ .name = "Qwen4-35B-A3B-HINT4-E2-P4", .kind = .hint2v2_s4d8, .trunk = .hint4v2_s16d16, .section = hint.HINT4_E2_P4_SECTION },
};
const OQ4E_PACK = "Qwen4-35B-A3B-oQ4e-mtp";

test "pack manifests: every pinned pack has the manifest of its revision, and a row in this test" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pins: usize = 0;
    var parts = std.mem.splitSequence(u8, try readFile(a, "quickpack.yaml"), "source: hf://");
    _ = parts.next();
    while (parts.next()) |part| : (pins += 1) {
        const pin = part[0..std.mem.indexOfScalar(u8, part, '\n').?];
        errdefer std.debug.print("pin {s}\n", .{pin});
        const name = pin[std.mem.indexOfScalar(u8, pin, '/').? + 1 .. std.mem.indexOfScalar(u8, pin, '@').?];
        try testing.expect(std.mem.startsWith(u8, try readManifest(a, name), try std.fmt.allocPrint(a, "# {s}\n", .{pin})));
        for (HINT_PACKS) |p| {
            if (std.mem.eql(u8, p.name, name)) break;
        } else try testing.expectEqualStrings(OQ4E_PACK, name);
    }
    try testing.expectEqual(HINT_PACKS.len + 1, pins);
}

test "pack manifests: a published HINT pack loads with the shapes of the test pack" {
    for (HINT_PACKS) |p| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        errdefer std.debug.print("pack {s}\n", .{p.name});
        var small: hint.Model = .{ .vocab = VOCAB, .experts = EXPERTS, .kind = p.kind, .trunk_kind = p.trunk, .quant_section = p.section, .ple_rows = hint.PLE_ROWS };
        const test_pack = try hint.model(a, small);
        var test_idx = emptyIndex(a);
        for (test_pack.entries) |e| try put(&test_idx, a, e.name, e.dtype, e.shape);
        const ours = try plan(a, &test_idx, test_pack.config_json, .hint8);

        small.layers = 40;
        const published_idx = try manifestIndex(a, try readManifest(a, p.name));
        const published = try plan(a, &published_idx, (try hint.model(a, small)).config_json, .hint8);
        try testing.expectEqualStrings(try describeModel(a, &ours.weights), try describeModel(a, &published.weights));

        const w = &published.weights;
        for (w.layers) |*l| for ([_]*const mw.HcTensorBlock{ &l.hc_attn, &l.hc_mlp }) |hc| {
            try expectShape(&.{ 4, 2048 }, hc.hc_norm);
            try expectNormKernelTakes(hc.hc_norm);
        };
        const mtp = &w.mtp.?;
        for ([_]*const mw.HcTensorBlock{ &w.final_mixer, &mtp.hc_attn, &mtp.hc_mlp, &mtp.mixer }) |hc| try expectShape(&.{ 4, 2048 }, hc.hc_norm);
        const ple = &w.layers[1].ple.?;
        for ([_]qs.Tensor{ ple.norm_key, ple.norm_query, ple.norm_conv }) |norm| try expectShape(&.{ 4, 2048 }, norm);
        try expectShape(&.{8192}, mtp.pre_norm_hid);
    }
}

test "pack manifests: the published oQ4e pack is the one of the test table, with both hyper-connection norms as a matrix" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const table = try oq4e.build(a, .{});
    const idx = try manifestIndex(a, try readManifest(a, OQ4E_PACK));
    for (table.tensors) |t| {
        errdefer std.debug.print("tensor {s}\n", .{t.name});
        const published = (idx.get(t.name) orelse return error.TestUnexpectedResult).entry;
        try testing.expectEqualStrings(t.dtype, published.dtype);
        try testing.expectEqualSlices(u64, t.shape, published.shape[0..published.ndim]);
    }
    try testing.expectEqual(table.tensors.len, idx.tensors.count());

    const planned = try plan(a, &idx, table.config_json, .oq4e);
    for (planned.weights.layers) |*l| for ([_]*const mw.HcTensorBlock{ &l.hc_attn, &l.hc_mlp }) |hc| {
        try expectShape(&.{ 4, 2048 }, hc.hc_norm);
        try expectShape(&.{ 4, 2048 }, hc.hc_norm_raw.?);
    };
}
