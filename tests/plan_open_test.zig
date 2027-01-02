// SPDX-License-Identifier: Apache-2.0
//! Red-first unit tests for `planOpen` and weight-header planning invariants
//! (`work/quicksilver-bees/recipes/designs/plan-load-paths.tsv`, P01-P03, P06-P12, P14, P30, P32).

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const layout = @import("oq4e_pack_layout.zig");
const hint_layout = @import("hint_pack_layout.zig");

const mw = qwen4.model_weights;
const ckpt = qwen4.checkpoint_loader;
const exec_mod = qwen4.metal_executor;
const vt_mod = qwen4.vtable;
const M5_ULTRA: mw.ServeLimits = .{ .profile = .{ .arch_size = 'd', .gpu_cores = 80 }, .max_rows = 512 };

const c_env = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    extern "c" fn usleep(usec: c_uint) c_int;
};

const SMALL_SIZE: layout.Size = .{
    .layers = 4,
    .vocab = 512,
    .experts = 8,
    .ple_shards = 1,
    // The 16 heads take 2, 3, 5, .. 53 rows: 381, rounded up to 512.
    .ple_shard_rows = 512,
    .ple_base = 2,
};

/// The arenas of a plan, without the host memory of a cached PLE table.
fn gpuBytes(plan: *const exec_mod.MetalExecutor.OpenPlan) u64 {
    var sum: u64 = 0;
    for ([_]qwen4.memory_plan.Part{ .weights, .ple_table, .slot_state, .scratch, .plain_scratch, .mtp_draft, .drafter, .kept_turn }) |part| sum += plan.memory.bytes(part);
    return sum;
}

fn putHeader(idx: *ckpt.CheckpointIndex, a: std.mem.Allocator, name: []const u8, dtype: []const u8, shape: []const u64) !void {
    var sh: [8]u64 = @splat(0);
    @memcpy(sh[0..shape.len], shape);
    var bytes: u64 = if (std.mem.eql(u8, dtype, "BF16") or std.mem.eql(u8, dtype, "F16"))
        2
    else if (std.mem.eql(u8, dtype, "I64") or std.mem.eql(u8, dtype, "U64"))
        8
    else if (std.mem.eql(u8, dtype, "I8") or std.mem.eql(u8, dtype, "U8"))
        1
    else
        4;
    for (shape) |d| bytes *= d;
    try idx.tensors.put(a, name, .{
        .shard_index = 0,
        .file_offset = 0,
        .entry = .{
            .name = name,
            .dtype = dtype,
            .shape = sh,
            .ndim = @intCast(shape.len),
            .data_start = 0,
            .data_end = bytes,
        },
    });
}

fn indexOf(a: std.mem.Allocator, tensors: anytype) !ckpt.CheckpointIndex {
    var idx: ckpt.CheckpointIndex = .{
        .allocator = a,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .ple_shard_count = 0,
        .has_mtp_tensors = true,
        .has_dflash2_tensors = false,
    };
    for (tensors) |t| try putHeader(&idx, a, t.name, t.dtype, t.shape);
    return idx;
}

fn buildSmallIndex(a: std.mem.Allocator) !struct { idx: ckpt.CheckpointIndex, cfg: qwen4.config.Config, qm: qwen4.config.QuantMap } {
    const pack = try layout.build(a, SMALL_SIZE);
    const idx = try indexOf(a, pack.tensors);
    const cfg = try qwen4.config.parseConfigJson(a, pack.config_json);
    const qm = try qwen4.config.parseQuantConfig(a, pack.config_json);
    return .{ .idx = idx, .cfg = cfg, .qm = qm };
}

test "planOpen P01: F16 plain embed_tokens is accepted in plan mode" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var built = try buildSmallIndex(a);
    _ = built.idx.tensors.remove("language_model.model.embed_tokens.scales");
    _ = built.idx.tensors.remove("language_model.model.embed_tokens.biases");
    try putHeader(&built.idx, a, "language_model.model.embed_tokens.weight", "F16", &.{ SMALL_SIZE.vocab, 2048 });

    const planned = try mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, null);
    try testing.expect(planned > 0);
}

test "planOpen (#146): an oQ4e pack with F16 scales or biases is refused naming the tensor" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{
        "language_model.lm_head.scales",
        "language_model.model.layers.0.linear_attn.in_proj_qkv.biases",
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales",
        "mtp.fc_hidden.scales",
        "language_model.model.embed_tokens.scales",
        "language_model.model.embed_tokens.biases",
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales",
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases",
    }) |key| {
        var built = try buildSmallIndex(a);
        built.idx.tensors.getPtr(key).?.entry.dtype = "F16";
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.UnsupportedSafetensorsDType,
            mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, &r),
        );
        try testing.expect(std.mem.indexOf(u8, r.slice(), key) != null);
        try testing.expect(std.mem.indexOf(u8, r.slice(), "F16") != null);
    }
}

test "planOpen (#146): a Q4-G64 embedding with F16 scales is accepted, because it is dequantized exactly" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var built = try buildSmallIndex(a);
    const base = "language_model.model.embed_tokens";
    try testing.expect(built.qm.overrides.remove(base));
    try putHeader(&built.idx, a, base ++ ".weight", "U32", &.{ SMALL_SIZE.vocab, 2048 / 8 });
    try putHeader(&built.idx, a, base ++ ".scales", "F16", &.{ SMALL_SIZE.vocab, 2048 / 64 });
    try putHeader(&built.idx, a, base ++ ".biases", "F16", &.{ SMALL_SIZE.vocab, 2048 / 64 });

    const planned = try mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, null);
    try testing.expect(planned > 0);
}

test "planOpen (#146): a DFlash2 drafter with F16 scales or biases is refused naming the tensor" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const base = "candidate_selector.hidden_projection";
    for ([_][]const u8{ base ++ ".scales", base ++ ".biases" }) |key| {
        var built = try buildDFlash2Index(a, 2, null);
        try putHeader(&built.idx, a, base ++ ".weight", "U32", &.{ 256, 2048 / 8 });
        try putHeader(&built.idx, a, base ++ ".scales", "BF16", &.{ 256, 2048 / 64 });
        try putHeader(&built.idx, a, base ++ ".biases", "BF16", &.{ 256, 2048 / 64 });
        built.idx.tensors.getPtr(key).?.entry.dtype = "F16";
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.UnsupportedSafetensorsDType,
            qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .oq4e, true, &r),
        );
        try testing.expect(std.mem.indexOf(u8, r.slice(), key) != null);
        try testing.expect(std.mem.indexOf(u8, r.slice(), "F16") != null);
    }
}

test "planOpen P03: F32 in_proj_a and F32 router are refused in plan mode naming the tensor" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Case 1: F32 in_proj_a
    {
        var built = try buildSmallIndex(a);
        const key = "language_model.model.layers.0.linear_attn.in_proj_a.weight";
        try putHeader(&built.idx, a, key, "F32", &.{ 32, 2048 });
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.UnsupportedSafetensorsDType,
            mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, &r),
        );
        try testing.expect(std.mem.indexOf(u8, r.slice(), "in_proj_a") != null);
    }

    // Case 2: F32 router (mlp.gate)
    {
        var built = try buildSmallIndex(a);
        const key = "language_model.model.layers.0.mlp.gate.weight";
        try putHeader(&built.idx, a, key, "F32", &.{ SMALL_SIZE.experts, 2048 });
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.UnsupportedSafetensorsDType,
            mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, &r),
        );
        try testing.expect(std.mem.indexOf(u8, r.slice(), "mlp.gate") != null);
    }
}

test "planOpen P14: plain embed_tokens one row short is refused in plan mode" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var built = try buildSmallIndex(a);
    _ = built.idx.tensors.remove("language_model.model.embed_tokens.scales");
    _ = built.idx.tensors.remove("language_model.model.embed_tokens.biases");
    try putHeader(&built.idx, a, "language_model.model.embed_tokens.weight", "BF16", &.{ SMALL_SIZE.vocab - 1, 2048 });

    var r: mw.Refusal = .{};
    try testing.expectError(
        error.InvalidDimensions,
        mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, &r),
    );
    try testing.expect(std.mem.indexOf(u8, r.slice(), "embed_tokens") != null);
}

test "planOpen #170: a tensor whose shape or type config.json does not allow is refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l0 = "language_model.model.layers.0.";
    const l1 = "language_model.model.layers.1.";
    const Case = struct { name: []const u8, dtype: []const u8 = "BF16", shape: []const u64, err: anyerror = error.InvalidDimensions };
    const cases = [_]Case{
        .{ .name = l0 ++ "attn_hyper_connection.hc_norm.weight", .shape = &.{2048} },
        .{ .name = l0 ++ "attn_hyper_connection.hc_norm.weight", .shape = &.{ 2048, 4 } },
        .{ .name = l0 ++ "linear_attn.dt_bias", .shape = &.{4} },
        .{ .name = l0 ++ "linear_attn.norm.weight", .shape = &.{16} },
        .{ .name = l0 ++ "linear_attn.conv1d.weight", .shape = &.{ 4096, 1, 4 } },
        .{ .name = l1 ++ "ple.norm_key.weight", .shape = &.{2048} },
        .{ .name = "mtp.pre_fc_norm_hidden.weight", .shape = &.{2048} },
        .{ .name = l1 ++ "ple.ple_embedding.ngram_embedding.shards.1.weight", .shape = &.{ 64, 128 }, .err = error.UnsupportedSafetensorsDType },
    };
    for (cases) |c| {
        var built = try buildSmallIndex(a);
        try putHeader(&built.idx, a, c.name, c.dtype, c.shape);
        var r: mw.Refusal = .{};
        try testing.expectError(c.err, mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, &r));
        try testing.expect(std.mem.startsWith(u8, r.slice(), c.name));
    }

    // The matrices of the pack are quantized: change the rows of all three tensors.
    for ([_][]const u8{ "language_model.lm_head", "mtp.layers.0.mlp.shared_expert.gate_proj", l0 ++ "linear_attn.in_proj_b" }) |base| {
        var built = try buildSmallIndex(a);
        for ([_][]const u8{ "weight", "scales", "biases" }) |part| {
            const name = try std.fmt.allocPrint(a, "{s}.{s}", .{ base, part });
            const e = built.idx.get(name).?.entry;
            try putHeader(&built.idx, a, name, e.dtype, &.{ e.shape[0] * 2, e.shape[1] });
        }
        var r: mw.Refusal = .{};
        try testing.expectError(error.InvalidDimensions, mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, &r));
        const site = if (std.mem.eql(u8, base, "language_model.lm_head")) "lm_head" else base;
        try testing.expect(std.mem.startsWith(u8, r.slice(), site));
    }
}

test "planOpen: each tensor in turn missing or with another type or shape: it is unsupported, and the text names its matrix or expert group" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Pack = struct { name: []const u8, idx: ckpt.CheckpointIndex, cfg: ?qwen4.config.Config = null, qm: ?*const qwen4.config.QuantMap = null };
    const oq4e = try buildSmallIndex(a);
    const drafter = try buildDFlash2Index(a, 1, null);
    var packs: std.ArrayList(Pack) = .empty;
    try packs.append(a, .{ .name = "oq4e", .idx = oq4e.idx, .cfg = oq4e.cfg, .qm = &oq4e.qm });
    try packs.append(a, .{ .name = "drafter", .idx = drafter.idx });
    for ([_]hint_layout.Model{
        .{ .experts = 8, .kind = .hint8, .quant_section = HINT8_EXPERTS_SECTION, .ple_rows = 64 },
        .{ .experts = 256, .kind = .hint4l, .quant_section = HINT4L_EXPERTS_SECTION },
        .{ .experts = 256, .kind = .hint4v2_s16d16, .trunk_kind = .hint6v2_s16d16, .quant_section = hint_layout.HINT6_E4_P4_SECTION },
    }) |m| {
        const pack = try hint_layout.model(a, m);
        try packs.append(a, .{ .name = @tagName(m.kind), .idx = try indexOf(a, pack.entries), .cfg = try qwen4.config.parseConfigJson(a, pack.config_json) });
    }

    const Fault = enum { missing, unknown_dtype, other_dtype, scalar, one_dim, zero_dim, twice_last };
    var bad: u32 = 0;
    for (packs.items) |*p| {
        var refused: u32 = 0;
        var names: std.ArrayList([]const u8) = .empty;
        var it = p.idx.tensors.keyIterator();
        while (it.next()) |k| {
            // Layer 1 has every tensor of layers 0 and 2, and the PLE table.
            const again = std.mem.indexOf(u8, k.*, "model.layers.0.") != null or std.mem.indexOf(u8, k.*, "model.layers.2.") != null;
            if (!again) try names.append(a, k.*);
        }
        for (names.items) |name| {
            const good = p.idx.get(name).?.entry;
            for (std.enums.values(Fault)) |fault| {
                var shape: [8]u64 = good.shape;
                var n: usize = good.ndim;
                var dtype = good.dtype;
                switch (fault) {
                    .missing => _ = p.idx.tensors.remove(name),
                    .unknown_dtype => dtype = "I16",
                    .other_dtype => dtype = "I32",
                    .scalar => n = 0,
                    .one_dim => n = 1,
                    .zero_dim => shape[n - 1] = 0,
                    .twice_last => shape[n - 1] *= 2,
                }
                if (fault != .missing) try putHeader(&p.idx, a, name, dtype, shape[0..n]);
                defer putHeader(&p.idx, a, name, good.dtype, good.shape[0..good.ndim]) catch unreachable;
                var r: mw.Refusal = .{};
                const result = if (p.cfg) |cfg|
                    mw.planServableWeights(testing.allocator, &p.idx, cfg, if (p.qm != null) .oq4e else .hint8, p.qm, M5_ULTRA, &r)
                else if (qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &p.idx, drafter.cfg, .hint8, true, &r)) |meta| meta.arena_bytes else |err| err;
                const err = if (result) |_| continue else |e| e;
                refused += 1;
                const experts = ".mlp.experts";
                const want = if (std.mem.indexOf(u8, name, experts)) |at|
                    name[0 .. at + experts.len]
                else if (fault == .missing and std.mem.endsWith(u8, name, ".switch_mlp.gate_proj.weight"))
                    // Without it the loader looks for the other layout of the experts.
                    "mlp.experts.gate_up_proj"
                else if (fault == .missing and std.mem.endsWith(u8, name, "lm_head.weight"))
                    // The pack may have it under three names. The text has the last one.
                    "lm_head.weight"
                else
                    name[0 .. std.mem.lastIndexOfScalar(u8, name, '.') orelse name.len];
                const verdict = vt_mod.verdictFromOpenError(err, &r);
                if (std.mem.indexOf(u8, verdict.whySlice(), want) != null and verdict.code == .unsupported) continue;
                bad += 1;
                std.debug.print("{s} {s} {s}: {s} {s} '{s}'\n", .{ p.name, @tagName(fault), name, @errorName(err), @tagName(verdict.code), verdict.whySlice() });
            }
        }
        try testing.expect(refused > 100);
    }
    try testing.expectEqual(@as(u32, 0), bad);
}

test "planOpen #170: a PLE table with parts 0, 1 and 3 is refused and names part 2" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const parts = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.";
    for ([_]bool{ true, false }) |affine| {
        var built = try buildSmallIndex(a);
        const layer = "language_model.model.layers.1";
        const kind = if (affine) "shards." else "shard_";
        if (!affine) for ([_][]const u8{ "weight", "scales", "biases" }) |f| {
            _ = built.idx.tensors.remove(try std.fmt.allocPrint(a, parts ++ "shards.0.{s}", .{f}));
        };
        for ([_]u32{ 0, 1, 3 }) |p| {
            const base = try std.fmt.allocPrint(a, parts ++ "{s}{d}.", .{ kind, p });
            if (affine) {
                try putHeader(&built.idx, a, try std.fmt.allocPrint(a, "{s}weight", .{base}), "U32", &.{ 64, 16 });
                try putHeader(&built.idx, a, try std.fmt.allocPrint(a, "{s}scales", .{base}), "BF16", &.{ 64, 4 });
                try putHeader(&built.idx, a, try std.fmt.allocPrint(a, "{s}biases", .{base}), "BF16", &.{ 64, 4 });
            } else {
                try putHeader(&built.idx, a, try std.fmt.allocPrint(a, "{s}weight", .{base}), "BF16", &.{ 64, 128 });
            }
        }
        const missing = try std.fmt.allocPrint(a, parts ++ "{s}2.weight", .{kind});
        var r: mw.Refusal = .{};
        try testing.expectError(error.TensorNotFound, qwen4.metal_weights.planWrappedPleTableAnyWithRefusal(&built.idx, layer, &r));
        try testing.expect(std.mem.startsWith(u8, r.slice(), missing));
        try testing.expectError(error.TensorNotFound, qwen4.metal_weights.collectPleDiskLayout(testing.allocator, &built.idx, layer));
    }
}

test "planOpen: a later PLE part with 0 rows is refused by name, before any weight is read" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var built = try buildSmallIndex(a);
    const layer = "language_model.model.layers.1";
    const parts = layer ++ ".ple.ple_embedding.ngram_embedding.";
    for ([_][]const u8{ "weight", "scales", "biases" }) |f| {
        _ = built.idx.tensors.remove(try std.fmt.allocPrint(a, parts ++ "shards.0.{s}", .{f}));
    }
    try putHeader(&built.idx, a, parts ++ "shard_0.weight", "BF16", &.{ 64, 128 });
    try putHeader(&built.idx, a, parts ++ "shard_1.weight", "BF16", &.{ 0, 128 });
    var r: mw.Refusal = .{};
    try testing.expectError(error.ByteLengthMismatch, qwen4.metal_weights.planWrappedPleTableAnyWithRefusal(&built.idx, layer, &r));
    try testing.expectEqualStrings(parts ++ "shard_1.weight: this part of the PLE table has 0 rows", r.slice());
}

test "planOpen: the hash tensors of a pack are read and checked against the table before the weights" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try writeHint8WithPleHeaderDir(a, tmp.dir, io, "", .{ .count = 1, .rows_per_shard = 1600 });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"model.safetensors\",\"b\":\"hash.safetensors\"}}" });
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
    // The hash of config.json needs 160 million rows. The tensors of the pack replace it.
    const from_config = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, 3, 8, 10_000_000, 512, 1234, 0, cfg.ngram_eos);
    const key = "model.language_model.layers.1.ple.ple_embedding.";
    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var host_ctx: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&host_ctx), .log = NoopHost.log, .wake = NoopHost.wake };
    for ([_]struct { rows_per_head: i64, why: []const u8 }{
        .{ .rows_per_head = 100, .why = "" },
        .{ .rows_per_head = 101, .why = "PLE hash head 15 needs 1601 table rows, but the table has 1600" },
        .{ .rows_per_head = 0, .why = "head 0 has size 0 and offset 0" },
    }) |case| {
        errdefer std.debug.print("rows_per_head={d}\n", .{case.rows_per_head});
        var values: [2][16]i64 = undefined;
        for (&values[0], 0..) |*offset, head| offset.* = @as(i64, @intCast(head)) * 100;
        @memset(&values[1], case.rows_per_head);
        const header = try hint_layout.header(a, &.{
            .{ .name = key ++ "ngram_heads_offsets", .dtype = "I64", .shape = &.{16} },
            .{ .name = key ++ "ngram_heads_vocab_sizes", .dtype = "I64", .shape = &.{16} },
        });
        const data = try std.mem.concat(a, u8, &.{ header, std.mem.asBytes(&values) });
        try tmp.dir.writeFile(io, .{ .sub_path = "hash.safetensors", .data = data });
        const request: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(cfg_json),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\"}"),
            .host = &host,
        };
        var bytes: u64 = 0;
        const sized = vt_mod.loadVtableV3().load_bytes.?(&request, &bytes);
        try testing.expectEqual(case.why.len == 0, sized.isOk());
        try testing.expect(std.mem.indexOf(u8, sized.whySlice(), case.why) != null);

        var r: mw.Refusal = .{};
        if (exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 4096, 512, 1, 0, &from_config, null, true, null, &r)) |opened| {
            var plan = opened;
            defer plan.deinit();
            try testing.expectEqualStrings("", case.why);
            try testing.expectEqualSlices(i64, &values[0], plan.ple_ngram.?.offsets[0..16]);
            try testing.expectEqualSlices(i64, &values[1], plan.ple_ngram.?.vocab[0..16]);
        } else |err| {
            try testing.expectEqual(error.InvalidPleHashOverride, err);
            errdefer std.debug.print("refusal: {s}\n", .{r.slice()});
            try testing.expect(case.why.len > 0 and std.mem.indexOf(u8, r.slice(), case.why) != null);
        }
    }
}

test "planOpen P32: PLE tensors present when config has_ple=false is refused in plan mode" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var built = try buildSmallIndex(a);
    built.cfg.has_ple = false;
    built.cfg.ple_layer_idx = null;

    var r: mw.Refusal = .{};
    try testing.expectError(
        error.UnexpectedPleTensors,
        mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, &r),
    );
    try testing.expect(std.mem.indexOf(u8, r.slice(), "ple_layer_ids") != null);
}

test "planOpen: an optional part is there completely or not at all, and PLE is on the layer config.json names" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l1 = "language_model.model.layers.1.ple.";
    const l2 = "language_model.model.layers.2.ple.";
    const Case = struct {
        /// Every tensor whose name starts with this is removed.
        remove: []const u8 = "",
        add: []const u8 = "",
        ple_layer: u32 = 1,
        err: ?anyerror,
        named: []const u8 = "",
    };
    var failed: u32 = 0;
    for ([_]Case{
        .{ .err = null },
        .{ .remove = l1 ++ "key_proj.", .err = error.TensorNotFound, .named = l1 ++ "key_proj.weight" },
        .{ .remove = l1 ++ "value_proj.", .err = error.TensorNotFound, .named = l1 ++ "value_proj.weight" },
        .{ .remove = l1 ++ "norm_conv.", .err = error.TensorNotFound, .named = l1 ++ "norm_conv.weight" },
        .{ .remove = l1 ++ "conv1d.", .err = error.TensorNotFound, .named = l1 ++ "conv1d.weight" },
        .{ .add = l2 ++ "norm_key.weight", .err = error.UnexpectedPleTensors, .named = l2 ++ "norm_key.weight" },
        .{ .ple_layer = 2, .err = error.UnexpectedPleTensors, .named = l1 },
        .{ .remove = "mtp.fc_hidden.", .err = error.TensorNotFound, .named = "mtp.fc_hidden.weight" },
        .{ .remove = "mtp.pre_fc_norm_hidden.", .err = error.TensorNotFound, .named = "mtp.pre_fc_norm_hidden.weight" },
        // A pack without the drafter is served without it, also when config.json still names it.
        .{ .remove = "mtp.", .err = null },
    }) |c| {
        var built = try buildSmallIndex(a);
        built.cfg.ple_layer_idx = c.ple_layer;
        if (c.remove.len > 0) {
            var names: std.ArrayList([]const u8) = .empty;
            var it = built.idx.tensors.keyIterator();
            while (it.next()) |k| if (std.mem.startsWith(u8, k.*, c.remove)) try names.append(a, k.*);
            try testing.expect(names.items.len > 0);
            for (names.items) |n| _ = built.idx.tensors.remove(n);
        }
        if (c.add.len > 0) try putHeader(&built.idx, a, c.add, "BF16", &.{8192});

        var r: mw.Refusal = .{};
        const got: ?anyerror = if (mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, &r)) |_| null else |err| err;
        if (!std.meta.eql(got, c.err) or std.mem.indexOf(u8, r.slice(), c.named) == null) {
            std.debug.print("PARTS remove='{s}' add='{s}' ple_layer={d}: got {any}, want {any}, refusal '{s}'\n", .{ c.remove, c.add, c.ple_layer, got, c.err, r.slice() });
            failed += 1;
        }
    }
    try testing.expectEqual(@as(u32, 0), failed);
}

test "planOpen: a pack without the MTP drafter that its config.json names gets one line at open" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var built = try buildSmallIndex(a);
    const Line = struct {
        fn get(b: anytype, cfg: qwen4.config.Config) !?[]const u8 {
            var planned = try mw.planServableWeightsDetailed(testing.allocator, &b.idx, cfg, .oq4e, &b.qm, M5_ULTRA, .{});
            defer planned.deinit();
            return mw.missingMtpLine(&planned.weights, cfg);
        }
    };
    try testing.expect(try Line.get(&built, built.cfg) == null);

    var names: std.ArrayList([]const u8) = .empty;
    var it = built.idx.tensors.keyIterator();
    while (it.next()) |k| if (std.mem.startsWith(u8, k.*, "mtp.")) try names.append(a, k.*);
    for (names.items) |n| _ = built.idx.tensors.remove(n);
    const line = try Line.get(&built, built.cfg) orelse return error.TestExpectedLine;
    try testing.expect(std.mem.indexOf(u8, line, "no mtp.* tensors") != null);

    var no_mtp = built.cfg;
    no_mtp.num_nextn_predict_layers = 0;
    try testing.expect(try Line.get(&built, no_mtp) == null);
}

fn buildDFlash2Index(a: std.mem.Allocator, num_layers: u32, omit_key: ?[]const u8) !struct { idx: ckpt.CheckpointIndex, cfg: qwen4.drafter_dflash2.DFlash2Config } {
    const cfg = qwen4.drafter_dflash2.withServedSizes(.{ .num_hidden_layers = num_layers, .vocab_size = 512, .conv_kernel_size = 0 });
    var idx: ckpt.CheckpointIndex = .{
        .allocator = a,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .ple_shard_count = 0,
        .has_mtp_tensors = false,
        .has_dflash2_tensors = true,
    };
    const maybePut = struct {
        fn run(ix: *ckpt.CheckpointIndex, al: std.mem.Allocator, omit: ?[]const u8, name: []const u8, shape: []const u64) !void {
            if (omit) |o| if (std.mem.eql(u8, o, name)) return;
            try putHeader(ix, al, name, "BF16", shape);
        }
    }.run;
    try maybePut(&idx, a, omit_key, "fc.weight", &.{ 2048, 10240 });
    try maybePut(&idx, a, omit_key, "hidden_norm.weight", &.{2048});
    try maybePut(&idx, a, omit_key, "norm.weight", &.{2048});
    for (0..num_layers) |li| {
        try maybePut(&idx, a, omit_key, try std.fmt.allocPrint(a, "layers.{d}.input_layernorm.weight", .{li}), &.{2048});
        try maybePut(&idx, a, omit_key, try std.fmt.allocPrint(a, "layers.{d}.post_attention_layernorm.weight", .{li}), &.{2048});
        try maybePut(&idx, a, omit_key, try std.fmt.allocPrint(a, "layers.{d}.self_attn.q_proj.weight", .{li}), &.{ 2048, 2048 });
        try maybePut(&idx, a, omit_key, try std.fmt.allocPrint(a, "layers.{d}.self_attn.k_proj.weight", .{li}), &.{ 256, 2048 });
        try maybePut(&idx, a, omit_key, try std.fmt.allocPrint(a, "layers.{d}.self_attn.v_proj.weight", .{li}), &.{ 256, 2048 });
        try maybePut(&idx, a, omit_key, try std.fmt.allocPrint(a, "layers.{d}.self_attn.o_proj.weight", .{li}), &.{ 2048, 2048 });
        try maybePut(&idx, a, omit_key, try std.fmt.allocPrint(a, "layers.{d}.self_attn.q_norm.weight", .{li}), &.{128});
        try maybePut(&idx, a, omit_key, try std.fmt.allocPrint(a, "layers.{d}.self_attn.k_norm.weight", .{li}), &.{128});
        try maybePut(&idx, a, omit_key, try std.fmt.allocPrint(a, "layers.{d}.mlp.gate_proj.weight", .{li}), &.{ 6144, 2048 });
        try maybePut(&idx, a, omit_key, try std.fmt.allocPrint(a, "layers.{d}.mlp.up_proj.weight", .{li}), &.{ 6144, 2048 });
        try maybePut(&idx, a, omit_key, try std.fmt.allocPrint(a, "layers.{d}.mlp.down_proj.weight", .{li}), &.{ 2048, 6144 });
    }
    try maybePut(&idx, a, omit_key, "candidate_selector.hidden_projection.weight", &.{ 256, 2048 });
    try maybePut(&idx, a, omit_key, "candidate_selector.predecessor_codebook", &.{ 512, 256 });
    try maybePut(&idx, a, omit_key, "candidate_selector.successor_codebook", &.{ 512, 256 });
    return .{ .idx = idx, .cfg = cfg };
}

test "planOpen P02: 15-layer DFlash2 drafter plans all 136 Q4 jobs with exact queue accounting" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const built = try buildDFlash2Index(a, 15, null);

    const meta = try qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true, null);
    try testing.expect(meta.all_q4);
    try testing.expectEqual(@as(u32, 1 + 9 * 15), meta.q4_job_count);
    try testing.expect(meta.exact_bytes > 0);
    try testing.expect(meta.arena_bytes >= meta.exact_bytes);
}

test "planOpen P08: I32 PLE hash override header is refused before any weight read" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var built = try buildSmallIndex(a);
    const key = "language_model.model.layers.2.ple.ple_embedding.ngram_heads_offsets";
    try putHeader(&built.idx, a, key, "I32", &.{16});

    var r: mw.Refusal = .{};
    try testing.expectError(
        error.InvalidPleHashOverride,
        mw.validatePleHashOverride(&built.idx, "language_model.model.layers.2", 3, 16, &r),
    );
    try testing.expect(std.mem.indexOf(u8, r.slice(), "ngram_heads_offsets") != null);
}

test "planOpen P12: DFlash2 wrong geometry (hidden=1024) and missing tensor are refused at plan" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Case 1: hidden_size=1024
    {
        var built = try buildDFlash2Index(a, 2, null);
        built.cfg.hidden_size = 1024;
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.UnsupportedDFlash2Geometry,
            qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true, &r),
        );
        try testing.expect(std.mem.indexOf(u8, r.slice(), "hidden=1024") != null);
    }

    // Case 2: missing required tensor
    {
        const built = try buildDFlash2Index(a, 2, "layers.1.mlp.down_proj.weight");
        try testing.expectError(
            error.TensorNotFound,
            qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true, null),
        );
    }

    // Case 3: drafter without candidate_selector (`selector_rank = 0`) is refused at plan with a clear message.
    {
        var built = try buildDFlash2Index(a, 2, null);
        built.cfg.selector_rank = 0;
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.UnsupportedDFlash2Geometry,
            qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true, &r),
        );
        try testing.expect(std.mem.indexOf(u8, r.slice(), "candidate_selector") != null);
    }

    // Case 4: missing candidate_selector codebook tensor is refused at plan.
    {
        const built = try buildDFlash2Index(a, 2, "candidate_selector.predecessor_codebook");
        try testing.expectError(
            error.TensorNotFound,
            qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true, null),
        );
    }

    // Case 5: tensors that config.json does not name (a layer too many, convolutions with kernel size 0).
    for ([_][]const u8{ "layers.2.mlp.down_proj.weight", "layers.1.mlp_conv.base_kernel" }) |name| {
        var built = try buildDFlash2Index(a, 2, null);
        try putHeader(&built.idx, a, name, "BF16", &.{ 2048, 6144 });
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.UnsupportedDFlash2Geometry,
            qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true, &r),
        );
        try testing.expect(std.mem.indexOf(u8, r.slice(), name) != null);
    }
}

test "DFlash2: every setting of config.json is used, or refused at open when no kernel applies it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Config = qwen4.drafter_dflash2.DFlash2Config;

    // The kernels, the buffers or the checks against the model read these fields.
    const used = [_][]const u8{
        "vocab_size",        "num_hidden_layers", "sliding_window", "block_size",       "mask_token_id", "target_layer_ids",
        "num_target_layers", "rms_norm_eps",     "rope_theta",     "in_dflash_config",
    };
    // The kernels have one value of these fields. The refusal names the field.
    const refused = [_]struct { field: []const u8, json: []const u8, says: []const u8 }{
        .{ .field = "hidden_size", .json = "\"hidden_size\":1024", .says = "hidden=1024" },
        .{ .field = "num_attention_heads", .json = "\"num_attention_heads\":8", .says = "hq=8" },
        .{ .field = "num_key_value_heads", .json = "\"num_key_value_heads\":4", .says = "hkv=4" },
        .{ .field = "head_dim", .json = "\"head_dim\":64", .says = "hd=64" },
        .{ .field = "intermediate_size", .json = "\"intermediate_size\":4096", .says = "inter=4096" },
        .{ .field = "is_causal", .json = "\"is_causal\":false", .says = "causal=false" },
        .{ .field = "selector_rank", .json = "\"selector_rank\":128", .says = "selector_rank=128" },
        .{ .field = "conv_kernel_size", .json = "\"conv_kernel_size\":3", .says = "conv_kernel_size=3" },
        .{ .field = "conv_group_size", .json = "\"conv_group_size\":32", .says = "conv_group_size=32" },
        .{ .field = "rope_traditional", .json = "\"rope_is_neox_style\":false", .says = "rope_is_neox_style" },
        .{ .field = "has_no_rope_layers", .json = "\"no_rope_layers\":[0]", .says = "no_rope_layers" },
        .{ .field = "has_no_rope_layers", .json = "\"dflash_config\":{\"no_rope_layers\":[1,3]}", .says = "no_rope_layers" },
        .{ .field = "output_multiplier", .json = "\"output_multiplier\":2.0", .says = "output_multiplier" },
        .{ .field = "logit_softcap", .json = "\"final_logit_softcapping\":30.0", .says = "final_logit_softcapping" },
        .{ .field = "selector_top_k", .json = "\"selector_top_k\":17", .says = "selector_top_k" },
        .{ .field = "selector_top_k", .json = "\"selector_top_k\":0", .says = "selector_top_k" },
    };
    for (comptime std.meta.fieldNames(Config)) |name| {
        errdefer std.debug.print("{s} must be in exactly one of the two lists\n", .{name});
        var in_used: u32 = 0;
        for (used) |u| in_used += @intFromBool(std.mem.eql(u8, u, name));
        var in_refused: u32 = 0;
        for (refused) |r| in_refused |= @intFromBool(std.mem.eql(u8, r.field, name));
        try testing.expectEqual(@as(u32, 1), in_used + in_refused);
    }

    var r: mw.Refusal = .{};
    try qwen4.drafter_dflash2.validateGeometry(try Config.parseFromJson(a, "{\"rope_is_neox_style\":true,\"no_rope_layers\":[],\"output_multiplier\":1.0,\"final_logit_softcapping\":null,\"selector_top_k\":16}", &r), null);
    try qwen4.drafter_dflash2.validateGeometry(try Config.parseFromJson(a, "{\"dflash_config\":{\"no_rope_layers\":null}}", &r), null);
    var opened: u32 = 0;
    for (refused) |c| {
        const cfg = try Config.parseFromJson(a, try std.fmt.allocPrint(a, "{{{s}}}", .{c.json}), &r);
        r = .{};
        if (qwen4.drafter_dflash2.validateGeometry(cfg, &r)) |_| {
            std.debug.print("opens with {s}\n", .{c.json});
            opened += 1;
        } else |err| {
            try testing.expectEqual(error.UnsupportedDFlash2Geometry, err);
            errdefer std.debug.print("{s}: '{s}'\n", .{ c.json, r.slice() });
            try testing.expect(std.mem.indexOf(u8, r.slice(), c.says) != null);
        }
    }
    for ([_][]const u8{ "{\"rope_is_neox_style\":\"false\"}", "{\"is_causal\":0}", "{\"no_rope_layers\":0}", "{\"no_rope_layers\":[\"0\"]}", "{\"dflash_config\":{\"no_rope_layers\":[-1]}}" }) |json| {
        if (Config.parseFromJson(a, json, &r)) |_| {
            std.debug.print("opens with {s}\n", .{json});
            opened += 1;
        } else |err| try testing.expectEqual(error.ConfigRefused, err);
    }

    // A drafter that does not know every token of the model.
    var built = try buildDFlash2Index(a, 1, null);
    built.cfg.vocab_size = 513;
    r = .{};
    if (qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true, &r)) |_| {
        std.debug.print("opens with a codebook of 512 rows for 513 tokens\n", .{});
        opened += 1;
    } else |err| {
        try testing.expectEqual(error.InvalidDFlash2Codebook, err);
        try testing.expect(std.mem.indexOf(u8, r.slice(), "predecessor_codebook has 512 rows") != null);
    }
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try writeDFlash2HeaderDir(a, tmp.dir, io, 2048, 2, null);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    for ([_]struct { trunk_vocab: u32, ok: bool }{ .{ .trunk_vocab = 512, .ok = true }, .{ .trunk_vocab = 513, .ok = false } }) |c| {
        r = .{};
        var result = qwen4.drafter_dflash2.planFromDir(testing.allocator, dir, .hint8, true, 40, c.trunk_vocab, 0, &r);
        defer if (result) |*planned| planned.index.deinit() else |_| {};
        if (c.ok) {
            _ = try result;
        } else if (result) |_| {
            std.debug.print("opens with vocab_size 512 for a model with 513\n", .{});
            opened += 1;
        } else |err| {
            try testing.expectEqual(error.ConfigRefused, err);
            try testing.expectEqualStrings("config.json: vocab_size is 512, it must be at least 513, the vocabulary of the model", r.slice());
        }
    }
    try testing.expectEqual(@as(u32, 0), opened);
}

test "DFlash2 (#44): a tensor whose shape does not match config.json is refused at plan" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { name: []const u8, shape: []const u64 }{
        .{ .name = "fc.weight", .shape = &.{ 2048, 8192 } },
        .{ .name = "hidden_norm.weight", .shape = &.{1024} },
        .{ .name = "norm.weight", .shape = &.{ 2048, 1 } },
        .{ .name = "layers.1.input_layernorm.weight", .shape = &.{2047} },
        .{ .name = "layers.1.post_attention_layernorm.weight", .shape = &.{4096} },
        .{ .name = "layers.1.self_attn.q_proj.weight", .shape = &.{ 1024, 2048 } },
        .{ .name = "layers.1.self_attn.k_proj.weight", .shape = &.{ 128, 2048 } },
        .{ .name = "layers.1.self_attn.v_proj.weight", .shape = &.{ 128, 2048 } },
        .{ .name = "layers.1.self_attn.o_proj.weight", .shape = &.{ 2048, 4096 } },
        .{ .name = "layers.1.self_attn.q_norm.weight", .shape = &.{64} },
        .{ .name = "layers.1.self_attn.k_norm.weight", .shape = &.{256} },
        .{ .name = "layers.1.mlp.gate_proj.weight", .shape = &.{ 4096, 2048 } },
        .{ .name = "layers.1.mlp.up_proj.weight", .shape = &.{ 4096, 2048 } },
        .{ .name = "layers.1.mlp.down_proj.weight", .shape = &.{ 2048, 4096 } },
    };
    for (cases) |c| {
        var built = try buildDFlash2Index(a, 2, null);
        try putHeader(&built.idx, a, c.name, "BF16", c.shape);
        var r: mw.Refusal = .{};
        errdefer std.debug.print("{s}\n", .{c.name});
        try testing.expectError(
            error.UnsupportedDFlash2Geometry,
            qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true, &r),
        );
        try testing.expect(std.mem.indexOf(u8, r.slice(), c.name) != null);
    }

    // Both spellings of the convolution tensors are loaded, so both are checked.
    for ([_][2][]const u8{
        .{ "base_kernel", "kernel_projection.weight" },
        .{ "weight", "gate_proj.weight" },
    }) |names| {
        for ([_]struct { base: []const u64, proj: []const u64, ok: bool }{
            .{ .base = &.{ 2, 2, 2048 }, .proj = &.{ 512, 2048 }, .ok = true },
            .{ .base = &.{ 2, 3, 2048 }, .proj = &.{ 512, 2048 }, .ok = false },
            .{ .base = &.{ 2, 2, 2048 }, .proj = &.{ 64, 2048 }, .ok = false },
        }) |c| {
            var built = try buildDFlash2Index(a, 1, null);
            built.cfg.conv_kernel_size = 2;
            for ([_][]const u8{ "attention_conv", "mlp_conv" }) |conv| {
                try putHeader(&built.idx, a, try std.fmt.allocPrint(a, "layers.0.{s}.{s}", .{ conv, names[0] }), "BF16", c.base);
                try putHeader(&built.idx, a, try std.fmt.allocPrint(a, "layers.0.{s}.{s}", .{ conv, names[1] }), "BF16", c.proj);
            }
            errdefer std.debug.print("{s} {any} {any}\n", .{ names[0], c.base, c.proj });
            const result = qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true, null);
            if (c.ok) _ = try result else try testing.expectError(error.UnsupportedDFlash2Geometry, result);
        }
    }

    // Tensors that match config.json, but a convolution that the kernels do not have.
    var opened: u32 = 0;
    for ([_][2]u32{ .{ 2, 15 }, .{ 2, 32 }, .{ 3, 16 }, .{ 2, 0 } }) |c| {
        const ks, const gs = c;
        var built = try buildDFlash2Index(a, 1, null);
        built.cfg.conv_kernel_size = ks;
        built.cfg.conv_group_size = gs;
        const groups: u64 = if (gs > 0) 2048 / gs else 0;
        for ([_][]const u8{ "attention_conv", "mlp_conv" }) |conv| {
            try putHeader(&built.idx, a, try std.fmt.allocPrint(a, "layers.0.{s}.base_kernel", .{conv}), "BF16", try a.dupe(u64, &.{ 2, ks, 2048 }));
            try putHeader(&built.idx, a, try std.fmt.allocPrint(a, "layers.0.{s}.kernel_projection.weight", .{conv}), "BF16", try a.dupe(u64, &.{ 2 * ks * groups, 2048 }));
        }
        var r: mw.Refusal = .{};
        const result = qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true, &r);
        if (std.mem.indexOf(u8, r.slice(), "conv_group_size") == null) {
            std.debug.print("CONV ks={d} gs={d}: got {any}, refusal '{s}'\n", .{ ks, gs, if (result) |_| null else |err| @as(?anyerror, err), r.slice() });
            opened += 1;
        } else try testing.expectError(error.UnsupportedDFlash2Geometry, result);
    }
    try testing.expectEqual(@as(u32, 0), opened);

    const base = "{\"hidden_size\":2048,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":128";
    var unused: mw.Refusal = .{};
    for ([_][]const u8{
        ",\"num_hidden_layers\":4294967295",
        ",\"selector_rank\":4294967295",
        ",\"conv_kernel_size\":4294967295",
        ",\"sliding_window\":4294967295",
        ",\"block_size\":4294967295",
        ",\"rms_norm_eps\":0",
        ",\"rope_theta\":1e300",
        ",\"output_multiplier\":1e300",
        ",\"final_logit_softcapping\":-1",
    }) |extra| {
        const json = try std.mem.concat(a, u8, &.{ base, extra, "}" });
        errdefer std.debug.print("{s}\n", .{json});
        try testing.expectError(error.ConfigRefused, qwen4.drafter_dflash2.DFlash2Config.parseFromJson(a, json, &unused));
    }
    _ = try qwen4.drafter_dflash2.DFlash2Config.parseFromJson(a, base ++ "}", &unused);
}

const HdrEntry = hint_layout.Entry;

/// Writes a valid SafeTensors header. The payload has its full length but is a hole in the file, so
/// it takes no disk space. A weight that is read by accident is zero.
/// If `entries` contains the published I64 PLE hash override tensors and `dir/config.json` parses
/// as a PLE model, fills only those 280 bytes with the valid `NgramHash` arrays matching `config.json`.
fn writeHeaderOnlySafetensors(a: std.mem.Allocator, dir: std.Io.Dir, io: std.Io, filename: []const u8, entries: []const HdrEntry) !void {
    const hdr = try hint_layout.header(a, entries);
    defer a.free(hdr);
    var len: u64 = hdr.len;
    var has_ple_hash = false;
    for (entries) |e| {
        len += hint_layout.byteLen(e);
        if (std.mem.eql(u8, e.dtype, "I64") and std.mem.indexOf(u8, e.name, "ple_embedding.") != null) {
            has_ple_hash = true;
        }
    }
    try dir.writeFile(io, .{ .sub_path = filename, .data = hdr });
    var file = try dir.openFile(io, filename, .{ .mode = .read_write });
    defer file.close(io);
    try file.setLength(io, len);
    if (has_ple_hash) {
        if (dir.readFileAlloc(io, "config.json", a, .limited(256 * 1024))) |cfg_json| {
            defer a.free(cfg_json);
            if (qwen4.config.parseConfigJson(a, cfg_json)) |cfg| {
                if (cfg.has_ple) {
                    if (qwen4.ple_hash.NgramHash.init(
                        cfg.vocab_size,
                        cfg.ple.ngram_size,
                        cfg.ple.heads_per_ngram,
                        cfg.ple.ngram_vocab_size_base,
                        cfg.ple.divisible_by,
                        cfg.ple.seed,
                        0,
                        cfg.ngram_eos,
                    )) |nh| {
                        var off: u64 = hdr.len;
                        for (entries) |e| {
                            const n = hint_layout.byteLen(e);
                            if (std.mem.eql(u8, e.dtype, "I64")) {
                                if (std.mem.endsWith(u8, e.name, "layer_multipliers") and n == nh.ngram_size * 8) {
                                    try file.writePositionalAll(io, std.mem.sliceAsBytes(nh.multipliers[0..nh.ngram_size]), off);
                                } else if (std.mem.endsWith(u8, e.name, "ngram_heads_offsets") and n == nh.n_heads * 8) {
                                    try file.writePositionalAll(io, std.mem.sliceAsBytes(nh.offsets[0..nh.n_heads]), off);
                                } else if (std.mem.endsWith(u8, e.name, "ngram_heads_vocab_sizes") and n == nh.n_heads * 8) {
                                    try file.writePositionalAll(io, std.mem.sliceAsBytes(nh.vocab[0..nh.n_heads]), off);
                                }
                            }
                            off += n;
                        }
                    } else |_| {}
                }
            } else |_| {}
        } else |_| {}
    }
}

fn writeOq4eHeaderDir(a: std.mem.Allocator, dir: std.Io.Dir, io: std.Io, opts: struct {
    omit_ple_table: bool = false,
    omit_ple_key: bool = false,
    bad_ple_hash_i32: bool = false,
    /// With `omit_ple_table`: the scale of the table stays in the checkpoint.
    keep_ple_scale: bool = false,
    bf16: bool = false,
}) ![]const u8 {
    var size = SMALL_SIZE;
    size.bf16 = opts.bf16;
    const pack = try layout.build(a, size);
    var entries: std.ArrayList(HdrEntry) = .empty;
    for (pack.tensors) |t| {
        if (opts.omit_ple_table and std.mem.indexOf(u8, t.name, ".ple.ple_embedding.") != null and
            !(opts.keep_ple_scale and std.mem.endsWith(u8, t.name, ".weight_scale"))) continue;
        if (opts.omit_ple_key and std.mem.indexOf(u8, t.name, ".ple.key_proj.") != null) continue;
        if (opts.bad_ple_hash_i32 and std.mem.endsWith(u8, t.name, ".ngram_heads_offsets")) {
            try entries.append(a, .{ .name = t.name, .dtype = "I32", .shape = t.shape });
            continue;
        }
        // Their values would be zeros. Without them the hash comes from config.json.
        if (std.mem.eql(u8, t.dtype, "I64")) continue;
        try entries.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape });
    }
    // The norm convention is given, because the header-only shard has no norm weights to read.
    const model_type = "{\"model_type\":\"qwen4_moe\",";
    try testing.expect(std.mem.startsWith(u8, pack.config_json, model_type));
    const cfg_json = try std.mem.concat(a, u8, &.{ model_type, "\"norm_convention\":\"delta\",", pack.config_json[model_type.len..] });
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    try writeHeaderOnlySafetensors(a, dir, io, "model.safetensors", entries.items);
    return cfg_json;
}

fn appendHint8Mat(a: std.mem.Allocator, entries: *std.ArrayList(HdrEntry), base: []const u8, n: u64, k: u64) !void {
    var l: hint_layout.List = .{ .a = a, .items = entries.* };
    defer entries.* = l.items;
    try l.hint8(base, n, k);
}

fn appendHcHint8(a: std.mem.Allocator, entries: *std.ArrayList(HdrEntry), base: []const u8, with_inject: bool) !void {
    var l: hint_layout.List = .{ .a = a, .items = entries.* };
    defer entries.* = l.items;
    try l.hyperConnection(base, with_inject);
}

const SynthExpertKind = hint_layout.ExpertKind;

fn writeVerifyReadyHint4lHeaderDir(a: std.mem.Allocator, dir: std.Io.Dir, io: std.Io) ![]const u8 {
    return writeVerifyReadyHint4lHeaderDirOpts(a, dir, io, false, 8);
}

fn writeVerifyReadyHint4lHeaderDirOpts(a: std.mem.Allocator, dir: std.Io.Dir, io: std.Io, with_ple: bool, comptime num_experts: u64) ![]const u8 {
    return writeHintHeaderDir(a, dir, io, num_experts, HINT8_EXPERTS_SECTION, .hint8, .{}, with_ple);
}

const HINT8_EXPERTS_SECTION = hint_layout.HINT8_SECTION;
const HINT4L_EXPERTS_SECTION = hint_layout.HINT4L_SECTION;

test "planOpen: a HINT4L pack that no MoE step can run is refused at open and says why" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    for ([_]?[]const u8{ null, "num_experts 256" }) |expected| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const json = if (expected != null)
            try writeVerifyReadyHintHeaderDirCustom(a, tmp.dir, io, 8, HINT4L_EXPERTS_SECTION, .hint4l)
        else
            try writeVerifyReadyHintHeaderDirCustom(a, tmp.dir, io, 256, HINT4L_EXPERTS_SECTION, .hint4l);
        const cfg = try qwen4.config.parseConfigJson(a, json);
        var r: mw.Refusal = .{};
        if (exec_mod.MetalExecutor.planOpen(testing.allocator, try tmp.dir.realPathFileAlloc(io, ".", a), cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &r)) |opened| {
            var plan = opened;
            plan.deinit();
            try testing.expect(expected == null);
        } else |err| {
            const why = expected orelse return err;
            try testing.expectEqual(error.UnsupportedLinearLayout, err);
            try testing.expect(std.mem.indexOf(u8, r.slice(), "layer 0: ") != null);
            try testing.expect(std.mem.indexOf(u8, r.slice(), why) != null);
        }
    }
}

fn writeVerifyReadyHintHeaderDirCustom(
    a: std.mem.Allocator,
    dir: std.Io.Dir,
    io: std.Io,
    comptime num_experts: u64,
    quant_section: []const u8,
    expert_kind: SynthExpertKind,
) ![]const u8 {
    return writeHintHeaderDir(a, dir, io, num_experts, quant_section, expert_kind, .{}, false);
}

const GdnRows = hint_layout.GdnRows;

test "planOpen: a HINT8 pack with a BF16 out_proj in a linear layer is refused, also without a drafter" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg = try qwen4.config.parseConfigJson(a, try writeHintHeaderDir(a, tmp.dir, io, 8, HINT8_EXPERTS_SECTION, .hint8, .{ .out_bf16 = true }, false));
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var r: mw.Refusal = .{};
    if (exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 8192, 512, 1, 0, null, null, true, null, &r)) |opened| {
        var plan = opened;
        plan.deinit();
        return error.TestExpectedError;
    } else |err| try testing.expectEqual(error.UnsupportedLinearLayout, err);
    try testing.expect(std.mem.indexOf(u8, r.slice(), "layers.1.linear_attn.out_proj") != null);
}

fn writeHintHeaderDir(
    a: std.mem.Allocator,
    dir: std.Io.Dir,
    io: std.Io,
    comptime num_experts: u64,
    quant_section: []const u8,
    expert_kind: SynthExpertKind,
    layer1: GdnRows,
    with_ple: bool,
) ![]const u8 {
    // The norm convention is given, because the header-only shard has no norm weights to read.
    const pack = try hint_layout.model(a, .{
        .experts = num_experts,
        .kind = expert_kind,
        .quant_section = quant_section,
        .layer1 = layer1,
        .ple_rows = if (with_ple) 1_000_000 else null,
    });
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = pack.config_json });
    try writeHeaderOnlySafetensors(a, dir, io, "model.safetensors", pack.entries);
    return pack.config_json;
}

fn writeDFlash2HeaderDir(a: std.mem.Allocator, dir: std.Io.Dir, io: std.Io, hidden_size: u32, num_layers: u32, omit_key: ?[]const u8) !void {
    return writeDrafterHeaderDir(a, dir, io, .{ .hidden_size = hidden_size, .layers = num_layers }, omit_key);
}

fn writeDrafterHeaderDir(a: std.mem.Allocator, dir: std.Io.Dir, io: std.Io, o: hint_layout.Drafter, omit_key: ?[]const u8) !void {
    const pack = try hint_layout.drafter(a, o);
    var entries: std.ArrayList(HdrEntry) = .empty;
    for (pack.entries) |e| {
        if (omit_key) |key| if (std.mem.eql(u8, key, e.name)) continue;
        try entries.append(a, e);
    }
    try testing.expectEqual(pack.entries.len - @intFromBool(omit_key != null), entries.items.len);
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = pack.config_json });
    try writeHeaderOnlySafetensors(a, dir, io, "model.safetensors", entries.items);
}

test "planOpen P06: external Q4-G64 PLE table with 10000 rows uses exact planWrappedPleTableAny size (80 B/row)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg_json = try writeOq4eHeaderDir(a, model_tmp.dir, io, .{ .omit_ple_table = true });
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    // External Q4-G64 PLE table: 10,000 rows -> raw = 72 B/row (720,000 B); rewritten = 80 B/row (800,000 B > 720,000 + 64 KiB!).
    var ple_tmp = testing.tmpDir(.{});
    defer ple_tmp.cleanup();
    const ple_entries = [_]HdrEntry{
        .{ .name = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight", .dtype = "U32", .shape = &.{ 10000, 16 } },
        .{ .name = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales", .dtype = "BF16", .shape = &.{ 10000, 2 } },
        .{ .name = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases", .dtype = "BF16", .shape = &.{ 10000, 2 } },
    };
    try writeHeaderOnlySafetensors(a, ple_tmp.dir, io, "model.safetensors", &ple_entries);
    const ple_dir = try ple_tmp.dir.realPathFileAlloc(io, ".", a);
    const ple_dir_z = try std.fmt.allocPrintSentinel(a, "{s}", .{ple_dir}, 0);

    _ = c_env.setenv("MLX_SERVE_QWEN4_NGRAM_TABLE", ple_dir_z.ptr, 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");

    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
    var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .oq4e, 8192, 512, 1, 0, null, null, true, null, null);
    defer plan.deinit();

    const expected_pages = (10000 * 80 + 4095) / 4096;
    const expected_ple_bytes = expected_pages * 4096;
    try testing.expectEqual(@as(u64, expected_ple_bytes), plan.memory.bytes(.ple_table));
    try testing.expect(plan.memory.bytes(.ple_table) > 10000 * 72 + 64 * 1024);
}

test "planOpen (#256): the scale of a PLE table in its own folder is planned for every table format" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const base = "language_model.model.layers.1.ple.ple_embedding.";
    const w: HdrEntry = .{ .name = base ++ "ngram_embedding.shards.0.weight", .dtype = "U32", .shape = &.{ 10000, 16 } };
    const g32 = [_]HdrEntry{
        w,
        .{ .name = base ++ "ngram_embedding.shards.0.scales", .dtype = "BF16", .shape = &.{ 10000, 4 } },
        .{ .name = base ++ "ngram_embedding.shards.0.biases", .dtype = "BF16", .shape = &.{ 10000, 4 } },
    };
    const g64 = [_]HdrEntry{
        w,
        .{ .name = base ++ "ngram_embedding.shards.0.scales", .dtype = "BF16", .shape = &.{ 10000, 2 } },
        .{ .name = base ++ "ngram_embedding.shards.0.biases", .dtype = "BF16", .shape = &.{ 10000, 2 } },
    };
    const bf16 = [_]HdrEntry{.{ .name = base ++ "ngram_embedding.shard_0.weight", .dtype = "BF16", .shape = &.{ 10000, 128 } }};
    const scale: HdrEntry = .{ .name = base ++ "ngram_embedding.weight_scale", .dtype = "BF16", .shape = &.{1} };
    // `bits` is the scale in the table's folder. The one in the checkpoint is 0.
    const cases = [_]struct { table: []const HdrEntry, scale: ?HdrEntry = null, bits: u16 = 0, in_checkpoint: bool = false, want: anyerror!bool }{
        .{ .table = &g32, .want = false },
        .{ .table = &g32, .scale = scale, .want = true },
        .{ .table = &g64, .scale = scale, .want = true },
        .{ .table = &bf16, .scale = scale, .want = true },
        .{ .table = &g32, .in_checkpoint = true, .want = true },
        .{ .table = &g32, .scale = scale, .in_checkpoint = true, .want = true },
        .{ .table = &g32, .scale = scale, .bits = @import("quicksilver").f32ToBf16(0.5), .in_checkpoint = true, .want = error.UnexpectedPleTensors },
        .{ .table = &g32, .scale = .{ .name = scale.name, .dtype = "F32", .shape = &.{1} }, .want = error.UnsupportedSafetensorsDType },
        .{ .table = &g32, .scale = .{ .name = scale.name, .dtype = "BF16", .shape = &.{2} }, .want = error.InvalidDimensions },
    };
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");
    for (cases, 0..) |c, ci| {
        errdefer std.debug.print("case {d}\n", .{ci});
        var model_tmp = testing.tmpDir(.{});
        defer model_tmp.cleanup();
        const cfg = try qwen4.config.parseConfigJson(a, try writeOq4eHeaderDir(a, model_tmp.dir, io, .{ .omit_ple_table = true, .keep_ple_scale = c.in_checkpoint }));
        const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
        var ple_tmp = testing.tmpDir(.{});
        defer ple_tmp.cleanup();
        const entries = if (c.scale) |s| try std.mem.concat(a, HdrEntry, &.{ c.table, &.{s} }) else c.table;
        try writeHeaderOnlySafetensors(a, ple_tmp.dir, io, "model.safetensors", entries);
        if (c.bits != 0) {
            // The scale is the last tensor of the file.
            var f = try ple_tmp.dir.openFile(io, "model.safetensors", .{ .mode = .read_write });
            defer f.close(io);
            var le: [2]u8 = undefined;
            std.mem.writeInt(u16, &le, c.bits, .little);
            try f.writePositionalAll(io, &le, (try f.stat(io)).size - 2);
        }
        const ple_dir_z = try std.fmt.allocPrintSentinel(a, "{s}", .{try ple_tmp.dir.realPathFileAlloc(io, ".", a)}, 0);
        _ = c_env.setenv("MLX_SERVE_QWEN4_NGRAM_TABLE", ple_dir_z.ptr, 1);

        for ([_]qwen4.ple_storage.PleModeOption{ .resident, .cached }) |mode| {
            var r: mw.Refusal = .{};
            if (exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .oq4e, mode, null, 8192, 512, .bf16, true, 1, 0, 0, null, null, true, null, &r)) |opened| {
                var plan = opened;
                defer plan.deinit();
                try testing.expectEqual(try c.want, plan.fast_caps.ple_scale);
            } else |err| {
                if (c.want) |_| return err else |want| try testing.expectEqual(want, @as(anyerror, err));
                try testing.expect(std.mem.indexOf(u8, r.slice(), "weight_scale") != null);
            }
        }
    }
}

test "planOpen P07: pack with PLE layers and no PLE table is refused at open plan" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg_json = try writeOq4eHeaderDir(a, model_tmp.dir, io, .{ .omit_ple_table = true });
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    _ = c_env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");

    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
    try testing.expectError(
        error.MissingPleTable,
        exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .oq4e, 8192, 512, 1, 0, null, null, true, null, null),
    );
}

test "planOpen: a pack with a PLE table and no PLE key_proj is refused at open plan, not at the first token" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg_json = try writeOq4eHeaderDir(a, model_tmp.dir, io, .{ .omit_ple_key = true });
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    _ = c_env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");

    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
    var r: mw.Refusal = .{};
    if (exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .oq4e, 8192, 512, 1, 0, null, null, true, null, &r)) |opened| {
        var plan = opened;
        plan.deinit();
        return error.TestExpectedError;
    } else |err| try testing.expectEqual(error.TensorNotFound, err);
    try testing.expect(std.mem.indexOf(u8, r.slice(), "layers.1.ple.key_proj.weight") != null);
}

test "planOpen (#44): the PLE table that config.json names is loaded from the folder beside the model" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    _ = c_env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    try tmp.dir.createDirPath(io, "NGRAM-TABLE");
    var model = try tmp.dir.openDir(io, "model", .{});
    defer model.close(io);
    var table = try tmp.dir.openDir(io, "NGRAM-TABLE", .{});
    defer table.close(io);
    const base_json = try writeOq4eHeaderDir(a, model, io, .{ .omit_ple_table = true });
    const model_dir = try model.realPathFileAlloc(io, ".", a);
    const cfg_json = try std.mem.concat(a, u8, &.{ "{\"ple_ngram_table\":{\"repo\":\"org/NGRAM-TABLE\",\"dir\":\"NGRAM-TABLE\"},", base_json[1..] });
    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);

    const planOpen = struct {
        fn run(dir: []const u8, c: qwen4.config.Config, r: *mw.Refusal) !u64 {
            var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, dir, c, .oq4e, 8192, 512, 1, 0, null, null, true, null, r);
            defer plan.deinit();
            return plan.memory.bytes(.ple_table);
        }
    }.run;
    var r: mw.Refusal = .{};
    const table_dir = try table.realPathFileAlloc(io, ".", a);
    const refused = "PLE table folder 'NGRAM-TABLE' cannot be used: ";
    try testing.expectError(error.MissingPleTable, planOpen(model_dir, cfg, &r)); // the folder is still empty
    try testing.expectEqualStrings(try std.fmt.allocPrint(a, refused ++ ckpt.NO_WEIGHTS, .{table_dir}), r.slice());

    // Half a download (#403).
    try table.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"x\":\"table-1.safetensors\"}}" });
    try testing.expectError(error.PleTableUnreadable, planOpen(model_dir, cfg, &r));
    try testing.expectEqualStrings(
        try std.fmt.allocPrint(a, refused ++ "'{s}' is incomplete: table-1.safetensors is missing (0 of 1 weight files are there); run the download again", .{table_dir}),
        r.slice(),
    );
    try table.deleteFile(io, "model.safetensors.index.json");

    try writeHeaderOnlySafetensors(a, table, io, "model.safetensors", &.{
        .{ .name = "model.layers.1.ple.ple_embedding.weight", .dtype = "U8", .shape = &.{ 1000, 76 } },
    });
    try testing.expect(try planOpen(model_dir, cfg, &r) >= 1000 * 76);

    try table.writeFile(io, .{ .sub_path = "model.safetensors", .data = "short" });
    r = .{};
    try testing.expectError(error.PleTableUnreadable, planOpen(model_dir, cfg, &r));
    try testing.expect(std.mem.indexOf(u8, r.slice(), "NGRAM-TABLE") != null);

    _ = c_env.setenv("MLX_SERVE_QWEN4_NGRAM_TABLE", "/nonexistent-ple-table", 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");
    r = .{};
    try testing.expectError(error.PleTableUnreadable, planOpen(model_dir, cfg, &r));
    try testing.expect(std.mem.indexOf(u8, r.slice(), "/nonexistent-ple-table") != null);
}

test "planOpen: MissingPleTable names dir, both lookup paths and repo, or only MLX_SERVE_QWEN4_NGRAM_TABLE when set" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    _ = c_env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    try tmp.dir.createDirPath(io, "empty-env-table");
    var model = try tmp.dir.openDir(io, "model", .{});
    defer model.close(io);
    const base_json = try writeOq4eHeaderDir(a, model, io, .{ .omit_ple_table = true });
    const model_dir = try model.realPathFileAlloc(io, ".", a);
    const parent_dir = std.fs.path.dirname(model_dir).?;
    const env_dir = try tmp.dir.realPathFileAlloc(io, "empty-env-table", a);
    const env_dir_z = try std.fmt.allocPrintSentinel(a, "{s}", .{env_dir}, 0);

    const inside_hint4 = try std.fs.path.join(a, &.{ model_dir, "Qwen4-35B-A3B-NGRAM-HINT4" });
    const beside_hint4 = try std.fs.path.join(a, &.{ parent_dir, "Qwen4-35B-A3B-NGRAM-HINT4" });
    const inside_plain = try std.fs.path.join(a, &.{ model_dir, "NGRAM-TABLE" });
    const beside_plain = try std.fs.path.join(a, &.{ parent_dir, "NGRAM-TABLE" });

    // 1. Both dir and repo configured, neither folder exists: full message names dir, both paths,
    //    pinned `hf download` command, and `qpk add -g` command for the known NGRAM-HINT4 table.
    {
        const cfg_json = try std.mem.concat(a, u8, &.{
            "{\"ple_ngram_table\":{\"repo\":\"OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4\",\"dir\":\"Qwen4-35B-A3B-NGRAM-HINT4\"},",
            base_json[1..],
        });
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.MissingPleTable,
            exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .oq4e, 8192, 512, 1, 0, null, null, true, null, &r),
        );
        const want = try std.fmt.allocPrint(
            a,
            "PLE table 'Qwen4-35B-A3B-NGRAM-HINT4' not found in '{s}' or '{s}'; run `hf download " ++ qwen4.load_policy.PINNED_NGRAM_HINT4_REPO ++ " --revision " ++ qwen4.load_policy.PINNED_NGRAM_HINT4_REV ++ " --local-dir {s}` or `qpk add -g hf://" ++ qwen4.load_policy.PINNED_NGRAM_HINT4_REPO ++ "@" ++ qwen4.load_policy.PINNED_NGRAM_HINT4_REV ++ " --name Qwen4-35B-A3B-NGRAM-HINT4`, or set engine_options.ngram_table",
            .{ inside_hint4, beside_hint4, beside_hint4 },
        );
        try testing.expectEqualStrings(want, r.slice());
    }

    // 1b. Custom (non-default) repo configured: emits `hf download <repo> --local-dir <beside>` without inventing a revision.
    {
        const cfg_json = try std.mem.concat(a, u8, &.{
            "{\"ple_ngram_table\":{\"repo\":\"example/Custom-NGRAM\",\"dir\":\"NGRAM-TABLE\"},",
            base_json[1..],
        });
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.MissingPleTable,
            exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .oq4e, 8192, 512, 1, 0, null, null, true, null, &r),
        );
        const want = try std.fmt.allocPrint(
            a,
            "PLE table 'NGRAM-TABLE' not found in '{s}' or '{s}'; run `hf download example/Custom-NGRAM --local-dir {s}`, or set engine_options.ngram_table",
            .{ inside_plain, beside_plain, beside_plain },
        );
        try testing.expectEqualStrings(want, r.slice());
    }

    // 2. Only dir configured (no repo): full message names dir and both paths.
    {
        const cfg_json = try std.mem.concat(a, u8, &.{
            "{\"ple_ngram_table\":{\"dir\":\"NGRAM-TABLE\"},",
            base_json[1..],
        });
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.MissingPleTable,
            exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .oq4e, 8192, 512, 1, 0, null, null, true, null, &r),
        );
        const want = try std.fmt.allocPrint(
            a,
            "PLE table 'NGRAM-TABLE' not found in '{s}' or '{s}'; place it there or set engine_options.ngram_table",
            .{ inside_plain, beside_plain },
        );
        try testing.expectEqualStrings(want, r.slice());
    }

    // 3b. engine_options.ngram_table set (empty folder): names ONLY engine_options.ngram_table (not env var or config paths).
    {
        const cfg_json = try std.mem.concat(a, u8, &.{
            "{\"ple_ngram_table\":{\"repo\":\"OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4\",\"dir\":\"Qwen4-35B-A3B-NGRAM-HINT4\"},",
            base_json[1..],
        });
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.MissingPleTable,
            exec_mod.MetalExecutor.planOpenWithEngineOptions(
                testing.allocator,
                model_dir,
                cfg,
                .oq4e,
                .auto,
                null,
                8192,
                512,
                .bf16,
                true,
                1,
                0,
                0,
                null,
                null,
                true,
                null,
                null,
                .{},
                .{ .ngram_table = env_dir },
                &r,
            ),
        );
        const want = try std.fmt.allocPrint(
            a,
            "engine_options.ngram_table='{s}' has no PLE ngram embedding table for ple_layer_idx=1; download 'OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4' into it or clear engine_options.ngram_table",
            .{env_dir},
        );
        try testing.expectEqualStrings(want, r.slice());
        try testing.expect(std.mem.indexOf(u8, r.slice(), "MLX_SERVE_QWEN4_NGRAM_TABLE") == null);
    }

    // 3. MLX_SERVE_QWEN4_NGRAM_TABLE set (empty folder): names ONLY the env path (and repo if configured), NOT the two config paths.
    {
        _ = c_env.setenv("MLX_SERVE_QWEN4_NGRAM_TABLE", env_dir_z.ptr, 1);
        defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");
        const cfg_json = try std.mem.concat(a, u8, &.{
            "{\"ple_ngram_table\":{\"repo\":\"OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4\",\"dir\":\"Qwen4-35B-A3B-NGRAM-HINT4\"},",
            base_json[1..],
        });
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.MissingPleTable,
            exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .oq4e, 8192, 512, 1, 0, null, null, true, null, &r),
        );
        const want = try std.fmt.allocPrint(
            a,
            "MLX_SERVE_QWEN4_NGRAM_TABLE='{s}' has no PLE ngram embedding table for ple_layer_idx=1; download 'OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4' into it or unset MLX_SERVE_QWEN4_NGRAM_TABLE",
            .{env_dir},
        );
        try testing.expectEqualStrings(want, r.slice());
        try testing.expect(std.mem.indexOf(u8, r.slice(), inside_hint4) == null);
        try testing.expect(std.mem.indexOf(u8, r.slice(), beside_hint4) == null);
    }

    // 4. Neither env nor ple_ngram_table.dir set: keeps generic refusal.
    {
        const cfg = try qwen4.config.parseConfigJson(a, base_json);
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.MissingPleTable,
            exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .oq4e, 8192, 512, 1, 0, null, null, true, null, &r),
        );
        try testing.expectEqualStrings(
            "config has PLE layers (ple_layer_idx=1) but no PLE ngram embedding table was found",
            r.slice(),
        );
    }
}

test "vtable (#45): weights that cannot be read refuse load_bytes and open, instead of a start without weights" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try writeVerifyReadyHint4lHeaderDir(a, tmp.dir, io);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    // A folder in place of the file cannot be read by any user, also not by root.
    try tmp.dir.deleteFile(io, "model.safetensors");
    try tmp.dir.createDirPath(io, "model.safetensors");

    const Host = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = Host.log, .wake = Host.wake };
    const open_args: vt_mod.Open = .{
        .model_dir = vt_mod.Str.of(model_dir),
        .model_type = vt_mod.Str.of("qwen4_moe"),
        .config_json = vt_mod.Str.of(cfg_json),
        .context = 8192,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    const vt = vt_mod.loadVtableV3();
    var bytes: u64 = 0;
    const loaded = vt.load_bytes.?(&open_args, &bytes);
    try testing.expectEqual(vt_mod.Verdict.Code.failed, loaded.code);
    try testing.expect(std.mem.indexOf(u8, loaded.whySlice(), "cannot be read") != null);

    var info: vt_mod.QsModelInfo = undefined;
    var verdict: vt_mod.Verdict = .{};
    try testing.expect(vt.open.?(&open_args, &info, &verdict) == null);
    try testing.expectEqual(vt_mod.Verdict.Code.failed, verdict.code);
    try testing.expect(std.mem.indexOf(u8, verdict.whySlice(), "cannot be read") != null);
}

test "vtable: a GPU without neural accelerators, and a folder without weights, are refused at open" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // Only the headers of the weights are there: a refusal after the first weight read would name them.
    const cfg_json = try writeVerifyReadyHint4lHeaderDir(a, tmp.dir, io);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);

    const Host = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = Host.log, .wake = Host.wake };
    const open_args: vt_mod.Open = .{
        .model_dir = vt_mod.Str.of(model_dir),
        .model_type = vt_mod.Str.of("qwen4_moe"),
        .config_json = vt_mod.Str.of(cfg_json),
        .context = 8192,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    const vt = vt_mod.loadVtableV3();
    const Case = struct {
        fn refused(table: anytype, args: *const vt_mod.Open, code: vt_mod.Verdict.Code, why: []const u8) !void {
            var info: vt_mod.QsModelInfo = .{};
            var verdict: vt_mod.Verdict = .{};
            const h = table.open.?(args, &info, &verdict);
            defer if (h) |p| table.close.?(p);
            try testing.expect(h == null);
            try testing.expectEqual(code, verdict.code);
            try testing.expectEqualStrings(why, verdict.whySlice());
        }
    };

    const machine = @import("host_no_device_test.zig").machine;
    defer qwen4.gpu_device.host_test_machine = null;
    for ([_]struct { arch: []const u8, name: []const u8, macos: []const u8, why: []const u8 }{
        .{
            .arch = "applegpu_g15s",
            .name = "Apple M3 Max",
            .macos = "27.2",
            .why = "qwen4 needs an M5 GPU (Metal 4 neural accelerators); this machine has Apple M3 Max",
        },
        .{
            .arch = "applegpu_g17s",
            .name = "Apple M5 Max",
            .macos = "26.1",
            .why = "qwen4 needs macOS 27.2 or later; this Mac has macOS 26.1 (GPU Apple M5 Max)",
        },
    }) |tc| {
        qwen4.gpu_device.host_test_machine = machine(tc.arch, tc.name, tc.macos);
        try Case.refused(vt, &open_args, .unsupported, tc.why);
        var bytes: u64 = 0;
        const loaded = vt.load_bytes.?(&open_args, &bytes);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, loaded.code);
        try testing.expectEqualStrings(tc.why, loaded.whySlice());
    }

    qwen4.gpu_device.host_test_machine = machine("applegpu_g17s", "Apple M5 Max", "27.2");
    var info: vt_mod.QsModelInfo = .{};
    var verdict: vt_mod.Verdict = .{};
    const h = vt.open.?(&open_args, &info, &verdict) orelse return error.TestUnexpectedResult;
    vt.close.?(h);

    // Half a download (#403).
    try tmp.dir.deleteFile(io, "model.safetensors");
    const no_weights = try std.fmt.allocPrint(a, ckpt.NO_WEIGHTS, .{model_dir});
    try Case.refused(vt, &open_args, .failed, no_weights);
    var bytes: u64 = 0;
    var loaded = vt.load_bytes.?(&open_args, &bytes);
    try testing.expectEqual(vt_mod.Verdict.Code.failed, loaded.code);
    try testing.expectEqualStrings(no_weights, loaded.whySlice());

    // Without a GPU, only `load_bytes` gets as far as the index. `open` uses the same plan.
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"x\":\"model-1.safetensors\"}}" });
    loaded = vt.load_bytes.?(&open_args, &bytes);
    try testing.expectEqual(vt_mod.Verdict.Code.failed, loaded.code);
    try testing.expectEqualStrings(
        try std.fmt.allocPrint(a, "'{s}' is incomplete: model-1.safetensors is missing (0 of 1 weight files are there); run the download again", .{model_dir}),
        loaded.whySlice(),
    );
}

test "planOpen (#44): GDN projections of another size are refused, by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const cases = [_]struct { a: u64, z: u64, qkv: u64, ok: bool }{
        .{ .a = 32, .z = 4096, .qkv = 8192, .ok = true },
        .{ .a = 0, .z = 4096, .qkv = 8192, .ok = false },
        .{ .a = 32, .z = 0, .qkv = 8192, .ok = false },
        .{ .a = 48, .z = 4096, .qkv = 8192, .ok = false },
        .{ .a = 32, .z = 4096, .qkv = 2048, .ok = false },
        .{ .a = 32, .z = 4096, .qkv = 4096, .ok = false },
        .{ .a = 32, .z = 4096, .qkv = 8200, .ok = false },
        // These sizes fit together, but no kernel has them.
        .{ .a = 16, .z = 2048, .qkv = 4096, .ok = false },
    };
    // If the vectors have the other size too, the refusal names one of them, because the loader checks them first.
    for (cases) |c| for ([_]bool{ true, false }) |default_vectors| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg = try qwen4.config.parseConfigJson(a, try writeHintHeaderDir(a, tmp.dir, io, 8, HINT8_EXPERTS_SECTION, .hint8, .{ .a = c.a, .z = c.z, .qkv = c.qkv, .default_vectors = default_vectors }, false));
        const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        errdefer std.debug.print("a={d} z={d} qkv={d} default_vectors={}\n", .{ c.a, c.z, c.qkv, default_vectors });
        var r: mw.Refusal = .{};
        const result = exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 8192, 512, 1, 0, null, null, true, null, &r);
        if (c.ok) {
            var plan = try result;
            plan.deinit();
        } else if (result) |opened| {
            var plan = opened;
            plan.deinit();
            return error.TestExpectedError;
        } else |err| {
            // The weight loader itself refuses a tensor with a zero dimension.
            const zero = c.a == 0 or c.z == 0;
            const want = if (zero) error.DimOutOfRange else error.InvalidDimensions;
            try testing.expectEqual(@as(anyerror, want), @as(anyerror, err));
            const named = if (default_vectors) ".layers.1.linear_attn.in_proj_" else ".layers.1.linear_attn.";
            if (!zero) try testing.expect(std.mem.indexOf(u8, r.slice(), named) != null);
        }
    };
}

test "planOpen P08 & P10: bad PLE hash override and tight memory budget refuse BEFORE any weight read" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    // P08 via planOpen on 0-payload shard
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeOq4eHeaderDir(a, tmp.dir, io, .{ .bad_ple_hash_i32 = true });
        const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        try testing.expectError(
            error.InvalidPleHashOverride,
            exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .oq4e, 8192, 512, 1, 0, null, null, true, null, null),
        );
    }

    // P10: tiny budget on 0-payload shard MUST return MemoryBudgetExceeded, never a read error
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeOq4eHeaderDir(a, tmp.dir, io, .{});
        const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        try testing.expectError(
            error.MemoryBudgetExceeded,
            exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .oq4e, 8192, 512, 1, 1024, null, null, true, null, null),
        );
    }
}

test "planOpen (#344): the plan keeps the index of the model and of the drafter, and both refuse a changed file" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg_json = try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
    var df2_tmp = testing.tmpDir(.{});
    defer df2_tmp.cleanup();
    try writeDFlash2HeaderDir(a, df2_tmp.dir, io, 2048, 2, null);
    const df2_dir = try df2_tmp.dir.realPathFileAlloc(io, ".", a);

    var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 8192, 512, 1, 0, null, null, true, df2_dir, null);
    defer plan.deinit();
    const indexes = [_]*const ckpt.CheckpointIndex{ &plan.idx, &plan.df2_index.? };
    var byte: [1]u8 = undefined;
    for (indexes) |idx| try idx.readShard(0, 0, &byte);

    // The same files again, at a later time.
    _ = c_env.usleep(20_000);
    _ = try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io);
    try writeDFlash2HeaderDir(a, df2_tmp.dir, io, 2048, 2, null);
    for (indexes) |idx| try testing.expectError(error.WeightFileChanged, idx.readShard(0, 0, &byte));
}

test "planOpen P09 & P12: memory budget includes DFlash2 drafter and wrong DFlash2 refuses before target weight read" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg_json = try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);

    // Valid DFlash2 drafter dir
    var df2_tmp = testing.tmpDir(.{});
    defer df2_tmp.cleanup();
    try writeDFlash2HeaderDir(a, df2_tmp.dir, io, 2048, 2, null);
    const df2_dir = try df2_tmp.dir.realPathFileAlloc(io, ".", a);

    var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 8192, 512, 1, 0, null, null, true, df2_dir, null);
    defer plan.deinit();
    try testing.expect(plan.memory.bytes(.drafter) > 0);
    try testing.expect(plan.memory.bytes(.plain_scratch) > 0);
    try testing.expectEqual(@as(u64, 0), plan.memory.bytes(.mtp_draft));
    try testing.expect(plan.memory.bytes(.plain_scratch) <= exec_mod.PLAIN_SCRATCH_ARENAS * plan.memory.bytes(.scratch));
    try testing.expectEqual(gpuBytes(&plan), plan.memory.loadBytes());

    // P09: one byte below the total, the drafter is left out.
    var tight_plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 8192, 512, 1, plan.memory.loadBytes() - 1, null, null, true, df2_dir, null);
    defer tight_plan.deinit();
    try testing.expectEqual(@as(u64, 0), tight_plan.memory.bytes(.drafter));
    // Exact budget succeeds
    var exact_plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 8192, 512, 1, plan.memory.loadBytes(), null, null, true, df2_dir, null);
    defer exact_plan.deinit();

    // P12 via planOpen: hidden_size=1024 refused before reading target weights (naming path)
    {
        var bad_geom_tmp = testing.tmpDir(.{});
        defer bad_geom_tmp.cleanup();
        try writeDFlash2HeaderDir(a, bad_geom_tmp.dir, io, 1024, 2, null);
        const bg_dir = try bad_geom_tmp.dir.realPathFileAlloc(io, ".", a);
        var ref_bg: mw.Refusal = .{};
        try testing.expectError(
            error.UnsupportedDFlash2Geometry,
            exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 8192, 512, 1, 0, null, null, true, bg_dir, &ref_bg),
        );
        try testing.expect(std.mem.indexOf(u8, ref_bg.slice(), bg_dir) != null);
    }

    // P12 via planOpen: missing tensor refused before reading target weights (naming path)
    {
        var bad_miss_tmp = testing.tmpDir(.{});
        defer bad_miss_tmp.cleanup();
        try writeDFlash2HeaderDir(a, bad_miss_tmp.dir, io, 2048, 2, "layers.1.mlp.down_proj.weight");
        const bm_dir = try bad_miss_tmp.dir.realPathFileAlloc(io, ".", a);
        var ref_bm: mw.Refusal = .{};
        try testing.expectError(
            error.TensorNotFound,
            exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 8192, 512, 1, 0, null, null, true, bm_dir, &ref_bm),
        );
        try testing.expect(std.mem.indexOf(u8, ref_bm.slice(), bm_dir) != null);
    }

    // The mask token is a row of the trunk's embedding table.
    var failed: u32 = 0;
    for ([_]struct { mask: u32, ok: bool }{
        .{ .mask = cfg.vocab_size - 1, .ok = true },
        .{ .mask = cfg.vocab_size, .ok = false },
        .{ .mask = 3_000_000_000, .ok = false },
    }) |c| {
        const written = try df2_tmp.dir.readFileAlloc(io, "config.json", a, .limited(1 << 16));
        const key = "\"mask_token_id\":";
        const from = (std.mem.indexOf(u8, written, key) orelse return error.TestKeyMissing) + key.len;
        const to = std.mem.indexOfScalarPos(u8, written, from, ',') orelse return error.TestKeyMissing;
        try df2_tmp.dir.writeFile(io, .{
            .sub_path = "config.json",
            .data = try std.fmt.allocPrint(a, "{s}{d}{s}", .{ written[0..from], c.mask, written[to..] }),
        });
        var r: mw.Refusal = .{};
        const got: ?anyerror = if (exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 8192, 512, 1, 0, null, null, true, df2_dir, &r)) |opened| blk: {
            var p = opened;
            p.deinit();
            break :blk null;
        } else |err| err;
        const want: ?anyerror = if (c.ok) null else error.ConfigRefused;
        if (!std.meta.eql(got, want) or (!c.ok and std.mem.indexOf(u8, r.slice(), "mask_token_id") == null)) {
            std.debug.print("MASK {d}: got {any}, want {any}, refusal '{s}'\n", .{ c.mask, got, want, r.slice() });
            failed += 1;
        }
    }
    try testing.expectEqual(@as(u32, 0), failed);
}

test "planOpen P11: vtable load_bytes equals exact planOpen total bytes for chunk 512 and 18432" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg_json = try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = DummyHost.log, .wake = DummyHost.wake };
    const vt = vt_mod.loadVtableV3();

    for ([_]struct { chunk: u32, opts: []const u8 }{
        .{ .chunk = 512, .opts = "{\"route\":\"hint8\",\"prefill_chunk\":512}" },
        .{ .chunk = 18432, .opts = "{\"route\":\"hint8\",\"prefill_chunk\":18432}" },
    }) |tc| {
        const open_args: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(cfg_json),
            .context = 32768,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of(tc.opts),
            .host = &host,
        };
        var reported: u64 = 0;
        const v = vt.load_bytes.?(&open_args, &reported);
        try testing.expect(v.isOk());

        var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 32768, tc.chunk, 1, 0, null, null, true, null, null);
        defer plan.deinit();
        try testing.expectEqual(plan.memory.loadBytes(), reported);
        try testing.expect(reported > plan.memory.bytes(.weights));
    }
}

test "planOpen (#21): INT8 router copy allocated at load ONLY when prefill_router=int8; load_bytes matches both modes" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    // The INT8 router kernel needs 256 experts; smaller packs never get the copy.
    const cfg_json = try writeVerifyReadyHint4lHeaderDirOpts(a, model_tmp.dir, io, false, 256);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = DummyHost.log, .wake = DummyHost.wake };
    const vt = vt_mod.loadVtableV3();

    var plan_def = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 32768, 512, 1, 0, null, null, true, null, null);
    defer plan_def.deinit();
    var plan_bf = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .auto, null, 32768, 512, .bf16, true, 1, 0, 0, null, null, true, null, null);
    defer plan_bf.deinit();
    var plan_i8 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .auto, null, 32768, 512, .int8, true, 1, 0, 0, null, null, true, null, null);
    defer plan_i8.deinit();

    // Default matches bf16 byte-for-byte.
    // Both hold one bf16 router per layer; prefill_router=int8 adds the per-layer INT8 copy.
    try testing.expectEqual(plan_def.memory.bytes(.weights), plan_bf.memory.bytes(.weights));
    try testing.expectEqual(plan_def.memory.loadBytes(), plan_bf.memory.loadBytes());
    const router_copy_bytes: u64 = 256 * 2048 + 8 * 256 * @sizeOf(f32) + 2048 * @sizeOf(f32);
    try testing.expectEqual(
        plan_bf.memory.bytes(.weights) + 4 * router_copy_bytes,
        plan_i8.memory.bytes(.weights),
    );

    for ([_]struct { opts: []const u8, expect_bytes: u64 }{
        .{ .opts = "{\"route\":\"hint8\",\"prefill_chunk\":512}", .expect_bytes = plan_bf.memory.loadBytes() },
        .{ .opts = "{\"route\":\"hint8\",\"prefill_chunk\":512,\"prefill_router\":\"bf16\"}", .expect_bytes = plan_bf.memory.loadBytes() },
        .{ .opts = "{\"route\":\"hint8\",\"prefill_chunk\":512,\"prefill_router\":\"int8\"}", .expect_bytes = plan_i8.memory.loadBytes() },
    }) |tc| {
        const open_args: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(cfg_json),
            .context = 32768,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of(tc.opts),
            .host = &host,
        };
        var reported: u64 = 0;
        try testing.expect(vt.load_bytes.?(&open_args, &reported).isOk());
        try testing.expectEqual(tc.expect_bytes, reported);
    }
}

test "planOpen P31: tree_verify scratch plan hoists verify QSA buffers into BufferPlan" {
    const cfg = qwen4.served_model.withServedSizes(.{});

    const sp = qwen4.routes.forward_dataflow.buildScratchBufferPlan(.{
        .cfg = cfg,
        .active_route = .hint8,
        .regime = .tree_verify,
        .tokens_in_step = 8,
        .qsa_nb = 8192,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 4,
        .has_ple = true,
        .ple_n_heads = 16,
        .ple_ngram_size = 5,
        .emit_logits = true,
    });
    // All hoisted verify slots MUST be enabled in BufferPlan for tree_verify (zero monotonic allocs in verify loop).
    try testing.expect(sp.plan.slots[sp.verify_scores_f32].enabled);
    try testing.expect(sp.plan.slots[sp.verify_qsa_pacc].enabled);
    try testing.expect(sp.plan.slots[sp.verify_qsa_pml].enabled);
    try testing.expect(sp.plan.slots[sp.verify_qsa_ancb].enabled);
    try testing.expect(sp.plan.slots[sp.verify_qsa_gids].enabled);
    try testing.expect(sp.plan.slots[sp.verify_qsa_vflags].enabled);
    // And disabled for decode_batch m=1 so decode scratch is unaffected.
    const sp_dec = qwen4.routes.forward_dataflow.buildScratchBufferPlan(.{
        .cfg = cfg,
        .active_route = .hint8,
        .regime = .decode_batch,
        .tokens_in_step = 1,
        .qsa_nb = 8192,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 4,
        .has_ple = true,
        .ple_n_heads = 16,
        .ple_ngram_size = 5,
        .emit_logits = true,
    });
    try testing.expect(!sp_dec.plan.slots[sp_dec.verify_qsa_pacc].enabled);
}

test "planOpen NB5: padded embed_tokens (rows > vocab_size) accepted; under-sized refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var built = try buildSmallIndex(a);
    _ = built.idx.tensors.remove("language_model.model.embed_tokens.scales");
    _ = built.idx.tensors.remove("language_model.model.embed_tokens.biases");
    try putHeader(&built.idx, a, "language_model.model.embed_tokens.weight", "BF16", &.{ SMALL_SIZE.vocab + 64, 2048 });

    const planned = try mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, null);
    try testing.expect(planned > 0);
}

test "planOpen P21/P22: planOpen resolves norm_convention once and snapshots LoadOptions" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg_json = try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    var cfg = try qwen4.config.parseConfigJson(a, cfg_json);
    cfg.norm_convention = .unknown;

    {
        const shard = try model_tmp.dir.openFile(io, "model.safetensors", .{ .mode = .read_write });
        defer shard.close(io);
        // The header is complete, but most tensors are cut off.
        try shard.setLength(io, 1 << 20);
        try testing.expectError(
            error.TensorOutsideFile,
            exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 8192, 512, 1, 0, null, null, true, null, null),
        );
        // The hole reads as zeros, which is `delta`.
        try shard.setLength(io, 1 << 32);
    }

    var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 8192, 512, 1, 0, null, null, true, null, null);
    defer plan.deinit();
    try testing.expect(plan.resolved_cfg.norm_convention != .unknown);
    try testing.expectEqual(plan.resolved_cfg.norm_convention, plan.load_opts.norm_convention_override);
    try testing.expect(plan.memory.bytes(.weights) > 0);
}

test "planOpen: the scratch arena holds a full DFlash2 window of prompt rows for every chunk" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var df2_tmp = testing.tmpDir(.{});
    defer df2_tmp.cleanup();
    // Five taps, like the drafter we ship. This small trunk has only four layers, so one is named three times.
    try writeDrafterHeaderDir(a, df2_tmp.dir, io, .{ .layers = 2, .target_layers = &.{ 0, 1, 2, 2, 2 } }, null);
    const df2_dir = try df2_tmp.dir.realPathFileAlloc(io, ".", a);

    var failed: u32 = 0;
    for ([_]SynthExpertKind{ .hint8, .hint4l }) |kind| {
        var model_tmp = testing.tmpDir(.{});
        defer model_tmp.cleanup();
        const section = if (kind == .hint8) HINT8_EXPERTS_SECTION else HINT4L_EXPERTS_SECTION;
        const cfg = try qwen4.config.parseConfigJson(a, try writeVerifyReadyHintHeaderDirCustom(a, model_tmp.dir, io, 256, section, kind));
        const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

        for ([_]u32{ 4096, 32768 }) |context| for ([_]u32{ 64, 256, 512, 2048 }) |chunk| {
            var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, context, chunk, 1, 0, null, null, true, df2_dir, null);
            defer plan.deinit();

            // The prompt rows wait until the first draft, up to the window. `encodeAppendContext` then takes these
            // buffers, with one layer at a time as its smallest form. BF16 weights become Q4, which needs no more.
            const dc = plan.df2_plan.?.config;
            const rows: i32 = @intCast(dc.sliding_window);
            const h: i32 = @intCast(dc.hidden_size);
            var cur = qwen4.drafter_dflash2.ScratchCursor.initPlan();
            _ = try cur.allocTensor(&.{2}, .int32); // the positions
            _ = try cur.allocTensor(&.{ rows, @as(i32, @intCast(dc.num_target_layers)) * h }, .bfloat16); // the taps side by side
            _ = try cur.allocTensor(&.{ rows, h }, .bfloat16); // fc
            _ = try cur.allocTensor(&.{ rows, h }, .bfloat16); // hidden_norm
            _ = try cur.allocTensor(&.{ rows, @intCast(2 * dc.num_key_value_heads * dc.head_dim) }, .bfloat16); // K and V

            const arena_bytes = plan.memory.bytes(.scratch);
            if (cur.high_water > arena_bytes) {
                std.debug.print("{t} context {d} chunk {d}: the arena has {d} KiB, {d} waiting rows need {d} KiB\n", .{ kind, context, chunk, arena_bytes / 1024, dc.sliding_window, cur.high_water / 1024 });
                failed += 1;
            }
        };
    }
    try testing.expectEqual(@as(u32, 0), failed);
}

test "planOpen: a small DFlash2 window leaves room for the commit behind the check" {
    const df2 = qwen4.drafter_dflash2;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    // With 8 rows and the most taps, the commit takes more than the context. The draft still takes more than both.
    var taps: [df2.MAX_TARGET_LAYERS]u32 = @splat(2);
    taps[0] = 0;
    taps[1] = 1;
    var df2_tmp = testing.tmpDir(.{});
    defer df2_tmp.cleanup();
    try writeDrafterHeaderDir(a, df2_tmp.dir, io, .{ .layers = 2, .target_layers = &taps, .window = 8 }, null);
    const df2_dir = try df2_tmp.dir.realPathFileAlloc(io, ".", a);
    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg = try qwen4.config.parseConfigJson(a, try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io));
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 1024, 8, 1, 0, null, null, true, df2_dir, null);
    defer plan.deinit();

    const dp = plan.df2_plan.?;
    const context = df2.maxAppendScratchBytes(dp.config, dp.scratch_forms, dp.config.maxWaitingRows());
    const commit = exec_mod.MetalExecutor.planDFlash2CommitBytes(plan.resolved_cfg, plan.active_route, @intCast(plan.state_spec.gdn_layers), @intCast(plan.state_spec.full_attn_layers), dp.config) + context;
    try testing.expect(commit > context);
    try testing.expect(plan.drafter_chained_scratch_bytes >= commit);
    try testing.expect(plan.scratch_need_bytes >= plan.drafter_chained_scratch_bytes);
}

fn onePromptRow(plan: *const exec_mod.MetalExecutor.OpenPlan) qwen4.routes.forward_dataflow.StepScratchSpec {
    return .{
        .cfg = plan.resolved_cfg,
        .active_route = plan.active_route,
        .regime = .prefill,
        .tokens_in_step = 1,
        .qsa_nb = plan.qsa_pool_blocks,
        .gdn_hv = plan.gdn_hv,
        .gdn_hk = plan.gdn_hk,
        .gdn_dk = plan.gdn_dk,
        .sh_inter = plan.sh_inter,
        .ple_emb_dim = plan.ple_emb_dim,
        .ple_k_size = plan.ple_k_size,
        .has_ple = plan.has_ple_layer,
        .ple_n_heads = plan.ple_n_heads,
        .ple_ngram_size = @max(plan.resolved_cfg.ple.ngram_size, 2),
        .emit_logits = true,
        .fast_caps = plan.fast_caps,
        .prefill_router = plan.load_opts.prefill_router,
    };
}

test "planOpen: no prompt step and no check needs more scratch than the arena has, at any row count" {
    const fd = qwen4.routes.forward_dataflow;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var failed: u32 = 0;
    for ([_]SynthExpertKind{ .hint8, .hint4l }) |kind| {
        var model_tmp = testing.tmpDir(.{});
        defer model_tmp.cleanup();
        const section = if (kind == .hint8) HINT8_EXPERTS_SECTION else HINT4L_EXPERTS_SECTION;
        const cfg = try qwen4.config.parseConfigJson(a, try writeVerifyReadyHintHeaderDirCustom(a, model_tmp.dir, io, 256, section, kind));
        const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

        for ([_]u32{ 32768, 131072 }) |context| for ([_]u32{ 600, 2052, 2300 }) |chunk| {
            var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, context, chunk, 1, 0, null, null, true, null, null);
            defer plan.deinit();
            var spec = onePromptRow(&plan);
            var worst: struct { rows: u32 = 0, bytes: u64 = 0 } = .{};
            for ([_]struct { @TypeOf(spec.regime), u32 }{ .{ .prefill, chunk }, .{ .tree_verify, exec_mod.MAX_STEP_TOKENS } }) |steps| {
                spec.regime = steps[0];
                for (1..steps[1] + 1) |rows| {
                    spec.tokens_in_step = @intCast(rows);
                    const bytes = fd.exactStepScratchBytes(spec);
                    if (bytes > worst.bytes) worst = .{ .rows = @intCast(rows), .bytes = bytes };
                }
            }
            const arena_bytes = plan.memory.bytes(.scratch);
            if (worst.bytes > arena_bytes) {
                std.debug.print("{t} context {d} chunk {d}: the arena has {d} KiB, a step of {d} rows needs {d} KiB\n", .{ kind, context, chunk, arena_bytes / 1024, worst.rows, worst.bytes / 1024 });
                failed += 1;
            }
        };
    }
    try testing.expectEqual(@as(u32, 0), failed);
}

test "ScratchPeak: a pass that goes on where it stopped answers each chunk like a pass of its own" {
    const fd = qwen4.routes.forward_dataflow;
    const cfg = qwen4.served_model.withServedSizes(.{ .vocab_size = 248320 });
    const spec: fd.StepScratchSpec = .{ .cfg = cfg, .active_route = .hint8, .regime = .prefill, .tokens_in_step = 1, .qsa_nb = 8192, .gdn_hv = 32, .gdn_hk = 16, .gdn_dk = 128, .sh_inter = 512, .ple_emb_dim = 1024, .ple_k_size = 2, .has_ple = true, .ple_n_heads = 16, .ple_ngram_size = 2, .emit_logits = true, .fast_caps = .all_fast };
    const extras: fd.ScratchExtras = .{ .alone = 1, .after_verify = 60 << 20, .after_prefill = 60 << 20 };
    var one = fd.ScratchPeak.init(spec, 64, extras);
    for ([_]u32{ 64, 512, 2052, 3000 }) |chunk| {
        one.extendPrefill(chunk);
        var fresh = fd.ScratchPeak.init(spec, 64, extras);
        fresh.extendPrefill(chunk);
        try testing.expectEqual(fresh.needBytes(), one.needBytes());
    }
}

test "planOpen P27: DFlash2 maxAppendScratchBytes and maxDraftScratchBytes scale with the weight formats and rows" {
    const df2 = qwen4.drafter_dflash2;
    const df2_cfg = df2.withServedSizes(.{ .num_hidden_layers = 4, .sliding_window = 512, .num_target_layers = 5 });
    const plain: df2.ScratchForms = .{ .fc_hint8 = false, .kv_hint8 = false, .qkv_hint8 = false, .down_hint8 = false, .selector_hint8 = false };
    const app_h8 = df2.maxAppendScratchBytes(df2_cfg, .all_hint8, 256);
    const app_plain = df2.maxAppendScratchBytes(df2_cfg, plain, 256);
    // The rotated taps in BF16 and INT8, and the same for the context rows.
    try testing.expect(app_h8 >= app_plain + 256 * (5 * 2048 + 2048) * 3);
    // A tiny vocabulary, so that the full LM head does not hide the transformer.
    try testing.expect(df2.maxDraftScratchBytes(df2_cfg, .all_hint8, 256) > df2.maxDraftScratchBytes(df2_cfg, plain, 256));
    try testing.expectEqual(@as(u64, 0), df2.maxAppendScratchBytes(df2_cfg, .all_hint8, 0));
    // No more rows wait than the window has.
    try testing.expectEqual(df2.maxAppendScratchBytes(df2_cfg, plain, 512), df2.maxAppendScratchBytes(df2_cfg, plain, 4096));
}

test "planOpen P30: checkServable exercises MTP matrices with zero split-K scratch for 1..hc rows" {
    // Valid affine format (`Q8-G64`, `bits=8, group_size=64`) is accepted with `MTP_SPLITK_FLOATS`
    // and checked with `splitk_floats = 0` for `1..hc` draft rows; unsupported `bits=3` is refused.
    try testing.expect(qwen4.linear_dispatch.firstUnservedRows(M5_ULTRA.profile, 8, 64, 2048, 2048, 4, qwen4.linear_dispatch.MTP_SPLITK_FLOATS) == null);
    try testing.expect(qwen4.linear_dispatch.firstUnservedRows(M5_ULTRA.profile, 8, 64, 2048, 2048, 4, 0) == null);
    try testing.expect(qwen4.linear_dispatch.firstUnservedRows(M5_ULTRA.profile, 3, 64, 2048, 2048, 4, 0) != null);
}

test "planOpen P02: PendingMtpQ4Sink reservePlan matches push job count" {
    var plan_buf: [4]mw.PendingMtpQ4Job = undefined;
    var plan_len: u32 = 0;
    const plan_sink: mw.PendingMtpQ4Sink = .{ .jobs = &plan_buf, .len = &plan_len };
    plan_sink.reservePlan(1);
    plan_sink.reservePlan(2);
    try testing.expectEqual(@as(u32, 3), plan_len);

    var job_buf: [4]mw.PendingMtpQ4Job = undefined;
    var load_len: u32 = 0;
    const load_sink: mw.PendingMtpQ4Sink = .{ .jobs = &job_buf, .len = &load_len };
    load_sink.reservePlan(1);
    load_sink.reservePlan(2);
    try testing.expectEqual(plan_len, load_len);
}

test "planOpen (#40): caller-owned stack Refusal isolates sequential and concurrent load failures" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    // 1. Sequential failures on the same thread: each call writes only to its own stack Refusal.
    var built_a = try buildSmallIndex(a);
    try putHeader(&built_a.idx, a, "language_model.model.layers.0.linear_attn.in_proj_a.weight", "F32", &.{ 32, 2048 });
    var r1: mw.Refusal = .{};
    try testing.expectError(
        error.UnsupportedSafetensorsDType,
        mw.planServableWeights(testing.allocator, &built_a.idx, built_a.cfg, .oq4e, &built_a.qm, M5_ULTRA, &r1),
    );
    try testing.expect(std.mem.indexOf(u8, r1.slice(), "in_proj_a") != null);

    // Second failure (`MissingModelPrefix`, no custom detail): r2 stays empty and r1 stays intact.
    var empty_idx: ckpt.CheckpointIndex = .{
        .allocator = a,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .ple_shard_count = 0,
        .has_mtp_tensors = false,
        .has_dflash2_tensors = false,
    };
    var r2: mw.Refusal = .{};
    try testing.expectError(
        error.MissingModelPrefix,
        mw.planServableWeights(testing.allocator, &empty_idx, built_a.cfg, .oq4e, null, M5_ULTRA, &r2),
    );
    try testing.expectEqual(@as(usize, 0), r2.slice().len);
    try testing.expect(std.mem.indexOf(u8, r1.slice(), "in_proj_a") != null);

    // Third failure (`embed_tokens` short): r3 reports only `embed_tokens`, never `in_proj_a`.
    var built_b = try buildSmallIndex(a);
    _ = built_b.idx.tensors.remove("language_model.model.embed_tokens.scales");
    _ = built_b.idx.tensors.remove("language_model.model.embed_tokens.biases");
    try putHeader(&built_b.idx, a, "language_model.model.embed_tokens.weight", "BF16", &.{ SMALL_SIZE.vocab - 1, 2048 });
    var r3: mw.Refusal = .{};
    try testing.expectError(
        error.InvalidDimensions,
        mw.planServableWeights(testing.allocator, &built_b.idx, built_b.cfg, .oq4e, &built_b.qm, M5_ULTRA, &r3),
    );
    try testing.expect(std.mem.indexOf(u8, r3.slice(), "embed_tokens") != null);
    try testing.expect(std.mem.indexOf(u8, r3.slice(), "in_proj_a") == null);

    // 2. End-to-end through vtable `load_bytes`: detailed pack refusal followed by a different
    //    failure reports only the second reason.
    var bad_tmp = testing.tmpDir(.{});
    defer bad_tmp.cleanup();
    const bad_cfg_json = try writeOq4eHeaderDir(a, bad_tmp.dir, io, .{ .bad_ple_hash_i32 = true });
    const bad_dir = try bad_tmp.dir.realPathFileAlloc(io, ".", a);

    const vt = qwen4.vtable.loadVtableV3();
    var out_bytes: u64 = 0;
    var open_bad_ple: qwen4.vtable.Open = std.mem.zeroes(qwen4.vtable.Open);
    open_bad_ple.model_dir = qwen4.vtable.Str.of(bad_dir);
    open_bad_ple.config_json = qwen4.vtable.Str.of(bad_cfg_json);
    const v_ple = vt.load_bytes.?(&open_bad_ple, &out_bytes);
    try testing.expect(v_ple.code != .ok);
    try testing.expect(std.mem.indexOf(u8, v_ple.whySlice(), "ngram_heads_offsets") != null);

    var open_bad_json: qwen4.vtable.Open = std.mem.zeroes(qwen4.vtable.Open);
    open_bad_json.config_json = qwen4.vtable.Str.of("{invalid json");
    const v_json = vt.load_bytes.?(&open_bad_json, &out_bytes);
    try testing.expect(v_json.code != .ok);
    try testing.expect(std.mem.startsWith(u8, v_json.whySlice(), "config.json: the file is not valid JSON ("));
    try testing.expect(std.mem.indexOf(u8, v_json.whySlice(), "ngram_heads_offsets") == null);

    // 3. Cross-thread isolation: two threads hitting different load failures concurrently never
    //    observe each other's refusal text.
    const WorkerCtx = struct {
        idx_a: *const ckpt.CheckpointIndex,
        cfg_a: qwen4.config.Config,
        qm_a: *const qwen4.config.QuantMap,
        idx_b: *const ckpt.CheckpointIndex,
        cfg_b: qwen4.config.Config,
        qm_b: *const qwen4.config.QuantMap,
        empty: *const ckpt.CheckpointIndex,
        failed: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

        fn runA(self: *@This()) void {
            for (0..32) |_| {
                var r: mw.Refusal = .{};
                const res = mw.planServableWeights(std.heap.page_allocator, self.idx_a, self.cfg_a, .oq4e, self.qm_a, M5_ULTRA, &r);
                if (res != error.UnsupportedSafetensorsDType or
                    std.mem.indexOf(u8, r.slice(), "in_proj_a") == null or
                    std.mem.indexOf(u8, r.slice(), "embed_tokens") != null)
                {
                    _ = self.failed.fetchAdd(1, .monotonic);
                    return;
                }
            }
        }

        fn runB(self: *@This()) void {
            for (0..32) |_| {
                var rb: mw.Refusal = .{};
                const res_b = mw.planServableWeights(std.heap.page_allocator, self.idx_b, self.cfg_b, .oq4e, self.qm_b, M5_ULTRA, &rb);
                if (res_b != error.InvalidDimensions or
                    std.mem.indexOf(u8, rb.slice(), "embed_tokens") == null or
                    std.mem.indexOf(u8, rb.slice(), "in_proj_a") != null)
                {
                    _ = self.failed.fetchAdd(1, .monotonic);
                    return;
                }
                var re: mw.Refusal = .{};
                const res_e = mw.planServableWeights(std.heap.page_allocator, self.empty, self.cfg_b, .oq4e, null, M5_ULTRA, &re);
                if (res_e != error.MissingModelPrefix or re.slice().len != 0) {
                    _ = self.failed.fetchAdd(1, .monotonic);
                    return;
                }
            }
        }
    };
    var wctx: WorkerCtx = .{
        .idx_a = &built_a.idx,
        .cfg_a = built_a.cfg,
        .qm_a = &built_a.qm,
        .idx_b = &built_b.idx,
        .cfg_b = built_b.cfg,
        .qm_b = &built_b.qm,
        .empty = &empty_idx,
    };
    const t1 = try std.Thread.spawn(.{}, WorkerCtx.runA, .{&wctx});
    const t2 = try std.Thread.spawn(.{}, WorkerCtx.runB, .{&wctx});
    t1.join();
    t2.join();
    try testing.expectEqual(@as(u32, 0), wctx.failed.load(.monotonic));
}

test "planOpen (#61): ple_mode auto is resident if the whole load plan fits the limit, otherwise cached, and load_bytes agrees" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const Mode = qwen4.ple_storage.PleMode;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try writeVerifyReadyHint4lHeaderDirOpts(a, tmp.dir, io, true, 8);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);

    const planFor = struct {
        fn run(dir: []const u8, c: qwen4.config.Config, mode: qwen4.ple_storage.PleModeOption, budget: u64, device_limit: u64) !exec_mod.MetalExecutor.OpenPlan {
            return exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, dir, c, .hint8, mode, 1, 8192, 512, .bf16, true, 1,budget, device_limit, null, null, true, null, null);
        }
    }.run;
    var resident = try planFor(model_dir, cfg, .resident, 0, 0);
    defer resident.deinit();
    var cached = try planFor(model_dir, cfg, .cached, 0, 0);
    defer cached.deinit();
    const full = resident.memory.loadBytes();
    try testing.expect(cached.memory.loadBytes() < full);

    const cases = [_]struct { budget: u64, device: u64, mode: Mode, text: []const u8 }{
        .{ .budget = 0, .device = 0, .mode = .resident, .text = "no memory limit is known" },
        .{ .budget = full, .device = 1, .mode = .resident, .text = "within the memory budget of" },
        .{ .budget = full - 1, .device = full, .mode = .cached, .text = "too much for the memory budget of" },
        .{ .budget = 0, .device = full, .mode = .resident, .text = "within the device memory limit of" },
        .{ .budget = 0, .device = full - 1, .mode = .cached, .text = "too much for the device memory limit of" },
        // Without a budget no plan is refused, even if the cached one is above the device's limit.
        .{ .budget = 0, .device = 1, .mode = .cached, .text = "too much for the device memory limit of" },
    };
    for (cases) |c| {
        var plan = try planFor(model_dir, cfg, .auto, c.budget, c.device);
        defer plan.deinit();
        try testing.expectEqual(c.mode, plan.resolved_ple_mode);
        try testing.expectEqual(if (c.mode == .resident) full else cached.memory.loadBytes(), plan.memory.loadBytes());
        const text = try std.fmt.allocPrint(a, "{f}", .{plan.ple_choice.?});
        try testing.expect(std.mem.indexOf(u8, text, c.text) != null);
        try testing.expect(std.mem.indexOf(u8, text, plan.resolved_ple_mode.name()) != null);
    }
    try testing.expectError(error.MemoryBudgetExceeded, planFor(model_dir, cfg, .auto, cached.memory.loadBytes() - 1, 0));
    try testing.expectError(error.MemoryBudgetExceeded, planFor(model_dir, cfg, .resident, full - 1, 0));

    // The server compares `load_bytes` with its budget before it calls `open`.
    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var ctx: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&ctx), .log = NoopHost.log, .wake = NoopHost.wake };
    var o: vt_mod.Open = .{
        .model_dir = vt_mod.Str.of(model_dir),
        .model_type = vt_mod.Str.of("qwen4_moe"),
        .config_json = vt_mod.Str.of(cfg_json),
        .context = 8192,
        .max_concurrent = 1,
        .memory_budget = full,
        .settings_json = .{},
        .options_json = vt_mod.Str.of("{\"ple_cache_mb\":1}"),
        .host = &host,
    };
    const load_bytes = vt_mod.loadVtableV3().load_bytes.?;
    var bytes: u64 = 0;
    try testing.expect(load_bytes(&o, &bytes).isOk());
    try testing.expectEqual(full, bytes);
    o.memory_budget = full - 1;
    try testing.expect(load_bytes(&o, &bytes).isOk());
    try testing.expectEqual(cached.memory.loadBytes(), bytes);
    o.memory_budget = 1;
    try testing.expect(load_bytes(&o, &bytes).isOk());
    try testing.expectEqual(cached.memory.loadBytes(), bytes);
}

test "planOpen: with prefill_chunk 0 the chunk is the largest size that fits the limit with the reserve, and load_bytes agrees" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const route = qwen4.route;
    const Mode = qwen4.ple_storage.PleMode;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try writeVerifyReadyHint4lHeaderDirOpts(a, tmp.dir, io, true, 8);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
    const context: u32 = 32768;

    const Planned = struct { chunk: u32, bytes: u64, mode: Mode };
    const planFor = struct {
        fn run(dir: []const u8, c: qwen4.config.Config, mode: qwen4.ple_storage.PleModeOption, ctx: u32, chunk: ?u32, budget: u64, device_limit: u64) !Planned {
            var plan = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, dir, c, .hint8, mode, 1, ctx, chunk, .bf16, true, 1, budget, device_limit, null, null, true, null, null);
            defer plan.deinit();
            try testing.expectEqual(plan.resolved_ple_mode, plan.ple_choice.?.mode);
            try testing.expectEqual(plan.resolved_chunk, plan.ple_choice.?.chunk);
            // A larger chunk that was tried and did not fit leaves nothing behind.
            try testing.expectEqual(plan.resolved_chunk, plan.scratch_peak.prefill_rows);
            try testing.expectEqual(plan.scratch_need_bytes, plan.scratch_peak.needBytes());
            return .{ .chunk = plan.resolved_chunk, .bytes = plan.memory.loadBytes(), .mode = plan.resolved_ple_mode };
        }
    }.run;

    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var host_ctx: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&host_ctx), .log = NoopHost.log, .wake = NoopHost.wake };
    var o: vt_mod.Open = .{
        .model_dir = vt_mod.Str.of(model_dir),
        .model_type = vt_mod.Str.of("qwen4_moe"),
        .config_json = vt_mod.Str.of(cfg_json),
        .context = context,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    const load_bytes = vt_mod.loadVtableV3().load_bytes.?;

    for ([_]struct { mode: qwen4.ple_storage.PleModeOption, json: []const u8 }{
        .{ .mode = .resident, .json = "{\"prefill_chunk\":0,\"ple_cache_mb\":1,\"ple_mode\":\"resident\"}" },
        .{ .mode = .cached, .json = "{\"prefill_chunk\":0,\"ple_cache_mb\":1,\"ple_mode\":\"cached\"}" },
    }) |m| {
        o.options_json = vt_mod.Str.of(m.json);
        for (route.PREFILL_CHUNKS, 0..) |size, i| {
            const set = try planFor(model_dir, cfg, m.mode, context, size, 0, 0);
            try testing.expectEqual(size, set.chunk);
            const limit = set.bytes + if (size == route.DEFAULT_PREFILL_CHUNK) 0 else route.PREFILL_CHUNK_RESERVE_BYTES;
            const next = route.PREFILL_CHUNKS[i -| 1];
            // The plan at the limit is the same as with the option set to that size.
            try testing.expectEqual(set, try planFor(model_dir, cfg, m.mode, context, null, limit, 0));
            // Without a budget, the limit of the device counts.
            try testing.expectEqual(set, try planFor(model_dir, cfg, m.mode, context, null, 0, limit));
            const below = planFor(model_dir, cfg, m.mode, context, null, limit - 1, 0);
            if (size == route.DEFAULT_PREFILL_CHUNK)
                try testing.expectError(error.MemoryBudgetExceeded, below)
            else
                try testing.expectEqual(next, (try below).chunk);

            for ([_]u64{ limit, limit - 1 }) |budget| {
                var bytes: u64 = 0;
                o.memory_budget = budget;
                try testing.expect(load_bytes(&o, &bytes).isOk());
                const opened = planFor(model_dir, cfg, m.mode, context, null, budget, 0) catch {
                    try testing.expectEqual(set.bytes, bytes); // `open` refuses, and the server sees why
                    continue;
                };
                try testing.expectEqual(opened.bytes, bytes);
            }
        }
        // No limit is known.
        try testing.expectEqual(route.PREFILL_CHUNK_WITHOUT_LIMIT, (try planFor(model_dir, cfg, m.mode, context, null, 0, 0)).chunk);
    }

    // An option wins, even if a larger chunk fits.
    const plenty: u64 = 1 << 40;
    try testing.expectEqual(@as(u32, 1000), (try planFor(model_dir, cfg, .resident, context, 1000, plenty, 0)).chunk);
    // A chunk is never longer than the context, and a size cut to the context is still tried.
    for ([_]u32{ 256, 512, 1000, 5000, 16384 }) |ctx| {
        try testing.expectEqual(ctx, (try planFor(model_dir, cfg, .resident, ctx, null, plenty, 0)).chunk);
    }

    // A size that the pack cannot run is skipped.
    {
        const smallest = route.DEFAULT_PREFILL_CHUNK;
        var plan = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, 1, context, smallest, .bf16, true, 1, 0, 0, null, null, true, null, null);
        defer plan.deinit();
        try testing.expectEqual(smallest, plan.largest_served_chunk);
        plan.largest_served_chunk = 4096;
        var buf: [route.PREFILL_CHUNKS.len]u32 = undefined;
        try testing.expectEqualSlices(u32, &.{ 512, 2048, 4096 }, plan.servedChunks(&buf));
    }

    // `ple_mode` auto (#399): the table stays in memory if there is room for a chunk of 2048 beside it. One byte less,
    // and it goes to disk for a larger chunk.
    const good = try planFor(model_dir, cfg, .resident, context, 2048, 0, 0);
    const room = good.bytes + route.PREFILL_CHUNK_RESERVE_BYTES;
    try testing.expectEqual(good, try planFor(model_dir, cfg, .auto, context, null, room, 0));
    const larger = try planFor(model_dir, cfg, .auto, context, null, room - 1, 0);
    try testing.expectEqual(Mode.cached, larger.mode);
    try testing.expect(larger.chunk >= 2048);
    try testing.expectEqual(larger, try planFor(model_dir, cfg, .cached, context, null, room - 1, 0));
    o.options_json = vt_mod.Str.of("{\"ple_cache_mb\":1}");
    for ([_]Planned{ good, larger }, [_]u64{ room, room - 1 }) |opened, budget| {
        var bytes: u64 = 0;
        o.memory_budget = budget;
        try testing.expect(load_bytes(&o, &bytes).isOk());
        try testing.expectEqual(opened.bytes, bytes);
    }
    // The user's options win.
    const kept = try planFor(model_dir, cfg, .resident, context, null, room - 1, 0);
    try testing.expectEqual(Planned{ .chunk = 512, .bytes = kept.bytes, .mode = .resident }, kept);
    const set = try planFor(model_dir, cfg, .auto, context, 512, room - 1, 0);
    try testing.expectEqual(kept, set);

    // If the user's option makes the load too large, the refusal names it with a value that fits.
    const disk = try planFor(model_dir, cfg, .cached, context, 512, 0, 0);
    const large = try planFor(model_dir, cfg, .resident, context, 18432, 0, 0);
    const large_disk = try planFor(model_dir, cfg, .cached, context, 18432, 0, 0);
    for ([_]struct { mode: qwen4.ple_storage.PleModeOption, chunk: ?u32, budget: u64, says: []const u8 }{
        .{ .mode = .resident, .chunk = null, .budget = kept.bytes - 1, .says = "chunk=512 (ple_mode=cached fits): " },
        .{ .mode = .resident, .chunk = 18432, .budget = large.bytes - 1, .says = "chunk=18432 (ple_mode=cached fits): " },
        .{ .mode = .cached, .chunk = 18432, .budget = large_disk.bytes - 1, .says = "chunk=18432 (prefill_chunk=" },
        .{ .mode = .auto, .chunk = 18432, .budget = disk.bytes, .says = "chunk=18432 (prefill_chunk=512 fits): " },
        .{ .mode = .resident, .chunk = 18432, .budget = disk.bytes, .says = "chunk=18432 (ple_mode=cached with prefill_chunk=512 fits): " },
        .{ .mode = .resident, .chunk = 18432, .budget = disk.bytes - 1, .says = "chunk=18432: " },
        .{ .mode = .auto, .chunk = null, .budget = disk.bytes - 1, .says = "chunk=512: " },
    }) |c| {
        var r: mw.Refusal = .{};
        try testing.expectError(error.MemoryBudgetExceeded, exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, c.mode, 1, context, c.chunk, .bf16, true, 1, c.budget, 0, null, null, true, null, &r));
        errdefer std.debug.print("{s}\n", .{r.slice()});
        try testing.expect(std.mem.indexOf(u8, r.slice(), c.says) != null);
    }
}

test "planOpen: 1M context load_bytes agrees with open and core-floor tile height leaves <=64-core Macs and <=512K untouched" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try writeVerifyReadyHint4lHeaderDirOpts(a, tmp.dir, io, true, 8);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var cfg = try qwen4.config.parseConfigJson(a, cfg_json);
    cfg.max_position_embeddings = 1_048_576;

    const cfg_json_1m = try std.mem.replaceOwned(u8, a, cfg_json, "\"max_position_embeddings\":32768", "\"max_position_embeddings\":1048576");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json_1m });

    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var host_ctx: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&host_ctx), .log = NoopHost.log, .wake = NoopHost.wake };
    var o: vt_mod.Open = .{
        .model_dir = vt_mod.Str.of(model_dir),
        .model_type = vt_mod.Str.of("qwen4_moe"),
        .config_json = vt_mod.Str.of(cfg_json_1m),
        .context = 1_048_576,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = vt_mod.Str.of("{\"prefill_chunk\":18432,\"ple_mode\":\"resident\"}"),
        .host = &host,
    };
    const load_bytes = vt_mod.loadVtableV3().load_bytes.?;
    var reported_1m: u64 = 0;
    try testing.expect(load_bytes(&o, &reported_1m).isOk());

    // Match `vtable.load_bytes` device profile lookup so this comparison is host-independent
    // across Linux (no Metal device), Paravirtual CI Macs, <=64-core laptops, and 80-core M5 Ultra.
    var dev_profile: ?@TypeOf(M5_ULTRA.profile) = null;
    if (qwen4.gpu_device.openDefaultDevice(null) catch null) |dev_val| {
        var dev = dev_val;
        defer dev.deinit();
        dev_profile = .fromDevice(&dev);
    }
    var plan_1m = try exec_mod.MetalExecutor.planOpenWithOptions(
        testing.allocator,
        model_dir,
        cfg,
        .hint8,
        .resident,
        1,
        1_048_576,
        18_432,
        .bf16,
        true,
        1,
        0,
        0,
        null,
        dev_profile,
        true,
        null,
        null,
    );
    defer plan_1m.deinit();
    try testing.expectEqual(plan_1m.memory.loadBytes(), reported_1m);
    if (dev_profile) |dp| try testing.expectEqual(dp.gpu_cores, plan_1m.planned_gpu_cores);

    // Per-device core floor via DeviceProfile: identical at <=512K for 40c vs 80c; +32 MiB at 1M on 80c only.
    var p512_40 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, 1, 524_288, 18_432, .bf16, true, 1, 0, 0, null, .{ .arch_size = 'c', .gpu_cores = 40 }, true, null, null);
    defer p512_40.deinit();
    var p512_80 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, 1, 524_288, 18_432, .bf16, true, 1, 0, 0, null, .{ .arch_size = 'd', .gpu_cores = 80 }, true, null, null);
    defer p512_80.deinit();
    try testing.expectEqual(p512_40.memory.loadBytes(), p512_80.memory.loadBytes());
    try testing.expectEqual(@as(u32, 40), p512_40.planned_gpu_cores);
    try testing.expectEqual(@as(u32, 80), p512_80.planned_gpu_cores);

    var p1m_40 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, 1, 1_048_576, 18_432, .bf16, true, 1, 0, 0, null, .{ .arch_size = 'c', .gpu_cores = 40 }, true, null, null);
    defer p1m_40.deinit();
    var p1m_80 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, 1, 1_048_576, 18_432, .bf16, true, 1, 0, 0, null, .{ .arch_size = 'd', .gpu_cores = 80 }, true, null, null);
    defer p1m_80.deinit();
    try testing.expectEqual(p1m_40.memory.loadBytes() + 32 * 1024 * 1024, p1m_80.memory.loadBytes());
    try testing.expectEqual(@as(u32, 40), p1m_40.planned_gpu_cores);
    try testing.expectEqual(@as(u32, 80), p1m_80.planned_gpu_cores);

    // Non-NAX (f32 scores): core floor does not apply, so 40c and 80c stay identical at 512K and 1M.
    var p1m_80_nonax = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, 1, 1_048_576, 18_432, .bf16, true, 1, 0, 0, null, .{ .arch_size = 'd', .gpu_cores = 80 }, false, null, null);
    defer p1m_80_nonax.deinit();
    var p1m_40_nonax = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, 1, 1_048_576, 18_432, .bf16, true, 1, 0, 0, null, .{ .arch_size = 'c', .gpu_cores = 40 }, false, null, null);
    defer p1m_40_nonax.deinit();
    try testing.expectEqual(p1m_40_nonax.memory.loadBytes(), p1m_80_nonax.memory.loadBytes());
}

test "planOpen (#145): a large prefill chunk gives larger MTP observe passes, without more scratch" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const fd = qwen4.routes.forward_dataflow;
    const mtp = qwen4.drafter_mtp;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try writeOq4eHeaderDir(a, tmp.dir, io, .{});
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
    const context: u32 = 32768;
    var failed: u32 = 0;
    for ([_]struct { chunk: u32, rows: u32 }{
        .{ .chunk = 100, .rows = 256 },
        .{ .chunk = 512, .rows = 256 },
        .{ .chunk = 2048, .rows = 512 },
        .{ .chunk = 8192, .rows = 2048 },
        .{ .chunk = 18432, .rows = 4096 },
    }) |tc| {
        var p = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .oq4e, .auto, null, context, tc.chunk, .bf16, true, 1, 0, 0, null, null, true, null, null);
        defer p.deinit();
        if (p.mtp_observe_rows != tc.rows) {
            std.debug.print("chunk {d}: passes of {d} rows, expected {d}\n", .{ tc.chunk, p.mtp_observe_rows, tc.rows });
            failed += 1;
        }
        var spec: mtp.MtpScratchSpec = .{ .cfg = p.resolved_cfg, .active_route = .oq4e, .max_prefill_chunk = tc.chunk, .context_window = context, .sh_inter = p.sh_inter };
        const with_256 = mtp.requiredChainedScratchBytes(spec);
        spec.observe_rows = p.mtp_observe_rows;
        const planned = mtp.requiredChainedScratchBytes(spec);
        try testing.expectEqual(planned, p.drafter_chained_scratch_bytes);
        // The passes of the plan fit into the arena that passes of 256 rows need.
        for ([_]u64{ with_256, planned }) |after| {
            var peak = fd.ScratchPeak.init(onePromptRow(&p), 1, .{ .after_prefill = after });
            peak.extendPrefill(tc.chunk);
            try testing.expect(peak.needBytes() <= p.scratch_need_bytes);
        }

        // A plan that grows to this chunk chooses the same passes: the chunks tried before and after it do not count.
        if (tc.chunk < qwen4.route.DEFAULT_PREFILL_CHUNK) continue;
        const limit = p.memory.loadBytes() + qwen4.route.PREFILL_CHUNK_RESERVE_BYTES;
        var grown = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .oq4e, .resident, null, context, null, .bf16, true, 1, limit, 0, null, null, true, null, null);
        defer grown.deinit();
        try testing.expectEqual(tc.chunk, grown.resolved_chunk);
        try testing.expectEqual(p.mtp_observe_rows, grown.mtp_observe_rows);
        try testing.expectEqual(p.drafter_chained_scratch_bytes, grown.drafter_chained_scratch_bytes);
        try testing.expectEqual(p.memory.loadBytes(), grown.memory.loadBytes());
    }
    try testing.expectEqual(@as(u32, 0), failed);
}

test "servesRows: a layout without a kernel for that many rows is no error, a matrix of the wrong size is one" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var built = try buildSmallIndex(a);
    var planned = try mw.planServableWeightsDetailed(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, .{});
    defer planned.deinit();
    const profile = M5_ULTRA.profile;
    try testing.expect(try mw.servesRows(&planned.weights, built.cfg, .{ .profile = profile, .max_rows = 18432 }));

    // A matrix of the wrong size is an error for every chunk, not a reason to take a smaller one.
    const gate = &planned.weights.layers[0].moe.shared_gate.affine;
    gate.bits = 4;
    gate.group_size = 32;
    try testing.expectError(error.InvalidDimensions, mw.servesRows(&planned.weights, built.cfg, .{ .profile = profile, .max_rows = 1 }));

    // The right size for 4 bits and groups of 32, but no kernel for 2 rows.
    gate.w_q.shape[1] = 2048 * 4 / 32;
    gate.scales.shape[1] = 2048 / 32;
    gate.biases.shape[1] = 2048 / 32;
    try testing.expect(try mw.servesRows(&planned.weights, built.cfg, .{ .profile = profile, .max_rows = 1 }));
    try testing.expect(!try mw.servesRows(&planned.weights, built.cfg, .{ .profile = profile, .max_rows = 2 }));
}

test "vtable (#177): load_bytes, context_for and open use one context length, never more than the model's maximum" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base_json = try writeVerifyReadyHint4lHeaderDir(a, tmp.dir, io);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var no_weights = testing.tmpDir(.{});
    defer no_weights.cleanup();
    const cfg_only_dir = try no_weights.dir.realPathFileAlloc(io, ".", a);

    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var ctx: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&ctx), .log = NoopHost.log, .wake = NoopHost.wake };
    const vt = vt_mod.loadVtableV3();

    const max_key = "\"max_position_embeddings\":32768,";
    try testing.expect(std.mem.indexOf(u8, base_json, max_key) != null);
    for ([_]struct { max_key: []const u8, requested: u32, expected: u32 }{
        .{ .max_key = "\"max_position_embeddings\":4096,", .requested = 8192, .expected = 4096 },
        .{ .max_key = "\"max_position_embeddings\":4096,", .requested = 0, .expected = 4096 },
        .{ .max_key = "\"max_position_embeddings\":4096,", .requested = 1024, .expected = 1024 },
        // Without the key, the config reader takes 32768.
        .{ .max_key = "", .requested = 65536, .expected = 32768 },
        .{ .max_key = "\"max_position_embeddings\":4294967295,", .requested = 1048576, .expected = 1048576 },
    }) |tc| {
        const cfg_json = try std.mem.replaceOwned(u8, a, base_json, max_key, tc.max_key);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
        try no_weights.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var o: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(cfg_json),
            .context = tc.requested,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            // A served chunk above every clamped context below 1M (<= COOP_B256_MAX_SERVED_ROWS=63488):
            // it must follow the clamped context, not the requested one.
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":63488}"),
            .host = &host,
        };
        var out_ctx: u32 = 0;
        try testing.expect(vt.context_for.?(&o, &out_ctx).isOk());
        try testing.expectEqual(tc.expected, out_ctx);

        const chunk = qwen4.route.resolvePrefillChunk(qwen4.model_weights.COOP_B256_MAX_SERVED_ROWS, tc.expected);
        var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, tc.expected, chunk, 1, 0, null, null, true, null, null);
        defer plan.deinit();
        var bytes: u64 = 0;
        try testing.expect(vt.load_bytes.?(&o, &bytes).isOk());
        try testing.expectEqual(plan.memory.loadBytes(), bytes);

        // In a host test, `open` without weights gives a handle without an executor.
        o.model_dir = vt_mod.Str.of(cfg_only_dir);
        var info: vt_mod.QsModelInfo = .{};
        var verdict: vt_mod.Verdict = .{};
        const h = vt.open.?(&o, &info, &verdict) orelse return error.TestUnexpectedResult;
        defer vt.close.?(h);
        try testing.expectEqual(tc.expected, info.context_window);
        try testing.expectEqual(chunk, info.prefill_chunk_size);
    }

    // A longer context is refused before any size is computed from it.
    const cfg_json = try std.mem.replaceOwned(u8, a, base_json, max_key, "\"max_position_embeddings\":4294967295,");
    try no_weights.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    for ([_]u32{ 1048577, 1 << 31, std.math.maxInt(u32) }) |requested| {
        const o: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(cfg_only_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(cfg_json),
            .context = requested,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\"}"),
            .host = &host,
        };
        var out_ctx: u32 = 0;
        var bytes: u64 = 0;
        var info: vt_mod.QsModelInfo = .{};
        var opened: vt_mod.Verdict = .{};
        const h = vt.open.?(&o, &info, &opened);
        defer if (h) |p| vt.close.?(p);
        try testing.expect(h == null);
        for ([_]vt_mod.Verdict{ opened, vt.context_for.?(&o, &out_ctx), vt.load_bytes.?(&o, &bytes) }) |v| {
            try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v.code);
            try testing.expect(std.mem.indexOf(u8, v.whySlice(), "1048576 tokens") != null);
        }
    }
}

test "planOpen (#53): ple_mode cached omits wired PLE bytes, sizes the row cache, and fails closed on invalid value" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    // 1. HINT8 .cached has 0 PLE bytes in weights_arena; .resident includes the full in-checkpoint
    //    PLE table in weights_arena.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeVerifyReadyHint4lHeaderDirOpts(a, tmp.dir, io, true, 8);
        const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);

        var plan_default = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .cached, null, 8192, 512, .bf16, true, 1,0, 0, null, null, true, null, null);
        defer plan_default.deinit();
        var plan_res = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, null, 8192, 512, .bf16, true, 1,0, 0, null, null, true, null, null);
        defer plan_res.deinit();

        try testing.expectEqual(qwen4.ple_storage.PleMode.cached, plan_default.resolved_ple_mode);
        try testing.expectEqual(qwen4.ple_storage.PleMode.resident, plan_res.resolved_ple_mode);
        try testing.expect(plan_default.ple_table_bytes > 0);
        try testing.expectEqual(plan_default.ple_table_bytes, plan_res.ple_table_bytes);
        try testing.expect(plan_res.memory.bytes(.weights) > plan_default.memory.bytes(.weights));
        try testing.expectEqual(@as(u64, 0), plan_default.memory.bytes(.ple_table));
        try testing.expect(plan_res.memory.bytes(.plain_scratch) > 0);
        try testing.expectEqual(@as(u64, 0), plan_default.memory.bytes(.plain_scratch));

        // Hot-row cache sizing: default (.cached) allocates > 0 and <= table raw bytes;
        // ple_cache_mb=0 and .resident allocate 0; oversized ple_cache_mb is capped to table size.
        try testing.expect(plan_default.memory.bytes(.ple_cache) > 0);
        try testing.expect(plan_default.memory.bytes(.ple_cache) <= plan_default.ple_raw_bytes);
        // The read-ahead buffer holds one chunk (512) of rows (2048 BF16 values), and counts too.
        const prefetch_bytes: u64 = 512 * 2048 * 2;
        try testing.expectEqual(gpuBytes(&plan_default) + plan_default.memory.bytes(.ple_cache) + prefetch_bytes, plan_default.memory.loadBytes());
        try testing.expectEqual(@as(u64, 0), plan_res.memory.bytes(.ple_cache));
        try testing.expectEqual(gpuBytes(&plan_res), plan_res.memory.loadBytes());

        // R3: the budget check MUST count the PLE cache: 1 byte below the plan is still more than the GPU memory, yet it MUST refuse
        // with MemoryBudgetExceeded. The exact plan passes.
        try testing.expect(plan_default.memory.loadBytes() - 1 >= gpuBytes(&plan_default));
        var ref_r3: mw.Refusal = .{};
        try testing.expectError(
            error.MemoryBudgetExceeded,
            exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .cached, null, 8192, 512, .bf16, true, 1, plan_default.memory.loadBytes() - 1, 0, null, null, true, null, &ref_r3),
        );
        try testing.expect(std.mem.indexOf(u8, ref_r3.slice(), "ple_cache=") != null);
        var plan_exact_r3 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .cached, null, 8192, 512, .bf16, true, 1, plan_default.memory.loadBytes(), 0, null, null, true, null, null);
        defer plan_exact_r3.deinit();

        var plan_zero_cache = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .cached, 0, 8192, 512, .bf16, true, 1,0, 0, null, null, true, null, null);
        defer plan_zero_cache.deinit();
        try testing.expectEqual(@as(u64, 0), plan_zero_cache.memory.bytes(.ple_cache));
        try testing.expectEqual(gpuBytes(&plan_zero_cache) + prefetch_bytes, plan_zero_cache.memory.loadBytes());

        // A chunk of 9 rows needs 36 KiB; the allocation takes whole 16 KiB pages, so the plan counts 48 KiB.
        var plan_small_chunk = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .cached, 0, 8192, 9, .bf16, true, 1, 0, 0, null, null, true, null, null);
        defer plan_small_chunk.deinit();
        try testing.expectEqual(@as(u64, 48 * 1024), plan_small_chunk.memory.bytes(.ple_read_ahead));
        try testing.expectEqual(gpuBytes(&plan_small_chunk) + 48 * 1024, plan_small_chunk.memory.loadBytes());

        var plan_huge_cache = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .cached, 999_999, 8192, 512, .bf16, true, 1,0, 0, null, null, true, null, null);
        defer plan_huge_cache.deinit();
        try testing.expect(plan_huge_cache.memory.bytes(.ple_cache) > 0);
        try testing.expect(plan_huge_cache.memory.bytes(.ple_cache) <= plan_huge_cache.ple_raw_bytes);

        var plan_res_with_mb = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, 256, 8192, 512, .bf16, true, 1,0, 0, null, null, true, null, null);
        defer plan_res_with_mb.deinit();
        try testing.expectEqual(@as(u64, 0), plan_res_with_mb.memory.bytes(.ple_cache));

        // vtable load_bytes must include the PLE cache (R3), match "cached" and "resident",
        // and reject invalid ple_mode / ple_cache_mb.
        const DummyHost = struct {
            fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
            fn wake(_: *anyopaque) callconv(.c) void {}
        };
        var dummy: u8 = 0;
        const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = DummyHost.log, .wake = DummyHost.wake };
        const vt = vt_mod.loadVtableV3();
        var lb_default: u64 = 0;
        const o_def: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"ple_mode\":\"cached\",\"prefill_chunk\":512}"),
            .host = &host,
        };
        try testing.expect(vt.load_bytes.?(&o_def, &lb_default).isOk());
        try testing.expectEqual(plan_default.memory.loadBytes(), lb_default);

        // Omitting prefill_chunk defaults to auto (0), matching planOpenWithOptions(..., null, ...).
        var plan_auto = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .cached, null, 8192, null, .bf16, true, 1, 0, 0, null, null, true, null, null);
        defer plan_auto.deinit();
        try testing.expectEqual(@as(u32, qwen4.route.PREFILL_CHUNK_WITHOUT_LIMIT), plan_auto.resolved_chunk);
        var o_auto = o_def;
        o_auto.options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"ple_mode\":\"cached\"}");
        var lb_auto: u64 = 0;
        try testing.expect(vt.load_bytes.?(&o_auto, &lb_auto).isOk());
        try testing.expectEqual(plan_auto.memory.loadBytes(), lb_auto);

        var lb_zero_cache: u64 = 0;
        var o_zero_cache = o_def;
        o_zero_cache.options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"ple_mode\":\"cached\",\"ple_cache_mb\":0,\"prefill_chunk\":512}");
        try testing.expect(vt.load_bytes.?(&o_zero_cache, &lb_zero_cache).isOk());
        try testing.expectEqual(plan_zero_cache.memory.loadBytes(), lb_zero_cache);
        try testing.expectEqual(lb_zero_cache + plan_default.memory.bytes(.ple_cache), lb_default);

        var lb_res: u64 = 0;
        var o_res = o_def;
        o_res.options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"ple_mode\":\"resident\",\"prefill_chunk\":512}");
        try testing.expect(vt.load_bytes.?(&o_res, &lb_res).isOk());
        try testing.expectEqual(plan_res.memory.loadBytes(), lb_res);

        var lb_bad: u64 = 0;
        var o_bad = o_def;
        o_bad.options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"ple_mode\":\"mmap\"}");
        const v_bad = vt.load_bytes.?(&o_bad, &lb_bad);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v_bad.code);

        var lb_bad_mb: u64 = 0;
        var o_bad_mb = o_def;
        o_bad_mb.options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"ple_cache_mb\":-1}");
        const v_bad_mb = vt.load_bytes.?(&o_bad_mb, &lb_bad_mb);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v_bad_mb.code);
    }

    // 2. oq4e auto without a known limit is .resident; explicit .cached plans no arena for the external table
    //    while still validating the external PLE table and recording ple_table_bytes > 0.
    {
        var model_tmp = testing.tmpDir(.{});
        defer model_tmp.cleanup();
        const cfg_json = try writeOq4eHeaderDir(a, model_tmp.dir, io, .{ .omit_ple_table = true });
        const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

        var ple_tmp = testing.tmpDir(.{});
        defer ple_tmp.cleanup();
        const ple_entries = [_]HdrEntry{
            .{ .name = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight", .dtype = "U32", .shape = &.{ 10000, 16 } },
            .{ .name = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales", .dtype = "BF16", .shape = &.{ 10000, 2 } },
            .{ .name = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases", .dtype = "BF16", .shape = &.{ 10000, 2 } },
        };
        try writeHeaderOnlySafetensors(a, ple_tmp.dir, io, "model.safetensors", &ple_entries);
        const ple_dir = try ple_tmp.dir.realPathFileAlloc(io, ".", a);
        const ple_dir_z = try std.fmt.allocPrintSentinel(a, "{s}", .{ple_dir}, 0);

        _ = c_env.setenv("MLX_SERVE_QWEN4_NGRAM_TABLE", ple_dir_z.ptr, 1);
        defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");

        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var plan_oq_def = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .oq4e, .auto, null, 8192, 512, .bf16, true, 1,0, 0, null, null, true, null, null);
        defer plan_oq_def.deinit();
        var plan_oq_cached = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .oq4e, .cached, null, 8192, 512, .bf16, true, 1,0, 0, null, null, true, null, null);
        defer plan_oq_cached.deinit();

        try testing.expectEqual(qwen4.ple_storage.PleMode.resident, plan_oq_def.resolved_ple_mode);
        try testing.expectEqual(qwen4.ple_storage.PleMode.cached, plan_oq_cached.resolved_ple_mode);
        try testing.expect(plan_oq_def.memory.bytes(.ple_table) > 0);
        try testing.expectEqual(@as(u64, 0), plan_oq_cached.memory.bytes(.ple_table));
        try testing.expectEqual(plan_oq_def.ple_table_bytes, plan_oq_cached.ple_table_bytes);
        // The steps queued ahead need a resident table, so a cached one gets no arenas for them.
        for ([_]qwen4.memory_plan.Part{ .plain_scratch, .mtp_draft }) |part| {
            try testing.expect(plan_oq_def.memory.bytes(part) > 0);
            try testing.expectEqual(@as(u64, 0), plan_oq_cached.memory.bytes(part));
        }
    }

    // 2b. R1: PLE table whose gather width (`ple_emb_dim / ple_n_heads = 128`) differs from the
    //     table/cache row width (BF16 `[10000, 64]` -> width 64) MUST fail closed with PleRowWidthMismatch.
    {
        var model_tmp = testing.tmpDir(.{});
        defer model_tmp.cleanup();
        const cfg_json = try writeOq4eHeaderDir(a, model_tmp.dir, io, .{ .omit_ple_table = true });
        const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

        var ple_tmp = testing.tmpDir(.{});
        defer ple_tmp.cleanup();
        const bad_ple_entries = [_]HdrEntry{
            .{ .name = "language_model.model.layers.1.ple.ple_embedding.weight", .dtype = "BF16", .shape = &.{ 10000, 64 } },
        };
        try writeHeaderOnlySafetensors(a, ple_tmp.dir, io, "model.safetensors", &bad_ple_entries);
        const ple_dir = try ple_tmp.dir.realPathFileAlloc(io, ".", a);
        const ple_dir_z = try std.fmt.allocPrintSentinel(a, "{s}", .{ple_dir}, 0);

        _ = c_env.setenv("MLX_SERVE_QWEN4_NGRAM_TABLE", ple_dir_z.ptr, 1);
        defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");

        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var ref_r1: mw.Refusal = .{};
        try testing.expectError(
            error.PleRowWidthMismatch,
            exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .oq4e, .cached, 256, 8192, 512, .bf16, true, 1,0, 0, null, null, true, null, &ref_r1),
        );
        try testing.expect(std.mem.indexOf(u8, ref_r1.slice(), "64") != null);

        const DummyHost = struct {
            fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
            fn wake(_: *anyopaque) callconv(.c) void {}
        };
        var dummy: u8 = 0;
        const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = DummyHost.log, .wake = DummyHost.wake };
        const vt = vt_mod.loadVtableV3();
        var lb_mismatch: u64 = 0;
        const o_mm: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"oq4e\",\"ple_mode\":\"cached\"}"),
            .host = &host,
        };
        const v_mm = vt.load_bytes.?(&o_mm, &lb_mismatch);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v_mm.code);
    }

    // 3. B3: rdna_gguf defaults .resident and refuses explicit ple_mode="cached" fail-closed.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const gguf_cfg_json =
            \\{"model_type":"qwen4_moe","rdna_gguf":true,"text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
            \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"hc_count":4,
            \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}}
        ;
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = gguf_cfg_json });
        const gguf_dir = try tmp.dir.realPathFileAlloc(io, ".", a);

        var eng_rdna = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
            .model_dir = gguf_dir,
            .options_json = "{\"route\":\"rdna_gguf\"}",
            .context_window = 8192,
            .max_concurrent = 1,
        });
        defer eng_rdna.close();
        try testing.expectEqual(qwen4.ple_storage.PleModeOption.resident, eng_rdna.ple_mode);

        // `ple_mode` applies to `rdna_gguf`: `auto` and `resident` open cleanly even when pinned,
        // and `cached` is refused by `pleModeForRoute` with `UnsupportedPleModeForRoute` (never
        // generic `OffRouteOptionRefused`).
        for ([_][]const u8{
            "{\"route\":\"rdna_gguf\",\"ple_mode\":\"auto\"}",
            "{\"route\":\"rdna_gguf\",\"ple_mode\":\"resident\"}",
        }) |ok_json| {
            var eng_ok = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
                .model_dir = gguf_dir,
                .options_json = ok_json,
                .context_window = 8192,
                .max_concurrent = 1,
            });
            defer eng_ok.close();
            try testing.expectEqual(qwen4.ple_storage.PleModeOption.resident, eng_ok.ple_mode);
        }

        try testing.expectError(error.UnsupportedPleModeForRoute, qwen4.engine.Engine.openFromDir(testing.allocator, .{
            .model_dir = gguf_dir,
            .options_json = "{\"route\":\"rdna_gguf\",\"ple_mode\":\"cached\"}",
            .context_window = 8192,
            .max_concurrent = 1,
        }));

        try testing.expectError(error.UnsupportedPleModeForRoute, qwen4.engine.Engine.openFromDir(testing.allocator, .{
            .model_dir = gguf_dir,
            .options_json = "{\"route\":\"auto\",\"ple_mode\":\"cached\"}",
            .context_window = 8192,
            .max_concurrent = 1,
            .backend = .rdna,
        }));

        const DummyHost = struct {
            fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
            fn wake(_: *anyopaque) callconv(.c) void {}
        };
        var dummy: u8 = 0;
        const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = DummyHost.log, .wake = DummyHost.wake };
        const vt = vt_mod.loadVtableV3();
        var lb_rdna: u64 = 0;
        const o_rdna_bad: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(gguf_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(gguf_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"rdna_gguf\",\"ple_mode\":\"cached\"}"),
            .host = &host,
        };
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, vt.load_bytes.?(&o_rdna_bad, &lb_rdna).code);
    }
}

test "AMD (#418): load_bytes and open refuse the same draft model, before they read the weights of the model" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    // 4 layers and 4 tokens, and most weights are missing. A draft model that passes gets to that.
    const model = try qwen4.pack_config.buildBaselineQwen4Gguf(a, null);
    const good: hint_layout.Drafter = .{ .layers = 5, .target_layers = &.{ 0, 1, 2, 2, 2 }, .conv = true };
    const no_conv: hint_layout.Drafter = .{ .layers = 5, .target_layers = &.{ 0, 1, 2, 2, 2 } };
    const four_layers: hint_layout.Drafter = .{ .layers = 4, .target_layers = &.{ 0, 1, 2, 2, 2 }, .conv = true };
    const small_vocab: hint_layout.Drafter = .{ .layers = 5, .vocab = 3, .target_layers = &.{ 0, 1, 2, 2, 2 }, .conv = true };
    const late_tap: hint_layout.Drafter = .{ .layers = 5, .target_layers = &.{ 0, 1, 2, 3, 9 }, .conv = true };
    const up = "layers.4.mlp.up_proj.weight";

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = DummyHost.log, .wake = DummyHost.wake };
    const vt = vt_mod.loadVtableV3();

    var wrong: u32 = 0;
    for ([_]struct {
        drafter: ?hint_layout.Drafter = good,
        weights: bool = true,
        /// Takes the place of `up`. Without a shape, `up` is left out.
        entry: ?struct { dtype: []const u8 = "BF16", shape: []const u64 = &.{} } = null,
        window: []const u8 = "",
        about_draft: bool = true,
        why: []const u8,
    }{
        .{ .about_draft = false, .why = "output_hc_norm.weight: the tensor is missing" },
        .{ .drafter = null, .why = "drafter folder" },
        .{ .drafter = four_layers, .why = "config.json: num_hidden_layers is 4, it must be 5 on this GPU" },
        .{ .drafter = no_conv, .why = "conv_kernel_size is 0, it must be 2 on this GPU" },
        .{ .drafter = small_vocab, .why = "config.json: vocab_size is 3, it must be at least 4" },
        .{ .drafter = late_tap, .why = "target_layer_ids" },
        .{ .weights = false, .why = "" },
        .{ .entry = .{}, .why = "the weights have no tensor '" ++ up ++ "'" },
        .{ .entry = .{ .shape = &.{ 2048, 2048 } }, .why = "tensor '" ++ up ++ "' has shape { 2048, 2048 }, it must be { 6144, 2048 }" },
        .{ .entry = .{ .dtype = "F32", .shape = &.{ 6144, 2048 } }, .why = "tensor '" ++ up ++ "' has the type F32, it must be BF16" },
        .{ .window = ",\"drafter_window\":4", .why = "drafter_window" },
    }) |c| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "model");
        try tmp.dir.writeFile(io, .{ .sub_path = "model/model.gguf", .data = model });
        {
            // The headers name more bytes than the test writes.
            var file = try tmp.dir.openFile(io, "model/model.gguf", .{ .mode = .read_write });
            defer file.close(io);
            try file.setLength(io, 512 * 1024 * 1024);
        }
        if (c.drafter) |d| {
            const pack = try hint_layout.drafter(a, d);
            var entries: std.ArrayList(HdrEntry) = .empty;
            for (pack.entries) |e| {
                const other = if (std.mem.eql(u8, e.name, up)) c.entry else null;
                if (other) |o| {
                    if (o.shape.len > 0) try entries.append(a, .{ .name = e.name, .dtype = o.dtype, .shape = o.shape });
                } else try entries.append(a, e);
            }
            try tmp.dir.createDirPath(io, "draft");
            var dir = try tmp.dir.openDir(io, "draft", .{});
            defer dir.close(io);
            try dir.writeFile(io, .{ .sub_path = "config.json", .data = pack.config_json });
            if (c.weights) try writeHeaderOnlySafetensors(a, dir, io, "model.safetensors", entries.items);
        }
        for ([_][]const u8{ "", ",\"prefill_chunk\":512" }) |chunk| {
            const args: vt_mod.Open = .{
                .model_dir = vt_mod.Str.of(try tmp.dir.realPathFileAlloc(io, "model", a)),
                .model_type = vt_mod.Str.of("qwen4_moe"),
                .config_json = .{},
                .context = 4096,
                .max_concurrent = 1,
                .memory_budget = 0,
                .settings_json = .{},
                .options_json = vt_mod.Str.of(try std.fmt.allocPrint(a, "{{\"draft_model\":\"../draft\"{s}{s}}}", .{ c.window, chunk })),
                .host = &host,
            };
            var bytes: u64 = 0;
            const loaded = vt.load_bytes.?(&args, &bytes);
            var info: vt_mod.QsModelInfo = .{};
            var opened: vt_mod.Verdict = .{};
            if (vt.open.?(&args, &info, &opened)) |h| vt.close.?(h);
            // Without a GPU `open` does not come to the weights of the model.
            if (!c.about_draft) opened = loaded;
            for ([_]*const vt_mod.Verdict{ &loaded, &opened }) |v| {
                if (!v.isOk() and v.code == loaded.code and (c.about_draft or v.code == .unsupported) and std.mem.eql(u8, v.whySlice(), loaded.whySlice()) and
                    (std.mem.indexOf(u8, v.whySlice(), "draft") != null) == c.about_draft and std.mem.indexOf(u8, v.whySlice(), c.why) != null) continue;
                std.debug.print("want: {s}\nload_bytes: {s}: {s}\nopen: {s}: {s}\n", .{ c.why, @tagName(loaded.code), loaded.whySlice(), @tagName(opened.code), opened.whySlice() });
                wrong += 1;
                break;
            }
        }
    }
    try testing.expectEqual(@as(u32, 0), wrong);
}

test "draft_model option: relative to model_dir, empty gives none, missing starts cleanly, broken/non-string/unverifiable refuse" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    // Parent directory holding sibling folders:
    //   <root>/model-hint8/      (verify-ready HINT4L header pack)
    //   <root>/model-oq4e/       (non-verifiable oQ4e header pack)
    //   <root>/model-cfg-only/   (config.json only, for vtable.open startup-line check)
    //   <root>/sib-df2/          (valid DFlash2 header dir)
    //   <root>/broken-df2/       (existing dir with invalid config.json)
    //   <root>/empty-df2/        (existing dir with missing config.json)
    //   <root>/file-not-dir      (regular file)
    var root_tmp = testing.tmpDir(.{});
    defer root_tmp.cleanup();
    const root_dir = try root_tmp.dir.realPathFileAlloc(io, ".", a);

    try root_tmp.dir.createDirPath(io, "model-hint8");
    var m_h8_dir = try root_tmp.dir.openDir(io, "model-hint8", .{});
    defer m_h8_dir.close(io);
    const h8_cfg_json = try writeVerifyReadyHint4lHeaderDir(a, m_h8_dir, io);
    const h8_model_dir = try std.fs.path.join(a, &.{ root_dir, "model-hint8" });
    const h8_cfg = try qwen4.config.parseConfigJson(a, h8_cfg_json);

    try root_tmp.dir.createDirPath(io, "model-oq4e");
    var m_oq_dir = try root_tmp.dir.openDir(io, "model-oq4e", .{});
    defer m_oq_dir.close(io);
    const oq_cfg_json = try writeOq4eHeaderDir(a, m_oq_dir, io, .{});
    const oq_model_dir = try std.fs.path.join(a, &.{ root_dir, "model-oq4e" });
    const oq_cfg = try qwen4.config.parseConfigJson(a, oq_cfg_json);

    try root_tmp.dir.createDirPath(io, "model-cfg-only");
    var m_cfg_dir = try root_tmp.dir.openDir(io, "model-cfg-only", .{});
    defer m_cfg_dir.close(io);
    try m_cfg_dir.writeFile(io, .{ .sub_path = "config.json", .data = h8_cfg_json });
    const cfg_only_dir = try std.fs.path.join(a, &.{ root_dir, "model-cfg-only" });

    try root_tmp.dir.createDirPath(io, "sib-df2");
    var sib_df2_dir = try root_tmp.dir.openDir(io, "sib-df2", .{});
    defer sib_df2_dir.close(io);
    try writeDFlash2HeaderDir(a, sib_df2_dir, io, 2048, 2, null);
    const expected_sib_df2 = try std.fs.path.join(a, &.{ root_dir, "sib-df2" });

    try root_tmp.dir.createDirPath(io, "broken-df2");
    var broken_dir = try root_tmp.dir.openDir(io, "broken-df2", .{});
    defer broken_dir.close(io);
    try broken_dir.writeFile(io, .{ .sub_path = "config.json", .data = "{not valid json" });
    const expected_broken_df2 = try std.fs.path.join(a, &.{ root_dir, "broken-df2" });

    try root_tmp.dir.createDirPath(io, "empty-df2");
    const expected_empty_df2 = try std.fs.path.join(a, &.{ root_dir, "empty-df2" });

    try root_tmp.dir.writeFile(io, .{ .sub_path = "file-not-dir", .data = "not a directory" });
    const expected_file_not_dir = try std.fs.path.join(a, &.{ root_dir, "file-not-dir" });
    const expected_missing_df2 = try std.fs.path.join(a, &.{ root_dir, "does-not-exist-df2" });

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = DummyHost.log, .wake = DummyHost.wake };
    const vt = vt_mod.loadVtableV3();

    // 1. Relative path resolves against `model_dir` (NOT CWD or recipe dir).
    {
        var plan = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, h8_model_dir, h8_cfg, .hint8, .auto, null, 8192, null, .bf16, true, 1, 0, 0, null, null, true, "../sib-df2", null);
        defer plan.deinit();
        try testing.expect(plan.memory.bytes(.drafter) > 0);
        try testing.expectEqualStrings(expected_sib_df2, plan.df2_path.?);
        try testing.expectEqual(@as(?[]u8, null), plan.df2_missing_path);

        // Also via vtable.load_bytes with options_json.
        const open_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(h8_model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(h8_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"draft_model\":\"../sib-df2\"}"),
            .host = &host,
        };
        var reported: u64 = 0;
        const v = vt.load_bytes.?(&open_req, &reported);
        try testing.expect(v.isOk());
        try testing.expectEqual(plan.memory.loadBytes(), reported);

        // The same folder named by a path relative to the CWD finds the same drafter.
        const rel_model_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/model-hint8", .{&root_tmp.sub_path});
        var rel_req = open_req;
        rel_req.model_dir = vt_mod.Str.of(rel_model_dir);
        var rel_reported: u64 = 0;
        try testing.expect(vt.load_bytes.?(&rel_req, &rel_reported).isOk());
        try testing.expectEqual(plan.memory.loadBytes(), rel_reported);
    }

    // 2. Empty string `""` gives no DFlash2 (`drafter=none`) with 0 DFlash2 arena bytes.
    {
        var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, h8_model_dir, h8_cfg, .hint8, 8192, 512, 1, 0, null, null, true, "", null);
        defer plan.deinit();
        try testing.expectEqual(@as(u64, 0), plan.memory.bytes(.drafter));
        try testing.expectEqual(@as(?[]u8, null), plan.df2_path);
        try testing.expectEqual(@as(?[]u8, null), plan.df2_missing_path);

        const open_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(cfg_only_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(h8_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"draft_model\":\"\"}"),
            .host = &host,
        };
        var info: vt_mod.QsModelInfo = .{};
        var ov: vt_mod.Verdict = .{};
        const h = vt.open.?(&open_req, &info, &ov) orelse return error.TestUnexpectedResult;
        defer vt.close.?(h);
        try testing.expect(std.mem.indexOf(u8, info.startupSlice(), "drafter=none") != null);
        try testing.expect(std.mem.indexOf(u8, info.startupSlice(), "not found") == null);
    }

    // 3. Missing folder starts cleanly without DFlash2 and reports `drafter=none (draft_model not found: <path>)`.
    {
        var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, h8_model_dir, h8_cfg, .hint8, 8192, 512, 1, 0, null, null, true, "../does-not-exist-df2", null);
        defer plan.deinit();
        try testing.expectEqual(@as(u64, 0), plan.memory.bytes(.drafter));
        try testing.expectEqual(@as(?[]u8, null), plan.df2_path);
        try testing.expectEqualStrings(expected_missing_df2, plan.df2_missing_path.?);

        // Missing folder on oQ4e opens cleanly without DFlash2 and omits the missing-folder noise
        // (oQ4e drafts with its own MTP head and never uses DFlash2).
        var oq_plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, oq_model_dir, oq_cfg, .oq4e, 8192, 512, 1, 0, null, null, true, "../does-not-exist-df2", null);
        defer oq_plan.deinit();
        try testing.expectEqual(@as(u64, 0), oq_plan.memory.bytes(.drafter));
        try testing.expectEqual(@as(?[]u8, null), oq_plan.df2_missing_path);

        // With the plain Apple recipe an oQ4e pack gets the option too. With the folder or without it, the pack drafts
        // with its own MTP head, and the plan is the one without the option.
        for ([_][]const u8{ "", "../does-not-exist-df2", "../sib-df2" }) |folder| {
            var p = try exec_mod.MetalExecutor.planOpen(testing.allocator, oq_model_dir, oq_cfg, .oq4e, 8192, 512, 1, 0, null, null, true, folder, null);
            defer p.deinit();
            try testing.expect(p.state_spec.has_mtp);
            try testing.expect(p.mtp_depth > 0);
            try testing.expectEqual(oq_plan.memory.loadBytes(), p.memory.loadBytes());
        }

        // Config-only vtable.open reports plain-words slower warning + download command on hint8,
        // and omits missing-folder noise completely on oQ4e.
        const open_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(cfg_only_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(h8_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"draft_model\":\"../does-not-exist-df2\"}"),
            .host = &host,
        };
        var info: vt_mod.QsModelInfo = .{};
        var ov: vt_mod.Verdict = .{};
        const h = vt.open.?(&open_req, &info, &ov) orelse return error.TestUnexpectedResult;
        defer vt.close.?(h);
        const startup = info.startupSlice();
        try testing.expect(std.mem.indexOf(u8, startup, "drafter=none (answers slower; hf download RadixArk/Qwen4-35B-A3B-Dflash2)") != null);

        var oq_cfg_only_tmp = testing.tmpDir(.{});
        defer oq_cfg_only_tmp.cleanup();
        try oq_cfg_only_tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = oq_cfg_json });
        const oq_cfg_only_dir = try oq_cfg_only_tmp.dir.realPathFileAlloc(io, ".", a);
        // Shared-base (`route: "auto"`) ignores off-route `draft_model` on oQ4e cleanly (with zero
        // Dflash2 startup noise); pinned `route: "oq4e"` refuses off-route `draft_model` fail-closed
        // (quicksilver#2455 Step 2).
        const oq_open_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(oq_cfg_only_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(oq_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"auto\",\"draft_model\":\"../does-not-exist-df2\"}"),
            .host = &host,
        };
        var oq_info: vt_mod.QsModelInfo = .{};
        var oq_ov: vt_mod.Verdict = .{};
        const oh = vt.open.?(&oq_open_req, &oq_info, &oq_ov) orelse return error.TestUnexpectedResult;
        defer vt.close.?(oh);
        try testing.expect(std.mem.indexOf(u8, oq_info.startupSlice(), "draft_model") == null);
        try testing.expect(std.mem.indexOf(u8, oq_info.startupSlice(), "Dflash2") == null);

        const oq_pinned_ok: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(oq_cfg_only_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(oq_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"oq4e\",\"draft_model\":\"../does-not-exist-df2\"}"),
            .host = &host,
        };
        var oq_pin_info: vt_mod.QsModelInfo = .{};
        var oq_pin_ov: vt_mod.Verdict = .{};
        const oph = vt.open.?(&oq_pinned_ok, &oq_pin_info, &oq_pin_ov) orelse return error.TestUnexpectedResult;
        defer vt.close.?(oph);
        try testing.expect(std.mem.indexOf(u8, oq_pin_info.startupSlice(), "draft_model") == null);
        try testing.expect(std.mem.indexOf(u8, oq_pin_info.startupSlice(), "Dflash2") == null);
    }

    // 4. Broken folder (invalid config, missing config, or regular file) refuses at load naming `<path>`.
    for ([_]struct { rel: []const u8, resolved: []const u8 }{
        .{ .rel = "../broken-df2", .resolved = expected_broken_df2 },
        .{ .rel = "../empty-df2", .resolved = expected_empty_df2 },
        .{ .rel = "../file-not-dir", .resolved = expected_file_not_dir },
    }) |tc| {
        const opts_json = try std.fmt.allocPrint(a, "{{\"route\":\"hint8\",\"draft_model\":\"{s}\"}}", .{tc.rel});
        const open_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(h8_model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(h8_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of(opts_json),
            .host = &host,
        };
        var reported: u64 = 0;
        const v = vt.load_bytes.?(&open_req, &reported);
        try testing.expect(!v.isOk());
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), tc.resolved) != null);
    }

    // 5. Existing valid drafter folder on a pack that cannot verify (oQ4e) opens cleanly
    //    without DFlash2 (no drafter bytes in the plan) and records `df2_unsupported_reason`,
    //    while a broken/empty/file draft_model on oQ4e STILL refuses naming `<path>`.
    {
        var oq_plan = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, oq_model_dir, oq_cfg, .oq4e, .auto, null, 8192, null, .bf16, true, 1, 0, 0, null, null, true, "../sib-df2", null);
        defer oq_plan.deinit();
        try testing.expectEqual(@as(u64, 0), oq_plan.memory.bytes(.drafter));
        try testing.expectEqual(@as(?[]u8, null), oq_plan.df2_path);
        try testing.expectEqual(@as(?[]u8, null), oq_plan.df2_missing_path);
        try testing.expect(oq_plan.df2_unsupported_reason != null);
        try testing.expect(std.mem.indexOf(u8, oq_plan.df2_unsupported_reason.?, "oq4e") != null);

        // Pinned `route: "oq4e"` (as well as `route: "auto"`) with valid drafter folder on oQ4e
        // opens cleanly without DFlash2; broken drafter folder on oQ4e still refuses naming `<path>`.
        for ([_][]const u8{
            "{\"route\":\"oq4e\",\"draft_model\":\"../sib-df2\"}",
            "{\"route\":\"auto\",\"draft_model\":\"../sib-df2\"}",
        }) |opts_json| {
            const open_req: vt_mod.Open = .{
                .model_dir = vt_mod.Str.of(oq_model_dir),
                .model_type = vt_mod.Str.of("qwen4_moe"),
                .config_json = vt_mod.Str.of(oq_cfg_json),
                .context = 8192,
                .max_concurrent = 1,
                .memory_budget = 0,
                .settings_json = .{},
                .options_json = vt_mod.Str.of(opts_json),
                .host = &host,
            };
            var reported: u64 = 0;
            const v = vt.load_bytes.?(&open_req, &reported);
            try testing.expect(v.isOk());
            try testing.expectEqual(oq_plan.memory.loadBytes(), reported);
        }

        // Broken drafter folder on oQ4e (pinned `route: "oq4e"` and `route: "auto"`) MUST still refuse naming `<path>`.
        for ([_][]const u8{
            "{\"route\":\"oq4e\",\"draft_model\":\"../broken-df2\"}",
            "{\"route\":\"auto\",\"draft_model\":\"../broken-df2\"}",
        }) |bad_opts_json| {
            const broken_req: vt_mod.Open = .{
                .model_dir = vt_mod.Str.of(oq_model_dir),
                .model_type = vt_mod.Str.of("qwen4_moe"),
                .config_json = vt_mod.Str.of(oq_cfg_json),
                .context = 8192,
                .max_concurrent = 1,
                .memory_budget = 0,
                .settings_json = .{},
                .options_json = vt_mod.Str.of(bad_opts_json),
                .host = &host,
            };
            var broken_rep: u64 = 0;
            const bv = vt.load_bytes.?(&broken_req, &broken_rep);
            try testing.expect(!bv.isOk());
            try testing.expect(std.mem.indexOf(u8, bv.whySlice(), expected_broken_df2) != null);
        }
    }

    // 6. Non-string `draft_model` refuses naming key `draft_model`.
    for ([_][]const u8{
        "{\"draft_model\":123}",
        "{\"draft_model\":true}",
        "{\"draft_model\":null}",
        "{\"draft_model\":[\"../sib-df2\"]}",
    }) |bad_opts| {
        const open_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(cfg_only_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(h8_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of(bad_opts),
            .host = &host,
        };
        var info: vt_mod.QsModelInfo = .{};
        var ov: vt_mod.Verdict = .{};
        try testing.expect(vt.open.?(&open_req, &info, &ov) == null);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, ov.code);
        try testing.expect(std.mem.indexOf(u8, ov.whySlice(), "draft_model") != null);
    }

    // 7. Unreadable folder (`chmod 000`) is NOT treated as missing (`FileNotFound`):
    //    must refuse naming `<path>` (skipped only when running as root).
    if (@import("builtin").os.tag != .windows and std.c.geteuid() != 0) {
        try root_tmp.dir.createDirPath(io, "unreadable-parent/child-df2");
        const parent_path = try std.fs.path.joinZ(a, &.{ root_dir, "unreadable-parent" });
        const child_path = try std.fs.path.join(a, &.{ root_dir, "unreadable-parent", "child-df2" });
        try testing.expectEqual(@as(c_int, 0), std.c.chmod(parent_path, 0o000));
        defer _ = std.c.chmod(parent_path, 0o755);

        try testing.expectError(
            error.DFlash2DirNotFound,
            exec_mod.MetalExecutor.planOpen(testing.allocator, h8_model_dir, h8_cfg, .hint8, 8192, 512, 1, 0, null, null, true, "../unreadable-parent/child-df2", null),
        );
        const open_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(h8_model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(h8_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"draft_model\":\"../unreadable-parent/child-df2\"}"),
            .host = &host,
        };
        var rep: u64 = 0;
        const uv = vt.load_bytes.?(&open_req, &rep);
        try testing.expect(!uv.isOk());
        try testing.expect(std.mem.indexOf(u8, uv.whySlice(), child_path) != null);
    }

    // 8. A missing `draft_model` folder keeps the download command and the fields after it: a path as in the README, and
    //    one of more than 200 bytes.
    const long_seg = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
    for ([_][]const u8{
        "/Users/someone/models/Qwen4-35B-A3B-HINT8-E4-P4/missing-dflash2-tail",
        "../" ++ long_seg ++ "/" ++ long_seg ++ "/" ++ long_seg ++ "/missing-dflash2-tail",
    }) |folder| {
        const opts_json = try std.fmt.allocPrint(a, "{{\"route\":\"hint8\",\"draft_model\":\"{s}\"}}", .{folder});
        const open_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(cfg_only_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(h8_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of(opts_json),
            .host = &host,
        };
        var info: vt_mod.QsModelInfo = .{};
        var ov: vt_mod.Verdict = .{};
        const h = vt.open.?(&open_req, &info, &ov) orelse return error.TestUnexpectedResult;
        defer vt.close.?(h);
        const st = info.startupSlice();
        try testing.expect(st.len > 0 and st.len < vt_mod.MAX_INFO_STARTUP_BYTES);
        try testing.expect(std.mem.endsWith(u8, st, "drafter=none (answers slower; hf download RadixArk/Qwen4-35B-A3B-Dflash2) ple_mode=auto ple_cache_mb=0.0 prefill_interleave=burst"));
    }

    // 9. Config-only / no-GPU open with existing draft folder explains why drafter is off.
    {
        const open_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(cfg_only_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(h8_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"draft_model\":\"../sib-df2\"}"),
            .host = &host,
        };
        var info: vt_mod.QsModelInfo = .{};
        var ov: vt_mod.Verdict = .{};
        const h = vt.open.?(&open_req, &info, &ov) orelse return error.TestUnexpectedResult;
        defer vt.close.?(h);
        try testing.expect(std.mem.indexOf(u8, info.startupSlice(), "drafter=none (draft_model ignored: no Metal NAX)") != null);
    }
}

test "planOpen (#72): zero-copy oQ4e joined projections, zero-orphan BF16 scales, one router per layer, and cached OpenPlan.idx" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    // 1. oQ4e: tryLoadJoinedLinearGroup loads in_proj_qkv+in_proj_z and shared_gate+shared_up
    //    without duplicating them in weights_arena, and OpenPlan keeps the indexed shard manifest.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeOq4eHeaderDir(a, tmp.dir, io, .{});
        const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);

        var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .oq4e, 8192, 512, 1, 0, null, null, true, null, null);
        defer plan.deinit();
        try testing.expect(plan.idx.shard_names.len > 0);
        try testing.expect(plan.idx.tensors.count() > 0);

        var pw = try mw.planServableWeightsDetailed(testing.allocator, &plan.idx, cfg, .oq4e, null, M5_ULTRA, .{});
        defer pw.deinit();
        // Verify joined projections are active and planned bytes did NOT pay for 2x copies of QKVZ + shared_gate_up.
        var dup_bytes_saved: u64 = 0;
        for (pw.weights.layers) |lw| {
            try testing.expect(lw.moe.shared_gate_up != null);
            const sg_bytes: u64 = switch (lw.moe.shared_gate_up.?) {
                .bf16 => |t| t.nbytes(),
                .q4_g64 => |q| q.w_q.nbytes() + q.scales.nbytes() + q.biases.nbytes(),
                .affine => |af| af.w_q.nbytes() + af.scales.nbytes() + af.biases.nbytes(),
                .hint8 => |h8| h8.w_q.nbytes() + h8.w_s.nbytes(),
                .hint_v2 => |h| h.w_q.nbytes() + h.w_m.nbytes() + h.w_s.nbytes(),
            };
            dup_bytes_saved += sg_bytes;
            switch (lw.attn) {
                .linear => |g| {
                    try testing.expect(g.in_proj_qkvz != null);
                    const qkvz_b: u64 = switch (g.in_proj_qkvz.?) {
                        .bf16 => |t| t.nbytes(),
                        .q4_g64 => |q| q.w_q.nbytes() + q.scales.nbytes() + q.biases.nbytes(),
                        .affine => |af| af.w_q.nbytes() + af.scales.nbytes() + af.biases.nbytes(),
                        .hint8 => |h8| h8.w_q.nbytes() + h8.w_s.nbytes(),
                        .hint_v2 => |h| h.w_q.nbytes() + h.w_m.nbytes() + h.w_s.nbytes(),
                    };
                    dup_bytes_saved += qkvz_b;
                },
                .full => {},
            }
        }
        try testing.expect(dup_bytes_saved > 0);
        // `resident_bytes` counts each joined projection ONCE, matching `planned_bytes` closely (within alignment padding).
        const pad_budget: u64 = @as(u64, pw.weights.loaded_tensors + 64) * 512;
        try testing.expect(pw.planned_bytes <= pw.weights.resident_bytes + pad_budget);
    }

    // 2. hint8: BF16 MoE scales produce the EXACT same weight bytes as F32 MoE scales
    //    (zero orphaned raw BF16 scales in weights_arena), and the router stays `[experts, hidden]`.
    {
        var tmp_f32 = testing.tmpDir(.{});
        defer tmp_f32.cleanup();
        const cfg_json = try writeVerifyReadyHint4lHeaderDir(a, tmp_f32.dir, io);
        const dir_f32 = try tmp_f32.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);

        var plan_f32 = try exec_mod.MetalExecutor.planOpen(testing.allocator, dir_f32, cfg, .hint8, 8192, 512, 1, 0, null, null, true, null, null);
        defer plan_f32.deinit();

        // Build an identical HINT8 header index where MoE scales are stored as BF16 instead of F32.
        var idx_bf16 = try ckpt.indexCheckpointDir(a, dir_f32);
        var it = idx_bf16.tensors.iterator();
        while (it.next()) |ent| {
            if (std.mem.endsWith(u8, ent.key_ptr.*, ".experts.gate_up_proj.scales") or
                std.mem.endsWith(u8, ent.key_ptr.*, ".experts.down_proj.scales"))
            {
                ent.value_ptr.entry.dtype = "BF16";
                ent.value_ptr.entry.data_end = ent.value_ptr.entry.data_start + (ent.value_ptr.entry.byteLen() / 2);
            }
        }

        var pw_f32 = try mw.planServableWeightsDetailed(testing.allocator, &plan_f32.idx, cfg, .hint8, null, M5_ULTRA, .{});
        defer pw_f32.deinit();
        var pw_bf16 = try mw.planServableWeightsDetailed(testing.allocator, &idx_bf16, cfg, .hint8, null, M5_ULTRA, .{});
        defer pw_bf16.deinit();

        // Zero orphaned BF16 scale bytes: arena plan is byte-for-byte identical!
        try testing.expectEqual(pw_f32.planned_bytes, pw_bf16.planned_bytes);
        for (pw_f32.weights.layers) |lw| {
            try testing.expectEqual(@as(i32, @intCast(cfg.num_experts)), lw.moe.router.bf16.shape[0]);
            try testing.expectEqual(@as(i32, @intCast(cfg.hidden_size)), lw.moe.router.bf16.shape[1]);
        }
    }
}

test "planOpen (#98): HINT4L, HINT8 with section, HINT8 without section, and expert_format contradictions" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const vt = vt_mod.loadVtableV3();
    const Host = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = Host.log, .wake = Host.wake };

    // 1. HINT4L pack: hint4l_quant.expert_format="hint4l-g16" + U8/U64 HINT4L experts -> BF16 GDN + HINT4L graph.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeVerifyReadyHintHeaderDirCustom(
            a,
            tmp.dir,
            io,
            256,
            HINT4L_EXPERTS_SECTION ++ ",\"mtp_splice\":{\"expert_format\":\"hint8\"}",
            .hint4l,
        );
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        try testing.expect(cfg.hint8.is_hint4l_experts);
        try testing.expect(!cfg.gdn_state_f32);
        try testing.expectEqualStrings("nax_int8_moe_hint4l_g16_decode_bf16", qwen4.routes.hint8.layerPlan(cfg, 0, false).mlp_or_moe_graph);
        var refusal: qwen4.model_weights.Refusal = .{};
        var plan = try qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal);
        defer plan.deinit();
        try testing.expect(!plan.resolved_cfg.gdn_state_f32);
        try testing.expect(!plan.state_spec.gdn_state_f32);
        try testing.expect(plan.verify_ready);
    }

    // 2. HINT8 pack WITH hint4l_quant section (expert_format="hint8") + I8 HINT8 experts -> BF16 GDN + HINT8 graph.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeVerifyReadyHintHeaderDirCustom(
            a,
            tmp.dir,
            io,
            8,
            "\"hint4l_quant\":{\"expert_format\":\"hint8\",\"trunk_format\":\"hint8\",\"block_size\":256,\"hadamard\":256}",
            .hint8,
        );
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        try testing.expect(!cfg.hint8.is_hint4l_experts);
        try testing.expect(!cfg.gdn_state_f32);
        try testing.expectEqualStrings("nax_int8_moe_hint8_b256f_bf16", qwen4.routes.hint8.layerPlan(cfg, 0, false).mlp_or_moe_graph);
        var refusal: qwen4.model_weights.Refusal = .{};
        var plan = try qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal);
        defer plan.deinit();
        try testing.expect(!plan.resolved_cfg.gdn_state_f32);
        try testing.expect(!plan.state_spec.gdn_state_f32);
        try testing.expect(plan.verify_ready);
    }

    // 3a. HINT8 pack WITHOUT hint4l_quant section (`hint8_quant` only) + I8 HINT8 experts -> BF16 GDN + verifyReady!
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeVerifyReadyHintHeaderDirCustom(
            a,
            tmp.dir,
            io,
            8,
            "\"hint8_quant\":{\"format\":\"hint8\",\"block_size\":256,\"hadamard\":256}",
            .hint8,
        );
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        try testing.expect(!cfg.hint8.is_hint4l_experts);
        try testing.expect(!cfg.gdn_state_f32);
        var refusal: qwen4.model_weights.Refusal = .{};
        var plan = try qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal);
        defer plan.deinit();
        try testing.expect(!plan.resolved_cfg.gdn_state_f32);
        try testing.expect(!plan.state_spec.gdn_state_f32);
        try testing.expect(plan.verify_ready);
    }

    // 3b. Unmarked HINT8 pack (NO hint4l_quant and NO hint8_quant):
    //     - auto-routed (`oq4e`) is refused fail-closed instead of guessing;
    //     - explicit `.hint8` route recognises the HINT8 trunk from tensors and sets BF16 GDN state.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeVerifyReadyHintHeaderDirCustom(a, tmp.dir, io, 8, "", .hint8);
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        try testing.expect(cfg.gdn_state_f32);
        var refusal: qwen4.model_weights.Refusal = .{};
        try testing.expectError(
            error.UnsupportedRouteWeightDtype,
            qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .oq4e, 4096, 512, 1, 0, null, null, true, null, &refusal),
        );
        try testing.expect(std.mem.indexOf(u8, refusal.slice(), "hint4l_quant/hint8_quant") != null);
        var refusal2: qwen4.model_weights.Refusal = .{};
        var plan = try qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal2);
        defer plan.deinit();
        try testing.expect(!plan.resolved_cfg.gdn_state_f32);
        try testing.expect(!plan.state_spec.gdn_state_f32);
        try testing.expect(plan.verify_ready);
    }

    // 4a. Contradiction: expert_format="hint4l-g16" in config.json with I8 HINT8 experts -> refused naming both.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeVerifyReadyHintHeaderDirCustom(
            a,
            tmp.dir,
            io,
            8,
            "\"hint4l_quant\":{\"expert_format\":\"hint4l-g16\",\"trunk_format\":\"hint8\",\"block_size\":256,\"hadamard\":256}",
            .hint8,
        );
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        const open_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(dir_path),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(cfg_json),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\"}"),
            .host = &host,
        };
        var out_bytes: u64 = 0;
        const v = vt.load_bytes.?(&open_req, &out_bytes);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v.code);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "expert_format=\"hint4l-g16\"") != null);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "found hint8") != null);
    }

    // 4b. Contradiction: expert_format="hint8" in config.json with U8/U64 HINT4L experts -> refused naming both.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeVerifyReadyHintHeaderDirCustom(
            a,
            tmp.dir,
            io,
            8,
            "\"hint4l_quant\":{\"expert_format\":\"hint8\",\"trunk_format\":\"hint8\",\"block_size\":256,\"hadamard\":256}",
            .hint4l,
        );
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var refusal: qwen4.model_weights.Refusal = .{};
        try testing.expectError(
            error.ExpertFormatMismatch,
            qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal),
        );
        try testing.expect(std.mem.indexOf(u8, refusal.slice(), "expert_format=\"hint8\"") != null);
        try testing.expect(std.mem.indexOf(u8, refusal.slice(), "found hint4l") != null);
    }

    // 4c. Invalid/missing hint4l_quant.expert_format -> vtable refuses with message naming the field.
    {
        const bad_cfg =
            \\{"model_type":"qwen4_moe","vocab_size":512,"hidden_size":2048,"num_hidden_layers":4,
            \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
            \\"hint4l_quant":{"trunk_format":"hint8","expert_format":"hint4l-g32"}}
        ;
        const open_req: vt_mod.Open = .{
            .model_dir = .{},
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(bad_cfg),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = .{},
            .host = &host,
        };
        var out_bytes: u64 = 0;
        const v = vt.load_bytes.?(&open_req, &out_bytes);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v.code);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "hint4l_quant.expert_format") != null);
    }

    // 5a. Retired s4d4 expert_format (`hint4v2-g16`) is refused through vtable naming `"hint4v2-g16"`.
    {
        const retired_s4d4_cfg =
            \\{"model_type":"qwen4_moe","vocab_size":512,"hidden_size":2048,"num_hidden_layers":4,
            \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
            \\"hint4l_quant":{"trunk_format":"hint8","expert_format":"hint4v2-g16"},
            \\"hint4_v2":{"table":"halfbits-s384-o192-ns4-nd4-b3-d08-rel"}}
        ;
        const open_req: vt_mod.Open = .{
            .model_dir = .{},
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(retired_s4d4_cfg),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = .{},
            .host = &host,
        };
        var out_bytes: u64 = 0;
        const v = vt.load_bytes.?(&open_req, &out_bytes);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v.code);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "hint4v2-g16") != null);
    }

    // 5b. HINT4v2 s16d16 pack (`hint4v2-g16-m8` + `halfbits-s384-o192-ns16-nd16-b13-d18-abs` + U8 mscales) plans cleanly.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeVerifyReadyHintHeaderDirCustom(a, tmp.dir, io, 256, hint_layout.HINT4V2_S16D16_SECTION, .hint4v2_s16d16);
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        try testing.expectEqual(qwen4.config.Hint8ExpertFormat.hint4v2_s16d16, cfg.hint8.expert_format);
        var refusal: qwen4.model_weights.Refusal = .{};
        var plan = try qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal);
        defer plan.deinit();
        try testing.expectEqual(qwen4.config.Hint8ExpertFormat.hint4v2_s16d16, plan.resolved_cfg.hint8.expert_format);
        try testing.expect(plan.verify_ready);
        try testing.expect(plan.fast_caps.coop_moe);
        try testing.expect(plan.fast_caps.transient_hint4l_unpack);
    }

    // 5c. Unknown hint4_v2.table is refused through vtable naming the offending table string.
    {
        const bad_table_cfg =
            \\{"model_type":"qwen4_moe","vocab_size":512,"hidden_size":2048,"num_hidden_layers":4,
            \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
            \\"hint4l_quant":{"trunk_format":"hint8","expert_format":"hint4v2-g16-m8"},
            \\"hint4_v2":{"table":"halfbits-s384-o192-b11"}}
        ;
        const open_req: vt_mod.Open = .{
            .model_dir = .{},
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(bad_table_cfg),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = .{},
            .host = &host,
        };
        var out_bytes: u64 = 0;
        const v = vt.load_bytes.?(&open_req, &out_bytes);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v.code);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "halfbits-s384-o192-b11") != null);
    }

    // 5d. Contradiction: s16d16 config (`hint4v2-g16-m8`) with U64 mscales (`.hint4l` tensors) is refused naming both.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeVerifyReadyHintHeaderDirCustom(a, tmp.dir, io, 256, hint_layout.HINT4V2_S16D16_SECTION, .hint4l);
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var refusal: qwen4.model_weights.Refusal = .{};
        try testing.expectError(
            error.ExpertFormatMismatch,
            qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal),
        );
        try testing.expect(std.mem.indexOf(u8, refusal.slice(), "expert_format=\"hint4v2-g16-m8\"") != null);
        try testing.expect(std.mem.indexOf(u8, refusal.slice(), "found hint4l") != null);
    }

    // 5e. HINT4v2 row limits (B1 + F2 tile cap 63488 + transient unpack up to 18432+): single-owner turbonax
    //     Coop B256 tile cap (`b256MaxTiles(M * 8) <= 8192` -> `63488`) allows auto chunk-0 to select 18432 on
    //     large Macs, accepts 511 / 512 / 5120 / 8192 / 18432 / 63488 with scratch sized by the plan, and
    //     refuses 63489 by name at open. Also pins HINT4L Coop B256 scratch at 63488 (enabled) vs 63489 (disabled).
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeVerifyReadyHintHeaderDirCustom(a, tmp.dir, io, 256, hint_layout.HINT4V2_S16D16_SECTION, .hint4v2_s16d16);
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);

        // Exact Coop B256 tile cap: 63488 MUST be accepted and 63489 MUST be refused by name.
        try testing.expectEqual(@as(u32, 63488), qwen4.model_weights.HINT4V2_MAX_SERVED_ROWS);
        {
            var refusal: qwen4.model_weights.Refusal = .{};
            var plan = try qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 63488, 63488, 1, 0, null, null, true, null, &refusal);
            defer plan.deinit();
            try testing.expectEqual(@as(u32, 63488), plan.resolved_chunk);
        }
        {
            var refusal: qwen4.model_weights.Refusal = .{};
            try testing.expectError(
                error.UnsupportedLinearLayout,
                qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 63489, 63489, 1, 0, null, null, true, null, &refusal),
            );
            try testing.expect(std.mem.indexOf(u8, refusal.slice(), "63488") != null);
        }
        // HINT4L / HINT8 Coop B256 open check and scratch planning share the exact same 63488 tile-cap ceiling (B1).
        {
            var tmp_h4l = testing.tmpDir(.{});
            defer tmp_h4l.cleanup();
            const h4l_cfg_json = try writeVerifyReadyHintHeaderDirCustom(a, tmp_h4l.dir, io, 256, hint_layout.HINT4L_SECTION, .hint4l);
            const h4l_dir_path = try tmp_h4l.dir.realPathFileAlloc(io, ".", a);
            const h4l_cfg = try qwen4.config.parseConfigJson(a, h4l_cfg_json);
            {
                var refusal: qwen4.model_weights.Refusal = .{};
                var plan = try qwen4.metal_executor.MetalExecutor.planOpen(a, h4l_dir_path, h4l_cfg, .hint8, 63488, 63488, 1, 0, null, null, true, null, &refusal);
                defer plan.deinit();
                try testing.expectEqual(@as(u32, 63488), plan.resolved_chunk);
            }
            {
                var refusal: qwen4.model_weights.Refusal = .{};
                try testing.expectError(
                    error.UnsupportedLinearLayout,
                    qwen4.metal_executor.MetalExecutor.planOpen(a, h4l_dir_path, h4l_cfg, .hint8, 63489, 63489, 1, 0, null, null, true, null, &refusal),
                );
                try testing.expect(std.mem.indexOf(u8, refusal.slice(), "63488") != null);
            }
            // HINT8 experts also use Coop B256 on routes/hint8 and share the same 63488 cap.
            var tmp_h8 = testing.tmpDir(.{});
            defer tmp_h8.cleanup();
            const h8_cfg_json = try writeVerifyReadyHintHeaderDirCustom(
                a,
                tmp_h8.dir,
                io,
                256,
                "\"hint4l_quant\":{\"expert_format\":\"hint8\",\"trunk_format\":\"hint8\",\"block_size\":256,\"hadamard\":256}",
                .hint8,
            );
            const h8_dir_path = try tmp_h8.dir.realPathFileAlloc(io, ".", a);
            const h8_cfg = try qwen4.config.parseConfigJson(a, h8_cfg_json);
            {
                var refusal: qwen4.model_weights.Refusal = .{};
                var plan = try qwen4.metal_executor.MetalExecutor.planOpen(a, h8_dir_path, h8_cfg, .hint8, 63488, 63488, 1, 0, null, null, true, null, &refusal);
                defer plan.deinit();
                try testing.expectEqual(@as(u32, 63488), plan.resolved_chunk);
            }
            {
                var refusal: qwen4.model_weights.Refusal = .{};
                try testing.expectError(
                    error.UnsupportedLinearLayout,
                    qwen4.metal_executor.MetalExecutor.planOpen(a, h8_dir_path, h8_cfg, .hint8, 63489, 63489, 1, 0, null, null, true, null, &refusal),
                );
                try testing.expect(std.mem.indexOf(u8, refusal.slice(), "63488") != null);
            }
            var h4l_caps = qwen4.routes.forward_dataflow.FastWeightCaps.all_fast;
            h4l_caps.transient_hint4l_unpack = true;
            const sp_ok = qwen4.routes.forward_dataflow.buildScratchBufferPlan(.{
                .cfg = cfg,
                .active_route = .hint8,
                .regime = .prefill,
                .tokens_in_step = 63488,
                .qsa_nb = 8192,
                .gdn_hv = 32,
                .gdn_hk = 16,
                .gdn_dk = 128,
                .sh_inter = 512,
                .ple_emb_dim = 2048,
                .ple_k_size = 4,
                .has_ple = false,
                .ple_n_heads = 0,
                .ple_ngram_size = 0,
                .emit_logits = true,
                .fast_caps = h4l_caps,
            });
            const sp_over = qwen4.routes.forward_dataflow.buildScratchBufferPlan(.{
                .cfg = cfg,
                .active_route = .hint8,
                .regime = .prefill,
                .tokens_in_step = 63489,
                .qsa_nb = 8192,
                .gdn_hv = 32,
                .gdn_hk = 16,
                .gdn_dk = 128,
                .sh_inter = 512,
                .ple_emb_dim = 2048,
                .ple_k_size = 4,
                .has_ple = false,
                .ple_n_heads = 0,
                .ple_ngram_size = 0,
                .emit_logits = true,
                .fast_caps = h4l_caps,
            });
            try testing.expect(sp_ok.plan.slots[sp_ok.coop_tiles].enabled);
            try testing.expect(!sp_over.plan.slots[sp_over.coop_tiles].enabled);
        }

        // Auto chunk (`null` / chunk 0) on a large Mac (512 GiB) picks the standard 18432 recipe chunk.
        {
            var refusal: qwen4.model_weights.Refusal = .{};
            var plan = try qwen4.metal_executor.MetalExecutor.planOpenWithOptions(
                a,
                dir_path,
                cfg,
                .hint8,
                .auto,
                null,
                32768,
                null,
                qwen4.route.DEFAULT_PREFILL_ROUTER,
                true,
                1,
                0,
                512 * 1024 * 1024 * 1024,
                null,
                null,
                true,
                null,
                &refusal,
            );
            defer plan.deinit();
            try testing.expectEqual(@as(u32, 18432), plan.resolved_chunk);
            try testing.expectEqual(@as(u32, 18432), plan.largest_served_chunk);
        }

        // Boundary chunks 511 (Hybrid), 512..5120 (Inline Coop), 8192 & 18432 (Unpack + DirectB256) ALL plan cleanly.
        for ([_]u32{ 511, 512, 5120, 8192, 18432 }) |ok_chunk| {
            var refusal: qwen4.model_weights.Refusal = .{};
            var plan = try qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 32768, ok_chunk, 1, 0, null, null, true, null, &refusal);
            defer plan.deinit();
            try testing.expectEqual(ok_chunk, plan.resolved_chunk);
        }
    }

    // 5f. HINT4v2 U8 PLE format MUST be declared (B2): undeclared 76 B/row U8 PLE tables on a v2 pack
    //     are refused by name (never guessed as legacy hint4xl_g16_m8), while declared v2 PLE loads cleanly.
    {
        const ple_section = hint_layout.HINT4V2_S16D16_SECTION ++ ",\"ple_ngram_quant\":{\"format\":\"L4G16M8-B128F-V2\",\"lut\":\"" ++ qwen4.config.HINT4V2_S16D16_TABLE ++ "\",\"row_bytes\":76}";
        const buildU8PlePack = struct {
            fn f(alloc: std.mem.Allocator, dir: std.Io.Dir, io_in: std.Io, qsec: []const u8) ![]const u8 {
                const pack = try hint_layout.model(alloc, .{
                    .experts = 256,
                    .kind = .hint4v2_s16d16,
                    .quant_section = qsec,
                    .ple_rows = 64,
                });
                const patched = try alloc.dupe(hint_layout.Entry, pack.entries);
                for (patched) |*e| {
                    if (std.mem.endsWith(u8, e.name, ".ple.ple_embedding.weight")) {
                        e.dtype = "U8";
                        e.shape = try alloc.dupe(u64, &.{ 64, 76 });
                    }
                }
                try dir.writeFile(io_in, .{ .sub_path = "config.json", .data = pack.config_json });
                try writeHeaderOnlySafetensors(alloc, dir, io_in, "model.safetensors", patched);
                return pack.config_json;
            }
        }.f;

        // Undeclared U8 PLE on v2 pack MUST fail closed naming `ple_ngram_quant`.
        {
            var tmp = testing.tmpDir(.{});
            defer tmp.cleanup();
            const cfg_json = try buildU8PlePack(a, tmp.dir, io, hint_layout.HINT4V2_S16D16_SECTION);
            const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
            const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
            var refusal: qwen4.model_weights.Refusal = .{};
            try testing.expectError(
                error.InvalidPleNgramQuant,
                qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal),
            );
            try testing.expect(std.mem.indexOf(u8, refusal.slice(), "ple_ngram_quant") != null);
        }

        // Declared matching v2 PLE plans cleanly with the exact v2 WrappedPleFormat.
        {
            var tmp = testing.tmpDir(.{});
            defer tmp.cleanup();
            const cfg_json = try buildU8PlePack(a, tmp.dir, io, ple_section);
            const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
            const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
            var refusal: qwen4.model_weights.Refusal = .{};
            var plan = try qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal);
            defer plan.deinit();
            const ple_res = (try qwen4.metal_weights.planWrappedPleTableAnyForConfig(&plan.idx, "model.language_model.layers.1", cfg, &refusal)).?;
            try testing.expectEqual(qwen4.metal_weights.WrappedPleFormat.hint4v2_s16d16, ple_res.format);
        }
    }
}

test "planOpen: HINT4v2 Coop scratch ignores MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M > 512 (F3)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var threaded = std.Io.Threaded.init_single_threaded;
    const io = threaded.io();

    const prev_raw = std.c.getenv("MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M");
    const prev_copy: ?[:0]u8 = if (prev_raw) |p| try a.dupeSentinel(u8, std.mem.sliceTo(p, 0), 0) else null;
    defer {
        if (prev_copy) |pc| {
            _ = c_env.setenv("MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M", pc.ptr, 1);
        } else {
            _ = c_env.unsetenv("MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M");
        }
    }
    try testing.expectEqual(@as(c_int, 0), c_env.setenv("MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M", "4096", 1));

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try writeVerifyReadyHintHeaderDirCustom(a, tmp.dir, io, 256, hint_layout.HINT4V2_S16D16_SECTION, .hint4v2_s16d16);
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
    var refusal: qwen4.model_weights.Refusal = .{};
    var plan = try qwen4.metal_executor.MetalExecutor.planOpen(a, dir_path, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal);
    defer plan.deinit();

    // v2 pack at M = 512 MUST still plan Coop scratch (`coop_tiles` enabled) even with env > 512.
    const sp_v2 = qwen4.routes.forward_dataflow.buildScratchBufferPlan(.{
        .cfg = plan.resolved_cfg,
        .active_route = .hint8,
        .regime = .prefill,
        .tokens_in_step = 512,
        .qsa_nb = 1024,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 4,
        .has_ple = false,
        .ple_n_heads = 0,
        .ple_ngram_size = 0,
        .emit_logits = true,
        .fast_caps = plan.fast_caps,
        .hint4l_thresholds = null,
    });
    try testing.expect(sp_v2.plan.slots[sp_v2.coop_tiles].enabled);

    // Non-v2 HINT4L pack still respects the test env override (no Coop scratch below 4096).
    var h4l_caps = qwen4.routes.forward_dataflow.FastWeightCaps.all_fast;
    h4l_caps.transient_hint4l_unpack = true;
    const sp_h4l = qwen4.routes.forward_dataflow.buildScratchBufferPlan(.{
        .cfg = plan.resolved_cfg,
        .active_route = .hint8,
        .regime = .prefill,
        .tokens_in_step = 512,
        .qsa_nb = 1024,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 4,
        .has_ple = false,
        .ple_n_heads = 0,
        .ple_ngram_size = 0,
        .emit_logits = true,
        .fast_caps = h4l_caps,
        .hint4l_thresholds = null,
    });
    try testing.expect(!sp_h4l.plan.slots[sp_h4l.coop_tiles].enabled);
}

fn writeHint8WithPleHeaderDir(
    a: std.mem.Allocator,
    dir: std.Io.Dir,
    io: std.Io,
    extra_top_json: []const u8,
    inline_ple_shards: ?struct { count: u32, rows_per_shard: u64 },
) ![]const u8 {
    const cfg_json = try std.fmt.allocPrint(a,
        \\{{"model_type":"qwen4_moe","norm_convention":"delta"{s},"text_config":{{"model_type":"qwen4_moe_text","vocab_size":512,
        \\"hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":2,
        \\"head_dim":256,"max_position_embeddings":32768,"full_attention_interval":4,"hc_count":4,
        \\"hc_lowrank":256,"linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_num_key_heads":16,
        \\"linear_num_value_heads":32,"linear_value_head_dim":128,"indexer_n_heads":4,"indexer_head_dim":128,
        \\"indexer_budget":2048,"indexer_compress_ratio":4,"indexer_kv_heads":1,"num_experts":8,
        \\"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":10000000,"ple_embedding_dim":2048,
        \\"mamba_ssm_dtype":"float32","rms_norm_eps":1e-06,"rope_parameters":{{"rope_theta":10000000,"partial_rotary_factor":0.25}}}},
        \\"hint4l_quant":{{"expert_format":"hint8","trunk_format":"hint8","block_size":256,"hadamard":256}}}}
    , .{extra_top_json});
    var entries: std.ArrayList(HdrEntry) = .empty;
    const pfx = "model.language_model";
    try entries.append(a, .{ .name = pfx ++ ".embed_tokens.weight", .dtype = "BF16", .shape = &.{ 512, 2048 } });
    try appendHint8Mat(a, &entries, "lm_head", 512, 2048);
    try appendHcHint8(a, &entries, pfx ++ ".hyper_connection_mixer", false);
    for (0..4) |li| {
        const lb = try std.fmt.allocPrint(a, "{s}.layers.{d}", .{ pfx, li });
        try appendHcHint8(a, &entries, try std.fmt.allocPrint(a, "{s}.attn_hyper_connection", .{lb}), true);
        try appendHcHint8(a, &entries, try std.fmt.allocPrint(a, "{s}.mlp_hyper_connection", .{lb}), true);
        if (li == 1) {
            try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.ple.key_proj", .{lb}), 8192, 2048);
            try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.ple.value_proj", .{lb}), 2048, 2048);
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.ple.norm_key.weight", .{lb}), .dtype = "BF16", .shape = &.{ 4, 2048 } });
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.ple.norm_query.weight", .{lb}), .dtype = "BF16", .shape = &.{ 4, 2048 } });
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.ple.norm_conv.weight", .{lb}), .dtype = "BF16", .shape = &.{ 4, 2048 } });
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.ple.conv1d.weight", .{lb}), .dtype = "BF16", .shape = &.{ 8192, 4 } });
            if (inline_ple_shards) |sh| {
                for (0..sh.count) |si| {
                    try entries.append(a, .{
                        .name = try std.fmt.allocPrint(a, "{s}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ lb, si }),
                        .dtype = "BF16",
                        .shape = try a.dupe(u64, &.{ sh.rows_per_shard, 128 }),
                    });
                }
            }
        }
        if (li % 4 == 3) {
            try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.self_attn.q_proj", .{lb}), 8192, 2048);
            try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.self_attn.k_proj", .{lb}), 512, 2048);
            try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.self_attn.v_proj", .{lb}), 512, 2048);
            try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.self_attn.o_proj", .{lb}), 2048, 4096);
            try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.self_attn.indexer.index_qk_proj", .{lb}), 640, 2048);
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.self_attn.q_norm.weight", .{lb}), .dtype = "BF16", .shape = &.{256} });
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.self_attn.k_norm.weight", .{lb}), .dtype = "BF16", .shape = &.{256} });
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.self_attn.indexer.q_layernorm.weight", .{lb}), .dtype = "BF16", .shape = &.{128} });
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.self_attn.indexer.k_layernorm.weight", .{lb}), .dtype = "BF16", .shape = &.{128} });
        } else {
            try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_qkv", .{lb}), 8192, 2048);
            try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_z", .{lb}), 4096, 2048);
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_a.weight", .{lb}), .dtype = "BF16", .shape = &.{ 32, 2048 } });
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_b.weight", .{lb}), .dtype = "BF16", .shape = &.{ 32, 2048 } });
            try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.linear_attn.out_proj", .{lb}), 2048, 4096);
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.linear_attn.conv1d.weight", .{lb}), .dtype = "BF16", .shape = &.{ 8192, 4 } });
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.linear_attn.A_log", .{lb}), .dtype = "F32", .shape = &.{32} });
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.linear_attn.dt_bias", .{lb}), .dtype = "BF16", .shape = &.{32} });
            try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.linear_attn.norm.weight", .{lb}), .dtype = "BF16", .shape = &.{128} });
        }
        try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.gate.weight", .{lb}), .dtype = "BF16", .shape = &.{ 8, 2048 } });
        try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.experts.gate_up_proj", .{lb}), .dtype = "I8", .shape = &.{ 8, 1024, 2048 } });
        try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.experts.gate_up_proj.scales", .{lb}), .dtype = "F32", .shape = &.{ 8, 1024, 8 } });
        try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.experts.down_proj", .{lb}), .dtype = "I8", .shape = &.{ 8, 2048, 512 } });
        try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.experts.down_proj.scales", .{lb}), .dtype = "F32", .shape = &.{ 8, 2048, 2 } });
        try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert.gate_proj", .{lb}), 512, 2048);
        try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert.up_proj", .{lb}), 512, 2048);
        try appendHint8Mat(a, &entries, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert.down_proj", .{lb}), 2048, 512);
        try entries.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.shared_expert_gate.weight", .{lb}), .dtype = "BF16", .shape = &.{ 1, 2048 } });
    }
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    try writeHeaderOnlySafetensors(a, dir, io, "model.safetensors", entries.items);
    return cfg_json;
}

test "planOpen (#127): HINT8 real 128-shard 38.15 GiB BF16 PLE layout opens in plan and load mode, and over-limit refuses with tensor/size/limit" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    _ = c_env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");

    const QsArena = @FieldType(exec_mod.MetalExecutor, "weights_arena");
    const vt = vt_mod.loadVtableV3();
    const Host = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = Host.log, .wake = Host.wake };

    // Real HINT8 BF16 PLE layout: 128 shards x [1,250,028, 128] BF16 = 160,003,584 rows x 256 B = 40,960,917,504 B (38.15 GiB).
    const HINT8_SHARDS: u32 = 128;
    const HINT8_SHARD_ROWS: u64 = 1_250_028;
    const HINT8_TOTAL_ROWS: u64 = HINT8_SHARDS * HINT8_SHARD_ROWS;
    const HINT8_TOTAL_BYTES: u64 = HINT8_TOTAL_ROWS * 256;
    const HINT8_PAGES: u64 = HINT8_TOTAL_BYTES / 4096;
    try testing.expectEqual(@as(u64, 160_003_584), HINT8_TOTAL_ROWS);
    try testing.expectEqual(@as(u64, 40_960_917_504), HINT8_TOTAL_BYTES);
    try testing.expectEqual(@as(u64, 10_000_224), HINT8_PAGES);

    const nh = try qwen4.ple_hash.NgramHash.init(248320, 3, 8, 10_000_000, 512, 1234, 0, 248044);
    try testing.expectEqual(HINT8_TOTAL_ROWS, nh.total_rows);

    // 1. External NGRAM-TABLE directory with HINT8's exact 128-shard 38.15 GiB BF16 header layout (sparse files, 0 disk weight bytes).
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "model");
        try tmp.dir.createDirPath(io, "NGRAM-TABLE");
        var model = try tmp.dir.openDir(io, "model", .{});
        defer model.close(io);
        var table = try tmp.dir.openDir(io, "NGRAM-TABLE", .{});
        defer table.close(io);

        const cfg_json = try writeHint8WithPleHeaderDir(
            a,
            model,
            io,
            ",\"ple_ngram_table\":{\"dir\":\"NGRAM-TABLE\"}",
            null,
        );
        const model_dir = try model.realPathFileAlloc(io, ".", a);

        var ple_entries: std.ArrayList(HdrEntry) = .empty;
        for (0..HINT8_SHARDS) |si| {
            try ple_entries.append(a, .{
                .name = try std.fmt.allocPrint(a, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{si}),
                .dtype = "BF16",
                .shape = &.{ HINT8_SHARD_ROWS, 128 },
            });
        }
        try writeHeaderOnlySafetensors(a, table, io, "model.safetensors", ple_entries.items);
        const table_dir = try table.realPathFileAlloc(io, ".", a);

        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var refusal: mw.Refusal = .{};

        // Plan mode via MetalExecutor.planOpen (previously refused with error.DimOutOfRange since #68).
        var plan = try exec_mod.MetalExecutor.planOpen(
            testing.allocator,
            model_dir,
            cfg,
            .hint8,
            32768,
            18432,
            1,
            0,
            &nh,
            null,
            true,
            null,
            &refusal,
        );
        defer plan.deinit();
        try testing.expectEqual(HINT8_TOTAL_BYTES, plan.memory.bytes(.ple_table));
        try testing.expect(plan.verify_ready);

        // #112: a hash whose last head ends at the last row of the 38.15 GiB table passes, one row more is refused.
        const last = nh.n_heads - 1;
        var edge = nh;
        edge.offsets[last] = @as(i64, @intCast(HINT8_TOTAL_ROWS)) - edge.vocab[last];
        var edge_plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 4096, 512, 1, 0, &edge, null, true, null, &refusal);
        defer edge_plan.deinit();
        try testing.expectEqualDeep(edge, edge_plan.ple_ngram.?);
        edge.offsets[last] += 1;
        var short_refusal: mw.Refusal = .{};
        try testing.expectError(
            error.InvalidPleHashOverride,
            exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 4096, 512, 1, 0, &edge, null, true, null, &short_refusal),
        );
        try testing.expectEqualStrings("PLE hash head 15 needs 160003585 table rows, but the table has 160003584", short_refusal.slice());

        // Plan mode via vtable load_bytes returns exact total bytes.
        const open_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(cfg_json),
            .context = 32768,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":18432}"),
            .host = &host,
        };
        var out_bytes: u64 = 0;
        const v = vt.load_bytes.?(&open_req, &out_bytes);
        try testing.expectEqual(vt_mod.Verdict.Code.ok, v.code);
        try testing.expectEqual(plan.memory.loadBytes(), out_bytes);

        // Load mode on the exact 128-shard 38.15 GiB index: passes pleWrapPagesForBytes (10,000,224 pages,
        // NOT DimOutOfRange) and proceeds directly to arena allocation (ArenaOutOfMemory on a 4 KiB arena).
        var ext_idx = try ckpt.indexCheckpointDir(testing.allocator, table_dir);
        defer ext_idx.deinit();
        const plan_res = (try qwen4.metal_weights.planWrappedPleTableAnyWithRefusal(&ext_idx, "model.language_model.layers.1", &refusal)).?;
        try testing.expectEqual(@as(u32, HINT8_SHARDS), plan_res.shard_count);
        try testing.expectEqual(@as(i32, @intCast(HINT8_PAGES)), plan_res.table.shape[0]);
        try testing.expectEqual(@as(i32, 512), plan_res.table.shape[1]);
        try testing.expectEqual(HINT8_TOTAL_BYTES, plan_res.table.nbytes());

        var tiny_backing: [4096]u8 align(256) = @splat(0);
        var tiny_arena: QsArena = .{
            .buf = .{
                .vt = undefined,
                .raw = @ptrCast(&tiny_backing),
                .ptr = &tiny_backing,
                .len = tiny_backing.len,
                .domain = .unified_shared,
            },
        };
        var load_refusal: mw.Refusal = .{};
        try testing.expectError(
            error.ArenaOutOfMemory,
            qwen4.metal_weights.loadWrappedPleTableAnyWithRefusal(&tiny_arena, &ext_idx, "model.language_model.layers.1", &load_refusal),
        );
        try testing.expectEqual(@as(usize, 0), load_refusal.slice().len);
    }

    // 2. Inline 128-shard HINT8 layout in plan mode AND end-to-end 128-shard load mode into a host-backed arena (no weights).
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try writeHint8WithPleHeaderDir(a, tmp.dir, io, "", .{ .count = HINT8_SHARDS, .rows_per_shard = HINT8_SHARD_ROWS });
        const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var refusal: mw.Refusal = .{};
        var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 4096, 512, 1, 0, &nh, null, true, null, &refusal);
        defer plan.deinit();
        try testing.expectEqual(@as(u64, 0), plan.memory.bytes(.ple_table));
        try testing.expect(plan.memory.bytes(.weights) >= HINT8_TOTAL_BYTES);

        // End-to-end loadWrappedPleTableAny across 128 sparse shards (16 rows/shard = 512 KiB) into a host-backed qs.Arena.
        var small_tmp = testing.tmpDir(.{});
        defer small_tmp.cleanup();
        var sh_entries: std.ArrayList(HdrEntry) = .empty;
        for (0..HINT8_SHARDS) |si| {
            try sh_entries.append(a, .{
                .name = try std.fmt.allocPrint(a, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{si}),
                .dtype = "BF16",
                .shape = &.{ 16, 128 },
            });
        }
        try writeHeaderOnlySafetensors(a, small_tmp.dir, io, "model.safetensors", sh_entries.items);
        const small_dir = try small_tmp.dir.realPathFileAlloc(io, ".", a);
        var small_idx = try ckpt.indexCheckpointDir(testing.allocator, small_dir);
        defer small_idx.deinit();

        const load_bytes: usize = HINT8_SHARDS * 16 * 256;
        const backing = try testing.allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(256), load_bytes + 4096);
        defer testing.allocator.free(backing);
        var host_arena: QsArena = .{
            .buf = .{
                .vt = undefined,
                .raw = @ptrCast(backing.ptr),
                .ptr = backing.ptr,
                .len = backing.len,
                .domain = .unified_shared,
            },
        };
        var lref: mw.Refusal = .{};
        const loaded = (try qwen4.metal_weights.loadWrappedPleTableAnyWithRefusal(&host_arena, &small_idx, "model.language_model.layers.1", &lref)).?;
        try testing.expectEqual(qwen4.metal_weights.WrappedPleFormat.bf16, loaded.format);
        try testing.expectEqual(@as(u64, 256), loaded.row_bytes);
        try testing.expectEqual(@as(u32, HINT8_SHARDS), loaded.shard_count);
        try testing.expectEqual(@as(usize, load_bytes), loaded.table.nbytes());
    }

    // 3. Over-limit PLE table (> maxInt(i32) pages = 8 TiB - 4 KiB) is refused in BOTH plan and load mode
    //    with a message naming the tensor, its byte size, and the limit.
    {
        const over_rows: u64 = (@as(u64, std.math.maxInt(i32)) + 1) * 16; // 16 rows/page * 256 B/row = 4096 B/page
        const over_bytes: u64 = over_rows * 256;
        try testing.expectEqual(qwen4.metal_weights.MAX_PLE_WRAP_BYTES + 4096, over_bytes);

        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "model");
        try tmp.dir.createDirPath(io, "NGRAM-TABLE");
        var model = try tmp.dir.openDir(io, "model", .{});
        defer model.close(io);
        var table = try tmp.dir.openDir(io, "NGRAM-TABLE", .{});
        defer table.close(io);

        const cfg_json = try writeHint8WithPleHeaderDir(a, model, io, ",\"ple_ngram_table\":{\"dir\":\"NGRAM-TABLE\"}", null);
        const model_dir = try model.realPathFileAlloc(io, ".", a);
        const over_key = "model.language_model.layers.1.ple.ple_embedding.weight";
        try writeHeaderOnlySafetensors(a, table, io, "model.safetensors", &.{
            .{ .name = over_key, .dtype = "BF16", .shape = &.{ over_rows, 128 } },
        });
        const table_dir = try table.realPathFileAlloc(io, ".", a);

        // Plan mode through MetalExecutor.planOpen
        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        var plan_refusal: mw.Refusal = .{};
        try testing.expectError(
            error.DimOutOfRange,
            exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 4096, 512, 1, 0, &nh, null, true, null, &plan_refusal),
        );
        const pmsg = plan_refusal.slice();
        try testing.expect(std.mem.indexOf(u8, pmsg, over_key) != null);
        try testing.expect(std.mem.indexOf(u8, pmsg, "8796093022208") != null);
        try testing.expect(std.mem.indexOf(u8, pmsg, "8796093018112") != null);

        // Plan mode through vtable load_bytes surfaces the refusal detail
        const open_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(cfg_json),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\"}"),
            .host = &host,
        };
        var out_bytes: u64 = 0;
        const v = vt.load_bytes.?(&open_req, &out_bytes);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v.code);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), over_key) != null);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "8796093022208") != null);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "8796093018112") != null);

        // Load mode refuses BEFORE touching arena with the same tensor/size/limit message.
        var ext_idx = try ckpt.indexCheckpointDir(testing.allocator, table_dir);
        defer ext_idx.deinit();
        var tiny_backing: [4096]u8 align(256) = @splat(0);
        var tiny_arena: QsArena = .{
            .buf = .{
                .vt = undefined,
                .raw = @ptrCast(&tiny_backing),
                .ptr = &tiny_backing,
                .len = tiny_backing.len,
                .domain = .unified_shared,
            },
        };
        var load_refusal: mw.Refusal = .{};
        try testing.expectError(
            error.DimOutOfRange,
            qwen4.metal_weights.loadWrappedPleTableAnyWithRefusal(&tiny_arena, &ext_idx, "model.language_model.layers.1", &load_refusal),
        );
        const lmsg = load_refusal.slice();
        try testing.expect(std.mem.indexOf(u8, lmsg, over_key) != null);
        try testing.expect(std.mem.indexOf(u8, lmsg, "8796093022208") != null);
        try testing.expect(std.mem.indexOf(u8, lmsg, "8796093018112") != null);
    }
}

test "planOpen #144: oQ4e affine Q6-G64 lm_head_q2 bytes accounted in OpenPlan / MemoryLedger" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();

    const VOCAB: u32 = 2048;
    const K: u32 = 2048;
    const pack = try layout.build(a, .{
        .layers = 4,
        .vocab = VOCAB,
        .experts = 8,
        .ple_shards = 1,
        .ple_shard_rows = 64,
    });
    var entries: std.ArrayList(HdrEntry) = .empty;
    for (pack.tensors) |t| {
        try entries.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape });
    }
    try writeHeaderOnlySafetensors(a, model_tmp.dir, io, "model.safetensors", entries.items);
    const cf = try model_tmp.dir.createFile(io, "config.json", .{ .truncate = true });
    defer cf.close(io);
    try cf.writeStreamingAll(io, pack.config_json);

    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, pack.config_json);

    var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .oq4e, 4096, 512, 1, 0, null, null, true, null, null);
    defer plan.deinit();

    // Exact Q2-G64 shadow tensor bytes for `[VOCAB, K]`:
    //   wq_q2 [V, K/4] u8 + ws_q2 [V, K/64] f16 + wb_q2 [V, K/64] f16 + out_v_mask_{gemv,nax}
    const q2_expected_min: u64 = @as(u64, VOCAB) * (K / 4) + 2 * (@as(u64, VOCAB) * (K / 64) * 2);

    // Also verify Q2-G64 shadow accounting matches planServableWeightsDetailed.
    var idx = try ckpt.indexCheckpointDir(testing.allocator, model_dir);
    defer idx.deinit();
    var p = try mw.planServableWeightsDetailed(testing.allocator, &idx, cfg, .oq4e, null, M5_ULTRA, .{});
    defer p.deinit();
    try testing.expect(p.weights.lm_head_q2 != null);
    const lq2 = p.weights.lm_head_q2.?;
    try testing.expectEqual(VOCAB, lq2.vocab);
    try testing.expectEqual(K, lq2.k_dim);
    const q2_actual: u64 = lq2.wq_q2.nbytes() + lq2.ws_q2.nbytes() + lq2.wb_q2.nbytes() +
        (if (lq2.out_v_mask_gemv) |t| t.nbytes() else 0) +
        (if (lq2.out_v_mask_nax) |t| t.nbytes() else 0);
    try testing.expect(q2_actual >= q2_expected_min);
    try testing.expect(p.planned_bytes >= q2_actual);
    try testing.expect(plan.memory.bytes(.weights) >= p.planned_bytes);
}

test "planOpen (#139): single-owner MTP scratch covers HINT8/oQ4e prefill observe while keeping MTP-off memory unchanged" {
    const fd = qwen4.routes.forward_dataflow;
    const mtp = qwen4.drafter_mtp;

    const Case = struct {
        label: []const u8,
        route: qwen4.route.ActiveRoute,
        experts: u32,
        topk: u32,
        vocab: u32,
        chunk: u32,
        ctx: u32,
        has_ple: bool,
        fast_caps: fd.FastWeightCaps,
    };
    const all_fast: fd.FastWeightCaps = .{
        .joined_hc = true,
        .joined_gdn = true,
        .joined_qkvi = true,
        .joined_shared_gu = true,
        .coop_moe = true,
        .hint8_o_proj = true,
        .nax_qsa = true,
    };
    const synth_fast: fd.FastWeightCaps = .{
        .joined_hc = true,
        .joined_gdn = true,
        .joined_qkvi = true,
        .joined_shared_gu = true,
        .hint8_o_proj = true,
        .nax_qsa = true,
    };
    const oq4e_fast: fd.FastWeightCaps = .{
        .affine_q8_hc = true,
        .oq4e_compact_moe = true,
        .nax_qsa = true,
        .affine_embed = true,
    };
    const cases = [_]Case{
        .{ .label = "hint8_synth_8e_c512_nople", .route = .hint8, .experts = 8, .topk = 8,.vocab = 512, .chunk = 512, .ctx = 2100, .has_ple = false, .fast_caps = synth_fast },
        .{ .label = "hint8_synth_8e_c2048_nople", .route = .hint8, .experts = 8, .topk = 8,.vocab = 512, .chunk = 2048, .ctx = 2100, .has_ple = false, .fast_caps = synth_fast },
        .{ .label = "hint8_real_256e_c1_32k", .route = .hint8, .experts = 256, .topk = 8, .vocab = 248320, .chunk = 1, .ctx = 32768, .has_ple = true, .fast_caps = all_fast },
        .{ .label = "hint8_real_256e_c63_32k", .route = .hint8, .experts = 256, .topk = 8, .vocab = 248320, .chunk = 63, .ctx = 32768, .has_ple = true, .fast_caps = all_fast },
        .{ .label = "hint8_real_256e_c256_32k", .route = .hint8, .experts = 256, .topk = 8, .vocab = 248320, .chunk = 256, .ctx = 32768, .has_ple = true, .fast_caps = all_fast },
        .{ .label = "hint8_real_256e_c512_32k", .route = .hint8, .experts = 256, .topk = 8, .vocab = 248320, .chunk = 512, .ctx = 32768, .has_ple = true, .fast_caps = all_fast },
        .{ .label = "hint8_real_256e_c2048_32k", .route = .hint8, .experts = 256, .topk = 8, .vocab = 248320, .chunk = 2048, .ctx = 32768, .has_ple = true, .fast_caps = all_fast },
        .{ .label = "hint8_real_256e_c2048_64k_split", .route = .hint8, .experts = 256, .topk = 8, .vocab = 248320, .chunk = 2048, .ctx = 65536, .has_ple = true, .fast_caps = all_fast },
        .{ .label = "hint8_real_256e_c18432_32k", .route = .hint8, .experts = 256, .topk = 8, .vocab = 248320, .chunk = 18432, .ctx = 32768, .has_ple = true, .fast_caps = all_fast },
        .{ .label = "oq4e_real_256e_c2048_32k", .route = .oq4e, .experts = 256, .topk = 8, .vocab = 248320, .chunk = 2048, .ctx = 32768, .has_ple = true, .fast_caps = oq4e_fast },
        .{ .label = "oq4e_real_256e_c2048_64k_split", .route = .oq4e, .experts = 256, .topk = 8, .vocab = 248320, .chunk = 2048, .ctx = 65536, .has_ple = true, .fast_caps = oq4e_fast },
    };

    for (cases) |tc| {
        const cfg = qwen4.served_model.withServedSizes(.{
            .vocab_size = tc.vocab,
            .num_hidden_layers = 40,
            .has_ple = tc.has_ple,
            .num_experts = tc.experts,
            .num_experts_per_tok = tc.topk,
            .gdn_state_f32 = (tc.route == .oq4e),
        });
        const mtp_bytes = mtp.requiredChainedScratchBytes(.{
            .cfg = cfg,
            .active_route = tc.route,
            .max_prefill_chunk = tc.chunk,
            .context_window = tc.ctx,
            .sh_inter = 512,
        });
        const sc_off = fd.computeExecutorScratchBytesFull(cfg, tc.route, tc.ctx, tc.chunk, 64, 32, 16, 128, 512, 1024, 2, tc.has_ple, 16, tc.fast_caps, 0, 0, .bf16);
        const sc_on = fd.computeExecutorScratchBytesFull(cfg, tc.route, tc.ctx, tc.chunk, 64, 32, 16, 128, 512, 1024, 2, tc.has_ple, 16, tc.fast_caps, 0, mtp_bytes, .bf16);

        // MTP off never reserves chained scratch; MTP on proves prefill, sub_unpack, and verify8.
        try testing.expect(sc_on >= sc_off);
        const qsa_nb: u32 = @max((@max(tc.ctx, tc.chunk) + 3) / 4, 16);
        const prefill_spec: fd.StepScratchSpec = .{
            .cfg = cfg,
            .active_route = tc.route,
            .regime = .prefill,
            .tokens_in_step = tc.chunk,
            .qsa_nb = qsa_nb,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 1024,
            .ple_k_size = 2,
            .has_ple = tc.has_ple,
            .ple_n_heads = 16,
            .ple_ngram_size = 2,
            .emit_logits = true,
            .fast_caps = tc.fast_caps,
            .prefill_router = .bf16,
        };
        var sub_spec = prefill_spec;
        sub_spec.tokens_in_step = @min(tc.chunk, fd.HINT4L_UNPACK_MIN_M - 1);
        var ver8_spec = prefill_spec;
        ver8_spec.regime = .tree_verify;
        ver8_spec.tokens_in_step = 8;

        try testing.expect(sc_on >= fd.exactStepPersistentBytes(prefill_spec) + mtp_bytes);
        try testing.expect(sc_on >= fd.exactStepPersistentBytes(sub_spec) + mtp_bytes);
        try testing.expect(sc_on >= fd.exactStepPersistentBytes(ver8_spec) + mtp_bytes);
        if (std.mem.eql(u8, tc.label, "hint8_synth_8e_c512_nople")) {
            // The #139 reproducer geometry must grow scratch when MTP is enabled so prefill observe fits.
            try testing.expect(sc_on > sc_off);
        }
    }
}

test "planOpen (#262): oQ4e lazy MTP memory budget across 4K, 16K, 128K, 1M (plain_scratch/scratch +0 B; HINT8/HINT4L +0 B)" {
    const fd = qwen4.routes.forward_dataflow;
    const mtp = qwen4.drafter_mtp;
    const page: u64 = @import("quicksilver").types.APPLE_PAGE_SIZE;

    const cfg = qwen4.served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true, .gdn_state_f32 = true });
    const oq4e_fast: fd.FastWeightCaps = .{
        .affine_q8_hc = true,
        .oq4e_compact_moe = true,
        .nax_qsa = true,
        .affine_embed = true,
    };

    const contexts = [_]u32{ 4096, 16384, 131072, 1048576 };
    for (contexts) |ctx| {
        const chunk: u32 = @min(ctx, 18432);
        const qsa_nb: u32 = @max((@max(ctx, chunk) + 3) / 4, 16);
        const mtp_chained = mtp.requiredChainedScratchBytes(.{
            .cfg = cfg,
            .active_route = .oq4e,
            .max_prefill_chunk = chunk,
            .context_window = ctx,
            .sh_inter = 512,
        });
        const sc_on = fd.computeExecutorScratchBytesFull(cfg, .oq4e, ctx, chunk, 64, 32, 16, 128, 512, 1024, 2, true, 16, oq4e_fast, 0, mtp_chained, .bf16);
        const keep_commit = exec_mod.MetalExecutor.planLazyKeepCommitScratchBytes(cfg, 30);
        const ver8_spec: fd.StepScratchSpec = .{
            .cfg = cfg,
            .active_route = .oq4e,
            .regime = .tree_verify,
            .tokens_in_step = 8,
            .qsa_nb = qsa_nb,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 1024,
            .ple_k_size = 2,
            .has_ple = true,
            .ple_n_heads = 16,
            .ple_ngram_size = 2,
            .emit_logits = true,
            .fast_caps = oq4e_fast,
            .prefill_router = .bf16,
        };
        const keep_commit_exact = std.mem.alignForward(u64, fd.exactStepPersistentBytes(ver8_spec) + keep_commit, 4096);
        // `scratch_arena` already covers `keep_commit_exact` (+0 B).
        try testing.expect(keep_commit_exact <= sc_on);

        const mtp_draft_raw = mtp.requiredLazyDraftScratchBytes(.{
            .cfg = cfg,
            .active_route = .oq4e,
            .max_prefill_chunk = chunk,
            .context_window = ctx,
            .sh_inter = 512,
        });
        var mp = try qwen4.memory_plan.MemoryPlan.init(page, true);
        for (0..exec_mod.MTP_DRAFT_ARENAS) |_| try mp.add(.mtp_draft, mtp_draft_raw);
        const mtp_draft_total = mp.bytes(.mtp_draft);
        // Tight upper bound: 2 x mtp_draft_arenas stays small (<< 0.13 GiB) at every context.
        try testing.expect(mtp_draft_total > 0);
        try testing.expect(mtp_draft_total <= 32 * 1024 * 1024);

        const base_spec: exec_mod.SlotStateSpec = .{
            .max_concurrent = 1,
            .active_route = .oq4e,
            .gdn_layers = 30,
            .full_attn_layers = 10,
            .use_gdn_pingpong = true,
            .gdn_state_f32 = true,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .conv_hist = 3,
            .gdn_qkv_dim = 8192,
            .num_key_value_heads = 2,
            .kv_cap = @max(ctx, chunk),
            .head_dim = 256,
            .qsa_pool_blocks = qsa_nb,
            .qsa_hd = 128,
            .qsa_blk_sz = 4,
            .has_ple_layer = true,
            .ple_state_len = 4,
            .ple_c_tot = 8192,
            .vocab_size = 248320,
            .has_mtp = true,
            .has_dflash2 = false,
            .df2_layers = 0,
            .df2_hkv = 2,
            .df2_head_dim = 128,
            .df2_ring_cap = 0,
            .df2_sliding_window = 0,
            .df2_num_taps = 0,
            .hc_count = 4,
            .hc_lowrank = 256,
            .num_experts_per_tok = 8,
            .hidden_size = 2048,
        };
        const st_oq4e = try exec_mod.planStateArenaBytes(testing.allocator, base_spec);
        var h8_spec = base_spec;
        h8_spec.active_route = .hint8;
        h8_spec.gdn_state_f32 = false;
        const st_h8 = try exec_mod.planStateArenaBytes(testing.allocator, h8_spec);
        try testing.expect(st_oq4e > 0 and st_h8 > 0);

        std.debug.print(
            "[plan-262] ctx={d} chunk={d} keep_commit={d} sc_on={d} mtp_draft_1={d} mtp_draft_2={d} state_oq4e={d}\n",
            .{ ctx, chunk, keep_commit_exact, sc_on, mtp_draft_total / 2, mtp_draft_total, st_oq4e },
        );
    }
}

test "planOpen (#274 B1): DFlash2 1-sync stage bytes are planned at small chunk (16) and default chunk (512)" {
    const fd = qwen4.routes.forward_dataflow;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg_json = try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);

    var df2_tmp = testing.tmpDir(.{});
    defer df2_tmp.cleanup();
    try writeDFlash2HeaderDir(a, df2_tmp.dir, io, 2048, 2, null);
    const df2_dir = try df2_tmp.dir.realPathFileAlloc(io, ".", a);

    const stage_bytes = exec_mod.MetalExecutor.planDf21SyncStageBytes(4, qwen4.drafter_dflash2.MAX_BLOCK_SIZE, 16);
    try testing.expect(stage_bytes > 0);

    for ([_]u32{ 16, 512 }) |chunk| {
        var plan = try exec_mod.MetalExecutor.planOpen(
            testing.allocator,
            model_dir,
            cfg,
            .hint8,
            1024,
            chunk,
            1,
            0,
            null,
            null,
            true,
            df2_dir,
            null,
        );
        defer plan.deinit();

        const ver8_spec: fd.StepScratchSpec = .{
            .cfg = plan.resolved_cfg,
            .active_route = plan.active_route,
            .regime = .tree_verify,
            .tokens_in_step = 8,
            .qsa_nb = plan.qsa_pool_blocks,
            .gdn_hv = plan.gdn_hv,
            .gdn_hk = plan.gdn_hk,
            .gdn_dk = plan.gdn_dk,
            .sh_inter = plan.sh_inter,
            .ple_emb_dim = plan.ple_emb_dim,
            .ple_k_size = plan.ple_k_size,
            .has_ple = plan.has_ple_layer,
            .ple_n_heads = plan.ple_n_heads,
            .ple_ngram_size = @max(plan.resolved_cfg.ple.ngram_size, 2),
            .emit_logits = true,
            .fast_caps = plan.fast_caps,
            .prefill_router = .bf16,
        };
        const ver8_need = std.mem.alignForward(u64, stage_bytes + fd.exactStepScratchBytes(ver8_spec), 4096);
        try testing.expect(plan.memory.bytes(.scratch) >= ver8_need);
    }
}

/// One value per row of `served_model.CONFIG_ROWS` that no kernel serves: the row, the field of the config, the value.
const UNSERVED = .{
    .{ "hidden_size", "hidden_size", 1024 },
    .{ "num_attention_heads", "num_attention_heads", 32 },
    .{ "num_key_value_heads", "num_key_value_heads", 4 },
    .{ "head_dim", "head_dim", 512 },
    .{ "partial_rotary_factor x head_dim", "partial_rotary_factor", 0.5 },
    .{ "indexer_n_heads", "qsa.n_heads", 8 },
    .{ "indexer_head_dim", "qsa.head_dim", 256 },
    .{ "indexer_compress_ratio", "qsa.compress_ratio", 8 },
    .{ "indexer_budget", "qsa.budget", 4096 },
    .{ "rms_norm_eps", "rms_norm_eps", 1e-5 },
    .{ "hc_count", "hc_count", 2 },
    .{ "hc_lowrank", "hc_lowrank", 512 },
    .{ "ple_conv_kernel_size", "ple_conv_kernel", 6 },
    .{ "ngram_size", "ple.ngram_size", 5 },
    .{ "num_experts", "num_experts", 512 },
    .{ "num_experts_per_tok", "num_experts_per_tok", 4 },
    .{ "moe_intermediate_size", "moe_intermediate_size", 768 },
    .{ "shared_expert_intermediate_size", "shared_expert_intermediate_size", 1024 },
    .{ "mtp_num_hidden_layers", "num_nextn_predict_layers", 2 },
    .{ "block_size", "hint8.block_size", 128 },
    .{ "hadamard", "hint8.hadamard", 64 },
    .{ "bits", "affine.bits", 3 },
    .{ "group_size", "affine.group_size", 16 },
};

fn openWith(a: std.mem.Allocator, dir: std.Io.Dir, cfg: qwen4.config.Config, r: *mw.Refusal) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    const model_dir = try dir.realPathFileAlloc(io, ".", a);
    var plan = try exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, r);
    plan.deinit();
}

test "planOpen (#312): every config value outside the table is refused by name, without a drafter" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const json = try writeHintHeaderDir(a, tmp.dir, io, 8, HINT8_EXPERTS_SECTION, .hint8, .{}, true);
    const base = try qwen4.config.parseConfigJson(a, json);
    try testing.expect(qwen4.served_model.firstUnserved(&base) == null);
    // The AMD route refuses the same values, from a GGUF. It takes exactly 256 experts.
    const rdna = qwen4.routes.rdna;
    var amd_base = base;
    amd_base.pack_format = .rdna_gguf;
    amd_base.num_experts = 256;
    _ = try rdna.validateAndSummarize(amd_base);
    var why: [160]u8 = undefined;
    var no_index = amd_base;
    no_index.qsa.n_heads = 0;
    no_index.qsa.budget = 0;
    try testing.expectError(error.InvalidLayerGeometry, rdna.validateAndSummarize(no_index));
    try testing.expectEqualStrings("config.json: indexer_n_heads is 0, this engine serves 4", rdna.unsupportedValue(no_index, &why));
    inline for (qwen4.served_model.CONFIG_ROWS) |row| {
        const case = comptime for (UNSERVED) |c| {
            if (std.mem.eql(u8, c[0], row.name)) break c;
        } else @compileError("no unserved value for " ++ row.name);
        errdefer std.debug.print("row {s}\n", .{row.name});
        var cfg = base;
        var amd = amd_base;
        const dot = comptime std.mem.indexOfScalar(u8, case[1], '.');
        for ([_]*qwen4.config.Config{ &cfg, &amd }) |c| {
            if (dot) |d| {
                @field(@field(c, case[1][0..d]), case[1][d + 1 ..]) = case[2];
                if (comptime std.mem.startsWith(u8, case[1], "affine.")) c.affine.enabled = true;
            } else @field(c, case[1]) = case[2];
        }
        try testing.expectError(error.InvalidLayerGeometry, rdna.validateAndSummarize(amd));
        const path = try std.mem.concat(a, u8, &.{ "config.json: ", if (row.section) |section| section(&base) else "", if (row.section != null) "." else "", row.name, " is " });
        try testing.expect(std.mem.startsWith(u8, rdna.unsupportedValue(amd, &why), path));
        var r: mw.Refusal = .{};
        try testing.expectError(error.ModelValueNotServed, openWith(a, tmp.dir, cfg, &r));
        try testing.expect(std.mem.startsWith(u8, r.slice(), path));
    }

    const rope = "\"rope_parameters\":{";
    for ([_]struct { with: []const u8, served: bool }{
        .{ .with = rope ++ "\"rope_type\":\"default\",", .served = true },
        .{ .with = rope ++ "\"type\":\"default\",\"mrope_section\":[11,11,10],", .served = true },
        .{ .with = "\"rope_scaling\":null," ++ rope, .served = true },
        .{ .with = rope ++ "\"rope_type\":\"yarn\",\"factor\":4,", .served = false },
        .{ .with = "\"rope_scaling\":{\"type\":\"linear\",\"factor\":2}," ++ rope, .served = false },
    }) |c| {
        errdefer std.debug.print("{s}\n", .{c.with});
        const cfg = try qwen4.config.parseConfigJson(a, try std.mem.replaceOwned(u8, a, json, rope, c.with));
        try testing.expectEqual(c.served, qwen4.served_model.firstUnserved(&cfg) == null);
        if (c.served) continue;
        var r: mw.Refusal = .{};
        try testing.expectError(error.ModelValueNotServed, openWith(a, tmp.dir, cfg, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "RoPE type") != null);
    }
}

test "vtable (#404): load_bytes and open refuse the same config with the same words" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const Host = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = Host.log, .wake = Host.wake };

    const Pack = enum { hint8, oq4e };
    for ([_]struct { pack: Pack, from: []const u8, to: []const u8, why: []const u8 }{
        .{ .pack = .hint8, .from = "\"block_size\":256", .to = "\"block_size\":128", .why = "config.json: hint4l_quant.block_size is 128, this engine serves 256" },
        .{ .pack = .hint8, .from = "\"hadamard\":256", .to = "\"hadamard\":64", .why = "config.json: hint4l_quant.hadamard is 64, this engine serves 256" },
        .{ .pack = .hint8, .from = "\"head_dim\":256", .to = "\"head_dim\":128", .why = "config.json: head_dim is 128, this engine serves 256" },
        .{ .pack = .hint8, .from = "\"num_hidden_layers\":4", .to = "\"num_hidden_layers\":200", .why = "qwen4 checkpoint exceeds maximum supported GDN layers (128)" },
        .{ .pack = .oq4e, .from = "\"group_size\":64,\"bits\":4,", .to = "\"group_size\":64,\"bits\":3,", .why = "config.json: quantization.bits is 3, this engine serves 2, 4, 6 or 8" },
        .{ .pack = .oq4e, .from = "\"group_size\":64,\"bits\":4,", .to = "\"group_size\":16,\"bits\":4,", .why = "config.json: quantization.group_size is 16, this engine serves 32, 64 or 128" },
    }) |c| {
        errdefer std.debug.print("{s} -> {s}\n", .{ c.from, c.to });
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const json = switch (c.pack) {
            .hint8 => try writeHintHeaderDir(a, tmp.dir, io, 8, HINT8_EXPERTS_SECTION, .hint8, .{}, true),
            .oq4e => try writeOq4eHeaderDir(a, tmp.dir, io, .{}),
        };
        const at = std.mem.indexOf(u8, json, c.from) orelse return error.TestUnexpectedResult;
        const bad = try std.mem.concat(a, u8, &.{ json[0..at], c.to, json[at + c.from.len ..] });
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = bad });
        const args: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(try tmp.dir.realPathFileAlloc(io, ".", a)),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(bad),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = .{},
            .host = &host,
        };
        const vt = vt_mod.loadVtableV3();
        var bytes: u64 = 0;
        const loaded = vt.load_bytes.?(&args, &bytes);
        try testing.expectEqualStrings(c.why, loaded.whySlice());
        var info: vt_mod.QsModelInfo = .{};
        var verdict: vt_mod.Verdict = .{};
        try testing.expect(vt.open.?(&args, &info, &verdict) == null);
        try testing.expectEqualStrings(c.why, verdict.whySlice());
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, loaded.code);
        try testing.expectEqual(loaded.code, verdict.code);
    }
}

test "planOpen (#312): tensors of another shape or format are refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const Case = struct { kind: SynthExpertKind = .hint8, tensor: []const u8, dtype: []const u8, shape: []const u64, why: []const u8 };
    for ([_]Case{
        .{ .tensor = "layers.0.attn_hyper_connection.hc_norm.weight", .dtype = "BF16", .shape = &.{ 2048, 4 }, .why = "expected [4, 2048]" },
        .{ .tensor = "layers.0.mlp_hyper_connection.hc_norm.weight", .dtype = "BF16", .shape = &.{8191}, .why = "expected [4, 2048]" },
        .{ .tensor = "layers.0.linear_attn.conv1d.weight", .dtype = "BF16", .shape = &.{ 8192, 3 }, .why = "expected [8192, 4]" },
        .{ .tensor = "layers.0.linear_attn.in_proj_a.weight", .dtype = "BF16", .shape = &.{ 32, 2048, 1 }, .why = "expected a matrix" },
        .{ .tensor = "layers.0.linear_attn.A_log", .dtype = "F32", .shape = &.{ 1, 32 }, .why = "expected [32]" },
        .{ .tensor = "layers.3.self_attn.q_norm.weight", .dtype = "BF16", .shape = &.{ 1, 256 }, .why = "expected [256]" },
        .{ .tensor = "layers.0.mlp.shared_expert_gate.weight", .dtype = "BF16", .shape = &.{ 1, 2048, 2 }, .why = "expected a matrix" },
        .{ .tensor = "layers.0.mlp.experts.gate_up_proj.scales", .dtype = "F32", .shape = &.{ 4, 8, 1024 }, .why = "expected { 8, 8, 1024 }" },
        .{ .tensor = "layers.0.mlp.experts.gate_up_proj.weight", .dtype = "BF16", .shape = &.{ 8, 1024, 2048 }, .why = "found bf16" },
        .{ .tensor = "layers.0.mlp.experts.down_proj.weight", .dtype = "U8", .shape = &.{ 8, 2048, 512 }, .why = "dtype uint8, expected int8" },
        .{ .kind = .hint4l, .tensor = "layers.0.mlp.experts.gate_up_proj.mscales", .dtype = "U64", .shape = &.{ 256, 8, 1024 }, .why = "expected { 256, 1024, 8 }" },
        .{ .kind = .hint4l, .tensor = "layers.0.mlp.experts.down_proj.mscales", .dtype = "U64", .shape = &.{ 256, 2, 2048 }, .why = "expected { 256, 2048, 2 }" },
        .{ .kind = .hint4l, .tensor = "layers.0.mlp.experts.down_proj.mscales", .dtype = "U32", .shape = &.{ 256, 2048, 2 }, .why = "unsupported dtype pair (uint64, uint32)" },
        .{ .kind = .hint4v2_s16d16, .tensor = "layers.0.mlp.experts.gate_up_proj.mscales", .dtype = "U8", .shape = &.{ 256, 1024, 8 }, .why = "expected [256, 1024, 128]" },
        .{ .kind = .hint4v2_s16d16, .tensor = "layers.0.mlp.experts.down_proj.mscales", .dtype = "U8", .shape = &.{ 256, 2048, 2 }, .why = "expected [256, 2048, 32]" },
        .{ .kind = .hint4v2_s16d16, .tensor = "layers.0.mlp.experts.down_proj.mscales", .dtype = "U64", .shape = &.{ 256, 2048, 2 }, .why = "unsupported dtype pair (uint8, uint64)" },
    }) |c| {
        errdefer std.debug.print("{s} {s} {any}\n", .{ c.tensor, c.dtype, c.shape });
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const pack = try hint_layout.model(a, .{
            .experts = if (c.kind == .hint8) 8 else 256,
            .kind = c.kind,
            .quant_section = switch (c.kind) {
                .hint8 => HINT8_EXPERTS_SECTION,
                .hint4l => HINT4L_EXPERTS_SECTION,
                .hint4v2_s16d16 => hint_layout.HINT4V2_S16D16_SECTION,
                else => unreachable,
            },
        });
        const entries = try a.dupe(HdrEntry, pack.entries);
        var changed: usize = 0;
        for (entries) |*e| {
            if (!std.mem.endsWith(u8, e.name, c.tensor)) continue;
            e.dtype = c.dtype;
            e.shape = c.shape;
            changed += 1;
        }
        try testing.expectEqual(@as(usize, 1), changed);
        try writeHeaderOnlySafetensors(a, tmp.dir, io, "model.safetensors", entries);
        var r: mw.Refusal = .{};
        try testing.expect(std.meta.isError(openWith(a, tmp.dir, try qwen4.config.parseConfigJson(a, pack.config_json), &r)));
        errdefer std.debug.print("refusal: {s}\n", .{r.slice()});
        try testing.expect(std.mem.indexOf(u8, r.slice(), "layers.") != null);
        try testing.expect(std.mem.indexOf(u8, r.slice(), c.why) != null);
    }
}

test "planOpen (#312): formats that only the other route has kernels for are refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    // INT8 experts in an oQ4e pack.
    {
        var built = try buildSmallIndex(a);
        const experts = "language_model.model.layers.0.mlp.experts.";
        try putHeader(&built.idx, a, experts ++ "gate_up_proj.weight", "I8", &.{ SMALL_SIZE.experts, 1024, 2048 });
        try putHeader(&built.idx, a, experts ++ "gate_up_proj.scales", "F32", &.{ SMALL_SIZE.experts, 1024, 8 });
        try putHeader(&built.idx, a, experts ++ "down_proj.weight", "I8", &.{ SMALL_SIZE.experts, 2048, 512 });
        try putHeader(&built.idx, a, experts ++ "down_proj.scales", "F32", &.{ SMALL_SIZE.experts, 2048, 2 });
        var it = built.idx.tensors.keyIterator();
        var old: std.ArrayList([]const u8) = .empty;
        while (it.next()) |k| {
            if (std.mem.startsWith(u8, k.*, "language_model.model.layers.0.mlp.switch_mlp.")) try old.append(a, k.*);
        }
        for (old.items) |k| _ = built.idx.tensors.remove(k);
        var r: mw.Refusal = .{};
        try testing.expectError(error.UnsupportedLinearLayout, mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, &r));
        errdefer std.debug.print("refusal: {s}\n", .{r.slice()});
        try testing.expect(std.mem.indexOf(u8, r.slice(), "hint8 experts are not served on route oq4e") != null);
    }

    // An affine index projection in a HINT8 pack. This route reads every affine matrix as Q4-G64.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const pack = try hint_layout.model(a, .{ .experts = 8, .kind = .hint8, .quant_section = HINT8_EXPERTS_SECTION });
        const index = ".layers.3.self_attn.indexer.index_qk_proj.";
        var entries: std.ArrayList(HdrEntry) = .empty;
        for (pack.entries) |e| {
            const at = std.mem.indexOf(u8, e.name, index) orelse {
                try entries.append(a, e);
                continue;
            };
            if (!std.mem.endsWith(u8, e.name, ".weight")) continue;
            const base = e.name[0 .. at + index.len];
            try entries.append(a, .{ .name = e.name, .dtype = "U32", .shape = &.{ 640, 256 } });
            try entries.append(a, .{ .name = try std.mem.concat(a, u8, &.{ base, "scales" }), .dtype = "BF16", .shape = &.{ 640, 32 } });
            try entries.append(a, .{ .name = try std.mem.concat(a, u8, &.{ base, "biases" }), .dtype = "BF16", .shape = &.{ 640, 32 } });
        }
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = pack.config_json });
        try writeHeaderOnlySafetensors(a, tmp.dir, io, "model.safetensors", entries.items);
        var r: mw.Refusal = .{};
        try testing.expectError(error.UnsupportedLinearLayout, openWith(a, tmp.dir, try qwen4.config.parseConfigJson(a, pack.config_json), &r));
        errdefer std.debug.print("refusal: {s}\n", .{r.slice()});
        try testing.expect(std.mem.indexOf(u8, r.slice(), "index_qk_proj: q4_g64 ") != null);
        try testing.expect(std.mem.indexOf(u8, r.slice(), "affine matrices are not served on route hint8") != null);
    }
}

test "planOpen: PLE conv1d refuses width != 4 by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const conv_name = "language_model.model.layers.1.ple.conv1d.weight";

    // Baseline width 4 + dilation 3 (`ngram_size == 3`) is accepted.
    {
        var built = try buildSmallIndex(a);
        const planned = try mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, null);
        try testing.expect(planned > 0);
    }

    // Width != 4 (2D width 2, 3D width 2, 2D width 6) is refused by tensor name.
    for ([_][]const u64{
        &.{ 8192, 2 },
        &.{ 8192, 1, 2 },
        &.{ 8192, 6 },
    }) |bad_shape| {
        var built = try buildSmallIndex(a);
        try putHeader(&built.idx, a, conv_name, "BF16", bad_shape);
        var r: mw.Refusal = .{};
        try testing.expectError(
            error.InvalidDimensions,
            mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA, &r),
        );
        try testing.expect(std.mem.startsWith(u8, r.slice(), conv_name));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "[8192, 4]") != null);
    }
}

test "planOpen (#274 B1): DFlash2 1-sync planned scratch MiB per pack (HINT8, HINT4L) and context (4K, 16K, 128K, 1M)" {
    const fd = qwen4.routes.forward_dataflow;
    const df2 = qwen4.drafter_dflash2;

    const cfg = qwen4.served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true, .gdn_state_f32 = false });
    const dcfg = df2.withServedSizes(.{});
    const stage_bytes = exec_mod.MetalExecutor.planDf21SyncStageBytes(4, df2.MAX_BLOCK_SIZE, 16);
    const commit_bytes = exec_mod.MetalExecutor.planDFlash2CommitBytes(cfg, .hint8, 30, 10, dcfg);
    try testing.expectEqual(@as(u64, 15_376), stage_bytes);
    // The gathered keys and taps alone, as #274 counts them.
    try testing.expect(commit_bytes >= 184_320);
    // As shipped: BF16 weights that become Q4. And a drafter with HINT8 weights.
    const q4: df2.ScratchForms = .{ .fc_hint8 = false, .kv_hint8 = false, .qkv_hint8 = false, .down_hint8 = false, .selector_hint8 = false };

    const Case = struct {
        label: []const u8,
        route: qwen4.route.ActiveRoute,
        fast_caps: fd.FastWeightCaps,
    };
    const hint8_caps: fd.FastWeightCaps = .{
        .joined_hc = true,
        .joined_gdn = true,
        .joined_qkvi = true,
        .hint8_o_proj = true,
        .joined_shared_gu = true,
        .coop_moe = true,
        .nax_qsa = true,
        .ple_scale = true,
    };
    var hint4l_caps = hint8_caps;
    hint4l_caps.transient_hint4l_unpack = true;
    const packs = [_]Case{
        .{ .label = "HINT8", .route = .hint8, .fast_caps = hint8_caps },
        .{ .label = "HINT4L", .route = .hint8, .fast_caps = hint4l_caps },
    };
    const contexts = [_]u32{ 4096, 16384, 131072, 1048576 };

    for (packs) |pk| {
        for ([_]df2.ScratchForms{ q4, .all_hint8 }) |forms| for (contexts) |ctx| {
            const window = df2.maxAppendScratchBytes(dcfg, forms, dcfg.maxWaitingRows());
            const round = @max(window, df2.maxDraftScratchBytes(dcfg, forms, cfg.vocab_size));
            const chunks = [_]u32{ 512, @min(ctx, 18432) };
            for (chunks) |chunk| {
                const qsa_nb: u32 = @max((@max(ctx, chunk) + 3) / 4, 16);
                const ver8_spec: fd.StepScratchSpec = .{
                    .cfg = cfg,
                    .active_route = pk.route,
                    .regime = .tree_verify,
                    .tokens_in_step = 8,
                    .qsa_nb = qsa_nb,
                    .gdn_hv = 32,
                    .gdn_hk = 16,
                    .gdn_dk = 128,
                    .sh_inter = 512,
                    .ple_emb_dim = 1024,
                    .ple_k_size = 2,
                    .has_ple = true,
                    .ple_n_heads = 16,
                    .ple_ngram_size = 2,
                    .emit_logits = true,
                    .fast_caps = pk.fast_caps,
                    .prefill_router = .bf16,
                };
                const ver8_need = std.mem.alignForward(u64, stage_bytes + fd.exactStepScratchBytes(ver8_spec), 4096);
                var peak = fd.ScratchPeak.init(ver8_spec, exec_mod.MAX_STEP_TOKENS, .{ .alone = stage_bytes + round, .before_verify = stage_bytes, .after_verify = round });
                peak.extendPrefill(chunk);
                try testing.expect(peak.needBytes() >= ver8_need);
                try testing.expect(peak.needBytes() >= stage_bytes + fd.exactStepPersistentBytes(ver8_spec) + window);

                std.debug.print("[scratch] pack={s} hint8_drafter={} ctx={d} chunk={d} window={d} arena={d}\n", .{ pk.label, forms.fc_hint8, ctx, chunk, window, peak.arenaBytes() });
            }
        };
    }
}

test "vtable (#327-polish): ple_ngram_table.sha256, PLE verdict .unsupported, and HINT4v2 format texts" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var hctx: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&hctx), .log = NoopHost.log, .wake = NoopHost.wake };
    const vt = vt_mod.loadVtableV3();

    const ple_section = hint_layout.HINT4V2_S16D16_SECTION ++
        ",\"ple_ngram_quant\":{\"format\":\"L4G16M8-B128F-V2\",\"lut\":\"" ++ qwen4.config.HINT4V2_S16D16_TABLE ++ "\",\"row_bytes\":76}";

    // Helper: create a model dir with no inline PLE weights and a sibling external PLE table dir.
    const buildExtPlePack = struct {
        fn f(
            alloc: std.mem.Allocator,
            root_dir: std.Io.Dir,
            io_in: std.Io,
            table_dir_name: []const u8,
            extra_section: []const u8,
            table_json_bytes: ?[]const u8,
        ) !struct { model_dir: []u8, cfg_json: []const u8 } {
            try root_dir.createDirPath(io_in, "pack");
            try root_dir.createDirPath(io_in, table_dir_name);
            var pack_dir = try root_dir.openDir(io_in, "pack", .{});
            defer pack_dir.close(io_in);
            var tbl_dir = try root_dir.openDir(io_in, table_dir_name, .{});
            defer tbl_dir.close(io_in);

            const pack = try hint_layout.model(alloc, .{
                .experts = 256,
                .kind = .hint4v2_s16d16,
                .quant_section = extra_section,
                .ple_rows = hint_layout.PLE_ROWS,
            });
            var main_entries: std.ArrayList(hint_layout.Entry) = .empty;
            var tbl_entries: std.ArrayList(hint_layout.Entry) = .empty;
            for (pack.entries) |e| {
                if (std.mem.endsWith(u8, e.name, ".ple.ple_embedding.weight")) {
                    var te = e;
                    te.dtype = "U8";
                    te.shape = try alloc.dupe(u64, &.{ hint_layout.PLE_ROWS, 76 });
                    try tbl_entries.append(alloc, te);
                } else {
                    try main_entries.append(alloc, e);
                }
            }
            try pack_dir.writeFile(io_in, .{ .sub_path = "config.json", .data = pack.config_json });
            try writeHeaderOnlySafetensors(alloc, pack_dir, io_in, "model.safetensors", main_entries.items);
            try writeHeaderOnlySafetensors(alloc, tbl_dir, io_in, "model.safetensors", tbl_entries.items);
            if (table_json_bytes) |jb| {
                try tbl_dir.writeFile(io_in, .{ .sub_path = "ple_ngram_table.json", .data = jb });
            }
            return .{
                .model_dir = try pack_dir.realPathFileAlloc(io_in, ".", alloc),
                .cfg_json = pack.config_json,
            };
        }
    }.f;

    const tbl_json_good = "{\"format\":\"L4G16M8-B128F-V2\",\"row_bytes\":76,\"shards\":1}\n";
    var good_hash_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(tbl_json_good, &good_hash_raw, .{});
    const good_hex = std.fmt.bytesToHex(good_hash_raw, .lower);

    const tbl_json_bad = "{\"format\":\"L4G16M8-B128F\",\"row_bytes\":76,\"shards\":1}\n";
    var bad_hash_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(tbl_json_bad, &bad_hash_raw, .{});
    const bad_hex = std.fmt.bytesToHex(bad_hash_raw, .lower);

    // 1. Found 1: matching ple_ngram_table.sha256 opens cleanly.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const sec = try std.fmt.allocPrint(a, "{s},\"ple_ngram_table\":{{\"dir\":\"NGRAM-HINT4\",\"sha256\":\"{s}\"}}", .{ ple_section, good_hex });
        const built = try buildExtPlePack(a, tmp.dir, io, "NGRAM-HINT4", sec, tbl_json_good);
        const o: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(built.model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(built.cfg_json),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\"}"),
            .host = &host,
        };
        var bytes: u64 = 0;
        const v = vt.load_bytes.?(&o, &bytes);
        try testing.expect(v.isOk());
    }

    // 2. Found 1: different ple_ngram_table.json bytes -> refused (.unsupported), naming folder and both short digests.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const sec = try std.fmt.allocPrint(a, "{s},\"ple_ngram_table\":{{\"dir\":\"NGRAM-HINT4\",\"sha256\":\"{s}\"}}", .{ ple_section, good_hex });
        const built = try buildExtPlePack(a, tmp.dir, io, "NGRAM-HINT4", sec, tbl_json_bad);
        const o: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(built.model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(built.cfg_json),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\"}"),
            .host = &host,
        };
        var bytes: u64 = 0;
        const v = vt.load_bytes.?(&o, &bytes);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v.code);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "NGRAM-HINT4") != null);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), good_hex[0..12]) != null);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), bad_hex[0..12]) != null);
    }

    // 3. Found 1: missing ple_ngram_table.json when config names sha256 -> refused (.unsupported), naming folder and file.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const sec = try std.fmt.allocPrint(a, "{s},\"ple_ngram_table\":{{\"dir\":\"NGRAM-HINT4\",\"sha256\":\"{s}\"}}", .{ ple_section, good_hex });
        const built = try buildExtPlePack(a, tmp.dir, io, "NGRAM-HINT4", sec, null);
        const o: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(built.model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(built.cfg_json),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\"}"),
            .host = &host,
        };
        var bytes: u64 = 0;
        const v = vt.load_bytes.?(&o, &bytes);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v.code);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "NGRAM-HINT4") != null);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "ple_ngram_table.json") != null);
    }

    // 4. Found 1: pack WITHOUT ple_ngram_table.sha256 opens as today without ple_ngram_table.json.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const sec = ple_section ++ ",\"ple_ngram_table\":{\"dir\":\"NGRAM-HINT4\"}";
        const built = try buildExtPlePack(a, tmp.dir, io, "NGRAM-HINT4", sec, null);
        const o: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(built.model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(built.cfg_json),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\"}"),
            .host = &host,
        };
        var bytes: u64 = 0;
        try testing.expect(vt.load_bytes.?(&o, &bytes).isOk());
    }

    // 5. hunt-1231cp #2: detectPleFormat declaration contradictions return Verdict.Code.unsupported through vtable.
    {
        const bad_cases = [_]struct { qsec: []const u8, dtype: []const u8, width: u64 }{
            // Undeclared U8 PLE on HINT4v2
            .{ .qsec = hint_layout.HINT4V2_S16D16_SECTION, .dtype = "U8", .width = 76 },
            // Declared width mismatch (76 declared, 72 in header)
            .{ .qsec = ple_section, .dtype = "U8", .width = 72 },
            // Declaration against BF16 PLE table
            .{ .qsec = ple_section, .dtype = "BF16", .width = 128 },
        };
        for (bad_cases) |bc| {
            var tmp = testing.tmpDir(.{});
            defer tmp.cleanup();
            const pack = try hint_layout.model(a, .{
                .experts = 256,
                .kind = .hint4v2_s16d16,
                .quant_section = bc.qsec,
                .ple_rows = 64,
            });
            const patched = try a.dupe(hint_layout.Entry, pack.entries);
            for (patched) |*e| {
                if (std.mem.endsWith(u8, e.name, ".ple.ple_embedding.weight")) {
                    e.dtype = bc.dtype;
                    e.shape = try a.dupe(u64, &.{ 64, bc.width });
                }
            }
            try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = pack.config_json });
            try writeHeaderOnlySafetensors(a, tmp.dir, io, "model.safetensors", patched);
            const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
            const o: vt_mod.Open = .{
                .model_dir = vt_mod.Str.of(dir_path),
                .model_type = vt_mod.Str.of("qwen4_moe"),
                .config_json = vt_mod.Str.of(pack.config_json),
                .context = 4096,
                .max_concurrent = 1,
                .memory_budget = 0,
                .settings_json = .{},
                .options_json = vt_mod.Str.of("{\"route\":\"hint8\"}"),
                .host = &host,
            };
            var bytes: u64 = 0;
            const v = vt.load_bytes.?(&o, &bytes);
            try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v.code);
        }
    }

    // 6. hunt-1231cp #3: start line, report props, decoder_profile, and hint8 layerPlan name HINT4v2 accurately.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const pack = try hint_layout.model(a, .{
            .experts = 256,
            .kind = .hint4v2_s16d16,
            .quant_section = hint_layout.HINT4V2_S16D16_SECTION,
        });
        const cfg_json = pack.config_json;
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
        const cfg_only_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        const o: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(cfg_only_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(cfg_json),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\"}"),
            .host = &host,
        };
        var info: vt_mod.QsModelInfo = .{};
        var verdict: vt_mod.Verdict = .{};
        const h = vt.open.?(&o, &info, &verdict) orelse return error.TestUnexpectedResult;
        defer vt.close.?(h);
        const startup = std.mem.sliceTo(&info.startup, 0);
        try testing.expect(std.mem.indexOf(u8, startup, "experts=hint4v2-g16-m8") != null);

        var rbuf: [1024]u8 = undefined;
        const rlen = vt.report_json.?(h, .props, &rbuf, rbuf.len);
        const props = rbuf[0..rlen];
        try testing.expect(std.mem.indexOf(u8, props, "\"experts\":\"hint4v2-g16-m8\"") != null);

        const cfg = try qwen4.config.parseConfigJson(a, cfg_json);
        const lp_dec = qwen4.routes.hint8.layerPlan(cfg, 0, false);
        const lp_pre = qwen4.routes.hint8.layerPlan(cfg, 0, true);
        try testing.expect(std.mem.indexOf(u8, lp_dec.mlp_or_moe_graph, "hint4v2_s16d16") != null);
        try testing.expect(std.mem.indexOf(u8, lp_pre.mlp_or_moe_graph, "hint4v2_s16d16") != null);
    }
}

test "planOpen (hunt-1231fb F1): non-BF16 block_inject_weight on route hint8 is refused by name at open" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var hctx: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&hctx), .log = NoopHost.log, .wake = NoopHost.wake };
    const vt = vt_mod.loadVtableV3();

    const hint6_trunk_section =
        "\"hint4l_quant\":{\"trunk_format\":\"hint6v2-g16-m8\",\"expert_format\":\"hint4v2-g16-m8\",\"block_size\":256,\"hadamard\":256}," ++
        "\"hint4_v2\":{\"table\":\"" ++ qwen4.config.HINT4V2_S16D16_TABLE ++ "\"}," ++
        "\"hint_v2\":{\"trunk\":{\"bits\":6,\"format\":\"hint6v2-g16-m8\",\"layout\":\"L6G16M8-H256-B256F-RM-V2\",\"packing\":\"b256-plane\",\"emit_as_hint8\":false,\"table\":\"halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs\"}}";

    const Case = struct {
        label: []const u8,
        quant_section: []const u8,
        packed_trunk_bits: ?u64,
    };
    for ([_]Case{
        .{ .label = "hint6v2 U8 inject", .quant_section = hint6_trunk_section, .packed_trunk_bits = 6 },
        .{ .label = "hint8 I8 inject", .quant_section = hint_layout.HINT4V2_S16D16_SECTION, .packed_trunk_bits = null },
    }) |c| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();

        const base = try hint_layout.model(a, .{
            .experts = 256,
            .kind = .hint4v2_s16d16,
            .quant_section = c.quant_section,
            .norms = .folded,
        });
        var entries: hint_layout.List = .{ .a = a };
        for (base.entries) |e| {
            const is_target_inject = std.mem.endsWith(u8, e.name, "layers.0.attn_hyper_connection.block_inject_weight.weight");
            if (is_target_inject) {
                const stem = e.name[0 .. e.name.len - ".weight".len];
                if (c.packed_trunk_bits) |bits| {
                    try entries.add("{s}.weight", .{stem}, "U8", &.{ 4, 8192 * bits / 8 });
                    try entries.add("{s}.mscales", .{stem}, "U8", &.{ 4, (8192 / 256) * 16 });
                    try entries.add("{s}.scales", .{stem}, "F32", &.{ 8192 / 256, 4 });
                } else {
                    try entries.add("{s}.weight", .{stem}, "I8", &.{ 4, 8192 });
                    try entries.add("{s}.scales", .{stem}, "F32", &.{ 8192 / 256, 4 });
                }
                continue;
            }
            if (c.packed_trunk_bits) |bits| {
                const in_bank = std.mem.indexOf(u8, e.name, ".mlp.experts.") != null;
                if (!in_bank and std.mem.eql(u8, e.dtype, "I8")) {
                    const n = e.shape[0];
                    const k = e.shape[1];
                    try entries.add("{s}", .{e.name}, "U8", &.{ n, k * bits / 8 });
                    try entries.add("{s}.mscales", .{e.name[0 .. e.name.len - ".weight".len]}, "U8", &.{ n, (k / 256) * 16 });
                    continue;
                }
            }
            try entries.items.append(a, e);
        }

        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = base.config_json });
        try writeHeaderOnlySafetensors(a, tmp.dir, io, "model.safetensors", entries.items.items);
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        const cfg = try qwen4.config.parseConfigJson(a, base.config_json);

        var refusal: mw.Refusal = .{};
        errdefer std.debug.print("[{s}] refusal={s}\n", .{ c.label, refusal.slice() });
        if (exec_mod.MetalExecutor.planOpen(testing.allocator, dir_path, cfg, .hint8, 4096, 512, 1, 0, null, null, true, null, &refusal)) |opened| {
            var plan = opened;
            plan.deinit();
            return error.TestExpectedError;
        } else |err| try testing.expectEqual(error.UnsupportedLinearLayout, err);
        try testing.expect(std.mem.indexOf(u8, refusal.slice(), "block_inject_weight") != null);
        try testing.expect(std.mem.indexOf(u8, refusal.slice(), "bf16") != null);

        const o: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(dir_path),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(base.config_json),
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":512}"),
            .host = &host,
        };
        var bytes: u64 = 0;
        const v = vt.load_bytes.?(&o, &bytes);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v.code);
        try testing.expect(std.mem.indexOf(u8, v.whySlice(), "block_inject_weight") != null);
    }
}

test "planOpen (#383): explicit prefill_chunk wins over auto default, and load_bytes/open resolve identical auto chunk" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const built = try hint_layout.model(a, .{
        .experts = 256,
        .kind = .hint4v2_s16d16,
        .quant_section = hint_layout.HINT4V2_S16D16_SECTION,
        .norms = .folded,
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = built.config_json });
    try writeHeaderOnlySafetensors(a, tmp.dir, io, "model.safetensors", built.entries);
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, built.config_json);

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = DummyHost.log, .wake = DummyHost.wake };
    const vt = vt_mod.loadVtableV3();

    // 1. Omitted prefill_chunk (default auto=0) is picked by load_policy.choose and matches load_bytes.
    const big_budget: u64 = 64 << 30;
    var plan_auto = try exec_mod.MetalExecutor.planOpenWithOptions(
        testing.allocator,
        dir_path,
        cfg,
        .hint8,
        .auto,
        null,
        16384,
        null,
        .bf16,
        true,
        1,
        0,
        big_budget,
        null,
        null,
        true,
        null,
        null,
    );
    defer plan_auto.deinit();
    try testing.expect(plan_auto.resolved_chunk > qwen4.route.DEFAULT_PREFILL_CHUNK);

    const o_auto: vt_mod.Open = .{
        .model_dir = vt_mod.Str.of(dir_path),
        .model_type = vt_mod.Str.of("qwen4_moe"),
        .config_json = vt_mod.Str.of(built.config_json),
        .context = 16384,
        .max_concurrent = 1,
        .memory_budget = big_budget,
        .settings_json = .{},
        .options_json = vt_mod.Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };
    var lb_auto: u64 = 0;
    try testing.expect(vt.load_bytes.?(&o_auto, &lb_auto).isOk());
    try testing.expectEqual(plan_auto.memory.loadBytes(), lb_auto);

    // 2. Explicit non-zero prefill_chunk (1024) wins over auto in both planOpenWithOptions and load_bytes.
    var plan_explicit = try exec_mod.MetalExecutor.planOpenWithOptions(
        testing.allocator,
        dir_path,
        cfg,
        .hint8,
        .auto,
        null,
        16384,
        1024,
        .bf16,
        true,
        1,
        0,
        big_budget,
        null,
        null,
        true,
        null,
        null,
    );
    defer plan_explicit.deinit();
    try testing.expectEqual(@as(u32, 1024), plan_explicit.resolved_chunk);

    var o_explicit = o_auto;
    o_explicit.options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":1024}");
    var lb_explicit: u64 = 0;
    try testing.expect(vt.load_bytes.?(&o_explicit, &lb_explicit).isOk());
    try testing.expectEqual(plan_explicit.memory.loadBytes(), lb_explicit);
    try testing.expect(lb_explicit < lb_auto);

    // 3. Engine.openFromDir keeps prefill_chunk_requested == null for omitted/0 and Some(1024) for explicit.
    for ([_]struct { opts: []const u8, want_chunk_req: ?u32 }{
        .{ .opts = "{\"route\":\"hint8\"}", .want_chunk_req = null },
        .{ .opts = "{\"route\":\"hint8\",\"prefill_chunk\":0}", .want_chunk_req = null },
        .{ .opts = "{\"route\":\"hint8\",\"prefill_chunk\":1024}", .want_chunk_req = 1024 },
    }) |tc| {
        var eng = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
            .model_dir = dir_path,
            .host_config_json = built.config_json,
            .options_json = tc.opts,
            .context_window = 16384,
            .max_concurrent = 1,
            .backend = .cpu,
        });
        defer eng.close();
        try testing.expectEqual(tc.want_chunk_req, eng.prefill_chunk_requested);
    }
}

test "planOpen (drafter_window): smaller window shrinks load_bytes and ring, larger caps at 2048, default/0 preserves 2048" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var root_tmp = testing.tmpDir(.{});
    defer root_tmp.cleanup();
    const root_dir = try root_tmp.dir.realPathFileAlloc(io, ".", a);

    try root_tmp.dir.createDirPath(io, "model-hint8");
    var m_h8_dir = try root_tmp.dir.openDir(io, "model-hint8", .{});
    defer m_h8_dir.close(io);
    const h8_cfg_json = try writeVerifyReadyHint4lHeaderDir(a, m_h8_dir, io);
    const h8_model_dir = try std.fs.path.join(a, &.{ root_dir, "model-hint8" });
    const h8_cfg = try qwen4.config.parseConfigJson(a, h8_cfg_json);

    try root_tmp.dir.createDirPath(io, "sib-df2");
    var sib_df2_dir = try root_tmp.dir.openDir(io, "sib-df2", .{});
    defer sib_df2_dir.close(io);
    try writeDFlash2HeaderDir(a, sib_df2_dir, io, 2048, 2, null);

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = DummyHost.log, .wake = DummyHost.wake };
    const vt = vt_mod.loadVtableV3();

    // 1. Default (null) preserves today's Mac DFlash2 window (2048) and matches vtable.load_bytes.
    var plan_def = try exec_mod.MetalExecutor.planOpenWithDrafterWindow(
        testing.allocator,
        h8_model_dir,
        h8_cfg,
        .hint8,
        .auto,
        null,
        8192,
        512,
        .bf16,
        true,
        1,
        0,
        0,
        null,
        null,
        true,
        "../sib-df2",
        null,
        null,
    );
    defer plan_def.deinit();
    try testing.expectEqual(@as(u32, 2048), plan_def.df2_plan.?.config.sliding_window);
    try testing.expectEqual(@as(u32, 2048), plan_def.state_spec.df2_ring_cap);
    try testing.expectEqual(@as(u32, 2048), plan_def.state_spec.df2_sliding_window);

    const base_open: vt_mod.Open = .{
        .model_dir = vt_mod.Str.of(h8_model_dir),
        .model_type = vt_mod.Str.of("qwen4_moe"),
        .config_json = vt_mod.Str.of(h8_cfg_json),
        .context = 8192,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":512,\"draft_model\":\"../sib-df2\"}"),
        .host = &host,
    };
    var lb_def: u64 = 0;
    try testing.expect(vt.load_bytes.?(&base_open, &lb_def).isOk());
    try testing.expectEqual(plan_def.memory.loadBytes(), lb_def);

    // 2. Explicit drafter_window=0 produces the exact same 2048 ring and load_bytes as omitted.
    var o_zero = base_open;
    o_zero.options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":512,\"draft_model\":\"../sib-df2\",\"drafter_window\":0}");
    var lb_zero: u64 = 0;
    try testing.expect(vt.load_bytes.?(&o_zero, &lb_zero).isOk());
    try testing.expectEqual(lb_def, lb_zero);

    // 3. Smaller cap (drafter_window=512) shrinks both the ring and load_bytes, and load_bytes == planOpen.
    var plan_512 = try exec_mod.MetalExecutor.planOpenWithDrafterWindow(
        testing.allocator,
        h8_model_dir,
        h8_cfg,
        .hint8,
        .auto,
        null,
        8192,
        512,
        .bf16,
        true,
        1,
        0,
        0,
        null,
        null,
        true,
        "../sib-df2",
        512,
        null,
    );
    defer plan_512.deinit();
    try testing.expectEqual(@as(u32, 512), plan_512.df2_plan.?.config.sliding_window);
    try testing.expectEqual(@as(u32, 512), plan_512.state_spec.df2_ring_cap);
    try testing.expectEqual(@as(u32, 512), plan_512.state_spec.df2_sliding_window);
    try testing.expect(plan_512.memory.bytes(.slot_state) < plan_def.memory.bytes(.slot_state));
    try testing.expect(plan_512.memory.loadBytes() < plan_def.memory.loadBytes());

    var o_512 = base_open;
    o_512.options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":512,\"draft_model\":\"../sib-df2\",\"drafter_window\":512}");
    var lb_512: u64 = 0;
    try testing.expect(vt.load_bytes.?(&o_512, &lb_512).isOk());
    try testing.expectEqual(plan_512.memory.loadBytes(), lb_512);
    try testing.expect(lb_512 < lb_def);

    // 4. Larger value (drafter_window=4096) caps at the drafter config's sliding_window (2048).
    var plan_4096 = try exec_mod.MetalExecutor.planOpenWithDrafterWindow(
        testing.allocator,
        h8_model_dir,
        h8_cfg,
        .hint8,
        .auto,
        null,
        8192,
        512,
        .bf16,
        true,
        1,
        0,
        0,
        null,
        null,
        true,
        "../sib-df2",
        4096,
        null,
    );
    defer plan_4096.deinit();
    try testing.expectEqual(@as(u32, 2048), plan_4096.df2_plan.?.config.sliding_window);
    try testing.expectEqual(@as(u32, 2048), plan_4096.state_spec.df2_ring_cap);
    try testing.expectEqual(plan_def.memory.loadBytes(), plan_4096.memory.loadBytes());

    var o_4096 = base_open;
    o_4096.options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":512,\"draft_model\":\"../sib-df2\",\"drafter_window\":4096}");
    var lb_4096: u64 = 0;
    try testing.expect(vt.load_bytes.?(&o_4096, &lb_4096).isOk());
    try testing.expectEqual(lb_def, lb_4096);

    // 5. Lower bound (N1): values 1..(block_size - 1) are refused naming drafter_window, value, and minimum (8).
    for ([_]struct { val: u32, json: []const u8, val_str: []const u8 }{
        .{ .val = 1, .json = "{\"route\":\"hint8\",\"prefill_chunk\":512,\"draft_model\":\"../sib-df2\",\"drafter_window\":1}", .val_str = "1" },
        .{ .val = 7, .json = "{\"route\":\"hint8\",\"prefill_chunk\":512,\"draft_model\":\"../sib-df2\",\"drafter_window\":7}", .val_str = "7" },
    }) |bad| {
        var ref_bad: qwen4.model_weights.Refusal = .{};
        try testing.expectError(
            error.InvalidDrafterWindowValue,
            exec_mod.MetalExecutor.planOpenWithDrafterWindow(
                testing.allocator,
                h8_model_dir,
                h8_cfg,
                .hint8,
                .auto,
                null,
                8192,
                512,
                .bf16,
                true,
                1,
                0,
                0,
                null,
                null,
                true,
                "../sib-df2",
                bad.val,
                &ref_bad,
            ),
        );
        try testing.expect(std.mem.indexOf(u8, ref_bad.slice(), "drafter_window") != null);
        try testing.expect(std.mem.indexOf(u8, ref_bad.slice(), bad.val_str) != null);
        try testing.expect(std.mem.indexOf(u8, ref_bad.slice(), "8") != null);

        var o_bad = base_open;
        o_bad.options_json = vt_mod.Str.of(bad.json);
        var lb_bad: u64 = 0;
        const v_bad = vt.load_bytes.?(&o_bad, &lb_bad);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, v_bad.code);
        try testing.expect(std.mem.indexOf(u8, v_bad.whySlice(), "drafter_window") != null);
        try testing.expect(std.mem.indexOf(u8, v_bad.whySlice(), bad.val_str) != null);
        try testing.expect(std.mem.indexOf(u8, v_bad.whySlice(), "8") != null);
    }

    // 6. Exact lower limit (drafter_window == block_size == 8) is accepted and shrinks further.
    var plan_8 = try exec_mod.MetalExecutor.planOpenWithDrafterWindow(
        testing.allocator,
        h8_model_dir,
        h8_cfg,
        .hint8,
        .auto,
        null,
        8192,
        512,
        .bf16,
        true,
        1,
        0,
        0,
        null,
        null,
        true,
        "../sib-df2",
        8,
        null,
    );
    defer plan_8.deinit();
    try testing.expectEqual(@as(u32, 8), plan_8.df2_plan.?.config.sliding_window);
    try testing.expectEqual(@as(u32, 8), plan_8.state_spec.df2_ring_cap);
    try testing.expect(plan_8.memory.loadBytes() < plan_512.memory.loadBytes());

    var o_8 = base_open;
    o_8.options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":512,\"draft_model\":\"../sib-df2\",\"drafter_window\":8}");
    var lb_8: u64 = 0;
    try testing.expect(vt.load_bytes.?(&o_8, &lb_8).isOk());
    try testing.expectEqual(plan_8.memory.loadBytes(), lb_8);
}

test "planOpen (16x concurrency): shared 1x drafter, per-slot arenas, load_bytes == open at 1 and 16 (128K), and budget refusal" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg_json = try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, cfg_json);

    var df2_tmp = testing.tmpDir(.{});
    defer df2_tmp.cleanup();
    try writeDFlash2HeaderDir(a, df2_tmp.dir, io, 2048, 2, null);
    const df2_dir = try df2_tmp.dir.realPathFileAlloc(io, ".", a);

    const ctx_128k: u32 = 131072;
    var plan_1 = try exec_mod.MetalExecutor.planOpenWithOptions(
        testing.allocator,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        ctx_128k,
        512,
        .bf16,
        true,
        1,
        0,
        0,
        null,
        null,
        true,
        df2_dir,
        null,
    );
    defer plan_1.deinit();

    var plan_16 = try exec_mod.MetalExecutor.planOpenWithOptions(
        testing.allocator,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        ctx_128k,
        512,
        .bf16,
        true,
        16,
        0,
        0,
        null,
        null,
        true,
        df2_dir,
        null,
    );
    defer plan_16.deinit();

    // 1. Pool Blocks: at `open()`, ONLY Block 0 (`slot0_bytes`) is allocated (`extra_slot_count == 0`).
    //    `plan_16` opens cleanly for up to 16 (or 64+) places without eagerly allocating 15 extra slots.
    try testing.expectEqual(@as(u32, 0), plan_1.state_layout.extra_slot_count);
    try testing.expectEqual(@as(u32, 0), plan_16.state_layout.extra_slot_count);
    try testing.expectEqual(plan_1.state_layout.slot0_bytes, plan_16.state_layout.slot0_bytes);
    try testing.expectEqual(plan_1.memory.bytes(.slot_state), plan_16.memory.bytes(.slot_state));

    // Also verify memory-fitted contract with a 96 GiB server budget at 16x and 64x (128K) + 256K (>4 GiB page!).
    const budget_96g: u64 = 96 * 1024 * 1024 * 1024;
    var plan_64 = try exec_mod.MetalExecutor.planOpenWithOptions(
        testing.allocator,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        ctx_128k,
        512,
        .bf16,
        true,
        64,
        budget_96g,
        budget_96g,
        null,
        null,
        true,
        df2_dir,
        null,
    );
    defer plan_64.deinit();
    try testing.expect(plan_64.memory_contract.num_pages >= 2);
    try testing.expect(plan_64.memory_contract.num_pages <= 64);
    try testing.expectEqual(plan_64.memory_contract.num_pages, plan_64.memory_contract.max_batch_size);
    try testing.expect(plan_64.memory.loadBytes() + plan_64.memory_contract.totalExtraBlockBytes() <= budget_96g);

    // 2. Exact `GpuArenas.differsFrom(&plan) == null` check (load_bytes == open) at 1, 16, and 64 slots.
    const page: u64 = 16384;
    const ArenaT = @FieldType(exec_mod.MetalExecutor, "weights_arena");
    const makeArena = struct {
        fn f(n: u64) ArenaT {
            var ar: ArenaT = undefined;
            ar.buf.len = @intCast(std.mem.alignForward(u64, n, page));
            return ar;
        }
    }.f;
    for ([_]*const exec_mod.MetalExecutor.OpenPlan{ &plan_1, &plan_16, &plan_64 }) |pl| {
        var exec_stub: exec_mod.MetalExecutor = .forTest(&.{});
        exec_stub.weights_arena = makeArena(pl.memory.bytes(.weights));
        exec_stub.ple_arena = if (pl.memory.bytes(.ple_table) > 0) makeArena(pl.memory.bytes(.ple_table)) else null;
        exec_stub.state_arena = makeArena(pl.state_layout.slot0_bytes);
        exec_stub.scratch_arena = makeArena(pl.memory.bytes(.scratch));
        exec_stub.plain_scratch_arenas = @splat(null);
        if (pl.memory.bytes(.plain_scratch) > 0) {
            const one = pl.memory.bytes(.plain_scratch) / exec_mod.PLAIN_SCRATCH_ARENAS;
            for (&exec_stub.plain_scratch_arenas) |*pa| pa.* = makeArena(one);
        }
        exec_stub.mtp_draft_arenas = @splat(null);
        exec_stub.dflash2 = null;
        if (pl.memory.bytes(.drafter) > 0) {
            var dw: qwen4.drafter_dflash2.DFlash2Weights = undefined;
            dw.arena = makeArena(pl.memory.bytes(.drafter));
            exec_stub.dflash2 = dw;
        }
        exec_stub.turn = if (pl.memory.bytes(.kept_turn) > 0) .{ .arena = makeArena(pl.memory.bytes(.kept_turn)), .state = undefined } else null;
        try testing.expect(try exec_stub.gpuArenas().differsFrom(&pl.memory) == null);
        try testing.expectEqual(pl.memory.loadBytes(), exec_stub.allocatedGpuArenaBytes());
    }

    // 3. Drafter weights, kept_turn, and open-time slot_state (Block 0) are 1x across 1, 16, and 64.
    try testing.expectEqual(plan_1.memory.bytes(.drafter), plan_16.memory.bytes(.drafter));
    try testing.expectEqual(plan_1.memory.bytes(.kept_turn), plan_16.memory.bytes(.kept_turn));
    try testing.expectEqual(plan_1.memory.bytes(.slot_state), plan_64.memory.bytes(.slot_state));

    // 4. Fail-closed budget refusal below base + Block 0 names slots, ctx, and planned/budget GiB. The drafter is left
    //    out before that, so the limit is the plan without it.
    var refusal: qwen4.model_weights.Refusal = .{};
    const tight_budget = blk: {
        var without = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, null, ctx_128k, 512, .bf16, true, 16, 0, 0, null, null, true, null, null);
        defer without.deinit();
        break :blk without.memory.loadBytes() - 1;
    };
    try testing.expectError(
        error.MemoryBudgetExceeded,
        exec_mod.MetalExecutor.planOpenWithOptions(
            testing.allocator,
            model_dir,
            cfg,
            .hint8,
            .resident,
            null,
            ctx_128k,
            512,
            .bf16,
            true,
            16,
            tight_budget,
            0,
            null,
            null,
            true,
            df2_dir,
            &refusal,
        ),
    );
    try testing.expect(std.mem.indexOf(u8, refusal.slice(), "slots=16") != null);
    try testing.expect(std.mem.indexOf(u8, refusal.slice(), "ctx=131072") != null);
    try testing.expect(std.mem.indexOf(u8, refusal.slice(), "GiB") != null);

    // 5. Out-of-range max_concurrent (0 or above hard cap) fails closed with InvalidSlot.
    for ([_]u32{ 0, qwen4.pool_blocks.MAX_CONCURRENT_HARD_CAP + 1 }) |bad_slots| {
        try testing.expectError(
            error.InvalidSlot,
            exec_mod.MetalExecutor.planOpenWithOptions(
                testing.allocator,
                model_dir,
                cfg,
                .hint8,
                .resident,
                null,
                4096,
                512,
                .bf16,
                true,
                bad_slots,
                0,
                0,
                null,
                null,
                true,
                null,
                null,
            ),
        );
    }

    // 6. Batched decode at B=16 with >=64K context (`nb >= 16384`) MUST allocate
    //    `qsa_select_split_local` even though `16 > SELECT_SPLIT_MAX_ROWS (15)`, because
    //    `encodeBlockFullAttnBatched` invokes split-select per slot (`seq_len = 1`).
    for ([_]u32{ 16_384, 262_144 }) |long_nb| {
        const b16_spec: qwen4.routes.forward_dataflow.StepScratchSpec = .{
            .cfg = cfg,
            .active_route = .hint8,
            .regime = .decode_batch,
            .tokens_in_step = 16,
            .qsa_nb = long_nb,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 0,
            .ple_k_size = 0,
            .has_ple = false,
            .ple_n_heads = 0,
            .ple_ngram_size = 3,
            .emit_logits = true,
            .max_decode_batch = 16,
        };
        const b16_plan = qwen4.routes.forward_dataflow.buildScratchBufferPlan(b16_spec);
        const split_slot = b16_plan.plan.slots[b16_plan.qsa_select_split_local];
        try testing.expect(split_slot.enabled);
        try testing.expect(split_slot.elemBytes() >= 16 * 16 * 512 * 4);
    }

    // 7. 16 slots with BOTH ple_mode=.auto and prefill_chunk=null (auto): load_policy.choose
    //    prices all 16 slot arenas, and load_bytes agrees with open (`differsFrom == null`).
    {
        var plan_auto_16 = try exec_mod.MetalExecutor.planOpenWithOptions(
            testing.allocator,
            model_dir,
            cfg,
            .hint8,
            .auto,
            null,
            ctx_128k,
            null,
            .bf16,
            true,
            16,
            0,
            plan_16.memory.loadBytes() + 4 * 1024 * 1024 * 1024,
            null,
            null,
            true,
            df2_dir,
            null,
        );
        defer plan_auto_16.deinit();
        try testing.expectEqual(@as(u32, 0), plan_auto_16.state_layout.extra_slot_count);
        var exec_stub: exec_mod.MetalExecutor = .forTest(&.{});
        exec_stub.weights_arena = makeArena(plan_auto_16.memory.bytes(.weights));
        exec_stub.ple_arena = if (plan_auto_16.memory.bytes(.ple_table) > 0) makeArena(plan_auto_16.memory.bytes(.ple_table)) else null;
        exec_stub.state_arena = makeArena(plan_auto_16.state_layout.slot0_bytes);
        exec_stub.scratch_arena = makeArena(plan_auto_16.memory.bytes(.scratch));
        exec_stub.plain_scratch_arenas = @splat(null);
        if (plan_auto_16.memory.bytes(.plain_scratch) > 0) {
            const one = plan_auto_16.memory.bytes(.plain_scratch) / exec_mod.PLAIN_SCRATCH_ARENAS;
            for (&exec_stub.plain_scratch_arenas) |*pa| pa.* = makeArena(one);
        }
        exec_stub.mtp_draft_arenas = @splat(null);
        exec_stub.dflash2 = null;
        if (plan_auto_16.memory.bytes(.drafter) > 0) {
            var dw: qwen4.drafter_dflash2.DFlash2Weights = undefined;
            dw.arena = makeArena(plan_auto_16.memory.bytes(.drafter));
            exec_stub.dflash2 = dw;
        }
        exec_stub.turn = if (plan_auto_16.memory.bytes(.kept_turn) > 0) .{ .arena = makeArena(plan_auto_16.memory.bytes(.kept_turn)), .state = undefined } else null;
        try testing.expect(try exec_stub.gpuArenas().differsFrom(&plan_auto_16.memory) == null);
        try testing.expectEqual(plan_auto_16.memory.loadBytes(), exec_stub.allocatedGpuArenaBytes());
    }
}

/// What the server asks before `open`.
fn loadBytesFor(model_dir: []const u8, options: []const u8, context: u32, requests: u32, budget: u64) !u64 {
    const Host = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var ctx: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&ctx), .log = Host.log, .wake = Host.wake };
    var bytes: u64 = 0;
    const v = vt_mod.loadVtableV3().load_bytes.?(&.{
        .model_dir = vt_mod.Str.of(model_dir),
        .model_type = vt_mod.Str.of("qwen4_moe"),
        .config_json = .{},
        .context = context,
        .max_concurrent = requests,
        .memory_budget = budget,
        .settings_json = .{},
        .options_json = vt_mod.Str.of(options),
        .host = &host,
    }, &bytes);
    errdefer std.debug.print("load_bytes: {s}\n", .{v.whySlice()});
    try testing.expect(v.isOk());
    return bytes;
}

test "planOpen (drafts of several requests): without room for them the plan is the one without them" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const Policy = qwen4.step_kernels.BatchGroupPolicy;
    const Plan = exec_mod.MetalExecutor.OpenPlan;

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg = try qwen4.config.parseConfigJson(a, try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io));
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    var df2_tmp = testing.tmpDir(.{});
    defer df2_tmp.cleanup();
    try writeDFlash2HeaderDir(a, df2_tmp.dir, io, 2048, 2, null);
    const df2_dir = try df2_tmp.dir.realPathFileAlloc(io, ".", a);

    const option = "MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS";
    const Open = struct {
        dir: []const u8,
        drafter: []const u8,
        cfg: qwen4.config.Config,

        fn plan(self: @This(), requests: u32, budget: u64, drafts: bool) !Plan {
            // On is how the engine opens.
            if (drafts) _ = c_env.unsetenv(option) else _ = c_env.setenv(option, "1", 1);
            defer _ = c_env.unsetenv(option);
            return exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, self.dir, self.cfg, .hint8, .resident, null, 32768, 512, .bf16, true, requests, budget, budget, null, null, true, self.drafter, null);
        }
    };
    const open: Open = .{ .dir = model_dir, .drafter = df2_dir, .cfg = cfg };
    const LARGE: u64 = 96 * 1024 * 1024 * 1024;
    const options = try std.fmt.allocPrint(a, "{{\"ple_mode\":\"resident\",\"prefill_chunk\":512,\"draft_model\":\"{s}\"}}", .{df2_dir});

    for ([_]u32{ 2, 4 }) |requests| {
        var with = try open.plan(requests, LARGE, true);
        defer with.deinit();
        try testing.expectEqual(with.memory.loadBytes(), try loadBytesFor(model_dir, options, 32768, requests, LARGE));
        var without = try open.plan(requests, LARGE, false);
        defer without.deinit();
        try testing.expectEqual(Policy.GROUP_DRAFT_MAX_REQUESTS, with.state_spec.draft_requests);
        try testing.expectEqual(Policy.stepRows(with.state_spec.group_rows, with.state_spec.draft_group_rows, requests, 2), with.scratch_peak.base.max_decode_batch);
        try testing.expect(with.memory_contract.first_extra_block_fixed_bytes > 0);
        try testing.expectEqual(@as(u32, 0), without.state_spec.draft_requests);
        try testing.expectEqual(requests, without.scratch_peak.base.max_decode_batch);
        try testing.expectEqual(@as(u64, 0), without.memory_contract.first_extra_block_fixed_bytes);
        try testing.expect(with.memory.loadBytes() >= without.memory.loadBytes());

        const load = without.memory.loadBytes();
        const one = if (requests == 2) without.memory_contract.totalExtraBlockBytes() else without.memory_contract.bytes_per_page;
        // Room for one more request but not for the captures, and room for the load alone.
        for ([_]u64{ load + one, load }) |budget| {
            var tight = try open.plan(requests, budget, true);
            defer tight.deinit();
            var plain = try open.plan(requests, budget, false);
            defer plain.deinit();
            try testing.expectEqual(@as(u32, 0), tight.state_spec.draft_requests);
            // The step memory is for the requests that fit, not for all that were asked for.
            try testing.expectEqual(tight.memory_contract.num_pages, tight.scratch_peak.base.max_decode_batch);
            try testing.expectEqual(plain.memory.loadBytes(), tight.memory.loadBytes());
            // The server asks with the same budget, so it gets the size of the plan that opens.
            try testing.expectEqual(tight.memory.loadBytes(), try loadBytesFor(model_dir, options, 32768, requests, budget));
            try testing.expectEqual(plain.memory_contract, tight.memory_contract);
            try testing.expectEqual(@as(u32, if (budget == load) 0 else 1), tight.memory_contract.extra_block_count);
        }
    }

    // Default hint8 plain step cap is 32 rows (clamped by max_concurrent); explicit 16 keeps 16.
    const rows_option = "MLX_SERVE_QWEN4_GROUP_ROWS";
    defer _ = c_env.unsetenv(rows_option);
    for ([_]struct { ?[*:0]const u8, u32, u32 }{ .{ "16", 32, 16 }, .{ null, 32, 32 }, .{ "32", 24, 24 }, .{ "32", 64, 32 } }) |c| {
        if (c[0]) |v| _ = c_env.setenv(rows_option, v, 1) else _ = c_env.unsetenv(rows_option);
        var wide = try open.plan(c[1], LARGE, false);
        defer wide.deinit();
        try testing.expectEqual(c[2], wide.scratch_peak.base.max_decode_batch);
    }
    _ = c_env.unsetenv(rows_option);

    var alone = try open.plan(1, LARGE, true);
    defer alone.deinit();
    try testing.expectEqual(@as(u32, 0), alone.state_spec.draft_requests);
    try testing.expectEqual(@as(u32, 1), alone.scratch_peak.base.max_decode_batch);

    // B2: at max_concurrent=16, GDN round buffers live in GroupCaptures (draft_requests sets, NOT
    // one per pool place), so extra pool blocks carry zero per-place GDN-round overhead.
    {
        var with16 = try open.plan(16, LARGE, true);
        defer with16.deinit();
        var without16 = try open.plan(16, LARGE, false);
        defer without16.deinit();
        try testing.expectEqual(Policy.GROUP_DRAFT_MAX_REQUESTS, with16.state_spec.draft_requests);
        try testing.expectEqual(@as(u32, 0), without16.state_spec.draft_requests);
        // Per-place extra pool block size is identical with vs without group drafts (0 B/place GDN-round tax).
        try testing.expectEqual(without16.memory_contract.bytes_per_page, with16.memory_contract.bytes_per_page);
        try testing.expectEqual(without16.memory_contract.extra_block_count, with16.memory_contract.extra_block_count);
        const fixed_diff = with16.memory_contract.first_extra_block_fixed_bytes;
        try testing.expect(fixed_diff > 0);
        // GroupCaptures holds only `draft_requests = 2` sets (well below 16 places * ~9.4 MiB = ~150 MiB).
        try testing.expect(fixed_diff < 64 * 1024 * 1024);
    }

    // B4: with MLX_SERVE_QWEN4_GROUP_ROWS=32 and default draft cap 16, plain steps plan for 32 rows
    // while draft_group_rows stays 16 (single owner in BatchGroupPolicy / SlotStateSpec).
    {
        _ = c_env.setenv(rows_option, "32", 1);
        defer _ = c_env.unsetenv(rows_option);
        var wide32 = try open.plan(32, LARGE, true);
        defer wide32.deinit();
        try testing.expectEqual(@as(u32, 32), wide32.state_spec.group_rows);
        try testing.expectEqual(@as(u32, 16), wide32.state_spec.draft_group_rows);
        try testing.expectEqual(@as(u32, 32), wide32.scratch_peak.base.max_decode_batch);
        try testing.expectEqual(@as(u32, 16), Policy.draftStepRows(wide32.state_spec.draft_group_rows, 32, wide32.state_spec.draft_requests));
    }

    // The rows of a step: default is 32 on hint8 (empty uses default 32; max_concurrent <= 16 still plans <= 16).
    for ([_][2]u32{ .{ 1, 1 }, .{ 2, 8 }, .{ 8, 8 }, .{ 16, 16 }, .{ 64, 32 } }) |c| {
        _ = c_env.unsetenv(rows_option);
        var default = try open.plan(c[0], LARGE, true);
        defer default.deinit();
        try testing.expectEqual(@as(u32, 32), default.state_spec.group_rows);
        try testing.expectEqual(c[1], default.scratch_peak.base.max_decode_batch);
        for ([_][*:0]const u8{ "32", "" }) |value| {
            _ = c_env.setenv(rows_option, value, 1);
            var same = try open.plan(c[0], LARGE, true);
            defer same.deinit();
            try testing.expectEqual(default.memory.loadBytes(), same.memory.loadBytes());
            try testing.expectEqual(default.memory_contract, same.memory_contract);
            try testing.expectEqual(default.scratch_peak.base.max_decode_batch, same.scratch_peak.base.max_decode_batch);
        }
    }

    // Fail-closed open refusal on invalid values of all five MLX_SERVE_QWEN4_GROUP_* switches (F1).
    for ([_]struct { name: [*:0]const u8, bad: [*:0]const u8, want: []const u8 }{
        .{ .name = "MLX_SERVE_QWEN4_GROUP_ROWS", .bad = "many", .want = "MLX_SERVE_QWEN4_GROUP_ROWS must be an integer from 16 to 128" },
        .{ .name = "MLX_SERVE_QWEN4_GROUP_ROWS", .bad = "4", .want = "MLX_SERVE_QWEN4_GROUP_ROWS must be an integer from 16 to 128" },
        .{ .name = "MLX_SERVE_QWEN4_GROUP_ROWS", .bad = "129", .want = "MLX_SERVE_QWEN4_GROUP_ROWS must be an integer from 16 to 128" },
        .{ .name = "MLX_SERVE_QWEN4_GROUP_DENSE", .bad = "off", .want = "MLX_SERVE_QWEN4_GROUP_DENSE must be 0, 1, or 2" },
        .{ .name = "MLX_SERVE_QWEN4_GROUP_DENSE", .bad = "3", .want = "MLX_SERVE_QWEN4_GROUP_DENSE must be 0, 1, or 2" },
        .{ .name = "MLX_SERVE_QWEN4_GROUP_GDN_QUANT", .bad = "yes", .want = "MLX_SERVE_QWEN4_GROUP_GDN_QUANT must be 0 or 1" },
        .{ .name = "MLX_SERVE_QWEN4_GROUP_HC", .bad = "no", .want = "MLX_SERVE_QWEN4_GROUP_HC must be 0 or 1" },
        .{ .name = "MLX_SERVE_QWEN4_GROUP_EXPERTS", .bad = "false", .want = "MLX_SERVE_QWEN4_GROUP_EXPERTS must be 0 or 1" },
        .{ .name = "MLX_SERVE_QWEN4_GROUP_Q2_HEAD", .bad = "true", .want = "MLX_SERVE_QWEN4_GROUP_Q2_HEAD must be 0 or 1" },
    }) |tc| {
        _ = c_env.setenv(tc.name, tc.bad, 1);
        defer _ = c_env.unsetenv(tc.name);
        var refusal: qwen4.model_weights.Refusal = .{};
        try testing.expectError(
            error.InvalidGroupOption,
            exec_mod.MetalExecutor.planOpenWithOptions(
                testing.allocator,
                model_dir,
                cfg,
                .hint8,
                .resident,
                null,
                32768,
                null,
                .bf16,
                true,
                16,
                LARGE,
                LARGE,
                null,
                null,
                true,
                df2_dir,
                &refusal,
            ),
        );
        try testing.expectEqualStrings(tc.want, refusal.slice());
    }

    // With 32 rows (default) vs explicit 16 rows, the plan grows, and everybody who asks for the limit gets the same.
    _ = c_env.setenv(rows_option, "16", 1);
    var small = try open.plan(64, LARGE, true);
    defer small.deinit();
    _ = c_env.unsetenv(rows_option);
    var large = try open.plan(64, LARGE, true);
    defer large.deinit();
    try testing.expect(large.memory_contract.first_extra_block_fixed_bytes > small.memory_contract.first_extra_block_fixed_bytes);
    try testing.expect(large.memory.loadBytes() >= small.memory.loadBytes());

    // 128-row / 32-request drafting memory plan counts in `load_bytes` and `memory_contract`,
    // while `max_concurrent = 1` stays +0 B identical to defaults.
    {
        const draft_rows_opt = "MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS";
        const draft_reqs_opt = "MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS";
        defer {
            _ = c_env.unsetenv(draft_rows_opt);
            _ = c_env.unsetenv(draft_reqs_opt);
            _ = c_env.setenv(rows_option, "32", 1);
        }
        _ = c_env.setenv(rows_option, "64", 1);
        _ = c_env.setenv(draft_rows_opt, "64", 1);
        _ = c_env.setenv(draft_reqs_opt, "32", 1);
        var plan64 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, null, 32768, 512, .bf16, true, 32, LARGE, LARGE, null, null, true, df2_dir, null);
        defer plan64.deinit();
        try testing.expectEqual(@as(u32, 64), plan64.scratch_peak.base.max_decode_batch);
        try testing.expectEqual(plan64.memory.loadBytes(), try loadBytesFor(model_dir, options, 32768, 32, LARGE));

        _ = c_env.setenv(rows_option, "128", 1);
        _ = c_env.setenv(draft_rows_opt, "128", 1);
        _ = c_env.setenv(draft_reqs_opt, "32", 1);
        var plan128 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, null, 32768, 512, .bf16, true, 32, LARGE, LARGE, null, null, true, df2_dir, null);
        defer plan128.deinit();
        try testing.expectEqual(@as(u32, 128), plan128.state_spec.group_rows);
        try testing.expectEqual(@as(u32, 128), plan128.state_spec.draft_group_rows);
        try testing.expectEqual(@as(u32, 32), plan128.state_spec.draft_requests);
        try testing.expectEqual(@as(u32, 128), plan128.scratch_peak.base.max_decode_batch);
        try testing.expectEqual(plan128.memory.loadBytes(), try loadBytesFor(model_dir, options, 32768, 32, LARGE));
        try testing.expect(plan128.memory.loadBytes() > plan64.memory.loadBytes());
        try testing.expect(plan128.memory_contract.first_extra_block_fixed_bytes > plan64.memory_contract.first_extra_block_fixed_bytes);

        var alone128 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, null, 32768, 512, .bf16, true, 1, LARGE, LARGE, null, null, true, df2_dir, null);
        defer alone128.deinit();
        try testing.expectEqual(alone.memory.loadBytes(), alone128.memory.loadBytes());
        try testing.expectEqual(@as(u32, 1), alone128.scratch_peak.base.max_decode_batch);

        // Recipe/CLI `GroupEngineOptions` (pure JSON, zero env vars) plans the exact same 128r/32-req bytes.
        _ = c_env.unsetenv(rows_option);
        _ = c_env.unsetenv(draft_rows_opt);
        _ = c_env.unsetenv(draft_reqs_opt);
        var plan128_opt = try exec_mod.MetalExecutor.planOpenWithGroupOptions(
            testing.allocator,
            model_dir,
            cfg,
            .hint8,
            .resident,
            null,
            32768,
            512,
            .bf16,
            true,
            32,
            LARGE,
            LARGE,
            null,
            null,
            true,
            df2_dir,
            null,
            .{ .rows = 128, .draft_rows = 128, .draft_requests = 32, .q2_head = true },
            null,
        );
        defer plan128_opt.deinit();
        try testing.expectEqual(plan128.memory.loadBytes(), plan128_opt.memory.loadBytes());
        try testing.expectEqual(@as(u32, 128), plan128_opt.state_spec.group_rows);
        try testing.expectEqual(@as(u32, 128), plan128_opt.state_spec.draft_group_rows);
        try testing.expectEqual(@as(u32, 32), plan128_opt.state_spec.draft_requests);
        try testing.expect(plan128_opt.state_spec.group_q2_head);
        var json_opt_buf: [512]u8 = undefined;
        const json_opt = try std.fmt.bufPrint(
            &json_opt_buf,
            "{{\"prefill_chunk\":512,\"draft_model\":\"{s}\",\"group_rows\":128,\"group_draft_rows\":128,\"group_draft_requests\":32,\"group_q2_head\":true}}",
            .{df2_dir},
        );
        try testing.expectEqual(plan128_opt.memory.loadBytes(), try loadBytesFor(model_dir, json_opt, 32768, 32, LARGE));
    }
    var exec: exec_mod.MetalExecutor = .forTest(&.{});
    exec.state_spec = large.state_spec;
    try testing.expectEqual(@as(u32, 32), exec.groupRows());
    try testing.expectEqual(@as(u32, 32), exec.groupRequests());
    try testing.expectEqual(exec.groupRows(), try Policy.configuredGroupRowsChecked(.hint8));
    try testing.expectEqual(@as(u32, 16), try Policy.configuredGroupRowsChecked(.oq4e));
    try testing.expectEqual(exec.groupRows(), large.scratch_peak.base.max_decode_batch);
    try testing.expectEqual(@as(usize, 2), exec_mod.GroupCaptures.count(large.state_spec));

    const planCaptures = struct {
        fn run(gpa: std.mem.Allocator, spec: exec_mod.SlotStateSpec) !void {
            try testing.expect(try exec_mod.GroupCaptures.planBytes(gpa, spec) > 0);
        }
    }.run;
    try testing.checkAllAllocationFailures(testing.allocator, planCaptures, .{large.state_spec});
}

test "planOpen (hunt-1231rg): dropGroupDrafts re-plans small-window drafter scratch to match unset plan" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const Plan = exec_mod.MetalExecutor.OpenPlan;

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg = try qwen4.config.parseConfigJson(a, try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io));
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    var df2_tmp = testing.tmpDir(.{});
    defer df2_tmp.cleanup();
    try writeDFlash2HeaderDir(a, df2_tmp.dir, io, 2048, 2, null);
    const df2_dir = try df2_tmp.dir.realPathFileAlloc(io, ".", a);

    const option = "MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS";
    const Open = struct {
        dir: []const u8,
        drafter: []const u8,
        cfg: qwen4.config.Config,

        fn plan(self: @This(), requests: u32, budget: u64, group_draft_val: ?[*:0]const u8) !Plan {
            if (group_draft_val) |v| _ = c_env.setenv(option, v, 1) else _ = c_env.unsetenv(option);
            defer _ = c_env.unsetenv(option);
            // Small drafter_window=8 and small context_window=64 so group commit+draft scratch
            // exceeds both solo drafter base and prefill scratch (red proof for #hunt-1231rg).
            return exec_mod.MetalExecutor.planOpenWithDrafterWindow(testing.allocator, self.dir, self.cfg, .hint8, .resident, null, 64, null, .bf16, true, requests, budget, budget, null, null, true, self.drafter, 8, null);
        }
    };
    const open: Open = .{ .dir = model_dir, .drafter = df2_dir, .cfg = cfg };
    const LARGE: u64 = 96 * 1024 * 1024 * 1024;

    var plain_large = try open.plan(4, LARGE, "1");
    defer plain_large.deinit();
    var with_large = try open.plan(4, LARGE, "4");
    defer with_large.deinit();
    try testing.expectEqual(@as(u32, 4), with_large.state_spec.draft_requests);
    try testing.expect(with_large.drafter_chained_scratch_bytes > plain_large.drafter_chained_scratch_bytes);
    try testing.expect(with_large.memory.bytes(.scratch) > plain_large.memory.bytes(.scratch));

    const no_drafts_load = plain_large.memory.loadBytes();
    var plain_tight = try open.plan(4, no_drafts_load, "1");
    defer plain_tight.deinit();
    for ([_]?[*:0]const u8{ "4", null }) |env_val| {
        var dropped = try open.plan(4, no_drafts_load, env_val);
        defer dropped.deinit();

        try testing.expectEqual(@as(u32, 0), dropped.state_spec.draft_requests);
        try testing.expectEqual(plain_tight.drafter_chained_scratch_bytes, dropped.drafter_chained_scratch_bytes);
        try testing.expectEqual(plain_tight.scratch_peak.extras, dropped.scratch_peak.extras);
        try testing.expectEqual(plain_tight.memory.loadBytes(), dropped.memory.loadBytes());
        for (std.enums.values(qwen4.memory_plan.Part)) |part| {
            try testing.expectEqual(plain_tight.memory.bytes(part), dropped.memory.bytes(part));
        }
        try testing.expectEqual(plain_tight.memory_contract, dropped.memory_contract);
    }

    // Exactly room for two requests without drafts: the plan for two loses its drafts and is the one without them.
    {
        var plain_two = try open.plan(2, LARGE, "1");
        defer plain_two.deinit();
        var with_two = try open.plan(2, LARGE, "2");
        defer with_two.deinit();
        try testing.expect(with_two.drafter_chained_scratch_bytes > plain_two.drafter_chained_scratch_bytes);
        var two = try open.plan(2, plain_two.memory.loadBytes() + plain_two.memory_contract.totalExtraBlockBytes(), "2");
        defer two.deinit();
        try testing.expect(two.dropped_group_drafts);
        try testing.expectEqual(@as(u32, 2), two.memory_contract.num_pages);
        try testing.expectEqual(@as(u32, 0), two.state_spec.draft_requests);
        try testing.expectEqual(plain_two.drafter_chained_scratch_bytes, two.drafter_chained_scratch_bytes);
        try testing.expectEqual(plain_two.scratch_peak.extras, two.scratch_peak.extras);
        for (std.enums.values(qwen4.memory_plan.Part)) |part| {
            try testing.expectEqual(plain_two.memory.bytes(part), two.memory.bytes(part));
        }
    }

    // With the default of 16 rows, up to 16 requests may draft.
    for ([_]struct { [*:0]const u8, u32 }{ .{ "12", 12 }, .{ "16", 16 }, .{ "17", 16 } }) |c| {
        var many = try open.plan(20, LARGE, c[0]);
        defer many.deinit();
        try testing.expectEqual(c[1], many.state_spec.draft_requests);
    }
}

test "planOpen (#468): at open, the plan for 16 requests is the plan for one" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg = try qwen4.config.parseConfigJson(a, try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io));
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    var df2_tmp = testing.tmpDir(.{});
    defer df2_tmp.cleanup();
    try writeDFlash2HeaderDir(a, df2_tmp.dir, io, 2048, 2, null);
    const df2_dir = try df2_tmp.dir.realPathFileAlloc(io, ".", a);

    const budget: u64 = 96 * 1024 * 1024 * 1024;
    for ([_]?[]const u8{ null, df2_dir }) |drafter| {
        for ([_]u32{ 2048, 18432 }) |chunk| {
            var one = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, null, 32768, chunk, .bf16, true, 1, budget, budget, null, null, true, drafter, null);
            defer one.deinit();
            var many = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, null, 32768, chunk, .bf16, true, 16, budget, budget, null, null, true, drafter, null);
            defer many.deinit();
            try testing.expectEqual(@as(u32, 0), one.memory_contract.extra_block_count);
            try testing.expect(many.memory_contract.extra_block_count > 0);
            for (std.enums.values(qwen4.memory_plan.Part)) |part| {
                testing.expectEqual(one.memory.bytes(part), many.memory.bytes(part)) catch |err| {
                    std.debug.print("chunk {d}, drafter {}: {t}\n", .{ chunk, drafter != null, part });
                    return err;
                };
            }
        }
    }
}

test "planOpen (#468): without room for the draft model alone, the model opens without it and names a context that fits" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg = try qwen4.config.parseConfigJson(a, try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io));
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    var df2_tmp = testing.tmpDir(.{});
    defer df2_tmp.cleanup();
    try writeDFlash2HeaderDir(a, df2_tmp.dir, io, 2048, 2, null);
    const df2_dir = try df2_tmp.dir.realPathFileAlloc(io, ".", a);

    const Open = struct {
        dir: []const u8,
        cfg: qwen4.config.Config,

        fn plan(self: @This(), context: u32, requests: u32, budget: u64, drafter: ?[]const u8, refusal: ?*mw.Refusal) !exec_mod.MetalExecutor.OpenPlan {
            return exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, self.dir, self.cfg, .hint8, .auto, null, context, null, .bf16, true, requests, budget, 0, null, null, true, drafter, refusal);
        }

        /// The least memory for this context: the smallest chunk, no drafts for groups, the PLE table on disk if there is one.
        fn least(self: @This(), context: u32, requests: u32, drafter: ?[]const u8) !u64 {
            const option = "MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS";
            _ = c_env.setenv(option, "1", 1);
            defer _ = c_env.unsetenv(option);
            var bytes: u64 = std.math.maxInt(u64);
            for ([_]qwen4.ple_storage.PleModeOption{ .resident, .cached }) |mode| {
                var p = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, self.dir, self.cfg, .hint8, mode, null, context, 512, .bf16, true, requests, 0, 0, null, null, true, drafter, null);
                defer p.deinit();
                if (mode == .resident or p.ple_table_bytes > 0) bytes = @min(bytes, p.memory.loadBytes());
            }
            return bytes;
        }
    };
    const open: Open = .{ .dir = model_dir, .cfg = cfg };

    for ([_]u32{ 1, 4 }) |requests| {
        const with_drafter = try open.least(32768, requests, df2_dir);

        // Exactly enough: the draft model stays.
        var enough = try open.plan(32768, requests, with_drafter, df2_dir, null);
        defer enough.deinit();
        try testing.expect(enough.df2_plan != null);
        try testing.expectEqual(@as(?[]u8, null), enough.df2_unsupported_reason);

        // One byte less: the plan is the one without the draft model.
        var without = try open.plan(32768, requests, with_drafter - 1, df2_dir, null);
        defer without.deinit();
        var none = try open.plan(32768, requests, with_drafter - 1, null, null);
        defer none.deinit();
        try testing.expect(without.df2_plan == null and without.df2_path == null);
        try testing.expectEqual(@as(u64, 0), without.memory.bytes(.drafter));
        try testing.expectEqual(none.memory.loadBytes(), without.memory.loadBytes());
        try testing.expectEqual(none.resolved_chunk, without.resolved_chunk);
        try testing.expectEqual(none.memory_contract, without.memory_contract);
        try testing.expectEqualStrings("no memory for it; --context 16384 fits", without.df2_unsupported_reason.?);
        var at_hint = try open.plan(16384, requests, with_drafter - 1, df2_dir, null);
        defer at_hint.deinit();
        try testing.expect(at_hint.df2_plan != null);

        // Without room for the model itself, the load is still refused, with the size of the smallest plan.
        const smallest = try open.least(32768, requests, null);
        var refusal: mw.Refusal = .{};
        try testing.expectError(error.MemoryBudgetExceeded, open.plan(32768, requests, smallest - 1, df2_dir, &refusal));
        try testing.expect(std.mem.indexOf(u8, refusal.slice(), "memory budget exceeded for ctx=32768") != null);
        try testing.expect(std.mem.indexOf(u8, refusal.slice(), try std.fmt.allocPrint(a, ": needed={d} (", .{smallest})) != null);

        // The server compares the same sizes with its budget.
        const options = try std.fmt.allocPrint(a, "{{\"draft_model\":\"{s}\"}}", .{df2_dir});
        try testing.expectEqual(with_drafter, enough.memory.loadBytes());
        for ([_]u64{ with_drafter, with_drafter - 1, smallest - 1 }, [_]u64{ with_drafter, without.memory.loadBytes(), smallest }) |budget, want| {
            try testing.expectEqual(want, try loadBytesFor(model_dir, options, 32768, requests, budget));
        }
        try testing.expect(without.memory.loadBytes() < with_drafter);
    }

    // The automatic context gets smaller to keep the draft model. Only if no context has room for it, it is dropped.
    {
        const options = try std.fmt.allocPrint(a, "{{\"draft_model\":\"{s}\"}}", .{df2_dir});
        const half = try open.least(16384, 1, df2_dir);
        const none_fits = try open.least(2048, 1, df2_dir) - 1;
        try testing.expect(half < try open.least(32768, 1, df2_dir));
        for ([_]u64{ half, none_fits }, [_]bool{ true, false }) |budget, drafts| {
            var auto = try open.plan(0, 1, budget, df2_dir, null);
            defer auto.deinit();
            try testing.expect(auto.context_choice.auto);
            try testing.expect(auto.memory.loadBytes() <= budget);
            try testing.expectEqual(drafts, auto.df2_plan != null);
            if (drafts) {
                try testing.expectEqual(@as(u32, 16384), auto.context_window);
            } else {
                try testing.expectEqualStrings("no memory for it", auto.df2_unsupported_reason.?);
                // It is the plan that the engine makes without a draft model.
                var none = try open.plan(0, 1, budget, null, null);
                defer none.deinit();
                try testing.expectEqual(none.context_window, auto.context_window);
                try testing.expectEqual(none.memory.loadBytes(), auto.memory.loadBytes());
            }
            try testing.expectEqual(auto.memory.loadBytes(), try loadBytesFor(model_dir, options, 0, 1, budget));
        }
        // Nothing fits: the server gets the size of the smallest plan, and `open` refuses.
        const smallest = try open.least(2048, 1, null);
        try testing.expectEqual(smallest, try loadBytesFor(model_dir, options, 0, 1, smallest - 1));
        var refusal: mw.Refusal = .{};
        try testing.expectError(error.MemoryBudgetExceeded, open.plan(0, 1, smallest - 1, df2_dir, &refusal));
        try testing.expect(std.mem.indexOf(u8, refusal.slice(), "memory budget exceeded for ctx=32768") != null);
    }

    // A context of the user: with too many requests for the budget, the model opens with fewer. Short prompt steps, so
    // that the decode steps count.
    {
        const Requests = struct {
            fn plan(o: Open, requests: u32, budget: u64, drafter: ?[]const u8, refusal: ?*mw.Refusal) !exec_mod.MetalExecutor.OpenPlan {
                return exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, o.dir, o.cfg, .hint8, .auto, null, 4096, 8, .bf16, true, requests, budget, 0, null, null, true, drafter, refusal);
            }
        };
        var four = try Requests.plan(open, 4, 0, null, null);
        defer four.deinit();
        var sixteen = try Requests.plan(open, 16, 0, null, null);
        defer sixteen.deinit();
        try testing.expect(four.memory.loadBytes() < sixteen.memory.loadBytes());
        for ([_]?[]const u8{ null, df2_dir }) |drafter| {
            var one = try Requests.plan(open, 1, four.memory.loadBytes(), drafter, null);
            defer one.deinit();
            var fewer = try Requests.plan(open, 16, four.memory.loadBytes(), drafter, null);
            defer fewer.deinit();
            try testing.expect(fewer.memory.loadBytes() + fewer.memory_contract.totalExtraBlockBytes() <= four.memory.loadBytes());
            try testing.expect(fewer.memory_contract.num_pages < 16);
            try testing.expectEqual(@as(u32, 4096), fewer.context_window);
            try testing.expectEqual(one.df2_plan != null, fewer.df2_plan != null);
            try testing.expect(fewer.context_choice.why == .explicit);
        }
        // Not enough for one request: refused.
        var least_one = try Requests.plan(open, 1, 0, null, null);
        defer least_one.deinit();
        try testing.expectError(error.MemoryBudgetExceeded, Requests.plan(open, 16, least_one.memory.loadBytes() - 1, null, null));
    }

    // A context of the user that leaves room for three requests gives three.
    {
        const plenty: u64 = 96 << 30;
        var three = try open.plan(32768, 3, plenty, null, null);
        defer three.deinit();
        try testing.expectEqual(@as(u32, 3), three.memory_contract.num_pages);
        var many = try open.plan(32768, 32, plenty, null, null);
        defer many.deinit();
        const room = many.memory.loadBytes() + three.memory_contract.totalExtraBlockBytes();
        var fitted = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .auto, null, 32768, many.resolved_chunk, .bf16, true, 32, room, 0, null, null, true, null, null);
        defer fitted.deinit();
        try testing.expectEqual(@as(u32, 3), fitted.memory_contract.num_pages);
    }

    // Who asks for more requests never gets fewer. Short prompt steps, so that each request makes the step larger.
    {
        const Asked = struct {
            fn plan(o: Open, context: u32, requests: u32, budget: u64, drafter: ?[]const u8) !exec_mod.MetalExecutor.OpenPlan {
                return exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, o.dir, o.cfg, .hint8, .resident, null, context, 8, .bf16, true, requests, budget, 0, null, null, true, drafter, null);
            }
        };
        const plenty: u64 = 96 << 30;
        const asked = [_]u32{ 1, 2, 3, 5, 8, 15, 16, 17, 20, 24, 32, 40, 64, 500 };
        for ([_]?[]const u8{ null, df2_dir }) |drafter| {
            var sixteen = try Asked.plan(open, 32768, 16, plenty, drafter);
            defer sixteen.deinit();
            try testing.expectEqual(@as(u32, 16), sixteen.memory_contract.num_pages);
            // Exactly the memory of 16 requests. The automatic context leaves the reserve free.
            const room = sixteen.memory.loadBytes() + sixteen.memory_contract.totalExtraBlockBytes();
            for ([_]u32{ 32768, 0 }, [_]u64{ room, room + qwen4.route.PREFILL_CHUNK_RESERVE_BYTES }) |context, budget| {
                for (asked) |requests| {
                    var p = try Asked.plan(open, context, requests, budget, drafter);
                    defer p.deinit();
                    errdefer std.debug.print("context {d}, {d} requests, drafter {}\n", .{ context, requests, drafter != null });
                    try testing.expectEqual(@as(u32, 32768), p.context_window);
                    try testing.expectEqual(@as(u32, @min(requests, 16)), p.memory_contract.num_pages);
                    try testing.expectEqual(drafter != null, p.df2_plan != null);
                    // The same plan as for 16, also its step memory.
                    if (requests >= 16) try testing.expectEqual(sixteen.memory.loadBytes(), p.memory.loadBytes());
                }
            }
        }

        // Also when many requests may draft, and their drafts take the place of requests.
        const option = "MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS";
        _ = c_env.setenv(option, "1", 1);
        defer _ = c_env.unsetenv(option);
        for ([_]u32{ 2, 4, 9 }) |fit| {
            _ = c_env.setenv(option, "1", 1);
            var without = try Asked.plan(open, 4096, fit, plenty, df2_dir);
            defer without.deinit();
            const room = without.memory.loadBytes() + without.memory_contract.totalExtraBlockBytes();
            _ = c_env.setenv(option, "16", 1);
            var before: u32 = 0;
            for (asked) |requests| {
                var p = try Asked.plan(open, 4096, requests, room, df2_dir);
                defer p.deinit();
                errdefer std.debug.print("room for {d}, {d} requests after {d} places\n", .{ fit, requests, before });
                const places = p.memory_contract.num_pages;
                try testing.expect(places >= before and places <= @min(requests, fit));
                if (requests >= 2) try testing.expect(places >= 2);
                try testing.expect(p.memory.loadBytes() + p.memory_contract.totalExtraBlockBytes() <= room);
                before = places;
            }
        }
    }

    // No smaller context to name.
    var no_hint = try open.plan(4096, 1, try open.least(4096, 1, df2_dir) - 1, df2_dir, null);
    defer no_hint.deinit();
    try testing.expectEqualStrings("no memory for it", no_hint.df2_unsupported_reason.?);
}

test "config refusal (#411): the list of tensors in config.json and the config of the draft model" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const Host = struct {
        fn log(_: *anyopaque, _: *const vt_mod.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&dummy), .log = Host.log, .wake = Host.wake };
    const vt = vt_mod.loadVtableV3();

    var root = testing.tmpDir(.{});
    defer root.cleanup();
    var dirs: [3]std.Io.Dir = undefined;
    for ([_][]const u8{ "hint8", "oq4e", "draft" }, &dirs) |name, *d| {
        try root.dir.createDirPath(io, name);
        d.* = try root.dir.openDir(io, name, .{});
    }
    defer for (&dirs) |*d| d.close(io);
    const hint8_json = try writeVerifyReadyHint4lHeaderDir(a, dirs[0], io);
    const oq4e_json = try writeOq4eHeaderDir(a, dirs[1], io, .{});
    const draft_dir = try dirs[2].realPathFileAlloc(io, ".", a);

    const U32 = "it must be a whole number from 0 to 4294967295";
    const F32 = "it must be a number in the range of a 32-bit float";
    const tensor = "\"model.layers.0.mlp.gate\":";
    const from = "\"group_size\":64,\"bits\":4,";
    // The engine reads the output of the layer after the one that the draft model names, so layer 3 of 4 is too late.
    const Row = struct { draft: bool = false, json: []const u8, why: []const u8 };
    const rows = [_]Row{
        // One entry in the list of tensors.
        .{ .json = tensor ++ "{\"bits\":\"8\"},", .why = "quantization.model.layers.0.mlp.gate.bits is \"8\", " ++ U32 },
        .{ .json = tensor ++ "{\"group_size\":-1},", .why = "quantization.model.layers.0.mlp.gate.group_size is -1, " ++ U32 },
        .{ .json = tensor ++ "{\"mode\":\"mxfp4\"},", .why = "quantization.model.layers.0.mlp.gate.mode is \"mxfp4\", it must be \"affine\"" },
        // The draft model.
        .{ .draft = true, .json = "{bad", .why = "the file is not valid JSON (SyntaxError), it must be one JSON object, without a key that is there twice" },
        .{ .draft = true, .json = "[]", .why = "the file is a list of 0 entries, it must be one JSON object" },
        .{ .draft = true, .json = "{\"dflash_config\":null}", .why = "dflash_config is null, it must be an object" },
        .{ .draft = true, .json = "{\"hidden_size\":\"2048\"}", .why = "hidden_size is \"2048\", " ++ U32 },
        .{ .draft = true, .json = "{\"block_size\":-1}", .why = "block_size is -1, " ++ U32 },
        .{ .draft = true, .json = "{\"dflash_config\":{\"block_size\":\"8\"}}", .why = "dflash_config.block_size is \"8\", " ++ U32 },
        .{ .draft = true, .json = "{\"rope_parameters\":{\"rope_theta\":\"1e7\"}}", .why = "rope_parameters.rope_theta is \"1e7\", " ++ F32 },
        .{ .draft = true, .json = "{\"output_multiplier\":1e300}", .why = "output_multiplier is 1e300, " ++ F32 },
        .{ .draft = true, .json = "{\"is_causal\":0}", .why = "is_causal is 0, it must be true or false" },
        .{ .draft = true, .json = "{\"target_layer_ids\":5}", .why = std.fmt.comptimePrint("target_layer_ids is 5, it must be a list of 1 to {d} layers", .{qwen4.drafter_dflash2.MAX_TARGET_LAYERS}) },
        .{ .draft = true, .json = "{\"dflash_config\":{\"target_layer_ids\":[1,\"2\"]}}", .why = "dflash_config.target_layer_ids[1] is \"2\", it must be the number of a layer, from 0" },
        .{ .draft = true, .json = "{\"block_size\":1}", .why = "block_size is 1, it must be from 2 to 1024" },
        .{ .draft = true, .json = "{\"sliding_window\":4294967295}", .why = "sliding_window is 4294967295, it must be from 1 to 1048576" },
        .{ .draft = true, .json = "{\"rms_norm_eps\":0}", .why = "rms_norm_eps is 0, it must be above 0" },
        .{ .draft = true, .json = "{\"rope_parameters\":{\"rope_theta\":-1}}", .why = "rope_parameters.rope_theta is -1, it must be above 0" },
        .{ .draft = true, .json = "{\"dflash_config\":{\"final_logit_softcapping\":-1}}", .why = "dflash_config.final_logit_softcapping is -1, it must be 0 or more" },
        .{ .draft = true, .json = "{\"dflash_config\":{\"target_layer_ids\":[1,50]}}", .why = "dflash_config.target_layer_ids[1] is 50, it must be from 0 to 2 for a model of 4 layers" },
        .{ .draft = true, .json = "{\"no_rope_layers\":1}", .why = "no_rope_layers is 1, it must be a list of layers" },
        .{ .draft = true, .json = "{\"dflash_config\":{\"no_rope_layers\":[-1]}}", .why = "dflash_config.no_rope_layers[0] is -1, it must be the number of a layer, from 0" },
    };
    var wrong: u32 = 0;
    for (rows) |row| {
        var json = hint8_json;
        if (row.draft) {
            try dirs[2].writeFile(io, .{ .sub_path = "config.json", .data = row.json });
        } else {
            const at = std.mem.indexOf(u8, oq4e_json, from) orelse return error.TestUnexpectedResult;
            json = try std.mem.concat(a, u8, &.{ oq4e_json[0 .. at + from.len], row.json, oq4e_json[at + from.len ..] });
            try dirs[1].writeFile(io, .{ .sub_path = "config.json", .data = json });
        }
        const model_dir = try dirs[if (row.draft) 0 else 1].realPathFileAlloc(io, ".", a);
        const draft: ?[]const u8 = if (row.draft) draft_dir else null;
        const want = if (row.draft)
            try std.fmt.allocPrint(a, "qwen4 draft_model '{s}': config.json: {s}", .{ draft_dir, row.why })
        else
            try std.fmt.allocPrint(a, "config.json: {s}", .{row.why});
        const args: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(model_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = if (row.draft) vt_mod.Str.of(try std.fmt.allocPrint(a, "{{\"draft_model\":\"{s}\"}}", .{draft_dir})) else .{},
            .host = &host,
        };
        var bytes: u64 = 0;
        const loaded = vt.load_bytes.?(&args, &bytes);
        // `open` goes through `planOpen`; its log lines would fail this test.
        var r: mw.Refusal = .{};
        const cfg = try qwen4.config.parseConfigJson(a, json);
        try testing.expectError(error.ConfigRefused, exec_mod.MetalExecutor.planOpen(testing.allocator, model_dir, cfg, if (row.draft) .hint8 else .oq4e, 8192, 512, 1, 0, null, null, true, draft, &r));
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, loaded.code);
        for ([_][]const u8{ loaded.whySlice(), r.slice() }) |got| {
            if (std.mem.eql(u8, got, want)) continue;
            std.debug.print("{s}\nwant: {s}\ngot:  {s}\n", .{ row.json, want, got });
            wrong += 1;
        }
    }
    try testing.expectEqual(@as(u32, 0), wrong);
}

test "planOpen: a pack with an MTP head that cannot check drafts opens without drafts, unless the user asks for them" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const DEPTH = "MLX_SERVE_QWEN4_MTP_DEPTH";
    defer _ = c_env.unsetenv(DEPTH);

    for ([_]bool{ true, false }) |bf16| {
        errdefer std.debug.print("bf16 {}\n", .{bf16});
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg = try qwen4.config.parseConfigJson(a, try writeOq4eHeaderDir(a, tmp.dir, io, .{ .bf16 = bf16 }));
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        const plan = struct {
            fn of(d: []const u8, c: qwen4.config.Config, r: *mw.Refusal) !exec_mod.MetalExecutor.OpenPlan {
                return exec_mod.MetalExecutor.planOpen(testing.allocator, d, c, .oq4e, 8192, 512, 1, 0, null, null, true, null, r);
            }
        }.of;
        var r: mw.Refusal = .{};

        _ = c_env.unsetenv(DEPTH);
        var default = try plan(dir, cfg, &r);
        defer default.deinit();
        try testing.expectEqual(!bf16, default.verify_ready);
        try testing.expectEqual(bf16, default.mtp_unsupported_reason != null);
        try testing.expectEqual(@as(u32, if (bf16) 0 else exec_mod.MetalExecutor.OQ4E_MAX_DRAFTS), default.mtp_depth);

        _ = c_env.setenv(DEPTH, "0", 1);
        var off = try plan(dir, cfg, &r);
        defer off.deinit();
        try testing.expect(off.mtp_unsupported_reason == null);
        // Without drafts, there is no memory for them.
        if (bf16) try testing.expectEqual(off.memory.loadBytes(), default.memory.loadBytes());

        // The refusal gives the value that the user set, not the limit of 7.
        inline for (.{ .{ "2", 2 }, .{ "9", 7 } }) |c| {
            const value, const depth = c;
            _ = c_env.setenv(DEPTH, value, 1);
            if (plan(dir, cfg, &r)) |opened| {
                var asked = opened;
                defer asked.deinit();
                try testing.expect(!bf16);
                try testing.expectEqual(@as(u32, depth), asked.mtp_depth);
            } else |err| {
                try testing.expect(bf16);
                try testing.expectEqual(error.VerifyUnsupported, err);
                try testing.expect(std.mem.startsWith(u8, r.slice(), DEPTH ++ "=" ++ value ++ " asks for drafts, but this model cannot check them ("));
            }
        }
    }
}

test "planOpen: context=0 auto-sizes up to 256K keeping ple_mode/chunk, max_concurrent does not lower it, and keeps explicit 1M" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base_json = try writeVerifyReadyHint4lHeaderDirOpts(a, tmp.dir, io, true, 8);
    // Raise max_position_embeddings to 1,048,576 so we can verify both the 256K auto cap and explicit 1M.
    const cfg_1m_json = try std.mem.replaceOwned(u8, a, base_json, "\"max_position_embeddings\":32768,", "\"max_position_embeddings\":1048576,");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_1m_json });
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg = try qwen4.config.parseConfigJson(a, cfg_1m_json);

    // 1. No known limit (`budget=0, device_limit=0`): auto context stays at 32K baseline.
    {
        var p = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .auto, null, 0, null, .bf16, true, 1, 0, 0, null, null, true, null, null);
        defer p.deinit();
        try testing.expectEqual(@as(u32, 32768), p.context_window);
        try testing.expect(p.context_choice.auto);
        try testing.expect(p.context_choice.why == .no_limit);
    }

    // 2. Generous limit (112 GiB): auto context grows to 256K cap (NOT 1M) while keeping resident PLE & largest chunk.
    {
        const limit_112: u64 = @as(u64, 112) << 30;
        var p32 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .auto, null, 32768, null, .bf16, true, 1, 0, limit_112, null, null, true, null, null);
        defer p32.deinit();
        var p_auto = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .auto, null, 0, null, .bf16, true, 1, 0, limit_112, null, null, true, null, null);
        defer p_auto.deinit();
        try testing.expectEqual(qwen4.memory_plan.AUTO_MAX_CONTEXT, p_auto.context_window);
        try testing.expect(p_auto.context_choice.auto);
        try testing.expect(p_auto.context_choice.why == .auto_cap);
        try testing.expectEqual(p32.resolved_ple_mode, p_auto.resolved_ple_mode);
        try testing.expectEqual(p32.resolved_chunk, p_auto.resolved_chunk);
        try testing.expect(p_auto.verify_ready);
    }

    // 3. Explicit 1M still opens at 1,048,576 (`auto == false`).
    {
        const limit_112: u64 = @as(u64, 112) << 30;
        var p_1m = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .auto, null, 1_048_576, null, .bf16, true, 1, 0, limit_112, null, null, true, null, null);
        defer p_1m.deinit();
        try testing.expectEqual(@as(u32, 1_048_576), p_1m.context_window);
        try testing.expect(!p_1m.context_choice.auto);
        try testing.expect(p_1m.context_choice.why == .explicit);
    }

    // 4. Tight limit between 64K and 128K: stops at 64K without evicting resident PLE or shrinking chunk.
    {
        var p64 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .auto, null, 65536, null, .bf16, true, 1, 0, @as(u64, 112) << 30, null, null, true, null, null);
        defer p64.deinit();
        var p128 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .auto, null, 131072, null, .bf16, true, 1, 0, @as(u64, 112) << 30, null, null, true, null, null);
        defer p128.deinit();
        try testing.expect(p128.memory.loadBytes() > p64.memory.loadBytes());
        // Place limit so 64K + 1 GiB reserve fits, while 128K + 1 GiB reserve does NOT fit.
        const mid_limit = p64.memory.loadBytes() + qwen4.route.PREFILL_CHUNK_RESERVE_BYTES + 1;
        try testing.expect(mid_limit < p128.memory.loadBytes() + qwen4.route.PREFILL_CHUNK_RESERVE_BYTES);
        var p_mid = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .auto, null, 0, null, .bf16, true, 1, 0, mid_limit, null, null, true, null, null);
        defer p_mid.deinit();
        try testing.expectEqual(@as(u32, 65536), p_mid.context_window);
        try testing.expectEqual(p64.resolved_ple_mode, p_mid.resolved_ple_mode);
        try testing.expectEqual(p64.resolved_chunk, p_mid.resolved_chunk);
        try testing.expect(p_mid.context_choice.why == .memory_fit);
    }

    // 5. Multiple slots (`max_concurrent = 4`) with `context = 0`:
    //    the context is the one that a single request gets, and the memory that is left decides the number of requests.
    {
        // Pin chunk=512 (the smallest chunk) so the floor ceiling cannot free extra slots by shrinking chunk.
        var p32_min = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, null, 32768, 512, .bf16, true, 4, 0, @as(u64, 112) << 30, null, null, true, null, null);
        defer p32_min.deinit();
        try testing.expectEqual(@as(u32, 4), p32_min.memory_contract.num_pages);
        // Room for one request at 32K and no more: one request, and no refusal.
        const floor_limit = p32_min.memory.loadBytes() + (1 << 20);
        for ([_]u64{ 0, floor_limit }) |budget| {
            var p_floor = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .resident, null, 0, 512, .bf16, true, 4, budget, floor_limit, null, null, true, null, null);
            defer p_floor.deinit();
            try testing.expectEqual(@as(u32, 32768), p_floor.context_window);
            try testing.expectEqual(@as(u32, 1), p_floor.memory_contract.num_pages);
            try testing.expect(p_floor.context_choice.why == .memory_fit);
        }

        // Room for 4 requests at 64K, but for one at 128K: the longer context wins.
        var p64_4 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .auto, null, 65536, null, .bf16, true, 4, 0, @as(u64, 112) << 30, null, null, true, null, null);
        defer p64_4.deinit();
        var p128_4 = try exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, model_dir, cfg, .hint8, .auto, null, 131072, null, .bf16, true, 4, 0, @as(u64, 112) << 30, null, null, true, null, null);
        defer p128_4.deinit();
        const total_64_4 = p64_4.memory.loadBytes() + p64_4.memory_contract.totalExtraBlockBytes();
        const total_128_4 = p128_4.memory.loadBytes() + p128_4.memory_contract.totalExtraBlockBytes();
        try testing.expect(total_128_4 > total_64_4);
        const conc_limit = total_64_4 + qwen4.route.PREFILL_CHUNK_RESERVE_BYTES + (64 << 20);
        try testing.expect(conc_limit < total_128_4 + qwen4.route.PREFILL_CHUNK_RESERVE_BYTES);
        const Auto = struct {
            dir: []const u8,
            cfg: qwen4.config.Config,

            fn plan(self: @This(), requests: u32, limit: u64) !exec_mod.MetalExecutor.OpenPlan {
                return exec_mod.MetalExecutor.planOpenWithOptions(testing.allocator, self.dir, self.cfg, .hint8, .auto, null, 0, null, .bf16, true, requests, 0, limit, null, null, true, null, null);
            }
        };
        const auto: Auto = .{ .dir = model_dir, .cfg = cfg };
        for ([_]u64{ conc_limit, @as(u64, 512) << 30 }) |limit| {
            var one = try auto.plan(1, limit);
            defer one.deinit();
            for ([_]u32{ 4, 32 }) |requests| {
                var several = try auto.plan(requests, limit);
                defer several.deinit();
                try testing.expectEqual(one.context_window, several.context_window);
                try testing.expectEqual(one.resolved_ple_mode, several.resolved_ple_mode);
                try testing.expectEqual(one.resolved_chunk, several.resolved_chunk);
                try testing.expectEqual(std.meta.activeTag(one.context_choice.why), std.meta.activeTag(several.context_choice.why));
                const places = several.memory_contract.num_pages;
                try testing.expect(places >= 1 and places <= requests);
                const total = several.memory.loadBytes() + several.memory_contract.totalExtraBlockBytes();
                const usable = limit - qwen4.route.PREFILL_CHUNK_RESERVE_BYTES;
                try testing.expect(total <= usable);
                // One place more does not fit.
                if (places < requests) try testing.expect(total + several.memory_contract.bytes_per_page > usable);
                if (limit > conc_limit) try testing.expectEqual(requests, places);
            }
        }
        var p_conc = try auto.plan(4, conc_limit);
        defer p_conc.deinit();
        try testing.expect(p_conc.context_window > 65536);
    }
}

test "README pins match load_policy companion repo revisions" {
    const readme = @embedFile("README.md");
    try testing.expect(std.mem.indexOf(u8, readme, qwen4.load_policy.PINNED_NGRAM_HINT4_REPO) != null);
    try testing.expect(std.mem.indexOf(u8, readme, qwen4.load_policy.PINNED_NGRAM_HINT4_REV) != null);
    try testing.expect(std.mem.indexOf(u8, readme, qwen4.load_policy.PINNED_DFLASH2_REPO) != null);
    try testing.expect(std.mem.indexOf(u8, readme, qwen4.load_policy.PINNED_DFLASH2_REV) != null);
}

test "planOpen (#492 N6): small-chunk fused group round plans full verify exactBytes behind Wave 1-3 scratch" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();

    var model_tmp = testing.tmpDir(.{});
    defer model_tmp.cleanup();
    const cfg = try qwen4.config.parseConfigJson(a, try writeVerifyReadyHint4lHeaderDir(a, model_tmp.dir, io));
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);

    var draft_tmp = testing.tmpDir(.{});
    defer draft_tmp.cleanup();
    try writeDFlash2HeaderDir(a, draft_tmp.dir, io, 2048, 2, null);
    const draft_dir = try draft_tmp.dir.realPathFileAlloc(io, ".", a);

    // 1. Group drafts OFF (`draft_requests = 0`, `max_concurrent = 16`): `fused_group_rows == 0`,
    //    so `verify_kept` uses `persistentBytes` only (identical to 306e9f31, zero extra scratch).
    const budget: u64 = 64 * 1024 * 1024 * 1024;
    {
        _ = c_env.setenv("MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS", "0", 1);
        defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS");
        var off_plan = try exec_mod.MetalExecutor.planOpenWithDrafterWindow(
            testing.allocator,
            model_dir,
            cfg,
            .hint8,
            .resident,
            null,
            64,
            null,
            .bf16,
            true,
            16,
            budget,
            budget,
            null,
            null,
            true,
            draft_dir,
            8,
            null,
        );
        defer off_plan.deinit();
        const off_sp = off_plan.scratch_peak;
        try testing.expectEqual(@as(u32, 0), off_sp.extras.fused_group_rows);
        var expected_kept: u64 = 0;
        const align_b = @import("quicksilver").arena.ARENA_ALIGN;
        for (2..off_sp.base.max_decode_batch + 1) |b| {
            var spec = off_sp.base;
            spec.regime = .decode_batch;
            spec.tokens_in_step = @intCast(b);
            const p = qwen4.routes.forward_dataflow.buildScratchBufferPlan(spec).plan.persistentBytes();
            expected_kept = @max(expected_kept, off_sp.extras.before_verify + std.mem.alignForward(u64, p, align_b));
        }
        for (1..exec_mod.MAX_STEP_TOKENS + 1) |rows| {
            if (rows > qwen4.spec_decode.MAX_VERIFY_TOKENS) continue;
            var spec = off_sp.base;
            spec.regime = .tree_verify;
            spec.tokens_in_step = @intCast(rows);
            const p = qwen4.routes.forward_dataflow.buildScratchBufferPlan(spec).plan.persistentBytes();
            expected_kept = @max(expected_kept, off_sp.extras.before_verify + std.mem.alignForward(u64, p, align_b));
        }
        try testing.expectEqual(expected_kept, off_sp.verify_kept);
    }

    // 2. Group drafts ON (`draft_requests = 4`, small-chunk `ctx=64, window=8`):
    //    `fused_group_rows == 16`, and `before_verify + exactBytes(b) + after_verify <= needBytes()`
    //    holds for every fused group row count `b in 2..fused_group_rows`.
    _ = c_env.setenv("MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS", "4", 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS");
    var plan = try exec_mod.MetalExecutor.planOpenWithDrafterWindow(
        testing.allocator,
        model_dir,
        cfg,
        .hint8,
        .resident,
        null,
        64,
        null,
        .bf16,
        true,
        4,
        budget,
        budget,
        null,
        null,
        true,
        draft_dir,
        8,
        null,
    );
    defer plan.deinit();

    const sp = plan.scratch_peak;
    try testing.expect(sp.extras.after_verify > 0);
    try testing.expectEqual(@as(u32, 16), sp.extras.fused_group_rows);
    for (2..sp.extras.fused_group_rows + 1) |b| {
        var spec = sp.base;
        spec.regime = .decode_batch;
        spec.tokens_in_step = @intCast(b);
        const exact = qwen4.routes.forward_dataflow.buildScratchBufferPlan(spec).plan.exactBytes();
        const aligned_end = sp.extras.before_verify + std.mem.alignForward(u64, exact, @import("quicksilver").arena.ARENA_ALIGN);
        try testing.expect(aligned_end + sp.extras.after_verify <= sp.needBytes());
        try testing.expect(aligned_end + sp.extras.after_verify <= sp.arenaBytes());
    }
}

test "vtable.open (quicksilver#2455 PR C): Option B warning, auto off-route log, pinned refusal, and draft_options" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const h8_cfg_json =
        \\{"model_type":"qwen4_moe","hint4l_quant":{"expert_format":"hint8","trunk_format":"hint8","block_size":256,"hadamard":256},"text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":4,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"hc_count":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}}
    ;
    const oq_cfg_json =
        \\{"model_type":"qwen4_moe","quantization":{"bits":4,"group_size":64},"text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":4,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"hc_count":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}}
    ;
    try tmp.dir.createDirPath(io, "h8");
    try tmp.dir.createDirPath(io, "oq");
    try tmp.dir.writeFile(io, .{ .sub_path = "h8/config.json", .data = h8_cfg_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "oq/config.json", .data = oq_cfg_json });
    const h8_dir = try tmp.dir.realPathFileAlloc(io, "h8", a);
    const oq_dir = try tmp.dir.realPathFileAlloc(io, "oq", a);

    const LogCap = struct {
        buf: [16384]u8 = undefined,
        len: usize = 0,
        fn reset(self: *@This()) void {
            self.len = 0;
        }
        fn text(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }
        fn log(ctx: *anyopaque, msg: *const vt_mod.LogMsg) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const s = msg.textSlice();
            if (self.len + s.len + 1 > self.buf.len) return;
            @memcpy(self.buf[self.len..][0..s.len], s);
            self.len += s.len;
            self.buf[self.len] = '\n';
            self.len += 1;
        }
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var cap: LogCap = .{};
    const host: vt_mod.Host = .{ .ctx = @ptrCast(&cap), .log = LogCap.log, .wake = LogCap.wake };
    const vt = vt_mod.loadVtableV3();

    // 1. Direct C ABI `{}` on hint8 starts cleanly with Option B warning naming missing kernel choices
    //    and advising `extend metal/apple10.yaml in a new file, do not copy it`.
    {
        cap.reset();
        const req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(h8_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(h8_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{}"),
            .host = &host,
        };
        var info: vt_mod.QsModelInfo = .{};
        var ov: vt_mod.Verdict = .{};
        const h = vt.open.?(&req, &info, &ov) orelse return error.TestUnexpectedResult;
        defer vt.close.?(h);
        try testing.expect(std.mem.indexOf(u8, cap.text(), "WARNING: missing kernel choice(s) for route hint8") != null);
        try testing.expect(std.mem.indexOf(u8, cap.text(), "engine_options.prefill_router") != null);
        try testing.expect(std.mem.indexOf(u8, cap.text(), "extend metal/apple10 in a new file, do not copy it") != null);
    }

    // 2. Shared-base (`route: "auto"`) with all oQ4e kernel choices + a hint8-only option on oQ4e:
    //    opens cleanly with ZERO Option B missing-key warning and logs `not used on oq4e:` once.
    {
        cap.reset();
        const req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(oq_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(oq_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"auto\",\"prefill_chunk\":4096,\"prefill_precision\":\"auto\",\"kv_cache\":\"auto\",\"decode_precision\":\"auto\",\"group_experts\":\"regdirect\"}"),
            .host = &host,
        };
        var info: vt_mod.QsModelInfo = .{};
        var ov: vt_mod.Verdict = .{};
        const h = vt.open.?(&req, &info, &ov) orelse return error.TestUnexpectedResult;
        defer vt.close.?(h);
        try testing.expect(std.mem.indexOf(u8, cap.text(), "WARNING: missing kernel choice(s)") == null);
        try testing.expect(std.mem.indexOf(u8, cap.text(), "qwen4: not used on oq4e: engine_options.group_experts") != null);
    }

    // 3. Pinned `route: "oq4e"` with off-route `group_experts` refuses fail-closed naming exact key.
    {
        cap.reset();
        const req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(oq_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(oq_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"oq4e\",\"group_experts\":\"regdirect\"}"),
            .host = &host,
        };
        var info: vt_mod.QsModelInfo = .{};
        var ov: vt_mod.Verdict = .{};
        try testing.expect(vt.open.?(&req, &info, &ov) == null);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, ov.code);
        try testing.expect(std.mem.indexOf(u8, ov.whySlice(), "engine_options.group_experts") != null);
        try testing.expect(std.mem.indexOf(u8, ov.whySlice(), "oq4e") != null);
    }

    // 4. Draft options: invalid `dflash2_bits=8` refuses fail-closed; active env override logs
    //    `draft_env=` in both host log and startup line; `drafter_window` without drafter logs inactive (hunt-0101be F1).
    {
        const bad_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(h8_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(h8_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"dflash2_bits\":8}"),
            .host = &host,
        };
        var bad_info: vt_mod.QsModelInfo = .{};
        var bad_ov: vt_mod.Verdict = .{};
        try testing.expect(vt.open.?(&bad_req, &bad_info, &bad_ov) == null);
        try testing.expectEqual(vt_mod.Verdict.Code.unsupported, bad_ov.code);
        try testing.expect(std.mem.indexOf(u8, bad_ov.whySlice(), "dflash2_bits") != null);

        _ = c_env.setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "2", 1);
        defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
        cap.reset();
        const env_req: vt_mod.Open = .{
            .model_dir = vt_mod.Str.of(h8_dir),
            .model_type = vt_mod.Str.of("qwen4_moe"),
            .config_json = vt_mod.Str.of(h8_cfg_json),
            .context = 8192,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt_mod.Str.of("{\"route\":\"hint8\",\"drafter_window\":512}"),
            .host = &host,
        };
        var env_info: vt_mod.QsModelInfo = .{};
        var env_ov: vt_mod.Verdict = .{};
        const h = vt.open.?(&env_req, &env_info, &env_ov) orelse return error.TestUnexpectedResult;
        defer vt.close.?(h);
        try testing.expect(std.mem.indexOf(u8, env_info.startupSlice(), "draft_env=MLX_SERVE_QWEN4_MTP_DEPTH=2") != null);
        try testing.expect(std.mem.indexOf(u8, cap.text(), "draft_env=MLX_SERVE_QWEN4_MTP_DEPTH=2") != null);
        try testing.expect(std.mem.indexOf(u8, cap.text(), "drafter_window") != null);
    }

    // 5. Relative `MLX_SERVE_QWEN4_NGRAM_TABLE` resolves relative to CWD (preserving #256 and
    //    existing env behavior), whereas relative `engine_options.ngram_table` resolves against `model_dir`.
    {
        const cwd_table_rel = ".zig-cache/test-qwen4-ngram-cwd-rel";
        defer std.Io.Dir.cwd().deleteTree(io, cwd_table_rel) catch {};
        try std.Io.Dir.cwd().createDirPath(io, cwd_table_rel);
        const empty_st = [_]u8{ 2, 0, 0, 0, 0, 0, 0, 0, '{', '}' };
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = ".zig-cache/test-qwen4-ngram-cwd-rel/model.safetensors", .data = &empty_st });

        try tmp.dir.createDirPath(io, "oq_ple");
        var oq_ple_h = try tmp.dir.openDir(io, "oq_ple", .{});
        defer oq_ple_h.close(io);
        const ple_base_json = try writeOq4eHeaderDir(a, oq_ple_h, io, .{ .omit_ple_table = true });
        const oq_ple_dir = try oq_ple_h.realPathFileAlloc(io, ".", a);
        const ple_cfg = try qwen4.config.parseConfigJson(a, ple_base_json);

        // Recipe `engine_options.ngram_table`: relative path resolves against `model_dir` (not CWD),
        // so `.zig-cache/test-qwen4-ngram-cwd-rel` does not exist under `oq_ple_dir` and refuses naming
        // `engine_options.ngram_table` and `<model_dir>/.zig-cache/...`.
        var recipe_ref: qwen4.model_weights.Refusal = .{};
        try testing.expectError(
            error.PleTableUnreadable,
            exec_mod.MetalExecutor.planOpenWithEngineOptions(
                a,
                oq_ple_dir,
                ple_cfg,
                .oq4e,
                .auto,
                null,
                8192,
                null,
                .bf16,
                true,
                1,
                0,
                0,
                null,
                null,
                true,
                null,
                null,
                .{},
                .{ .ngram_table = cwd_table_rel },
                &recipe_ref,
            ),
        );
        try testing.expect(std.mem.indexOf(u8, recipe_ref.slice(), "engine_options.ngram_table") != null);
        try testing.expect(std.mem.indexOf(u8, recipe_ref.slice(), oq_ple_dir) != null);

        // Env `MLX_SERVE_QWEN4_NGRAM_TABLE`: relative path resolves against CWD, so it opens
        // `cwd_table_rel` cleanly and reaches `MissingPleTable` (no PLE tensor in the empty stub),
        // never `PleTableUnreadable`.
        _ = c_env.setenv("MLX_SERVE_QWEN4_NGRAM_TABLE", cwd_table_rel, 1);
        defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_NGRAM_TABLE");
        var env_ref: qwen4.model_weights.Refusal = .{};
        try testing.expectError(
            error.MissingPleTable,
            exec_mod.MetalExecutor.planOpenWithEngineOptions(
                a,
                oq_ple_dir,
                ple_cfg,
                .oq4e,
                .auto,
                null,
                8192,
                null,
                .bf16,
                true,
                1,
                0,
                0,
                null,
                null,
                true,
                null,
                null,
                .{},
                .{},
                &env_ref,
            ),
        );
        try testing.expect(std.mem.indexOf(u8, env_ref.slice(), "MLX_SERVE_QWEN4_NGRAM_TABLE") != null);
        try testing.expect(std.mem.indexOf(u8, env_ref.slice(), cwd_table_rel) != null);
    }
}

test "off-route contract (quicksilver#2455): every pinned route accepts all options it reads and refuses only options it never reads" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const h8_cfg_json =
        \\{"model_type":"qwen4_moe","hint4l_quant":{"expert_format":"hint8","trunk_format":"hint8","block_size":256,"hadamard":256},"text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":4,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"hc_count":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}}
    ;
    const oq_cfg_json =
        \\{"model_type":"qwen4_moe","quantization":{"bits":4,"group_size":64},"text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":4,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"hc_count":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}}
    ;
    const gguf_cfg_json =
        \\{"model_type":"qwen4_moe","rdna_gguf":true,"text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":4,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"hc_count":4,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}}
    ;
    try tmp.dir.createDirPath(io, "h8");
    try tmp.dir.createDirPath(io, "oq");
    try tmp.dir.createDirPath(io, "gguf");
    try tmp.dir.writeFile(io, .{ .sub_path = "h8/config.json", .data = h8_cfg_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "oq/config.json", .data = oq_cfg_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "gguf/config.json", .data = gguf_cfg_json });
    const h8_dir = try tmp.dir.realPathFileAlloc(io, "h8", a);
    const oq_dir = try tmp.dir.realPathFileAlloc(io, "oq", a);
    const gguf_dir = try tmp.dir.realPathFileAlloc(io, "gguf", a);

    const RouteCase = struct {
        dir: []const u8,
        backend: qwen4.route.BackendKind,
        expected_active: qwen4.route.ActiveRoute,
        pin_route: []const u8,
        accepted_fragments: []const []const u8,
        refused_fragments: []const []const u8,
    };

    const cases = [_]RouteCase{
        .{
            .dir = h8_dir,
            .backend = .metal,
            .expected_active = .hint8,
            .pin_route = "hint8",
            .accepted_fragments = &.{
                "\"prefill_chunk\":512",
                "\"prefill_router\":\"bf16\"",
                "\"prefill_router\":\"int8\"",
                "\"prefill_interleave\":\"burst\"",
                "\"prefill_interleave\":\"balanced\"",
                "\"ple_mode\":\"auto\"",
                "\"ple_mode\":\"resident\"",
                "\"ple_mode\":\"cached\"",
                "\"ple_cache_mb\":128",
                "\"draft_model\":\"\"",
                "\"draft_model\":\"../df2\"",
                "\"drafter_window\":0",
                "\"drafter_window\":512",
                "\"prompt_reuse\":true",
                "\"prompt_reuse\":false",
                "\"prefill_precision\":\"auto\"",
                "\"prefill_precision\":\"int8\"",
                "\"kv_cache\":\"auto\"",
                "\"kv_cache\":\"bf16\"",
                "\"decode_precision\":\"auto\"",
                "\"decode_precision\":\"int8\"",
                "\"prompt_logits_dump\":\"/tmp/kld.bin\"",
                "\"prompt_logits_group\":0",
                "\"prompt_logits_group\":4",
                "\"copy_trace\":false",
                "\"copy_trace\":true",
                "\"group_rows\":32",
                "\"group_draft_rows\":16",
                "\"group_draft_requests\":2",
                "\"group_dense\":\"pieces\"",
                "\"group_dense\":\"bf16\"",
                "\"group_dense\":\"int8\"",
                "\"group_hc\":true",
                "\"group_hc\":false",
                "\"group_experts\":\"unified\"",
                "\"group_experts\":\"regdirect\"",
                "\"group_q2_head\":false",
                "\"group_q2_head\":true",
                "\"group_gdn_quant\":false",
                "\"group_gdn_quant\":true",
                "\"group_hc_min_rows\":20",
                "\"group_regdirect_min_m\":32",
                "\"group_q2_head_min_m\":24",
                "\"hint8_unified_max_m\":2",
                "\"hint8_fused_router_rows\":\"1,2\"",
                "\"packed_fused_router_rows\":\"1,2,4\"",
                "\"ngram_table\":\"\"",
                "\"mtp_quant\":\"q4\"",
                "\"mtp_quant\":\"bf16\"",
                "\"mtp_depth\":-1",
                "\"mtp_depth\":0",
                "\"dflash2_bits\":4",
                "\"dflash2_bits\":16",
                "\"dflash2_max_draft\":0",
                "\"dflash2_max_draft\":4",
            },
            .refused_fragments = &.{},
        },
        .{
            .dir = oq_dir,
            .backend = .metal,
            .expected_active = .oq4e,
            .pin_route = "oq4e",
            .accepted_fragments = &.{
                "\"prefill_chunk\":512",
                "\"prefill_interleave\":\"burst\"",
                "\"prefill_interleave\":\"balanced\"",
                "\"ple_mode\":\"auto\"",
                "\"ple_mode\":\"resident\"",
                "\"ple_mode\":\"cached\"",
                "\"ple_cache_mb\":128",
                "\"draft_model\":\"\"",
                "\"draft_model\":\"../df2\"",
                "\"drafter_window\":0",
                "\"prompt_reuse\":true",
                "\"prompt_reuse\":false",
                "\"prefill_precision\":\"auto\"",
                "\"prefill_precision\":\"bf16\"",
                "\"kv_cache\":\"auto\"",
                "\"kv_cache\":\"bf16\"",
                "\"decode_precision\":\"auto\"",
                "\"decode_precision\":\"bf16\"",
                "\"prompt_logits_dump\":\"/tmp/kld.bin\"",
                "\"copy_trace\":false",
                "\"copy_trace\":true",
                "\"ngram_table\":\"\"",
                "\"mtp_quant\":\"q4\"",
                "\"mtp_quant\":\"bf16\"",
                "\"mtp_depth\":-1",
                "\"mtp_depth\":4",
            },
            .refused_fragments = &.{
                "\"prefill_router\":\"int8\"",
                "\"prompt_logits_group\":4",
                "\"group_rows\":32",
                "\"group_draft_rows\":16",
                "\"group_draft_requests\":2",
                "\"group_dense\":\"int8\"",
                "\"group_hc\":true",
                "\"group_experts\":\"regdirect\"",
                "\"group_q2_head\":false",
                "\"group_gdn_quant\":false",
                "\"group_hc_min_rows\":20",
                "\"group_regdirect_min_m\":32",
                "\"group_q2_head_min_m\":24",
                "\"hint8_unified_max_m\":2",
                "\"hint8_fused_router_rows\":\"1,2\"",
                "\"packed_fused_router_rows\":\"1,2,4\"",
                "\"dflash2_bits\":4",
                "\"dflash2_max_draft\":4",
            },
        },
        .{
            .dir = gguf_dir,
            .backend = .rdna,
            .expected_active = .rdna_gguf,
            .pin_route = "rdna_gguf",
            .accepted_fragments = &.{
                "\"prefill_chunk\":512",
                "\"prefill_interleave\":\"burst\"",
                "\"prefill_interleave\":\"balanced\"",
                "\"ple_mode\":\"auto\"",
                "\"ple_mode\":\"resident\"",
                "\"draft_model\":\"\"",
                "\"draft_model\":\"../df2\"",
                "\"drafter_window\":0",
                "\"prefill_precision\":\"auto\"",
                "\"kv_cache\":\"auto\"",
                "\"kv_cache\":\"bf16\"",
                "\"decode_precision\":\"auto\"",
                "\"decode_precision\":\"q4_0\"",
                "\"prompt_logits_dump\":\"/tmp/kld.bin\"",
                "\"copy_trace\":false",
                "\"copy_trace\":true",
                "\"dflash2_max_draft\":0",
                "\"dflash2_max_draft\":4",
            },
            .refused_fragments = &.{
                "\"prefill_router\":\"int8\"",
                "\"ple_cache_mb\":128",
                "\"prompt_reuse\":false",
                "\"prompt_logits_group\":4",
                "\"group_rows\":32",
                "\"group_draft_rows\":16",
                "\"group_draft_requests\":2",
                "\"group_dense\":\"int8\"",
                "\"group_hc\":true",
                "\"group_experts\":\"regdirect\"",
                "\"group_q2_head\":false",
                "\"group_gdn_quant\":false",
                "\"group_hc_min_rows\":20",
                "\"group_regdirect_min_m\":32",
                "\"group_q2_head_min_m\":24",
                "\"hint8_unified_max_m\":2",
                "\"hint8_fused_router_rows\":\"1,2\"",
                "\"packed_fused_router_rows\":\"1,2,4\"",
                "\"ngram_table\":\"\"",
                "\"mtp_quant\":\"q4\"",
                "\"mtp_depth\":0",
                "\"dflash2_bits\":4",
            },
        },
        .{
            .dir = h8_dir,
            .backend = .rdna,
            .expected_active = .rdna_hint,
            .pin_route = "hint8",
            .accepted_fragments = &.{
                "\"prefill_chunk\":512",
                "\"prefill_interleave\":\"burst\"",
                "\"prefill_interleave\":\"balanced\"",
                "\"ple_mode\":\"auto\"",
                "\"ple_mode\":\"resident\"",
                "\"ple_mode\":\"cached\"",
                "\"ple_cache_mb\":128",
                "\"drafter_window\":0",
                "\"prefill_precision\":\"auto\"",
                "\"kv_cache\":\"auto\"",
                "\"kv_cache\":\"bf16\"",
                "\"decode_precision\":\"auto\"",
                "\"prompt_logits_dump\":\"/tmp/kld.bin\"",
                "\"copy_trace\":false",
                "\"copy_trace\":true",
                "\"ngram_table\":\"\"",
            },
            .refused_fragments = &.{
                "\"prefill_router\":\"int8\"",
                "\"draft_model\":\"../df2\"",
                "\"prompt_reuse\":false",
                "\"prompt_logits_group\":4",
                "\"group_rows\":32",
                "\"group_draft_rows\":16",
                "\"group_draft_requests\":2",
                "\"group_dense\":\"int8\"",
                "\"group_hc\":true",
                "\"group_experts\":\"regdirect\"",
                "\"group_q2_head\":false",
                "\"group_gdn_quant\":false",
                "\"group_hc_min_rows\":20",
                "\"group_regdirect_min_m\":32",
                "\"group_q2_head_min_m\":24",
                "\"hint8_unified_max_m\":2",
                "\"hint8_fused_router_rows\":\"1,2\"",
                "\"packed_fused_router_rows\":\"1,2,4\"",
                "\"mtp_quant\":\"q4\"",
                "\"mtp_depth\":0",
                "\"dflash2_bits\":4",
                "\"dflash2_max_draft\":4",
            },
        },
    };

    const extractFragmentKey = struct {
        fn call(frag: []const u8) ![]const u8 {
            try testing.expect(frag.len >= 3 and frag[0] == '"');
            const end_quote = std.mem.indexOfScalarPos(u8, frag, 1, '"') orelse return error.TestUnexpectedResult;
            return frag[1..end_quote];
        }
    }.call;

    for (cases) |rc| {
        var accepted_set: qwen4.route.OptionPresence = .empty;
        var refused_set: qwen4.route.OptionPresence = .empty;
        for (rc.accepted_fragments) |frag| {
            const key = try extractFragmentKey(frag);
            try testing.expect(!std.mem.eql(u8, key, "route"));
            const idx = qwen4.route.optionIndex(key) orelse return error.TestUnexpectedResult;
            accepted_set.set(idx);
        }
        for (rc.refused_fragments) |frag| {
            const key = try extractFragmentKey(frag);
            try testing.expect(!std.mem.eql(u8, key, "route"));
            const idx = qwen4.route.optionIndex(key) orelse return error.TestUnexpectedResult;
            refused_set.set(idx);
        }
        // Exhaustive completeness guard: every ENGINE_OPTIONS key (except `route`) must appear
        // in exactly one of accepted_fragments or refused_fragments, and in_accepted must match
        // route.optionAppliesToRoute(spec, expected_active). Adding a new option or changing
        // applies_to fails here until classified for all 4 routes.
        for (qwen4.route.ENGINE_OPTIONS, 0..) |spec, i| {
            if (std.mem.eql(u8, spec.name, "route")) continue;
            const in_accepted = accepted_set.isSet(i);
            const in_refused = refused_set.isSet(i);
            try testing.expect(in_accepted != in_refused);
            try testing.expectEqual(qwen4.route.optionAppliesToRoute(spec, rc.expected_active), in_accepted);
        }

        for (rc.accepted_fragments) |frag| {
            const opts_json = try std.fmt.allocPrint(a, "{{\"route\":\"{s}\",{s}}}", .{ rc.pin_route, frag });
            var diag: qwen4.pack_config.PackConfigDiag = .{ .emit_logs = false };
            var eng = try qwen4.engine.Engine.openFromDirWithDiag(a, .{
                .model_dir = rc.dir,
                .options_json = opts_json,
                .context_window = 8192,
                .max_concurrent = 1,
                .backend = rc.backend,
            }, &diag);
            defer eng.close();
            try testing.expectEqual(rc.expected_active, eng.active_route);
        }
        for (rc.refused_fragments) |frag| {
            const key = try extractFragmentKey(frag);
            const opts_json = try std.fmt.allocPrint(a, "{{\"route\":\"{s}\",{s}}}", .{ rc.pin_route, frag });
            var diag: qwen4.pack_config.PackConfigDiag = .{ .emit_logs = false };
            try testing.expectError(
                error.OffRouteOptionRefused,
                qwen4.engine.Engine.openFromDirWithDiag(a, .{
                    .model_dir = rc.dir,
                    .options_json = opts_json,
                    .context_window = 8192,
                    .max_concurrent = 1,
                    .backend = rc.backend,
                }, &diag),
            );
            const expected_name = try std.fmt.allocPrint(a, "engine_options.{s}", .{key});
            try testing.expect(std.mem.indexOf(u8, diag.refusal(), expected_name) != null);
        }
    }
}
