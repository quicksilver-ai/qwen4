// SPDX-License-Identifier: Apache-2.0
//! Red-first unit tests for `planOpen` and weight-header planning invariants
//! (`work/quicksilver-bees/recipes/designs/plan-load-paths.tsv`, P01-P03, P06-P12, P14, P30, P32).

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const layout = @import("oq4e_pack_layout.zig");

const mw = qwen4.model_weights;
const ckpt = qwen4.checkpoint_loader;
const M5_ULTRA: mw.ServeLimits = .{ .profile = .{ .arch_size = 'd', .gpu_cores = 80 }, .max_rows = 512 };

const SMALL_SIZE: layout.Size = .{
    .layers = 4,
    .vocab = 512,
    .experts = 8,
    .ple_shards = 1,
    .ple_shard_rows = 64,
};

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

fn buildSmallIndex(a: std.mem.Allocator) !struct { idx: ckpt.CheckpointIndex, cfg: qwen4.config.Config, qm: qwen4.config.QuantMap } {
    const pack = try layout.build(a, SMALL_SIZE);
    var idx: ckpt.CheckpointIndex = .{
        .allocator = a,
        .shard_paths = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .ple_shard_count = 0,
        .skipped_vision_count = 0,
        .has_mtp_tensors = true,
        .has_dflash2_tensors = false,
    };
    for (pack.tensors) |t| {
        try putHeader(&idx, a, t.name, t.dtype, t.shape);
    }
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

    const planned = try mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA);
    try testing.expect(planned > 0);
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
        try testing.expectError(
            error.UnsupportedSafetensorsDType,
            mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA),
        );
        try testing.expect(std.mem.indexOf(u8, mw.refusal(), "in_proj_a") != null);
    }

    // Case 2: F32 router (mlp.gate)
    {
        var built = try buildSmallIndex(a);
        const key = "language_model.model.layers.0.mlp.gate.weight";
        try putHeader(&built.idx, a, key, "F32", &.{ SMALL_SIZE.experts, 2048 });
        try testing.expectError(
            error.UnsupportedSafetensorsDType,
            mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA),
        );
        try testing.expect(std.mem.indexOf(u8, mw.refusal(), "mlp.gate") != null);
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

    try testing.expectError(
        error.InvalidDimensions,
        mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA),
    );
    try testing.expect(std.mem.indexOf(u8, mw.refusal(), "embed_tokens") != null);
}

test "planOpen P32: PLE tensors present when config has_ple=false is refused in plan mode" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var built = try buildSmallIndex(a);
    built.cfg.has_ple = false;
    built.cfg.ple_layer_idx = null;

    try testing.expectError(
        error.UnexpectedPleTensors,
        mw.planServableWeights(testing.allocator, &built.idx, built.cfg, .oq4e, &built.qm, M5_ULTRA),
    );
}

fn buildDFlash2Index(a: std.mem.Allocator, num_layers: u32, omit_key: ?[]const u8) !struct { idx: ckpt.CheckpointIndex, cfg: qwen4.drafter_dflash2.DFlash2Config } {
    var cfg: qwen4.drafter_dflash2.DFlash2Config = .{
        .num_hidden_layers = num_layers,
        .conv_kernel_size = 0,
        .selector_rank = 0,
    };
    _ = &cfg;
    var idx: ckpt.CheckpointIndex = .{
        .allocator = a,
        .shard_paths = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .ple_shard_count = 0,
        .skipped_vision_count = 0,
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
    return .{ .idx = idx, .cfg = cfg };
}

test "planOpen P02: 15-layer DFlash2 drafter plans all 136 Q4 jobs with exact queue accounting" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const built = try buildDFlash2Index(a, 15, null);

    const meta = try qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true);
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

    try testing.expectError(
        error.InvalidPleHashOverride,
        mw.validatePleHashOverride(&built.idx, "language_model.model.layers.2", 3, 16),
    );
    try testing.expect(std.mem.indexOf(u8, mw.refusal(), "ngram_heads_offsets") != null);
}

test "planOpen P12: DFlash2 wrong geometry (hidden=1024) and missing tensor are refused at plan" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Case 1: hidden_size=1024
    {
        var built = try buildDFlash2Index(a, 2, null);
        built.cfg.hidden_size = 1024;
        try testing.expectError(
            error.UnsupportedDFlash2Geometry,
            qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true),
        );
    }

    // Case 2: missing required tensor
    {
        const built = try buildDFlash2Index(a, 2, "layers.1.mlp.down_proj.weight");
        try testing.expectError(
            error.TensorNotFound,
            qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &built.idx, built.cfg, .hint8, true),
        );
    }
}

