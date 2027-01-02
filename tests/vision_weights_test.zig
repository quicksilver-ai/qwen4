// SPDX-License-Identifier: Apache-2.0
//! Tests for the config and the weights of the vision encoder, with the shapes of the published packs.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const vision = qwen4.vision_weights;
const ckpt = qwen4.checkpoint_loader;
const Refusal = qwen4.metal_weights.Refusal;

const PUBLISHED =
    \\{"vision_config":{"deepstack_visual_indexes":[],"depth":27,"hidden_act":"gelu_pytorch_tanh","hidden_size":1152,
    \\"in_channels":3,"initializer_range":0.02,"intermediate_size":4304,"model_type":"qwen4_moe_vision","num_heads":16,
    \\"num_position_embeddings":2304,"out_hidden_size":2048,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2}}
;

fn parse(json: []const u8, refusal: *Refusal) !?vision.VisionConfig {
    return vision.VisionConfig.parseFromJson(testing.allocator, json, 2048, refusal);
}

pub fn published() !vision.VisionConfig {
    var refusal: Refusal = .{};
    return (try parse(PUBLISHED, &refusal)).?;
}

/// The headers of the published packs, in BF16. Written out, so that a wrong rule in the plan cannot hide here.
const Pack = struct {
    arena: std.heap.ArenaAllocator,
    idx: ckpt.CheckpointIndex,

    const PER_BLOCK = [_]struct { []const u8, []const u64 }{
        .{ "attn.proj.bias", &.{1152} },
        .{ "attn.proj.weight", &.{ 1152, 1152 } },
        .{ "attn.qkv.bias", &.{3456} },
        .{ "attn.qkv.weight", &.{ 3456, 1152 } },
        .{ "mlp.linear_fc1.bias", &.{4304} },
        .{ "mlp.linear_fc1.weight", &.{ 4304, 1152 } },
        .{ "mlp.linear_fc2.bias", &.{1152} },
        .{ "mlp.linear_fc2.weight", &.{ 1152, 4304 } },
        .{ "norm1.bias", &.{1152} },
        .{ "norm1.weight", &.{1152} },
        .{ "norm2.bias", &.{1152} },
        .{ "norm2.weight", &.{1152} },
    };
    const OTHERS = [_]struct { []const u8, []const u64 }{
        .{ "merger.linear_fc1.bias", &.{4608} },
        .{ "merger.linear_fc1.weight", &.{ 4608, 4608 } },
        .{ "merger.linear_fc2.bias", &.{2048} },
        .{ "merger.linear_fc2.weight", &.{ 2048, 4608 } },
        .{ "merger.norm.bias", &.{1152} },
        .{ "merger.norm.weight", &.{1152} },
        .{ "patch_embed.proj.bias", &.{1152} },
        .{ "pos_embed.weight", &.{ 2304, 1152 } },
    };

    fn init(patch_shape: []const u64) !Pack {
        var self: Pack = .{
            .arena = .init(testing.allocator),
            .idx = .{
                .allocator = testing.allocator,
                .shard_names = &.{},
                .manifests = &.{},
                .tensors = .empty,
                .ple_shard_count = 0,
                .has_mtp_tensors = false,
                .has_dflash2_tensors = false,
            },
        };
        errdefer self.deinit();
        for (0..27) |block| {
            for (PER_BLOCK) |t| try self.put(try std.fmt.allocPrint(self.arena.allocator(), "blocks.{d}.{s}", .{ block, t[0] }), "BF16", t[1]);
        }
        for (OTHERS) |t| try self.put(t[0], "BF16", t[1]);
        try self.put("patch_embed.proj.weight", "BF16", patch_shape);
        return self;
    }

    fn deinit(self: *Pack) void {
        self.idx.vision.deinit(testing.allocator);
        self.arena.deinit();
    }

    fn put(self: *Pack, name: []const u8, dtype: []const u8, shape: []const u64) !void {
        var entry: @FieldType(ckpt.IndexedTensor, "entry") = .{
            .name = name,
            .dtype = dtype,
            .ndim = @intCast(shape.len),
            .shape = @splat(0),
            .data_start = 0,
            .data_end = 2,
        };
        for (shape, 0..) |d, i| {
            entry.shape[i] = d;
            entry.data_end *= d;
        }
        try self.idx.vision.put(testing.allocator, name, .{ .shard_index = 0, .file_offset = 0, .entry = entry });
    }

    fn expectRefused(self: *Pack, text: []const u8) !void {
        var refusal: Refusal = .{};
        try testing.expectError(error.VisionTensorRefused, vision.VisionPlan.init(testing.allocator, &self.idx, try published(), &refusal));
        try testing.expectEqualStrings(text, refusal.slice());
    }
};

const HINT_PATCH = [_]u64{ 1152, 3, 2, 16, 16 };
const OQ4E_PATCH = [_]u64{ 1152, 2, 16, 16, 3 };

test "vision weights: the 333 tensors of a HINT pack and of the oQ4e pack" {
    for ([_][]const u64{ &HINT_PATCH, &OQ4E_PATCH }, [_]vision.PatchOrder{ .colour_first, .colour_last }) |shape, order| {
        var pack = try Pack.init(shape);
        defer pack.deinit();
        try testing.expectEqual(@as(u32, 333), pack.idx.vision.count());

        var refusal: Refusal = .{};
        var plan = try vision.VisionPlan.init(testing.allocator, &pack.idx, try published(), &refusal);
        defer plan.deinit(testing.allocator);
        try testing.expectEqual(order, plan.patch_order);
        try testing.expectEqual(@as(u64, 893_142_496), plan.tensor_bytes);
        try testing.expectEqual(@as(usize, 27), plan.blocks.len);
        try testing.expectEqualStrings("blocks.26.mlp.linear_fc2.bias", plan.blocks[26].fc2.bias.entry.name);
        try testing.expectEqualStrings("blocks.0.attn.qkv.weight", plan.blocks[0].qkv.weight.entry.name);
    }
}

test "vision weights: a tensor that is missing, unknown, or has another type or shape is refused by name" {
    var pack = try Pack.init(&HINT_PATCH);
    defer pack.deinit();

    try pack.put("blocks.27.norm1.bias", "BF16", &.{1152});
    try pack.expectRefused("vision encoder: the pack has 334 tensors, an encoder of 27 blocks has 333");
    try testing.expect(pack.idx.vision.remove("blocks.27.norm1.bias"));

    try testing.expect(pack.idx.vision.remove("blocks.13.attn.qkv.bias"));
    try pack.expectRefused("vision encoder: blocks.13.attn.qkv.bias is missing");
    try pack.put("blocks.13.attn.qkv.bias", "F16", &.{3456});
    try pack.expectRefused("vision encoder: blocks.13.attn.qkv.bias is F16, it must be BF16");
    try pack.put("blocks.13.attn.qkv.bias", "BF16", &.{1152});
    try pack.expectRefused("vision encoder: blocks.13.attn.qkv.bias has the shape { 1152 }, it must be { 3456 }");
    try pack.put("blocks.13.attn.qkv.bias", "BF16", &.{3456});

    try pack.put("patch_embed.proj.weight", "BF16", &.{ 1152, 16, 16, 2, 3 });
    try pack.expectRefused("vision encoder: patch_embed.proj.weight has the shape { 1152, 16, 16, 2, 3 }, it must be { 1152, 3, 2, 16, 16 } or { 1152, 2, 16, 16, 3 }");
}

test "vision config: absent is null, and a value that the encoder does not serve is refused by name" {
    var refusal: Refusal = .{};
    try testing.expect(try parse("{}", &refusal) == null);
    try testing.expect(try parse("{\"vision_config\":null}", &refusal) == null);

    for ([_]struct { []const u8, []const u8, []const u8 }{
        .{ "\"depth\":27,", "", "depth is missing, it must be from 1 to 128" },
        .{ "\"depth\":27", "\"depth\":0", "depth is 0, it must be from 1 to 128" },
        .{ "\"out_hidden_size\":2048", "\"out_hidden_size\":2560", "out_hidden_size is 2560, it must be from 2048 to 2048" },
        .{ "\"patch_size\":16", "\"patch_size\":3", "patch_size is 3, it must be from 8 to 64" },
        .{ "\"num_heads\":16", "\"num_heads\":192", "hidden_size is 1152, it must be a multiple of 4 x num_heads (768)" },
        .{ "\"num_position_embeddings\":2304", "\"num_position_embeddings\":2303", "num_position_embeddings is 2303, it must be a square number" },
        .{ "gelu_pytorch_tanh", "gelu", "hidden_act is \"gelu\", it must be \"gelu_pytorch_tanh\"" },
        .{ "\"deepstack_visual_indexes\":[]", "\"deepstack_visual_indexes\":[8,16]", "deepstack_visual_indexes is a list of 2 entries, it must be an empty list" },
    }) |row| {
        const json = try std.mem.replaceOwned(u8, testing.allocator, PUBLISHED, row[0], row[1]);
        defer testing.allocator.free(json);
        try testing.expectError(error.ConfigRefused, parse(json, &refusal));
        const text = try std.fmt.allocPrint(testing.allocator, "config.json: vision_config.{s}", .{row[2]});
        defer testing.allocator.free(text);
        try testing.expectEqualStrings(text, refusal.slice());
    }
}

test "vision weights: colour last becomes colour first, with every value in its place" {
    var cfg = try published();
    cfg.hidden_size = 2;
    const row = 3 * 2 * 16 * 16;
    var src: [2 * row]u16 = undefined;
    var dst: [2 * row]u16 = undefined;
    // Each value says where it belongs: out, colour, time, y, x.
    var i: usize = 0;
    for (0..2) |o| for (0..2) |t| for (0..16) |y| for (0..16) |x| for (0..3) |c| {
        src[i] = @intCast((((o * 3 + c) * 2 + t) * 16 + y) * 16 + x);
        i += 1;
    };
    vision.patchRowsColourFirst(cfg, &src, &dst);
    for (dst, 0..) |v, at| try testing.expectEqual(at, v);
}
