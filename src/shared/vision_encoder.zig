// SPDX-License-Identifier: Apache-2.0
//! The vision encoder on Metal (#504).

const std = @import("std");
const qs = @import("quicksilver");
const Allocator = std.mem.Allocator;
const ckpt = @import("checkpoint_loader.zig");
const metal_weights = @import("metal_weights.zig");
const vision_weights = @import("vision_weights.zig");
const VisionConfig = vision_weights.VisionConfig;
const VisionPlan = vision_weights.VisionPlan;

pub const Affine = struct {
    weight: qs.Tensor,
    bias: qs.Tensor,
};

pub const Block = struct {
    norm1: Affine,
    qkv: Affine,
    proj: Affine,
    norm2: Affine,
    fc1: Affine,
    fc2: Affine,
};

/// The weights of the encoder in BF16, as the pack has them. Only the patch embedding can change its order.
pub const Weights = struct {
    /// `[hidden_size, values of a patch]`, colour first, as `ImageRule.writePatches` fills a patch.
    patch_embed: Affine,
    /// In host memory: `vision_tables.writePositionRows` reads it there.
    position_table: []const u16,
    blocks: []const Block,
    merger_norm: Affine,
    merger_fc1: Affine,
    merger_fc2: Affine,

    /// The size of an arena that holds the weights.
    pub fn arenaBytes(plan: *const VisionPlan) u64 {
        var sum: u64 = 0;
        for ([_]vision_weights.Affine{ plan.patch_embed, plan.merger_norm, plan.merger_fc1, plan.merger_fc2 }) |a| sum += affineBytes(a);
        for (plan.blocks) |b| {
            for ([_]vision_weights.Affine{ b.norm1, b.qkv, b.proj, b.norm2, b.fc1, b.fc2 }) |a| sum += affineBytes(a);
        }
        return sum;
    }

    pub fn load(
        allocator: Allocator,
        arena: *qs.Arena,
        idx: *const ckpt.CheckpointIndex,
        cfg: VisionConfig,
        plan: *const VisionPlan,
    ) metal_weights.LoadTensorError!Weights {
        var shards = try metal_weights.ShardFileCache.init(allocator, idx);
        defer shards.deinit();
        const from: Source = .{ .arena = arena, .idx = idx, .shards = &shards };

        const table = try allocator.alloc(u16, @as(usize, cfg.num_position_embeddings) * cfg.hidden_size);
        errdefer allocator.free(table);
        try from.readHost(plan.position_table, table);

        const blocks = try allocator.alloc(Block, plan.blocks.len);
        errdefer allocator.free(blocks);
        for (blocks, plan.blocks) |*b, p| b.* = .{
            .norm1 = try from.affine(p.norm1),
            .qkv = try from.affine(p.qkv),
            .proj = try from.affine(p.proj),
            .norm2 = try from.affine(p.norm2),
            .fc1 = try from.affine(p.fc1),
            .fc2 = try from.affine(p.fc2),
        };
        const weights: Weights = .{
            .patch_embed = .{
                .weight = try from.patchWeight(allocator, cfg, plan),
                .bias = try from.tensor(plan.patch_embed.bias),
            },
            .position_table = table,
            .blocks = blocks,
            .merger_norm = try from.affine(plan.merger_norm),
            .merger_fc1 = try from.affine(plan.merger_fc1),
            .merger_fc2 = try from.affine(plan.merger_fc2),
        };
        try shards.finish();
        return weights;
    }

    /// The arena still holds the tensors.
    pub fn deinit(self: *Weights, allocator: Allocator) void {
        allocator.free(self.position_table);
        allocator.free(self.blocks);
    }
};

/// An arena starts each tensor at a multiple of 256 bytes.
fn affineBytes(a: vision_weights.Affine) u64 {
    return std.mem.alignForward(u64, a.weight.entry.byteLen(), 256) + std.mem.alignForward(u64, a.bias.entry.byteLen(), 256);
}

const Source = struct {
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards: *metal_weights.ShardFileCache,

    fn tensor(self: Source, rec: ckpt.IndexedTensor) metal_weights.LoadTensorError!qs.Tensor {
        return metal_weights.loadIndexedCached(self.arena, self.idx, self.shards, rec);
    }

    fn affine(self: Source, a: vision_weights.Affine) metal_weights.LoadTensorError!Affine {
        return .{ .weight = try self.tensor(a.weight), .bias = try self.tensor(a.bias) };
    }

    fn readHost(self: Source, rec: ckpt.IndexedTensor, dst: []u16) metal_weights.LoadTensorError!void {
        const bytes = std.mem.sliceAsBytes(dst);
        if (rec.entry.byteLen() != bytes.len) return error.ByteLengthMismatch;
        try self.shards.readExactAt(rec.shard_index, rec.file_offset, bytes);
    }

    fn patchWeight(self: Source, allocator: Allocator, cfg: VisionConfig, plan: *const VisionPlan) metal_weights.LoadTensorError!qs.Tensor {
        const values = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
        const weight = try self.arena.allocTensor(&.{ @intCast(cfg.hidden_size), @intCast(values) }, .bfloat16);
        const dst = weight.hostSlice(u16) orelse return error.HostSliceUnavailable;
        switch (plan.patch_order) {
            .colour_first => try self.readHost(plan.patch_embed.weight, dst),
            .colour_last => {
                const stored = try allocator.alloc(u16, dst.len);
                defer allocator.free(stored);
                try self.readHost(plan.patch_embed.weight, stored);
                vision_weights.patchRowsColourFirst(cfg, stored, dst);
            },
        }
        return weight;
    }
};
