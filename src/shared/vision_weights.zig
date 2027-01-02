// SPDX-License-Identifier: Apache-2.0
//! The config and the weights of the vision encoder (#504), checked before any GPU memory is taken.
//! `CheckpointIndex.vision` holds the tensors, under names without the prefix of the pack.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ckpt = @import("checkpoint_loader.zig");
const config_refusal = @import("config_refusal.zig");
const Refusal = @import("metal_weights.zig").Refusal;

/// `vision_config` of `config.json`.
pub const VisionConfig = struct {
    depth: u32,
    hidden_size: u32,
    num_heads: u32,
    intermediate_size: u32,
    out_hidden_size: u32,
    in_channels: u32,
    temporal_patch_size: u32,
    patch_size: u32,
    spatial_merge_size: u32,
    num_position_embeddings: u32,

    /// Null if the pack has no `vision_config`. `text_hidden_size` is the width of the rows that the encoder must give.
    pub fn parseFromJson(allocator: Allocator, json_bytes: []const u8, text_hidden_size: u32, refusal: *Refusal) config_refusal.Error!?VisionConfig {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const root = try config_refusal.parseFile(arena.allocator(), "config.json", json_bytes, refusal);
        const r = try root.object("vision_config") orelse return null;

        var cfg: VisionConfig = undefined;
        // `patch_size` starts above `in_channels`, so the two orders of the patch embedding never have the same shape.
        inline for (.{
            .{ "depth", 1, 128 },
            .{ "hidden_size", 1, 16384 },
            .{ "num_heads", 1, 256 },
            .{ "intermediate_size", 1, 65536 },
            .{ "out_hidden_size", text_hidden_size, text_hidden_size },
            .{ "in_channels", 3, 3 },
            .{ "temporal_patch_size", 1, 8 },
            .{ "patch_size", 8, 64 },
            .{ "spatial_merge_size", 1, 8 },
            .{ "num_position_embeddings", 1, 65536 },
        }) |limits| {
            const key = limits[0];
            const least = limits[1];
            const most = limits[2];
            const v = try r.number(u32, key) orelse return r.refuseKey(key, .missing, "from {d} to {d}", .{ least, most });
            if (v < least or v > most) return r.refuseKey(key, .{ .int = v }, "from {d} to {d}", .{ least, most });
            @field(cfg, key) = v;
        }
        // Half of a head turns with the row of a patch and half with its column, each in pairs.
        if (cfg.hidden_size % (4 * cfg.num_heads) != 0)
            return r.refuseKey("hidden_size", .{ .int = cfg.hidden_size }, "a multiple of 4 x num_heads ({d})", .{4 * cfg.num_heads});
        const side: u32 = std.math.sqrt(cfg.num_position_embeddings);
        if (side * side != cfg.num_position_embeddings)
            return r.refuseKey("num_position_embeddings", .{ .int = cfg.num_position_embeddings }, "a square number", .{});

        const act = r.get("hidden_act");
        if (act == null or act.? != .string or !std.mem.eql(u8, act.?.string, "gelu_pytorch_tanh"))
            return r.refuseKey("hidden_act", if (act) |v| .{ .json = v } else .missing, "\"gelu_pytorch_tanh\"", .{});
        if (try r.list("deepstack_visual_indexes")) |layers| if (layers.len > 0)
            return r.refuseKey("deepstack_visual_indexes", .{ .list = layers.len }, "an empty list", .{});
        return cfg;
    }
};

/// The order of the values in one row of `patch_embed.proj.weight`.
pub const PatchOrder = enum {
    /// `[out, colour, time, y, x]`, the order of the published model.
    colour_first,
    /// `[out, time, y, x, colour]`, the order of MLX.
    colour_last,
};

pub const Affine = struct {
    weight: ckpt.IndexedTensor,
    bias: ckpt.IndexedTensor,
};

pub const Block = struct {
    norm1: Affine,
    qkv: Affine,
    proj: Affine,
    norm2: Affine,
    fc1: Affine,
    fc2: Affine,
};

/// Where every weight of the encoder is. All are BF16.
pub const VisionPlan = struct {
    patch_embed: Affine,
    patch_order: PatchOrder,
    position_table: ckpt.IndexedTensor,
    blocks: []Block,
    merger_norm: Affine,
    merger_fc1: Affine,
    merger_fc2: Affine,
    /// The sum of the tensors, without the padding of an arena.
    tensor_bytes: u64,

    pub const Error = error{ VisionTensorRefused, OutOfMemory };

    /// Refuses a missing or unknown tensor, and one with another type or shape than `cfg` says.
    pub fn init(allocator: Allocator, idx: *const ckpt.CheckpointIndex, cfg: VisionConfig, refusal: *Refusal) Error!VisionPlan {
        var find: Finder = .{ .idx = idx, .refusal = refusal };
        const width: u64 = cfg.hidden_size;
        const merged = width * cfg.spatial_merge_size * cfg.spatial_merge_size;

        const patch = try find.stored("patch_embed.proj.weight");
        const colours: u64, const time: u64, const side: u64 = .{ cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size };
        const patch_shape = patch.entry.shape[0..patch.entry.ndim];
        const patch_order: PatchOrder = if (std.mem.eql(u64, patch_shape, &.{ width, colours, time, side, side }))
            .colour_first
        else if (std.mem.eql(u64, patch_shape, &.{ width, time, side, side, colours }))
            .colour_last
        else
            return find.refuse("patch_embed.proj.weight has the shape {any}, it must be {any} or {any}", .{
                patch_shape, [_]u64{ width, colours, time, side, side }, [_]u64{ width, time, side, side, colours },
            });

        const blocks = try allocator.alloc(Block, cfg.depth);
        errdefer allocator.free(blocks);
        for (blocks, 0..) |*b, i| b.* = .{
            .norm1 = try find.norm("blocks.{d}.norm1", .{i}, width),
            .qkv = try find.linear("blocks.{d}.attn.qkv", .{i}, 3 * width, width),
            .proj = try find.linear("blocks.{d}.attn.proj", .{i}, width, width),
            .norm2 = try find.norm("blocks.{d}.norm2", .{i}, width),
            .fc1 = try find.linear("blocks.{d}.mlp.linear_fc1", .{i}, cfg.intermediate_size, width),
            .fc2 = try find.linear("blocks.{d}.mlp.linear_fc2", .{i}, width, cfg.intermediate_size),
        };

        var plan: VisionPlan = .{
            .patch_embed = .{ .weight = patch, .bias = try find.tensor("patch_embed.proj.bias", &.{width}) },
            .patch_order = patch_order,
            .position_table = try find.tensor("pos_embed.weight", &.{ cfg.num_position_embeddings, width }),
            .blocks = blocks,
            .merger_norm = try find.norm("merger.norm", .{}, width),
            .merger_fc1 = try find.linear("merger.linear_fc1", .{}, merged, merged),
            .merger_fc2 = try find.linear("merger.linear_fc2", .{}, cfg.out_hidden_size, merged),
            .tensor_bytes = undefined,
        };
        plan.tensor_bytes = find.bytes;
        if (idx.vision.count() != find.count)
            return find.refuse("the pack has {d} tensors, an encoder of {d} blocks has {d}", .{ idx.vision.count(), cfg.depth, find.count });
        return plan;
    }

    pub fn deinit(self: *VisionPlan, allocator: Allocator) void {
        allocator.free(self.blocks);
    }
};

const Finder = struct {
    idx: *const ckpt.CheckpointIndex,
    refusal: *Refusal,
    count: usize = 0,
    bytes: u64 = 0,

    fn refuse(self: *Finder, comptime fmt: []const u8, args: anytype) error{VisionTensorRefused} {
        self.refusal.setFmt("vision encoder: " ++ fmt, args);
        return error.VisionTensorRefused;
    }

    fn stored(self: *Finder, name: []const u8) error{VisionTensorRefused}!ckpt.IndexedTensor {
        const t = self.idx.vision.get(name) orelse return self.refuse("{s} is missing", .{name});
        if (!std.mem.eql(u8, t.entry.dtype, "BF16")) return self.refuse("{s} is {s}, it must be BF16", .{ name, t.entry.dtype });
        self.count += 1;
        self.bytes += t.entry.byteLen();
        return t;
    }

    fn tensor(self: *Finder, name: []const u8, shape: []const u64) error{VisionTensorRefused}!ckpt.IndexedTensor {
        const t = try self.stored(name);
        const have = t.entry.shape[0..t.entry.ndim];
        if (!std.mem.eql(u64, have, shape)) return self.refuse("{s} has the shape {any}, it must be {any}", .{ name, have, shape });
        return t;
    }

    fn affine(self: *Finder, comptime base: []const u8, args: anytype, weight_shape: []const u64) error{VisionTensorRefused}!Affine {
        var buf: [64]u8 = undefined;
        return .{
            .weight = try self.tensor(std.fmt.bufPrint(&buf, base ++ ".weight", args) catch unreachable, weight_shape),
            .bias = try self.tensor(std.fmt.bufPrint(&buf, base ++ ".bias", args) catch unreachable, weight_shape[0..1]),
        };
    }

    fn norm(self: *Finder, comptime base: []const u8, args: anytype, width: u64) error{VisionTensorRefused}!Affine {
        return self.affine(base, args, &.{width});
    }

    fn linear(self: *Finder, comptime base: []const u8, args: anytype, out: u64, in: u64) error{VisionTensorRefused}!Affine {
        return self.affine(base, args, &.{ out, in });
    }
};

/// Copies `patch_embed.proj.weight` from `colour_last` to `colour_first`, the order of the values of a patch.
pub fn patchRowsColourFirst(cfg: VisionConfig, src: []const u16, dst: []u16) void {
    const colours: usize = cfg.in_channels;
    const pixels = @as(usize, cfg.temporal_patch_size) * cfg.patch_size * cfg.patch_size;
    const row = colours * pixels;
    std.debug.assert(src.len == cfg.hidden_size * row and dst.len == src.len);
    for (0..cfg.hidden_size) |o| {
        const from = src[o * row ..][0..row];
        const to = dst[o * row ..][0..row];
        for (0..colours) |c| {
            for (0..pixels) |p| to[c * pixels + p] = from[p * colours + c];
        }
    }
}
