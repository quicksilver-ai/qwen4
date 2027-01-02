// SPDX-License-Identifier: Apache-2.0
//! What the vision encoder (#504) needs to know about the place of each patch. Port of `fast_pos_embed_interpolate` and
//! `rot_pos_emb` of MLX-VLM (`models/qwen3_vl/vision.py`, MIT). See THIRD-PARTY-VISION.txt.

const std = @import("std");
const bf16Rne = @import("ple_hash.zig").bf16Rne;
const rope = @import("rope.zig");
const VisionConfig = @import("vision_weights.zig").VisionConfig;

/// The patches of one image. Both sides are multiples of `spatial_merge_size`.
pub const Grid = struct {
    rows: u32,
    columns: u32,

    pub fn count(self: Grid) usize {
        return @as(usize, self.rows) * self.columns;
    }

    /// The place of patch `i`, in the order of `ImageRule.writePatches`.
    fn place(self: Grid, merge: u32, i: usize) struct { row: usize, column: usize } {
        const block = i / (merge * merge);
        const inside = i % (merge * merge);
        const blocks_wide = self.columns / merge;
        return .{
            .row = block / blocks_wide * merge + inside / merge,
            .column = block % blocks_wide * merge + inside % merge,
        };
    }
};

/// Fills `out` with one BF16 row per patch: the position table, stretched over the image.
pub fn writePositionRows(cfg: VisionConfig, table: []const u16, grid: Grid, out: []u16) void {
    const width: usize = cfg.hidden_size;
    const side: u32 = std.math.sqrt(cfg.num_position_embeddings);
    std.debug.assert(table.len == @as(usize, side) * side * width);
    std.debug.assert(out.len == grid.count() * width);
    for (0..grid.count()) |i| {
        const at = grid.place(cfg.spatial_merge_size, i);
        const y = Between.init(at.row, grid.rows, side);
        const x = Between.init(at.column, grid.columns, side);
        const corners = [4]struct { usize, f32 }{
            .{ y.low * side + x.low, (1 - y.part) * (1 - x.part) },
            .{ y.low * side + x.high, (1 - y.part) * x.part },
            .{ y.high * side + x.low, y.part * (1 - x.part) },
            .{ y.high * side + x.high, y.part * x.part },
        };
        const row = out[i * width ..][0..width];
        // The reference rounds to BF16 after each step.
        for (corners, 0..) |corner, k| {
            const weight = asF32(bf16Rne(corner[1]));
            for (row, table[corner[0] * width ..][0..width]) |*sum, value| {
                const part = bf16Rne(asF32(value) * weight);
                sum.* = if (k == 0) part else bf16Rne(asF32(sum.*) + asF32(part));
            }
        }
    }
}

/// The two entries of the table on one axis that a patch lies between.
const Between = struct {
    low: usize,
    high: usize,
    part: f32,

    fn init(patch: usize, patches: u32, side: u32) Between {
        if (patches == 1) return .{ .low = 0, .high = @min(1, side - 1), .part = 0 };
        const at = @as(f32, @floatFromInt(patch)) / @as(f32, @floatFromInt(patches - 1)) * @as(f32, @floatFromInt(side - 1));
        const low: usize = @intFromFloat(at);
        return .{ .low = low, .high = @min(low + 1, side - 1), .part = at - @floor(at) };
    }
};

/// The cosine and the sine by which a pair of values in a head turns.
pub const Turn = extern struct { cos: f32, sin: f32 };

/// The pairs in one head. Pair `p` is value `p` and value `p + turnsPerPatch`.
pub fn turnsPerPatch(cfg: VisionConfig) usize {
    return cfg.hidden_size / cfg.num_heads / 2;
}

/// Fills `out` with the turns of each patch: the first half by its row, the second half by its column.
pub fn writeTurns(cfg: VisionConfig, grid: Grid, out: []Turn) void {
    const pairs = turnsPerPatch(cfg);
    const half = pairs / 2;
    std.debug.assert(out.len == grid.count() * pairs);
    const freq: rope.RopeConfig = .{ .rotary_dim = @intCast(pairs), .theta = 10_000 };
    for (0..half) |p| {
        const step = rope.invFreq(freq, @intCast(p));
        for (0..grid.count()) |i| {
            const at = grid.place(cfg.spatial_merge_size, i);
            for ([2]usize{ at.row, at.column }, [2]usize{ p, half + p }) |coordinate, pair| {
                const angle = @as(f64, @floatFromInt(coordinate)) * step;
                out[i * pairs + pair] = .{ .cos = @floatCast(@cos(angle)), .sin = @floatCast(@sin(angle)) };
            }
        }
    }
}

fn asF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}
