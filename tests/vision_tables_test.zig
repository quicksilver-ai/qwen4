// SPDX-License-Identifier: Apache-2.0
//! Tests for the tables of the vision encoder. The expected values are worked out by hand from the rules of the
//! reference.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const tables = qwen4.vision_tables;

/// Heads of 8 values: two turns by the row and two by the column. The position table is 3 x 3.
const SMALL: qwen4.vision_weights.VisionConfig = .{
    .depth = 1,
    .hidden_size = 8,
    .num_heads = 1,
    .intermediate_size = 8,
    .out_hidden_size = 8,
    .in_channels = 3,
    .temporal_patch_size = 2,
    .patch_size = 16,
    .spatial_merge_size = 2,
    .num_position_embeddings = 9,
};

/// Row and column of each patch of 2 x 4 patches: merged patches are neighbours.
const PLACES = [8][2]usize{ .{ 0, 0 }, .{ 0, 1 }, .{ 1, 0 }, .{ 1, 1 }, .{ 0, 2 }, .{ 0, 3 }, .{ 1, 2 }, .{ 1, 3 } };

fn bf16(v: f32) u16 {
    return qwen4.ple_hash.bf16Rne(v);
}

test "vision tables: the position table is stretched over the image, corner on corner" {
    // Entry (y, x) holds 32 y + 4 x + its number in the row, all exact in BF16.
    var table: [9 * 8]u16 = undefined;
    for (&table, 0..) |*v, i| v.* = bf16(@floatFromInt(i / 24 * 32 + i / 8 % 3 * 4 + i % 8));
    var out: [8 * 8]u16 = undefined;
    tables.writePositionRows(SMALL, &table, .{ .rows = 2, .columns = 4 }, &out);

    for (PLACES, 0..) |place, patch| for (0..8) |k| {
        const y: f32 = @floatFromInt(place[0] * 2);
        const x = @as(f32, @floatFromInt(place[1])) * 2.0 / 3.0;
        const got: f32 = @bitCast(@as(u32, out[patch * 8 + k]) << 16);
        const want = 32 * y + 4 * x + @as(f32, @floatFromInt(k));
        // Columns 0 and 3 lie on an entry of the table, so nothing is rounded.
        const tolerance: f32 = if (place[1] % 3 == 0) 0 else want / 64;
        try testing.expectApproxEqAbs(want, got, tolerance);
    };
}

test "vision tables: each weight and each sum is rounded to BF16" {
    var cfg = SMALL;
    cfg.num_position_embeddings = 4;
    cfg.spatial_merge_size = 1;

    // In the middle of the image each of the 4 entries counts by 1/4. 128 + 0.5 is rounded to 128, twice. One rounding
    // at the end would give 129.
    var table: [4 * 8]u16 = @splat(0);
    table[0] = bf16(512);
    table[8] = bf16(2);
    table[16] = bf16(2);
    var middle: [9 * 8]u16 = undefined;
    tables.writePositionRows(cfg, &table, .{ .rows = 3, .columns = 3 }, &middle);
    try testing.expectEqual(bf16(128), middle[4 * 8]);

    // 2/3 in BF16 is 0.66796875, so 190 becomes 126.9 and then 127. With the exact 2/3 it would become 126.5.
    table = @splat(0);
    table[0] = bf16(190);
    var third: [4 * 8]u16 = undefined;
    tables.writePositionRows(cfg, &table, .{ .rows = 1, .columns = 4 }, &third);
    try testing.expectEqual(bf16(127), third[8]);
}

test "vision tables: the first half of a head turns by the row and the second by the column" {
    var out: [8 * 4]tables.Turn = undefined;
    try testing.expectEqual(@as(usize, 4), tables.turnsPerPatch(SMALL));
    tables.writeTurns(SMALL, .{ .rows = 2, .columns = 4 }, &out);
    for (PLACES, 0..) |place, patch| {
        // With 4 pairs the steps are 1 and 1 / sqrt(10000).
        for ([4]usize{ place[0], place[0], place[1], place[1] }, [4]f64{ 1, 0.01, 1, 0.01 }, 0..) |coordinate, step, pair| {
            const angle = @as(f64, @floatFromInt(coordinate)) * step;
            try testing.expectApproxEqAbs(@cos(angle), out[patch * 4 + pair].cos, 1e-6);
            try testing.expectApproxEqAbs(@sin(angle), out[patch * 4 + pair].sin, 1e-6);
        }
    }
}
