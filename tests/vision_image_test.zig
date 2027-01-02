// SPDX-License-Identifier: Apache-2.0
//! Tests for the preparation of an image. The expected sizes and bytes are worked out by hand from the rules of the
//! reference.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const image = qwen4.vision_image;
const Refusal = qwen4.metal_weights.Refusal;

const RULE: image.ImageRule = .{
    .patch_size = 16,
    .temporal_patch_size = 2,
    .merge_size = 2,
    .min_pixels = 56 * 56,
    .max_pixels = 14 * 14 * 4 * 1280,
    .mean = @splat(0.5),
    .std_dev = @splat(0.5),
};

const ENCODER: qwen4.vision_weights.VisionConfig = .{
    .depth = 27,
    .hidden_size = 1152,
    .num_heads = 16,
    .intermediate_size = 4304,
    .out_hidden_size = 2048,
    .in_channels = 3,
    .temporal_patch_size = 2,
    .patch_size = 16,
    .spatial_merge_size = 2,
    .num_position_embeddings = 2304,
};

/// The file of the published packs, without the names of its classes.
const PUBLISHED =
    \\{"size":{"longest_edge":16777216,"shortest_edge":65536},"patch_size":16,"temporal_patch_size":2,"merge_size":2,
    \\"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}
;

test "vision image: the rule of the published packs" {
    var refusal: Refusal = .{};
    const rule = try image.ImageRule.parseFromJson(testing.allocator, PUBLISHED, ENCODER, &refusal);
    var want = RULE;
    want.min_pixels = 65536;
    want.max_pixels = 16777216;
    try testing.expectEqual(want, rule);
    // From 64 rows for a small image to 16,384 rows for the largest.
    try testing.expectEqual(@as(usize, 64), rule.rowCount(rule.fit(.{ .width = 64, .height = 64 }).?));
    try testing.expectEqual(@as(usize, 16384), rule.rowCount(rule.fit(.{ .width = 8000, .height = 8000 }).?));
}

test "vision image: a rule that the engine does not follow is refused by name" {
    var refusal: Refusal = .{};
    for ([_]struct { []const u8, []const u8, []const u8 }{
        .{ "\"patch_size\":16", "\"patch_size\":14", "patch_size is 14, it must be 16, as in vision_config" },
        .{ "\"merge_size\":2,", "", "merge_size is missing, it must be 2, as in vision_config" },
        .{ "\"shortest_edge\":65536", "\"shortest_edge\":0", "size.shortest_edge is 0, it must be above 0" },
        .{ "\"longest_edge\":16777216", "\"longest_edge\":1", "size.longest_edge is 1, it must be at least shortest_edge (65536)" },
        .{ "\"image_mean\":[0.5,", "\"image_mean\":[", "image_mean is a list of 2 entries, it must be a list of 3 numbers" },
        .{ "\"image_std\":[0.5,", "\"image_std\":[0,", "image_std[0] is 0, it must be a 32-bit float, above 0 for image_std" },
        .{ "\"patch_size\":16", "\"do_resize\":false,\"patch_size\":16", "do_resize is false, it must be true" },
        .{ "\"patch_size\":16", "\"resample\":2,\"patch_size\":16", "resample is 2, it must be 3, the bicubic filter" },
        .{ "\"patch_size\":16", "\"rescale_factor\":0.5,\"patch_size\":16", "rescale_factor is 0.5, it must be 1/255" },
    }) |row| {
        const at = std.mem.indexOf(u8, PUBLISHED, row[0]).?;
        const json = try std.mem.concat(testing.allocator, u8, &.{ PUBLISHED[0..at], row[1], PUBLISHED[at + row[0].len ..] });
        defer testing.allocator.free(json);
        try testing.expectError(error.ConfigRefused, image.ImageRule.parseFromJson(testing.allocator, json, ENCODER, &refusal));
        const text = try std.fmt.allocPrint(testing.allocator, "preprocessor_config.json: {s}", .{row[2]});
        defer testing.allocator.free(text);
        try testing.expectEqualStrings(text, refusal.slice());
    }
}

test "vision image: positions of text, a wide image, text, a tall image and text, from every first row" {
    const images = [_]image.Span{ .{ .at = 2, .rows_y = 2, .rows_x = 3 }, .{ .at = 9, .rows_y = 2, .rows_x = 1 } };
    const want = [_]image.Position{
        .{ 0, 0, 0 }, .{ 1, 1, 1 },
        .{ 2, 2, 2 }, .{ 2, 2, 3 },
        .{ 2, 2, 4 }, .{ 2, 3, 2 },
        .{ 2, 3, 3 }, .{ 2, 3, 4 },
        .{ 5, 5, 5 }, .{ 6, 6, 6 },
        .{ 6, 7, 6 }, .{ 8, 8, 8 },
        .{ 9, 9, 9 },
    };
    // A prompt is read in pieces, and a piece can start inside an image.
    for (0..want.len) |first| {
        var out: [want.len]image.Position = undefined;
        image.fillPositions(&images, @intCast(first), out[first..]);
        try testing.expectEqualSlices(image.Position, want[first..], out[first..]);
    }
    try testing.expectEqual(@as(u32, 12 - 9), image.positionsSaved(&images));
    try testing.expectEqual(@as(u32, 0), image.positionsSaved(&.{}));
}

test "vision image: the size after the resize" {
    for ([_]struct { image.Size, ?image.Size }{
        .{ .{ .width = 1024, .height = 768 }, .{ .width = 1024, .height = 768 } },
        // 2.5 units go down to 2 and 3.5 units go up to 4: the even one.
        .{ .{ .width = 80, .height = 112 }, .{ .width = 64, .height = 128 } },
        // Rounds to nothing, and is then made large enough.
        .{ .{ .width = 10, .height = 10 }, .{ .width = 64, .height = 64 } },
        .{ .{ .width = 4096, .height = 4096 }, .{ .width = 992, .height = 992 } },
        .{ .{ .width = 0, .height = 10 }, null },
        .{ .{ .width = 201, .height = 1 }, null },
    }) |row| try testing.expectEqual(row[1], RULE.fit(row[0]));
    try testing.expect(RULE.fit(.{ .width = 1, .height = 200 }) != null);
    // The largest sizes that the type can hold do not overflow.
    const all = std.math.maxInt(u32);
    try testing.expectEqual(image.Size{ .width = 992, .height = 992 }, RULE.fit(.{ .width = all, .height = all }).?);
    try testing.expectEqual(@as(usize, 31 * 31), RULE.rowCount(.{ .width = 992, .height = 992 }));
}

fn grey(comptime n: usize, line: [n]u8) [3 * n]u8 {
    var rgb: [3 * n]u8 = undefined;
    for (line, 0..) |v, i| rgb[3 * i ..][0..3].* = @splat(v);
    return rgb;
}

test "vision image: resize rounds to the nearest byte and never leaves 0 to 255, in both directions" {
    const a = testing.allocator;
    for ([_]bool{ false, true }) |upright| {
        const line = struct {
            fn size(n: u32, up: bool) image.Size {
                return if (up) .{ .width = 1, .height = n } else .{ .width = n, .height = 1 };
            }
        };
        // Two pixels have the same weight in the one between them: 15.5 becomes 16.
        const mean = try image.resize(a, &grey(2, .{ 10, 21 }), line.size(2, upright), line.size(1, upright));
        defer a.free(mean);
        try testing.expectEqualSlices(u8, &grey(1, .{16}), mean);

        // The filter swings below 0 before an edge and above 255 after it.
        const edge = try image.resize(a, &grey(4, .{ 0, 0, 255, 255 }), line.size(4, upright), line.size(8, upright));
        defer a.free(edge);
        try testing.expectEqualSlices(u8, &grey(3, .{ 0, 0, 0 }), edge[0..9]);
        try testing.expectEqualSlices(u8, &grey(3, .{ 255, 255, 255 }), edge[15..]);
    }
}

fn expectSha256(want: []const u8, bytes: []const u8) !void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    try testing.expectEqualStrings(want, &std.fmt.bytesToHex(digest, .lower));
}

fn nextInt(fields: *std.mem.TokenIterator(u8, .scalar)) !u32 {
    return std.fmt.parseInt(u32, fields.next() orelse return error.FieldMissing, 10);
}

/// The rows of `tools/gen_vision_image_reference.py` of one kind, without the name of the kind.
fn nextRow(lines: *std.mem.TokenIterator(u8, .scalar), kind: []const u8) ?std.mem.TokenIterator(u8, .scalar) {
    while (lines.next()) |line| {
        var fields = std.mem.tokenizeScalar(u8, line, ' ');
        if (std.mem.eql(u8, fields.next().?, kind)) return fields;
    }
    return null;
}

const REFERENCE = @embedFile("data/vision_image_mlx_vlm.txt");

test "vision image: sizes, resized bytes and patches are those of MLX-VLM" {
    const a = testing.allocator;
    var lines = std.mem.tokenizeScalar(u8, REFERENCE, '\n');
    var rows: usize = 0;
    while (nextRow(&lines, "image")) |row| : (rows += 1) {
        var fields = row;
        const from: image.Size = .{ .width = try nextInt(&fields), .height = try nextInt(&fields) };
        var rule = RULE;
        rule.min_pixels = try nextInt(&fields);
        rule.max_pixels = try nextInt(&fields);
        const to: image.Size = .{ .width = try nextInt(&fields), .height = try nextInt(&fields) };
        try testing.expectEqual(to, rule.fit(from).?);

        const rgb = try a.alloc(u8, @as(usize, from.width) * from.height * 3);
        defer a.free(rgb);
        for (rgb, 0..) |*v, i| {
            const z = @as(u32, @intCast(i)) *% 0x9E3779B1;
            v.* = @intCast(((z ^ (z >> 15)) *% 0x85EBCA77) >> 24);
        }
        const resized = try image.resize(a, rgb, from, to);
        defer a.free(resized);
        try expectSha256(fields.next().?, resized);

        const patches = try a.alloc(f32, rule.patchCount(to) * rule.patchLen());
        defer a.free(patches);
        rule.writePatches(resized, to, patches);
        try expectSha256(fields.next().?, std.mem.sliceAsBytes(patches));
    }
    try testing.expectEqual(@as(usize, 8), rows);
}

test "vision image: positions are those of MLX-VLM" {
    const a = testing.allocator;
    var lines = std.mem.tokenizeScalar(u8, REFERENCE, '\n');
    var rows: usize = 0;
    while (nextRow(&lines, "positions")) |row| : (rows += 1) {
        var fields = row;
        const positions = try a.alloc(image.Position, try nextInt(&fields));
        defer a.free(positions);
        const saved = try nextInt(&fields);
        const hash = fields.next().?;
        var spans: [3]image.Span = undefined;
        var n: usize = 0;
        while (fields.peek() != null) : (n += 1)
            spans[n] = .{ .at = try nextInt(&fields), .rows_y = try nextInt(&fields), .rows_x = try nextInt(&fields) };
        image.fillPositions(spans[0..n], 0, positions);
        try expectSha256(hash, std.mem.sliceAsBytes(positions));
        try testing.expectEqual(saved, image.positionsSaved(spans[0..n]));
    }
    try testing.expectEqual(@as(usize, 2), rows);
}

test "vision image: the same size gives the same bytes" {
    var rgb: [7 * 5 * 3]u8 = undefined;
    for (&rgb, 0..) |*v, i| v.* = @truncate(i * 37);
    const out = try image.resize(testing.allocator, &rgb, .{ .width = 7, .height = 5 }, .{ .width = 7, .height = 5 });
    defer testing.allocator.free(out);
    try testing.expectEqualSlices(u8, &rgb, out);
}

test "vision image: every value of a patch is in its place, and merged patches are neighbours" {
    const size: image.Size = .{ .width = 64, .height = 32 };
    // Red is the number of the patch from left to right, green is x and blue is y inside the patch.
    var rgb: [64 * 32 * 3]u8 = undefined;
    for (0..32) |y| for (0..64) |x| {
        rgb[(y * 64 + x) * 3 ..][0..3].* = .{ @intCast(y / 16 * 4 + x / 16), @intCast(x % 16), @intCast(y % 16) };
    };
    try testing.expectEqual(@as(usize, 8), RULE.patchCount(size));
    const out = try testing.allocator.alloc(f32, 8 * RULE.patchLen());
    defer testing.allocator.free(out);
    RULE.writePatches(&rgb, size, out);

    var at: usize = 0;
    for ([_]usize{ 0, 1, 4, 5, 2, 3, 6, 7 }) |patch| for (0..3) |colour| for (0..2) |_| for (0..16) |y| for (0..16) |x| {
        const byte: f32 = @floatFromInt(([_]usize{ patch, x, y })[colour]);
        try testing.expectApproxEqAbs(byte / 127.5 - 1.0, out[at], 1e-6);
        at += 1;
    };
}
