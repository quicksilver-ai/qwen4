// SPDX-License-Identifier: Apache-2.0
//! Tests for the preparation of an image. The expected sizes and bytes are worked out by hand from the rules of the
//! reference.

const std = @import("std");
const testing = std.testing;
const image = @import("qwen4").vision_image;

const RULE: image.ImageRule = .{
    .patch_size = 16,
    .temporal_patch_size = 2,
    .merge_size = 2,
    .min_pixels = 56 * 56,
    .max_pixels = 14 * 14 * 4 * 1280,
    .mean = @splat(0.5),
    .std_dev = @splat(0.5),
};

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
