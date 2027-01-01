// SPDX-License-Identifier: Apache-2.0
//! Host lists of a step for several requests. Their sizes come from the requests and rows of the step or of the opened
//! engine, so they live in an arena and never on the stack.

const std = @import("std");

/// A `T` in which every field is a slice with `n` entries, not initialised. `arena` frees them all, also after an error.
pub fn alloc(comptime T: type, arena: std.mem.Allocator, n: usize) error{OutOfMemory}!T {
    const info = @typeInfo(T).@"struct";
    var out: T = undefined;
    inline for (info.field_names, info.field_types) |name, Slice| {
        @field(out, name) = try arena.alloc(std.meta.Elem(Slice), n);
    }
    return out;
}

test "step_lists: every list has its size, and an error leaks nothing" {
    const Lists = struct { places: []u32, done: []bool, wide: [][128]u32 };
    const run = struct {
        fn run(gpa: std.mem.Allocator, n: usize) !void {
            var arena: std.heap.ArenaAllocator = .init(gpa);
            defer arena.deinit();
            const lists = try alloc(Lists, arena.allocator(), n);
            try std.testing.expectEqual(n, lists.places.len);
            try std.testing.expectEqual(n, lists.done.len);
            try std.testing.expectEqual(n, lists.wide.len);
            @memset(lists.wide, @splat(7));
        }
    }.run;
    for ([_]usize{ 0, 1, 256 }) |n| try run(std.testing.allocator, n);
    try std.testing.checkAllAllocationFailures(std.testing.allocator, run, .{@as(usize, 256)});
}
