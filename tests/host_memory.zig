// SPDX-License-Identifier: Apache-2.0
//! Counts the host memory that an open model keeps, and compares it with the memory plan (#176).

const std = @import("std");
const qwen4 = @import("qwen4");

pub const CountingAllocator = struct {
    parent: std.mem.Allocator,
    /// Loader threads allocate too.
    live: std.atomic.Value(usize) = .init(0),

    pub fn allocator(self: *CountingAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn count(self: *CountingAllocator, old_len: usize, new_len: usize) void {
        if (new_len > old_len) {
            _ = self.live.fetchAdd(new_len - old_len, .monotonic);
        } else _ = self.live.fetchSub(old_len - new_len, .monotonic);
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        const p = self.parent.rawAlloc(len, alignment, ra) orelse return null;
        self.count(0, len);
        return p;
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) bool {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        if (!self.parent.rawResize(memory, alignment, new_len, ra)) return false;
        self.count(memory.len, new_len);
        return true;
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        const p = self.parent.rawRemap(memory, alignment, new_len, ra) orelse return null;
        self.count(memory.len, new_len);
        return p;
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.parent.rawFree(memory, alignment, ra);
        self.count(memory.len, 0);
    }
};

/// Fails if the host memory that is allocated now is not the planned one. Returns the planned bytes.
pub fn expectPlanned(counting: *const CountingAllocator, plan: *const qwen4.memory_plan.MemoryPlan, label: []const u8) !u64 {
    var planned: u64 = 0;
    for ([_]qwen4.memory_plan.Part{ .ple_cache, .ple_read_ahead, .staging }) |part| planned += plan.bytes(part);
    const live: u64 = counting.live.load(.monotonic);
    std.debug.print("[qwen4 #176] host memory after open, {s}: allocated={d} planned={d}\n", .{ label, live, planned });
    try std.testing.expect(live >= planned);
    // The plan names every buffer of 1 MiB or more. The small ones stay below that together.
    try std.testing.expect(live - planned < 1024 * 1024);
    return planned;
}
