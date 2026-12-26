// SPDX-License-Identifier: Apache-2.0
//! `zig build test` opens no GPU device (#107), so it can run beside GPU work. Only
//! `src/shared/gpu_device.zig` and the GPU tests (`tests/gpu_*.zig`) may open one.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");

const a = testing.allocator;
const io = std.Io.Threaded.global_single_threaded.io();

const OWNER = "src/shared/gpu_device.zig";
const DEVICE_CALLS = [_][]const u8{
    "Context.init(",
    "Context.initBackend(",
    "Device.initDefault(",
    "Device.initBackend(",
    "Device.initWithVTable(",
    "MTLCreateSystemDefaultDevice",
};

fn findDeviceCall(source: []const u8) ?[]const u8 {
    for (DEVICE_CALLS) |call| {
        if (std.mem.indexOf(u8, source, call) != null) return call;
    }
    return null;
}

test "host tests and the engine open no GPU device outside gpu_device.zig" {
    try testing.expect(findDeviceCall("var ctx = qs.Context.init(alloc) catch return;") != null);
    try testing.expect(findDeviceCall("if (qs.Device.initDefault()) |d| {") != null);
    // A context on a mock device is fine.
    try testing.expect(findDeviceCall("var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, stream);") == null);

    var checked: usize = 0;
    var owner_seen = false;
    var bad: usize = 0;
    for ([_][]const u8{ "src", "groups", "tests" }) |root| {
        var dir = try std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(a);
        defer walker.deinit();
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
            const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, entry.path });
            defer a.free(path);
            if (std.mem.startsWith(u8, path, "tests/gpu_") or std.mem.eql(u8, path, "tests/host_no_device_test.zig")) continue;
            const source = try dir.readFileAlloc(io, entry.path, a, .limited(16 * 1024 * 1024));
            defer a.free(source);
            const call = findDeviceCall(source);
            if (std.mem.eql(u8, path, OWNER)) {
                owner_seen = call != null;
                continue;
            }
            checked += 1;
            if (call) |c| {
                std.debug.print("{s} uses '{s}'. `zig build test` opens no GPU device: put the test in tests/gpu_*.zig, so that `zig build gpu-test` runs it. The engine opens devices through {s}.\n", .{ path, c, OWNER });
                bad += 1;
            }
        }
    }
    try testing.expect(owner_seen);
    try testing.expect(checked > 40);
    try testing.expectEqual(@as(usize, 0), bad);
}

test "the engine refuses every device in a host test" {
    try testing.expectError(error.MetalNaxUnavailable, qwen4.gpu_device.openMetalContext(a));
    try testing.expectError(error.RdnaHsaUnavailable, qwen4.gpu_device.openRdnaContext(a));
    try testing.expect(qwen4.gpu_device.openDefaultDevice() == null);
}
