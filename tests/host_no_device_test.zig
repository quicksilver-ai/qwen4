// SPDX-License-Identifier: Apache-2.0
//! In a host test the engine finds no GPU device (#107). `tests/support/no_gpu_device.c` stops every
//! host test that opens one without `src/shared/gpu_device.zig`.

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");

const a = testing.allocator;
const gpu_device = qwen4.gpu_device;

test "the engine refuses every device in a host test" {
    try testing.expectError(error.HostTestWithoutGpu, gpu_device.openMetalContext(a, null));
    try testing.expectError(error.RdnaHsaUnavailable, gpu_device.openRdnaContext(a));
    try testing.expect(try gpu_device.openDefaultDevice(null) == null);
}

test "a GPU without neural accelerators is refused and named, an M5 GPU is not" {
    var m3: qs.DeviceInfo = .{ .matrix_accel = .apple_simdgroup };
    const name = "Apple M3 Max";
    @memcpy(m3.name_buf[0..name.len], name);
    m3.name_len = name.len;

    gpu_device.host_test_gpu = m3;
    defer gpu_device.host_test_gpu = null;
    var refusal: qwen4.metal_weights.Refusal = .{};
    try testing.expectError(error.MetalNaxUnavailable, gpu_device.openMetalContext(a, &refusal));
    try testing.expectEqualStrings("qwen4 needs an M5 GPU (Metal 4 neural accelerators); this machine has Apple M3 Max", refusal.slice());
    refusal = .{};
    try testing.expectError(error.MetalNaxUnavailable, gpu_device.openDefaultDevice(&refusal));
    try testing.expect(std.mem.endsWith(u8, refusal.slice(), name));

    // An AMD GPU has a name too, but no route for a Metal pack.
    m3.matrix_accel = .none;
    m3.backend = .rdna4_hsa;
    gpu_device.host_test_gpu = m3;
    try testing.expectError(error.MetalNaxUnavailable, gpu_device.openMetalContext(a, null));

    m3.matrix_accel = .apple_nax;
    m3.backend = .metal;
    gpu_device.host_test_gpu = m3;
    try testing.expectError(error.HostTestWithoutGpu, gpu_device.openMetalContext(a, null));
}
