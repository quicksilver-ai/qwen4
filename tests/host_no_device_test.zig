// SPDX-License-Identifier: Apache-2.0
//! In a host test the engine finds no GPU device (#107). `tests/support/no_gpu_device.c` stops every
//! host test that opens one without `src/shared/gpu_device.zig`.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");

const a = testing.allocator;

test "the engine refuses every device in a host test" {
    try testing.expectError(error.MetalNaxUnavailable, qwen4.gpu_device.openMetalContext(a));
    try testing.expectError(error.RdnaHsaUnavailable, qwen4.gpu_device.openRdnaContext(a));
    try testing.expect(qwen4.gpu_device.openDefaultDevice() == null);
}
