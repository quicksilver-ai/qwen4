// SPDX-License-Identifier: Apache-2.0
//! The only file in `src/` that opens a GPU device (#107). On macOS, `tests/support/no_gpu_device.c`
//! stops every host test that opens a Metal device in another way.
//!
//! `zig build test` sets `QWEN4_HOST_TEST` for its runs, so host tests can run beside GPU work. Only
//! there does the engine work without a GPU: `load_bytes` plans without a device profile, and `open`
//! gives a handle without an executor. Everywhere else a Metal pack needs a GPU with neural
//! accelerators, and `load_bytes` and `open` refuse any other GPU by name.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const Refusal = @import("metal_weights.zig").Refusal;

const Allocator = std.mem.Allocator;

pub const needs_gpu = "qwen4 needs an M5 GPU (Metal 4 neural accelerators)";

/// The GPU that a host test pretends to have, to test how it is judged. It cannot be opened.
pub var host_test_gpu: ?qs.DeviceInfo = null;

/// Always false outside test builds, so the variable cannot turn off the GPU of a served engine.
fn isHostTest() bool {
    if (comptime !builtin.is_test) return false;
    return std.c.getenv("QWEN4_HOST_TEST") != null;
}

/// True only in a host test that pretends no GPU: a handle without an executor is allowed.
pub fn isHostTestWithoutGpu() bool {
    return isHostTest() and host_test_gpu == null;
}

/// Every kernel of the Metal routes needs the neural accelerators of the GPU.
fn requireAccelerators(info: *const qs.DeviceInfo, refusal_out: ?*Refusal) error{MetalNaxUnavailable}!void {
    if (info.backend == .metal and info.supportsNax()) return;
    Refusal.setOpt(refusal_out, needs_gpu ++ "; this machine has {s}", .{if (info.name().len > 0) info.name() else "another GPU"});
    return error.MetalNaxUnavailable;
}

pub fn openMetalContext(allocator: Allocator, refusal_out: ?*Refusal) (qs.Error || error{ MetalNaxUnavailable, HostTestWithoutGpu })!qs.Context {
    if (isHostTest()) {
        if (host_test_gpu) |*info| try requireAccelerators(info, refusal_out);
        return error.HostTestWithoutGpu;
    }
    var ctx = try qs.Context.init(allocator);
    errdefer ctx.deinit();
    try requireAccelerators(&ctx.dev.info, refusal_out);
    return ctx;
}

pub fn openRdnaContext(allocator: Allocator) error{RdnaHsaUnavailable}!qs.Context {
    if (isHostTest()) return error.RdnaHsaUnavailable;
    return qs.Context.initBackend(allocator, .rdna4_hsa) catch return error.RdnaHsaUnavailable;
}

/// The default device of a Metal route, for its profile only. Null if there is none.
pub fn openDefaultDevice(refusal_out: ?*Refusal) error{MetalNaxUnavailable}!?qs.Device {
    if (isHostTest()) {
        if (host_test_gpu) |*info| try requireAccelerators(info, refusal_out);
        return null;
    }
    var dev = qs.Device.initDefault() catch return null;
    errdefer dev.deinit();
    try requireAccelerators(&dev.info, refusal_out);
    return dev;
}

/// The most memory that the device lets this process allocate; 0 if it is not known. A server
/// without a configured budget uses the same limit.
pub fn memoryLimitBytes(dev: qs.Device) u64 {
    const ledger = dev.ledger() catch return 0;
    return ledger.effectiveAllocLimitBytes();
}
