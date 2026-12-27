// SPDX-License-Identifier: Apache-2.0
//! The only file in `src/` that opens a GPU device (#107). On macOS, `tests/support/no_gpu_device.c`
//! stops every host test that opens a Metal device in another way.
//!
//! `zig build test` sets `QWEN4_HOST_TEST` for its runs, so host tests can run beside GPU work. The
//! engine then behaves as on a machine without a usable GPU: `load_bytes` plans without a device
//! profile, and `open` gives a handle without an executor.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");

const Allocator = std.mem.Allocator;

/// Always false outside test builds, so the variable cannot turn off the GPU of a served engine.
fn isHostTest() bool {
    if (comptime !builtin.is_test) return false;
    return std.c.getenv("QWEN4_HOST_TEST") != null;
}

pub fn openMetalContext(allocator: Allocator) (qs.Error || error{MetalNaxUnavailable})!qs.Context {
    if (isHostTest()) return error.MetalNaxUnavailable;
    return qs.Context.init(allocator);
}

pub fn openRdnaContext(allocator: Allocator) error{RdnaHsaUnavailable}!qs.Context {
    if (isHostTest()) return error.RdnaHsaUnavailable;
    return qs.Context.initBackend(allocator, .rdna4_hsa) catch return error.RdnaHsaUnavailable;
}

/// The default device, for its profile only. Null if there is none.
pub fn openDefaultDevice() ?qs.Device {
    if (isHostTest()) return null;
    return qs.Device.initDefault() catch null;
}

/// The most memory that the device lets this process allocate; 0 if it is not known. A server
/// without a configured budget uses the same limit.
pub fn memoryLimitBytes(dev: qs.Device) u64 {
    const ledger = dev.ledger() catch return 0;
    return ledger.effectiveAllocLimitBytes();
}
