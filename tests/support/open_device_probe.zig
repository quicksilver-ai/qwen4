// SPDX-License-Identifier: Apache-2.0
//! Proof that `no_gpu_device.c` works (#107). `zig build test` runs this and expects exit code 86.
//! It opens a device the way a source scan does not see: through an alias, with the error swallowed.

const std = @import("std");
const qs = @import("quicksilver");

pub fn main() void {
    const open = qs.Context.initWithVTable;
    const vt = qs.backend.defaultVTableChecked() catch return;
    var ctx = open(std.heap.page_allocator, vt) catch return;
    ctx.deinit();
}
