// SPDX-License-Identifier: Apache-2.0
//! Cleanup of a resource that is held in an optional: `qs.Buffer`, `MtpDrafter` and the like are plain
//! values, so a second copy with its own `errdefer` frees the resource twice. Create the resource directly
//! in the optional, and let one `errdefer deinitOpt` own it.

const std = @import("std");

/// Frees the value in `slot`, if there is one, and empties `slot`, so that a second call does nothing.
pub fn deinitOpt(comptime T: type, slot: *?T) void {
    if (slot.*) |*v| v.deinit();
    slot.* = null;
}

test "owned: deinitOpt frees once" {
    const Counter = struct {
        deinits: *u32,

        fn deinit(self: *@This()) void {
            self.deinits.* += 1;
        }
    };
    var n: u32 = 0;
    var slot: ?Counter = .{ .deinits = &n };
    deinitOpt(Counter, &slot);
    deinitOpt(Counter, &slot);
    try std.testing.expectEqual(@as(u32, 1), n);
}
