// SPDX-License-Identifier: Apache-2.0
//! The BF16 router of a test model in the form that the checkpoint and `MoeTensorBlock.router` hold.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");

/// `[experts, hidden]` from `by_hidden`, which lists the values of all experts for hidden element 0, then for 1, and
/// so on. Test models with pinned results draw their random weights in that order.
pub fn storedRouter(arena: *qs.Arena, experts: usize, hidden: usize, by_hidden: []const u16) !qwen4.model_weights.LinearTensor {
    try std.testing.expectEqual(experts * hidden, by_hidden.len);
    const router = try arena.allocTensor(&.{ @intCast(experts), @intCast(hidden) }, .bfloat16);
    const dst = router.hostSlice(u16).?;
    for (0..experts) |e| {
        for (0..hidden) |k| dst[e * hidden + k] = by_hidden[k * experts + e];
    }
    return .{ .bf16 = router };
}
