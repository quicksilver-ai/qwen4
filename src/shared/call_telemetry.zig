// SPDX-License-Identifier: Apache-2.0
//! Per-op hot-path invocation telemetry & fail-closed call-count gate for `quicksilver-ai/qwen4`.
//!
//! Ensures every active KGDAG op records exact dispatch counts (not first-call-only booleans)
//! and provides a fail-closed gate that catches any silently bypassed or 0-call swap.

const std = @import("std");

pub const OpKind = enum(u8) {
    ple_gather,
    hc_mix,
    gdn_step,
    qsa_attn,
    kv_append,
    moe_router,
    moe_stage1,
    moe_stage2,
    lm_head,
    dflash2_ctx,
    dflash2_draft,
    sigtab_gate,
    q4_row_inv,
};

pub const NUM_OPS: usize = @intFromEnum(OpKind.q4_row_inv) + 1;

pub const CallTelemetry = struct {
    counts: [NUM_OPS]std.atomic.Value(u64) = initZero(),

    fn initZero() [NUM_OPS]std.atomic.Value(u64) {
        var arr: [NUM_OPS]std.atomic.Value(u64) = undefined;
        for (&arr) |*v| v.* = std.atomic.Value(u64).init(0);
        return arr;
    }

    pub fn record(self: *CallTelemetry, op: OpKind) void {
        _ = self.counts[@intFromEnum(op)].fetchAdd(1, .monotonic);
    }

    pub fn recordN(self: *CallTelemetry, op: OpKind, n: u64) void {
        _ = self.counts[@intFromEnum(op)].fetchAdd(n, .monotonic);
    }

    pub fn get(self: *const CallTelemetry, op: OpKind) u64 {
        return self.counts[@intFromEnum(op)].load(.monotonic);
    }

    pub fn total(self: *const CallTelemetry) u64 {
        var sum: u64 = 0;
        for (&self.counts) |*c| sum += c.load(.monotonic);
        return sum;
    }

    pub fn reset(self: *CallTelemetry) void {
        for (&self.counts) |*c| c.store(0, .monotonic);
    }

    /// Fail-closed verification that `op` was invoked at least `min_expected` times.
    pub fn requireAtLeast(self: *const CallTelemetry, op: OpKind, min_expected: u64) error{InsufficientHotPathCalls}!void {
        if (self.get(op) < min_expected) return error.InsufficientHotPathCalls;
    }
};

test "call_telemetry: atomic counting, total, reset, and fail-closed min-call gate" {
    const testing = std.testing;
    var t: CallTelemetry = .{};
    try testing.expectEqual(@as(u64, 0), t.total());
    try testing.expectError(error.InsufficientHotPathCalls, t.requireAtLeast(.kv_append, 1));

    t.record(.kv_append);
    t.recordN(.moe_router, 40);
    t.recordN(.q4_row_inv, 11);
    try testing.expectEqual(@as(u64, 1), t.get(.kv_append));
    try testing.expectEqual(@as(u64, 40), t.get(.moe_router));
    try testing.expectEqual(@as(u64, 52), t.total());
    try t.requireAtLeast(.kv_append, 1);
    try t.requireAtLeast(.moe_router, 40);
    try testing.expectError(error.InsufficientHotPathCalls, t.requireAtLeast(.moe_router, 41));

    t.reset();
    try testing.expectEqual(@as(u64, 0), t.total());
}
