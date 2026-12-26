// SPDX-License-Identifier: Apache-2.0
//! TEMPORARY copy of quickcache `turn_snapshot.zig` (quicksilver#1774). Delete this file when the
//! quicksilver pin has it, and use `qs.kv.TurnSnapshot`.

const std = @import("std");
const qs = @import("quicksilver");
const Allocator = std.mem.Allocator;

pub const Error = qs.kv.Error;

pub const TurnSnapshot = struct {
    allocator: Allocator,
    state: State = .empty,
    slot: u32 = 0,
    key: u64 = 0,
    checkpoint: qs.kv.RecurrentCheckpoint = .{ .token_pos = 0, .state_handle = 0 },
    tokens: std.ArrayList(u32) = .empty,
    last_handle: u64 = 0,

    pub const State = enum { empty, capturing, in_use, kept };

    pub const Hit = struct {
        slot: u32,
        point: qs.kv.RestorePoint,
    };

    pub fn init(allocator: Allocator) TurnSnapshot {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *TurnSnapshot) void {
        self.tokens.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn capturePoint(prompt_len: u32, history_len: u32) u32 {
        if (history_len > 0 and history_len < prompt_len) return history_len;
        return prompt_len -| 1;
    }

    pub fn take(self: *TurnSnapshot, prompt: []const u32, key: u64) ?Hit {
        if (self.state != .kept or key != self.key) return null;
        const kept = self.tokens.items;
        if (prompt.len <= kept.len or !std.mem.eql(u32, prompt[0..kept.len], kept)) return null;
        const point = qs.kv.restorePoint(.hybrid, self.checkpoint.token_pos, &.{self.checkpoint});
        if (point.token_pos == 0) return null;
        self.state = .in_use;
        return .{ .slot = self.slot, .point = point };
    }

    pub fn keptSlot(self: *const TurnSnapshot) ?u32 {
        return if (self.state == .kept) self.slot else null;
    }

    pub fn beginCapture(self: *TurnSnapshot, slot: u32, key: u64, prefix: []const u32) Error!u64 {
        self.invalidate();
        const len = std.math.cast(u32, prefix.len) orelse return Error.SequenceTooLong;
        if (len == 0) return Error.InvalidArgument;
        self.tokens.ensureTotalCapacityPrecise(self.allocator, len) catch return Error.OutOfMemory;
        self.tokens.appendSliceAssumeCapacity(prefix);
        self.last_handle += 1;
        self.slot = slot;
        self.key = key;
        self.checkpoint = .{ .token_pos = len, .state_handle = self.last_handle };
        self.state = .capturing;
        return self.last_handle;
    }

    pub fn finishCapture(self: *TurnSnapshot, handle: u64) Error!void {
        if (self.state != .capturing) return Error.InvalidState;
        if (handle != self.checkpoint.state_handle) return Error.StaleHandle;
        self.state = .in_use;
    }

    pub fn release(self: *TurnSnapshot, slot: u32, keep: bool) bool {
        if (self.state == .empty or self.slot != slot) return false;
        if (!keep or self.state != .in_use) {
            self.invalidate();
            return false;
        }
        self.state = .kept;
        return true;
    }

    pub fn evict(self: *TurnSnapshot, slot: u32) void {
        if (self.state != .empty and self.slot == slot) self.invalidate();
    }

    pub fn invalidate(self: *TurnSnapshot) void {
        self.state = .empty;
        self.checkpoint = .{ .token_pos = 0, .state_handle = 0 };
        self.tokens.clearRetainingCapacity();
    }

    pub fn hostBytes(self: *const TurnSnapshot) usize {
        return self.tokens.capacity * @sizeOf(u32);
    }

    pub fn trim(self: *TurnSnapshot) usize {
        const freed = self.hostBytes();
        self.invalidate();
        self.tokens.clearAndFree(self.allocator);
        return freed;
    }
};
