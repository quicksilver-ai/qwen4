// SPDX-License-Identifier: Apache-2.0
//! The one place where token ids written by a GPU output layer or drafter reach the host.
//!
//! An output-layer kernel marks a row with a NaN or infinite logit by an id outside `0..vocab_size`
//! (`VOCAB` in the exact second pass of the 2-bit head). Such an id is not a token.

const std = @import("std");

pub const Error = error{NonFiniteLogits};

/// The id of an unused Top-K slot: the masks left fewer than K tokens.
pub const EMPTY_TOPK_SLOT: i32 = std.math.maxInt(i32);

/// Refuses `ids` when one of them is not a token.
pub fn check(ids: []const i32, vocab_size: u32) Error!void {
    for (ids) |id| {
        if (id < 0 or id >= vocab_size) return error.NonFiniteLogits;
    }
}

/// Copies checked `ids` into `out`. `out` is unchanged after an error.
pub fn read(ids: []const i32, vocab_size: u32, out: []u32) Error!void {
    try check(ids, vocab_size);
    for (ids, out[0..ids.len]) |id, *o| o.* = @intCast(id);
}

/// Copies checked Top-K `ids` into `out`; an empty slot stays `EMPTY_TOPK_SLOT`.
pub fn readTopK(ids: []const i32, vocab_size: u32, out: []i32) Error!void {
    for (ids) |id| {
        if (id != EMPTY_TOPK_SLOT) try check(&.{id}, vocab_size);
    }
    @memcpy(out[0..ids.len], ids);
}

test "gpu_token_ids: an id outside the vocabulary is NonFiniteLogits and leaves the output unchanged" {
    const testing = std.testing;
    var out = [_]u32{ 7, 7 };
    try read(&.{ 0, 99 }, 100, &out);
    try testing.expectEqualSlices(u32, &.{ 0, 99 }, &out);
    for ([_]i32{ 100, 101, -1, EMPTY_TOPK_SLOT }) |bad| {
        try testing.expectError(error.NonFiniteLogits, read(&.{ 5, bad }, 100, &out));
        try testing.expectEqualSlices(u32, &.{ 0, 99 }, &out);
    }

    var topk = [_]i32{ 7, 7 };
    try readTopK(&.{ 99, EMPTY_TOPK_SLOT }, 100, &topk);
    try testing.expectEqualSlices(i32, &.{ 99, EMPTY_TOPK_SLOT }, &topk);
    try testing.expectError(error.NonFiniteLogits, readTopK(&.{ 5, 100 }, 100, &topk));
}
