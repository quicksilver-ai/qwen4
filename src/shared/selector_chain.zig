// SPDX-License-Identifier: Apache-2.0
//! The DFlash2 candidate selector for a straight chain of drafts, on the CPU (#447).
//!
//! The drafter proposes a few candidates for each position, each with its logit. The selector adds how well a candidate follows the
//! token before it: the sum over the rank of `predecessor[prev] * hidden * successor[candidate]`. The formula and its BF16 rounding
//! are those of `Dflash2EdgesProbsCore` in turbonax. A chain keeps one candidate per position, so it scores only what can follow that
//! one. That is the chain `spec_tree.expandBestFirstTree` gives with one child per node and no cost limit.

const std = @import("std");

pub const RANK: usize = 256;
const LANES = 32;
const F = @Vector(LANES, f32);
const U = @Vector(LANES, u32);

/// Both codebooks: one row of `RANK` BF16 values for each token.
pub const Codebooks = struct {
    predecessor: []const u16,
    successor: []const u16,

    fn row(book: []const u16, token: u32) error{InvalidToken}!*const [RANK]u16 {
        const start = @as(usize, token) * RANK;
        if (start + RANK > book.len) return error.InvalidToken;
        return book[start..][0..RANK];
    }
};

fn load(bits: *const [LANES]u16) F {
    return @bitCast(@as(U, @as(@Vector(LANES, u16), bits.*)) << @splat(16));
}

/// The nearest BF16 value, ties to even.
fn roundBf16(v: F) F {
    const bits: U = @bitCast(v);
    const odd = (bits >> @splat(16)) & @as(U, @splat(1));
    const rounded = (bits +% @as(U, @splat(0x7FFF)) +% odd) & @as(U, @splat(0xFFFF_0000));
    return @select(f32, v == v, @as(F, @bitCast(rounded)), v);
}

/// Picks one token for each position. `candidates` and `logits` have `top_k` entries per position; an entry with a negative id is
/// empty. `hidden` has `RANK` values per position. Of two equal scores the first candidate wins. A position without a finite score is
/// an error: its logits are finite, so the selector is broken, and fewer drafts would hide that.
pub fn pick(
    books: Codebooks,
    anchor: u32,
    candidates: []const i32,
    logits: []const f32,
    hidden: []const f32,
    top_k: usize,
    out: []u32,
) error{ InvalidToken, NonFiniteScore }!void {
    std.debug.assert(candidates.len >= out.len * top_k and logits.len >= out.len * top_k and hidden.len >= out.len * RANK);
    var prev = anchor;
    for (out, 0..) |*token, t| {
        const before = try Codebooks.row(books.predecessor, prev);
        const h = hidden[t * RANK ..][0..RANK];
        var weight: [RANK / LANES]F = undefined;
        for (&weight, 0..) |*w, i| {
            const at = i * LANES;
            w.* = roundBf16(load(before[at..][0..LANES]) * roundBf16(h[at..][0..LANES].*));
        }

        var best: ?u32 = null;
        var best_score = -std.math.inf(f32);
        for (candidates[t * top_k ..][0..top_k], logits[t * top_k ..][0..top_k]) |id, logit| {
            if (id < 0) continue;
            const after = try Codebooks.row(books.successor, @intCast(id));
            var sum: F = @splat(0);
            for (weight, 0..) |w, i| sum += w * load(after[i * LANES ..][0..LANES]);
            const score = logit + @reduce(.Add, sum);
            if (!std.math.isFinite(score) or score <= best_score) continue;
            best = @intCast(id);
            best_score = score;
        }
        token.* = best orelse return error.NonFiniteScore;
        prev = token.*;
    }
}

const testing = std.testing;
const spec_tree = @import("spec_tree.zig");

fn bf16(v: f32) u16 {
    return @intCast(@as(u32, @bitCast(roundBf16(@splat(v))[0])) >> 16);
}

fn scalar(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "selector chain: BF16 rounding is to nearest, ties to even" {
    try testing.expectEqual(@as(u16, 0x3F80), bf16(1.0));
    try testing.expectEqual(@as(u16, 0x3F80), bf16(@bitCast(@as(u32, 0x3F80_8000))));
    try testing.expectEqual(@as(u16, 0x3F82), bf16(@bitCast(@as(u32, 0x3F81_8000))));
    try testing.expectEqual(@as(u16, 0x3F81), bf16(@bitCast(@as(u32, 0x3F80_8001))));
    try testing.expectEqual(@as(u16, 0xBF80), bf16(-1.0));
    try testing.expect(std.math.isNan(roundBf16(@splat(std.math.nan(f32)))[0]));
}

test "selector chain (#447): the chain is the tree of the Metal formula with one child per node" {
    const a = testing.allocator;
    const vocab = 97;
    const k = 16;
    const n = 7;
    const pred = try a.alloc(u16, vocab * RANK);
    defer a.free(pred);
    const succ = try a.alloc(u16, vocab * RANK);
    defer a.free(succ);
    var prng = std.Random.DefaultPrng.init(447);
    const rng = prng.random();

    var differs_from_argmax: u32 = 0;
    for (0..50) |_| {
        for (pred) |*v| v.* = bf16(rng.floatNorm(f32) * 0.4);
        for (succ) |*v| v.* = bf16(rng.floatNorm(f32) * 0.4);
        var hidden: [n * RANK]f32 = undefined;
        for (&hidden) |*v| v.* = rng.floatNorm(f32) * 0.5;
        var cands: [n * k]i32 = undefined;
        var logits: [n * k]f32 = undefined;
        for (0..n) |t| {
            var ids: [vocab]i32 = undefined;
            for (&ids, 0..) |*id, i| id.* = @intCast(i);
            rng.shuffle(i32, &ids);
            @memcpy(cands[t * k ..][0..k], ids[0..k]);
            var logit: f32 = 20;
            for (logits[t * k ..][0..k]) |*l| {
                l.* = logit;
                logit -= rng.float(f32);
            }
        }
        const anchor = rng.uintLessThan(u32, vocab);

        // Every pair, one value at a time, as the kernel does it.
        var probs: [n * k * k]f32 = @splat(0);
        for (0..n) |t| for (0..if (t == 0) 1 else k) |i| {
            const prev: usize = if (t == 0) anchor else @intCast(cands[(t - 1) * k + i]);
            var scores: [k]f32 = undefined;
            for (&scores, 0..) |*s, j| {
                const cand: usize = @intCast(cands[t * k + j]);
                var lanes: [LANES]f32 = @splat(0);
                for (0..RANK) |r| {
                    const ph = scalar(bf16(scalar(pred[prev * RANK + r]) * scalar(bf16(hidden[t * RANK + r]))));
                    lanes[r % LANES] += ph * scalar(succ[cand * RANK + r]);
                }
                var edge: f32 = 0;
                for (lanes) |l| edge += l;
                s.* = logits[t * k + j] + edge;
            }
            const max = std.mem.max(f32, &scores);
            var sum: f32 = 0;
            for (scores) |s| sum += @exp(s - max);
            for (scores, 0..) |s, j| probs[(t * k + i) * k + j] = @exp(s - max) / sum;
        };
        const tree = spec_tree.expandBestFirstTree(anchor, &cands, &probs, n, k, .{ .max_nodes = n + 1, .max_children = 1, .step_cost_ms = 0 }, .{}, &.{});
        try testing.expect(tree.isLinearChain());

        var chain: [n]u32 = undefined;
        try pick(.{ .predecessor = pred, .successor = succ }, anchor, &cands, &logits, &hidden, k, &chain);
        try testing.expectEqualSlices(u32, tree.tokens[1..tree.len], &chain);
        for (chain, 0..) |token, t| {
            if (token != @as(u32, @intCast(cands[t * k]))) differs_from_argmax += 1;
        }
    }
    // Otherwise the test would also pass without the pair scores.
    try testing.expect(differs_from_argmax > 50);
}

test "selector chain: empty candidates are skipped, and a token outside the codebook or a broken selector is refused" {
    const book: [2 * RANK]u16 = @splat(0);
    const books: Codebooks = .{ .predecessor = &book, .successor = &book };
    const hidden: [2 * RANK]f32 = @splat(0);
    const none = -std.math.inf(f32);
    var out: [2]u32 = undefined;

    try pick(books, 0, &.{ 1, 0, 0, -1 }, &.{ 2, 2, 1, none }, &hidden, 2, &out);
    try testing.expectEqualSlices(u32, &.{ 1, 0 }, &out);
    try testing.expectError(error.NonFiniteScore, pick(books, 0, &.{ 1, 0, -1, -1 }, &.{ 2, 1, none, none }, &hidden, 2, &out));
    // The logits are fine, but the projection of the first or the second position is not.
    for (0..2) |t| {
        var broken = hidden;
        broken[t * RANK + 3] = std.math.nan(f32);
        try testing.expectError(error.NonFiniteScore, pick(books, 0, &.{ 1, 0, 0, 1 }, &.{ 2, 1, 2, 1 }, &broken, 2, &out));
    }
    try testing.expectError(error.InvalidToken, pick(books, 2, &.{ 1, 0, 0, 1 }, &.{ 2, 1, 2, 1 }, &hidden, 2, &out));
    try testing.expectError(error.InvalidToken, pick(books, 0, &.{ 2, 0, 0, 1 }, &.{ 2, 1, 2, 1 }, &hidden, 2, &out));
}
