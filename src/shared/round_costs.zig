//! The time of an MTP round by its number of drafts, as `quickdraft` needs it to choose the next number.
//!
//! The startup timing runs at a context of a few tokens. Served rounds correct it, in two groups, because
//! sparse attention (from `denseTokens` on) adds a cost that the startup rounds do not have. A number of drafts
//! that was not served yet moves with the others, so it is not chosen or avoided only because its time is old.

const std = @import("std");
const quickdraft = @import("quickdraft");

const RoundLadder = quickdraft.RoundLadder;
const MAX_ROWS = quickdraft.rounds.MAX_ROWS;

pub const Attention = enum { dense, sparse };

pub const RoundCosts = struct {
    /// A round counts this much less with each later round of its group.
    const KEEP: f32 = 0.97;
    /// Rounds of weight that hold the group at the startup timing, and one number of drafts at its group.
    const GROUP_WEIGHT: f32 = 2;
    const DEPTH_WEIGHT: f32 = 4;
    /// Limits of one round against the startup timing, so that a pause of the machine moves little.
    const LOWEST: f32 = 0.5;
    const HIGHEST: f32 = 1.5;

    /// Sums of (served ms - startup ms). Index = number of drafts, 0 = a plain step.
    const Group = struct {
        over: [MAX_ROWS]f32 = @splat(0),
        rounds: [MAX_ROWS]f32 = @splat(0),
    };

    startup: RoundLadder,
    /// A ladder from the environment stays as given, for repeatable tests.
    pinned: bool = false,
    groups: std.EnumArray(Attention, Group) = .initFill(.{}),

    fn startupMs(self: *const RoundCosts, drafts: u32) f32 {
        return if (drafts == 0) self.startup.plain else self.startup.drafts[drafts];
    }

    pub fn observe(self: *RoundCosts, attention: Attention, drafts: u32, ms: f32) void {
        if (self.pinned or drafts > self.startup.block or !std.math.isFinite(ms) or ms <= 0) return;
        const group = self.groups.getPtr(attention);
        for (&group.over, &group.rounds) |*over, *rounds| {
            over.* *= KEEP;
            rounds.* *= KEEP;
        }
        const base = self.startupMs(drafts);
        group.over[drafts] += std.math.clamp(ms, base * LOWEST, base * HIGHEST) - base;
        group.rounds[drafts] += 1;
    }

    pub fn ladder(self: *const RoundCosts, attention: Attention) RoundLadder {
        var out = self.startup;
        if (self.pinned) return out;
        const group = self.groups.getPtrConst(attention);
        var all_over: f32 = 0;
        var all_rounds: f32 = GROUP_WEIGHT;
        for (group.over, group.rounds) |over, rounds| {
            all_over += over;
            all_rounds += rounds;
        }
        const shift = all_over / all_rounds;
        for (0..self.startup.block + 1) |k| {
            const base = self.startupMs(@intCast(k));
            const over = (group.over[k] + DEPTH_WEIGHT * shift) / (group.rounds[k] + DEPTH_WEIGHT);
            const ms = @max(base + over, base * LOWEST);
            if (k == 0) {
                out.plain = ms;
                out.copies[0] = ms;
            } else {
                out.drafts[k] = ms;
            }
        }
        return out;
    }
};

const testing = std.testing;

fn testCosts() RoundCosts {
    var drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (drafts[0..7], [_]f32{ 8, 8, 9.5, 11, 12.5, 14, 15.5 }) |*d, ms| d.* = ms;
    var copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    copies[0] = 6;
    return .{ .startup = .{ .plain = 6, .copies = copies, .drafts = drafts, .block = 6 } };
}

test "round_costs: without served rounds the startup timing is used" {
    const c = testCosts();
    for (std.enums.values(Attention)) |a| {
        const l = c.ladder(a);
        try testing.expectEqual(c.startup.plain, l.plain);
        try testing.expectEqualSlices(f32, c.startup.drafts[1..7], l.drafts[1..7]);
        try testing.expect(std.math.isInf(l.drafts[7]) and std.math.isInf(l.copies[1]));
    }
}

test "round_costs: served rounds correct their own group, and depths that were not served move along" {
    var c = testCosts();
    for (0..200) |_| c.observe(.sparse, 3, 12);
    const sparse = c.ladder(.sparse);
    try testing.expectApproxEqAbs(@as(f32, 12), sparse.drafts[3], 0.05);
    try testing.expectApproxEqAbs(@as(f32, 16.5), sparse.drafts[6], 0.1);
    try testing.expectApproxEqAbs(@as(f32, 7), sparse.plain, 0.1);
    try testing.expectEqualSlices(f32, c.startup.drafts[1..7], c.ladder(.dense).drafts[1..7]);
}

test "round_costs: a wrong startup time of one depth is corrected by its own rounds" {
    var c = testCosts();
    c.startup.drafts[4] = 14;
    for (0..60) |_| {
        c.observe(.dense, 3, 11);
        c.observe(.dense, 4, 12.5);
    }
    const l = c.ladder(.dense);
    try testing.expectApproxEqAbs(@as(f32, 12.5), l.drafts[4], 0.25);
    try testing.expectApproxEqAbs(@as(f32, 11), l.drafts[3], 0.25);
}

test "round_costs: one long pause moves a time by less than 2 %, and bad values are ignored" {
    var c = testCosts();
    for (0..50) |_| c.observe(.dense, 3, 11);
    c.observe(.dense, 3, 5000);
    try testing.expect(c.ladder(.dense).drafts[3] < 11 * 1.02);
    const before = c;
    c.observe(.dense, 3, std.math.nan(f32));
    c.observe(.dense, 3, 0);
    c.observe(.dense, 7, 11);
    try testing.expectEqual(before, c);
}

test "round_costs: a pinned ladder never changes" {
    var c = testCosts();
    c.pinned = true;
    for (0..50) |_| c.observe(.sparse, 2, 14);
    try testing.expectEqual(c.startup, c.ladder(.sparse));
}
