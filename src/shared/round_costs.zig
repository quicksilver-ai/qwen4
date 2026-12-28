//! The time of an MTP round by its number of drafts, as `quickdraft` needs it to choose the next number.
//!
//! The startup timing runs at a context of a few tokens. Served rounds (plain, `.draft`, and `.copy`)
//! correct it, in two groups, because sparse attention (from `denseTokens` on) adds a cost that the
//! startup rounds do not have. A number of drafts that was not served yet moves with the others, so it
//! is not chosen or avoided only because its time is old.

const std = @import("std");
const quickdraft = @import("quickdraft");

const RoundLadder = quickdraft.RoundLadder;
const MAX_ROWS = quickdraft.rounds.MAX_ROWS;
const MAX_DRAFTS = quickdraft.rounds.MAX_DRAFTS;

pub const Attention = enum { dense, sparse };

/// Builds a `RoundLadder` via `quickdraft.rounds.Timing.ladder()`, delegating `drafts[0]`
/// derivation (`copies[0] + max(min_k(drafts[k] - copies[k]), 0)`) and non-finite refusal to
/// `quickdraft` as single owner. Widths above `block` stay `+inf` so `quickdraft` never chooses
/// an unverified width.
pub fn buildLadder(
    plain: f32,
    copies: [MAX_ROWS]f32,
    drafts: [MAX_ROWS]f32,
    block: u32,
) ?RoundLadder {
    if (block > MAX_DRAFTS) return null;
    if (plain <= 0) return null;
    for (copies[0 .. block + 1]) |ms| if (ms <= 0) return null;
    for (drafts[1 .. block + 1]) |ms| if (ms <= 0) return null;

    var timing: quickdraft.rounds.Timing = .{
        .block = block,
        .plain = plain,
        .copies = copies,
        .drafts = drafts,
    };
    timing.cell = timing.cells();
    // `Timing.ladder()` validates all `MAX_ROWS` slots of `copies`; pad unserved widths `> block`
    // with `plain` only for the call, then restore `+inf` on the returned ladder.
    @memset(timing.copies[block + 1 ..], plain);
    var out = timing.ladder() orelse return null;
    @memset(out.copies[block + 1 ..], std.math.inf(f32));
    @memset(out.drafts[block + 1 ..], std.math.inf(f32));
    return out;
}

pub const RoundCosts = struct {
    /// A round counts this much less with each later round of its group.
    const KEEP: f32 = 0.97;
    /// Rounds of weight that hold the group at the startup timing, and one number of drafts at its group.
    const GROUP_WEIGHT: f32 = 2;
    const DEPTH_WEIGHT: f32 = 4;
    /// Limits of one round against the startup timing, so that a pause of the machine moves little.
    const LOWEST: f32 = 0.5;
    const HIGHEST: f32 = 1.5;

    /// Sums of (served ms - startup ms).
    /// `over[0]` is a plain step; `over[1..]` are drafted rounds; `copy_over[1..]` are `.copy` rounds.
    const Group = struct {
        over: [MAX_ROWS]f32 = @splat(0),
        rounds: [MAX_ROWS]f32 = @splat(0),
        copy_over: [MAX_ROWS]f32 = @splat(0),
        copy_rounds: [MAX_ROWS]f32 = @splat(0),
    };

    startup: RoundLadder,
    /// A ladder from the environment stays as given, for repeatable tests.
    pinned: bool = false,
    groups: std.EnumArray(Attention, Group) = .initFill(.{}),

    fn startupMs(self: *const RoundCosts, drafts: u32) f32 {
        return if (drafts == 0) self.startup.plain else self.startup.drafts[drafts];
    }

    fn decayGroup(group: *Group, block: u32) void {
        const lim: usize = @min(block, MAX_DRAFTS) + 1;
        for (0..lim) |k| {
            group.over[k] *= KEEP;
            group.rounds[k] *= KEEP;
            group.copy_over[k] *= KEEP;
            group.copy_rounds[k] *= KEEP;
        }
    }

    pub fn observe(self: *RoundCosts, attention: Attention, drafts: u32, ms: f32) void {
        if (self.pinned or drafts > self.startup.block or !std.math.isFinite(ms) or ms <= 0) return;
        const base = self.startupMs(drafts);
        if (!std.math.isFinite(base) or base <= 0) return;
        const group = self.groups.getPtr(attention);
        decayGroup(group, self.startup.block);
        group.over[drafts] += std.math.clamp(ms, base * LOWEST, base * HIGHEST) - base;
        group.rounds[drafts] += 1;
    }

    pub fn observeCopy(self: *RoundCosts, attention: Attention, drafts: u32, ms: f32) void {
        if (self.pinned or drafts == 0 or drafts > self.startup.block or !std.math.isFinite(ms) or ms <= 0) return;
        const base = self.startup.copies[drafts];
        if (!std.math.isFinite(base) or base <= 0) return;
        const group = self.groups.getPtr(attention);
        decayGroup(group, self.startup.block);
        group.copy_over[drafts] += std.math.clamp(ms, base * LOWEST, base * HIGHEST) - base;
        group.copy_rounds[drafts] += 1;
    }

    pub fn ladder(self: *const RoundCosts, attention: Attention) ?RoundLadder {
        if (self.pinned) return self.startup;
        const block = self.startup.block;
        if (block > MAX_DRAFTS) return null;
        const group = self.groups.getPtrConst(attention);
        var all_over: f32 = 0;
        var all_rounds: f32 = GROUP_WEIGHT;
        for (0..block + 1) |k| {
            all_over += group.over[k] + group.copy_over[k];
            all_rounds += group.rounds[k] + group.copy_rounds[k];
        }
        const shift = all_over / all_rounds;

        var plain: f32 = self.startup.plain;
        var copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
        var drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32));

        for (0..block + 1) |k| {
            if (k == 0) {
                const base = self.startup.plain;
                if (!std.math.isFinite(base) or base <= 0) return null;
                const over = (group.over[0] + DEPTH_WEIGHT * shift) / (group.rounds[0] + DEPTH_WEIGHT);
                const ms = @max(base + over, base * LOWEST);
                plain = ms;
                copies[0] = ms;
            } else {
                const d_base = self.startup.drafts[k];
                if (!std.math.isFinite(d_base) or d_base <= 0) return null;
                const d_over = (group.over[k] + DEPTH_WEIGHT * shift) / (group.rounds[k] + DEPTH_WEIGHT);
                drafts[k] = @max(d_base + d_over, d_base * LOWEST);

                const c_base = self.startup.copies[k];
                if (!std.math.isFinite(c_base) or c_base <= 0) return null;
                const c_over = (group.copy_over[k] + DEPTH_WEIGHT * shift) / (group.copy_rounds[k] + DEPTH_WEIGHT);
                copies[k] = @max(c_base + c_over, c_base * LOWEST);
            }
        }
        return buildLadder(plain, copies, drafts, block);
    }
};

const testing = std.testing;

fn testCosts() RoundCosts {
    var drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (drafts[1..7], [_]f32{ 8, 9.5, 11, 12.5, 14, 15.5 }) |*d, ms| d.* = ms;
    var copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (copies[0..7], [_]f32{ 6, 6.2, 6.5, 6.8, 7.1, 7.4, 7.7 }) |*c, ms| c.* = ms;
    return .{ .startup = buildLadder(6, copies, drafts, 6).? };
}

test "round_costs: without served rounds the startup timing is used" {
    const c = testCosts();
    // N4: `drafts[0]` comes from `quickdraft.rounds.Timing.ladder()`:
    // `copies[0] + max(min_k(drafts[k] - copies[k]), 0) = 6 + min(1.8, 3.0, ...) = 7.8`.
    try testing.expectApproxEqAbs(@as(f32, 7.8), c.startup.drafts[0], 1e-4);
    for (std.enums.values(Attention)) |a| {
        const l = c.ladder(a).?;
        try testing.expectEqual(c.startup.plain, l.plain);
        try testing.expectEqual(c.startup.drafts[0], l.drafts[0]);
        try testing.expectEqualSlices(f32, c.startup.copies[0..7], l.copies[0..7]);
        try testing.expectEqualSlices(f32, c.startup.drafts[1..7], l.drafts[1..7]);
        try testing.expect(std.math.isInf(l.drafts[7]) and std.math.isInf(l.copies[7]));
    }
}

test "round_costs: served rounds correct their own group, and depths that were not served move along" {
    var c = testCosts();
    for (0..200) |_| c.observe(.sparse, 3, 12);
    const sparse = c.ladder(.sparse).?;
    try testing.expectApproxEqAbs(@as(f32, 12), sparse.drafts[3], 0.05);
    try testing.expectApproxEqAbs(@as(f32, 16.5), sparse.drafts[6], 0.1);
    try testing.expectApproxEqAbs(@as(f32, 7), sparse.plain, 0.1);
    try testing.expectApproxEqAbs(@as(f32, 7.8), sparse.copies[3], 0.1);
    try testing.expectEqualSlices(f32, c.startup.drafts[1..7], c.ladder(.dense).?.drafts[1..7]);
    try testing.expectEqualSlices(f32, c.startup.copies[0..7], c.ladder(.dense).?.copies[0..7]);
}

test "round_costs: a wrong startup time of one depth is corrected by its own rounds" {
    var c = testCosts();
    c.startup.drafts[4] = 14;
    for (0..60) |_| {
        c.observe(.dense, 3, 11);
        c.observe(.dense, 4, 12.5);
    }
    const l = c.ladder(.dense).?;
    try testing.expectApproxEqAbs(@as(f32, 12.5), l.drafts[4], 0.25);
    try testing.expectApproxEqAbs(@as(f32, 11), l.drafts[3], 0.25);
}

test "round_costs: one long pause moves a time by less than 2 %, and bad values are ignored" {
    var c = testCosts();
    for (0..50) |_| c.observe(.dense, 3, 11);
    c.observe(.dense, 3, 5000);
    try testing.expect(c.ladder(.dense).?.drafts[3] < 11 * 1.02);
    const before = c;
    c.observe(.dense, 3, std.math.nan(f32));
    c.observe(.dense, 3, 0);
    c.observe(.dense, 7, 11);
    try testing.expectEqual(before, c);
}

test "round_costs: served .copy rounds update copies_ms in dense vs sparse separately and shift unserved copy depths" {
    var c = testCosts();
    for (0..200) |_| c.observeCopy(.sparse, 3, 7.8);
    const sparse = c.ladder(.sparse).?;
    try testing.expectApproxEqAbs(@as(f32, 7.8), sparse.copies[3], 0.05);
    // Unserved copy depth 5 (`startup = 7.4`) shifts with the `+1.0 ms` sparse group shift.
    try testing.expectApproxEqAbs(@as(f32, 8.4), sparse.copies[5], 0.1);
    // Plain and unserved draft depths also move with the sparse group shift.
    try testing.expectApproxEqAbs(@as(f32, 7.0), sparse.plain, 0.1);
    try testing.expectApproxEqAbs(@as(f32, 12.0), sparse.drafts[3], 0.1);
    // Dense group is untouched.
    try testing.expectEqual(c.startup, c.ladder(.dense).?);

    // Separate dense `.copy` observations move dense without disturbing sparse.
    for (0..200) |_| c.observeCopy(.dense, 2, 5.5);
    const dense = c.ladder(.dense).?;
    try testing.expectApproxEqAbs(@as(f32, 5.5), dense.copies[2], 0.05);
    try testing.expectApproxEqAbs(@as(f32, 6.7), dense.copies[6], 0.1);
    try testing.expectApproxEqAbs(@as(f32, 7.8), c.ladder(.sparse).?.copies[3], 0.05);
}

test "round_costs: extreme slow and fast .copy rounds are clamped to 0.5..1.5x startup time" {
    // One long pause moves a steady copy time by less than 2 %.
    {
        var c = testCosts();
        for (0..50) |_| c.observeCopy(.dense, 3, 6.8);
        c.observeCopy(.dense, 3, 5000);
        try testing.expect(c.ladder(.dense).?.copies[3] < 6.8 * 1.02);
    }
    // Sustained extreme slow copy rounds saturate at <= 1.5x startup.
    {
        var c = testCosts();
        for (0..300) |_| c.observeCopy(.dense, 3, 5000);
        const l = c.ladder(.dense).?;
        try testing.expect(l.copies[3] <= 6.8 * 1.5 + 1e-4);
        try testing.expect(l.copies[3] > 6.8 * 1.4);
    }
    // Sustained extreme fast copy rounds clamp at >= 0.5x startup.
    {
        var c = testCosts();
        for (0..300) |_| c.observeCopy(.dense, 3, 0.05);
        const l = c.ladder(.dense).?;
        try testing.expect(l.copies[3] >= 6.8 * 0.5 - 1e-4);
        try testing.expect(l.copies[3] < 6.8 * 0.6);
    }
}

test "round_costs: bad .copy observations (k==0, k>block, non-finite, non-positive) are ignored" {
    var c = testCosts();
    const before = c;
    c.observeCopy(.dense, 0, 6.0);
    c.observeCopy(.dense, 7, 8.0);
    c.observeCopy(.sparse, 3, std.math.nan(f32));
    c.observeCopy(.sparse, 3, std.math.inf(f32));
    c.observeCopy(.sparse, 3, 0);
    c.observeCopy(.sparse, 3, -3.5);
    try testing.expectEqual(before, c);
}

test "round_costs: a pinned ladder never changes for drafted or .copy observations" {
    var c = testCosts();
    c.pinned = true;
    for (0..50) |_| {
        c.observe(.sparse, 2, 14);
        c.observeCopy(.sparse, 2, 10);
    }
    try testing.expectEqual(c.startup, c.ladder(.sparse).?);
}

test "round_costs: N4 non-finite refusal via quickdraft Timing.ladder and consistent drafts[0]" {
    var drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (drafts[1..5], [_]f32{ 8, 9.5, 11, 12.5 }) |*d, ms| d.* = ms;
    var copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (copies[0..5], [_]f32{ 6, 6.2, 6.5, 6.8, 7.1 }) |*c, ms| c.* = ms;

    // Valid ladder delegates `drafts[0]` to `quickdraft.rounds.Timing.ladder()`.
    const ok = buildLadder(6, copies, drafts, 4).?;
    try testing.expectApproxEqAbs(@as(f32, 7.8), ok.drafts[0], 1e-4);
    try testing.expect(std.math.isInf(ok.copies[5]) and std.math.isInf(ok.drafts[5]));

    // Non-finite `copies[k]` is refused.
    var bad_copy_nan = copies;
    bad_copy_nan[2] = std.math.nan(f32);
    try testing.expect(buildLadder(6, bad_copy_nan, drafts, 4) == null);

    var bad_copy_inf = copies;
    bad_copy_inf[3] = std.math.inf(f32);
    try testing.expect(buildLadder(6, bad_copy_inf, drafts, 4) == null);

    // Non-finite `drafts[k]` or `plain` is refused.
    var bad_draft = drafts;
    bad_draft[4] = std.math.nan(f32);
    try testing.expect(buildLadder(6, copies, bad_draft, 4) == null);
    try testing.expect(buildLadder(std.math.inf(f32), copies, drafts, 4) == null);

    // `RoundCosts.ladder()` also refuses a non-finite startup copy slot.
    var bad_costs = testCosts();
    bad_costs.startup.copies[2] = std.math.inf(f32);
    try testing.expect(bad_costs.ladder(.dense) == null);

    // When copies become slower than drafts at one depth, `drafts[0]` clamps drafter delta at >= 0
    // via `quickdraft.rounds.Timing.ladder()`.
    var fast_draft_costs = testCosts();
    for (0..200) |_| fast_draft_costs.observeCopy(.dense, 1, 9.0);
    const updated = fast_draft_costs.ladder(.dense).?;
    var min_delta: f32 = std.math.inf(f32);
    for (1..updated.block + 1) |k| min_delta = @min(min_delta, updated.drafts[k] - updated.copies[k]);
    try testing.expectApproxEqAbs(updated.copies[0] + @max(min_delta, 0), updated.drafts[0], 1e-4);
}
