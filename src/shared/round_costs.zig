//! The time of an MTP round by its number of drafts, as `quickdraft` needs it to choose the next number.
//!
//! The startup timing runs at a context of a few tokens. Served rounds (plain, `.draft`, and `.copy`)
//! correct it, in two groups, because sparse attention (from `denseTokens` on) adds a cost that the
//! startup rounds do not have. A number of drafts that was not served yet moves with the others, so it
//! is not chosen or avoided only because its time is old. A plain step does not move with them: with a
//! cached PLE table a round with drafts can take twice its startup time while a plain step keeps its own.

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
    /// A round counts this much less with each later round of its kind (plain, or with drafts), and with each
    /// round of the other kind. The second is slow: a request that decodes plainly must remember what drafts cost.
    const KEEP: f32 = 0.97;
    const KEEP_OTHER: f32 = 0.997;
    /// Rounds of weight that hold the group at the startup timing, and one number of drafts at its group.
    const GROUP_WEIGHT: f32 = 2;
    const DEPTH_WEIGHT: f32 = 4;
    /// Limits of one round against the time it has now, so that a pause of the machine moves little.
    const LOWEST: f32 = 0.5;
    const HIGHEST: f32 = 1.5;

    /// Sums of (served ms - startup ms).
    /// `over[0]` is a plain step; `over[1..]` are drafted rounds; `copy_over[1..]` are `.copy` rounds.
    const Group = struct {
        over: [MAX_ROWS]f32 = @splat(0),
        rounds: [MAX_ROWS]f32 = @splat(0),
        copy_over: [MAX_ROWS]f32 = @splat(0),
        copy_rounds: [MAX_ROWS]f32 = @splat(0),

        fn fade(self: *Group, block: u32, plain_step: bool) void {
            const plain_keep = if (plain_step) KEEP else KEEP_OTHER;
            const draft_keep = if (plain_step) KEEP_OTHER else KEEP;
            self.over[0] *= plain_keep;
            self.rounds[0] *= plain_keep;
            for (1..@min(block, MAX_DRAFTS) + 1) |k| {
                self.over[k] *= draft_keep;
                self.rounds[k] *= draft_keep;
                self.copy_over[k] *= draft_keep;
                self.copy_rounds[k] *= draft_keep;
            }
        }

        /// Only plain steps count. If this makes plain look too cheap, it is served and corrects itself.
        /// A plain step that looks too dear would never be served again.
        fn plainOver(self: *const Group) f32 {
            return self.over[0] / (self.rounds[0] + GROUP_WEIGHT);
        }

        /// What the rounds with drafts have in common. Before the first one it is what plain steps show.
        fn draftShift(self: *const Group, block: u32) f32 {
            var over = GROUP_WEIGHT * self.plainOver();
            var rounds = GROUP_WEIGHT;
            for (1..@min(block, MAX_DRAFTS) + 1) |k| {
                over += self.over[k] + self.copy_over[k];
                rounds += self.rounds[k] + self.copy_rounds[k];
            }
            return over / rounds;
        }

        fn draftOver(self: *const Group, block: u32, k: usize) f32 {
            return (self.over[k] + DEPTH_WEIGHT * self.draftShift(block)) / (self.rounds[k] + DEPTH_WEIGHT);
        }

        fn copyOver(self: *const Group, block: u32, k: usize) f32 {
            return (self.copy_over[k] + DEPTH_WEIGHT * self.draftShift(block)) / (self.copy_rounds[k] + DEPTH_WEIGHT);
        }
    };

    startup: RoundLadder,
    /// A ladder from the environment stays as given, for repeatable tests.
    pinned: bool = false,
    groups: std.EnumArray(Attention, Group) = .initFill(.{}),

    fn startupMs(self: *const RoundCosts, drafts: u32) f32 {
        return if (drafts == 0) self.startup.plain else self.startup.drafts[drafts];
    }

    fn timeNow(base: f32, over: f32) f32 {
        return @max(base + over, base * LOWEST);
    }

    pub fn observe(self: *RoundCosts, attention: Attention, drafts: u32, ms: f32) void {
        if (self.pinned or drafts > self.startup.block or !std.math.isFinite(ms) or ms <= 0) return;
        const base = self.startupMs(drafts);
        if (!std.math.isFinite(base) or base <= 0) return;
        const group = self.groups.getPtr(attention);
        const now = timeNow(base, if (drafts == 0) group.plainOver() else group.draftOver(self.startup.block, drafts));
        group.fade(self.startup.block, drafts == 0);
        group.over[drafts] += std.math.clamp(ms, now * LOWEST, now * HIGHEST) - base;
        group.rounds[drafts] += 1;
    }

    pub fn observeCopy(self: *RoundCosts, attention: Attention, drafts: u32, ms: f32) void {
        if (self.pinned or drafts == 0 or drafts > self.startup.block or !std.math.isFinite(ms) or ms <= 0) return;
        const base = self.startup.copies[drafts];
        if (!std.math.isFinite(base) or base <= 0) return;
        const group = self.groups.getPtr(attention);
        const now = timeNow(base, group.copyOver(self.startup.block, drafts));
        group.fade(self.startup.block, false);
        group.copy_over[drafts] += std.math.clamp(ms, now * LOWEST, now * HIGHEST) - base;
        group.copy_rounds[drafts] += 1;
    }

    pub fn ladder(self: *const RoundCosts, attention: Attention) ?RoundLadder {
        if (self.pinned) return self.startup;
        const block = self.startup.block;
        if (block > MAX_DRAFTS) return null;
        const group = self.groups.getPtrConst(attention);
        const p_base = self.startup.plain;
        if (!std.math.isFinite(p_base) or p_base <= 0) return null;
        const plain = timeNow(p_base, group.plainOver());
        var copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
        var drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
        copies[0] = plain;
        for (1..block + 1) |k| {
            const d_base = self.startup.drafts[k];
            const c_base = self.startup.copies[k];
            if (!std.math.isFinite(d_base) or d_base <= 0 or !std.math.isFinite(c_base) or c_base <= 0) return null;
            drafts[k] = timeNow(d_base, group.draftOver(block, k));
            copies[k] = timeNow(c_base, group.copyOver(block, k));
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
    try testing.expectEqual(c.startup.plain, sparse.plain);
    try testing.expectApproxEqAbs(@as(f32, 7.8), sparse.copies[3], 0.1);
    try testing.expectEqualSlices(f32, c.startup.drafts[1..7], c.ladder(.dense).?.drafts[1..7]);
    try testing.expectEqualSlices(f32, c.startup.copies[0..7], c.ladder(.dense).?.copies[0..7]);
}

test "round_costs: a request whose rounds cost twice the startup time goes back to plain steps and remembers why" {
    // Measured with a cached PLE table (oQ4e, 16K): startup times, how often each draft was accepted, a round of 19.7 ms.
    var drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (drafts[1..5], [_]f32{ 7.52, 8.88, 9.92, 10.66 }) |*d, ms| d.* = ms;
    var copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (copies[0..5], [_]f32{ 5.87, 7.13, 7.69, 8.20, 8.43 }) |*c, ms| c.* = ms;
    var c: RoundCosts = .{ .startup = buildLadder(5.87, copies, drafts, 4).? };
    const accepted = [_]f32{ 0.780, 0.763, 0.675, 0.555 };

    try testing.expect(quickdraft.rounds.chooseRows(&accepted, &c.startup.draftCosts()).rows > 1);
    var rounds: u32 = 0;
    while (quickdraft.rounds.chooseRows(&accepted, &c.ladder(.sparse).?.draftCosts()).rows > 1) : (rounds += 1) {
        try testing.expect(rounds < 20);
        c.observe(.sparse, 4, 19.7);
    }
    for (0..300) |_| c.observe(.sparse, 4, 19.7);
    try testing.expectApproxEqAbs(@as(f32, 19.7), c.ladder(.sparse).?.drafts[4], 0.2);
    try testing.expectEqual(@as(f32, 5.87), c.ladder(.sparse).?.plain);

    // Plain steps do not make drafts look cheap again at once, but in the end they are worth a new try.
    for (0..50) |_| c.observe(.sparse, 0, 6.1);
    try testing.expectApproxEqAbs(@as(f32, 6.1), c.ladder(.sparse).?.plain, 0.05);
    try testing.expect(c.ladder(.sparse).?.drafts[4] > 19);
    for (0..3000) |_| c.observe(.sparse, 0, 6.1);
    try testing.expect(c.ladder(.sparse).?.drafts[4] < 11.5);
}

test "round_costs: plain steps move the drafts that were not served yet" {
    var c = testCosts();
    for (0..200) |_| c.observe(.sparse, 0, 7);
    const sparse = c.ladder(.sparse).?;
    try testing.expectApproxEqAbs(@as(f32, 7), sparse.plain, 0.1);
    try testing.expectApproxEqAbs(@as(f32, 12), sparse.drafts[3], 0.1);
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
    // Unserved draft depths also move with the sparse group shift. Plain steps do not.
    try testing.expectEqual(c.startup.plain, sparse.plain);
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

test "round_costs: .copy rounds that stay slow are learned, and fast ones stop at half the startup time" {
    // One long pause moves a steady copy time by less than 2 %.
    {
        var c = testCosts();
        for (0..50) |_| c.observeCopy(.dense, 3, 6.8);
        c.observeCopy(.dense, 3, 5000);
        try testing.expect(c.ladder(.dense).?.copies[3] < 6.8 * 1.02);
    }
    // Copy rounds that keep taking twice the startup time get that time.
    {
        var c = testCosts();
        for (0..300) |_| c.observeCopy(.dense, 3, 13.6);
        try testing.expectApproxEqAbs(@as(f32, 13.6), c.ladder(.dense).?.copies[3], 0.1);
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
