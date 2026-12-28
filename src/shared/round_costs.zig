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
/// `quickdraft` as single owner. Supports decoupled `copy_block >= draft_block` so prompt-copy
/// rounds (`1..copy_block`, e.g. `1..7` = `2..8` rows) can be timed and served wider than MTP
/// drafting (`1..draft_block`, e.g. `1..4`). Widths above each bound stay `+inf`.
pub fn buildLadderWithCopy(
    plain: f32,
    copies: [MAX_ROWS]f32,
    drafts: [MAX_ROWS]f32,
    draft_block: u32,
    copy_block: u32,
) ?RoundLadder {
    if (draft_block > MAX_DRAFTS or copy_block > MAX_DRAFTS or copy_block < draft_block) return null;
    if (plain <= 0) return null;
    for (copies[0 .. copy_block + 1]) |ms| if (ms <= 0) return null;
    for (drafts[1 .. draft_block + 1]) |ms| if (ms <= 0) return null;

    var timing: quickdraft.rounds.Timing = .{
        .block = draft_block,
        .plain = plain,
        .copies = copies,
        .drafts = drafts,
    };
    timing.cell = timing.cells();
    // `Timing.ladder()` validates all `MAX_ROWS` slots of `copies`; pad unserved widths `> copy_block`
    // with `plain` only for the call, then restore `+inf` on the returned ladder.
    @memset(timing.copies[copy_block + 1 ..], plain);
    var out = timing.ladder() orelse return null;
    @memset(out.copies[copy_block + 1 ..], std.math.inf(f32));
    @memset(out.drafts[draft_block + 1 ..], std.math.inf(f32));
    return out;
}

/// Builds a `RoundLadder` where both `.draft` and `.copy` share the same width `block`.
pub fn buildLadder(
    plain: f32,
    copies: [MAX_ROWS]f32,
    drafts: [MAX_ROWS]f32,
    block: u32,
) ?RoundLadder {
    return buildLadderWithCopy(plain, copies, drafts, block, block);
}

pub const RoundCosts = struct {
    /// A round counts this much less with each later round of its kind (plain, drafts or copy).
    const KEEP: f32 = 0.97;
    /// The same between plain steps and rounds with drafts. It is slow, because a request that decodes plainly
    /// must remember what drafts cost. Copy rounds fade only with copy rounds.
    const KEEP_OTHER: f32 = 0.997;
    /// Rounds of weight that hold the group at the startup timing, and one number of drafts at its group.
    const GROUP_WEIGHT: f32 = 2;
    const DEPTH_WEIGHT: f32 = 4;
    /// Limits of one round, so that a pause of the machine moves little: the lowest against the startup timing,
    /// the highest against the time that the round has now, so that rounds that stay slow get their real time.
    const LOWEST: f32 = 0.5;
    const HIGHEST: f32 = 1.5;
    /// Cold `.sparse` prior for unobserved `.copy` rounds: covers sparse attention + `#262`
    /// transition overhead and scales with draft width `k` so `copies[7]` starts near measured 16K
    /// latency rather than flat dense startup time.
    pub const SPARSE_COPY_TRANSITION_MS: f32 = 1.5;
    pub const SPARSE_COPY_ROW_SLOPE_MS: f32 = 0.15;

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
            for (1..block + 1) |k| {
                self.over[k] *= draft_keep;
                self.rounds[k] *= draft_keep;
            }
        }

        fn fadeCopies(self: *Group, copy_block: u32) void {
            for (1..copy_block + 1) |k| {
                self.copy_over[k] *= KEEP;
                self.copy_rounds[k] *= KEEP;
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
            for (1..block + 1) |k| {
                over += self.over[k];
                rounds += self.rounds[k];
            }
            return over / rounds;
        }

        fn draftOver(self: *const Group, block: u32, k: usize) f32 {
            return (self.over[k] + DEPTH_WEIGHT * self.draftShift(block)) / (self.rounds[k] + DEPTH_WEIGHT);
        }

        /// Decoupled `.copy` group excess over each width's prior (`0` in dense; proportional
        /// row-scaled sparse + transition prior in sparse) so unobserved sparse copies stay realistic
        /// and served `.copy` rounds converge cleanly without being decayed away by MTP rounds.
        fn copyOver(self: *const Group, attention: Attention, block: u32, copy_block: u32, k: usize) f32 {
            const draft_shift = self.draftShift(block);
            var excess: f32 = 0;
            var rounds: f32 = GROUP_WEIGHT;
            for (1..copy_block + 1) |i| {
                excess += self.copy_over[i] - self.copy_rounds[i] * sparseCopyPriorOver(attention, i, block, draft_shift);
                rounds += self.copy_rounds[i];
            }
            const prior = sparseCopyPriorOver(attention, k, block, draft_shift) + excess / rounds;
            return (self.copy_over[k] + DEPTH_WEIGHT * prior) / (self.copy_rounds[k] + DEPTH_WEIGHT);
        }
    };

    startup: RoundLadder,
    /// Explicit maximum `.copy` draft width tracked by this ladder (`>= startup.block`).
    /// When `0` (default for legacy struct literals), inferred from contiguous finite positive
    /// `startup.copies[startup.block + 1 ..]` entries.
    copy_block: u32 = 0,
    /// A ladder from the environment stays as given, for repeatable tests.
    pinned: bool = false,
    groups: std.EnumArray(Attention, Group) = .initFill(.{}),

    pub fn init(startup: RoundLadder, copy_block: u32) RoundCosts {
        return .{
            .startup = startup,
            .copy_block = copy_block,
        };
    }

    /// Maximum `.copy` draft width tracked by this `RoundCosts`.
    pub fn maxCopyDrafts(self: *const RoundCosts) u32 {
        if (self.copy_block > 0) return self.copy_block;
        var lim: u32 = self.startup.block;
        while (lim < MAX_DRAFTS) {
            const ms = self.startup.copies[lim + 1];
            if (!std.math.isFinite(ms) or ms <= 0) break;
            lim += 1;
        }
        return lim;
    }

    fn startupMs(self: *const RoundCosts, drafts: u32) f32 {
        return if (drafts == 0) self.startup.plain else self.startup.drafts[drafts];
    }

    fn timeNow(base: f32, over: f32) f32 {
        return @max(base + over, base * LOWEST);
    }

    /// One round as its excess over the startup time, inside the limits. `over` is the excess it has now.
    fn sample(base: f32, over: f32, ms: f32) f32 {
        return std.math.clamp(ms, base * LOWEST, timeNow(base, over) * HIGHEST) - base;
    }

    fn sparseCopyPriorOver(attention: Attention, k: usize, block: u32, draft_shift: f32) f32 {
        if (attention != .sparse) return 0;
        const denom: f32 = @floatFromInt(@max(block, 1) + 1);
        const row_ratio: f32 = @as(f32, @floatFromInt(k + 1)) / denom;
        return @max(draft_shift, 0) * row_ratio +
            SPARSE_COPY_TRANSITION_MS +
            SPARSE_COPY_ROW_SLOPE_MS * @as(f32, @floatFromInt(k));
    }

    pub fn observe(self: *RoundCosts, attention: Attention, drafts: u32, ms: f32) void {
        const block = self.startup.block;
        if (self.pinned or block > MAX_DRAFTS or drafts > block or !std.math.isFinite(ms) or ms <= 0) return;
        const base = self.startupMs(drafts);
        if (!std.math.isFinite(base) or base <= 0) return;
        const group = self.groups.getPtr(attention);
        const over = sample(base, if (drafts == 0) group.plainOver() else group.draftOver(block, drafts), ms);
        group.fade(block, drafts == 0);
        group.over[drafts] += over;
        group.rounds[drafts] += 1;
    }

    pub fn observeCopy(self: *RoundCosts, attention: Attention, drafts: u32, ms: f32) void {
        const block = self.startup.block;
        const copy_block = self.maxCopyDrafts();
        if (self.pinned or block > MAX_DRAFTS or copy_block > MAX_DRAFTS) return;
        if (drafts == 0 or drafts > copy_block or !std.math.isFinite(ms) or ms <= 0) return;
        const base = self.startup.copies[drafts];
        if (!std.math.isFinite(base) or base <= 0) return;
        const group = self.groups.getPtr(attention);
        const over = sample(base, group.copyOver(attention, block, copy_block, drafts), ms);
        group.fadeCopies(copy_block);
        group.copy_over[drafts] += over;
        group.copy_rounds[drafts] += 1;
    }

    pub fn ladder(self: *const RoundCosts, attention: Attention) ?RoundLadder {
        if (self.pinned) return self.startup;
        const block = self.startup.block;
        const copy_block = self.maxCopyDrafts();
        if (block > MAX_DRAFTS or copy_block > MAX_DRAFTS or copy_block < block) return null;
        const group = self.groups.getPtrConst(attention);
        const p_base = self.startup.plain;
        if (!std.math.isFinite(p_base) or p_base <= 0) return null;
        const plain = timeNow(p_base, group.plainOver());
        var copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
        var drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
        copies[0] = plain;
        for (1..block + 1) |k| {
            const d_base = self.startup.drafts[k];
            if (!std.math.isFinite(d_base) or d_base <= 0) return null;
            drafts[k] = timeNow(d_base, group.draftOver(block, k));
        }
        for (1..copy_block + 1) |k| {
            const c_base = self.startup.copies[k];
            if (!std.math.isFinite(c_base) or c_base <= 0) return null;
            copies[k] = timeNow(c_base, group.copyOver(attention, block, copy_block, k));
        }
        return buildLadderWithCopy(plain, copies, drafts, block, copy_block);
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

test "round_costs: without served rounds dense uses startup timing and sparse applies proportional copy prior" {
    const c = testCosts();
    // N4: `drafts[0]` comes from `quickdraft.rounds.Timing.ladder()`:
    // `copies[0] + max(min_k(drafts[k] - copies[k]), 0) = 6 + min(1.8, 3.0, ...) = 7.8`.
    try testing.expectApproxEqAbs(@as(f32, 7.8), c.startup.drafts[0], 1e-4);
    // Dense matches startup verbatim.
    const dense = c.ladder(.dense).?;
    try testing.expectEqual(c.startup.plain, dense.plain);
    try testing.expectEqual(c.startup.drafts[0], dense.drafts[0]);
    try testing.expectEqualSlices(f32, c.startup.copies[0..7], dense.copies[0..7]);
    try testing.expectEqualSlices(f32, c.startup.drafts[1..7], dense.drafts[1..7]);
    try testing.expect(std.math.isInf(dense.drafts[7]) and std.math.isInf(dense.copies[7]));

    // Cold sparse keeps plain/drafts at startup and adds proportional transition+row prior to copies[k].
    const sparse = c.ladder(.sparse).?;
    try testing.expectEqual(c.startup.plain, sparse.plain);
    try testing.expectEqualSlices(f32, c.startup.drafts[1..7], sparse.drafts[1..7]);
    for (1..7) |k| {
        const want = c.startup.copies[k] + RoundCosts.SPARSE_COPY_TRANSITION_MS + RoundCosts.SPARSE_COPY_ROW_SLOPE_MS * @as(f32, @floatFromInt(k));
        try testing.expectApproxEqAbs(want, sparse.copies[k], 1e-4);
    }
    try testing.expect(std.math.isInf(sparse.drafts[7]) and std.math.isInf(sparse.copies[7]));
}

test "round_costs: served rounds correct their own group, and depths that were not served move along" {
    var c = testCosts();
    for (0..200) |_| c.observe(.sparse, 3, 12);
    const sparse = c.ladder(.sparse).?;
    try testing.expectApproxEqAbs(@as(f32, 12), sparse.drafts[3], 0.05);
    try testing.expectApproxEqAbs(@as(f32, 16.5), sparse.drafts[6], 0.1);
    try testing.expectEqual(c.startup.plain, sparse.plain);
    // Unobserved sparse `copies[3]` scales proportionally with positive sparse draft shift + transition prior.
    const exp_c3 = c.startup.copies[3] + 1.0 * (4.0 / 7.0) + RoundCosts.SPARSE_COPY_TRANSITION_MS + RoundCosts.SPARSE_COPY_ROW_SLOPE_MS * 3.0;
    try testing.expectApproxEqAbs(exp_c3, sparse.copies[3], 0.1);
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

test "round_costs: served .copy rounds update copies_ms in dense vs sparse separately without polluting drafts" {
    var c = testCosts();
    for (0..200) |_| c.observeCopy(.sparse, 3, 9.8);
    const sparse = c.ladder(.sparse).?;
    try testing.expectApproxEqAbs(@as(f32, 9.8), sparse.copies[3], 0.05);
    // Plain and draft depths are decoupled from `.copy` observations (zero cross-contamination).
    try testing.expectEqual(c.startup.plain, sparse.plain);
    try testing.expectEqualSlices(f32, c.startup.drafts[1..7], sparse.drafts[1..7]);
    // Dense group is untouched.
    try testing.expectEqual(c.startup, c.ladder(.dense).?);

    // 200 MTP draft observations in sparse must NOT decay away observed `.copy` timings!
    for (0..200) |_| c.observe(.sparse, 3, 11.0);
    try testing.expectApproxEqAbs(@as(f32, 9.8), c.ladder(.sparse).?.copies[3], 0.05);

    // Separate dense `.copy` observations move dense without disturbing sparse.
    for (0..200) |_| c.observeCopy(.dense, 2, 5.5);
    const dense = c.ladder(.dense).?;
    try testing.expectApproxEqAbs(@as(f32, 5.5), dense.copies[2], 0.05);
    try testing.expectApproxEqAbs(@as(f32, 6.7), dense.copies[6], 0.1);
    try testing.expectApproxEqAbs(@as(f32, 9.8), c.ladder(.sparse).?.copies[3], 0.05);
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

test "round_costs: decoupled copy_block > draft_block (drafts 1..4, copies 1..7) builds, observes, and fails closed" {
    var drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (drafts[1..5], [_]f32{ 8.0, 9.5, 11.0, 12.5 }) |*d, ms| d.* = ms;
    var copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (copies[0..8], [_]f32{ 6.0, 6.2, 6.5, 6.8, 7.1, 7.4, 7.7, 8.0 }) |*c, ms| c.* = ms;

    const lad = buildLadderWithCopy(6.0, copies, drafts, 4, 7).?;
    try testing.expectEqual(@as(u32, 4), lad.block);
    try testing.expectApproxEqAbs(@as(f32, 7.8), lad.drafts[0], 1e-4);
    for (1..5) |k| try testing.expect(std.math.isFinite(lad.drafts[k]));
    for (5..MAX_ROWS) |k| try testing.expect(std.math.isInf(lad.drafts[k]));
    for (0..8) |k| try testing.expect(std.math.isFinite(lad.copies[k]));
    for (8..MAX_ROWS) |k| try testing.expect(std.math.isInf(lad.copies[k]));

    // Invalid copy_block bounds fail closed (`copy_block < draft_block`, `copy_block > MAX_DRAFTS`, non-finite copy slot).
    try testing.expect(buildLadderWithCopy(6.0, copies, drafts, 4, 3) == null);
    try testing.expect(buildLadderWithCopy(6.0, copies, drafts, 4, MAX_DRAFTS + 1) == null);
    var bad_c7 = copies;
    bad_c7[7] = std.math.inf(f32);
    try testing.expect(buildLadderWithCopy(6.0, bad_c7, drafts, 4, 7) == null);

    // RoundCosts tracks `copy_block = 7` while keeping `draft_block = 4`.
    var rc = RoundCosts.init(lad, 7);
    try testing.expectEqual(@as(u32, 7), rc.maxCopyDrafts());
    // Cold sparse `copies[7]` includes sparse transition + row prior (`8.0 + 1.5 + 1.05 = 10.55 ms`, realistic 16K scale).
    const cold_sp = rc.ladder(.sparse).?;
    try testing.expectApproxEqAbs(@as(f32, 10.55), cold_sp.copies[7], 0.02);
    try testing.expectEqual(@as(f32, 12.5), cold_sp.drafts[4]);

    // Real observed sparse `.copy` rounds converge smoothly without polluting `drafts[4]`.
    for (0..200) |_| rc.observeCopy(.sparse, 7, 11.2);
    const sp = rc.ladder(.sparse).?;
    try testing.expectApproxEqAbs(@as(f32, 11.2), sp.copies[7], 0.05);
    try testing.expectEqual(@as(f32, 12.5), sp.drafts[4]);
    try testing.expect(std.math.isInf(sp.drafts[5]) and std.math.isInf(sp.copies[8]));
    // Dense group untouched.
    try testing.expectEqual(lad, rc.ladder(.dense).?);

    // Realistic 16K M5-class startup (`copies[7] = 10.8`, `drafts[4] = 12.0`): cold sparse `copies[7]` lands in 13.0..13.5 ms.
    var d16k: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (d16k[1..5], [_]f32{ 9.5, 10.3, 11.1, 12.0 }) |*d, ms| d.* = ms;
    var c16k: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (c16k[0..8], [_]f32{ 8.0, 8.4, 8.8, 9.2, 9.6, 10.0, 10.4, 10.8 }) |*c, ms| c.* = ms;
    var rc16k = RoundCosts.init(buildLadderWithCopy(8.0, c16k, d16k, 4, 7).?, 7);
    const sp16k_cold = rc16k.ladder(.sparse).?;
    try testing.expect(sp16k_cold.copies[7] >= 13.0 and sp16k_cold.copies[7] <= 13.6);
    for (0..200) |_| rc16k.observeCopy(.sparse, 7, 13.2);
    try testing.expectApproxEqAbs(@as(f32, 13.2), rc16k.ladder(.sparse).?.copies[7], 0.05);

    // Out-of-range observations (`draft > 4` or `copy > 7`) are ignored cleanly.
    const before = rc;
    rc.observe(.sparse, 5, 14.0);
    rc.observeCopy(.sparse, 8, 9.5);
    try testing.expectEqual(before, rc);

    // Explicit `copy_block > MAX_DRAFTS` or missing copy slot inside `copy_block` fails closed in `ladder()`.
    var bad_rc = RoundCosts.init(lad, MAX_DRAFTS + 1);
    try testing.expect(bad_rc.ladder(.dense) == null);
    var bad_slot = RoundCosts.init(lad, 7);
    bad_slot.startup.copies[6] = std.math.inf(f32);
    try testing.expect(bad_slot.ladder(.dense) == null);
}

test "round_costs: CopyRule.mtp_lookup selects 7-draft .copy above MTP block=4, tracks rename Passage, and respects observeCopy" {
    const spec_decode = @import("spec_decode.zig");
    const step_kernels = @import("step_kernels.zig");

    var drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (drafts[1..5], [_]f32{ 10.0, 12.0, 14.0, 16.0 }) |*d, ms| d.* = ms;
    var copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (copies[0..8], [_]f32{ 8.0, 8.2, 8.4, 8.6, 8.8, 9.0, 9.2, 9.5 }) |*c, ms| c.* = ms;

    var rc = RoundCosts.init(buildLadderWithCopy(8.0, copies, drafts, 4, 7).?, 7);

    // Prompt containing a repeated 8-token prefix (`MIN_SUFFIX = 8 < STRONG_SUFFIX = 16`)
    // followed by 16 continuation tokens including an identifier token (`102`) that appears twice,
    // so a 1-token rename (`102 -> 888`) is followed and applied by `Passage`.
    const prompt = [_]u32{
        500, 501, 502, 503, 504, 505, 506, 507,
        100, 101, 102, 103, 104, 105, 106, 107,
        108, 109, 102, 111, 112, 113, 114, 115,
        900, 901, 902, 903, 500, 501, 502, 503,
        504, 505, 506,
    };
    const first_tok: i32 = 507; // completes the 8-token suffix match (`500..507`)

    var rs = try quickdraft.RoundSession.init(testing.allocator, .{
        .prompt_len = prompt.len,
        .max_tokens = 64,
        .context_window = 4096,
        .raw_block = 5, // native_block = 4 (OQ4E_MAX_DRAFTS)
        .first_token = first_tok,
        .ladder = rc.ladder(.dense).?,
        .depth_bounds = .{ .min = 1, .max = 0 },
        .copy_rule = .mtp_lookup,
        .copy_min_suffix = quickdraft.lookup.MIN_SUFFIX,
        .copy_max_drafts = spec_decode.MAX_DRAFT_TOKENS, // 7
        .prompt_tokens = &prompt,
        .defer_prompt_index = true,
    });
    defer rs.deinit();

    // Round 1: 8-token suffix (< STRONG_SUFFIX=16) triggers `.copy` of 7 drafts (exceeding MTP block=4!).
    const p1 = try rs.planRound();
    try testing.expect(p1 == .copy);
    try testing.expectEqual(@as(u32, 7), p1.copy.drafts);
    try testing.expectEqual(@as(u32, 8), p1.copy.suffix);

    // Partial accept with a 1-token rename (`102` replaced by `888`): `100, 101` accepted, bonus `888`.
    _ = try rs.commitSpec(&p1, &.{ 100, 101 }, 888, 7, &.{});
    rc.observeCopy(.dense, 7, 9.5);
    try testing.expectEqual(@as(u64, 1), rs.copy_rounds);
    try testing.expect(!rs.lookup_streak);

    // After `103, 104` agree (`Passage.SURE == 2`), `Passage` locks in `102 -> 888` and rewrites
    // the second `102` in the copied continuation to `888`.
    const p2 = try rs.planRound();
    try testing.expect(p2 == .draft); // `Passage` not yet sure until `SURE = 2` tokens agree
    _ = try rs.commitSpec(&p2, &.{ 103, 104, 105 }, 106, p2.draft.cap, &.{});
    const p3 = try rs.planRound();
    try testing.expect(p3 == .copy);
    try testing.expectEqual(@as(i32, 107), p3.copy.tree.nodes[1].token_id);
    try testing.expectEqual(@as(i32, 108), p3.copy.tree.nodes[2].token_id);
    try testing.expectEqual(@as(i32, 109), p3.copy.tree.nodes[3].token_id);
    try testing.expectEqual(@as(i32, 888), p3.copy.tree.nodes[4].token_id); // renamed `102 -> 888`!
    _ = try rs.commitSpec(&p3, &.{ 107, 108, 109, 888 }, 111, p3.copy.drafts, &.{});

    // When served `.copy` timings become very slow, `observeCopy` raises `copies[k]` and
    // `CopyRule.mtp_lookup` stops choosing `.copy` in favor of `.draft(<=4)`.
    for (0..300) |_| rc.observeCopy(.dense, 7, 500.0);
    try testing.expect(rc.ladder(.dense).?.copies[7] > 9.5 * 1.4);

    // Verify boundary clamping against `step_kernels.maxDraft` and `MAX_VERIFY_TOKENS`:
    // at `kv_pos = 2046`, verify allows at most 4 drafts; at `kv_pos = 2050`, verify allows 0 drafts.
    try testing.expectEqual(@as(u32, 4), @min(spec_decode.MAX_DRAFT_TOKENS, step_kernels.maxDraft(2051, 2046)));
    try testing.expectEqual(@as(u32, 0), @min(spec_decode.MAX_DRAFT_TOKENS, step_kernels.maxDraft(2051, 2050)));
    try testing.expectEqual(@as(u32, spec_decode.MAX_DRAFT_TOKENS), @min(spec_decode.MAX_DRAFT_TOKENS, step_kernels.maxDraft(2051, 2051)));

    // Verify MTP `.draft` remains capped at `native_block = 4` when no suffix matches.
    var rs_nomatch = try quickdraft.RoundSession.init(testing.allocator, .{
        .prompt_len = 8,
        .max_tokens = 64,
        .context_window = 4096,
        .raw_block = 5, // native_block = 4
        .first_token = 777,
        .ladder = rc.ladder(.dense).?,
        .depth_bounds = .{ .min = 1, .max = 0 },
        .copy_rule = .mtp_lookup,
        .copy_min_suffix = quickdraft.lookup.MIN_SUFFIX,
        .copy_max_drafts = spec_decode.MAX_DRAFT_TOKENS,
        .prompt_tokens = &.{ 1, 2, 3, 4, 5, 6, 7, 8 },
        .defer_prompt_index = false,
    });
    defer rs_nomatch.deinit();
    const p_mtp = try rs_nomatch.planRound();
    try testing.expect(p_mtp == .draft);
    try testing.expect(p_mtp.draft.cap <= 4);
}

test "round_costs: V1 (min_suffix=16) refuses 15-token suffix, starts 7-draft .copy at 16, and keeps Passage rename tracking" {
    const spec_decode = @import("spec_decode.zig");

    var drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (drafts[1..5], [_]f32{ 10.0, 12.0, 14.0, 16.0 }) |*d, ms| d.* = ms;
    var copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (copies[0..8], [_]f32{ 8.0, 8.2, 8.4, 8.6, 8.8, 9.0, 9.2, 9.5 }) |*c, ms| c.* = ms;
    const lad = RoundCosts.init(buildLadderWithCopy(8.0, copies, drafts, 4, 7).?, 7).ladder(.dense).?;

    // 1. 15-token suffix (< STRONG_SUFFIX=16) must NOT start a copy under V1.
    const prompt15 = [_]u32{
        500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514,
        100, 101, 102, 103, 104, 105, 106, 107, 900, 901, 902, 903, 500, 501, 502,
        503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513,
    };
    var rs15 = try quickdraft.RoundSession.init(testing.allocator, .{
        .prompt_len = prompt15.len,
        .max_tokens = 64,
        .context_window = 4096,
        .raw_block = 5,
        .first_token = 514, // completes a 15-token suffix match (< 16)
        .ladder = lad,
        .depth_bounds = .{ .min = 1, .max = 0 },
        .copy_rule = .mtp_lookup,
        .copy_min_suffix = quickdraft.lookup.STRONG_SUFFIX,
        .copy_max_drafts = spec_decode.MAX_DRAFT_TOKENS,
        .prompt_tokens = &prompt15,
        .defer_prompt_index = false,
    });
    defer rs15.deinit();
    const p15 = try rs15.planRound();
    try testing.expect(p15 == .draft);

    // 2. 16-token suffix (== STRONG_SUFFIX) starts a 7-draft .copy and retains Passage rename tracking.
    const prompt16 = [_]u32{
        500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515,
        100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 102, 111, 112, 113, 114, 115,
        900, 901, 902, 903, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511,
        512, 513, 514,
    };
    var rs16 = try quickdraft.RoundSession.init(testing.allocator, .{
        .prompt_len = prompt16.len,
        .max_tokens = 64,
        .context_window = 4096,
        .raw_block = 5,
        .first_token = 515, // completes a 16-token suffix match (== STRONG_SUFFIX)
        .ladder = lad,
        .depth_bounds = .{ .min = 1, .max = 0 },
        .copy_rule = .mtp_lookup,
        .copy_min_suffix = quickdraft.lookup.STRONG_SUFFIX,
        .copy_max_drafts = spec_decode.MAX_DRAFT_TOKENS,
        .prompt_tokens = &prompt16,
        .defer_prompt_index = true,
    });
    defer rs16.deinit();
    const p1 = try rs16.planRound();
    try testing.expect(p1 == .copy);
    try testing.expectEqual(@as(u32, 7), p1.copy.drafts);
    try testing.expectEqual(@as(u32, 16), p1.copy.suffix);

    // Rename `102 -> 888`, then confirm `SURE = 2` tokens (`103, 104`) lock in the rename in `Passage`.
    _ = try rs16.commitSpec(&p1, &.{ 100, 101 }, 888, 7, &.{});
    const p2 = try rs16.planRound();
    try testing.expect(p2 == .draft);
    _ = try rs16.commitSpec(&p2, &.{ 103, 104, 105 }, 106, p2.draft.cap, &.{});
    const p3 = try rs16.planRound();
    try testing.expect(p3 == .copy);
    try testing.expectEqual(@as(i32, 107), p3.copy.tree.nodes[1].token_id);
    try testing.expectEqual(@as(i32, 108), p3.copy.tree.nodes[2].token_id);
    try testing.expectEqual(@as(i32, 109), p3.copy.tree.nodes[3].token_id);
    try testing.expectEqual(@as(i32, 888), p3.copy.tree.nodes[4].token_id);
}

test "round_costs: RoundSession DraftShape.tree V1 STRONG_SUFFIX=16, Passage rename tracking, gate hurdle, and 7/7 sparse prior" {
    const spec_decode = @import("spec_decode.zig");
    // 1. `draft_block = 7, copy_block = 7` `RoundCosts` sparse prior has `row_ratio = (k + 1) / 8 <= 1.0`.
    var drafts7: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (drafts7[1..8], [_]f32{ 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0 }) |*d, ms| d.* = ms;
    var copies7: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
    for (copies7[0..8], [_]f32{ 7.5, 7.8, 8.1, 8.4, 8.7, 9.0, 9.3, 9.6 }) |*c, ms| c.* = ms;

    var rc7 = RoundCosts.init(buildLadderWithCopy(7.5, copies7, drafts7, 7, 7).?, 7);
    try testing.expectEqual(@as(u32, 7), rc7.startup.block);
    try testing.expectEqual(@as(u32, 7), rc7.maxCopyDrafts());
    // Push sparse draft shift by +4.0 ms; unobserved sparse `copies[k]` scales with `row_ratio = (k+1)/8 <= 1.0`.
    for (0..200) |_| rc7.observe(.sparse, 7, 18.0);
    const sp7 = rc7.ladder(.sparse).?;
    try testing.expectEqual(@as(f32, 7.5), sp7.plain);
    const exact_shift = sp7.drafts[1] - 11.0; // depth 1 has 0 observations, so `sp7.drafts[1] - startup.drafts[1] == draft_shift`.
    try testing.expect(exact_shift > 3.5 and exact_shift < 4.0);
    for (1..8) |k| {
        const row_ratio: f32 = @as(f32, @floatFromInt(k + 1)) / 8.0;
        try testing.expect(row_ratio <= 1.0);
        const want = copies7[k] + exact_shift * row_ratio + RoundCosts.SPARSE_COPY_TRANSITION_MS + RoundCosts.SPARSE_COPY_ROW_SLOPE_MS * @as(f32, @floatFromInt(k));
        try testing.expectApproxEqAbs(want, sp7.copies[k], 1e-4);
    }

    const lad = rc7.ladder(.dense).?;

    // 2. 15-token suffix (< STRONG_SUFFIX=16) plans `.draft(7)` (not `.copy`); `deferPrompt` stays deferred until `planRound`.
    const prompt15 = [_]u32{
        500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514,
        100, 101, 102, 103, 104, 105, 106, 107, 900, 901, 902, 903, 500, 501, 502,
        503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513,
    };
    var rs15 = try quickdraft.RoundSession.init(testing.allocator, .{
        .prompt_len = prompt15.len,
        .max_tokens = 64,
        .context_window = 4096,
        .raw_block = 8,
        .first_token = 514,
        .ladder = lad,
        .depth_bounds = .{ .min = 1, .max = 0 },
        .draft_tie = 0.0,
        .copy_rule = .mtp_lookup,
        .draft_shape = .tree,
        .copy_min_suffix = quickdraft.lookup.STRONG_SUFFIX,
        .copy_max_drafts = spec_decode.MAX_DRAFT_TOKENS,
        .prompt_tokens = &prompt15,
        .defer_prompt_index = true,
    });
    defer rs15.deinit();
    try testing.expect(rs15.lookup.hasDeferredPrompt());
    const p15 = try rs15.planRound();
    try testing.expect(!rs15.lookup.hasDeferredPrompt());
    try testing.expect(p15 == .draft);
    try testing.expectEqual(@as(u32, 7), p15.draft.cap);

    // 3. 16-token suffix (== STRONG_SUFFIX) fires 7-draft `.copy` and keeps `Passage` 1-token rename tracking.
    const prompt16 = [_]u32{
        500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515,
        100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 102, 111, 112, 113, 114, 115,
        900, 901, 902, 903, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511,
        512, 513, 514,
    };
    var rs16 = try quickdraft.RoundSession.init(testing.allocator, .{
        .prompt_len = prompt16.len,
        .max_tokens = 64,
        .context_window = 4096,
        .raw_block = 8,
        .first_token = 515,
        .ladder = lad,
        .depth_bounds = .{ .min = 1, .max = 0 },
        .draft_tie = 0.0,
        .copy_rule = .mtp_lookup,
        .draft_shape = .tree,
        .copy_min_suffix = quickdraft.lookup.STRONG_SUFFIX,
        .copy_max_drafts = spec_decode.MAX_DRAFT_TOKENS,
        .prompt_tokens = &prompt16,
        .defer_prompt_index = true,
    });
    defer rs16.deinit();
    try testing.expect(rs16.lookup.hasDeferredPrompt());
    const p1 = try rs16.planRound();
    try testing.expect(p1 == .copy);
    try testing.expectEqual(@as(u32, 7), p1.copy.drafts);
    try testing.expectEqual(@as(u32, 16), p1.copy.suffix);
    try testing.expectEqual(@as(i32, 100), p1.copy.tree.nodes[1].token_id);
    try testing.expectEqual(@as(i32, 106), p1.copy.tree.nodes[7].token_id);

    // Partial accept with 1-token rename `102 -> 888`: `515` + `{100, 101}` committed, next anchor `888`.
    _ = try rs16.commitSpec(&p1, &.{ 100, 101 }, 888, 7, &.{});
    try testing.expectEqual(@as(u64, 1), rs16.copy_rounds);
    try testing.expect(!rs16.lookup_streak);
    // `Passage` is not sure yet (`agreed < SURE == 2`), so next round falls back to `.draft(7)`.
    const p2 = try rs16.planRound();
    try testing.expect(p2 == .draft);
    try testing.expectEqual(@as(u32, 7), p2.draft.cap);
    // DFlash2 commits `888` + `{103, 104, 105}` -> `Passage` confirms `102 -> 888` (`SURE = 2`).
    _ = try rs16.commitSpec(&p2, &.{ 103, 104, 105 }, 106, 7, &.{});
    // Plain step commits `106` -> next anchor `107`, keeping `SuffixIndex` + `Passage` locked to `kv_pos`.
    _ = try rs16.commitPlain(107, &.{});
    const p3 = try rs16.planRound();
    try testing.expect(p3 == .copy);
    try testing.expectEqual(@as(i32, 108), p3.copy.tree.nodes[1].token_id);
    try testing.expectEqual(@as(i32, 109), p3.copy.tree.nodes[2].token_id);
    try testing.expectEqual(@as(i32, 888), p3.copy.tree.nodes[3].token_id); // renamed `102 -> 888`!
    try testing.expectEqual(@as(i32, 111), p3.copy.tree.nodes[4].token_id);

    // 4. `lookup.gate` vs `mtp_ema / drafts[7]` hurdle: when DFlash2 acceptance is high and `.copy` is
    //    slower than DFlash2's tokens/ms rate, `.copy` is refused and `.draft(7)` runs; when `.copy` beats the hurdle, it fires.
    var rs_gate = try quickdraft.RoundSession.init(testing.allocator, .{
        .prompt_len = prompt16.len,
        .max_tokens = 64,
        .context_window = 4096,
        .raw_block = 8,
        .first_token = 515,
        .ladder = lad,
        .depth_bounds = .{ .min = 1, .max = 0 },
        .draft_tie = 0.0,
        .copy_rule = .mtp_lookup,
        .draft_shape = .tree,
        .copy_min_suffix = quickdraft.lookup.STRONG_SUFFIX,
        .copy_max_drafts = spec_decode.MAX_DRAFT_TOKENS,
        .prompt_tokens = &prompt16,
        .defer_prompt_index = true,
    });
    defer rs_gate.deinit();
    rs_gate.mtp_ema = 6.5;
    rs_gate.lookup_ema = 2.0;
    rs_gate.lookup_streak = false;
    // `(2 + 1) / copies[4]=8.7 = 0.345 <= (6.5 + 1) / drafts[7]=14.0 = 0.536` -> `.draft(7)`!
    const pg_refuse = try rs_gate.planRound();
    try testing.expect(pg_refuse == .draft);
    try testing.expectEqual(@as(u32, 7), pg_refuse.draft.cap);
    rs_gate.clearPendingPlan();
    // With high `lookup_ema = 7.0`, `(7 + 1) / copies[7]=9.6 = 0.833 > 0.536` -> `.copy(7)`!
    rs_gate.lookup_ema = 7.0;
    const pg_win = try rs_gate.planRound();
    try testing.expect(pg_win == .copy);
    try testing.expectEqual(@as(u32, 7), pg_win.copy.drafts);
}
