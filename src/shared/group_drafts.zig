// SPDX-License-Identifier: Apache-2.0
//! How many rows each request brings to a step for several requests: its next token and its drafts.
//!
//! `BatchGroupPolicy.draftRows` gives the limit, and below it quickdraft's `SplashGroupPlanner` chooses from measured
//! rounds. It knows nothing of the planner of one request alone.

const std = @import("std");
const quickdraft = @import("quickdraft");
const spec_decode = @import("spec_decode.zig");
const step_kernels = @import("step_kernels.zig");

const Policy = step_kernels.BatchGroupPolicy;

pub const GroupDrafts = struct {
    planner: quickdraft.SplashGroupPlanner = newPlanner(),
    /// The requests that may draft together (`SlotStateSpec.draft_requests`).
    max_requests: u32 = 0,
    /// The rows of the last round, for each number of requests.
    last: [Policy.A1_MAX_GROUP_ROWS + 1]u8 = @splat(0),
    /// For tests: always so many rows, where the limit allows it. Measured times change from run to run.
    fixed: u32 = 0,

    fn newPlanner() quickdraft.SplashGroupPlanner {
        var p: quickdraft.SplashGroupPlanner = .{};
        // Text with bad drafts pays for each try. After tries that lose, it waits longer: 64 rounds, then up to 512.
        p.max_reprobe_wait = 512;
        // The kernels are made at load, so the first rounds are as fast as the later ones, and all of them count.
        p.step_costs.warmup_samples = 0;
        return p;
    }

    /// The rows that each of `requests` requests asks for in the next round. 1 is a plain step.
    pub fn rows(self: *GroupDrafts, requests: u32) u32 {
        const most = Policy.draftRows(requests, self.max_requests);
        // Above the limit there is nothing to try, and nothing to remember.
        if (requests < 2 or most < 2) return 1;
        if (self.fixed > 0) return @min(self.fixed, most);
        const w = self.planner.chooseWidthInRange(@intCast(requests), self.last[requests], 1, @intCast(most));
        self.last[requests] = w;
        return w;
    }

    pub const Round = struct {
        requests: u32,
        /// What `rows` said. A request can have brought fewer rows, because its best line was shorter: that is part of
        /// what asking for so many rows brings.
        asked: u32,
        /// The whole round, drafts and commits included.
        ms: f32,
        /// All tokens of all requests, with the one that the step itself gives.
        tokens: u32,
        /// A request had fewer rows because its answer or the context ends.
        cut_short: bool = false,
    };

    pub fn record(self: *GroupDrafts, round: Round) void {
        if (round.cut_short or round.requests < 2) return;
        if (Policy.draftRows(round.requests, self.max_requests) < 2) return;
        self.planner.recordRound(@intCast(round.requests), @intCast(round.asked), round.ms, round.tokens, false);
    }
};

const testing = std.testing;

/// Two requests with made-up times: rounds with 1 to 4 rows for each, and a chance for each next draft.
const Sim = struct {
    drafts: GroupDrafts = .{ .max_requests = 2 },
    chance: f64,
    ms: f64 = 0,
    tokens: f64 = 0,
    left_over: f64 = 0,
    rounds: [5]u32 = @splat(0),

    const TIMES = [_]f64{ 0, 6.9, 12.5, 14.6, 16.5 };

    fn run(self: *Sim, n: usize) void {
        for (0..n) |_| {
            const w = self.drafts.rows(2);
            var each: f64 = 0;
            for (0..w) |i| each += std.math.pow(f64, self.chance, @floatFromInt(i));
            const exact = 2 * each + self.left_over;
            const whole = @floor(exact);
            self.left_over = exact - whole;
            self.ms += TIMES[w];
            self.tokens += whole;
            self.rounds[w] += 1;
            self.drafts.record(.{ .requests = 2, .asked = w, .ms = @floatCast(TIMES[w]), .tokens = @intFromFloat(whole) });
        }
    }

    /// Tokens per time against plain steps.
    fn againstPlain(self: *const Sim) f64 {
        return self.tokens / self.ms / (2.0 / TIMES[1]);
    }
};

test "group_drafts: good drafts are used, and bad ones only tried" {
    var good: Sim = .{ .chance = 0.765 };
    good.run(12);
    // Each number of rows needs 3 rounds before it counts.
    try testing.expectEqualSlices(u32, &.{ 3, 3, 3, 3 }, good.rounds[1..]);
    good.run(1000);
    // 3 or 4 rows: they are 5 % apart, and for that the planner does not change.
    try testing.expect(good.rounds[3] + good.rounds[4] > 950);
    try testing.expect(good.againstPlain() > 1.08);

    var bad: Sim = .{ .chance = 0.3 };
    bad.run(2000);
    try testing.expect(bad.rounds[1] > 1900);
    // The tries cost time, also in the long run, but less than 1 %.
    try testing.expect(bad.againstPlain() > 0.99);
    try testing.expect(bad.againstPlain() < 1.0);
}

test "group_drafts: it goes to plain steps when drafts get worse, and back" {
    var sim: Sim = .{ .chance = 0.765 };
    sim.run(100);
    try testing.expect(sim.drafts.rows(2) > 1);

    sim.chance = 0.2;
    sim.run(40);
    sim.rounds = @splat(0);
    sim.run(64);
    try testing.expect(sim.rounds[1] >= 60);

    // It sees better drafts only when it tries them again: one number of rows after at most 512 rounds.
    sim.chance = 0.9;
    sim.run(4 * 520);
    sim.rounds = @splat(0);
    sim.run(64);
    try testing.expect(sim.rounds[1] <= 4);
}

test "group_drafts: above the limit there are no tries" {
    var drafts: GroupDrafts = .{ .max_requests = 2 };
    for ([_]u32{ 0, 1, 3, 4, 9, 16, 1000 }) |requests| {
        for (0..200) |_| {
            try testing.expectEqual(@as(u32, 1), drafts.rows(requests));
            drafts.record(.{ .requests = requests, .asked = 1, .ms = 9, .tokens = requests });
        }
    }
    for (&drafts.planner.lanes) |*lane| try testing.expect(!lane.occupied);

    var off: GroupDrafts = .{};
    try testing.expectEqual(@as(u32, 1), off.rows(2));
}

test "group_drafts: a round that an ending answer cuts short does not count" {
    var drafts: GroupDrafts = .{ .max_requests = 2 };
    const first = drafts.rows(2);
    for (0..50) |_| drafts.record(.{ .requests = 2, .asked = first, .ms = 1000, .tokens = 2, .cut_short = true });
    try testing.expectEqual(first, drafts.rows(2));
    for (0..3) |_| drafts.record(.{ .requests = 2, .asked = first, .ms = 10, .tokens = 4 });
    try testing.expect(drafts.rows(2) != first);
}

test "group_drafts: a request takes its drafts up to the first wrong one, its end or its last token" {
    const accept = spec_decode.verifyLinearGreedyUpTo;
    // All right, the second one wrong, and the first one wrong.
    const all = try accept(10, &.{ 11, 12, 13 }, &.{ 11, 12, 13, 14 }, &.{}, 50);
    try testing.expectEqual(@as(u32, 4), all.k_commit);
    try testing.expectEqualSlices(u32, &.{ 11, 12, 13, 14 }, all.emitted[0..all.emitted_len]);
    const one = try accept(10, &.{ 11, 12, 13 }, &.{ 11, 99, 13, 14 }, &.{}, 50);
    try testing.expectEqual(@as(u32, 2), one.k_commit);
    try testing.expectEqualSlices(u32, &.{ 11, 99 }, one.emitted[0..one.emitted_len]);
    const none = try accept(10, &.{ 11, 12, 13 }, &.{ 98, 99, 13, 14 }, &.{}, 50);
    try testing.expectEqualSlices(u32, &.{98}, none.emitted[0..none.emitted_len]);

    // An end token in the middle, and only two tokens left.
    const end = try accept(10, &.{ 11, 7, 13 }, &.{ 11, 7, 13, 14 }, &.{7}, 50);
    try testing.expect(end.stopped_on_eos);
    try testing.expectEqualSlices(u32, &.{ 11, 7 }, end.emitted[0..end.emitted_len]);
    const last = try accept(10, &.{ 11, 12, 13 }, &.{ 11, 12, 13, 14 }, &.{}, 2);
    try testing.expectEqualSlices(u32, &.{ 11, 12 }, last.emitted[0..last.emitted_len]);
}
