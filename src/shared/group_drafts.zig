// SPDX-License-Identifier: Apache-2.0
//! How many rows each request brings to a step for several requests: its next token and its drafts.
//!
//! Portions of `PluginGroupDepths` and `rightPadRaggedTrees` are adapted from
//! `CommunityServe/plugins` (`plugins/qwen4_hint8/src/mtp.zig`, `group_planner.zig`,
//! `qwen4_hint4l.env` at `e5746bb3`), licensed under the MIT License:
//!   Copyright (c) CommunityServe contributors.
//!
//! `BatchGroupPolicy.draftRows` gives the row ceiling, `PluginGroupDepths` gives the plugin's
//! shipped width table (`4` at most counts, `3` at 4 requests, `2` at 256), and optional
//! `MLX_SERVE_QWEN4_GROUP_AUTO_W=1` switches to quickdraft's `SplashGroupPlanner`.

const std = @import("std");
const quickdraft = @import("quickdraft");
const spec_decode = @import("spec_decode.zig");
const spec_tree = @import("spec_tree.zig");
const step_kernels = @import("step_kernels.zig");

const Policy = step_kernels.BatchGroupPolicy;

/// Shipped multi-request verify-width table ported from `CommunityServe/plugins` (`e5746bb3`,
/// `qwen4_hint4l.env` / `mtp.zig:130`): 4 rows (3 drafts) at most counts, 3 rows at 4 requests,
/// 2 rows at 256 requests, clamped by the engine's active per-step row cap (`max_group_rows`).
pub const PluginGroupDepths = struct {
    pub const MAX_SUPPORTED_REQUESTS: u32 = 256;
    pub const MAX_RAGGED_PAD_WIDTH: u32 = 8;

    fn parseEnvBool(name: [*:0]const u8, default_val: bool) bool {
        const raw = std.c.getenv(name) orelse return default_val;
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (val.len == 0) return default_val;
        if (std.mem.eql(u8, val, "1") or std.ascii.eqlIgnoreCase(val, "true")) return true;
        if (std.mem.eql(u8, val, "0") or std.ascii.eqlIgnoreCase(val, "false")) return false;
        return default_val;
    }

    fn parseEnvWidth(name: [*:0]const u8, default_val: u32) u32 {
        const raw = std.c.getenv(name) orelse return default_val;
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(u32, val, 10) catch return default_val;
        return std.math.clamp(parsed, 1, Policy.GROUP_DRAFT_MAX_ROWS);
    }

    /// Pure default table from `qwen4_hint4l.env` (`e5746bb3`), independent of env vars:
    ///   - `B <= 1`: `1` (solo path is untouched)
    ///   - `B = 2..3`: `4` (`W2 = 4`)
    ///   - `B = 4..7`: `3` (`W4 = 3`)
    ///   - `B = 8..128`: `4` (`W8..W128 = 4`)
    ///   - `B = 129..256`: `2` (`W256 = 2`)
    pub fn rawDefaultWidth(n_lanes: u32) u32 {
        if (n_lanes <= 1 or n_lanes > MAX_SUPPORTED_REQUESTS) return 1;
        if (n_lanes <= 3) return 4;
        if (n_lanes <= 7) return 3;
        if (n_lanes <= 128) return 4;
        return 2;
    }

    /// Environment-overridable plugin width table (`MLX_SERVE_QWEN4_GROUP_W2..W256`).
    pub fn configuredWidth(n_lanes: u32) u32 {
        if (n_lanes <= 1 or n_lanes > MAX_SUPPORTED_REQUESTS) return 1;
        if (n_lanes <= 3) return parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W2", 4);
        if (n_lanes <= 7) return parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W4", 3);
        if (n_lanes <= 15) return parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W8", 4);
        if (n_lanes <= 24) return parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W16", 4);
        if (n_lanes <= 48) return parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W32", 4);
        if (n_lanes <= 96) return parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W64", 4);
        if (n_lanes <= 128) return parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W128", 4);
        return parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W256", 2);
    }

    /// Clamps a target per-request width `raw_w` so `n_lanes * w <= max_group_rows` when a step
    /// must fit in one GPU group (returns `1` when even 2 rows/request would exceed `max_group_rows`).
    pub fn clampToGroupRows(n_lanes: u32, raw_w: u32, max_group_rows: u32) u32 {
        if (n_lanes <= 1 or raw_w <= 1) return 1;
        const cap_per_req = max_group_rows / n_lanes;
        if (cap_per_req < 2) return 1;
        return @min(raw_w, cap_per_req);
    }

    /// Default width clamped to `max_group_rows` (e.g. `16` today -> `B=2: 4`, `B=3: 4`, `B=4: 3`,
    /// `B=5..8: 2`; lifts to `B=8..128: 4`, `B=256: 2` as `max_group_rows` rises to `512`).
    pub fn defaultWidthForCap(n_lanes: u32, max_group_rows: u32) u32 {
        return clampToGroupRows(n_lanes, rawDefaultWidth(n_lanes), max_group_rows);
    }

    /// Whether online auto-planning overrides the static plugin table (`MLX_SERVE_QWEN4_GROUP_AUTO_W`, default OFF).
    pub fn autoPlannerEnabled() bool {
        return parseEnvBool("MLX_SERVE_QWEN4_GROUP_AUTO_W", false);
    }

    /// Whether ragged linear chains right-pad with dummy `0` to uniform `max_w` (`MLX_SERVE_QWEN4_GROUP_RAGGED_PAD`, default ON).
    pub fn raggedPadEnabled() bool {
        return parseEnvBool("MLX_SERVE_QWEN4_GROUP_RAGGED_PAD", true);
    }
};

pub const RaggedPadOutcome = struct {
    padded: bool,
    uniform_w: u32,
};

/// Exact port of `CommunityServe/plugins` `rightPadRaggedTrees` (`e5746bb3:mtp.zig:27333`, MIT):
/// when `trees.len >= 2`, all chains are linear, lengths differ, and `max_w <= 8`, right-pads
/// shorter linear chains with dummy token `0` to uniform `max_w` so batched GDN/PLE/QSA/DFlash2
/// stay engaged. Records each lane's true length in `orig_w[k]`; callers MUST clamp acceptance
/// via `effectiveAcceptCap(orig_w[k], req_accept_cap)` so padded dummy tokens are never accepted.
pub fn rightPadRaggedTrees(
    trees: []spec_tree.SpecTree,
    orig_w: []u32,
    pad_enabled: bool,
) RaggedPadOutcome {
    const n_lanes = trees.len;
    std.debug.assert(orig_w.len >= n_lanes);
    var min_w: u32 = spec_tree.MAX_TREE_NODES + 1;
    var max_w: u32 = 0;
    var all_linear = true;
    for (trees, 0..) |*tr, k| {
        const w: u32 = tr.len;
        orig_w[k] = w;
        if (!tr.isLinearChain()) all_linear = false;
        if (w < min_w) min_w = w;
        if (w > max_w) max_w = w;
    }
    if (!all_linear or !pad_enabled or n_lanes < 2 or min_w == max_w or max_w == 0 or max_w > PluginGroupDepths.MAX_RAGGED_PAD_WIDTH) {
        return .{ .padded = false, .uniform_w = if (min_w == max_w) max_w else 0 };
    }
    for (trees, 0..) |*tr, k| {
        const ow = orig_w[k];
        if (ow < max_w) {
            var pad_toks: [spec_tree.MAX_TREE_NODES]u32 = @splat(0);
            @memcpy(pad_toks[0..ow], tr.tokens[0..ow]);
            tr.* = spec_tree.SpecTree.fromLinearChain(pad_toks[0], pad_toks[1..max_w]) catch unreachable;
        }
    }
    return .{ .padded = true, .uniform_w = max_w };
}

/// Clamps per-lane maximum accepted drafts to `orig_w - 1` so dummy `0` right-pad rows from
/// `rightPadRaggedTrees` can never be accepted even if target argmax happens to predict token `0`.
pub fn effectiveAcceptCap(orig_w: u32, max_accept: u32) u32 {
    return @min(orig_w -| 1, max_accept);
}

pub const GroupDrafts = struct {
    planner: quickdraft.SplashGroupPlanner = newPlanner(),
    /// The requests that may draft together (`SlotStateSpec.draft_requests`).
    max_requests: u32 = 0,
    /// Per-step row ceiling (`A1_MAX_GROUP_ROWS = 16` today; lifts as wider kernels land).
    max_group_rows: u32 = Policy.A1_MAX_GROUP_ROWS,
    /// When true, uses `PluginGroupDepths` static table (`W2=4, W4=3, W8..128=4, W256=2`);
    /// when false, uses `SplashGroupPlanner` online bandit.
    use_plugin_table: bool = false,
    /// The rows of the last round, for each number of requests.
    last: [PluginGroupDepths.MAX_SUPPORTED_REQUESTS + 1]u8 = @splat(0),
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
        if (requests < 2 or requests > self.max_requests or requests > PluginGroupDepths.MAX_SUPPORTED_REQUESTS) return 1;
        if (self.use_plugin_table) {
            const target = if (self.fixed > 0) self.fixed else PluginGroupDepths.configuredWidth(requests);
            const w = PluginGroupDepths.clampToGroupRows(requests, target, self.max_group_rows);
            self.last[requests] = @intCast(w);
            return w;
        }
        const most = Policy.draftRows(requests, self.max_requests);
        // Above the limit there is nothing to try, and nothing to remember.
        if (most < 2) return 1;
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

test "group_drafts: plugin depth table matches e5746bb3 at cap 16 and cap 512" {
    // At full 512-row cap: 4 rows at most counts, 3 at 4..7, 2 at 129..256.
    for ([_][2]u32{
        .{ 1, 1 },
        .{ 2, 4 },
        .{ 3, 4 },
        .{ 4, 3 },
        .{ 7, 3 },
        .{ 8, 4 },
        .{ 16, 4 },
        .{ 32, 4 },
        .{ 64, 4 },
        .{ 128, 4 },
        .{ 129, 2 },
        .{ 256, 2 },
        .{ 257, 1 },
    }) |c| {
        try testing.expectEqual(c[1], PluginGroupDepths.defaultWidthForCap(c[0], 512));
    }

    // At current 16-row cap: fits in a single <=16-row group (B=4 -> 3 = 12 rows, B=8 -> 2 = 16 rows).
    for ([_][2]u32{
        .{ 1, 1 },
        .{ 2, 4 },
        .{ 3, 4 },
        .{ 4, 3 },
        .{ 5, 3 },
        .{ 6, 2 },
        .{ 8, 2 },
        .{ 9, 1 },
    }) |c| {
        const w = PluginGroupDepths.defaultWidthForCap(c[0], 16);
        try testing.expectEqual(c[1], w);
        if (w > 1) try testing.expect(c[0] * w <= 16);
    }

    // GroupDrafts with plugin table enabled selects W4=3 directly without bandit probing.
    var gd: GroupDrafts = .{ .max_requests = 8, .max_group_rows = 16, .use_plugin_table = true };
    try testing.expectEqual(@as(u32, 4), gd.rows(2));
    try testing.expectEqual(@as(u32, 3), gd.rows(4));
    try testing.expectEqual(@as(u32, 2), gd.rows(8));
    try testing.expectEqual(@as(u32, 1), gd.rows(9));
}

test "group_drafts: rightPadRaggedTrees pads linear chains and clamps accept_cap" {
    var trees = [_]spec_tree.SpecTree{
        try spec_tree.SpecTree.fromLinearChain(10, &.{ 11, 12, 13 }),
        try spec_tree.SpecTree.fromLinearChain(20, &.{21}),
        try spec_tree.SpecTree.fromLinearChain(30, &.{}),
    };
    var orig_w: [3]u32 = @splat(0);
    const out = rightPadRaggedTrees(&trees, &orig_w, true);
    try testing.expect(out.padded);
    try testing.expectEqual(@as(u32, 4), out.uniform_w);
    try testing.expectEqualSlices(u32, &.{ 4, 2, 1 }, &orig_w);
    for (&trees) |*tr| {
        try testing.expectEqual(@as(u16, 4), tr.len);
        try testing.expect(tr.isLinearChain());
    }
    try testing.expectEqualSlices(u32, &.{ 20, 21, 0, 0 }, trees[1].tokens[0..4]);
    try testing.expectEqualSlices(u32, &.{ 30, 0, 0, 0 }, trees[2].tokens[0..4]);

    // Even if target argmax predicts dummy token 0 at padded positions, effectiveAcceptCap blocks it.
    const cap1 = effectiveAcceptCap(orig_w[1], 3);
    try testing.expectEqual(@as(u32, 1), cap1);
    const argmax1 = [_]u32{ 21, 0, 0, 0 };
    const v1 = try spec_decode.verifyLinearGreedyUpTo(20, trees[1].tokens[1 .. 1 + cap1], argmax1[0 .. 1 + cap1], &.{}, 50);
    try testing.expectEqual(@as(u32, 1), v1.accepted);
    try testing.expectEqual(@as(u32, 2), v1.k_commit);

    const cap2 = effectiveAcceptCap(orig_w[2], 3);
    try testing.expectEqual(@as(u32, 0), cap2);
    // A 1-row lane (`cap2 == 0`) takes only its root argmax (0 drafts verified; dummy token 0 ignored).
    try testing.expectError(error.InvalidShape, spec_decode.verifyLinearGreedyUpTo(30, trees[2].tokens[1 .. 1 + cap2], &.{0}, &.{}, 50));

    // Uniform chains return padded=false with uniform_w set.
    var same = [_]spec_tree.SpecTree{
        try spec_tree.SpecTree.fromLinearChain(1, &.{ 2, 3 }),
        try spec_tree.SpecTree.fromLinearChain(4, &.{ 5, 6 }),
    };
    var ow2: [2]u32 = @splat(0);
    const u_out = rightPadRaggedTrees(&same, &ow2, true);
    try testing.expect(!u_out.padded);
    try testing.expectEqual(@as(u32, 3), u_out.uniform_w);
}
