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
/// `qwen4_hint8.env`, `qwen4_hint4l.env`, `mtp.zig:135-142`): rounds `n_lanes` UP to the next
/// power of two (`2, 4, 8, 16, 32, 64, 128, 256`), selects pack-family defaults (`.hint8`: `W4=4`;
/// `.hint4l`: `W4=3`; `W2=4, W8..W128=4, W256=2`), and clamps by the opened engine's active
/// per-step row cap (`max_group_rows`).
pub const PluginGroupDepths = struct {
    pub const MAX_SUPPORTED_REQUESTS: u32 = 256;
    pub const MAX_RAGGED_PAD_WIDTH: u32 = 8;

    comptime {
        std.debug.assert(MAX_SUPPORTED_REQUESTS == Policy.MAX_STEP_REQUESTS);
    }

    pub const PackFamily = enum {
        hint4l,
        hint8,
    };

    /// Maps a loaded `step_kernels.Pack` to the plugin env-file family (decision `1798768418850-0`):
    /// packs with HINT8 experts take `qwen4_hint8.env` (`W4=4`), while `.hint4l` and all HINTv2
    /// packs (`.hint4v2_s16d16` E4 plus E2/E3/E5/E6) take `qwen4_hint4l.env` (`W4=3`).
    /// `MLX_SERVE_QWEN4_GROUP_W4` overrides directly for A/B cells.
    pub fn packFamilyFor(pack: step_kernels.Pack) PackFamily {
        return switch (pack) {
            .hint8 => .hint8,
            .hint4l, .hint2v2_s4d8, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .oq4e => .hint4l,
        };
    }

    /// Exact plugin bucket rule (`e5746bb3:mtp.zig:135-142`): round `n_lanes` UP to the next
    /// power of two (`2, 4, 8, 16, 32, 64, 128, 256`), returning `null` outside `2..256`.
    pub fn bucketForLanes(n_lanes: u32) ?u32 {
        if (n_lanes < 2 or n_lanes > MAX_SUPPORTED_REQUESTS) return null;
        return std.math.ceilPowerOfTwoAssert(u32, n_lanes);
    }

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

    /// Pure default table from `e5746bb3` (`qwen4_hint8.env` / `qwen4_hint4l.env`), using the exact
    /// power-of-two round-up bucket rule, independent of env vars:
    ///   - `bucket == 2` (`B = 2`): `4`
    ///   - `bucket == 4` (`B = 3..4`): `4` on `.hint8`, `3` on `.hint4l`
    ///   - `bucket in {8, 16, 32, 64, 128}` (`B = 5..128`): `4`
    ///   - `bucket == 256` (`B = 129..256`): `2`
    pub fn rawDefaultWidth(n_lanes: u32, family: PackFamily) u32 {
        const bucket = bucketForLanes(n_lanes) orelse return 1;
        return switch (bucket) {
            2 => 4,
            4 => if (family == .hint8) 4 else 3,
            8, 16, 32, 64, 128 => 4,
            256 => 2,
            else => unreachable,
        };
    }

    pub const NUM_BUCKETS: usize = 8;
    pub const BUCKETS = [NUM_BUCKETS]u32{ 2, 4, 8, 16, 32, 64, 128, 256 };
    pub const BUCKET_ENV_NAMES = [NUM_BUCKETS][*:0]const u8{
        "MLX_SERVE_QWEN4_GROUP_W2",
        "MLX_SERVE_QWEN4_GROUP_W4",
        "MLX_SERVE_QWEN4_GROUP_W8",
        "MLX_SERVE_QWEN4_GROUP_W16",
        "MLX_SERVE_QWEN4_GROUP_W32",
        "MLX_SERVE_QWEN4_GROUP_W64",
        "MLX_SERVE_QWEN4_GROUP_W128",
        "MLX_SERVE_QWEN4_GROUP_W256",
    };

    /// Smallest lane count `n_lanes` that rounds up into `bucket` (`2 -> 2`, `4 -> 3`, `8 -> 5`, ..., `256 -> 129`).
    pub fn minLanesForBucket(bucket: u32) u32 {
        return if (bucket == 2) 2 else bucket / 2 + 1;
    }

    fn bucketIndex(bucket: u32) usize {
        return switch (bucket) {
            2 => 0,
            4 => 1,
            8 => 2,
            16 => 3,
            32 => 4,
            64 => 5,
            128 => 6,
            256 => 7,
            else => unreachable,
        };
    }

    /// Resolves effective per-bucket widths for `family`: `overrides[i] == 0` takes the pack-family
    /// default `rawDefaultWidth(BUCKETS[i], family)`, while `1..GROUP_DRAFT_MAX_ROWS` pins the bucket.
    pub fn resolveWidths(family: PackFamily, overrides: [NUM_BUCKETS]u32) [NUM_BUCKETS]u32 {
        var out: [NUM_BUCKETS]u32 = undefined;
        for (BUCKETS, 0..) |bucket, i| {
            out[i] = if (overrides[i] > 0) overrides[i] else rawDefaultWidth(bucket, family);
        }
        return out;
    }

    /// Formats the effective group width table for the `.hint8` open host log so operators always
    /// see what `group_w2..group_w256=0` resolved to for the loaded pack family.
    pub fn formatEffectiveWidths(
        buf: []u8,
        family: PackFamily,
        widths: [NUM_BUCKETS]u32,
        auto_w: bool,
    ) []const u8 {
        if (auto_w) {
            return std.fmt.bufPrint(buf, "qwen4: group_widths ({s}): auto_w=true", .{@tagName(family)}) catch "";
        }
        return std.fmt.bufPrint(
            buf,
            "qwen4: group_widths ({s}): w2={d} w4={d} w8={d} w16={d} w32={d} w64={d} w128={d} w256={d}",
            .{ @tagName(family), widths[0], widths[1], widths[2], widths[3], widths[4], widths[5], widths[6], widths[7] },
        ) catch "";
    }

    /// Reads all 8 bucket width overrides once at engine open so per-step planning never calls `getenv`.
    pub fn loadConfiguredWidths(family: PackFamily) [NUM_BUCKETS]u32 {
        var out: [NUM_BUCKETS]u32 = undefined;
        for (BUCKETS, BUCKET_ENV_NAMES, 0..) |bucket, env_name, i| {
            out[i] = parseEnvWidth(env_name, rawDefaultWidth(bucket, family));
        }
        return out;
    }

    /// Environment-overridable plugin width table (`MLX_SERVE_QWEN4_GROUP_W2..W256`), using the
    /// exact power-of-two round-up bucket rule and pack-family default.
    pub fn configuredWidth(n_lanes: u32, family: PackFamily) u32 {
        const bucket = bucketForLanes(n_lanes) orelse return 1;
        const def = rawDefaultWidth(n_lanes, family);
        return switch (bucket) {
            2 => parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W2", def),
            4 => parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W4", def),
            8 => parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W8", def),
            16 => parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W16", def),
            32 => parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W32", def),
            64 => parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W64", def),
            128 => parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W128", def),
            256 => parseEnvWidth("MLX_SERVE_QWEN4_GROUP_W256", def),
            else => unreachable,
        };
    }

    pub fn cachedWidth(n_lanes: u32, widths: [NUM_BUCKETS]u32) u32 {
        const bucket = bucketForLanes(n_lanes) orelse return 1;
        return widths[bucketIndex(bucket)];
    }

    /// Clamps a target per-request width `raw_w` so `n_lanes * w <= max_group_rows` when a step
    /// must fit in one GPU group (returns `1` when even 2 rows/request would exceed `max_group_rows`).
    pub fn clampToGroupRows(n_lanes: u32, raw_w: u32, max_group_rows: u32) u32 {
        if (n_lanes <= 1 or raw_w <= 1) return 1;
        const cap_per_req = max_group_rows / n_lanes;
        if (cap_per_req < 2) return 1;
        return @min(raw_w, cap_per_req);
    }

    /// Default width for `family` clamped to `max_group_rows`.
    pub fn defaultWidthForCap(n_lanes: u32, max_group_rows: u32, family: PackFamily) u32 {
        return clampToGroupRows(n_lanes, rawDefaultWidth(n_lanes, family), max_group_rows);
    }

    /// Whether online auto-planning overrides the static plugin table (`MLX_SERVE_QWEN4_GROUP_AUTO_W`, default OFF).
    pub fn autoPlannerEnabled() bool {
        return parseEnvBool("MLX_SERVE_QWEN4_GROUP_AUTO_W", false);
    }

    /// Whether ragged linear chains right-pad with dummy `0` to uniform `max_w` (`MLX_SERVE_QWEN4_GROUP_RAGGED_PAD`, default ON).
    pub fn raggedPadEnabled() bool {
        return parseEnvBool("MLX_SERVE_QWEN4_GROUP_RAGGED_PAD", true);
    }

    var g_group_max_copy_w_cache: std.atomic.Value(i32) = .init(-2); // -2=unset, -1=default(target_w), 0=uncap, >0=cap

    /// Pure per-lane row budget for prompt/history copy drafts given the opened engine's
    /// resolved `group_max_copy_w` setting (`-1` = `target_w`, `0` = uncap up to `MAX_VERIFY_TOKENS`,
    /// `1..MAX_VERIFY_TOKENS` = explicit cap).
    pub fn groupMaxCopyWFor(setting: i32, target_w: u32) u32 {
        if (setting == 0) return spec_decode.MAX_VERIFY_TOKENS;
        if (setting > 0) return @min(@as(u32, @intCast(setting)), spec_decode.MAX_VERIFY_TOKENS);
        return @min(target_w, spec_decode.MAX_VERIFY_TOKENS);
    }

    /// Per-lane row budget for prompt/history copy drafts in a group round
    /// (`MLX_SERVE_QWEN4_GROUP_MAX_COPY_W`, default `target_w`, `0` = uncap up to `MAX_VERIFY_TOKENS`).
    /// Exact port of `CommunityServe/plugins` `groupMaxCopyW` (`e5746bb3:mtp.zig:162-175`, MIT).
    pub fn groupMaxCopyW(target_w: u32) u32 {
        var cached = g_group_max_copy_w_cache.load(.monotonic);
        if (cached == -2) {
            cached = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_MAX_COPY_W")) |raw| blk: {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                const parsed = std.fmt.parseInt(i32, s, 10) catch -1;
                break :blk if (parsed == 0)
                    0
                else if (parsed > 0)
                    @min(parsed, @as(i32, @intCast(spec_decode.MAX_VERIFY_TOKENS)))
                else
                    -1;
            } else -1;
            g_group_max_copy_w_cache.store(cached, .monotonic);
        }
        return groupMaxCopyWFor(cached, target_w);
    }

    /// Test-only override for `g_group_max_copy_w_cache` (`-2`=unset, `-1`=default `target_w`, `0`=uncap, `>0`=cap).
    pub fn setGroupMaxCopyWOverrideForTest(val: i32) i32 {
        return g_group_max_copy_w_cache.swap(val, .monotonic);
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
    /// Per-step row ceiling for plain steps WITHOUT drafts (`MetalExecutor.groupRows()`).
    max_group_rows: u32 = Policy.A1_MAX_GROUP_ROWS,
    /// Per-step row ceiling for steps WITH drafts (`BatchGroupPolicy.configuredDraftGroupRows`).
    /// Defaults to `16` (`c1184b30` depths at 5..8 requests and no drafts at 9+ even when plain steps use 32 rows).
    draft_group_max_rows: u32 = Policy.DRAFT_GROUP_MAX_ROWS,
    /// Pack family selecting `qwen4_hint8.env` (`W4=4`) vs `qwen4_hint4l.env` (`W4=3`).
    pack_family: PluginGroupDepths.PackFamily = .hint8,
    /// When true, uses `PluginGroupDepths` static table; when false, uses `SplashGroupPlanner`.
    use_plugin_table: bool = false,
    /// Optional width table cached once at engine open (avoids per-step `getenv`).
    cached_widths: ?[PluginGroupDepths.NUM_BUCKETS]u32 = null,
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

    /// Active row ceiling for drafting steps: never exceeds `max_group_rows` or `draft_group_max_rows`.
    pub fn activeDraftMaxRows(self: *const GroupDrafts) u32 {
        return @min(self.max_group_rows, self.draft_group_max_rows);
    }

    /// Maximum rows per request allowed by `max_requests` and `activeDraftMaxRows()`.
    pub fn maxRowsPerRequest(self: *const GroupDrafts, requests: u32) u32 {
        if (requests < 2 or requests > self.max_requests or requests > PluginGroupDepths.MAX_SUPPORTED_REQUESTS) return 1;
        const cap_per_req = self.activeDraftMaxRows() / requests;
        if (cap_per_req < 2) return 1;
        return @min(cap_per_req, Policy.GROUP_DRAFT_MAX_ROWS);
    }

    /// The rows that each of `requests` requests asks for in the next round. 1 is a plain step.
    pub fn rows(self: *GroupDrafts, requests: u32) u32 {
        const most = self.maxRowsPerRequest(requests);
        if (most < 2) return 1;
        if (self.use_plugin_table) {
            const target = if (self.fixed > 0)
                self.fixed
            else if (self.cached_widths) |cw|
                PluginGroupDepths.cachedWidth(requests, cw)
            else
                PluginGroupDepths.configuredWidth(requests, self.pack_family);
            const w = PluginGroupDepths.clampToGroupRows(requests, target, self.activeDraftMaxRows());
            self.last[requests] = @intCast(w);
            return w;
        }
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
        if (self.maxRowsPerRequest(round.requests) < 2) return;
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

test "group_drafts: plugin depth table uses power-of-two round-up and pack family at caps 16, 32, and 512" {
    // Power-of-two round-up bucket rule (`e5746bb3:mtp.zig:135-142`): 2, 4, 8, 16, 32, 64, 128, 256.
    try testing.expectEqual(@as(?u32, null), PluginGroupDepths.bucketForLanes(1));
    try testing.expectEqual(@as(?u32, 2), PluginGroupDepths.bucketForLanes(2));
    try testing.expectEqual(@as(?u32, 4), PluginGroupDepths.bucketForLanes(3));
    try testing.expectEqual(@as(?u32, 4), PluginGroupDepths.bucketForLanes(4));
    try testing.expectEqual(@as(?u32, 8), PluginGroupDepths.bucketForLanes(5));
    try testing.expectEqual(@as(?u32, 8), PluginGroupDepths.bucketForLanes(6));
    try testing.expectEqual(@as(?u32, 8), PluginGroupDepths.bucketForLanes(7));
    try testing.expectEqual(@as(?u32, 8), PluginGroupDepths.bucketForLanes(8));
    try testing.expectEqual(@as(?u32, 16), PluginGroupDepths.bucketForLanes(9));
    try testing.expectEqual(@as(?u32, 16), PluginGroupDepths.bucketForLanes(16));
    try testing.expectEqual(@as(?u32, 32), PluginGroupDepths.bucketForLanes(17));
    try testing.expectEqual(@as(?u32, 64), PluginGroupDepths.bucketForLanes(33));
    try testing.expectEqual(@as(?u32, 128), PluginGroupDepths.bucketForLanes(65));
    try testing.expectEqual(@as(?u32, 256), PluginGroupDepths.bucketForLanes(129));
    try testing.expectEqual(@as(?u32, 256), PluginGroupDepths.bucketForLanes(256));
    try testing.expectEqual(@as(?u32, null), PluginGroupDepths.bucketForLanes(257));

    // At 512-row cap: HINT4L uses W4=3 for 3..4 and W8=4 for 5..8 (not 3 at 5..7!).
    for ([_][3]u32{
        // { n_lanes, hint4l_w, hint8_w }
        .{ 1, 1, 1 },
        .{ 2, 4, 4 },
        .{ 3, 3, 4 },
        .{ 4, 3, 4 },
        .{ 5, 4, 4 },
        .{ 6, 4, 4 },
        .{ 7, 4, 4 },
        .{ 8, 4, 4 },
        .{ 16, 4, 4 },
        .{ 32, 4, 4 },
        .{ 64, 4, 4 },
        .{ 128, 4, 4 },
        .{ 129, 2, 2 },
        .{ 256, 2, 2 },
        .{ 257, 1, 1 },
    }) |c| {
        try testing.expectEqual(c[1], PluginGroupDepths.defaultWidthForCap(c[0], 512, .hint4l));
        try testing.expectEqual(c[2], PluginGroupDepths.defaultWidthForCap(c[0], 512, .hint8));
    }

    // At 32-row cap: 6 requests get 4 rows (24 <= 32) and 8 requests get 4 rows (32 <= 32) on both families.
    for ([_][3]u32{
        .{ 2, 4, 4 },
        .{ 3, 3, 4 },
        .{ 4, 3, 4 },
        .{ 6, 4, 4 },
        .{ 8, 4, 4 },
        .{ 16, 2, 2 },
        .{ 17, 1, 1 },
    }) |c| {
        try testing.expectEqual(c[1], PluginGroupDepths.defaultWidthForCap(c[0], 32, .hint4l));
        try testing.expectEqual(c[2], PluginGroupDepths.defaultWidthForCap(c[0], 32, .hint8));
    }

    // At 16-row cap: fits in one <=16-row step (`B=4` gets 4 on `.hint8`, 3 on `.hint4l`).
    for ([_][3]u32{
        .{ 1, 1, 1 },
        .{ 2, 4, 4 },
        .{ 3, 3, 4 },
        .{ 4, 3, 4 },
        .{ 5, 3, 3 },
        .{ 6, 2, 2 },
        .{ 8, 2, 2 },
        .{ 9, 1, 1 },
    }) |c| {
        const w4l = PluginGroupDepths.defaultWidthForCap(c[0], 16, .hint4l);
        const w8 = PluginGroupDepths.defaultWidthForCap(c[0], 16, .hint8);
        try testing.expectEqual(c[1], w4l);
        try testing.expectEqual(c[2], w8);
        if (w4l > 1) try testing.expect(c[0] * w4l <= 16);
        if (w8 > 1) try testing.expect(c[0] * w8 <= 16);
    }

    // GroupDrafts follows the engine-owned `max_group_rows` and `pack_family` (32-row cap gives 6x4 and 8x4).
    var gd16: GroupDrafts = .{ .max_requests = 8, .max_group_rows = 16, .pack_family = .hint8, .use_plugin_table = true };
    try testing.expectEqual(@as(u32, 4), gd16.rows(2));
    try testing.expectEqual(@as(u32, 4), gd16.rows(3));
    try testing.expectEqual(@as(u32, 4), gd16.rows(4));
    try testing.expectEqual(@as(u32, 2), gd16.rows(6));
    try testing.expectEqual(@as(u32, 2), gd16.rows(8));
    try testing.expectEqual(@as(u32, 1), gd16.rows(9));

    // Default two-limit rule (`draft_group_max_rows = 16`): even with `max_group_rows = 32` for plain steps,
    // 5..8 drafting stays at c1184b30 <=16-row widths (5->3, 6..8->2) and 9+ requests get no drafts (1).
    var gd32_default: GroupDrafts = .{ .max_requests = 16, .max_group_rows = 32, .pack_family = .hint4l, .use_plugin_table = true };
    try testing.expectEqual(@as(u32, 3), gd32_default.rows(3));
    try testing.expectEqual(@as(u32, 3), gd32_default.rows(4));
    try testing.expectEqual(@as(u32, 3), gd32_default.rows(5));
    try testing.expectEqual(@as(u32, 2), gd32_default.rows(6));
    try testing.expectEqual(@as(u32, 2), gd32_default.rows(8));
    try testing.expectEqual(@as(u32, 1), gd32_default.rows(9));
    try testing.expectEqual(@as(u32, 1), gd32_default.rows(16));

    // Explicit wide-draft override (`draft_group_max_rows = 32`) unlocks 6x4 and 8x4 for wide-kernel cells.
    var gd32_wide: GroupDrafts = .{ .max_requests = 8, .max_group_rows = 32, .draft_group_max_rows = 32, .pack_family = .hint4l, .use_plugin_table = true };
    try testing.expectEqual(@as(u32, 4), gd32_wide.rows(6));
    try testing.expectEqual(@as(u32, 4), gd32_wide.rows(8));
    try testing.expectEqual(@as(u32, 1), gd32_wide.rows(9));

    // 64-row wide-draft cells (`GROUP_ROWS=64`, `GROUP_DRAFT_ROWS=32/48/64`, `GROUP_DRAFT_REQUESTS=16/32`):
    // default `draft_group_max_rows = 16` still keeps 9+ requests at 1 even when `max_group_rows = 64`.
    var gd64_default: GroupDrafts = .{ .max_requests = 32, .max_group_rows = 64, .pack_family = .hint4l, .use_plugin_table = true };
    try testing.expectEqual(@as(u32, 1), gd64_default.rows(9));
    try testing.expectEqual(@as(u32, 1), gd64_default.rows(16));
    try testing.expectEqual(@as(u32, 1), gd64_default.rows(32));

    var gd64_16_w2: GroupDrafts = .{ .max_requests = 16, .max_group_rows = 64, .draft_group_max_rows = 32, .pack_family = .hint4l, .use_plugin_table = true };
    try testing.expectEqual(@as(u32, 2), gd64_16_w2.rows(16));
    try testing.expectEqual(@as(u32, 1), gd64_16_w2.rows(17));

    var gd64_16_w3: GroupDrafts = .{ .max_requests = 16, .max_group_rows = 64, .draft_group_max_rows = 48, .pack_family = .hint4l, .use_plugin_table = true };
    try testing.expectEqual(@as(u32, 3), gd64_16_w3.rows(16));

    var gd64_32: GroupDrafts = .{ .max_requests = 32, .max_group_rows = 64, .draft_group_max_rows = 64, .pack_family = .hint4l, .use_plugin_table = true };
    try testing.expectEqual(@as(u32, 4), gd64_32.rows(16));
    try testing.expectEqual(@as(u32, 2), gd64_32.rows(32));
    try testing.expectEqual(@as(u32, 1), gd64_32.rows(33));

    // 128-row wide-draft cells (`GROUP_ROWS=128`, `GROUP_DRAFT_ROWS=96/128`, `GROUP_DRAFT_REQUESTS=32` -> 32x3 and 32x4):
    var gd128_default: GroupDrafts = .{ .max_requests = 32, .max_group_rows = 128, .pack_family = .hint4l, .use_plugin_table = true };
    try testing.expectEqual(@as(u32, 1), gd128_default.rows(9));
    try testing.expectEqual(@as(u32, 1), gd128_default.rows(32));

    var gd128_32_w3: GroupDrafts = .{ .max_requests = 32, .max_group_rows = 128, .draft_group_max_rows = 96, .pack_family = .hint4l, .use_plugin_table = true };
    try testing.expectEqual(@as(u32, 3), gd128_32_w3.rows(32));
    try testing.expectEqual(@as(u32, 1), gd128_32_w3.rows(33));

    var gd128_32_w4: GroupDrafts = .{ .max_requests = 32, .max_group_rows = 128, .draft_group_max_rows = 128, .pack_family = .hint4l, .use_plugin_table = true };
    try testing.expectEqual(@as(u32, 4), gd128_32_w4.rows(16));
    try testing.expectEqual(@as(u32, 4), gd128_32_w4.rows(32));
    try testing.expectEqual(@as(u32, 1), gd128_32_w4.rows(33));

    // Pack mapping: HINT8 experts -> .hint8 (`W4=4`), HINT4L + HINTv2 (E2..E6) -> .hint4l (`W4=3`).
    try testing.expectEqual(PluginGroupDepths.PackFamily.hint4l, PluginGroupDepths.packFamilyFor(.hint4l));
    try testing.expectEqual(PluginGroupDepths.PackFamily.hint8, PluginGroupDepths.packFamilyFor(.hint8));
    try testing.expectEqual(PluginGroupDepths.PackFamily.hint4l, PluginGroupDepths.packFamilyFor(.hint4v2_s16d16));
    try testing.expectEqual(PluginGroupDepths.PackFamily.hint4l, PluginGroupDepths.packFamilyFor(.hint5v2_s16d16));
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

test "group_drafts: groupMaxCopyW matches plugin default, uncap, and explicit cap rules" {
    const prev = PluginGroupDepths.setGroupMaxCopyWOverrideForTest(-1);
    defer _ = PluginGroupDepths.setGroupMaxCopyWOverrideForTest(prev);

    try testing.expectEqual(@as(u32, 4), PluginGroupDepths.groupMaxCopyW(4));
    try testing.expectEqual(@as(u32, 3), PluginGroupDepths.groupMaxCopyW(3));

    _ = PluginGroupDepths.setGroupMaxCopyWOverrideForTest(0);
    try testing.expectEqual(spec_decode.MAX_VERIFY_TOKENS, PluginGroupDepths.groupMaxCopyW(4));

    _ = PluginGroupDepths.setGroupMaxCopyWOverrideForTest(6);
    try testing.expectEqual(@as(u32, 6), PluginGroupDepths.groupMaxCopyW(4));

    _ = PluginGroupDepths.setGroupMaxCopyWOverrideForTest(12);
    try testing.expectEqual(spec_decode.MAX_VERIFY_TOKENS, PluginGroupDepths.groupMaxCopyW(4));

    // Pure `groupMaxCopyWFor`, `minLanesForBucket`, `resolveWidths`, and `formatEffectiveWidths`.
    try testing.expectEqual(@as(u32, 4), PluginGroupDepths.groupMaxCopyWFor(-1, 4));
    try testing.expectEqual(spec_decode.MAX_VERIFY_TOKENS, PluginGroupDepths.groupMaxCopyWFor(0, 4));
    try testing.expectEqual(@as(u32, 6), PluginGroupDepths.groupMaxCopyWFor(6, 4));
    try testing.expectEqual(@as(u32, 2), PluginGroupDepths.minLanesForBucket(2));
    try testing.expectEqual(@as(u32, 3), PluginGroupDepths.minLanesForBucket(4));
    try testing.expectEqual(@as(u32, 5), PluginGroupDepths.minLanesForBucket(8));
    try testing.expectEqual(@as(u32, 33), PluginGroupDepths.minLanesForBucket(64));
    try testing.expectEqual(@as(u32, 129), PluginGroupDepths.minLanesForBucket(256));
    const resolved_h4l = PluginGroupDepths.resolveWidths(.hint4l, .{ 0, 0, 0, 0, 3, 0, 0, 0 });
    try testing.expectEqualSlices(u32, &.{ 4, 3, 4, 4, 3, 4, 4, 2 }, &resolved_h4l);
    const resolved_h8 = PluginGroupDepths.resolveWidths(.hint8, .{ 0, 0, 0, 0, 0, 0, 0, 0 });
    try testing.expectEqualSlices(u32, &.{ 4, 4, 4, 4, 4, 4, 4, 2 }, &resolved_h8);
    var fmt_buf: [160]u8 = undefined;
    try testing.expectEqualStrings(
        "qwen4: group_widths (hint4l): w2=4 w4=3 w8=4 w16=4 w32=3 w64=4 w128=4 w256=2",
        PluginGroupDepths.formatEffectiveWidths(&fmt_buf, .hint4l, resolved_h4l, false),
    );
    try testing.expectEqualStrings(
        "qwen4: group_widths (hint4l): auto_w=true",
        PluginGroupDepths.formatEffectiveWidths(&fmt_buf, .hint4l, resolved_h4l, true),
    );
}
