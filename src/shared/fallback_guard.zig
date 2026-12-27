// SPDX-License-Identifier: Apache-2.0
//! Shared runtime slow/generic fallback guard (`MLX_SERVE_QWEN4_FALLBACK_DEBUG=warn|strict|off`).
//!
//! Zero-overhead on fast paths; called ONLY when real-model (`H >= 2048`) execution enters
//! a slow or generic fallback path. Also emits to `qwen4_model.kernel_hook` when compiled
//! with `-Dkernel-debug-hook` (comptime no-op in default ReleaseFast builds).

const std = @import("std");
const qwen4_model = @import("qwen4_model");
const turbonax_gdn = @import("turbonax_gdn");
const config = @import("../config.zig");
const route = @import("../route.zig");

/// Controls how real-model (`H >= 2048`) slow/generic fallback paths behave:
///   - `off` (`0`): silent (opt-out)
///   - `warn` (default): logs `qwen4[SLOW_FALLBACK]` once per fallback site with exact layer/m/route/detail tags
///   - `strict` (`1` / `strict` / `fail`): logs `qwen4[SLOW_FALLBACK_REFUSED]` and returns `error.SlowFallbackRefused`!
pub const FallbackDebugMode = enum(u8) {
    off = 1,
    warn = 2,
    strict = 3,
};

pub const FallbackSite = enum(u5) {
    moe_m1_generic = 0,
    moe_trunk_generic = 1,
    gdn_scalar_fallback = 2,
    attn_unfused_prep = 3,
    lm_head_spec_no_q2 = 4,
    attn_unfused_gate_oproj = 5,
    hc_legacy_fallback = 6,
    spec_commit_replay_fallback = 7,
    dflash2_lm_head_no_q2 = 8,
    linear_staging_gemv = 9,
    linear_staging_dense = 10,
    q4_g64_row_inv_fallback = 11,
    linear_staging_h256_rot = 12,
    qsa_sparse_fallback = 13,
};

pub const GuardError = error{SlowFallbackRefused};

var g_fallback_debug_mode: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=warn(default), 3=strict
var g_fallback_warned_mask: std.atomic.Value(u32) = .init(0);
threadlocal var tl_fallback_debug_override: u8 = 0; // 0=inherit process mode, 1=off, 2=warn, 3=strict

/// RAII handle returned by `pushScopedFallbackDebugMode`; restores the calling thread's
/// prior override without mutating process-global fallback state or warned-site tracking.
pub const ScopedFallbackDebugMode = struct {
    prev: u8,

    pub fn restore(self: ScopedFallbackDebugMode) void {
        tl_fallback_debug_override = self.prev;
    }
};

/// Temporarily overrides `fallbackDebugMode()` on the calling thread only (e.g. during
/// build-time kernel capture or load-time `warmServedPipelines`), leaving concurrent live
/// models and process-global `g_fallback_debug_mode` / `g_fallback_warned_mask` untouched.
pub fn pushScopedFallbackDebugMode(mode: FallbackDebugMode) ScopedFallbackDebugMode {
    const prev = tl_fallback_debug_override;
    tl_fallback_debug_override = @intFromEnum(mode);
    return .{ .prev = prev };
}

pub fn fallbackDebugMode() FallbackDebugMode {
    if (tl_fallback_debug_override != 0) return @enumFromInt(tl_fallback_debug_override);
    const cached = g_fallback_debug_mode.load(.monotonic);
    if (cached != 0) return @enumFromInt(cached);
    const mode: FallbackDebugMode = if (std.c.getenv("MLX_SERVE_QWEN4_FALLBACK_DEBUG")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, val, "0") or std.ascii.eqlIgnoreCase(val, "off")) break :blk .off;
        if (std.mem.eql(u8, val, "1") or std.ascii.eqlIgnoreCase(val, "strict") or std.ascii.eqlIgnoreCase(val, "fail")) break :blk .strict;
        break :blk .warn;
    } else .warn;
    g_fallback_debug_mode.store(@intFromEnum(mode), .monotonic);
    return mode;
}

/// Test-only seam for overriding the process-global `fallbackDebugMode()` deterministically.
/// Runtime code (such as `served_capture.warmServedPipelines`) MUST use
/// `pushScopedFallbackDebugMode` so concurrent models in the same process are unaffected.
pub fn setFallbackDebugModeForTest(mode: ?FallbackDebugMode) void {
    g_fallback_debug_mode.store(if (mode) |m| @intFromEnum(m) else 0, .monotonic);
    g_fallback_warned_mask.store(0, .monotonic);
}

/// Core guard invoked on real-model (`is_real_model == true`) slow/generic fallback paths.
pub fn guardSlowFallbackRaw(
    site: FallbackSite,
    is_real_model: bool,
    layer_opt: ?usize,
    m_rows: u32,
    route_name: []const u8,
    detail: []const u8,
) GuardError!void {
    if (!is_real_model) return;
    qwen4_model.kernel_hook.emit(.{
        .kernel = @tagName(site),
        .stage = "slow_fallback",
        .layer = if (layer_opt) |l| @intCast(l) else null,
        .m_rows = m_rows,
        .is_fallback = true,
        .detail = detail,
    });
    const mode = fallbackDebugMode();
    if (mode == .off) return;
    const bit: u32 = @as(u32, 1) << @intFromEnum(site);
    const prev = g_fallback_warned_mask.fetchOr(bit, .monotonic);
    if (mode == .strict) {
        std.debug.print(
            "qwen4[SLOW_FALLBACK_REFUSED]: site={s} layer={?d} m={d} route={s} detail={s}\n",
            .{ @tagName(site), layer_opt, m_rows, route_name, detail },
        );
        return error.SlowFallbackRefused;
    }
    if ((prev & bit) == 0) {
        std.debug.print(
            "qwen4[SLOW_FALLBACK]: site={s} layer={?d} m={d} route={s} detail={s}\n",
            .{ @tagName(site), layer_opt, m_rows, route_name, detail },
        );
    }
}

/// Rows that the fused oQ4e decode and check steps take.
const OQ4E_FUSED_MAX_ROWS: u32 = 16;

/// Whether oQ4e has a faster path that a step of `m_rows` rows skipped to get to `site`.
fn oq4eHasFasterPath(site: FallbackSite, m_rows: u32) bool {
    return switch (site) {
        // Missing: a fused path for short prompt chunks, as HINT8 has.
        .gdn_scalar_fallback => m_rows <= OQ4E_FUSED_MAX_ROWS or m_rows >= turbonax_gdn.wy_prep.MIN_SEQ_LEN,
        // Missing: the joined q/k/v/index projection and the fused output gate for prefill (#145).
        .attn_unfused_prep, .attn_unfused_gate_oproj => m_rows <= OQ4E_FUSED_MAX_ROWS,
        // Bench only (#146): BF16 sparse prefill is the path under test, not a fallback.
        .qsa_sparse_fallback => m_rows == 1,
        else => true,
    };
}

/// Loudly reports (and in `strict` mode fails closed on) any real-model (`H >= 2048`)
/// entry into a slow/generic fallback path. Zero overhead on fast paths.
/// Silent where the route has no faster path to take.
pub fn guardSlowFallback(
    site: FallbackSite,
    cfg: config.Config,
    layer_opt: ?usize,
    m_rows: u32,
    active_route: route.ActiveRoute,
    detail: []const u8,
) GuardError!void {
    if (active_route == .oq4e and !oq4eHasFasterPath(site, m_rows)) return;
    return guardSlowFallbackRaw(site, cfg.hidden_size >= 2048, layer_opt, m_rows, @tagName(active_route), detail);
}

test "fallback_guard: on oQ4e a site is refused only where a faster path exists (#146)" {
    const scope = pushScopedFallbackDebugMode(.strict);
    defer scope.restore();
    var cfg: config.Config = .{};
    cfg.hidden_size = 2048;

    const Case = struct { site: FallbackSite, rows: u32, refused: bool };
    for ([_]Case{
        .{ .site = .gdn_scalar_fallback, .rows = 16, .refused = true },
        .{ .site = .gdn_scalar_fallback, .rows = 17, .refused = false },
        .{ .site = .gdn_scalar_fallback, .rows = 63, .refused = false },
        .{ .site = .gdn_scalar_fallback, .rows = 64, .refused = true },
        .{ .site = .attn_unfused_prep, .rows = 16, .refused = true },
        .{ .site = .attn_unfused_prep, .rows = 2048, .refused = false },
        .{ .site = .attn_unfused_gate_oproj, .rows = 16, .refused = true },
        .{ .site = .attn_unfused_gate_oproj, .rows = 2048, .refused = false },
        .{ .site = .moe_trunk_generic, .rows = 2048, .refused = true },
        .{ .site = .lm_head_spec_no_q2, .rows = 1, .refused = true },
    }) |c| {
        const want: GuardError!void = if (c.refused) error.SlowFallbackRefused else {};
        try std.testing.expectEqual(want, guardSlowFallback(c.site, cfg, 0, c.rows, .oq4e, "test"));
        try std.testing.expectError(error.SlowFallbackRefused, guardSlowFallback(c.site, cfg, 0, c.rows, .hint8, "test"));
    }
}

test "fallback_guard: strict refuses real-model sites and ignores synthetic H < 2048" {
    const prev = fallbackDebugMode();
    defer setFallbackDebugModeForTest(prev);

    setFallbackDebugModeForTest(.strict);
    var small_cfg: config.Config = .{};
    small_cfg.hidden_size = 512;
    try guardSlowFallback(.linear_staging_dense, small_cfg, 0, 16, .hint8, "synthetic");

    var real_cfg: config.Config = .{};
    real_cfg.hidden_size = 2048;
    try std.testing.expectError(
        error.SlowFallbackRefused,
        guardSlowFallback(.dflash2_lm_head_no_q2, real_cfg, null, 7, .hint8, "no_q2"),
    );
    try std.testing.expectError(
        error.SlowFallbackRefused,
        guardSlowFallbackRaw(.linear_staging_gemv, true, null, 1, "hint8", "staging_gemv"),
    );

    setFallbackDebugModeForTest(.off);
    try guardSlowFallback(.spec_commit_replay_fallback, real_cfg, null, 3, .hint8, "replay");
}

test "fallback_guard: pushScopedFallbackDebugMode isolates calling thread and preserves global state" {
    const prev = fallbackDebugMode();
    defer setFallbackDebugModeForTest(prev);

    setFallbackDebugModeForTest(.strict);
    // Mark a warned bit so we verify scoped override never resets g_fallback_warned_mask.
    _ = guardSlowFallbackRaw(.moe_trunk_generic, true, 0, 1, "hint8", "seed") catch {};
    const bit: u32 = @as(u32, 1) << @intFromEnum(FallbackSite.moe_trunk_generic);
    try std.testing.expect((g_fallback_warned_mask.load(.monotonic) & bit) != 0);

    // Nested scopes on the same thread restore cleanly without touching global mode or mask.
    {
        const outer = pushScopedFallbackDebugMode(.off);
        defer outer.restore();
        try std.testing.expectEqual(FallbackDebugMode.off, fallbackDebugMode());
        try guardSlowFallbackRaw(.moe_trunk_generic, true, 0, 1, "hint8", "suppressed");

        const inner = pushScopedFallbackDebugMode(.warn);
        defer inner.restore();
        try std.testing.expectEqual(FallbackDebugMode.warn, fallbackDebugMode());
    }
    try std.testing.expectEqual(FallbackDebugMode.strict, fallbackDebugMode());
    try std.testing.expect((g_fallback_warned_mask.load(.monotonic) & bit) != 0);

    // Concurrent thread isolation: another thread toggling scoped `.off` never weakens `.strict`.
    const Shared = struct {
        stop: std.atomic.Value(bool) = .init(false),
        failures: std.atomic.Value(usize) = .init(0),
        checks: std.atomic.Value(usize) = .init(0),
    };
    var shared: Shared = .{};
    const worker = try std.Thread.spawn(.{}, struct {
        fn run(s: *Shared) void {
            var guard_calls: usize = 0;
            while (!s.stop.load(.acquire)) {
                if (fallbackDebugMode() != .strict) {
                    _ = s.failures.fetchAdd(1, .monotonic);
                }
                if (guard_calls < 4) {
                    const res = guardSlowFallbackRaw(.linear_staging_gemv, true, null, 1, "hint8", "live");
                    if (res != error.SlowFallbackRefused) {
                        _ = s.failures.fetchAdd(1, .monotonic);
                    }
                    guard_calls += 1;
                }
                _ = s.checks.fetchAdd(1, .release);
                std.Thread.yield() catch {};
            }
        }
    }.run, .{&shared});

    // Wait until the worker has completed at least one check before starting the loop so heavy
    // host scheduling load cannot finish all 2000 rounds and set `stop` before `worker` runs.
    while (shared.checks.load(.acquire) == 0) {
        std.Thread.yield() catch {};
    }

    var i: usize = 0;
    while (i < 2000) : (i += 1) {
        const sc = pushScopedFallbackDebugMode(.off);
        defer sc.restore();
        if (fallbackDebugMode() != .off) {
            shared.stop.store(true, .release);
            worker.join();
            return error.TestUnexpectedResult;
        }
        try guardSlowFallbackRaw(.linear_staging_gemv, true, null, 1, "hint8", "scoped_off");
    }
    shared.stop.store(true, .release);
    worker.join();

    try std.testing.expectEqual(@as(usize, 0), shared.failures.load(.monotonic));
    try std.testing.expect(shared.checks.load(.monotonic) > 0);
    try std.testing.expectEqual(FallbackDebugMode.strict, fallbackDebugMode());
    try std.testing.expect((g_fallback_warned_mask.load(.monotonic) & bit) != 0);
}
