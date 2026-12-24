// SPDX-License-Identifier: Apache-2.0
//! Shared runtime slow/generic fallback guard (`MLX_SERVE_QWEN4_FALLBACK_DEBUG=warn|strict|off`).
//!
//! Zero-overhead on fast paths; called ONLY when real-model (`H >= 2048`) execution enters
//! a slow or generic fallback path. Also emits to `qwen4_model.kernel_hook` when compiled
//! with `-Dkernel-debug-hook` (comptime no-op in default ReleaseFast builds).

const std = @import("std");
const qwen4_model = @import("qwen4_model");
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

pub fn fallbackDebugMode() FallbackDebugMode {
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

/// Test/internal seam for overriding `fallbackDebugMode()` deterministically (e.g. during
/// load-time AOT pipeline prewarming or unit tests).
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

/// Loudly reports (and in `strict` mode fails closed on) any real-model (`H >= 2048`)
/// entry into a slow/generic fallback path. Zero overhead on fast paths.
pub fn guardSlowFallback(
    site: FallbackSite,
    cfg: config.Config,
    layer_opt: ?usize,
    m_rows: u32,
    active_route: route.ActiveRoute,
    detail: []const u8,
) GuardError!void {
    return guardSlowFallbackRaw(site, cfg.hidden_size >= 2048, layer_opt, m_rows, @tagName(active_route), detail);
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
