// SPDX-License-Identifier: Apache-2.0
//! Debug-only per-kernel dispatch logging hook for `quicksilver-ai/qwen4`.
//!
//! Compile-time gated by `-Dkernel-debug-hook` (default: `true` in `.Debug`, `false` in `Release*`):
//!   - When `ENABLED == false` (production `ReleaseFast`): `emit(...)` is an empty `inline fn` ->
//!     ZERO instructions, ZERO branches, ZERO runtime overhead.
//!   - When `ENABLED == true` (`.Debug` or `-Dkernel-debug-hook=true`):
//!     1. Callers/tests can install a custom hook callback via `setHook(Hook{ .ctx = ..., .func = ... })`
//!        to inspect or assert every kernel dispatched in a step (e.g. verifying zero slow fallbacks).
//!     2. With no custom hook installed, `MLX_SERVE_QWEN4_KERNEL_LOG=1` (`all`) logs every dispatched
//!        kernel to stderr; `MLX_SERVE_QWEN4_KERNEL_LOG=fallback` logs only `is_fallback == true`.

const std = @import("std");
const build_opts = @import("qwen4_build_opts");

pub const ENABLED: bool = build_opts.kernel_debug_hook;

pub const Event = struct {
    kernel: []const u8,
    stage: []const u8 = "",
    layer: ?u32 = null,
    m_rows: u32 = 0,
    grid: [3]u32 = .{ 0, 0, 0 },
    tg: [3]u32 = .{ 0, 0, 0 },
    is_fallback: bool = false,
    detail: []const u8 = "",
};

pub const HookFn = *const fn (ctx: ?*anyopaque, ev: Event) void;

pub const Hook = struct {
    ctx: ?*anyopaque = null,
    func: HookFn,
};

const EnvLogMode = enum(u8) {
    off = 1,
    fallbacks = 2,
    all = 3,
};

var g_hook_mu: std.atomic.Mutex = .unlocked;
var g_hook: ?Hook = null;
var g_env_mode: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=fallbacks, 3=all

pub fn setHook(hook: ?Hook) void {
    if (!ENABLED) return;
    while (!g_hook_mu.tryLock()) std.atomic.spinLoopHint();
    defer g_hook_mu.unlock();
    g_hook = hook;
}

pub fn getHook() ?Hook {
    if (!ENABLED) return null;
    while (!g_hook_mu.tryLock()) std.atomic.spinLoopHint();
    defer g_hook_mu.unlock();
    return g_hook;
}

fn envLogMode() EnvLogMode {
    const cached = g_env_mode.load(.monotonic);
    if (cached != 0) return @enumFromInt(cached);
    const mode: EnvLogMode = if (std.c.getenv("MLX_SERVE_QWEN4_KERNEL_LOG")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, val, "1") or std.ascii.eqlIgnoreCase(val, "all") or std.ascii.eqlIgnoreCase(val, "on")) break :blk .all;
        if (std.ascii.eqlIgnoreCase(val, "fallback") or std.ascii.eqlIgnoreCase(val, "fallbacks")) break :blk .fallbacks;
        break :blk .off;
    } else .off;
    g_env_mode.store(@intFromEnum(mode), .monotonic);
    return mode;
}

pub fn defaultStderrHook(_: ?*anyopaque, ev: Event) void {
    std.debug.print(
        "qwen4[kernel]: kernel={s} stage={s} layer={?d} m={d} grid=({d},{d},{d}) tg=({d},{d},{d}) fallback={} detail={s}\n",
        .{
            ev.kernel,
            ev.stage,
            ev.layer,
            ev.m_rows,
            ev.grid[0],
            ev.grid[1],
            ev.grid[2],
            ev.tg[0],
            ev.tg[1],
            ev.tg[2],
            ev.is_fallback,
            ev.detail,
        },
    );
}

fn emitActive(ev: Event) void {
    if (getHook()) |h| {
        h.func(h.ctx, ev);
        return;
    }
    switch (envLogMode()) {
        .off => {},
        .fallbacks => if (ev.is_fallback) defaultStderrHook(null, ev),
        .all => defaultStderrHook(null, ev),
    }
}

/// Emits a per-kernel dispatch event through the installed debug hook.
/// Compiles to a zero-instruction no-op when `ENABLED == false` (`Release*` default).
pub inline fn emit(ev: Event) void {
    if (!ENABLED) return;
    emitActive(ev);
}

test "kernel_hook: custom hook captures kernel & fallback events in Debug builds" {
    const testing = std.testing;
    const Capture = struct {
        count: usize = 0,
        fallbacks: usize = 0,
        last_kernel: []const u8 = "",
        last_gx: u32 = 0,

        fn onEvent(raw_ctx: ?*anyopaque, ev: Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw_ctx.?));
            self.count += 1;
            if (ev.is_fallback) self.fallbacks += 1;
            self.last_kernel = ev.kernel;
            self.last_gx = ev.grid[0];
        }
    };

    var cap: Capture = .{};
    setHook(.{ .ctx = &cap, .func = Capture.onEvent });
    defer setHook(null);

    emit(.{
        .kernel = "qwen4_hint8_moe_decode_s1",
        .stage = "moe_m1",
        .m_rows = 1,
        .grid = .{ 128, 8, 1 },
        .tg = .{ 64, 1, 1 },
    });
    emit(.{
        .kernel = "moe_m1_generic",
        .stage = "slow_fallback",
        .m_rows = 1,
        .is_fallback = true,
        .detail = "bf16",
    });

    if (ENABLED) {
        try testing.expectEqual(@as(usize, 2), cap.count);
        try testing.expectEqual(@as(usize, 1), cap.fallbacks);
        try testing.expectEqualStrings("moe_m1_generic", cap.last_kernel);
    } else {
        try testing.expectEqual(@as(usize, 0), cap.count);
    }
}
