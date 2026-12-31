// SPDX-License-Identifier: Apache-2.0
//! Prompt reuse between chat turns (#80): the engine keeps the state of the last conversation, and a
//! next prompt that starts with the same tokens skips them.
//!
//! A first turn has the bits of the same prompt with `prompt_reuse` false. A turn that starts from a copy at a
//! chunk border has the bits of the same prompt with `cold = true`, which never reuses, because both read it in
//! the same steps. From a copy inside a step the prompt has other steps, so the GPU rounds differently.
//! Turn 2 never contains the answer of turn 1 unchanged, because a chat template drops the thinking. So
//! `history_len` marks the part of the prompt that the next turn repeats.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const oq4e_synth_pack = @import("oq4e_synth_pack.zig");
const synth_pack = @import("synth_pack.zig");
const layout = @import("hint_pack_layout.zig");
const hint_pack_write = @import("hint_pack_write.zig");

const testing = std.testing;
const abi = qwen4.engine_entry;
const exec = qwen4.metal_executor;
const drafter_dflash2 = qwen4.drafter_dflash2;
const TurnState = qwen4.turn_state.TurnState;
const VOCAB = oq4e_synth_pack.VOCAB;
const CONTEXT: u32 = 4096;
const MAX_TOKENS: u32 = 12;

fn noopLog(_: *anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
fn noopWake(_: *anyopaque) callconv(.c) void {}

const Answer = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = false,
    reason: abi.Reason = .failed,
    cached: u32 = 0,
    tokens: [96]u32 = @splat(0),
    len: usize = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    /// Filled after the prefill, on the thread of the worker.
    state: ?*DrafterState = null,
    /// Cancels the request after the prefill, when the copy is made, or at its third token. Or stops it
    /// there, as a host does at a stop word.
    cancel_on: ?*Model = null,
    cancel_at: Cancel = .no,

    const Cancel = enum { no, after_prefill, in_decode, stop_in_decode };

    fn onEvent(ctx: *anyopaque, id: u64, ev: *const abi.Event) callconv(.c) abi.Action {
        const self: *Answer = @ptrCast(@alignCast(ctx));
        if (self.cancel_on) |model| switch (self.cancel_at) {
            .no => {},
            .after_prefill => if (ev.kind == .prefilled) {
                model.engine.cancel.?(model.handle, id);
                return .stop;
            },
            .in_decode => if (ev.kind == .tokens and self.len >= 2) model.engine.cancel.?(model.handle, id),
            .stop_in_decode => if (ev.kind == .tokens and self.len >= 2) return .stop,
        };
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (ev.kind) {
            .prefilled => {
                self.cached = ev.cached;
                if (self.state) |state| state.read(abi.modelForTest(self.cancel_on.?.handle).?) catch |err| {
                    state.failed = err;
                };
            },
            .tokens => for (ev.tokensSlice()) |t| {
                if (self.len < self.tokens.len) {
                    self.tokens[self.len] = t;
                    self.len += 1;
                }
            },
            .finished => {
                self.done = true;
                self.reason = ev.reason;
                if (ev.has_stats != 0) {
                    self.drafted = ev.stats.drafted;
                    self.accepted = ev.stats.accepted;
                }
                self.cond.broadcast(io);
            },
            else => {},
        }
        return .go;
    }
};

const Model = struct {
    engine: abi.Engine,
    handle: *anyopaque,
    pack: Pack,
    next_id: u64 = 1,

    /// Runs one request to its end.
    fn ask(self: *Model, prompt: []const u32, cache: qwen4.vtable.CacheHint) !Answer {
        const answer = try self.run(prompt, cache, .{});
        try testing.expectEqual(abi.Reason.length, answer.reason);
        try testing.expectEqual(@as(usize, MAX_TOKENS), answer.len);
        return answer;
    }

    const RunOptions = struct { no_drafts: bool = false, cancel: Answer.Cancel = .no, max_tokens: u32 = MAX_TOKENS, state: ?*DrafterState = null };

    fn run(self: *Model, prompt: []const u32, cache: qwen4.vtable.CacheHint, options: RunOptions) !Answer {
        const io = std.Io.Threaded.global_single_threaded.io();
        var answer: Answer = .{ .cancel_on = self, .cancel_at = options.cancel, .state = options.state };
        const id = self.next_id;
        self.next_id += 1;
        const verdict = self.engine.submit.?(self.handle, id, &.{
            .prompt = qwen4.vtable.Span(u32).of(prompt),
            .max_tokens = options.max_tokens,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            .cache = cache,
            .no_drafts = options.no_drafts,
        }, .{ .ctx = @ptrCast(&answer), .event = Answer.onEvent });
        try testing.expect(verdict.isOk());
        answer.mu.lockUncancelable(io);
        while (!answer.done) answer.cond.waitUncancelable(io, &answer.mu);
        answer.mu.unlock(io);
        // The last event comes shortly before the engine is idle, and `trim` needs it idle.
        var status: abi.Status = .{};
        while (true) {
            self.engine.status.?(self.handle, &status);
            if (status.running == 0) break;
            try std.Thread.yield();
        }
        return answer;
    }
};

const Conversation = struct {
    turn1: []u32,
    turn2: []u32,
    /// Both turns start with the same `history` tokens.
    history: u32,

    /// Turn 1 is `history` tokens and an opener. Turn 2 is the same history, then another text.
    fn init(a: std.mem.Allocator, history: u32, new_tokens: u32) !Conversation {
        const turn1 = try a.alloc(u32, history + 3);
        const turn2 = try a.alloc(u32, history + new_tokens);
        for (turn1, 0..) |*t, i| t.* = @intCast((i * 17 + 11) % VOCAB);
        @memcpy(turn2[0..history], turn1[0..history]);
        for (turn2[history..], 0..) |*t, i| t.* = @intCast((i * 29 + 400) % VOCAB);
        std.debug.assert(turn2[history] != turn1[history]);
        return .{ .turn1 = turn1, .turn2 = turn2, .history = history };
    }
};

const Pack = enum {
    oq4e,
    /// Reads the PLE rows of the next chunk from disk during a step, also over the copy.
    oq4e_ple_cached,
    hint8,
    hint4l,
    hint4l_ple_cached,
    hint8_dflash2,
    hint4l_dflash2,
    hint4l_dflash2_ple_cached,
    // The packs with a packed trunk.
    hint6_e4,
    hint5_e3,
    hint4_e2,
    hint6_e4_dflash2,
    hint5_e3_dflash2,
    hint4_e2_dflash2,

    fn hasDFlash2(self: Pack) bool {
        return switch (self) {
            .hint8_dflash2, .hint4l_dflash2, .hint4l_dflash2_ple_cached, .hint6_e4_dflash2, .hint5_e3_dflash2, .hint4_e2_dflash2 => true,
            else => false,
        };
    }

    fn pleFromDisk(self: Pack) bool {
        return switch (self) {
            .oq4e_ple_cached, .hint4l_ple_cached, .hint4l_dflash2_ple_cached => true,
            else => false,
        };
    }

    fn files(self: Pack) !*const PackFiles {
        return PackFiles.of(switch (self) {
            .oq4e, .oq4e_ple_cached => .oq4e,
            .hint8 => .hint8,
            .hint8_dflash2 => .hint8_ple,
            .hint4l, .hint4l_ple_cached, .hint4l_dflash2, .hint4l_dflash2_ple_cached => .hint4l,
            .hint6_e4, .hint6_e4_dflash2 => .hint6_e4,
            .hint5_e3, .hint5_e3_dflash2 => .hint5_e3,
            .hint4_e2, .hint4_e2_dflash2 => .hint4_e2,
        });
    }

    fn options(self: Pack) []const u8 {
        return switch (self) {
            .oq4e => "{\"route\":\"oq4e\",\"prefill_chunk\":512}",
            .oq4e_ple_cached => "{\"route\":\"oq4e\",\"ple_mode\":\"cached\",\"prefill_chunk\":512}",
            .hint8, .hint4l, .hint6_e4, .hint5_e3, .hint4_e2 => "{\"route\":\"hint8\",\"draft_model\":\"\",\"prefill_chunk\":512}",
            .hint4l_ple_cached => "{\"route\":\"hint8\",\"draft_model\":\"\",\"ple_mode\":\"cached\",\"prefill_chunk\":512}",
            .hint8_dflash2, .hint4l_dflash2, .hint6_e4_dflash2, .hint5_e3_dflash2, .hint4_e2_dflash2 => "{\"route\":\"hint8\",\"draft_model\":\"../drafter\",\"prefill_chunk\":512}",
            .hint4l_dflash2_ple_cached => "{\"route\":\"hint8\",\"draft_model\":\"../drafter\",\"ple_mode\":\"cached\",\"prefill_chunk\":512}",
        };
    }
};

/// The files of the packs, written once for all tests, because that takes longer than most of them.
const PackFiles = struct {
    dir: []const u8 = "",
    config: []const u8 = "",
    failed: ?anyerror = null,

    /// `drafter` is the DFlash2 drafter of the HINT packs.
    const Kind = enum { oq4e, hint8, hint8_ple, hint4l, hint6_e4, hint5_e3, hint4_e2, drafter };
    const N = std.enums.values(Kind).len;
    var all: ?[N]PackFiles = null;
    var root_buf: [64]u8 = undefined;
    var root: []const u8 = "";

    fn of(kind: Kind) !*const PackFiles {
        if (all == null) {
            const started = Clock.now();
            root = try std.fmt.bufPrint(&root_buf, ".zig-cache/tmp/qwen4-issue80-packs-{d}", .{std.c.getpid()});
            all = @splat(.{});
            _ = atexit(remove);
            var threads: [N]std.Thread = undefined;
            for (&threads, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, write, .{@as(Kind, @enumFromInt(i))});
            for (threads) |t| t.join();
            std.debug.print("[#80 time]   packs written: {d:.1} s\n", .{Clock.seconds(started, Clock.now())});
        }
        for (&all.?) |*f| if (f.failed) |err| return err;
        return &all.?[@intFromEnum(kind)];
    }

    fn remove() callconv(.c) void {
        std.Io.Dir.cwd().deleteTree(std.Io.Threaded.global_single_threaded.io(), root) catch {};
    }

    fn write(kind: Kind) void {
        const files = &all.?[@intFromEnum(kind)];
        files.tryWrite(kind) catch |err| {
            files.failed = err;
        };
    }

    /// Three linear layers and one with full attention, as in the other packs.
    fn packedTrunk(kind: Kind) ?layout.Model {
        const experts: layout.ExpertKind, const trunk: layout.TrunkKind, const section = switch (kind) {
            .hint6_e4 => .{ .hint4v2_s16d16, .hint6v2_s16d16, layout.HINT6_E4_P4_SECTION ++ "," ++ layout.HINT4V2_PLE_SECTION },
            .hint5_e3 => .{ .hint3v2_s16d16, .hint5v2_s16d16, layout.HINT5_E3_P4_SECTION ++ "," ++ layout.HINT4V2_PLE_SECTION },
            .hint4_e2 => .{ .hint2v2_s4d8, .hint4v2_s16d16, layout.HINT4_E2_P4_SECTION ++ "," ++ layout.HINT4V2_PLE_SECTION },
            else => return null,
        };
        return .{
            .vocab = VOCAB,
            .experts = 256,
            .kind = experts,
            .trunk_kind = trunk,
            .quant_section = section,
            .norms = .folded,
            .ple_rows = layout.PLE_ROWS,
            .ple_format = .hint4v2_s16d16,
        };
    }

    fn tryWrite(self: *PackFiles, kind: Kind) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const cwd = std.Io.Dir.cwd();
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const relative = try std.fs.path.join(a, &.{ root, @tagName(kind) });
        try cwd.createDirPath(io, relative);
        const path = try cwd.realPathFileAlloc(io, relative, a);
        if (kind == .drafter) return synth_pack.writeDFlash2Pack(a, io, path, VOCAB, 0xDF20_0000);
        const config = if (kind == .oq4e) blk: {
            var dir = try cwd.openDir(io, relative, .{});
            defer dir.close(io);
            break :blk try oq4e_synth_pack.write(a, io, dir);
        } else if (packedTrunk(kind)) |spec| blk: {
            var dir = try cwd.openDir(io, relative, .{});
            defer dir.close(io);
            const pack = try layout.model(a, spec);
            try hint_pack_write.writePack(io, dir, a, pack, 0x4100_0000);
            break :blk pack.config_json;
        } else blk: {
            const ngram_base = 4000;
            const table = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, ngram_base, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
            break :blk try synth_pack.writeMtpPack(a, io, path, .{
                .max_context = 32768,
                // As the real packs. `hint8` has the MTP block instead, and the writer has no pack with both.
                .ple = if (kind == .hint8) null else .{ .ngram_vocab_size_base = ngram_base, .table_rows = @intCast(table.total_rows) },
                .vocab = VOCAB,
                .layers = 4,
                .structured_lm_head = false,
                .seed_base = 0x8000_0000,
                .experts = if (kind == .hint4l) .hint4l else .hint8,
            });
        };
        self.dir = try std.heap.page_allocator.dupe(u8, path);
        self.config = try std.heap.page_allocator.dupe(u8, config);
    }
};

extern "c" fn atexit(function: *const fn () callconv(.c) void) c_int;

/// Prints how long each test takes, and each pack in it. The suite runs for every merge, so it must stay short.
const Clock = struct {
    var name: []const u8 = "";
    var started: u64 = 0;

    fn now() u64 {
        return qwen4.routes.gpu_step.monotonicNowNs();
    }

    fn seconds(from: u64, to: u64) f64 {
        return @as(f64, @floatFromInt(to - from)) / 1e9;
    }

    fn start(src: std.builtin.SourceLocation) void {
        name = src.fn_name;
        started = now();
    }

    fn stop() void {
        std.debug.print("[#80 time] {s}: {d:.1} s\n", .{ name, seconds(started, now()) });
    }
};

/// The packs that all tests run on. "every pack resumes a turn" has one short run of each other one.
const FULL = [_]Pack{ .oq4e, .hint4l_dflash2 };
const PACKED_DFLASH2 = [_]Pack{ .hint6_e4_dflash2, .hint5_e3_dflash2, .hint4_e2_dflash2 };
const PACKED = [_]Pack{ .hint6_e4, .hint5_e3, .hint4_e2 } ++ PACKED_DFLASH2;

fn withPacks(packs: []const Pack, run: *const fn (std.mem.Allocator, *Model) anyerror!void) !void {
    var failed: ?anyerror = null;
    for (packs) |pack| {
        withPack(pack, run) catch |err| {
            if (err == error.SkipZigTest) return err;
            std.debug.print("FAILED on pack {s}: {s}\n", .{ @tagName(pack), @errorName(err) });
            failed = err;
        };
    }
    if (failed) |err| return err;
}

fn withPack(pack: Pack, run: *const fn (std.mem.Allocator, *Model) anyerror!void) !void {
    return withPackContext(pack, pack.options(), CONTEXT, run);
}

fn withPackContext(pack: Pack, options: []const u8, context: u32, run: *const fn (std.mem.Allocator, *Model) anyerror!void) !void {
    var probe = qs.Context.init(testing.allocator) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const has_nax = probe.dev.vt.kind == .metal and probe.dev.info.supportsNax();
    probe.deinit();
    if (!has_nax) return error.SkipZigTest;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const files = try pack.files();
    const t_open = Clock.now();

    var dummy: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy), .log = noopLog, .wake = noopWake };
    const request: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(files.dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(files.config),
        .context = context,
        .max_concurrent = 1,
        .memory_budget = 16 * 1024 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of(options),
        .host = &host,
    };
    const engine = abi.loadEngineV2();
    var info: abi.Info = .{};
    var verdict: abi.Verdict = .{};
    const handle = engine.open.?(&request, &info, &verdict) orelse {
        std.debug.print("open failed: {s}\n", .{verdict.whySlice()});
        return error.TestUnexpectedResult;
    };
    defer engine.close.?(handle);
    const has_df2 = std.mem.indexOf(u8, info.startupSlice(), "drafter=dflash2 (") != null;
    try testing.expectEqual(pack.hasDFlash2(), has_df2);
    var model: Model = .{ .engine = engine, .handle = handle, .pack = pack };
    const t_run = Clock.now();
    defer std.debug.print("[#80 time]   {s} {s}: open {d:.1} s, {d} requests {d:.1} s\n", .{
        @tagName(pack), options, Clock.seconds(t_open, t_run), model.next_id - 1, Clock.seconds(t_run, Clock.now()),
    });
    try run(a, &model);
}

/// The slow paths that each request of a list of conversations takes, once with prompt reuse and once without.
const SlowPaths = struct {
    const fallback_guard = qwen4.fallback_guard;
    const SITES = std.enums.values(fallback_guard.FallbackSite);
    const Counts = [SITES.len]u64;
    /// Around the 64-row blocks, the row counts with their own kernels (1, 12, 63) and the chunk border at 512. The
    /// host test of `copyPoint` has every history up to 1400.
    const HISTORY = [_]u32{ 13, 64, 129, 513, 577, 1037 };
    const OPENER = [_]u32{ 1, 4, 65 };
    /// The new tokens of turn 2 before its opener. With 389 the last chunk of a turn that starts at another place
    /// than a cold one is small.
    const NEW = [_]u32{ 1, 70, 389 };
    const REQUESTS = HISTORY.len * OPENER.len * (1 + NEW.len);
    var seen: [2][REQUESTS]Counts = undefined;
    var reused: usize = 0;

    fn now() Counts {
        var out: Counts = undefined;
        for (SITES, &out) |site, *n| n.* = fallback_guard.slowFallbacks(site);
        return out;
    }

    fn ask(model: *Model, prompt: []const u32, hint: qwen4.vtable.CacheHint, out: *Counts) !u32 {
        const before = now();
        const answer = try model.run(prompt, hint, .{ .max_tokens = 1, .no_drafts = true });
        try testing.expectEqual(abi.Reason.length, answer.reason);
        for (out, now(), before) |*n, after, b| n.* = after - b;
        return answer.cached;
    }

    fn conversations(a: std.mem.Allocator, model: *Model, reuse: bool) !void {
        const text = try a.alloc(u32, 2048);
        for (text, 0..) |*t, i| t.* = @intCast((i * 17 + 11) % VOCAB);
        const out = &seen[@intFromBool(reuse)];
        const no_copy: qwen4.vtable.CacheHint = .{ .cold = true, .keep = false };
        var i: usize = 0;
        for (HISTORY) |history| for (OPENER) |opener| {
            for (NEW, 0..) |new, k| {
                // With reuse, every turn 2 needs its own turn 1. The first one counts.
                var again: Counts = undefined;
                if (k == 0 or reuse) _ = try ask(model, text[0 .. history + opener], if (reuse) .{ .cold = true, .history_len = history } else no_copy, if (k == 0) &out[i] else &again);
                if (k == 0) i += 1;
                const turn2 = try std.mem.concat(a, u32, &.{ text[0..history], text[1000 .. 1000 + new + opener] });
                const cached = try ask(model, turn2, if (reuse) .{ .history_len = history + new } else no_copy, &out[i]);
                if (cached > 0) reused += 1;
                i += 1;
            }
        };
        try testing.expectEqual(REQUESTS, i);
    }
};

test "#80: prompt reuse takes no slow path that the same request without it does not take" {
    Clock.start(@src());
    defer Clock.stop();
    var failed: usize = 0;
    for ([_]Pack{ .hint8, .hint4l }) |pack| {
        SlowPaths.reused = 0;
        try withPack(pack, struct {
            fn run(a: std.mem.Allocator, model: *Model) !void {
                try SlowPaths.conversations(a, model, false);
                try testing.expectEqual(@as(usize, 0), SlowPaths.reused);
                try SlowPaths.conversations(a, model, true);
            }
        }.run);
        var worse: [2]usize = .{ 0, 0 };
        var without: usize = 0;
        for (SlowPaths.seen[0], SlowPaths.seen[1], 0..) |off, on, i| {
            const turn = i % (1 + SlowPaths.NEW.len);
            const conversation = i / (1 + SlowPaths.NEW.len);
            for (SlowPaths.SITES, off, on) |site, n_off, n_on| {
                if (site == .gdn_scalar_fallback and n_off > 0) without += 1;
                if (n_on <= n_off) continue;
                const second = turn > 0;
                worse[@intFromBool(second)] += 1;
                if (worse[@intFromBool(second)] <= 12) std.debug.print("[#80 slow] {s} turn {d}: history {d}, opener {d}, new {d}: {s} {d} times with reuse, {d} without\n", .{
                    @tagName(pack),                                               @as(u32, if (second) 2 else 1),
                    SlowPaths.HISTORY[conversation / SlowPaths.OPENER.len],       SlowPaths.OPENER[conversation % SlowPaths.OPENER.len],
                    if (second) SlowPaths.NEW[turn - 1] else @as(u32, 0),         @tagName(site),
                    n_on,                                                         n_off,
                });
            }
        }
        std.debug.print("[#80 slow] {s}: {d} requests, {d} reused a turn; worse with reuse: {d} in turn 1, {d} in turn 2; scalar GDN without reuse in {d}\n", .{ @tagName(pack), SlowPaths.REQUESTS, SlowPaths.reused, worse[0], worse[1], without });
        try testing.expect(SlowPaths.reused > 0);
        failed += worse[0] + worse[1];
    }
    try testing.expectEqual(@as(usize, 0), failed);
}

/// 600 to 603: every remainder of the 4-token attention blocks. Attention turns sparse above 2051
/// tokens: with 2030 and 2050 that happens in the new part, then before it. With 33 nothing can be kept. With 600
/// to 603, 1150 and 2130 the copy is at a chunk border, with the others inside a step.
const HISTORIES = [_]u32{ 33, 570, 600, 601, 602, 603, 1150, 2030, 2050, 2051, 2052, 2130, 2500 };
/// For the packed trunks. The copy is at least 64 tokens before the end of the history. With 576 and 2112 that is
/// exactly a chunk border. With one token less the copy is one block of 64 earlier, inside a step.
const BORDERS = [_]u32{ 575, 576, 577, 2111, 2112, 2113 };

/// Where turn 1 of `Conversation` keeps its state, with chunks of 512.
fn keptAt(history: u32) u32 {
    return switch (history) {
        33 => 0,
        570, 575 => 448,
        576, 577, 600...603 => 512,
        1150 => 1024,
        2030 => 1920,
        2050, 2051, 2052, 2111 => 1984,
        2112, 2113, 2130 => 2048,
        2500 => 2432,
        2650 => 2560,
        else => unreachable,
    };
}

test "#80: turn 2 skips the history of turn 1 and answers as if it were cold" {
    Clock.start(@src());
    defer Clock.stop();
    try withPacks(&(FULL ++ PACKED), struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            const no_copy: qwen4.vtable.CacheHint = .{ .cold = true, .keep = false };
            const is_packed = std.mem.indexOfScalar(Pack, &PACKED, model.pack) != null;
            var wrong: usize = 0;
            var hidden: usize = 0;
            var other_steps: usize = 0;
            for (if (is_packed) @as([]const u32, &BORDERS) else &HISTORIES) |history| {
                // One new token: with more, the effect of a wrong state on the answer can fade.
                const talk = try Conversation.init(a, history, 1);
                _ = try model.ask(talk.turn1, .{ .cold = true, .keep = true, .history_len = history });
                const warm = try model.ask(talk.turn2, .{ .history_len = history });
                const cold = try model.ask(talk.turn2, no_copy);
                try testing.expectEqual(@as(u32, 0), cold.cached);
                const same = std.mem.eql(u32, &cold.tokens, &warm.tokens);
                // From a chunk border both runs have the same steps. From another place they round differently;
                // "the state of a resumed turn" bounds that.
                const same_steps = keptAt(history) % 512 == 0;
                if (warm.cached != keptAt(history) or (same_steps and !same)) {
                    std.debug.print("WRONG history {d}: cached {d}, same tokens {}\n", .{ history, warm.cached, same });
                    wrong += 1;
                }
                if (!same_steps and !same) other_steps += 1;

                // Equal answers prove nothing if a wrong history gives them too: a state kept after the opener of
                // turn 1 instead of at `history`, and the state of another conversation.
                const late = try model.ask(try std.mem.concat(a, u32, &.{ talk.turn1, talk.turn2[history..] }), no_copy);
                const other = try a.dupe(u32, talk.turn2);
                for (other[0..history]) |*t| t.* ^= 1;
                const mixed = try model.ask(other, no_copy);
                const late_hidden = std.mem.eql(u32, &cold.tokens, &late.tokens);
                const mixed_hidden = std.mem.eql(u32, &cold.tokens, &mixed.tokens);
                if (late_hidden or mixed_hidden) {
                    std.debug.print("HIDDEN history {d}: late {} mixed {} tokens {any}\n", .{ history, late_hidden, mixed_hidden, cold.tokens });
                    hidden += 1;
                }
            }
            std.debug.print("[#80] {s}: other tokens after a copy inside a step: {d}\n", .{ @tagName(model.pack), other_steps });
            try testing.expectEqual([_]usize{ 0, 0 }, [_]usize{ wrong, hidden });
        }
    }.run);
}

test "#80: every pack resumes a turn, and starts again after a cancelled one" {
    Clock.start(@src());
    defer Clock.stop();
    try withPacks(std.enums.values(Pack), struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            const late = Reads.lateKernels(model);
            const H = 603;
            const talk = try Conversation.init(a, H, 1);
            const hint: qwen4.vtable.CacheHint = .{ .history_len = H };
            const cold = try model.ask(talk.turn2, .{ .cold = true, .keep = false });

            // A plain answer that the host stops is kept, although its next step is already on the GPU. Without such
            // a step this would test less. With PLE rows from disk no step runs ahead.
            const stopped = try model.run(talk.turn1, .{ .cold = true, .history_len = H }, .{ .no_drafts = true, .cancel = .stop_in_decode });
            try testing.expectEqual(abi.Reason.stop, stopped.reason);
            const discarded = abi.lastPlainDiscardedStepsForTest(model.handle);
            const warm = try model.run(talk.turn2, hint, .{ .no_drafts = true });
            try testing.expectEqual(keptAt(H), warm.cached);
            try testing.expectEqualSlices(u32, &cold.tokens, &warm.tokens);
            try testing.expectEqual(!model.pack.pleFromDisk(), discarded > 0);

            // The same with drafts, cancelled in its answer. Nothing is left of it.
            const cancelled = try model.run(talk.turn2, hint, .{ .cancel = .in_decode });
            try testing.expectEqual(abi.Reason.cancelled, cancelled.reason);
            try testing.expectEqual(keptAt(H), cancelled.cached);
            const next = try model.ask(talk.turn2, hint);
            try testing.expectEqual(@as(u32, 0), next.cached);
            try testing.expectEqualSlices(u32, &cold.tokens, &next.tokens);
            try testing.expectEqual(late, Reads.lateKernels(model));
        }
    }.run);
}

test "#80: a third turn reuses what the second one added" {
    Clock.start(@src());
    defer Clock.stop();
    try withPacks(&FULL, struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            const talk = try Conversation.init(a, 600, 510);
            const turn3 = try std.mem.concat(a, u32, &.{ talk.turn2[0..1100], &.{ 7, 8, 9 } });
            _ = try model.ask(talk.turn1, .{ .cold = true, .history_len = 600 });
            const second = try model.ask(talk.turn2, .{ .history_len = 1100 });
            try testing.expectEqual(@as(u32, 512), second.cached);
            const warm = try model.ask(turn3, .{ .history_len = 1100 });
            const cold = try model.ask(turn3, .{ .cold = true, .history_len = 1100 });
            try testing.expectEqualSlices(u32, &cold.tokens, &warm.tokens);
            try testing.expectEqual(@as(u32, 1024), warm.cached);
        }
    }.run);
}

/// The state of the slot after the prefill: all that the main model and its MTP drafter read later, and
/// the first drafts that come from it.
const DrafterState = struct {
    a: std.mem.Allocator,
    parts: std.ArrayList(Part) = .empty,
    kv_pos: u32 = 0,
    cursor: qwen4.spec_decode.MtpCursorState = .{},
    drafts: [4]u32 = @splat(0),
    n_drafts: u32 = 0,
    failed: ?anyerror = null,
    /// Filled by `read` with the copy that the prompt made.
    copy: ?*DrafterState = null,

    const Part = struct { name: []const u8, drafter: bool, dtype: qs.DType, bytes: []const u8 };

    /// The copy for the next turn, and the cache rows of the slot that belong to it. Without the DFlash2 rings,
    /// which follow after the first token.
    fn readCopy(self: *DrafterState, model: *anyopaque) !void {
        const ex = qwen4.vtable.executorForTest(model);
        const sl = &ex.slot_states[0];
        const turn = &ex.turn.?.state;
        try testing.expect(turn.handle != 0);
        self.kv_pos = turn.kv_pos;
        for (turn.gdn, turn.gdn_conv) |state, conv| {
            try self.whole("copy gdn", false, state);
            try self.whole("copy gdn conv", false, conv);
        }
        if (turn.ple_conv) |t| try self.whole("copy ple", false, t);
        try self.add("copy ple tokens", false, .float32, std.mem.asBytes(&turn.ple_prev_toks));
        try self.add("copy ple flags", false, .float32, &.{ @intFromBool(turn.ple_conv_valid), @intFromBool(turn.ple_prev_valid) });
        for ([_][]const u32{ turn.qsa_tail_lens, turn.qsa_nb, turn.qsa_q_len }) |lengths| {
            try self.add("copy qsa lengths", false, .float32, std.mem.sliceAsBytes(lengths));
        }
        for (sl.kv_k_caches, sl.kv_v_caches, sl.qsa_k_pools, turn.qsa_tails, turn.qsa_nb, turn.qsa_tail_lens) |k, v, pool, tail, nb, tail_len| {
            try self.kv("kv k before the copy", false, k, turn.kv_pos);
            try self.kv("kv v before the copy", false, v, turn.kv_pos);
            try self.rows("qsa pool before the copy", false, pool, 0, nb);
            try self.rows("copy qsa tail", false, tail, 0, tail_len);
        }
        const cursor = turn.mtp orelse return;
        const ms = &sl.mtp.?;
        self.cursor = cursor;
        try self.whole("copy mtp last stream", true, turn.mtp_last_stream.?);
        try self.rows("copy mtp tail", true, turn.mtp_tail.?, 0, cursor.qsa_tail_len);
        try self.kv("mtp k before the copy", true, ms.k_cache, cursor.head_seq_offset);
        try self.kv("mtp v before the copy", true, ms.v_cache, cursor.head_seq_offset);
        try self.rows("mtp qsa pool before the copy", true, ms.qsa_k_pool, 0, cursor.qsa_nb_cached);
    }

    fn read(self: *DrafterState, model: *anyopaque) !void {
        if (self.copy) |copy| try copy.readCopy(model);
        const sl = &qwen4.vtable.executorForTest(model).slot_states[0];
        self.kv_pos = sl.kv_pos;
        try self.rows("logits", false, sl.logits_f32, 0, 1);
        for (sl.gdn_states, sl.gdn_conv_states, 0..) |state, conv, gi| {
            const alt = sl.gdnBufIdx(gi) == 1;
            try self.whole("gdn", false, if (alt) sl.gdn_states_alt.?[gi].raw else state.raw);
            try self.whole("gdn conv", false, if (alt) sl.gdn_conv_states_alt.?[gi] else conv);
        }
        if (sl.activePleConvState()) |t| try self.whole("ple", false, t);
        for (sl.kv_k_caches, sl.kv_v_caches, sl.qsa_k_pools, sl.qsa_k_raw_tails, sl.qsa_nb_cached, sl.qsa_k_tail_lens) |k, v, pool, tail, nb, tail_len| {
            try self.kv("kv k", false, k, sl.kv_pos);
            try self.kv("kv v", false, v, sl.kv_pos);
            try self.rows("qsa pool", false, pool, 0, nb);
            try self.rows("qsa tail", false, tail, 0, tail_len);
        }
        // Empty with DFlash2 and without drafts.
        const ms = if (sl.mtp) |*ms| ms else return;
        self.cursor = ms.cursorState();
        if (!self.cursor.has_last_stream) return;
        try self.kv("mtp k", true, ms.k_cache, ms.head_seq_offset);
        try self.kv("mtp v", true, ms.v_cache, ms.head_seq_offset);
        try self.rows("mtp qsa pool", true, ms.qsa_k_pool, 0, ms.qsa_nb_cached);
        try self.rows("mtp qsa tail", true, ms.qsa_k_raw_tail, 0, ms.qsa_tail_len);
        try self.whole("mtp last stream", true, ms.last_stream);

        const logits: []const f32 = sl.logits_f32.hostSlice(f32).?[0..VOCAB];
        const root: u32 = @intCast(std.mem.indexOfMax(f32, logits));
        try testing.expect(qwen4.vtable.draftLinearStep(model, 0, root, 4, &self.drafts, null, &self.n_drafts).isOk());
    }

    fn add(self: *DrafterState, name: []const u8, drafter: bool, dtype: qs.DType, bytes: []const u8) !void {
        try self.parts.append(self.a, .{ .name = name, .drafter = drafter, .dtype = dtype, .bytes = try self.a.dupe(u8, bytes) });
    }

    fn whole(self: *DrafterState, name: []const u8, drafter: bool, t: qs.Tensor) !void {
        try self.add(name, drafter, t.dtype, t.hostSlice(u8).?);
    }

    /// `n` rows of a tensor whose first dimension is the row.
    fn rows(self: *DrafterState, name: []const u8, drafter: bool, t: qs.Tensor, from: usize, n: usize) !void {
        const bytes = t.hostSlice(u8).?;
        const row = bytes.len / @as(usize, @intCast(t.shape[0]));
        try self.add(name, drafter, t.dtype, bytes[from * row ..][0 .. n * row]);
    }

    /// The first `n` positions of a KV cache `[1, heads, positions, width]`, one part for each head.
    fn kv(self: *DrafterState, name: []const u8, drafter: bool, t: qs.Tensor, n: usize) !void {
        const bytes = t.hostSlice(u8).?;
        const heads: usize = @intCast(t.shape[1]);
        const row = bytes.len / heads / @as(usize, @intCast(t.shape[2]));
        for (0..heads) |h| try self.add(name, drafter, t.dtype, bytes[h * bytes.len / heads ..][0 .. n * row]);
    }

    const Differences = struct {
        /// Parts that differ in a bit.
        model: usize = 0,
        drafter: usize = 0,
        /// The largest relative error of a part, and its name.
        model_error: f64 = 0,
        model_worst: []const u8 = "none",
        /// Of the KV rows of the main model.
        kv_error: f64 = 0,
        drafter_error: f64 = 0,
    };

    fn differences(self: *const DrafterState, other: *const DrafterState) !Differences {
        try testing.expectEqual(self.parts.items.len, other.parts.items.len);
        var out: Differences = .{};
        for (self.parts.items, other.parts.items) |x, y| {
            try testing.expectEqual(x.bytes.len, y.bytes.len);
            if (std.mem.eql(u8, x.bytes, y.bytes)) continue;
            var err: f64 = 0;
            var sum: f64 = 0;
            const width: usize = if (x.dtype == .bfloat16) 2 else 4;
            for (0..x.bytes.len / width) |i| {
                const v = value(x, i);
                const d = v - value(y, i);
                err += d * d;
                sum += v * v;
            }
            const relative = @sqrt(err / @max(sum, 1e-30));
            if (std.mem.startsWith(u8, x.name, "kv ")) out.kv_error = @max(out.kv_error, relative);
            if (x.drafter) {
                out.drafter += 1;
                out.drafter_error = @max(out.drafter_error, relative);
            } else {
                out.model += 1;
                if (relative > out.model_error) {
                    out.model_error = relative;
                    out.model_worst = x.name;
                }
            }
        }
        return out;
    }

    fn value(p: Part, i: usize) f64 {
        if (p.dtype == .bfloat16) return @as(f32, @bitCast(@as(u32, std.mem.bytesAsSlice(u16, p.bytes)[i]) << 16));
        return std.mem.bytesAsSlice(f32, p.bytes)[i];
    }
};

/// Runs of the same prompts in models that are opened one after the other.
const Reads = struct {
    const Case = struct { history: u32, opener: u32 };
    /// With chunks of 512: a copy inside the first step, at a border, inside a later step, and none.
    const SMALL = [_]Case{ .{ .history = 570, .opener = 3 }, .{ .history = 600, .opener = 3 }, .{ .history = 2130, .opener = 4 }, .{ .history = 2500, .opener = 3 }, .{ .history = 33, .opener = 3 } };
    /// One step for the prompt, as in the 16K cell, and an opener that is too long for the DFlash2 rows of the copy.
    const LARGE = [_]Case{ .{ .history = 2500, .opener = 3 }, .{ .history = 2500, .opener = 300 }, .{ .history = 17721, .opener = 4 } };
    const NEW = 300;

    /// Outlives the models.
    var memory: std.heap.ArenaAllocator = undefined;
    var cases: []const Case = undefined;
    var states: [2][LARGE.len + SMALL.len][2]DrafterState = undefined;
    var answers: [2][LARGE.len + SMALL.len][2]Answer = undefined;
    var turn: usize = 0;

    fn text(a: std.mem.Allocator, n: usize) ![]u32 {
        const out = try a.alloc(u32, n);
        for (out, 0..) |*t, i| t.* = @intCast((i * 17 + i / 512 + 11) % VOCAB);
        return out;
    }

    fn options(a: std.mem.Allocator, pack: Pack, chunk: u32, reuse: bool) ![]const u8 {
        const own = pack.options();
        const end = std.mem.indexOf(u8, own, "\"prefill_chunk\"").?;
        return std.fmt.allocPrint(a, "{s}\"prefill_chunk\":{d},\"prompt_reuse\":{}}}", .{ own[0..end], chunk, reuse });
    }

    /// Reads `prompt` from its start, with a step that ends at each of `cuts`, and makes no copy. The engine is idle.
    /// Runs on the engine's worker thread (the `Ledger` owner thread) via `runIdleHookForTest`.
    fn readCut(engine_handle: *anyopaque, prompt: []const u32, cuts: []const u32, no_drafts: bool, state: *DrafterState) !void {
        const Ctx = struct {
            prompt: []const u32,
            cuts: []const u32,
            no_drafts: bool,
            state: *DrafterState,
            err: ?anyerror = null,

            fn run(ctx_ptr: *anyopaque, handle: *anyopaque) void {
                const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
                self.runImpl(handle) catch |e| {
                    self.err = e;
                };
            }

            fn runImpl(self: *@This(), handle: *anyopaque) !void {
                const vt = qwen4.vtable.loadVtableV3();
                var slot: u64 = 0;
                var cached: u32 = 0;
                const hint: qwen4.vtable.CacheHint = .{ .cold = true, .keep = false };
                try testing.expect(vt.alloc_slot.?(handle, 1, qwen4.vtable.Span(u32).of(self.prompt), &hint, &slot, &cached).isOk());
                defer vt.free_slot.?(handle, slot, 0, 0);
                qwen4.vtable.setSlotMtpObserveEnabled(handle, @intCast(slot), !self.no_drafts and qwen4.vtable.executorForTest(handle).dflash2 == null);
                var row: ?[]const f32 = null;
                var from: u32 = 0;
                for (self.cuts) |cut| {
                    if (cut > from) try testing.expect(qwen4.vtable.prefillSlice(handle, @intCast(slot), self.prompt[from..cut], false, &row).isOk());
                    from = cut;
                }
                try testing.expect(qwen4.vtable.prefillSlice(handle, @intCast(slot), self.prompt[from..], true, &row).isOk());
                try self.state.read(handle);
            }
        };
        var ctx: Ctx = .{ .prompt = prompt, .cuts = cuts, .no_drafts = no_drafts, .state = state };
        if (!abi.runIdleHookForTest(engine_handle, Ctx.run, @ptrCast(&ctx))) return error.EngineBusy;
        if (ctx.err) |e| return e;
    }

    /// Kernels that a request had to compile or specialize, because the load had not prepared them.
    fn lateKernels(model: *Model) u64 {
        const ex = qwen4.vtable.executorForTest(abi.modelForTest(model.handle).?);
        return ex.ctx.dev.runtimeCompileCount() + qwen4.fc_dispatch.lateFcSpecializations();
    }

    fn firstTurns(a: std.mem.Allocator, model: *Model) !void {
        const late = lateKernels(model);
        errdefer std.debug.print("[#80 first turn] {s} {s}: {d} late kernels\n", .{ @tagName(model.pack), if (turn == 1) "with reuse" else "without", lateKernels(model) - late });
        for (cases, 0..) |c, i| for ([_]bool{ false, true }, 0..) |no_drafts, k| {
            const state = &states[turn][i][k];
            state.* = .{ .a = memory.allocator() };
            const prompt = try text(a, c.history + c.opener);
            answers[turn][i][k] = try model.run(prompt, .{ .cold = true, .history_len = c.history }, .{ .no_drafts = no_drafts, .max_tokens = 32, .state = state });
            if (state.failed) |err| return err;
        };
        try testing.expectEqual(late, lateKernels(model));
    }
};

test "#80: a first turn has the bits of a run without prompt reuse" {
    Clock.start(@src());
    defer Clock.stop();
    fixLadder();
    defer _ = unsetenv(LADDER);
    Reads.memory = .init(testing.allocator);
    defer Reads.memory.deinit();
    const a = Reads.memory.allocator();
    var wrong: usize = 0;
    var drafted: u64 = 0;
    for (FULL ++ [_]Pack{.hint8}) |pack| for ([_]u32{ 512, 18432 }) |chunk| {
        // HINT8 has prompt kernels of its own, and a copy inside a step changes their row counts.
        if (pack == .hint8 and chunk != 512) continue;
        Reads.cases = if (chunk == 512) &Reads.SMALL else &Reads.LARGE;
        for ([_]bool{ false, true }, 0..) |reuse, i| {
            Reads.turn = i;
            try withPackContext(pack, try Reads.options(a, pack, chunk, reuse), 20480, Reads.firstTurns);
        }
        for (Reads.cases, 0..) |c, i| for (0..2) |k| {
            const d = try Reads.states[1][i][k].differences(&Reads.states[0][i][k]);
            const x = &Reads.answers[1][i][k];
            const y = &Reads.answers[0][i][k];
            const same_answer = std.mem.eql(u32, &x.tokens, &y.tokens) and x.drafted == y.drafted and x.accepted == y.accepted;
            drafted += x.drafted;
            if (d.model == 0 and d.drafter == 0 and same_answer) continue;
            wrong += 1;
            std.debug.print("[#80 first turn] {s} chunk {d} history {d} opener {d}, {s}: {d} model parts ({s} {d:.6}) and {d} drafter parts differ, same answer {}, drafts {d}/{d} against {d}/{d}\n", .{
                @tagName(pack), chunk, c.history, c.opener, if (k == 0) "drafts" else "plain", d.model, d.model_worst, d.model_error, d.drafter, same_answer, x.accepted, x.drafted, y.accepted, y.drafted,
            });
        };
    };
    std.debug.print("[#80 first turn] {d} wrong, {d} tokens drafted\n", .{ wrong, drafted });
    try testing.expect(drafted > 0);
    try testing.expectEqual(@as(usize, 0), wrong);
}

test "#80: the state of a resumed turn against a cold run of the same tokens" {
    Clock.start(@src());
    defer Clock.stop();
    fixLadder();
    defer _ = unsetenv(LADDER);
    Reads.memory = .init(testing.allocator);
    defer Reads.memory.deinit();
    const a = Reads.memory.allocator();
    const secondTurns = struct {
        fn run(ma: std.mem.Allocator, model: *Model) !void {
            const late = Reads.lateKernels(model);
            for (Reads.cases, 0..) |c, i| for ([_]bool{ false, true }) |no_drafts| {
                // The drafter changes nothing in the state of the main model, so one plain case is enough.
                if (no_drafts and i > 0) continue;
                const all = try Reads.text(ma, c.history + Reads.NEW + c.opener);
                const turn1 = try ma.dupe(u32, all[0 .. c.history + c.opener]);
                for (turn1[c.history..]) |*t| t.* ^= 1;
                const hint: qwen4.vtable.CacheHint = .{ .history_len = c.history + Reads.NEW };
                var states: [4]DrafterState = @splat(.{ .a = ma });
                _ = try model.run(turn1, .{ .cold = true, .history_len = c.history }, .{ .no_drafts = no_drafts });
                const warm = try model.run(all, hint, .{ .no_drafts = no_drafts, .max_tokens = 32, .state = &states[0] });
                const cold = try model.run(all, .{ .cold = true, .keep = false }, .{ .no_drafts = no_drafts, .max_tokens = 32, .state = &states[1] });
                // Control: one other token just before the place that the turn starts from.
                const other = try ma.dupe(u32, all);
                if (warm.cached > 0) other[warm.cached - 1] ^= 1;
                _ = try model.run(other, .{ .cold = true, .keep = false }, .{ .no_drafts = no_drafts, .max_tokens = 1, .state = &states[2] });
                for (&states) |*s| if (s.failed) |err| return err;

                const handle = abi.modelForTest(model.handle).?;
                const chunk = qwen4.vtable.executorForTest(handle).prefill_chunk;
                try Reads.readCut(model.handle, all, &.{warm.cached}, no_drafts, &states[3]);
                const cut = try states[3].differences(&states[1]);
                const d = try states[0].differences(&states[1]);
                const control = try states[2].differences(&states[1]);
                const same = std.mem.eql(u32, &warm.tokens, &cold.tokens);
                std.debug.print("[#80 second turn] {s} chunk {d} history {d} opener {d}, {s}: starts at {d}; {d} model parts differ, at most {s} {d:.6}, {d} drafter parts {d:.6}; without a copy but with these steps {d} parts, {s} {d:.6}, drafter {d:.6}; control {s} {d:.6}, KV rows {d:.6} against {d:.6}; 32 tokens equal {}; drafts {d}/{d} against {d}/{d}\n", .{
                    @tagName(model.pack), chunk, c.history, c.opener, if (no_drafts) "plain" else "drafts", warm.cached, d.model, d.model_worst, d.model_error, d.drafter, d.drafter_error, cut.model, cut.model_worst, cut.model_error, cut.drafter_error, control.model_worst, control.model_error, control.kv_error, d.kv_error, same, warm.accepted, warm.drafted, cold.accepted, cold.drafted,
                });
                try testing.expectEqual(c.history > 33, warm.cached > 0);
                try testing.expectEqual(states[1].cursor, states[0].cursor);
                if (warm.cached % chunk == 0) {
                    try testing.expectEqual(@as(usize, 0), d.model + d.drafter);
                    try testing.expect(same);
                } else {
                    // The copy itself changes no bit: a prompt that is cut there without one has the same state. Two
                    // things depend on the number of rows in the step of turn 1, which is longer than the first one of
                    // the cut prompt. With small chunks it has other kernels. And on oQ4e the MTP drafter rounds its
                    // KV cache and pooled keys differently in passes of another length (#145).
                    if (chunk > 512) for (states[0].parts.items, states[3].parts.items) |x, y| {
                        if (std.mem.eql(u8, x.bytes, y.bytes)) continue;
                        const is_oq4e = model.pack == .oq4e or model.pack == .oq4e_ple_cached;
                        const by_pass = for ([_][]const u8{ "mtp k", "mtp v", "mtp qsa pool" }) |name| {
                            if (std.mem.eql(u8, x.name, name)) break true;
                        } else false;
                        errdefer std.debug.print("[#80 second turn] {s} is not that of a cut prompt\n", .{x.name});
                        try testing.expect(is_oq4e and by_pass);
                    };
                    try testing.expect(d.model_error <= 2 * cut.model_error and d.drafter_error <= 2 * cut.drafter_error);
                    // The checks above are the guard. This one shows only that another token moves the state further. It
                    // compares the KV rows, which average over all tokens: a random model can move the logits of one
                    // token as far by other step lengths. A step below 512 rows can also have other expert kernels than
                    // a longer one (#412), so do not expect this of every place to resume from.
                    try testing.expect(control.kv_error > d.kv_error);
                }
            };
            // A step that makes a copy, and a resumed one, find every kernel ready.
            try testing.expectEqual(late, Reads.lateKernels(model));
        }
    }.run;
    const Run = struct { pack: Pack, chunk: u32, cases: []const Reads.Case };
    // The last small case keeps nothing, and "turn 2 skips the history" has it.
    const small = Reads.SMALL[0 .. Reads.SMALL.len - 1];
    for ([_]Run{
        .{ .pack = .oq4e, .chunk = 512, .cases = small },
        .{ .pack = .oq4e, .chunk = 18432, .cases = Reads.LARGE[2..] },
        // A step that ends inside an attention block of 4: the copy is at its end, with the block open.
        .{ .pack = .hint4_e2_dflash2, .chunk = 1001, .cases = &.{.{ .history = 1100, .opener = 3 }} },
        .{ .pack = .oq4e, .chunk = 1001, .cases = &.{ .{ .history = 1100, .opener = 3 }, .{ .history = 1200, .opener = 3 } } },
        .{ .pack = .hint4l_dflash2, .chunk = 512, .cases = small },
        .{ .pack = .hint4l_dflash2, .chunk = 18432, .cases = &Reads.LARGE },
        .{ .pack = .hint8, .chunk = 512, .cases = small },
        // PLE rows from disk: a copy inside a step, bit for bit against a prompt that is cut there.
        .{ .pack = .oq4e_ple_cached, .chunk = 18432, .cases = Reads.LARGE[0..1] },
        .{ .pack = .hint4l_dflash2_ple_cached, .chunk = 18432, .cases = Reads.LARGE[0..1] },
        .{ .pack = .hint6_e4_dflash2, .chunk = 18432, .cases = Reads.LARGE[0..1] },
        .{ .pack = .hint5_e3_dflash2, .chunk = 18432, .cases = Reads.LARGE[0..1] },
        .{ .pack = .hint4_e2_dflash2, .chunk = 18432, .cases = Reads.LARGE[0..1] },
    }) |r| {
        errdefer std.debug.print("pack {s}, chunk {d}\n", .{ @tagName(r.pack), r.chunk });
        Reads.cases = r.cases;
        try withPackContext(r.pack, try Reads.options(a, r.pack, r.chunk, true), 20480, secondTurns);
    }
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const LADDER = "MLX_SERVE_QWEN4_ROUND_LADDER";

/// Fixed round times, so that every round drafts, and as many tokens in each run.
fn fixLadder() void {
    _ = setenv(LADDER, "10;10,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000;10.5,10.5,10.6,10.7,10.8,10.9,11", 1);
}

test "#80: the MTP drafter of a resumed turn has the bits of a cold run with the same steps" {
    Clock.start(@src());
    defer Clock.stop();
    fixLadder();
    defer _ = unsetenv(LADDER);
    // HINT packs draft with DFlash2; the test of its rings does the same for them.
    for ([_]Pack{.oq4e}) |pack| {
        errdefer std.debug.print("pack {s}\n", .{@tagName(pack)});
        try withPack(pack, struct {
            fn run(a: std.mem.Allocator, model: *Model) !void {
                // The copy is at a chunk border, but for 570.
                for ([_]u32{ 570, 600, 2650 }) |history| {
                    const talk = try Conversation.init(a, history, 264);
                    var states: [2]DrafterState = @splat(.{ .a = a });
                    _ = try model.run(talk.turn1, .{ .cold = true, .history_len = history }, .{ .max_tokens = 32 });
                    const warm = try model.run(talk.turn2, .{ .history_len = history + 259 }, .{ .max_tokens = 32, .state = &states[0] });
                    const cold = try model.run(talk.turn2, .{ .cold = true, .keep = false }, .{ .max_tokens = 32, .state = &states[1] });
                    for (&states) |*s| if (s.failed) |err| return err;
                    try testing.expectEqual([_]u32{ keptAt(history), 0 }, [_]u32{ warm.cached, cold.cached });

                    const d = try states[0].differences(&states[1]);
                    std.debug.print("[#80 drafter] {s}, history {d}: {d} model and {d} drafter parts differ, at most {d:.6}; 32 tokens equal {}; first drafts {any} {any}\n", .{
                        @tagName(model.pack),                          history,                                 d.model,                                 d.drafter, d.drafter_error,
                        std.mem.eql(u32, &warm.tokens, &cold.tokens), states[0].drafts[0..states[0].n_drafts], states[1].drafts[0..states[1].n_drafts],
                    });
                    try testing.expectEqual(@as(usize, 32), warm.len);
                    try testing.expect(states[0].n_drafts > 0 and warm.drafted > 0);
                    if (keptAt(history) % 512 == 0) {
                        try testing.expectEqualSlices(u32, &cold.tokens, &warm.tokens);
                        try testing.expectEqual(@as(usize, 0), d.model + d.drafter);
                        try testing.expectEqual(states[1].drafts, states[0].drafts);
                        try testing.expectEqual([_]u64{ cold.drafted, cold.accepted }, [_]u64{ warm.drafted, warm.accepted });
                    }
                    // Other steps only round differently. A wrong input of the drafter would give an error near 1.
                    try testing.expect(d.drafter_error < 0.2);
                    // The drafter has seen every token.
                    for (&states) |*s| {
                        try testing.expectEqual(states[0].cursor, s.cursor);
                        try testing.expectEqual(s.kv_pos, s.cursor.last_pos + 1);
                        try testing.expectEqual(s.kv_pos, s.cursor.head_seq_offset + 1);
                    }
                }
            }
        }.run);
    }
}

fn fillRandom(r: std.Random, t: qs.Tensor) void {
    r.bytes(t.hostSlice(u8).?);
}

/// The buffers of `sl` and `ds` that a turn must get back, with the active GDN and PLE buffers.
fn copiedBuffers(a: std.mem.Allocator, sl: *const exec.SlotGpuState, ds: *const drafter_dflash2.DFlash2SlotState) ![]const qs.Tensor {
    var out: std.ArrayList(qs.Tensor) = .empty;
    for (sl.gdn_states, 0..) |st, gi| {
        const alt = sl.gdnBufIdx(gi) == 1;
        try out.append(a, if (alt) sl.gdn_states_alt.?[gi].raw else st.raw);
        try out.append(a, if (alt) sl.gdn_conv_states_alt.?[gi] else sl.gdn_conv_states[gi]);
    }
    try out.appendSlice(a, sl.qsa_k_raw_tails);
    try out.append(a, sl.activePleConvState().?);
    try out.append(a, sl.mtp.?.last_stream);
    try out.append(a, sl.mtp.?.qsa_k_raw_tail);
    try out.appendSlice(a, ds.k_rings);
    try out.appendSlice(a, ds.v_rings);
    return out.items;
}

/// The whole copy as a step makes it that starts there.
fn captureNow(ctx: *qs.Context, turn: *TurnState, sl: *const exec.SlotGpuState, ds: *const drafter_dflash2.DFlash2SlotState) !void {
    try turn.copyBefore(sl);
    var cb = try ctx.beginCommandBuffer(false);
    errdefer cb.release();
    var enc = try cb.beginComputeConcurrent();
    errdefer enc.end();
    try qwen4.routes.forward_dataflow.encodeGdnStateTap(ctx.dev, &ctx.pipelines, &enc, sl, turn.tap(0));
    try turn.encodeRings(ctx.dev, &ctx.pipelines, &enc, ds);
    enc.end();
    _ = try cb.commitAndWait();
    turn.setRings(ds);
}

test "#80: the copy holds every buffer and length of a slot" {
    Clock.start(@src());
    defer Clock.stop();
    var ctx = qs.Context.init(testing.allocator) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const spec: exec.SlotStateSpec = .{
        .max_concurrent = 1,
        .gdn_layers = 3,
        .full_attn_layers = 2,
        .use_gdn_pingpong = true,
        .gdn_hv = 4,
        .gdn_dk = 8,
        .conv_hist = 3,
        .gdn_qkv_dim = 64,
        .num_key_value_heads = 2,
        .kv_cap = 64,
        .head_dim = 16,
        .qsa_pool_blocks = 16,
        .qsa_hd = 16,
        .qsa_blk_sz = 4,
        .has_ple_layer = true,
        .ple_state_len = 9,
        .ple_c_tot = 64,
        .vocab_size = 32,
        .has_mtp = true,
        .has_dflash2 = true,
        .df2_layers = 2,
        .df2_head_dim = 8,
        .df2_ring_cap = 16,
        .df2_sliding_window = 16,
        .df2_num_taps = 1,
        .hidden_size = 32,
    };
    var slot_arena = try ctx.createArena(@intCast(try exec.planStateArenaBytes(a, spec)));
    defer slot_arena.deinit();
    var slot_sink: exec.StateArenaSink = .{ .load = &slot_arena };
    const slots = try exec.buildSlotStatesWithSink(a, &slot_sink, spec);
    const drafters = try exec.buildDFlash2SlotsWithSink(a, &slot_sink, spec);
    const sl = &slots[0];
    const ds = &drafters[0];

    const bytes = try TurnState.planBytes(a, spec);
    var turn_arena = try ctx.createArena(@intCast(bytes));
    defer turn_arena.deinit();
    var turn_sink: exec.StateArenaSink = .{ .load = &turn_arena };
    var turn = try TurnState.init(a, &turn_sink, spec);

    var rng = std.Random.DefaultPrng.init(80);
    const r = rng.random();
    // Layers 0 and 2 have their state in the first buffer, layer 1 and the PLE history in the other one.
    sl.gdn_buf_idx[1] = 1;
    sl.ple_conv_buf_idx = 1;
    sl.kv_pos = 23;
    @memcpy(sl.qsa_k_tail_lens, &[_]u32{ 3, 3 });
    @memcpy(sl.qsa_nb_cached, &[_]u32{ 5, 5 });
    @memcpy(sl.qsa_k_pool_q_len, &[_]u32{ 5, 2 });
    sl.ple_conv_valid = true;
    sl.ple_prev_valid = true;
    sl.ple_prev_toks = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const ms = &sl.mtp.?;
    ms.has_last_stream = true;
    ms.last_pos = 22;
    ms.qsa_nb_cached = 5;
    ms.qsa_tail_len = 2;
    ms.head_pos_base = 1;
    ms.head_seq_offset = 22;
    ds.head = 4;
    ds.ctx_len = 16;
    ds.base_pos = 7;

    const before = try copiedBuffers(a, sl, ds);
    const want = try a.alloc([]const u8, before.len);
    for (before, want) |t, *w| {
        fillRandom(r, t);
        w.* = try a.dupe(u8, t.hostSlice(u8).?);
    }
    try captureNow(&ctx, &turn, sl, ds);

    // The rest of the turn changes everything.
    for (sl.gdn_states, sl.gdn_states_alt.?) |x, y| {
        fillRandom(r, x.raw);
        fillRandom(r, y.raw);
    }
    for (sl.gdn_conv_states, sl.gdn_conv_states_alt.?) |x, y| {
        fillRandom(r, x);
        fillRandom(r, y);
    }
    for (before) |t| fillRandom(r, t);
    sl.gdn_buf_idx = @splat(1);
    sl.kv_pos = 40;
    @memset(sl.qsa_k_tail_lens, 0);
    @memset(sl.qsa_nb_cached, 10);
    @memset(sl.qsa_k_pool_q_len, 10);
    sl.ple_conv_valid = false;
    sl.ple_prev_valid = false;
    sl.ple_prev_toks = @splat(0);
    ms.reset();
    ms.draft_k0_valid = true;
    ds.reset();
    ds.pending_append_rows = 3;

    try turn.restore(sl, ds);
    for (try copiedBuffers(a, sl, ds), want) |t, w| try testing.expectEqualSlices(u8, w, t.hostSlice(u8).?);
    try testing.expectEqual(@as(u32, 23), sl.kv_pos);
    try testing.expectEqualSlices(u32, &.{ 3, 3 }, sl.qsa_k_tail_lens);
    try testing.expectEqualSlices(u32, &.{ 5, 5 }, sl.qsa_nb_cached);
    try testing.expectEqualSlices(u32, &.{ 5, 2 }, sl.qsa_k_pool_q_len);
    try testing.expect(sl.ple_conv_valid and sl.ple_prev_valid and sl.dirty);
    try testing.expectEqual([8]u32{ 1, 2, 3, 4, 5, 6, 7, 8 }, sl.ple_prev_toks);
    try testing.expect(ms.has_last_stream and !ms.draft_k0_valid);
    try testing.expectEqual([_]i64{ 22, 5, 2, 1, 22 }, [_]i64{ ms.last_pos, ms.qsa_nb_cached, ms.qsa_tail_len, ms.head_pos_base, ms.head_seq_offset });
    try testing.expectEqual([_]u32{ 4, 16, 7, 0 }, [_]u32{ ds.head, ds.ctx_len, ds.base_pos, ds.pending_append_rows });

    // Drafters that have not seen all tokens are not copied, and start empty after `restore`.
    ms.last_pos = 21;
    ds.ctx_len = 0;
    try captureNow(&ctx, &turn, sl, ds);
    try turn.restore(sl, ds);
    try testing.expect(!ms.has_last_stream);
    try testing.expectEqual(@as(u32, 0), ds.ctx_len);
}

/// The model table, without the worker thread and the drafting of `Model`.
const Slots = struct {
    vt: qwen4.vtable.QsModelVtable,
    handle: *anyopaque,
    info: qwen4.vtable.QsModelInfo,
    load_bytes: u64,

    fn open(a: std.mem.Allocator, files: *const PackFiles, options: []const u8, slots: u32) !Slots {
        var dummy: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy), .log = noopLog, .wake = noopWake };
        const request: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(files.dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(files.config),
            .context = CONTEXT,
            .max_concurrent = slots,
            .memory_budget = 16 * 1024 * 1024 * 1024,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of(try a.dupe(u8, options)),
            .host = &host,
        };
        var self: Slots = .{ .vt = qwen4.vtable.loadVtableV3(), .handle = undefined, .info = .{}, .load_bytes = 0 };
        try testing.expect(self.vt.load_bytes.?(&request, &self.load_bytes).isOk());
        var verdict: qwen4.vtable.Verdict = .{};
        self.handle = self.vt.open.?(&request, &self.info, &verdict) orelse {
            std.debug.print("open failed: {s}\n", .{verdict.whySlice()});
            return error.TestUnexpectedResult;
        };
        return self;
    }

    const Turn = struct { slot: u64, cached: u32 };

    fn begin(self: *Slots, prompt: []const u32, hint: qwen4.vtable.CacheHint) !Turn {
        var turn: Turn = .{ .slot = 0, .cached = 0 };
        try testing.expect(self.vt.alloc_slot.?(self.handle, 1, qwen4.vtable.Span(u32).of(prompt), &hint, &turn.slot, &turn.cached).isOk());
        return turn;
    }

    /// Returns the bits of the logits after the prompt.
    fn prefill(self: *Slots, a: std.mem.Allocator, turn: Turn, prompt: []const u32) ![]const u8 {
        var row: ?[]const f32 = null;
        try testing.expect(qwen4.vtable.prefillSlice(self.handle, @intCast(turn.slot), prompt[turn.cached..], true, &row).isOk());
        return a.dupe(u8, std.mem.sliceAsBytes(row.?));
    }

    fn memory(self: *Slots) qwen4.vtable.Memory {
        var out: qwen4.vtable.Memory = .{};
        self.vt.memory_stats.?(self.handle, &out);
        return out;
    }

    fn end(self: *Slots, turn: Turn, keep: bool) void {
        self.vt.free_slot.?(self.handle, turn.slot, @intFromBool(keep), 0);
    }
};

test "#80: two slots, a turn that fails, and prompt_reuse false" {
    Clock.start(@src());
    defer Clock.stop();
    var probe = qs.Context.init(testing.allocator) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const has_nax = probe.dev.vt.kind == .metal and probe.dev.info.supportsNax();
    probe.deinit();
    if (!has_nax) return error.SkipZigTest;

    for ([_]Pack{ .oq4e, .hint8 }) |pack| {
        errdefer std.debug.print("pack {s}\n", .{@tagName(pack)});
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const files = try pack.files();

        const H = 601;
        const talk = try Conversation.init(a, H, 1);
        const hint: qwen4.vtable.CacheHint = .{ .history_len = H };
        const other = try Conversation.init(a, H, 1);
        for (other.turn1, 0..) |*t, i| t.* = @intCast((i * 13 + 5) % VOCAB);
        @memcpy(other.turn2[0..H], other.turn1[0..H]);

        var on = try Slots.open(a, files, pack.options(), 2);
        {
            defer on.vt.close.?(on.handle);
            try testing.expect(on.info.hasPrefixCache());

            var cold_hint = hint;
            cold_hint.cold = true;
            const cold_turn = try on.begin(talk.turn2, cold_hint);
            const want = try on.prefill(a, cold_turn, talk.turn2);
            on.end(cold_turn, false);

            // Another request takes the other slot, and the kept one stays.
            const first = try on.begin(talk.turn1, hint);
            _ = try on.prefill(a, first, talk.turn1);
            on.end(first, true);
            const guest = try on.begin(other.turn1, .{ .keep = false });
            try testing.expect(guest.slot != first.slot);
            _ = try on.prefill(a, guest, other.turn1);
            const second = try on.begin(talk.turn2, hint);
            try testing.expectEqual(Slots.Turn{ .slot = first.slot, .cached = 512 }, second);
            // The logits, not only the tokens, are the same.
            try testing.expectEqualSlices(u8, want, try on.prefill(a, second, talk.turn2));
            on.end(guest, true);
            on.end(second, true);

            // A turn that failed is not kept, even if the caller asks for it.
            const failed = try on.begin(talk.turn2, hint);
            try testing.expectEqual(@as(u32, 512), failed.cached);
            try qwen4.vtable.poisonSlotForTest(on.handle, @intCast(failed.slot));
            on.end(failed, true);
            const after = try on.begin(talk.turn2, hint);
            try testing.expectEqual(@as(u32, 0), after.cached);
            try testing.expectEqualSlices(u8, want, try on.prefill(a, after, talk.turn2));
            on.end(after, true);

            // Two conversations at once: the one that began last is kept.
            const x = try on.begin(talk.turn1, cold_hint);
            const y = try on.begin(other.turn1, hint);
            _ = try on.prefill(a, y, other.turn1);
            _ = try on.prefill(a, x, talk.turn1);
            on.end(x, true);
            on.end(y, true);
            const y2 = try on.begin(other.turn2, hint);
            try testing.expectEqual(Slots.Turn{ .slot = y.slot, .cached = 512 }, y2);
            on.end(y2, false);

            // A kept slot loses its copy to a turn in the other slot. The next conversation there starts from zero.
            const kept = try on.begin(talk.turn1, hint);
            _ = try on.prefill(a, kept, talk.turn1);
            on.end(kept, true);
            const newer = try on.begin(other.turn1, hint);
            try testing.expect(newer.slot != kept.slot);
            const fresh = try on.begin(talk.turn2, hint);
            try testing.expectEqual(Slots.Turn{ .slot = kept.slot, .cached = 0 }, fresh);
            try testing.expectEqualSlices(u8, want, try on.prefill(a, fresh, talk.turn2));
            on.end(newer, false);
            on.end(fresh, false);
            // Reclaim the idle extra pool block opened for the 2-slot sub-tests above before
            // asserting kept-turn-only trim behavior on Block 0 below.
            try testing.expect(on.vt.trim.?(on.handle, 0) > 0);

            // A kept slot is reset when its turn ends, so that the next first token does not wait for it.
            const last = try on.begin(talk.turn1, hint);
            _ = try on.prefill(a, last, talk.turn1);
            const last_state = qwen4.vtable.executorForTest(on.handle).slotStateConstPtr(@intCast(last.slot)).?;
            try testing.expect(last_state.dirty);
            // `trim` frees nothing while a turn runs, then the kept copy, once.
            const trim = on.vt.trim.?;
            const kept_bytes = qwen4.vtable.executorForTest(on.handle).memory.bytes(.kept_turn);
            try testing.expect(kept_bytes > 0);
            try testing.expectEqual(@as(u64, 0), trim(on.handle, 0));
            try testing.expectEqual(kept_bytes, on.memory().cache);
            on.end(last, true);
            try testing.expect(!last_state.dirty and last_state.kv_pos == 0);
            const held = on.memory();
            try testing.expect(trim(on.handle, 0) > H * @sizeOf(u32));
            try testing.expectEqual(@as(u64, 0), trim(on.handle, 0));
            // The memory of the copy is gone from the statistics too, until the next copy.
            try testing.expectEqual(@as(u64, 0), on.memory().cache);
            try testing.expectEqual(held.active, on.memory().active);
            try testing.expectEqual(on.load_bytes - kept_bytes, qwen4.vtable.allocatedGpuArenaBytesForTest(on.handle).?);
            const missed = try on.begin(talk.turn2, hint);
            try testing.expectEqual(@as(u32, 0), missed.cached);
            try testing.expectEqualSlices(u8, want, try on.prefill(a, missed, talk.turn2));
            try testing.expectEqual(held, on.memory());
            try testing.expectEqual(on.load_bytes, qwen4.vtable.allocatedGpuArenaBytesForTest(on.handle).?);
            on.end(missed, false);
        }

        const off_options = if (pack == .oq4e) "{\"route\":\"oq4e\",\"prefill_chunk\":512,\"prompt_reuse\":false}" else "{\"route\":\"hint8\",\"draft_model\":\"\",\"prefill_chunk\":512,\"prompt_reuse\":false}";
        var off = try Slots.open(a, files, off_options, 2);
        defer off.vt.close.?(off.handle);
        try testing.expect(!off.info.hasPrefixCache());
        try testing.expect(off.load_bytes < on.load_bytes);
        try testing.expectEqual(off.load_bytes, qwen4.vtable.allocatedGpuArenaBytesForTest(off.handle).?);
        for (0..2) |_| {
            const turn = try off.begin(talk.turn2, hint);
            try testing.expectEqual(@as(u32, 0), turn.cached);
            _ = try off.prefill(a, turn, talk.turn2);
            off.end(turn, true);
        }
    }
}

/// The rows of DFlash2 rings for the tokens `first..first + n`. Where a row lies in the ring does not matter.
const Rings = struct {
    first: u32,
    n: u32,
    /// All tensors and heads of the first token, then of the second one.
    bytes: []const u8,

    fn init(a: std.mem.Allocator, k: []const qs.Tensor, v: []const qs.Tensor, head: u32, n: u32, first: u32) !Rings {
        var out: std.ArrayList(u8) = .empty;
        for (0..n) |i| for ([_][]const qs.Tensor{ k, v }) |rings| for (rings) |t| {
            const all = t.hostSlice(u8).?;
            const heads: usize = @intCast(t.shape[0]);
            const cap: usize = @intCast(t.shape[1]);
            const row = all.len / heads / cap;
            for (0..heads) |h| try out.appendSlice(a, all[(h * cap + (head + i) % cap) * row ..][0..row]);
        };
        return .{ .first = first, .n = n, .bytes = out.items };
    }

    fn afterFirstRound(on: *Slots, a: std.mem.Allocator, prompt: []const u32, hint: qwen4.vtable.CacheHint, cached: u32, keep: bool) !Rings {
        const ds = &qwen4.vtable.executorForTest(on.handle).dflash2_slots[0];
        const turn = try on.begin(prompt, hint);
        try testing.expectEqual(cached, turn.cached);
        _ = try on.prefill(a, turn, prompt);
        if (qwen4.vtable.usesCachedPle(on.handle)) {
            // With PLE rows from disk the engine drafts first and verifies later; the drafts alone fill the rings.
            var tree: qwen4.spec_tree.SpecTree = undefined;
            try testing.expect(qwen4.vtable.draftSpeculativeTree(on.handle, @intCast(turn.slot), 5, 4, &.{}, &tree).isOk());
            try testing.expect(tree.len > 1);
        } else {
            var drafts: [7]u32 = undefined;
            var checked: [8]u32 = undefined;
            var n: u32 = 0;
            try testing.expect(qwen4.vtable.runGreedySpeculativeRound(on.handle, @intCast(turn.slot), 5, 4, &drafts, &checked, &n).isOk());
            try testing.expect(n > 0);
        }
        try testing.expectEqual(@as(u32, 0), ds.pending_append_rows);
        const rings: Rings = try .init(a, ds.k_rings, ds.v_rings, ds.head, ds.ctx_len, ds.base_pos);
        on.end(turn, keep);
        return rings;
    }

    /// Both have `n` tokens in common, with the same bits.
    fn expectSame(self: *const Rings, other: *const Rings, n: u32) !void {
        const from = @max(self.first, other.first);
        try testing.expectEqual(n, @min(self.first + self.n, other.first + other.n) - from);
        const row = self.bytes.len / self.n;
        const x = self.bytes[(from - self.first) * row ..][0 .. n * row];
        const y = other.bytes[(from - other.first) * row ..][0 .. n * row];
        for (0..n) |i| {
            if (std.mem.eql(u8, x[i * row ..][0..row], y[i * row ..][0..row])) continue;
            std.debug.print("[#80 rings] token {d} differs, first of {d}..{d}\n", .{ from + i, from, from + n });
            return error.TestUnexpectedResult;
        }
    }
};

test "#80: the DFlash2 rings are the same with and without a copy, and resumed or cold" {
    Clock.start(@src());
    defer Clock.stop();
    // A wrong ring gives bad drafts, not wrong tokens, so the other tests cannot see it.
    for ([_]Pack{ .hint8_dflash2, .hint4l_dflash2_ple_cached }) |pack| {
        errdefer std.debug.print("pack {s}\n", .{@tagName(pack)});
        try checkRings(pack);
    }
}

fn checkRings(pack: Pack) !void {
    var probe = qs.Context.init(testing.allocator) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const has_nax = probe.dev.vt.kind == .metal and probe.dev.info.supportsNax();
    probe.deinit();
    if (!has_nax) return error.SkipZigTest;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var on = try Slots.open(a, try pack.files(), pack.options(), 1);
    defer on.vt.close.?(on.handle);
    const ds = &qwen4.vtable.executorForTest(on.handle).dflash2_slots[0];

    // The copy is at a chunk border, so a resumed turn has the bits of a cold one.
    const H = 2650;
    const at = keptAt(H);
    const no_copy: qwen4.vtable.CacheHint = .{ .cold = true, .keep = false };
    const cold: qwen4.vtable.CacheHint = .{ .cold = true, .history_len = H };
    const short = try Conversation.init(a, H, 3);
    const long = try Conversation.init(a, H, exec.TURN_TAP_ROWS);
    try testing.expect(ds.ring_cap <= at);

    // The rings of the slot in the first drafting round, with and without a copy to make. Up to `TURN_TAP_ROWS`
    // tokens after the copy it has a whole window. With more it has what is left of the window of the prompt.
    for ([_]u32{ 93, exec.TURN_TAP_ROWS, exec.TURN_TAP_ROWS + 1, 346 }) |tail| {
        errdefer std.debug.print("{d} tokens after the copy\n", .{tail});
        const prompt = long.turn2[0 .. at + tail];
        const whole = tail <= exec.TURN_TAP_ROWS;
        const plain = try Rings.afterFirstRound(&on, a, prompt, no_copy, 0, false);
        const live = try Rings.afterFirstRound(&on, a, prompt, cold, 0, true);
        const end: u32 = @intCast(prompt.len);
        try testing.expectEqual([_]u32{ end, ds.sliding_window }, [_]u32{ plain.first + plain.n, plain.n });
        try plain.expectSame(&live, plain.n);

        const state = &qwen4.vtable.executorForTest(on.handle).turn.?.state;
        const c = state.df2.?;
        const copy = try Rings.init(a, state.df2_k, state.df2_v, c.head, c.ctx_len, c.base_pos);
        try testing.expectEqual(at, copy.first + copy.n);
        try testing.expectEqual(if (whole) ds.sliding_window else ds.sliding_window - tail, copy.n);
        try copy.expectSame(&plain, at - plain.first);

        const warm = try Rings.afterFirstRound(&on, a, short.turn2, .{ .history_len = H }, at, false);
        const again = try Rings.afterFirstRound(&on, a, short.turn2, no_copy, 0, false);
        try testing.expectEqual(@as(u32, @intCast(short.turn2.len)), warm.first + warm.n);
        try again.expectSame(&warm, warm.n);
        if (whole) try testing.expectEqual(again.n, warm.n);
    }

    // A whole window of tokens after the copy leaves nothing for its rings. The next turn still skips the history,
    // and its drafter knows only the tokens after the copy.
    const early = try Conversation.init(a, 600, ds.sliding_window);
    const early_at = keptAt(600);
    const early_prompt = early.turn2[0 .. early_at + ds.sliding_window];
    _ = try Rings.afterFirstRound(&on, a, early_prompt, .{ .cold = true, .history_len = 600 }, 0, true);
    try testing.expect(qwen4.vtable.executorForTest(on.handle).turn.?.state.df2 == null);
    const next = try Conversation.init(a, 600, 3);
    const warm = try Rings.afterFirstRound(&on, a, next.turn2, .{ .history_len = 600 }, early_at, false);
    try testing.expectEqual([_]u32{ early_at, 603 - early_at }, [_]u32{ warm.first, warm.n });
    const again = try Rings.afterFirstRound(&on, a, next.turn2, no_copy, 0, false);
    try again.expectSame(&warm, warm.n);
}

test "#80: the DFlash2 rounds with one wait, with PLE rows from disk, make a copy and go on from one" {
    Clock.start(@src());
    defer Clock.stop();
    fixLadder();
    defer _ = unsetenv(LADDER);
    try withPack(.hint4l_dflash2_ple_cached, struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            const no_copy: qwen4.vtable.CacheHint = .{ .cold = true, .keep = false };
            const state = &qwen4.vtable.executorForTest(abi.modelForTest(model.handle).?).turn.?.state;
            // The copy is at a chunk border, below and above the length where attention turns sparse.
            for ([_]u32{ 601, 2130 }) |history| {
                errdefer std.debug.print("history {d}\n", .{history});
                const talk = try Conversation.init(a, history, 1);
                abi.setDisableDf21SyncForTest(model.handle, true);
                const first_two_waits = try model.ask(talk.turn1, no_copy);
                try testing.expectEqual(@as(u64, 0), abi.lastDf21SyncRoundsForTest(model.handle));
                const second_two_waits = try model.ask(talk.turn2, no_copy);
                try testing.expectEqual(@as(u64, 0), abi.lastDf21SyncRoundsForTest(model.handle));
                abi.setDisableDf21SyncForTest(model.handle, false);

                const cold = try model.ask(talk.turn2, no_copy);
                try testing.expect(abi.lastDf21SyncRoundsForTest(model.handle) > 0);
                const first = try model.ask(talk.turn1, .{ .cold = true, .history_len = history });
                try testing.expect(abi.lastDf21SyncRoundsForTest(model.handle) > 0 and state.df2 != null);
                const warm = try model.ask(talk.turn2, .{ .history_len = history });
                try testing.expect(abi.lastDf21SyncRoundsForTest(model.handle) > 0);
                try testing.expectEqual(keptAt(history), warm.cached);
                try testing.expectEqualSlices(u32, &first_two_waits.tokens, &first.tokens);
                try testing.expectEqualSlices(u32, &second_two_waits.tokens, &warm.tokens);
                try testing.expectEqual([_]u64{ cold.drafted, cold.accepted }, [_]u64{ warm.drafted, warm.accepted });
            }
        }
    }.run);
}

test "#80: a request whose copy fails answers as without prompt reuse" {
    Clock.start(@src());
    defer Clock.stop();
    fixLadder();
    defer _ = unsetenv(LADDER);
    try withPack(.hint8_dflash2, struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            const H = 601;
            const talk = try Conversation.init(a, H, 1);
            const hint: qwen4.vtable.CacheHint = .{ .history_len = H };
            const no_copy: qwen4.vtable.CacheHint = .{ .cold = true, .keep = false };
            const first = try model.ask(talk.turn1, no_copy);
            const second = try model.ask(talk.turn2, no_copy);
            const state = &qwen4.vtable.executorForTest(abi.modelForTest(model.handle).?).turn.?.state;

            // The state before a step, then the DFlash2 rings after the first token. A buffer of another size makes
            // each of them fail. Without rings the rest of the copy is still good.
            for ([_]*qs.Tensor{ &state.qsa_tails[0], &state.df2_k[0] }, [_]u32{ 0, keptAt(H) }) |part, cached| {
                errdefer std.debug.print("next turn should start at {d}\n", .{cached});
                const right = part.*;
                part.* = state.gdn_conv[0];
                const answer = try model.ask(talk.turn1, .{ .cold = true, .history_len = H });
                try testing.expectEqualSlices(u32, &first.tokens, &answer.tokens);
                try testing.expectEqual([_]u64{ first.drafted, first.accepted }, [_]u64{ answer.drafted, answer.accepted });
                try testing.expect(answer.drafted > 0 and state.df2 == null);
                part.* = right;
                const next = try model.ask(talk.turn2, hint);
                try testing.expectEqual(cached, next.cached);
                try testing.expectEqualSlices(u32, &second.tokens, &next.tokens);
            }
        }
    }.run);
}

test "#80: a cancelled turn and a trim leave nothing to reuse, and the next turn is right" {
    Clock.start(@src());
    defer Clock.stop();
    // "two slots" has the trim on oQ4e, and "every pack resumes" a cancelled answer.
    try withPack(.hint4l_dflash2, struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            const H = 601;
            const talk = try Conversation.init(a, H, 1);
            const hint: qwen4.vtable.CacheHint = .{ .history_len = H };
            const cold = try model.ask(talk.turn2, .{ .cold = true, .history_len = H });
            const trim = model.engine.trim.?;

            // Cancelled after its copy, and after it took a kept one; before its first token, and in its answer.
            for ([_]Answer.Cancel{ .after_prefill, .in_decode }) |when| {
                for ([_]bool{ false, true }) |after_hit| {
                    if (after_hit) _ = try model.ask(talk.turn1, .{ .cold = true, .history_len = H });
                    const cancelled = try model.run(talk.turn2, if (after_hit) hint else .{ .cold = true, .history_len = H }, .{ .cancel = when });
                    try testing.expectEqual(abi.Reason.cancelled, cancelled.reason);
                    if (when == .in_decode) try testing.expect(cancelled.len >= 2 and cancelled.len < MAX_TOKENS);
                    const next = try model.ask(talk.turn2, hint);
                    try testing.expectEqual(@as(u32, 0), next.cached);
                    try testing.expectEqualSlices(u32, &cold.tokens, &next.tokens);
                }
            }

            // The last turn is kept. `trim` frees it once, and a later turn makes a new copy.
            const freed = trim(model.handle, 0);
            try testing.expect(freed > H * @sizeOf(u32));
            try testing.expectEqual(@as(u64, 0), trim(model.handle, 0));
            for ([_]u32{ 0, keptAt(H) }) |cached| {
                const next = try model.ask(talk.turn2, hint);
                try testing.expectEqual(cached, next.cached);
                try testing.expectEqualSlices(u32, &cold.tokens, &next.tokens);
            }
            try testing.expectEqual(freed, trim(model.handle, 0));
        }
    }.run);
}

test "#80: a turn that ends with plain steps pending on the GPU is kept, and they change nothing in it" {
    Clock.start(@src());
    defer Clock.stop();
    // Plain decode submits a step before the one before it has ended (#246).
    var probe = qs.Context.init(testing.allocator) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const has_nax = probe.dev.vt.kind == .metal and probe.dev.info.supportsNax();
    probe.deinit();
    if (!has_nax) return error.SkipZigTest;

    for ([_]Pack{ .oq4e, .hint8_dflash2 }) |pack| {
        errdefer std.debug.print("pack {s}\n", .{@tagName(pack)});
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var on = try Slots.open(a, try pack.files(), pack.options(), 1);
        defer on.vt.close.?(on.handle);
        const ex = qwen4.vtable.executorForTest(on.handle);
        const state = &ex.slot_states[0];

        // Turn 1 has 606 tokens, so the second pending step ends an attention block of 4.
        const H = 603;
        const talk = try Conversation.init(a, H, 1);
        const cold: qwen4.vtable.CacheHint = .{ .cold = true, .history_len = H };
        const reference = try on.begin(talk.turn2, cold);
        const want = try on.prefill(a, reference, talk.turn2);
        on.end(reference, false);

        for ([_]struct { submitted: u32, finished: u32 }{
            .{ .submitted = 1, .finished = 0 },
            .{ .submitted = 2, .finished = 0 },
            .{ .submitted = 2, .finished = 1 },
        }) |c| {
            for ([_]bool{ true, false }) |same_chat| {
                errdefer std.debug.print("submitted {d}, finished {d}, same chat {}\n", .{ c.submitted, c.finished, same_chat });
                const first = try on.begin(talk.turn1, cold);
                // As the engine does for a request without drafts.
                qwen4.vtable.setSlotDFlash2TapEnabled(on.handle, 0, false);
                qwen4.vtable.setSlotMtpObserveEnabled(on.handle, 0, false);
                _ = try on.prefill(a, first, talk.turn1);
                try testing.expect(qwen4.vtable.submitPlainGreedyFirst(on.handle, 0, 5, false).isOk());
                if (c.submitted == 2) try testing.expect(qwen4.vtable.submitPlainGreedyNext(on.handle, 0, false).isOk());
                for (0..c.finished) |_| {
                    var token: u32 = 0;
                    try testing.expect(qwen4.vtable.finishPlainGreedyStep(on.handle, 0, &token).isOk());
                }
                try testing.expectEqual(@as(usize, c.submitted - c.finished), ex.pending_plain_len);
                // The slot changes under a pending step, so nothing is copied to it.
                const kept = ex.turn.?.state.handle;
                try testing.expectError(error.PlainPipeInFlight, ex.restoreTurn(0, kept));

                on.end(first, true);
                try testing.expectEqual(@as(usize, 0), ex.pending_plain_len);
                try testing.expect(!state.dirty and !state.plain_pipe_discarded and state.kv_pos == 0);

                const next = try on.begin(talk.turn2, if (same_chat) .{ .history_len = H } else cold);
                try testing.expectEqual(@as(u32, if (same_chat) keptAt(H) else 0), next.cached);
                try testing.expectEqualSlices(u8, want, try on.prefill(a, next, talk.turn2));
                on.end(next, false);
            }
        }
    }
}

test "#80: turns with and without drafting can follow each other" {
    Clock.start(@src());
    defer Clock.stop();
    fixLadder();
    defer _ = unsetenv(LADDER);
    try withPacks(&FULL, struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            for ([_]u32{601}) |history| {
                const talk = try Conversation.init(a, history, 1);
                const cold = try model.ask(talk.turn2, .{ .cold = true, .history_len = history });
                for ([_]bool{ false, true }) |first_plain| {
                    for ([_]bool{ false, true }) |second_plain| {
                        errdefer std.debug.print("history {d}, plain {} then {}\n", .{ history, first_plain, second_plain });
                        _ = try model.run(talk.turn1, .{ .cold = true, .history_len = history }, .{ .no_drafts = first_plain });
                        const warm = try model.run(talk.turn2, .{ .history_len = history }, .{ .no_drafts = second_plain });
                        try testing.expectEqual(keptAt(history), warm.cached);
                        try testing.expectEqualSlices(u32, &cold.tokens, &warm.tokens);
                    }
                }
            }

            // Turn 2 starts at 512, drafts, and makes its own copy inside a step. Turn 3 starts there, with and
            // without drafts. Whether turn 1 drafted changes no step, so the main model has the same bits.
            const H = 2500;
            const all = try Reads.text(a, H + 100);
            const turn2 = try a.dupe(u32, all[0 .. H + 3]);
            for (turn2[H..]) |*t| t.* ^= 1;
            const turn1 = try std.mem.concat(a, u32, &.{ all[0..600], &.{ 7, 8, 9 } });
            var third: [2][2]Answer = undefined;
            var states: [2][2]DrafterState = @splat(@splat(.{ .a = a }));
            for ([_]bool{ false, true }, 0..) |first_plain, i| {
                _ = try model.run(turn1, .{ .cold = true, .history_len = 600 }, .{ .no_drafts = first_plain });
                const second = try model.run(turn2, .{ .history_len = H }, .{});
                try testing.expectEqual(@as(u32, 512), second.cached);
                try testing.expect(second.drafted > 0);
                for ([_]bool{ false, true }, 0..) |third_plain, k| {
                    errdefer std.debug.print("three turns: plain {}, drafts, plain {}\n", .{ first_plain, third_plain });
                    third[i][k] = try model.run(all, .{ .history_len = H }, .{ .no_drafts = third_plain, .state = &states[i][k] });
                    if (states[i][k].failed) |err| return err;
                    try testing.expectEqual(@as(u32, keptAt(H)), third[i][k].cached);
                    try testing.expectEqual(!third_plain, third[i][k].drafted > 0);
                }
            }
            // A fault that both chats share shows only against a run without a copy.
            const cold = try model.run(all, .{ .cold = true, .keep = false }, .{});
            try testing.expectEqual(@as(u32, 0), cold.cached);
            for (0..2) |k| {
                errdefer std.debug.print("three turns, plain third {}\n", .{k == 1});
                try testing.expectEqualSlices(u32, &cold.tokens, &third[0][k].tokens);
                for (states[0][k].parts.items, states[1][k].parts.items) |x, y| {
                    if (x.drafter) continue;
                    const at = std.mem.indexOfDiff(u8, x.bytes, y.bytes) orelse continue;
                    std.debug.print("three turns, plain third {}: {s} differs at byte {d} of {d}: {d} and {d}\n", .{ k == 1, x.name, at, x.bytes.len, x.bytes[at], y.bytes[at] });
                    return error.TestUnexpectedResult;
                }
                try testing.expectEqualSlices(u32, &third[0][k].tokens, &third[1][k].tokens);
            }
            // After a plain turn 1 the MTP drafter knows the tokens from the start of turn 2 on.
            try testing.expectEqual(if (model.pack == .oq4e) @as(u32, 512) else 0, states[0][0].cursor.head_seq_offset - states[1][0].cursor.head_seq_offset);
        }
    }.run);
}

test "#80: a resumed turn can fill the context to its last token" {
    Clock.start(@src());
    defer Clock.stop();
    fixLadder();
    defer _ = unsetenv(LADDER);
    try withPacks(&FULL, struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            const all = try Reads.text(a, CONTEXT);
            // The first history has its copy at the start of a step, so a cold run has the same steps and bits. The
            // second one has it inside the last step of the context.
            for ([_]u32{ 3700, 4000 }, [_]u32{ 3584, 3904 }) |history, kept| {
                for ([_]u32{ MAX_TOKENS, 1 }) |max_tokens| {
                    errdefer std.debug.print("history {d}, {d} tokens to the end of the context\n", .{ history, max_tokens });
                    const prompt = all[0 .. CONTEXT - max_tokens];
                    // Turn 1 fills the context as well.
                    const turn1 = try a.dupe(u32, prompt);
                    for (turn1[history..]) |*t| t.* ^= 1;
                    var states: [2]DrafterState = @splat(.{ .a = a });
                    const first = try model.run(turn1, .{ .cold = true, .history_len = history }, .{ .max_tokens = max_tokens });
                    const warm = try model.run(prompt, .{ .history_len = history }, .{ .max_tokens = max_tokens, .state = &states[0] });
                    const cold = try model.run(prompt, .{ .cold = true, .keep = false }, .{ .max_tokens = max_tokens, .state = &states[1] });
                    for (&states) |*s| if (s.failed) |err| return err;
                    for ([_]Answer{ first, warm, cold }) |answer| {
                        try testing.expectEqual(abi.Reason.length, answer.reason);
                        try testing.expectEqual(@as(usize, max_tokens), answer.len);
                    }
                    try testing.expectEqual(kept, warm.cached);
                    try testing.expectEqual(states[1].cursor, states[0].cursor);
                    try testing.expectEqualSlices(u32, &cold.tokens, &warm.tokens);
                    if (kept % 512 == 0) {
                        const d = try states[0].differences(&states[1]);
                        try testing.expectEqual(@as(usize, 0), d.model + d.drafter);
                    }
                }
            }
        }
    }.run);
}

/// Leaves only eight tokens that can come out, so that drafts of these random packs hit. It makes the other rows of
/// the output head 10,000 times smaller in the file of the pack. `undo` writes the first bytes back.
const FewTokens = struct {
    const LIVE = 8;
    const Change = struct { at: u64, bytes: []const u8 };
    file: std.Io.File,
    changes: [2]Change = undefined,
    n: usize = 0,

    fn make(a: std.mem.Allocator, pack: Pack) !FewTokens {
        const io = std.Io.Threaded.global_single_threaded.io();
        const path = try std.fs.path.join(a, &.{ (try pack.files()).dir, "model.safetensors" });
        var self: FewTokens = .{ .file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_write }) };
        errdefer self.undo();
        var len_le: [8]u8 = undefined;
        try testing.expectEqual(@as(usize, 8), try self.file.readPositionalAll(io, &len_le, 0));
        const header = try a.alloc(u8, @intCast(std.mem.readInt(u64, &len_le, .little)));
        try testing.expectEqual(header.len, try self.file.readPositionalAll(io, header, 8));
        const tensors = (try std.json.parseFromSliceLeaky(std.json.Value, a, header, .{})).object;
        for (tensors.keys(), tensors.values()) |name, t| {
            if (!std.mem.endsWith(u8, name, "lm_head.scales") and !std.mem.endsWith(u8, name, "lm_head.biases")) continue;
            const offsets = t.object.get("data_offsets").?.array.items;
            const at = 8 + header.len + @as(u64, @intCast(offsets[0].integer));
            const first = try a.alloc(u8, @intCast(offsets[1].integer - offsets[0].integer));
            try testing.expectEqual(first.len, try self.file.readPositionalAll(io, first, at));
            const bytes = try a.dupe(u8, first);
            // oQ4e has a BF16 row for each token, the HINT packs an F32 column.
            if (std.mem.eql(u8, t.object.get("dtype").?.string, "BF16")) {
                const values: []align(1) u16 = std.mem.bytesAsSlice(u16, bytes);
                const groups = values.len / VOCAB;
                for (values, 0..) |*v, i| {
                    if (!isLive(i / groups)) v.* = qs.f32ToBf16(qs.bf16ToF32(v.*) * 1e-4);
                }
            } else {
                const values: []align(1) f32 = std.mem.bytesAsSlice(f32, bytes);
                for (values, 0..) |*v, i| {
                    if (!isLive(i % VOCAB)) v.* *= 1e-4;
                }
            }
            self.changes[self.n] = .{ .at = at, .bytes = first };
            self.n += 1;
            try self.file.writePositionalAll(io, bytes, at);
        }
        try testing.expect(self.n > 0);
        return self;
    }

    fn isLive(token: usize) bool {
        return token % (VOCAB / LIVE) == 7;
    }

    fn undo(self: *FewTokens) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        for (self.changes[0..self.n]) |c| self.file.writePositionalAll(io, c.bytes, c.at) catch @panic("the pack is not restored");
        self.file.close(io);
    }
};

test "#80: turns resume after rounds that accepted drafts" {
    Clock.start(@src());
    defer Clock.stop();
    fixLadder();
    defer _ = unsetenv(LADDER);
    // Large draft trees: the selector otherwise stops early, because no draft of a random model looks good.
    const min_w = "MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W";
    _ = setenv(min_w, "8", 1);
    defer _ = unsetenv(min_w);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    for (FULL ++ PACKED_DFLASH2) |pack| {
        var few = try FewTokens.make(arena.allocator(), pack);
        defer few.undo();
        for ([_]u32{ 512, 18432 }) |chunk| try withPackContext(pack, try Reads.options(arena.allocator(), pack, chunk, true), 2 * CONTEXT, struct {
            fn run(a: std.mem.Allocator, model: *Model) !void {
                const chunk_now = qwen4.vtable.executorForTest(abi.modelForTest(model.handle).?).prefill_chunk;
                const cold_hint: qwen4.vtable.CacheHint = .{ .cold = true, .keep = false };
                const long: Model.RunOptions = .{ .max_tokens = 96 };
                // Three turns, each with a long answer. With chunks of 512 turn 2 starts at the start of a step and turn 3
                // inside one, with the large chunk both start inside the only step of the turn before.
                const history: [2]u32 = if (chunk_now == 512) .{ 1100, 1700 } else .{ 2500, 5000 };
                const kept: [2]u32 = if (chunk_now == 512) .{ 1024, 1600 } else .{ 2432, 4928 };
                const all = try Reads.text(a, history[1] + 100);
                const turn1 = try a.dupe(u32, all[0 .. history[0] + 3]);
                for (turn1[history[0]..]) |*t| t.* ^= 1;
                const turn2 = try a.dupe(u32, all[0 .. history[1] + 3]);
                for (turn2[history[1]..]) |*t| t.* ^= 1;
                var states: [2]DrafterState = @splat(.{ .a = a });
                const first = try model.run(turn1, .{ .cold = true, .history_len = history[0] }, long);
                var copies: [2]DrafterState = @splat(.{ .a = a });
                states[0].copy = &copies[0];
                const second = try model.run(turn2, .{ .history_len = history[1] }, .{ .max_tokens = 96, .state = &states[0] });
                if (states[0].failed) |err| return err;
                // The answer, with its accepted and rejected drafts, changes nothing that belongs to the copy.
                try copies[1].readCopy(abi.modelForTest(model.handle).?);
                try testing.expectEqual(kept[1], copies[0].kv_pos);
                try testing.expectEqual(copies[0].cursor, copies[1].cursor);
                try testing.expectEqual(copies[0].parts.items.len, copies[1].parts.items.len);
                var copied_bytes: usize = 0;
                for (copies[0].parts.items, copies[1].parts.items) |x, y| {
                    errdefer std.debug.print("[#80 accepted] {s} changed after the prompt\n", .{x.name});
                    try testing.expect(std.mem.eql(u8, x.bytes, y.bytes));
                    copied_bytes += x.bytes.len;
                }
                std.debug.print("[#80 accepted] {s} chunk {d}: the copy at {d}, {d} parts, {d} bytes, is the same after the answer\n", .{ @tagName(model.pack), chunk_now, kept[1], copies[0].parts.items.len, copied_bytes });
                var after: [4]DrafterState = @splat(.{ .a = a });
                const third = try model.run(all, .{ .history_len = history[1] }, .{ .max_tokens = 96, .state = &after[0] });
                const cold2 = try model.run(turn2, cold_hint, .{ .max_tokens = 96, .state = &states[1] });
                const plain2 = try model.run(turn2, cold_hint, .{ .max_tokens = 96, .no_drafts = true });
                for (&states) |*s| if (s.failed) |err| return err;
                std.debug.print("[#80 accepted] {s}: turn 1 {d} of {d}, turn 2 {d} of {d} (cold {d} of {d}), turn 3 {d} of {d}\n", .{
                    @tagName(model.pack), first.accepted, first.drafted, second.accepted, second.drafted, cold2.accepted, cold2.drafted, third.accepted, third.drafted,
                });
                // Turn 3 is read in other steps than a cold run, and a random model can then pick another token. So it is
                // compared with the same chat without drafts before it: accepted drafts must leave no trace.
                _ = try model.run(turn1, .{ .cold = true, .history_len = history[0] }, .{ .max_tokens = 96, .no_drafts = true });
                const quiet2 = try model.run(turn2, .{ .history_len = history[1] }, .{ .max_tokens = 96, .no_drafts = true });
                const quiet3 = try model.run(all, .{ .history_len = history[1] }, .{ .max_tokens = 96, .state = &after[1] });
                try testing.expectEqual(kept, [_]u32{ quiet2.cached, quiet3.cached });
                // And with a run without a copy that has steps that end where turns 2 and 3 start.
                try Reads.readCut(model.handle, all, &kept, false, &after[2]);
                try Reads.readCut(model.handle, all, &.{}, false, &after[3]);
                for (&after) |*s| if (s.failed) |err| return err;
                for (after[0].parts.items, after[1].parts.items) |x, y| {
                    if (x.drafter or std.mem.eql(u8, x.bytes, y.bytes)) continue;
                    std.debug.print("[#80 accepted] {s} differs after accepted drafts\n", .{x.name});
                    return error.TestUnexpectedResult;
                }
                const to_cut = try after[0].differences(&after[2]);
                const to_cold = try after[0].differences(&after[3]);
                const cut_to_cold = try after[2].differences(&after[3]);
                std.debug.print("[#80 accepted] {s} chunk {d}, turn 3: {d} model parts differ from a cut run, {s} {d:.6}, against a cold run {s} {d:.6}, cut against cold {s} {d:.6}\n", .{
                    @tagName(model.pack), chunk_now, to_cut.model, to_cut.model_worst, to_cut.model_error, to_cold.model_worst, to_cold.model_error, cut_to_cold.model_worst, cut_to_cold.model_error,
                });
                // The low bits of a row depend on the length of the step that read it, also without a copy. For
                // the lengths of the large chunk (copies at 2432 and 4928) turn 3 was measured to have every bit of the run
                // without a copy, also in the logits. Other lengths can differ: this is no rule for them.
                if (chunk_now > 512) try testing.expectEqual(@as(usize, 0), to_cut.model);
                try testing.expect(to_cold.model_error <= 2 * cut_to_cold.model_error);
                try testing.expectEqualSlices(u32, &quiet3.tokens, &third.tokens);
                for ([_]Answer{ first, second, third }) |answer| try testing.expect(answer.accepted > 0);
                try testing.expectEqual(kept, [_]u32{ second.cached, third.cached });
                try testing.expectEqualSlices(u32, &quiet2.tokens, &second.tokens);
                try testing.expectEqualSlices(u32, &plain2.tokens, &cold2.tokens);
                // Turn 2 starts at the start of a step only with chunks of 512, and has the bits of a cold run there.
                if (chunk_now == 512) {
                    const d = try states[0].differences(&states[1]);
                    try testing.expectEqual(@as(usize, 0), d.model + d.drafter);
                    try testing.expectEqual([_]u64{ cold2.drafted, cold2.accepted }, [_]u64{ second.drafted, second.accepted });
                    try testing.expectEqualSlices(u32, &plain2.tokens, &second.tokens);
                }
            }
        }.run);
    }
}

test "#80: nothing is reused when the prompt or the hint does not allow it" {
    Clock.start(@src());
    defer Clock.stop();
    // The tokens and the hint decide, before the pack plays a part.
    try withPack(.oq4e, struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            const H = 601;
            const talk = try Conversation.init(a, H, 40);
            const edited = try a.dupe(u32, talk.turn2);
            edited[5] ^= 1;
            const edited_last = try a.dupe(u32, talk.turn2);
            edited_last[comptime keptAt(H) - 1] ^= 1;
            const keep: qwen4.vtable.CacheHint = .{ .cold = true, .keep = true, .history_len = H };
            const cases = [_]struct { name: []const u8, first: qwen4.vtable.CacheHint, prompt: []const u32, second: qwen4.vtable.CacheHint }{
                .{ .name = "an early message changed", .first = keep, .prompt = edited, .second = .{ .history_len = H } },
                .{ .name = "the last kept token changed", .first = keep, .prompt = edited_last, .second = .{ .history_len = H } },
                .{ .name = "too few tokens after the copy", .first = keep, .prompt = talk.turn2[0 .. keptAt(H) + 64], .second = .{} },
                .{ .name = "the prompt is shorter", .first = keep, .prompt = talk.turn2[0 .. H - 100], .second = .{} },
                .{ .name = "turn 2 asks for a cold start", .first = keep, .prompt = talk.turn2, .second = .{ .cold = true, .history_len = H } },
                .{ .name = "turn 1 was not to be kept", .first = .{ .cold = true, .keep = false, .history_len = H }, .prompt = talk.turn2, .second = .{ .history_len = H } },
            };
            for (cases) |c| {
                errdefer std.debug.print("{s}\n", .{c.name});
                _ = try model.ask(talk.turn1, c.first);
                const second = try model.ask(c.prompt, c.second);
                var cold_hint = c.second;
                cold_hint.cold = true;
                const cold = try model.ask(c.prompt, cold_hint);
                try testing.expectEqual(@as(u32, 0), second.cached);
                try testing.expectEqualSlices(u32, &cold.tokens, &second.tokens);
            }
        }
    }.run);
}
