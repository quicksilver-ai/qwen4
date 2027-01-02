// SPDX-License-Identifier: Apache-2.0
//! Several requests served together with DFlash2 drafts. Each answer must be the answer that the request gets alone
//! without drafts: tokens, length and reason, however the others come, end or are cancelled.
//!
//! The pack is small and random (`hint_pack_write.zig`). Only eight tokens can come out, so that random drafts hit.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const layout = @import("hint_pack_layout.zig");
const writePack = @import("hint_pack_write.zig").writePack;

const testing = std.testing;
const alloc = testing.allocator;
const vt = qwen4.vtable;
const entry = qwen4.engine_entry;
const Span = vt.Span(u32);
const io = std.Io.Threaded.global_single_threaded.io();

const VOCAB = 1024;
const TEXT = 96;
/// Its only answer is 1221. A text would have more than one form, because of `\u0078`.
const JSON_SCHEMA = "{\"const\":1221}";
/// Prompts of different lengths, so that the requests stand at different places. The fourth is longer than a prompt
/// step, the fifth longer than the drafter's window, and the sixth (`2045`) crosses the QSA dense/sparse boundary (`2048..2051`).
const LENGTHS = [_]usize{ 20, 61, 130, 700, 2300, 2045 };

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const Answer = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = false,
    reason: entry.Reason = .failed,
    drafted: u64 = 0,
    toks: [TEXT]u32 = @splat(0),
    len: usize = 0,
    accepted: u64 = 0,
    logprobs: [TEXT]f32 = @splat(0),
    n_logprobs: usize = 0,
    /// The most tokens that came at once.
    longest: usize = 0,
    /// The engine waits at this token until `go`, so that the test can do something at a known place in the answer.
    wait_at: usize = std.math.maxInt(usize),
    waiting: bool = false,
    go_on: bool = false,
    /// The client says stop at this token.
    stop_at: usize = std.math.maxInt(usize),

    fn onEvent(ctx: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
        const self: *Answer = @ptrCast(@alignCast(ctx));
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (ev.kind) {
            .tokens => {
                for (ev.logprobsSlice()) |lp| {
                    if (self.n_logprobs < self.logprobs.len) self.logprobs[self.n_logprobs] = lp.logprob;
                    self.n_logprobs += 1;
                }
                self.longest = @max(self.longest, ev.tokensSlice().len);
                for (ev.tokensSlice()) |t| {
                    if (self.len < self.toks.len) self.toks[self.len] = t;
                    self.len += 1;
                }
                if (self.len >= self.wait_at and !self.go_on) {
                    self.waiting = true;
                    self.cond.broadcast(io);
                    while (!self.go_on and !Server.closing.load(.acquire)) {
                        self.mu.unlock(io);
                        std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
                        self.mu.lockUncancelable(io);
                    }
                }
                if (self.len >= self.stop_at) return .stop;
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

    fn text(self: *const Answer) []const u32 {
        return self.toks[0..@min(self.len, self.toks.len)];
    }

    fn waitDone(self: *Answer) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        while (!self.done) self.cond.waitUncancelable(io, &self.mu);
    }

    fn waitThere(self: *Answer) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        // A request that failed never comes there.
        while (!self.waiting and !self.done) self.cond.waitUncancelable(io, &self.mu);
    }

    fn go(self: *Answer) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.go_on = true;
        self.cond.broadcast(io);
    }
};

const Ask = struct {
    prompt: usize = 0,
    custom_prompt: ?[]const u32 = null,
    max_tokens: u32 = TEXT,
    end: []const u32 = &.{},
    drafts: bool = true,
    temperature: f32 = 0,
    top_k: u32 = 0,
    top_p: f32 = 1,
    seed: u64 = 1,
    logprobs: u8 = 0,
    keep: bool = false,
    gate: ?*const entry.ToolGate = null,
    /// JSON output of `JSON_SCHEMA` that starts behind this token.
    json_after: ?u32 = null,
};

/// Drafts that are known to be right. A random model accepts almost none of the drafter's own.
const Script = struct {
    /// The request with this id gets the drafts from `texts[0]`, the next one from `texts[1]`.
    base: u64 = 0,
    texts: [2][]const u32,
    /// One token of each round is wrong, each time at another place, or behind the last.
    wrong: bool = false,

    fn hook(ctx: *anyopaque, id: u64, emitted: u32, drafts: []u32) void {
        const self: *const Script = @ptrCast(@alignCast(ctx));
        const text = self.texts[@intCast(id - self.base)];
        for (drafts, emitted..) |*d, at| d.* = if (at < text.len) text[at] else 0;
        // Also after a round of 4 right tokens it is another place.
        const place = (emitted + emitted / 4) % 4;
        if (self.wrong and place < drafts.len) drafts[place] = (drafts[place] + 1) % VOCAB;
    }
};

const Pack = struct {
    arena: std.heap.ArenaAllocator,
    dirs: [2]testing.TmpDir,
    model_dir: []const u8,
    options: []const u8,
    prompt: [4096]u32,

    /// Null without a GPU that can run the packs.
    fn make(self: *Pack) !bool {
        {
            var ctx = qs.Context.init(alloc) catch return false;
            defer ctx.deinit();
            if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return false;
        }
        // Trees as large as allowed: the selector otherwise stops early, because no draft of a random model looks good.
        _ = setenv("MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W", "8", 1);
        self.arena = .init(alloc);
        self.dirs = .{ testing.tmpDir(.{}), testing.tmpDir(.{}) };
        const a = self.arena.allocator();
        var spec: layout.Model = .{
            .vocab = VOCAB,
            .layers = 3,
            .attention_every = 3,
            .experts = 256,
            .kind = .hint8,
            .trunk_kind = .hint8,
            .quant_section = layout.HINT8_SECTION,
            .norms = .folded,
            .ple_rows = 1,
        };
        const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
        const hash = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
        spec.ple_rows = hash.total_rows;
        try writePack(io, self.dirs[0].dir, a, try layout.model(a, spec), 0xDF2_0001);
        try writePack(io, self.dirs[1].dir, a, try layout.drafter(a, .{ .vocab = VOCAB, .layers = 1, .target_layers = &.{ 0, 1 }, .conv = true }), 0xDF2_0002);
        self.model_dir = try self.dirs[0].dir.realPathFileAlloc(io, ".", a);
        const drafter_dir = try self.dirs[1].dir.realPathFileAlloc(io, ".", a);
        self.options = try std.fmt.allocPrint(a, "{{\"route\":\"hint8\",\"prefill_chunk\":512,\"draft_model\":\"{s}\"}}", .{drafter_dir});
        var prng = std.Random.DefaultPrng.init(0xDF2_0003);
        for (&self.prompt) |*t| t.* = prng.random().uintLessThan(u32, VOCAB);
        return true;
    }

    fn drop(self: *Pack) void {
        _ = unsetenv("MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W");
        for (&self.dirs) |*d| d.cleanup();
        self.arena.deinit();
    }
};

const Server = struct {
    pack: *const Pack,
    eng: entry.Engine,
    eh: *anyopaque,
    next_id: u64 = 1,

    var ctx: u8 = 0;
    const host: vt.Host = .{ .ctx = @ptrCast(&ctx), .log = noopLog, .wake = noopWake };
    fn noopLog(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
    fn noopWake(_: *anyopaque) callconv(.c) void {}

    /// `limit`: how many requests may draft together.
    fn open(pack: *const Pack, max_concurrent: u32, limit: [*:0]const u8) !Server {
        const option = "MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS";
        _ = setenv(option, limit, 1);
        defer _ = unsetenv(option);
        const eng = entry.loadEngineV2();
        var info: entry.Info = .{};
        var v: entry.Verdict = .{};
        const eh = eng.open.?(&.{
            .model_dir = vt.Str.of(pack.model_dir),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = 4096,
            .max_concurrent = max_concurrent,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt.Str.of(pack.options),
            .host = &host,
        }, &info, &v) orelse {
            std.debug.print("[group serve] open refused: {s}\n", .{v.whySlice()});
            return error.OpenRefused;
        };
        return .{ .pack = pack, .eng = eng, .eh = eh };
    }

    /// `close` waits for the engine's thread. After a failed check that thread can still wait in `onEvent`, so this lets
    /// it go on, and the test fails instead of hanging.
    var closing: std.atomic.Value(bool) = .init(false);

    fn close(self: *Server) void {
        closing.store(true, .release);
        defer closing.store(false, .release);
        self.eng.close.?(self.eh);
    }

    fn submit(self: *Server, ask: Ask, a: *Answer) !u64 {
        const id = self.next_id;
        self.next_id += 1;
        const prompt_toks = ask.custom_prompt orelse self.pack.prompt[ask.prompt..][0..LENGTHS[ask.prompt]];
        const grammar: entry.Grammar = .{ .kind = .json_schema, .text = vt.Str.of(JSON_SCHEMA), .after = ask.json_after orelse entry.no_token };
        const v = self.eng.submit.?(self.eh, id, &.{
            .grammar = if (ask.json_after != null) &grammar else null,
            .prompt = Span.of(prompt_toks),
            .max_tokens = ask.max_tokens,
            .no_drafts = !ask.drafts,
            .logprobs = ask.logprobs,
            .eos = Span.of(ask.end),
            .tool_gate = ask.gate,
            .cache = .{ .keep = ask.keep, .cold = true },
            .sampling = .{ .temperature = ask.temperature, .top_k = ask.top_k, .top_p = ask.top_p, .seed = ask.seed, .seeded = true },
        }, .{ .ctx = @ptrCast(a), .event = Answer.onEvent });
        try testing.expect(v.isOk());
        return id;
    }

    /// The answer alone and without drafts.
    fn alone(self: *Server, ask: Ask) !Answer {
        var plain = ask;
        plain.drafts = false;
        var a: Answer = .{};
        _ = try self.submit(plain, &a);
        a.waitDone();
        return a;
    }

    /// Submits all of them while the first waits at its first token, so that they decode together.
    fn together(self: *Server, asks: []const Ask, answers: []Answer, ids: []u64) !void {
        answers[0].wait_at = 1;
        for (asks, answers, ids, 0..) |ask, *a, *id, i| {
            id.* = try self.submit(ask, a);
            if (i == 0) a.waitThere();
        }
        answers[0].go();
        for (answers[0..asks.len]) |*a| a.waitDone();
    }

    fn record(self: *Server, id: u64) entry.FinishedReqRecord {
        return entry.finishedReqRecordForTest(self.eh, id).?;
    }

    /// Rounds in which the request was asked for drafts.
    fn draftRounds(self: *Server, id: u64) u32 {
        var n: u32 = 0;
        for (self.record(id).group_rounds[2..]) |r| n += r;
        return n;
    }

    /// Group rounds in which prompt/history copy drafts ran for this request.
    fn copyRounds(self: *Server, id: u64) u64 {
        return self.record(id).group_copy_rounds;
    }
};

fn expectText(what: []const u8, n: usize, want: []const u32, reason: entry.Reason, got: *const Answer) !void {
    if (got.reason == reason and got.len == want.len and std.mem.eql(u32, got.text(), want)) return;
    std.debug.print("[group serve] {s} {d}: WRONG from token {?d} on: {d} tokens, ended with {s}, expected {d} and {s}\n", .{
        what, n, std.mem.indexOfDiff(u32, got.text(), want), got.len, @tagName(got.reason), want.len, @tagName(reason),
    });
    return error.WrongAnswer;
}

test "group serve: 2, 3 and 4 requests with drafts get the answers that they get alone" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    qwen4.fallback_guard.setFallbackDebugModeForTest(.strict);
    defer qwen4.fallback_guard.setFallbackDebugModeForTest(null);
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();

    for ([_]u32{ 2, 4 }) |places| {
        var s = try Server.open(&pack, places, "4");
        defer s.close();
        var want: [4]Answer = undefined;
        for (&want, 0..) |*w, i| w.* = try s.alone(.{ .prompt = i });
        const compiled = probe.dev.runtimeCompileCount();
        const late = qwen4.fc_dispatch.lateFcSpecializations();
        for (2..places + 1) |n| {
            var asks: [4]Ask = undefined;
            for (&asks, 0..) |*q, i| q.* = .{ .prompt = i };
            var got: [4]Answer = @splat(.{});
            var ids: [4]u64 = undefined;
            try s.together(asks[0..n], got[0..n], ids[0..n]);
            for (got[0..n], want[0..n], ids[0..n], 0..) |*g, *w, id, i| {
                try expectText("answer of request", i, w.text(), .length, g);
                try testing.expect(s.draftRounds(id) > 0);
                try testing.expect(g.drafted > 0);
                try testing.expect(!s.record(id).spec_disabled_conc);
            }
        }
        // No kernel is made while requests run.
        try testing.expectEqual(compiled, probe.dev.runtimeCompileCount());
        try testing.expectEqual(late, qwen4.fc_dispatch.lateFcSpecializations());
    }
}

test "group serve: requests with a temperature draft too, and a greedy partner keeps its text" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    qwen4.fallback_guard.setFallbackDebugModeForTest(.strict);
    defer qwen4.fallback_guard.setFallbackDebugModeForTest(null);
    var s = try Server.open(&pack, 4, "4");
    defer s.close();
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    const greedy = [_]Answer{ try s.alone(.{ .prompt = 0 }), try s.alone(.{ .prompt = 1 }), try s.alone(.{ .prompt = 2 }), try s.alone(.{ .prompt = 3 }) };
    const compiled = probe.dev.runtimeCompileCount();
    const late = qwen4.fc_dispatch.lateFcSpecializations();

    // Which of the requests sample: all, every second one, one of two, and one beside three others. The third and the
    // fourth sample from more tokens than the step sorts for the host.
    const top_k = [_]u32{ 20, 6, 200, 0 };
    for ([_][]const bool{ &.{ true, true, true, true }, &.{ false, true, false, true }, &.{ true, false }, &.{ true, true }, &.{ false, false, false, true } }) |sampled| {
        var asks: [4]Ask = undefined;
        for (sampled, asks[0..sampled.len], 0..) |on, *q, i| {
            q.* = .{ .prompt = i };
            if (on) q.* = .{ .prompt = i, .temperature = 0.8 + 0.1 * @as(f32, @floatFromInt(i)), .top_k = top_k[i], .top_p = if (i == 3) 1 else 0.95, .seed = 40 + i };
        }
        var got: [4]Answer = @splat(.{});
        var ids: [4]u64 = undefined;
        try s.together(asks[0..sampled.len], got[0..sampled.len], ids[0..sampled.len]);
        for (sampled, got[0..sampled.len], ids[0..sampled.len], 0..) |on, *g, id, i| {
            try testing.expectEqual(entry.Reason.length, g.reason);
            try testing.expectEqual(@as(usize, TEXT), g.len);
            try testing.expect(s.draftRounds(id) > 0);
            try testing.expect(g.drafted > 0);
            try testing.expect(!s.record(id).spec_disabled_conc);
            if (!on) try expectText("greedy beside sampled, request", i, greedy[i].text(), .length, g);
        }
    }
    try testing.expectEqual(compiled, probe.dev.runtimeCompileCount());
    try testing.expectEqual(late, qwen4.fc_dispatch.lateFcSpecializations());
}

test "group serve: with drafts the tokens of sampled requests are as frequent as without" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    var s = try Server.open(&pack, 4, "4");
    defer s.close();
    entry.setGroupRowsForTest(s.eh, 4);

    const LEN = 8;
    const ROUNDS = 300;
    const settings = [_]Ask{
        .{ .prompt = 0, .max_tokens = LEN, .temperature = 1.0, .top_k = 20 },
        .{ .prompt = 1, .max_tokens = LEN, .temperature = 1.8, .top_k = 5, .top_p = 0.95 },
        .{ .prompt = 2, .max_tokens = LEN, .temperature = 1.4, .top_k = 0 },
    };
    const setting_of = [4]usize{ 0, 1, 2, 2 };
    const Pass = enum { plain, drafts, biased };
    // [pass][setting][token of the answer][token]
    const counts = try alloc.create([3][settings.len][LEN][VOCAB]f64);
    defer alloc.destroy(counts);
    counts.* = @splat(@splat(@splat(@splat(0))));
    var accepted: [3]u64 = @splat(0);
    defer entry.test_group_bias = 0;
    for (std.enums.values(Pass), 0..) |pass, pi| {
        // Too many drafts count in the last pass, and the comparison below must see that.
        entry.test_group_bias = if (pass == .biased) 0.5 else 0;
        for (0..ROUNDS) |r| {
            var got: [4]Answer = @splat(.{});
            var ids: [4]u64 = undefined;
            var asks: [4]Ask = undefined;
            for (&asks, setting_of, 0..) |*q, si, i| {
                q.* = settings[si];
                q.drafts = pass != .plain;
                // Other seeds in each pass, so that they are independent.
                q.seed = 900_000 + 4 * (r + pi * ROUNDS) + i;
            }
            try s.together(&asks, &got, &ids);
            for (&got, setting_of) |*g, si| {
                try testing.expectEqual(@as(usize, LEN), g.len);
                for (g.text(), 0..) |t, at| counts[pi][si][at][t] += 1;
                accepted[pi] += g.accepted;
                if (pass == .plain) try testing.expectEqual(@as(u64, 0), g.drafted);
            }
        }
    }
    // Else only the draws after refused drafts are tested.
    try testing.expect(accepted[1] > ROUNDS / 10);
    try testing.expect(accepted[2] > accepted[1]);
    for (0..settings.len) |si| {
        var wrong: [3]usize = @splat(0);
        for (1..3) |pi| {
            var places: usize = 0;
            for (0..LEN) |at| {
                var chi2: f64 = 0;
                var cells: f64 = 0;
                for (counts[0][si][at], counts[pi][si][at]) |x, y| {
                    if (x + y < 10) continue;
                    chi2 += (x - y) * (x - y) / (x + y);
                    cells += 1;
                }
                if (cells > 1) places += 1;
                // Chance alone is above this less than once in 100,000 runs.
                if (chi2 <= cells + 8 * @sqrt(2 * cells)) continue;
                wrong[pi] += 1;
                if (pi == 1) std.debug.print("[group serve] setting {d}, token {d}: chi2 {d:.1} with {d} cells\n", .{ si, at, chi2, cells });
            }
            // A place where only one token ever comes tests nothing.
            try testing.expect(places >= LEN / 2);
        }
        try testing.expectEqual(@as(usize, 0), wrong[1]);
        try testing.expect(wrong[2] > 0);
    }
}

test "group serve: an answer that ends inside a draft ends at the same token, and the partner goes on" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    var s = try Server.open(&pack, 2, "2");
    defer s.close();
    const first = try s.alone(.{ .prompt = 0 });
    const second = try s.alone(.{ .prompt = 1 });
    var script: Script = .{ .texts = .{ first.text(), second.text() } };
    entry.setDraftsHookForTest(s.eh, Script.hook, &script);
    entry.setGroupRowsForTest(s.eh, 4);

    for ([_]bool{ false, true }) |wrong| {
        script.wrong = wrong;
        for (1..21) |n| {
            var got: [2]Answer = @splat(.{});
            var ids: [2]u64 = undefined;
            script.base = s.next_id;
            try s.together(&.{ .{ .prompt = 0 }, .{ .prompt = 1, .max_tokens = @intCast(n) } }, &got, &ids);
            try expectText("partner of a request with max_tokens", n, first.text(), .length, &got[0]);
            try expectText("max_tokens", n, second.toks[0..n], .length, &got[1]);
            if (n < 8) continue;
            try testing.expect(got[1].accepted > 0);
            if (!wrong) try testing.expectEqual(@as(usize, 4), got[1].longest);
        }
    }
}

test "group serve: an end token or the end of the thinking inside a draft" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    var s = try Server.open(&pack, 2, "2");
    defer s.close();
    const first = try s.alone(.{ .prompt = 0 });
    const second = try s.alone(.{ .prompt = 1 });
    var script: Script = .{ .texts = .{ first.text(), second.text() } };
    entry.setDraftsHookForTest(s.eh, Script.hook, &script);

    var places: usize = 0;
    var gated_inside: usize = 0;
    // With other numbers of rows the tokens fall on other places of a round.
    for ([_]u32{ 4, 3, 4 }, [_]bool{ false, false, true }) |rows, wrong| {
        entry.setGroupRowsForTest(s.eh, rows);
        script.wrong = wrong;
        for (second.text(), 0..) |t, at| {
            if (std.mem.indexOfScalar(u32, second.toks[0..at], t) != null) continue;
            {
                var got: [2]Answer = @splat(.{});
                var ids: [2]u64 = undefined;
                script.base = s.next_id;
                try s.together(&.{ .{ .prompt = 0 }, .{ .prompt = 1, .end = &.{t} } }, &got, &ids);
                try expectText("partner of a request with an end token at", at, first.text(), .length, &got[0]);
                try expectText("end token at", at, second.toks[0..at], .stop, &got[1]);
                places += 1;
            }
            // The same token closes the thinking, and two forced tokens come after it.
            const opener = [_]u32{ 5, 6 };
            const gate: entry.ToolGate = .{ .opener = Span.of(&opener), .names = .{}, .think_end = t };
            const want = try s.alone(.{ .prompt = 1, .gate = &gate });
            try testing.expectEqualSlices(u32, &opener, want.toks[at + 1 ..][0..2]);
            var got: [2]Answer = @splat(.{});
            var ids: [2]u64 = undefined;
            script.base = s.next_id;
            try s.together(&.{ .{ .prompt = 0 }, .{ .prompt = 1, .gate = &gate } }, &got, &ids);
            try expectText("partner of a request whose thinking ends at", at, first.text(), .length, &got[0]);
            try expectText("thinking ends at", at, want.text(), .length, &got[1]);
            if (at > 0) gated_inside += 1;
        }
    }
    try testing.expect(places > 2);
    try testing.expect(gated_inside > 0);
}

test "group serve: rounds with accepted drafts give the same text, and a stop inside one leaves the partner as it is" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    for ([_]bool{ false, true }) |wrong| {
        var s = try Server.open(&pack, 2, "2");
        defer s.close();
        entry.setGroupRowsForTest(s.eh, 4);
        const first = try s.alone(.{ .prompt = 0 });
        const second = try s.alone(.{ .prompt = 1 });
        var script: Script = .{ .texts = .{ first.text(), second.text() }, .wrong = wrong };
        entry.setDraftsHookForTest(s.eh, Script.hook, &script);
        {
            var got: [2]Answer = @splat(.{});
            var ids: [2]u64 = undefined;
            script.base = s.next_id;
            try s.together(&.{ .{ .prompt = 0 }, .{ .prompt = 1 } }, &got, &ids);
            for (&got, [_]*const Answer{ &first, &second }, 0..) |*g, w, i| {
                try expectText("accepted drafts, request", i, w.text(), .length, g);
                try testing.expect(g.accepted > 10);
                if (wrong) try testing.expect(g.accepted < g.drafted) else try testing.expectEqual(g.drafted, g.accepted);
            }
        }
        for ([_]usize{ 6, 7, 8, 9, 23 }) |at| {
            for ([_]bool{ false, true }) |cancel| {
                var got: [2]Answer = @splat(.{});
                script.base = s.next_id;
                got[0].wait_at = 1;
                _ = try s.submit(.{ .prompt = 0 }, &got[0]);
                got[0].waitThere();
                if (cancel) got[1].wait_at = at else got[1].stop_at = at;
                const id = try s.submit(.{ .prompt = 1 }, &got[1]);
                got[0].go();
                if (cancel) {
                    got[1].waitThere();
                    s.eng.cancel.?(s.eh, id);
                    got[1].go();
                }
                for (&got) |*g| g.waitDone();
                try testing.expectEqual(if (cancel) entry.Reason.cancelled else entry.Reason.stop, got[1].reason);
                // The tokens of the round come at once, and none after them.
                try testing.expect(got[1].len >= at and got[1].len < at + 4);
                try testing.expectEqualSlices(u32, second.toks[0..got[1].len], got[1].text());
                try expectText("partner of one that stops inside a round at", at, first.text(), .length, &got[0]);
            }
        }
    }
}

test "group serve: a cancel or a stop of one request leaves the other as it is" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    var s = try Server.open(&pack, 3, "3");
    defer s.close();
    entry.setGroupRowsForTest(s.eh, 4);
    var want: [3]Answer = undefined;
    for (&want, 0..) |*w, i| w.* = try s.alone(.{ .prompt = i });

    for ([_]usize{ 5, 18, 31, 44 }) |at| {
        for ([_]bool{ false, true }) |cancel| {
            var got: [3]Answer = @splat(.{});
            var ids: [3]u64 = undefined;
            got[0].wait_at = 1;
            ids[0] = try s.submit(.{ .prompt = 0 }, &got[0]);
            got[0].waitThere();
            // The tokens of a round go out while the next step runs, so both come during a step.
            if (cancel) got[1].wait_at = at else got[1].stop_at = at;
            for (1..3) |i| ids[i] = try s.submit(.{ .prompt = i }, &got[i]);
            got[0].go();
            if (cancel) {
                got[1].waitThere();
                s.eng.cancel.?(s.eh, ids[1]);
                got[1].go();
            }
            for (&got) |*g| g.waitDone();
            try testing.expectEqual(if (cancel) entry.Reason.cancelled else entry.Reason.stop, got[1].reason);
            try testing.expectEqualSlices(u32, want[1].toks[0..got[1].len], got[1].text());
            try expectText("first beside one that stops at", at, want[0].text(), .length, &got[0]);
            try expectText("third beside one that stops at", at, want[2].text(), .length, &got[2]);
            // The two others go on with drafts.
            for ([_]u64{ ids[0], ids[2] }) |id| try testing.expect(!s.record(id).spec_disabled_conc);
        }
    }
}

test "group serve: above the limit nothing drafts, and a request more ends the drafts for good" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    var s = try Server.open(&pack, 4, "2");
    defer s.close();
    entry.setGroupRowsForTest(s.eh, 4);
    var want: [4]Answer = undefined;
    for (&want, 0..) |*w, i| w.* = try s.alone(.{ .prompt = i });

    // Four at once. The first still reads its prompt when the others come, so it never drafts either.
    {
        var asks: [4]Ask = undefined;
        for (&asks, 0..) |*q, i| q.* = .{ .prompt = i };
        var got: [4]Answer = @splat(.{});
        var ids: [4]u64 = undefined;
        try s.together(&asks, &got, &ids);
        for (&got, &want, ids, 0..) |*g, *w, id, i| {
            try expectText("above the limit, request", i, w.text(), .length, g);
            try testing.expectEqual(@as(u64, 0), g.drafted);
            for (s.record(id).group_rounds) |r| try testing.expectEqual(@as(u32, 0), r);
        }
    }

    // Two draft. A third comes at token `at` of the first, and ends or is cancelled before them.
    for ([_]usize{ 9, 26, 40 }) |at| {
        for ([_]bool{ false, true }) |cancel| {
            var got: [3]Answer = @splat(.{});
            var ids: [3]u64 = undefined;
            got[0].wait_at = 1;
            ids[0] = try s.submit(.{ .prompt = 0 }, &got[0]);
            got[0].waitThere();
            ids[1] = try s.submit(.{ .prompt = 1 }, &got[1]);
            got[1].wait_at = at;
            got[0].go();
            got[1].waitThere();
            if (cancel) got[2].wait_at = 4;
            ids[2] = try s.submit(.{ .prompt = 2, .max_tokens = 12 }, &got[2]);
            got[1].go();
            if (cancel) {
                got[2].waitThere();
                s.eng.cancel.?(s.eh, ids[2]);
                got[2].go();
            }
            for (&got) |*g| g.waitDone();
            for (0..2) |i| {
                try expectText("two that drafted before a third, at", at, want[i].text(), .length, &got[i]);
                try testing.expect(s.record(ids[i]).spec_disabled_conc);
                try testing.expect(s.draftRounds(ids[i]) > 0);
                // All rounds with drafts came before the third.
                try testing.expect(s.draftRounds(ids[i]) <= at);
            }
            if (!cancel) try expectText("the third, at", at, want[2].toks[0..12], .length, &got[2]);
            try testing.expectEqual(@as(u64, 0), got[2].drafted);
        }
    }

    // Two more come while the first is alone in its tree rounds.
    {
        var got: [3]Answer = @splat(.{});
        var ids: [3]u64 = undefined;
        got[0].wait_at = 20;
        ids[0] = try s.submit(.{ .prompt = 0 }, &got[0]);
        got[0].waitThere();
        for (1..3) |i| ids[i] = try s.submit(.{ .prompt = i, .max_tokens = 20 }, &got[i]);
        got[0].go();
        for (&got) |*g| g.waitDone();
        try testing.expect(got[0].drafted > 0);
        try expectText("tree rounds before two more, request", 0, want[0].text(), .length, &got[0]);
        for (1..3) |i| try expectText("tree rounds before two more, request", i, want[i].toks[0..20], .length, &got[i]);
        for (ids) |id| try testing.expectEqual(@as(u32, 0), s.draftRounds(id));
    }
}

test "group serve: a request that comes just before the choice of the step does not change the text of the first" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    // Drafts for groups off, so the second request ends the drafts of the first.
    var s = try Server.open(&pack, 2, "1");
    defer s.close();
    const first = try s.alone(.{ .prompt = 0 });
    const second = try s.alone(.{ .prompt = 1 });

    const Late = struct {
        s: *Server,
        first: *const Answer,
        at: usize,
        answer: Answer = .{},
        sent: bool = false,

        // On the engine's thread, which is also the one that writes `first`.
        fn run(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.sent or self.first.done or self.first.len < self.at) return;
            self.sent = true;
            _ = self.s.submit(.{ .prompt = 1 }, &self.answer) catch @panic("submit");
        }
    };
    var wrong: usize = 0;
    for ([_]usize{ 5, 20, 41 }) |at| {
        var got: Answer = .{};
        var late: Late = .{ .s = &s, .first = &got, .at = at };
        entry.test_before_mode_check = .{ .ctx = &late, .run = Late.run };
        defer entry.test_before_mode_check = null;
        _ = try s.submit(.{ .prompt = 0 }, &got);
        got.waitDone();
        try testing.expect(late.sent);
        late.answer.waitDone();
        try testing.expect(got.drafted > 0);
        expectText("first, a second came between the two counts at", at, first.text(), .length, &got) catch {
            wrong += 1;
        };
        try expectText("the second that came at", at, second.text(), .length, &late.answer);
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}

test "group serve: a request that comes during the first token of another ends its work for the drafter" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    const appends = &qwen4.drafter_dflash2.appends_for_test;
    // Drafts for groups off, so the second request ends the drafts of the first.
    var s = try Server.open(&pack, 2, "1");
    defer s.close();
    const first = try s.alone(.{ .prompt = 0 });
    const second = try s.alone(.{ .prompt = 1 });

    var got: [2]Answer = .{ .{ .wait_at = 1 }, .{ .wait_at = 1 } };
    _ = try s.submit(.{ .prompt = 0 }, &got[0]);
    got[0].waitThere();
    _ = try s.submit(.{ .prompt = 1, .max_tokens = 10 }, &got[1]);
    got[0].go();
    got[1].waitThere();
    // From here on both decode, then the first alone. It does not draft any more.
    const before = appends.load(.monotonic);
    got[1].go();
    for (&got) |*g| g.waitDone();
    try testing.expectEqual(@as(u64, 0), got[0].drafted);
    try expectText("first, a second came during its first token", 0, first.text(), .length, &got[0]);
    try expectText("second, that came during the first token", 0, second.toks[0..10], .length, &got[1]);
    try testing.expectEqual(before, appends.load(.monotonic));
}

test "group serve: requests one after the other take no memory for more of them, two at once do" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    var s = try Server.open(&pack, 4, "1");
    defer s.close();
    const gpu = vt.executorForTest(entry.modelForTest(s.eh).?);
    const contract = gpu.memory_contract;
    try testing.expectEqual(@as(u32, 1), contract.extra_block_count);
    const block_bytes = contract.bytesInExtraBlock(0);
    try testing.expect(block_bytes > 0);
    const opened = gpu.liveMemoryStats(false).active;

    var want: [2]Answer = undefined;
    for (&want, 0..) |*w, i| w.* = try s.alone(.{ .prompt = i });
    try testing.expectEqual(@as(u32, 1), gpu.readyPlacesCount());
    try testing.expectEqual(opened, gpu.liveMemoryStats(false).active);

    var got: [2]Answer = @splat(.{});
    var ids: [2]u64 = undefined;
    try s.together(&.{ .{ .prompt = 0 }, .{ .prompt = 1 } }, &got, &ids);
    for (&got, &want, 0..) |*g, *w, i| try expectText("two at once, request", i, w.text(), .length, g);
    try testing.expectEqual(@as(u32, 4), gpu.readyPlacesCount());
    try testing.expectEqual(opened + block_bytes, gpu.liveMemoryStats(false).active);
}

test "group serve: a prompt beside another request does not stop for the drafter's rings" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    // All three are below the limit, so each prompt gives its rows to the drafter.
    var s = try Server.open(&pack, 4, "4");
    defer s.close();

    var got: [3]Answer = .{ .{ .wait_at = 1 }, .{}, .{} };
    _ = try s.submit(.{ .prompt = 0, .max_tokens = 1 }, &got[0]);
    got[0].waitThere();
    const before = qwen4.drafter_dflash2.appends_for_test.load(.monotonic);
    _ = try s.submit(.{ .prompt = 4, .max_tokens = 1 }, &got[1]);
    _ = try s.submit(.{ .prompt = 4, .max_tokens = 1 }, &got[2]);
    got[0].go();
    for (&got) |*g| g.waitDone();
    for (&got) |*g| try testing.expectEqual(entry.Reason.length, g.reason);
    // No request drafts, so the rows of the prompts never have to go into rings.
    try testing.expectEqual(before, qwen4.drafter_dflash2.appends_for_test.load(.monotonic));
}

test "group serve: without drafts no step does work for the drafter" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    const appends = &qwen4.drafter_dflash2.appends_for_test;
    const fail = &qwen4.metal_executor.MetalExecutor.fail_captures_for_test;
    defer fail.* = false;

    // Two requests draft, and the first is left alone. Its last 36 tokens are plain steps.
    {
        var s = try Server.open(&pack, 2, "2");
        defer s.close();
        entry.setGroupRowsForTest(s.eh, 4);
        var want: [2]Answer = undefined;
        for (&want, 0..) |*w, i| w.* = try s.alone(.{ .prompt = i });
        // The first pair waits for the extra block. The second finds it.
        for (0..2) |pair| {
            var got: [2]Answer = @splat(.{});
            if (pair == 1) got[0].wait_at = 60;
            const first = try s.submit(.{ .prompt = 0 }, &got[0]);
            _ = try s.submit(.{ .prompt = 1, .max_tokens = 10 }, &got[1]);
            if (pair == 1) {
                got[0].waitThere();
                try testing.expect(got[1].done);
                const before = appends.load(.monotonic);
                try testing.expect(before > 0);
                got[0].go();
                got[0].waitDone();
                try testing.expectEqual(before, appends.load(.monotonic));
                try testing.expect(s.draftRounds(first) > 0);
            }
            for (&got) |*g| g.waitDone();
            try expectText("left alone, pair", pair, want[0].text(), .length, &got[0]);
            try expectText("the partner that ends first, pair", pair, want[1].toks[0..10], .length, &got[1]);
        }
    }

    // No memory for the captures. From the first token of the second request on, every step is plain.
    fail.* = true;
    var s = try Server.open(&pack, 2, "2");
    defer s.close();
    entry.setGroupRowsForTest(s.eh, 4);
    var want: [2]Answer = undefined;
    for (&want, 0..) |*w, i| w.* = try s.alone(.{ .prompt = i });
    // The first pair learns it when the extra block comes. In the second pair also the prompt of the second request, and
    // the steps of the first one beside it, do no work for the drafter.
    for (0..2) |pair| {
        var got: [2]Answer = .{ .{ .wait_at = 1 }, .{ .wait_at = 1 } };
        var ids: [2]u64 = undefined;
        ids[0] = try s.submit(.{ .prompt = 0 }, &got[0]);
        got[0].waitThere();
        var before = appends.load(.monotonic);
        ids[1] = try s.submit(.{ .prompt = 1 }, &got[1]);
        got[0].go();
        got[1].waitThere();
        if (pair == 0) before = appends.load(.monotonic);
        got[1].go();
        for (&got) |*g| g.waitDone();
        try testing.expectEqual(before, appends.load(.monotonic));
        for (&got, &want, ids, 0..) |*g, *w, id, i| {
            try expectText("without captures, request", i, w.text(), .length, g);
            try testing.expectEqual(@as(u64, 0), g.drafted);
            for (s.record(id).group_rounds) |r| try testing.expectEqual(@as(u32, 0), r);
        }
    }
    // One request alone drafts as always.
    var solo: Answer = .{};
    _ = try s.submit(.{ .prompt = 0 }, &solo);
    solo.waitDone();
    try testing.expect(solo.drafted > 0);
    try expectText("alone after that", 0, want[0].text(), .length, &solo);
}

test "group serve: one that cannot draft beside three that do takes one row, and the three keep their drafts" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    qwen4.fallback_guard.setFallbackDebugModeForTest(.strict);
    defer qwen4.fallback_guard.setFallbackDebugModeForTest(null);
    var s = try Server.open(&pack, 4, "4");
    defer s.close();
    var want: [4]Answer = undefined;
    for (&want, 0..) |*w, i| w.* = try s.alone(.{ .prompt = i });
    const with_logprobs = try s.alone(.{ .prompt = 1, .logprobs = 3 });
    const late = qwen4.fc_dispatch.lateFcSpecializations();

    for ([_]Ask{ .{ .prompt = 1, .logprobs = 3 }, .{ .prompt = 1, .drafts = false }, .{ .prompt = 1, .drafts = false, .temperature = 0.9, .top_k = 0 } }) |plain| {
        for ([_]f32{ 0, 0.9 }) |temperature| {
            var asks: [4]Ask = undefined;
            for (&asks, 0..) |*q, i| q.* = .{ .prompt = i, .temperature = if (i == 2) temperature else 0, .top_k = 20 };
            asks[1] = plain;
            var got: [4]Answer = @splat(.{});
            var ids: [4]u64 = undefined;
            try s.together(&asks, &got, &ids);
            for (&got, ids, 0..) |*g, id, i| {
                if (asks[i].temperature == 0) try expectText("beside one that cannot draft, request", i, want[i].text(), .length, g);
                try testing.expectEqual(i != 1, s.draftRounds(id) > 0);
                try testing.expectEqual(i != 1, g.drafted > 0);
                try testing.expectEqual(@as(usize, TEXT), g.len);
            }
            if (plain.logprobs == 0) continue;
            try testing.expectEqual(@as(usize, TEXT), got[1].n_logprobs);
            // The row of a step for several requests has the same bits as the row of one.
            try testing.expectEqualSlices(f32, &with_logprobs.logprobs, &got[1].logprobs);
        }
    }
    try testing.expectEqual(late, qwen4.fc_dispatch.lateFcSpecializations());
}

test "group serve (#503): JSON output alone drafts until the JSON starts, and beside others it leaves their steps as they are" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    qwen4.fallback_guard.setFallbackDebugModeForTest(.strict);
    defer qwen4.fallback_guard.setFallbackDebugModeForTest(null);
    // Tokens that the random model never picks itself (`isLive` in `hint_pack_write.zig`): one for each character.
    const FIRST = 800;
    const JSON = [_]u32{ FIRST + '1', FIRST + '2', FIRST + '2', FIRST + '1' };
    const END = 1000;
    const texts = comptime blk: {
        var all: [VOCAB]?[]const u8 = @splat(null);
        for (0x20..0x7f) |c| all[FIRST + c] = &[1]u8{c};
        break :blk all;
    };
    var s = try Server.open(&pack, 4, "4");
    defer s.close();
    try entry.useTokenTextsForTest(s.eh, &texts);
    var want: [4]Answer = undefined;
    for (&want, 0..) |*w, i| w.* = try s.alone(.{ .prompt = i });
    const text = want[1].text();

    var starts: usize = 0;
    var drafted: u64 = 0;
    var started_inside: usize = 0;
    for (text, 0..) |t, at| {
        if (std.mem.indexOfScalar(u32, text[0..at], t) != null) continue;
        starts += 1;
        var full: [TEXT + JSON.len]u32 = undefined;
        @memcpy(full[0 .. at + 1], text[0 .. at + 1]);
        @memcpy(full[at + 1 ..][0..JSON.len], &JSON);
        const answer = full[0 .. at + 1 + JSON.len];
        const ask: Ask = .{ .prompt = 1, .json_after = t, .end = &.{END} };

        // Alone: without drafts, with those of the drafter, and with the text that the model would write without JSON. Those
        // are right until the JSON starts and go on behind it. In the last run one token of each round is wrong.
        for (0..4) |run| {
            var script: Script = .{ .base = s.next_id, .texts = .{ text, text }, .wrong = run == 3 };
            if (run >= 2) entry.setSoloDraftsForTest(s.eh, .{ .hook = Script.hook, .ctx = &script });
            defer entry.setSoloDraftsForTest(s.eh, null);
            var q = ask;
            q.drafts = run > 0;
            var got: Answer = .{};
            const id = try s.submit(q, &got);
            got.waitDone();
            expectText("JSON alone, start at", at, answer, .stop, &got) catch |err| {
                std.debug.print("[group serve] in run {d}\n", .{run});
                return err;
            };
            if (run == 0) try testing.expectEqual(@as(u64, 0), got.drafted);
            drafted += got.drafted;
            // The last token of a round does not count as an accepted draft, so with `t` as the second token there is none.
            if (run == 2 and at > 1) {
                try testing.expect(got.accepted > 0);
                started_inside += 1;
            }
            try testing.expectEqual(@as(u64, 0), s.record(id).plain_pipelined_steps);
        }

        // Beside others: three that draft, and three that do not.
        for ([_]bool{ true, false }) |drafts| {
            var asks: [4]Ask = undefined;
            for (&asks, 0..) |*q, i| q.* = .{ .prompt = i, .drafts = drafts };
            asks[1] = ask;
            var got: [4]Answer = @splat(.{});
            var ids: [4]u64 = undefined;
            try s.together(&asks, &got, &ids);
            for (&got, ids, 0..) |*g, id, i| {
                if (i == 1) {
                    try expectText("JSON beside others, start at", at, answer, .stop, g);
                    try testing.expectEqual(@as(u32, 0), s.draftRounds(id));
                } else {
                    try expectText("beside JSON, request", i, want[i].text(), .length, g);
                    try testing.expectEqual(drafts, s.draftRounds(id) > 0);
                    try testing.expectEqual(@as(u32, 0), s.record(id).cpu_sample_steps);
                }
            }
        }
    }
    try testing.expect(starts > 2);
    try testing.expect(drafted > 0);
    try testing.expect(started_inside > 1);

    // A token that ends the text comes in the thinking: it is forbidden there, and with drafts too.
    const end = text[text.len / 2];
    const no_end: Ask = .{ .prompt = 1, .json_after = 1001, .end = &.{end} };
    const plain = try s.alone(no_end);
    try testing.expectEqual(@as(usize, TEXT), plain.len);
    try testing.expectEqual(@as(?usize, null), std.mem.indexOfScalar(u32, plain.text(), end));
    var with_drafts: Answer = .{};
    _ = try s.submit(no_end, &with_drafts);
    with_drafts.waitDone();
    try expectText("the end token is forbidden", 0, plain.text(), .length, &with_drafts);
    try testing.expect(with_drafts.drafted > 0);
    // Also if it is drafted, and the model wants it: the drafts are its text without JSON.
    {
        var script: Script = .{ .base = s.next_id, .texts = .{ text, text } };
        entry.setSoloDraftsForTest(s.eh, .{ .hook = Script.hook, .ctx = &script });
        defer entry.setSoloDraftsForTest(s.eh, null);
        var drafted_end: Answer = .{};
        _ = try s.submit(no_end, &drafted_end);
        drafted_end.waitDone();
        try expectText("the end token is forbidden as a draft", 0, plain.text(), .length, &drafted_end);
    }

    // Without an end token nothing fits after the JSON: only this request fails.
    const endless: Ask = .{ .prompt = 1, .json_after = text[0] };
    for ([_]bool{ true, false }) |drafts| {
        var asks: [4]Ask = undefined;
        for (&asks, 0..) |*q, i| q.* = .{ .prompt = i, .drafts = drafts };
        asks[1] = endless;
        var got: [4]Answer = @splat(.{});
        var ids: [4]u64 = undefined;
        try s.together(&asks, &got, &ids);
        for (&got, 0..) |*g, i| {
            if (i == 1) {
                try testing.expectEqual(entry.Reason.failed, g.reason);
                try testing.expectEqualSlices(u32, &(.{text[0]} ++ JSON), g.text());
            } else try expectText("beside JSON that fails, request", i, want[i].text(), .length, g);
        }
    }
    var failed: Answer = .{};
    _ = try s.submit(endless, &failed);
    failed.waitDone();
    try testing.expectEqual(entry.Reason.failed, failed.reason);
    // The engine goes on.
    const after = try s.alone(.{ .prompt = 0 });
    try expectText("after the failure", 0, want[0].text(), .length, &after);
}

test "group serve: turns that are kept during rounds with drafts leave the rows of the others as they are" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    // Four requests end one after the other. To keep its turn, the engine runs a step for each, between the group steps.
    var s = try Server.open(&pack, 8, "8");
    defer s.close();
    entry.setGroupRowsForTest(s.eh, 4);
    const plain: Ask = .{ .prompt = 1, .logprobs = 3 };
    const want = try s.alone(plain);

    var asks: [8]Ask = undefined;
    for (&asks, 0..) |*q, i| q.* = if (i < 4)
        .{ .prompt = i, .max_tokens = @intCast(9 + 8 * i), .keep = true }
    else
        .{ .prompt = i % 4, .temperature = if (i == 4) 0.9 else 0 };
    asks[6] = plain;
    asks[7] = plain;
    var got: [8]Answer = @splat(.{});
    var ids: [8]u64 = undefined;
    try s.together(&asks, &got, &ids);
    var drafted: usize = 0;
    for (asks, &got, ids) |q, *g, id| {
        try testing.expectEqual(entry.Reason.length, g.reason);
        try testing.expectEqual(@as(usize, q.max_tokens), g.len);
        drafted += s.draftRounds(id);
    }
    try testing.expect(drafted > 0);
    for (got[6..]) |*g| {
        try expectText("with logprobs beside kept turns", 0, want.text(), .length, g);
        try testing.expectEqualSlices(f32, &want.logprobs, &g.logprobs);
    }
}

test "group serve: a sampled request that goes on drafting alone beside one that cannot keeps its distribution" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    var s = try Server.open(&pack, 3, "3");
    defer s.close();
    entry.setGroupRowsForTest(s.eh, 4);

    // The second request ends early. Until then the drafts of the first are drawn together with its, later they are the
    // best line of a tree, and the old probabilities must not count for them.
    const LEN = 10;
    const ROUNDS = 400;
    const counts = try alloc.create([2][LEN][VOCAB]f64);
    defer alloc.destroy(counts);
    counts.* = @splat(@splat(@splat(0)));
    for ([_]bool{ false, true }, counts, 0..) |drafts, *own, pi| {
        for (0..ROUNDS) |r| {
            const seed = 700_000 + 2 * (r + pi * ROUNDS);
            var got: [3]Answer = @splat(.{});
            var ids: [3]u64 = undefined;
            try s.together(&.{
                .{ .prompt = 0, .max_tokens = LEN, .drafts = drafts, .temperature = 1.2, .top_k = 20, .seed = seed },
                .{ .prompt = 1, .max_tokens = 4, .drafts = drafts, .temperature = 1.2, .top_k = 20, .seed = seed + 1 },
                .{ .prompt = 2, .max_tokens = LEN, .drafts = false },
            }, &got, &ids);
            try testing.expectEqual(@as(usize, LEN), got[0].len);
            try testing.expectEqual(drafts, got[0].drafted > 0);
            for (got[0].text(), own) |t, *at| at[t] += 1;
        }
    }
    for (0..LEN) |at| {
        var chi2: f64 = 0;
        var cells: f64 = 0;
        for (counts[0][at], counts[1][at]) |x, y| {
            if (x + y < 10) continue;
            chi2 += (x - y) * (x - y) / (x + y);
            cells += 1;
        }
        errdefer std.debug.print("[group serve] token {d}: chi2 {d:.1} with {d} cells\n", .{ at, chi2, cells });
        try testing.expect(chi2 <= cells + 8 * @sqrt(2 * cells));
    }
}

test "group serve: a partner that comes during tree rounds drafts too, and one that cannot draft leaves the first its drafts" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    var s = try Server.open(&pack, 2, "2");
    defer s.close();
    const first = try s.alone(.{ .prompt = 0 });
    const second = try s.alone(.{ .prompt = 1 });
    entry.setGroupRowsForTest(s.eh, 4);

    for ([_]Ask{ .{ .prompt = 1 }, .{ .prompt = 1, .drafts = false }, .{ .prompt = 1, .temperature = 0.8 } }) |partner| {
        for ([_]usize{ 2, 17, 30 }) |at| {
            var got: [2]Answer = @splat(.{});
            var ids: [2]u64 = undefined;
            got[0].wait_at = at;
            ids[0] = try s.submit(.{ .prompt = 0 }, &got[0]);
            got[0].waitThere();
            ids[1] = try s.submit(partner, &got[1]);
            got[0].go();
            for (&got) |*g| g.waitDone();
            try expectText("first, partner came at", at, first.text(), .length, &got[0]);
            if (partner.temperature == 0) try expectText("partner that came at", at, second.text(), .length, &got[1]);
            try testing.expect(s.draftRounds(ids[0]) > 0);
            try testing.expectEqual(partner.drafts, s.draftRounds(ids[1]) > 0);
            try testing.expect(!s.record(ids[0]).spec_disabled_conc);
        }
    }
}

/// Damages one request just before a call for several, once.
const Damage = struct {
    const Call = entry.Qwen4EngineRuntime.GroupCall;
    at: Call,
    /// The calls of this kind that pass first.
    after: u32 = 3,
    seen: u32 = 0,
    slot: ?u32 = null,
    /// Instead of damage: from then on every call for several with this request fails, before or after it is sent.
    fault: enum { none, before, sent } = .none,
    pack: *const Pack,
    /// The prompt of the request in `slot`.
    prompt: ?usize = null,

    fn hook(ctx: *anyopaque, call: Call, model: *anyopaque, slots: []const u32) void {
        const self: *Damage = @ptrCast(@alignCast(ctx));
        if (call != self.at or self.slot != null) return;
        self.seen += 1;
        if (self.seen <= self.after) return;
        const victim = slots[slots.len / 2];
        const executor = vt.executorForTest(model);
        const state = executor.slotStatePtr(victim).?;
        if (self.fault != .none) {
            executor.group_fault_for_test = .{ .slot = victim, .sent = self.fault == .sent };
        } else switch (call) {
            // The executor and the ledger disagree about the length of this request.
            .step => state.kv_pos += 1,
            // What the last step kept for the commit of this request is not usable.
            .commit_and_step, .commit => {
                const capture = if (state.verify_capture) |*vc| vc else return;
                if (capture.active_len == 0 or !capture.gdn_replay_valid) return;
                capture.gdn_replay_valid = false;
            },
        }
        self.slot = victim;
        const text = vt.ledgerPtr(model).seqTokens(vt.seqHandleForSlotForTest(model, victim).?) catch return;
        for (LENGTHS, 0..) |len, i| {
            if (text.len < len) continue;
            for (text[0..len], self.pack.prompt[i..][0..len]) |t, want| {
                if (t != want) break;
            } else self.prompt = i;
        }
    }
};

test "group serve: a request that cannot take part in a call for several ends alone" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();

    const Case = struct { call: Damage.Call, temperature: f32 = 0, top_k: u32 = 0, fault: @FieldType(Damage, "fault") = .none, ends: usize = 1 };
    var wrong: usize = 0;
    // With a temperature a step gives all logits of each request, and with a top-k also only the best of them.
    for ([_]Case{
        .{ .call = .step },
        .{ .call = .step, .temperature = 0.7 },
        .{ .call = .step, .temperature = 0.7, .top_k = 8 },
        .{ .call = .commit_and_step },
        .{ .call = .commit },
        // A call that fails before it is sent: each takes the step or the commit alone.
        .{ .call = .step, .fault = .before, .ends = 0 },
        .{ .call = .commit, .fault = .before, .ends = 0 },
        // The commits that waited for this step then go together, and alone. One of them fails also alone.
        .{ .call = .commit_and_step, .fault = .before, .ends = 1 },
        // After it is sent nobody knows what the GPU has written.
        .{ .call = .step, .fault = .sent, .ends = 3 },
        .{ .call = .commit_and_step, .fault = .sent, .ends = 3 },
    }) |case| {
        const call = case.call;
        var s = try Server.open(&pack, 3, "3");
        defer s.close();
        var asks: [3]Ask = undefined;
        // The second ends early, so that the three also commit in a call of their own.
        for (&asks, 0..) |*q, i| q.* = .{ .prompt = i, .drafts = call != .step, .max_tokens = if (i == 1 and call == .commit) 24 else TEXT, .temperature = case.temperature, .top_k = case.top_k };
        var want: [3]Answer = undefined;
        for (&want, asks) |*w, q| w.* = try s.alone(q);

        var damage: Damage = .{ .at = call, .after = if (call == .commit) 0 else 3, .fault = case.fault, .pack = &pack };
        entry.setGroupCallHookForTest(s.eh, Damage.hook, &damage);
        var got: [3]Answer = @splat(.{});
        var ids: [3]u64 = undefined;
        try s.together(&asks, &got, &ids);
        // Without it the case tests nothing.
        try testing.expect(damage.slot != null);
        try testing.expect(damage.prompt != null);

        var failed: usize = 0;
        for (&got, &want, 0..) |*g, *w, i| {
            if (g.reason == .failed) {
                failed += 1;
                if (case.ends == 1 and i != damage.prompt.?) wrong += 1;
                try testing.expect(g.len < w.len);
                try testing.expectEqualSlices(u32, w.text()[0..g.len], g.text());
            } else {
                try expectText("beside a request that fails", i, w.text(), .length, g);
            }
        }
        std.debug.print("[group serve] {s}, temperature {d}, top-k {d}, fault {s}: {d} of 3 requests failed, {d} should\n", .{ @tagName(call), case.temperature, case.top_k, @tagName(case.fault), failed, case.ends });
        if (failed != case.ends) wrong += 1;
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}

/// Makes one step with drafts impossible for the whole group. The next call finds all as before.
const NotTogether = struct {
    steps: u32 = 0,
    off: bool = false,
    done: bool = false,

    fn hook(ctx: *anyopaque, call: Damage.Call, model: *anyopaque, _: []const u32) void {
        const self: *NotTogether = @ptrCast(@alignCast(ctx));
        const executor = vt.executorForTest(model);
        if (self.off) {
            executor.verify_ready = true;
            self.off = false;
            self.done = true;
        }
        if (self.done or call != .commit_and_step) return;
        self.steps += 1;
        if (self.steps < 4) return;
        executor.verify_ready = false;
        self.off = true;
    }
};

test "group serve: when a step for several is not possible, each goes on alone" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    var s = try Server.open(&pack, 3, "3");
    defer s.close();
    var asks: [3]Ask = undefined;
    for (&asks, 0..) |*q, i| q.* = .{ .prompt = i };
    var want: [3]Answer = undefined;
    for (&want, asks) |*w, q| w.* = try s.alone(q);

    var state: NotTogether = .{};
    entry.setGroupCallHookForTest(s.eh, NotTogether.hook, &state);
    var got: [3]Answer = @splat(.{});
    var ids: [3]u64 = undefined;
    try s.together(&asks, &got, &ids);
    try testing.expect(state.done);
    for (&got, &want, 0..) |*g, *w, i| try expectText("after a step that was not possible", i, w.text(), .length, g);
}

/// What the check before a step for several costs. One request alone does not call it.
const PlanTime = struct {
    result: anyerror!void = error.DidNotRun,

    fn hook(ctx: *anyopaque, model: *anyopaque) void {
        const self: *PlanTime = @ptrCast(@alignCast(ctx));
        self.result = run(model);
    }

    fn run(model: *anyopaque) !void {
        const executor = vt.executorForTest(model);
        try executor.materializeExtraBlocksSync();
        var slots: [32]u32 = undefined;
        for (&slots, 0..) |*slot, i| slot.* = @intCast(i);
        const tokens: [32]u32 = @splat(7);
        var refused: [32]?qwen4.metal_executor.ExecutorError = undefined;
        for ([_]usize{ 2, 8, 16, 32 }) |n| {
            const ROUNDS = 2000;
            const t0 = std.Io.Clock.awake.now(io).nanoseconds;
            for (0..ROUNDS) |_| {
                const bad = try executor.planGroupStep(.{ .plain = .{ .slots = slots[0..n], .tokens = tokens[0..n] } }, refused[0..n]);
                try testing.expectEqual(@as(usize, 0), bad);
            }
            const ns = @divTrunc(std.Io.Clock.awake.now(io).nanoseconds - t0, ROUNDS);
            std.debug.print("[group serve] plan of a step for {d} requests: {d} ns\n", .{ n, ns });
        }
    }
};

test "group serve: the time of the check before a step for several" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    const rows = "MLX_SERVE_QWEN4_GROUP_ROWS";
    _ = setenv(rows, "32", 1);
    defer _ = unsetenv(rows);
    var s = try Server.open(&pack, 32, "0");
    defer s.close();
    var time: PlanTime = .{};
    try testing.expect(entry.runIdleHookWaitForTest(s.eh, PlanTime.hook, &time, 10 * std.time.ns_per_s));
    try time.result;
}

/// Three sequences through the C ABI on the engine's thread. The state of the second is not finite.
const OneBadRow = struct {
    prompts: [3][]const u32,
    result: anyerror!void = error.DidNotRun,

    fn hook(ctx: *anyopaque, model: *anyopaque) void {
        const self: *OneBadRow = @ptrCast(@alignCast(ctx));
        self.result = self.run(model);
    }

    fn run(self: *const OneBadRow, model: *anyopaque) !void {
        const table = vt.loadVtableV3();
        const executor = vt.executorForTest(model);
        try executor.materializeExtraBlocksSync();
        var logits: [3 * VOCAB]f32 = undefined;
        var written: usize = 0;
        var seqs: [3]u64 = undefined;
        var made: usize = 0;
        defer for (seqs[0..made]) |s| table.free_slot.?(model, s, 0, 0);
        for (self.prompts, &seqs, 0..) |prompt, *s, i| {
            const hint: vt.CacheHint = .{ .cold = true };
            var cached: u32 = 0;
            try testing.expect(table.alloc_slot.?(model, 100 + i, Span.of(prompt), &hint, s, &cached).isOk());
            made += 1;
            try testing.expect(table.prefill.?(model, s.*, Span.of(prompt), 0, true, &logits, VOCAB, &written).isOk());
        }

        const bad: u32 = @intCast(seqs[1]);
        const state = executor.slotStatePtr(bad).?;
        for (state.gdn_states) |t| @memset(t.raw.hostSlice(u16).?, 0x7FC0);
        if (state.gdn_states_alt) |alt| for (alt) |t| @memset(t.raw.hostSlice(u16).?, 0x7FC0);

        const next = [_]u32{ 7, 135, 263 };
        const step = table.decode_step.?(model, vt.Span(u64).of(&seqs), Span.of(&next), &logits, logits.len, &written);
        // The host has to hear which row is bad. The others have moved, so it gets them.
        try testing.expect(!step.isOk());
        try testing.expect(std.mem.indexOf(u8, step.whySlice(), "row 1 ") != null);
        try testing.expectEqual(@as(usize, 3 * VOCAB), written);
        for (logits, 0..) |x, at| try testing.expectEqual(at / VOCAB != 1, std.math.isFinite(x));
        try testing.expect(!vt.slotPositionSnapshotForTest(model, bad).usable);
        var usable: usize = 0;
        for ([_]usize{ 0, 2 }) |i| {
            const place = vt.slotPositionSnapshotForTest(model, @intCast(seqs[i]));
            std.debug.print("[group serve] C ABI, good sequence {d}: usable {}, {d} tokens in the ledger, {d} in the executor\n", .{ i, place.usable, place.seq_len, place.kv_pos.? });
            if (place.usable and place.seq_len == place.kv_pos.?) usable += 1;
        }
        try testing.expectEqual(@as(usize, 2), usable);

        // They go on together.
        const good = [_]u64{ seqs[0], seqs[2] };
        try testing.expect(table.decode_step.?(model, vt.Span(u64).of(&good), Span.of(next[0..2]), &logits, 2 * VOCAB, &written).isOk());
        try testing.expectEqual(@as(usize, 2 * VOCAB), written);
        for (logits[0 .. 2 * VOCAB]) |x| try testing.expect(std.math.isFinite(x));
    }
};

test "group serve: a bad row in a step for several through the C ABI ends alone" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    var s = try Server.open(&pack, 3, "0");
    defer s.close();
    var three: OneBadRow = .{ .prompts = undefined };
    for (&three.prompts, 0..) |*p, i| p.* = pack.prompt[i..][0..LENGTHS[i]];
    try testing.expect(entry.runIdleHookWaitForTest(s.eh, OneBadRow.hook, &three, 10 * std.time.ns_per_s));
    try three.result;
}

test "group serve (#hunt-1231qz): ragged pad obeys maxDraftAt when one request crosses 2048..2051 while peer drafts" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    qwen4.fallback_guard.setFallbackDebugModeForTest(.strict);
    defer qwen4.fallback_guard.setFallbackDebugModeForTest(null);

    var s = try Server.open(&pack, 4, "4");
    defer s.close();
    const want_boundary = try s.alone(.{ .prompt = 5 }); // length 2045 -> crosses 2048..2051 during decode
    const want_short = try s.alone(.{ .prompt = 1 }); // length 61 -> drafts full 4-row chain throughout

    var asks = [_]Ask{ .{ .prompt = 5 }, .{ .prompt = 1 } };
    var got: [2]Answer = @splat(.{});
    var ids: [2]u64 = undefined;
    try s.together(&asks, &got, &ids);
    try expectText("boundary 2045 request", 0, want_boundary.text(), .length, &got[0]);
    try expectText("short peer drafting beside 2045", 1, want_short.text(), .length, &got[1]);
    try testing.expect(s.draftRounds(ids[0]) > 0);
    try testing.expect(s.draftRounds(ids[1]) > 0);
    try testing.expect(got[1].drafted > 0);
}

test "group serve (plugin-port): copy drafts engage on repeated prompt span beside DFlash2 peer with bit-exact solo text" {
    var pack: Pack = undefined;
    if (!try pack.make()) return error.SkipZigTest;
    defer pack.drop();
    qwen4.fallback_guard.setFallbackDebugModeForTest(.strict);
    defer qwen4.fallback_guard.setFallbackDebugModeForTest(null);
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();

    // Build a prompt that contains `Tail[0..20] ++ [live_tok, 7, 135, 263, 391, 519, 647]` for all
    // 8 live tokens (`7 + 128*i` in `hint_pack_write.zig`), ending with `Tail[0..20]`. Regardless of
    // which live token prefill emits, Round 0 has a 21-token (`>= STRONG_SUFFIX=16`) prompt copy match.
    var copy_prompt: [8 * 27 + 20]u32 = undefined;
    var tail: [20]u32 = undefined;
    for (&tail, 0..) |*t, i| t.* = @intCast(200 + i);
    var pos: usize = 0;
    for (0..8) |li| {
        @memcpy(copy_prompt[pos..][0..20], &tail);
        pos += 20;
        copy_prompt[pos] = @intCast(7 + 128 * li);
        pos += 1;
        const cont = [_]u32{ 7, 135, 263, 391, 519, 647 };
        @memcpy(copy_prompt[pos..][0..6], &cont);
        pos += 6;
    }
    @memcpy(copy_prompt[pos..][0..20], &tail);

    const prev_copy_w = qwen4.group_drafts.PluginGroupDepths.setGroupMaxCopyWOverrideForTest(-1);
    defer _ = qwen4.group_drafts.PluginGroupDepths.setGroupMaxCopyWOverrideForTest(prev_copy_w);

    var s = try Server.open(&pack, 4, "4");
    defer s.close();
    const copy_ask: Ask = .{ .custom_prompt = &copy_prompt };
    const peer_ask: Ask = .{ .prompt = 1 };
    const want_copy = try s.alone(copy_ask);
    const want_peer = try s.alone(peer_ask);
    const compiled = probe.dev.runtimeCompileCount();
    const late = qwen4.fc_dispatch.lateFcSpecializations();

    // Test both default cap (`target_w = 4`, keeping #376 4-row GDN rounds active) and uncapped (`0` -> <= 8 rows).
    // Place `peer_ask` at index 0 so `together` holds it at token 1 while `copy_ask` prefills and enters
    // Round 0 at token 0 (`kv_pos == copy_prompt.len`), guaranteeing the 21-token prompt copy match fires.
    for ([_]i32{ -1, 0 }) |mode| {
        _ = qwen4.group_drafts.PluginGroupDepths.setGroupMaxCopyWOverrideForTest(mode);
        var asks = [_]Ask{ peer_ask, copy_ask };
        var got: [2]Answer = @splat(.{});
        var ids: [2]u64 = undefined;
        try s.together(&asks, &got, &ids);
        try expectText("DFlash2 peer beside copy-draft", 0, want_peer.text(), .length, &got[0]);
        try expectText("copy-draft request", 1, want_copy.text(), .length, &got[1]);
        try testing.expect(s.copyRounds(ids[1]) > 0);
        try testing.expect(s.draftRounds(ids[0]) > 0);
        try testing.expect(s.draftRounds(ids[1]) > 0);
    }
    try testing.expectEqual(compiled, probe.dev.runtimeCompileCount());
    try testing.expectEqual(late, qwen4.fc_dispatch.lateFcSpecializations());
}
