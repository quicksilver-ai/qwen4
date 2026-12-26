// SPDX-License-Identifier: Apache-2.0
//! Prompt reuse between chat turns (#80): the engine keeps the state of the last conversation, and a
//! next prompt that starts with the same tokens skips them.
//!
//! A turn that reuses must give the same tokens as the same prompt with `cold = true`, which never
//! reuses, if both compute the prompt in the same chunks. With other chunks the GPU uses other kernels
//! and rounds differently, and then two cold runs can differ too. Turn 2 never contains the answer of turn 1 unchanged, because a chat template drops the
//! thinking. So `history_len` marks the part of the prompt that the next turn repeats.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const oq4e_synth_pack = @import("oq4e_synth_pack.zig");
const synth_pack = @import("synth_pack.zig");

const testing = std.testing;
const abi = qwen4.engine_entry;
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
    tokens: [MAX_TOKENS]u32 = @splat(0),
    len: usize = 0,
    /// Cancels the request after the prefill, when the copy is made.
    cancel_on: ?*Model = null,

    fn onEvent(ctx: *anyopaque, id: u64, ev: *const abi.Event) callconv(.c) abi.Action {
        const self: *Answer = @ptrCast(@alignCast(ctx));
        if (self.cancel_on) |model| if (ev.kind == .prefilled) {
            model.engine.cancel.?(model.handle, id);
            return .stop;
        };
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (ev.kind) {
            .prefilled => self.cached = ev.cached,
            .tokens => for (ev.tokensSlice()) |t| {
                if (self.len < self.tokens.len) {
                    self.tokens[self.len] = t;
                    self.len += 1;
                }
            },
            .finished => {
                self.done = true;
                self.reason = ev.reason;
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
    next_id: u64 = 1,

    /// Runs one request to its end.
    fn ask(self: *Model, prompt: []const u32, cache: qwen4.vtable.CacheHint) !Answer {
        const answer = try self.run(prompt, cache, .{});
        try testing.expectEqual(abi.Reason.length, answer.reason);
        try testing.expectEqual(@as(usize, MAX_TOKENS), answer.len);
        return answer;
    }

    const RunOptions = struct { no_drafts: bool = false, cancel: bool = false };

    fn run(self: *Model, prompt: []const u32, cache: qwen4.vtable.CacheHint, options: RunOptions) !Answer {
        const io = std.Io.Threaded.global_single_threaded.io();
        var answer: Answer = .{ .cancel_on = if (options.cancel) self else null };
        const id = self.next_id;
        self.next_id += 1;
        const verdict = self.engine.submit.?(self.handle, id, &.{
            .prompt = qwen4.vtable.Span(u32).of(prompt),
            .max_tokens = MAX_TOKENS,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            .cache = cache,
            .no_drafts = options.no_drafts,
        }, .{ .ctx = @ptrCast(&answer), .event = Answer.onEvent });
        try testing.expect(verdict.isOk());
        answer.mu.lockUncancelable(io);
        while (!answer.done) answer.cond.waitUncancelable(io, &answer.mu);
        answer.mu.unlock(io);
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
    hint8,
    hint4l,

    /// Writes the pack to `dir` and returns its config.
    fn write(self: Pack, a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) ![]const u8 {
        if (self == .oq4e) return oq4e_synth_pack.write(a, io, dir);
        const path = try dir.realPathFileAlloc(io, ".", a);
        return synth_pack.writeMtpPack(a, io, path, .{
            .vocab = VOCAB,
            .layers = 4,
            .structured_lm_head = false,
            .seed_base = 0x8000_0000,
            .experts = if (self == .hint4l) .hint4l else .hint8,
        });
    }

    fn options(self: Pack) []const u8 {
        return if (self == .oq4e) "{\"route\":\"oq4e\"}" else "{\"route\":\"hint8\"}";
    }
};

/// Runs `run` on every pack.
fn withModel(run: *const fn (std.mem.Allocator, *Model) anyerror!void) !void {
    var failed: ?anyerror = null;
    for (std.enums.values(Pack)) |pack| {
        withPack(pack, run) catch |err| {
            if (err == error.SkipZigTest) return err;
            std.debug.print("FAILED on pack {s}: {s}\n", .{ @tagName(pack), @errorName(err) });
            failed = err;
        };
    }
    if (failed) |err| return err;
}

fn withPack(pack: Pack, run: *const fn (std.mem.Allocator, *Model) anyerror!void) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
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
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const config = try pack.write(a, io, tmp.dir);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);

    var dummy: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy), .log = noopLog, .wake = noopWake };
    const request: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(model_dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(config),
        .context = CONTEXT,
        .max_concurrent = 1,
        .memory_budget = 16 * 1024 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of(pack.options()),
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
    var model: Model = .{ .engine = engine, .handle = handle };
    try run(a, &model);
}

/// 600 to 603: every remainder of the 4-token attention blocks. Attention turns sparse above 2051
/// tokens: with 2030 and 2050 that happens in the new part, with 2051 at the seam, then before it.
const HISTORIES = [_]u32{ 33, 600, 601, 602, 603, 2030, 2050, 2051, 2052, 2500 };

test "#80: the answers of the test pack show a wrong history" {
    // Without this, equal answers in the other tests would prove nothing.
    try withModel(struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            const cold: qwen4.vtable.CacheHint = .{ .cold = true, .keep = false };
            var hidden: usize = 0;
            for (HISTORIES) |history| {
                // With more new tokens the effect of a wrong state can fade: with 40 it often does, with 3
                // sometimes. So the cases with one new token are the proof.
                for ([_]u32{1}) |new| {
                    const talk = try Conversation.init(a, history, new);
                    const right = try model.ask(talk.turn2, cold);
                    // State kept after the opener of turn 1 instead of at `history`.
                    const late = try model.ask(try std.mem.concat(a, u32, &.{ talk.turn1, talk.turn2[history..] }), cold);
                    // State of another conversation.
                    const other = try a.dupe(u32, talk.turn2);
                    for (other[0..history]) |*t| t.* ^= 1;
                    const mixed = try model.ask(other, cold);
                    const late_hidden = std.mem.eql(u32, &right.tokens, &late.tokens);
                    const mixed_hidden = std.mem.eql(u32, &right.tokens, &mixed.tokens);
                    if (late_hidden or mixed_hidden) {
                        std.debug.print("HIDDEN history {d} new {d}: late {} mixed {} tokens {any}\n", .{ history, new, late_hidden, mixed_hidden, right.tokens });
                        hidden += 1;
                    }
                }
            }
            try testing.expectEqual(@as(usize, 0), hidden);
        }
    }.run);
}

test "#80: turn 2 skips the history of turn 1 and answers as if it were cold" {
    try withModel(struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            var wrong: usize = 0;
            var chunk_effect: usize = 0;
            for (HISTORIES) |history| {
                for ([_]u32{ 1, 3, 40 }) |new| {
                    const talk = try Conversation.init(a, history, new);
                    _ = try model.ask(talk.turn1, .{ .cold = true, .keep = true, .history_len = history });
                    const warm = try model.ask(talk.turn2, .{ .history_len = history });
                    // A cold run that also stops at `history` to make its copy.
                    const split = try model.ask(talk.turn2, .{ .cold = true, .keep = true, .history_len = history });
                    const cold = try model.ask(talk.turn2, .{ .cold = true, .keep = false });
                    try testing.expectEqual(@as(u32, 0), split.cached);
                    try testing.expectEqual(@as(u32, 0), cold.cached);
                    const same = std.mem.eql(u32, &split.tokens, &warm.tokens);
                    if (!same or warm.cached != history) {
                        std.debug.print("WRONG history {d} new {d}: cached {d}, same tokens {}\n", .{ history, new, warm.cached, same });
                        wrong += 1;
                    }
                    if (!std.mem.eql(u32, &split.tokens, &cold.tokens)) {
                        std.debug.print("CHUNK history {d} new {d}: two cold runs differ by the chunk boundary\n", .{ history, new });
                        chunk_effect += 1;
                    }
                }
            }
            std.debug.print("CHUNK total {d} of {d}\n", .{ chunk_effect, HISTORIES.len * 3 });
            try testing.expectEqual(@as(usize, 0), wrong);
        }
    }.run);
}

test "#80: a third turn reuses what the second one added" {
    try withModel(struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            // 512 is the prefill chunk, so the cold run has the same chunks as the three turns.
            const talk = try Conversation.init(a, 512, 200);
            const turn3 = try std.mem.concat(a, u32, &.{ talk.turn2[0..690], &.{ 7, 8, 9 } });
            _ = try model.ask(talk.turn1, .{ .cold = true, .history_len = 512 });
            const second = try model.ask(talk.turn2, .{ .history_len = 690 });
            try testing.expectEqual(@as(u32, 512), second.cached);
            const warm = try model.ask(turn3, .{ .history_len = 690 });
            const cold = try model.ask(turn3, .{ .cold = true, .history_len = 690 });
            try testing.expectEqualSlices(u32, &cold.tokens, &warm.tokens);
            try testing.expectEqual(@as(u32, 690), warm.cached);
        }
    }.run);
}

test "#80: a cancelled turn and a trim leave nothing to reuse, and the next turn is right" {
    try withModel(struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            const H = 601;
            const talk = try Conversation.init(a, H, 1);
            const hint: qwen4.vtable.CacheHint = .{ .history_len = H };
            const cold = try model.ask(talk.turn2, .{ .cold = true, .history_len = H });
            const trim = model.engine.trim.?;

            // Cancelled after its copy, and after it took a kept one.
            for ([_]bool{ false, true }) |after_hit| {
                if (after_hit) _ = try model.ask(talk.turn1, .{ .cold = true, .history_len = H });
                const cancelled = try model.run(talk.turn2, if (after_hit) hint else .{ .cold = true, .history_len = H }, .{ .cancel = true });
                try testing.expectEqual(abi.Reason.cancelled, cancelled.reason);
                const next = try model.ask(talk.turn2, hint);
                try testing.expectEqual(@as(u32, 0), next.cached);
                try testing.expectEqualSlices(u32, &cold.tokens, &next.tokens);
            }

            // The last turn is kept. `trim` frees it once, and a later turn makes a new copy.
            const freed = trim(model.handle, 0);
            try testing.expect(freed > H * @sizeOf(u32));
            try testing.expectEqual(@as(u64, 0), trim(model.handle, 0));
            for ([_]u32{ 0, H }) |cached| {
                const next = try model.ask(talk.turn2, hint);
                try testing.expectEqual(cached, next.cached);
                try testing.expectEqualSlices(u32, &cold.tokens, &next.tokens);
            }
            try testing.expectEqual(freed, trim(model.handle, 0));
        }
    }.run);
}

test "#80: turns with and without drafting can follow each other" {
    try withModel(struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            for ([_]u32{ 33, 601 }) |history| {
                const talk = try Conversation.init(a, history, 1);
                const cold = try model.ask(talk.turn2, .{ .cold = true, .history_len = history });
                for ([_]bool{ false, true }) |first_plain| {
                    for ([_]bool{ false, true }) |second_plain| {
                        errdefer std.debug.print("history {d}, plain {} then {}\n", .{ history, first_plain, second_plain });
                        _ = try model.run(talk.turn1, .{ .cold = true, .history_len = history }, .{ .no_drafts = first_plain });
                        const warm = try model.run(talk.turn2, .{ .history_len = history }, .{ .no_drafts = second_plain });
                        try testing.expectEqual(history, warm.cached);
                        try testing.expectEqualSlices(u32, &cold.tokens, &warm.tokens);
                    }
                }
            }
        }
    }.run);
}

test "#80: nothing is reused when the prompt or the hint does not allow it" {
    try withModel(struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            const H = 601;
            const talk = try Conversation.init(a, H, 40);
            const edited = try a.dupe(u32, talk.turn2);
            edited[5] ^= 1;
            const edited_last = try a.dupe(u32, talk.turn2);
            edited_last[H - 1] ^= 1;
            const keep: qwen4.vtable.CacheHint = .{ .cold = true, .keep = true, .history_len = H };
            const cases = [_]struct { name: []const u8, first: qwen4.vtable.CacheHint, prompt: []const u32, second: qwen4.vtable.CacheHint }{
                .{ .name = "an early message changed", .first = keep, .prompt = edited, .second = .{ .history_len = H } },
                .{ .name = "the last kept token changed", .first = keep, .prompt = edited_last, .second = .{ .history_len = H } },
                .{ .name = "the prompt is only the history", .first = keep, .prompt = talk.turn2[0..H], .second = .{} },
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
