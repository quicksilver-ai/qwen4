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
    tokens: [MAX_TOKENS]u32 = @splat(0),
    len: usize = 0,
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
    pack: Pack,
    next_id: u64 = 1,

    /// Runs one request to its end.
    fn ask(self: *Model, prompt: []const u32, cache: qwen4.vtable.CacheHint) !Answer {
        const answer = try self.run(prompt, cache, .{});
        try testing.expectEqual(abi.Reason.length, answer.reason);
        try testing.expectEqual(@as(usize, MAX_TOKENS), answer.len);
        return answer;
    }

    const RunOptions = struct { no_drafts: bool = false, cancel: Answer.Cancel = .no };

    fn run(self: *Model, prompt: []const u32, cache: qwen4.vtable.CacheHint, options: RunOptions) !Answer {
        const io = std.Io.Threaded.global_single_threaded.io();
        var answer: Answer = .{ .cancel_on = self, .cancel_at = options.cancel };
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
    hint8_dflash2,
    hint4l_dflash2,

    fn hasDFlash2(self: Pack) bool {
        return self == .hint8_dflash2 or self == .hint4l_dflash2;
    }

    /// Writes the pack to `dir` and returns its config.
    fn write(self: Pack, a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) ![]const u8 {
        if (self == .oq4e or self == .oq4e_ple_cached) return oq4e_synth_pack.write(a, io, dir);
        const path = try dir.realPathFileAlloc(io, ".", a);
        if (self.hasDFlash2()) {
            try synth_pack.writeDFlash2Pack(a, io, try std.fs.path.join(a, &.{ path, "drafter" }), VOCAB, 0xDF20_0000);
        }
        return synth_pack.writeMtpPack(a, io, path, .{
            .vocab = VOCAB,
            .layers = 4,
            .structured_lm_head = false,
            .seed_base = 0x8000_0000,
            .experts = if (self == .hint4l or self == .hint4l_dflash2) .hint4l else .hint8,
        });
    }

    fn options(self: Pack) []const u8 {
        return switch (self) {
            .oq4e => "{\"route\":\"oq4e\"}",
            .oq4e_ple_cached => "{\"route\":\"oq4e\",\"ple_mode\":\"cached\"}",
            .hint8, .hint4l => "{\"route\":\"hint8\",\"draft_model\":\"\"}",
            .hint8_dflash2, .hint4l_dflash2 => "{\"route\":\"hint8\",\"draft_model\":\"drafter\"}",
        };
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
    const has_df2 = std.mem.indexOf(u8, info.startupSlice(), "drafter=dflash2 (") != null;
    try testing.expectEqual(pack.hasDFlash2(), has_df2);
    var model: Model = .{ .engine = engine, .handle = handle, .pack = pack };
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

/// The whole copy, as `captureTurn` makes it, but it waits for the GPU.
fn captureNow(ctx: *qs.Context, turn: *TurnState, handle: u64, sl: *const exec.SlotGpuState, ds: *const drafter_dflash2.DFlash2SlotState) !void {
    try turn.begin(sl, ds);
    var cb = try ctx.beginCommandBuffer(false);
    errdefer cb.release();
    var enc = try cb.beginComputeConcurrent();
    errdefer enc.end();
    try turn.encodeGdn(ctx.dev, &ctx.pipelines, &enc, sl);
    if (turn.df2 != null) try turn.encodeRings(ctx.dev, &ctx.pipelines, &enc, ds);
    enc.end();
    _ = try cb.commitAndWait();
    turn.handle = handle;
}

test "#80: the copy holds every buffer and length of a slot" {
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
    try captureNow(&ctx, &turn, 9, sl, ds);
    try testing.expectEqual(@as(u64, 9), turn.handle);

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
    ds.ctx_len = 15;
    try captureNow(&ctx, &turn, 10, sl, ds);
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

    fn open(a: std.mem.Allocator, model_dir: []const u8, config: []const u8, options: []const u8, slots: u32) !Slots {
        var dummy: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy), .log = noopLog, .wake = noopWake };
        const request: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(model_dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(config),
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
    const io = std.Io.Threaded.global_single_threaded.io();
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
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const config = try pack.write(a, io, tmp.dir);
        const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);

        const H = 601;
        const talk = try Conversation.init(a, H, 1);
        const hint: qwen4.vtable.CacheHint = .{ .history_len = H };
        const other = try Conversation.init(a, H, 1);
        for (other.turn1, 0..) |*t, i| t.* = @intCast((i * 13 + 5) % VOCAB);
        @memcpy(other.turn2[0..H], other.turn1[0..H]);

        var on = try Slots.open(a, model_dir, config, pack.options(), 2);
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
            try testing.expectEqual(Slots.Turn{ .slot = first.slot, .cached = H }, second);
            // The logits, not only the tokens, are the same.
            try testing.expectEqualSlices(u8, want, try on.prefill(a, second, talk.turn2));
            on.end(guest, true);
            on.end(second, true);

            // A turn that failed is not kept, even if the caller asks for it.
            const failed = try on.begin(talk.turn2, hint);
            try testing.expectEqual(@as(u32, H), failed.cached);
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
            try testing.expectEqual(Slots.Turn{ .slot = y.slot, .cached = H }, y2);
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

            // A kept slot is reset when its turn ends, so that the next first token does not wait for it.
            const last = try on.begin(talk.turn1, hint);
            _ = try on.prefill(a, last, talk.turn1);
            const last_state = &qwen4.vtable.executorForTest(on.handle).slot_states[@intCast(last.slot)];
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

        const off_options = if (pack == .oq4e) "{\"route\":\"oq4e\",\"prompt_reuse\":false}" else "{\"route\":\"hint8\",\"draft_model\":\"\",\"prompt_reuse\":false}";
        var off = try Slots.open(a, model_dir, config, off_options, 2);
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

/// The bytes of the DFlash2 rings, then head, length and first position.
fn ringBytes(a: std.mem.Allocator, k: []const qs.Tensor, v: []const qs.Tensor, cursor: [3]u32) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for ([_][]const qs.Tensor{ k, v }) |rings| {
        for (rings) |t| try out.appendSlice(a, t.hostSlice(u8).?);
    }
    try out.appendSlice(a, std.mem.asBytes(&cursor));
    return out.items;
}

test "#80: the DFlash2 rings are the same, copied after the first token or at once, resumed or cold" {
    // A wrong ring gives bad drafts, not wrong tokens, so the other tests cannot see it.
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
    const config = try Pack.write(.hint8_dflash2, a, io, tmp.dir);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    // One step for the whole history, as with a real pack.
    var on = try Slots.open(a, model_dir, config, "{\"route\":\"hint8\",\"draft_model\":\"drafter\",\"prefill_chunk\":4096}", 1);
    defer on.vt.close.?(on.handle);
    const ex = qwen4.vtable.executorForTest(on.handle);
    const ds = &ex.dflash2_slots[0];

    const H = 2500;
    const cold: qwen4.vtable.CacheHint = .{ .cold = true, .history_len = H };
    const short = try Conversation.init(a, H, 3);
    const long = try Conversation.init(a, H, exec.TURN_TAIL_MAX + 1);
    // Every row of the rings is in use.
    try testing.expect(ds.ring_cap <= H);

    var copies: [2][]const u8 = undefined;
    for ([_][]const u32{ short.turn1, long.turn2 }, &copies, 0..) |prompt, *copy, i| {
        const turn = try on.begin(prompt, cold);
        _ = try on.prefill(a, turn, prompt);
        try testing.expectEqual(i == 0, ex.turn_rings_due != null);
        on.end(turn, true);
        const state = &ex.turn.?.state;
        const c = state.df2.?;
        copy.* = try ringBytes(a, state.df2_k, state.df2_v, .{ c.head, c.ctx_len, c.base_pos });
        try testing.expectEqual(@as(u32, H), c.base_pos + c.ctx_len);
    }
    try testing.expectEqualSlices(u8, copies[1], copies[0]);

    // The rings of the slot in the first drafting round of turn 2.
    var live: [2][]const u8 = undefined;
    for ([_]qwen4.vtable.CacheHint{ .{ .history_len = H }, cold }, &live, 0..) |hint, *rings, i| {
        const turn = try on.begin(short.turn2, hint);
        try testing.expectEqual(@as(u32, if (i == 0) H else 0), turn.cached);
        _ = try on.prefill(a, turn, short.turn2);
        var drafts: [7]u32 = undefined;
        var checked: [8]u32 = undefined;
        var n: u32 = 0;
        try testing.expect(qwen4.vtable.runGreedySpeculativeRound(on.handle, @intCast(turn.slot), 5, 4, &drafts, &checked, &n).isOk());
        try testing.expect(n > 0 and ds.pending_append_rows == 0);
        try testing.expectEqual(@as(u32, @intCast(short.turn2.len)), ds.absLen());
        rings.* = try ringBytes(a, ds.k_rings, ds.v_rings, .{ ds.head, ds.ctx_len, ds.base_pos });
        on.end(turn, false);
    }
    try testing.expectEqualSlices(u8, live[1], live[0]);
}

test "#80: a cancelled turn and a trim leave nothing to reuse, and the next turn is right" {
    try withModel(struct {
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
            for ([_]u32{ 0, H }) |cached| {
                const next = try model.ask(talk.turn2, hint);
                try testing.expectEqual(cached, next.cached);
                try testing.expectEqualSlices(u32, &cold.tokens, &next.tokens);
            }
            try testing.expectEqual(freed, trim(model.handle, 0));
        }
    }.run);
}

test "#80: a turn that ends with plain steps pending on the GPU is kept, and they change nothing in it" {
    // Plain decode submits a step before the one before it has ended (#246).
    const io = std.Io.Threaded.global_single_threaded.io();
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
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const config = try pack.write(a, io, tmp.dir);
        const model_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        var on = try Slots.open(a, model_dir, config, pack.options(), 1);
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
                // The slot changes under a pending step, so nothing is copied from or to it.
                const kept = ex.turn.?.state.handle;
                try testing.expectError(error.PlainPipeInFlight, ex.captureTurn(0, kept + 1, 3));
                try testing.expectError(error.PlainPipeInFlight, ex.restoreTurn(0, kept));

                on.end(first, true);
                try testing.expectEqual(@as(usize, 0), ex.pending_plain_len);
                try testing.expect(!state.dirty and !state.plain_pipe_discarded and state.kv_pos == 0);

                const next = try on.begin(talk.turn2, if (same_chat) .{ .history_len = H } else cold);
                try testing.expectEqual(@as(u32, if (same_chat) H else 0), next.cached);
                try testing.expectEqualSlices(u8, want, try on.prefill(a, next, talk.turn2));
                on.end(next, false);
            }
        }
    }
}

test "#80: a plain answer that the host stops is kept, although its next step is already on the GPU" {
    try withModel(struct {
        fn run(a: std.mem.Allocator, model: *Model) !void {
            const H = 603;
            const talk = try Conversation.init(a, H, 1);
            const cold = try model.ask(talk.turn2, .{ .cold = true, .history_len = H });
            const stopped = try model.run(talk.turn1, .{ .cold = true, .history_len = H }, .{ .no_drafts = true, .cancel = .stop_in_decode });
            try testing.expectEqual(abi.Reason.stop, stopped.reason);
            const discarded = abi.lastPlainDiscardedStepsForTest(model.handle);
            const warm = try model.run(talk.turn2, .{ .history_len = H }, .{ .no_drafts = true });
            try testing.expectEqual(@as(u32, H), warm.cached);
            try testing.expectEqualSlices(u32, &cold.tokens, &warm.tokens);
            // Without a discarded step this would test nothing. With PLE rows from disk no step runs ahead.
            try testing.expectEqual(model.pack != .oq4e_ple_cached, discarded > 0);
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
