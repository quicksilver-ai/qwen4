// SPDX-License-Identifier: Apache-2.0
//! HINT8 and HINT4L packs with a DFlash2 drafter, opened and served by the engine. The answers with drafts must be the
//! answers without: tokens, length and reason, also when the answer ends inside a draft.
//!
//! The packs are small and random (`hint_pack_layout.zig`). Only eight tokens can come out, so that random drafts hit.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const layout = @import("hint_pack_layout.zig");

const vt = qwen4.vtable;
const entry = qwen4.engine_entry;
const Span = vt.Span(u32);
const alloc = std.testing.allocator;

const VOCAB = 1024;
const LIVE = 8;
/// The tokens that can come out: 7, 135, 263, ...
fn isLive(token: usize) bool {
    return token % (VOCAB / LIVE) == 7;
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

/// The check step picks its best token from a short list that a 2-bit copy of the head makes. With these rows the copy
/// is exact. They come in pairs of opposite sign, so that one live logit is always above zero; all others are almost zero.
fn fillHead(bytes: []u8) void {
    const levels = [4]i8{ -96, -32, 32, 96 };
    for (bytes) |*x| x.* = @bitCast(levels[x.* & 3]);
    const row = 2048;
    for (0..VOCAB / 2) |t| {
        if (!isLive(t)) continue;
        for (bytes[t * row ..][0..row], bytes[(t + VOCAB / 2) * row ..][0..row]) |x, *y| y.* = @bitCast(-@as(i8, @bitCast(x)));
    }
}

/// Packed-trunk HINTv2 equivalent of `fillHead`: each 256-block repeats plane 0 across all `bits`
/// planes so every entry is two-level (`0` or `(1<<bits)-1`, exact under Q2), and live rows come in
/// bitwise-inverted opposite-sign pairs `(t, t + VOCAB/2)` with identical `mscales`.
fn fillHeadHintV2Weight(bytes: []u8, row_bytes: usize) void {
    const blocks_per_row: usize = 2048 / 256;
    const block_bytes: usize = row_bytes / blocks_per_row;
    const planes: usize = block_bytes / 32;
    for (0..VOCAB) |t| {
        const row = bytes[t * row_bytes ..][0..row_bytes];
        for (0..blocks_per_row) |b| {
            const blk = row[b * block_bytes ..][0..block_bytes];
            for (1..planes) |p| {
                @memcpy(blk[p * 32 ..][0..32], blk[0..32]);
            }
        }
    }
    for (0..VOCAB / 2) |t| {
        if (!isLive(t)) continue;
        for (bytes[t * row_bytes ..][0..row_bytes], bytes[(t + VOCAB / 2) * row_bytes ..][0..row_bytes]) |x, *y| y.* = ~x;
    }
}

fn fillHeadHintV2Mscales(bytes: []u8, row_bytes: usize) void {
    for (0..VOCAB / 2) |t| {
        if (!isLive(t)) continue;
        @memcpy(bytes[(t + VOCAB / 2) * row_bytes ..][0..row_bytes], bytes[t * row_bytes ..][0..row_bytes]);
    }
}

/// Fills one tensor. The sizes keep the outputs of every layer near 1.
fn fill(e: layout.Entry, bytes: []u8, r: std.Random) void {
    const has = struct {
        fn f(name: []const u8, part: []const u8) bool {
            return std.mem.indexOf(u8, name, part) != null;
        }
    }.f;
    if (std.mem.eql(u8, e.dtype, "F32")) {
        const v: []align(1) f32 = std.mem.bytesAsSlice(f32, bytes);
        if (has(e.name, "A_log")) {
            for (v) |*x| x.* = -2.0 + (r.float(f32) - 0.5) * 2.0;
        } else if (has(e.name, "lm_head")) {
            for (v, 0..) |*x, i| x.* = if (isLive(i % VOCAB)) 0.008 else 1e-6;
        } else {
            const scale: f32 = if (has(e.name, "input_mix_weight_down")) 0.0005 else if (has(e.name, "input_mix_weight_up")) 0.002 else if (has(e.name, "experts") and e.shape[1] > e.shape[2]) 0.0015 else 0.0006;
            for (v) |*x| x.* = scale;
        }
        return;
    }
    if (!std.mem.eql(u8, e.dtype, "BF16")) {
        r.bytes(bytes);
        if (has(e.name, "lm_head")) {
            if (std.mem.eql(u8, e.dtype, "I8")) {
                fillHead(bytes);
            } else if (std.mem.endsWith(u8, e.name, ".weight") and e.shape.len == 2) {
                fillHeadHintV2Weight(bytes, @intCast(e.shape[1]));
            } else if (std.mem.endsWith(u8, e.name, ".mscales") and e.shape.len == 2) {
                fillHeadHintV2Mscales(bytes, @intCast(e.shape[1]));
            }
        }
        return;
    }
    const center: f32 = if (has(e.name, "norm")) 1.0 else 0.0;
    const amp: f32 = if (has(e.name, "norm")) 0.2 //
        else if (has(e.name, "embed_tokens") or has(e.name, "dt_bias")) 0.25 //
        else if (has(e.name, "block_inject_weight")) 0.02 //
        else if (has(e.name, "conv1d")) 0.15 //
        else if (has(e.name, "ple_embedding")) 0.3 //
        else if (has(e.name, "mlp.gate.weight") or has(e.name, "codebook")) 0.15 //
        else if (has(e.name, "base_kernel")) 0.1 //
        else if (has(e.name, "hidden_projection")) 0.08 //
        else 0.04;
    const v: []align(1) u16 = std.mem.bytesAsSlice(u16, bytes);
    for (v) |*x| x.* = qs.f32ToBf16(center + (r.float(f32) - 0.5) * 2.0 * amp);
}

fn writePack(io: std.Io, dir: std.Io.Dir, a: std.mem.Allocator, pack: layout.Pack, seed: u64) !void {
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = pack.config_json });
    var prng = std.Random.DefaultPrng.init(seed);
    var f = try dir.createFile(io, "model.safetensors", .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, try layout.header(a, pack.entries));
    var largest: u64 = 0;
    for (pack.entries) |e| largest = @max(largest, layout.byteLen(e));
    const buf = try alloc.alloc(u8, @intCast(largest));
    defer alloc.free(buf);
    for (pack.entries) |e| {
        const bytes = buf[0..@intCast(layout.byteLen(e))];
        fill(e, bytes, prng.random());
        try f.writeStreamingAll(io, bytes);
    }
}

const Answer = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = false,
    reason: entry.Reason = .failed,
    drafted: u64 = 0,
    accepted: u64 = 0,
    /// Rounds that checked, committed and drafted in one wait. The others wait twice.
    single_wait: u64 = 0,
    toks: [128]u32 = @splat(0),
    len: usize = 0,

    fn onEvent(ctx: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
        const self: *Answer = @ptrCast(@alignCast(ctx));
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (ev.kind) {
            .tokens => for (ev.tokensSlice()) |t| {
                if (self.len < self.toks.len) self.toks[self.len] = t;
                self.len += 1;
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
};

const Server = struct {
    eng: entry.Engine,
    eh: *anyopaque,
    name: []const u8,
    next_id: u64 = 1,
    wrong: usize = 0,

    var ctx: u8 = 0;
    const host: vt.Host = .{ .ctx = @ptrCast(&ctx), .log = noopLog, .wake = noopWake };
    fn noopLog(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
    fn noopWake(_: *anyopaque) callconv(.c) void {}

    fn open(name: []const u8, model_dir: []const u8, options: []const u8, context: u32) !Server {
        const eng = entry.loadEngineV2();
        var info: entry.Info = .{};
        var v: entry.Verdict = .{};
        const eh = eng.open.?(&.{
            .model_dir = vt.Str.of(model_dir),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = context,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt.Str.of(options),
            .host = &host,
        }, &info, &v) orelse {
            std.debug.print("[df2 engine] {s}, context {d}: open refused: {s}\n", .{ name, context, v.whySlice() });
            return error.OpenRefused;
        };
        errdefer eng.close.?(eh);
        try std.testing.expect(info.caps.drafts);
        return .{ .eng = eng, .eh = eh, .name = name };
    }

    fn close(self: *Server) void {
        self.eng.close.?(self.eh);
    }

    fn ask(self: *Server, prompt: []const u32, max_tokens: u32, eos: []const u32, drafts: bool) !Answer {
        const io = std.Io.Threaded.global_single_threaded.io();
        var a: Answer = .{};
        const v = self.eng.submit.?(self.eh, self.next_id, &.{
            .prompt = Span.of(prompt),
            .max_tokens = max_tokens,
            .no_drafts = !drafts,
            .eos = Span.of(eos),
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(&a), .event = Answer.onEvent });
        try std.testing.expect(v.isOk());
        self.next_id += 1;
        a.mu.lockUncancelable(io);
        while (!a.done) a.cond.waitUncancelable(io, &a.mu);
        a.mu.unlock(io);
        if (a.drafted > 0) a.single_wait = entry.lastDf21SyncRoundsForTest(self.eh);
        return a;
    }

    /// `got` must be `tokens`, ended for `reason`.
    fn check(self: *Server, what: []const u8, n: usize, got: *const Answer, tokens: []const u32, reason: entry.Reason) void {
        if (got.reason == reason and got.len == tokens.len and std.mem.eql(u32, got.text(), tokens)) return;
        self.wrong += 1;
        std.debug.print("[df2 engine] {s}, {s} {d}: WRONG from token {?d} on: {d} tokens, ended with {s}, expected {d} tokens and {s}\n", .{
            self.name, what, n, std.mem.indexOfDiff(u32, got.text(), tokens), got.len, @tagName(got.reason), tokens.len, @tagName(reason),
        });
    }
};

const TEXT = 96;

/// Prompts of 1 to 66 tokens, and of 514 to 526, which leave a piece of 1 to 13 after a prompt step of 512. In strict
/// mode a request fails at the first step that enters a slow path. No step may build a pipeline. Run it on a new
/// server, before other requests can build one.
fn shortPrompts(s: *Server, dev: qs.Device, prompt: []const u32) !void {
    qwen4.fallback_guard.setFallbackDebugModeForTest(.strict);
    defer qwen4.fallback_guard.setFallbackDebugModeForTest(null);
    for (1..80) |i| {
        const len = if (i <= 66) i else i + 447;
        const compiled = dev.runtimeCompileCount();
        const late = qwen4.fc_dispatch.lateFcSpecializations();
        const plain = try s.ask(prompt[0..len], 12, &.{}, false);
        s.check("strict, plain, prompt of", len, &plain, plain.text(), .length);
        const got = try s.ask(prompt[0..len], 12, &.{}, true);
        s.check("strict, with drafts, prompt of", len, &got, plain.text(), .length);
        const built = dev.runtimeCompileCount() - compiled + qwen4.fc_dispatch.lateFcSpecializations() - late;
        if (built == 0) continue;
        s.wrong += 1;
        std.debug.print("[df2 engine] {s}, prompt of {d}: {d} pipelines built while serving\n", .{ s.name, len, built });
    }
}

fn runPack(kind: layout.ExpertKind) !void {
    return runPackWithTrunk(.hint8, kind);
}

fn runPackWithTrunk(trunk_kind: layout.TrunkKind, kind: layout.ExpertKind) !void {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    const name = if (trunk_kind == .hint8) @tagName(kind) else if (trunk_kind == .hint4v2_s16d16) "HINT4-E2-P4" else if (trunk_kind == .hint5v2_s16d16) "HINT5-E3-P4" else "HINT6-E4-P4";
    // Trees as large as allowed: the selector otherwise stops early, because no draft of a random model looks good.
    const min_w = "MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W";
    _ = setenv(min_w, "8", 1);
    defer _ = unsetenv(min_w);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var model_tmp = std.testing.tmpDir(.{});
    defer model_tmp.cleanup();
    var drafter_tmp = std.testing.tmpDir(.{});
    defer drafter_tmp.cleanup();

    // Two linear layers, one of them with a PLE, and one with full attention.
    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = kind,
        .trunk_kind = trunk_kind,
        .quant_section = if (trunk_kind == .hint6v2_s16d16)
            layout.HINT6_E4_P4_SECTION
        else if (trunk_kind == .hint5v2_s16d16)
            layout.HINT5_E3_P4_SECTION
        else if (trunk_kind == .hint4v2_s16d16)
            layout.HINT4_E2_P4_SECTION
        else switch (kind) {
            .hint8 => layout.HINT8_SECTION,
            .hint4l => layout.HINT4L_SECTION,
            .hint2v2_s4d8 => layout.HINT4_E2_P4_SECTION,
            .hint3v2_s16d16 => layout.HINT5_E3_P4_SECTION,
            .hint4v2_s16d16 => layout.HINT4V2_S16D16_SECTION,
            .hint5v2_s16d16 => layout.HINT5V2_S16D16_SECTION,
            .hint6v2_s16d16 => layout.HINT6V2_S16D16_SECTION,
        },
        .norms = .folded,
        .ple_rows = 1,
    };
    const is_v2_kind = kind == .hint2v2_s4d8 or kind == .hint3v2_s16d16 or kind == .hint4v2_s16d16 or kind == .hint5v2_s16d16 or kind == .hint6v2_s16d16;
    const v2_served = switch (kind) {
        .hint2v2_s4d8 => qwen4.model_weights.servesHintV2Experts(.hint2v2_s4d8),
        .hint3v2_s16d16 => qwen4.model_weights.servesHintV2Experts(.hint3v2_s16d16),
        .hint4v2_s16d16 => qwen4.model_weights.servesHintV2Experts(.hint4v2_s16d16),
        .hint5v2_s16d16 => qwen4.model_weights.servesHintV2Experts(.hint5v2_s16d16),
        .hint6v2_s16d16 => qwen4.model_weights.servesHintV2Experts(.hint6v2_s16d16),
        else => true,
    };
    const cfg = try qwen4.config.parseConfigJson(a, (try layout.model(a, spec)).config_json);
    const hash = try qwen4.ple_hash.NgramHash.init(cfg.vocab_size, cfg.ple.ngram_size, cfg.ple.heads_per_ngram, cfg.ple.ngram_vocab_size_base, cfg.ple.divisible_by, cfg.ple.seed, 0, cfg.ngram_eos);
    spec.ple_rows = hash.total_rows;
    try writePack(io, model_tmp.dir, a, try layout.model(a, spec), 0xDF2_0001);
    try writePack(io, drafter_tmp.dir, a, try layout.drafter(a, .{ .vocab = VOCAB, .layers = 1, .target_layers = &.{ 0, 1 }, .conv = true }), 0xDF2_0002);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    const drafter_dir = try drafter_tmp.dir.realPathFileAlloc(io, ".", a);

    if (!v2_served or trunk_kind != .hint8) {
        var refusal: qwen4.metal_weights.Refusal = .{};
        if (qwen4.metal_executor.MetalExecutor.planOpenWithOptions(
            a,
            model_dir,
            cfg,
            .hint8,
            .resident,
            null,
            4096,
            512,
            qwen4.route.DEFAULT_PREFILL_ROUTER,
            false,
            1,
            0,
            0,
            &hash,
            null,
            true,
            drafter_dir,
            &refusal,
        )) |_| {
            try std.testing.expect(v2_served);
        } else |err| {
            try std.testing.expectEqual(error.UnsupportedLinearLayout, err);
            if (!v2_served) {
                try std.testing.expect(std.mem.indexOf(u8, refusal.slice(), "no kernels for experts") != null);
            } else {
                try std.testing.expect(std.mem.indexOf(u8, refusal.slice(), "no trunk kernels") != null);
            }
            return;
        }
    }

    var prng = std.Random.DefaultPrng.init(0xDF2_0003);
    var prompt: [8400]u32 = undefined;
    for (&prompt) |*t| t.* = prng.random().uintLessThan(u32, VOCAB);

    if (only_count) {
        var s = try Server.open(name, model_dir, try std.fmt.allocPrint(a, "{{\"route\":\"hint8\",\"prefill_chunk\":512,\"draft_model\":\"{s}\"}}", .{drafter_dir}), 4096);
        defer s.close();
        return printCounts(&s, &prompt);
    }

    var wrong: usize = 0;
    {
        var s = try Server.open(name, model_dir,try std.fmt.allocPrint(a, "{{\"route\":\"hint8\",\"prefill_chunk\":512,\"draft_model\":\"{s}\"}}", .{drafter_dir}), 4096);
        defer s.close();
        try shortPrompts(&s, probe.dev, &prompt);
        var drafted: u64 = 0;
        var accepted: u64 = 0;
        // Answers that run over 800, 1024 and 2052 tokens.
        for ([_]usize{ 20, 760, 980, 1990 }) |len| {
            const plain = try s.ask(prompt[0..len], TEXT, &.{}, false);
            try std.testing.expectEqual(entry.Reason.length, plain.reason);
            for ([_]bool{ false, true }) |two_waits| {
                entry.setDisableDf21SyncForTest(s.eh, two_waits);
                const got = try s.ask(prompt[0..len], TEXT, &.{}, true);
                s.check(if (two_waits) "answer of two-wait rounds after a prompt of" else "answer after a prompt of", len, &got, plain.text(), .length);
                try std.testing.expectEqual(two_waits, got.single_wait == 0);
                drafted += got.drafted;
                accepted += got.accepted;
            }
        }
        entry.setDisableDf21SyncForTest(s.eh, false);
        // Many drafts must hit, or no answer ends inside a draft below.
        std.debug.print("[df2 engine] {s}: {d} of {d} drafts accepted\n", .{ name, accepted, drafted });
        try std.testing.expect(accepted > 20);

        const text = try s.ask(prompt[0..760], TEXT, &.{}, false);
        for (1..41) |n| {
            const got = try s.ask(prompt[0..760], @intCast(n), &.{}, true);
            s.check("max_tokens", n, &got, text.toks[0..n], .length);
        }

        // Every live token that is in the text as the last of the request's end tokens. The others never come out.
        // The model's own comes on top: 63 fill the GPU's list of 64, and with 70 the host has to find the end.
        var list: [70]u32 = undefined;
        var places: usize = 0;
        var single_wait = [2]u64{ 0, 0 };
        for (text.text(), 0..) |t, at| {
            if (std.mem.indexOfScalar(u32, text.toks[0..at], t) != null) continue;
            for ([_]usize{ 63, 70 }, &single_wait) |n, *single| {
                for (list[0..n], 0..) |*own, i| own.* = @intCast(i * 8);
                list[n - 1] = t;
                const plain = try s.ask(prompt[0..760], TEXT, list[0..n], false);
                s.check("end token, plain, at", at, &plain, text.toks[0..at], .stop);
                const got = try s.ask(prompt[0..760], TEXT, list[0..n], true);
                s.check(if (n == 63) "last of 63 end tokens, with drafts, at" else "last of 70 end tokens, with drafts, at", at, &got, text.toks[0..at], .stop);
                single.* += got.single_wait;
            }
            places += 1;
        }
        std.debug.print("[df2 engine] {s}: 40 token limits and {d} end tokens tried; single-wait rounds with 63 end tokens {d}, with 70 {d}\n", .{ name, places, single_wait[0], single_wait[1] });
        try std.testing.expect(places > 1);
        try std.testing.expect(single_wait[0] > 0);
        try std.testing.expectEqual(@as(u64, 0), single_wait[1]);
        wrong += s.wrong;
    }

    // A prompt longer than the drafter's window of 2048, in small prompt steps, with a context that just holds it.
    for ([_]u32{ 256, 512 }) |chunk| {
        const len = 2100;
        var s = try Server.open(name, model_dir, try std.fmt.allocPrint(a, "{{\"route\":\"hint8\",\"prefill_chunk\":{d},\"draft_model\":\"{s}\"}}", .{ chunk, drafter_dir }), len + TEXT);
        defer s.close();
        const plain = try s.ask(prompt[0..len], TEXT, &.{}, false);
        const got = try s.ask(prompt[0..len], TEXT, &.{}, true);
        std.debug.print("[df2 engine] {s}, prompt steps of {d}: plain {d} tokens ({s}), with drafts {d} ({s}), {d} of {d} drafts accepted\n", .{ name, chunk, plain.len, @tagName(plain.reason), got.len, @tagName(got.reason), got.accepted, got.drafted });
        s.check("prompt of 2100 in steps of", chunk, &plain, plain.text(), .length);
        s.check("prompt of 2100, with drafts, in steps of", chunk, &got, plain.text(), .length);
        wrong += s.wrong;
    }

    // For HINT4v2 (s16d16), verify large prompt chunks 4096 (inline Coop), 8192 (transient
    // `encodeHint4v2Unpack` + DirectB256/Stage2Det5B256), and 18432 (recipe chunk sized by planOpen)
    // all run in strict mode with zero runtime JIT, zero late FC specializations, plain == drafts,
    // and identical answers across chunk sizes. Because the engine runs the last prompt token as its
    // own step, `len = 5122` puts `5121` rows in the first step (crossing Stage 1 5120/5121 while
    // keeping Stage 2 inline) and `len = 7170` puts `7169` rows in the first step (crossing Stage 2
    // 7168/7169).
    if (is_v2_kind) {
        qwen4.fallback_guard.setFallbackDebugModeForTest(.strict);
        defer qwen4.fallback_guard.setFallbackDebugModeForTest(null);

        var ref_4k: ?Answer = null;
        var ref_5122: ?Answer = null;
        var ref_7170: ?Answer = null;
        var ref_8k: ?Answer = null;
        for ([_]struct { chunk: u32, ctx: u32, len: usize }{
            .{ .chunk = 4096, .ctx = 4200, .len = 4096 },
            .{ .chunk = 8192, .ctx = 8300, .len = 4096 },
            .{ .chunk = 8192, .ctx = 8300, .len = 5122 },
            .{ .chunk = 18432, .ctx = 18600, .len = 5122 },
            .{ .chunk = 8192, .ctx = 8300, .len = 7170 },
            .{ .chunk = 18432, .ctx = 18600, .len = 7170 },
            .{ .chunk = 8192, .ctx = 8300, .len = 8192 },
            .{ .chunk = 18432, .ctx = 18600, .len = 8192 },
        }) |tc| {
            var s = try Server.open(name, model_dir, try std.fmt.allocPrint(a, "{{\"route\":\"hint8\",\"prefill_chunk\":{d},\"draft_model\":\"{s}\"}}", .{ tc.chunk, drafter_dir }), tc.ctx);
            defer s.close();
            const compiled = probe.dev.runtimeCompileCount();
            const late = qwen4.fc_dispatch.lateFcSpecializations();
            const plain = try s.ask(prompt[0..tc.len], 16, &.{}, false);
            s.check("large-chunk strict plain", tc.chunk, &plain, plain.text(), .length);
            const got = try s.ask(prompt[0..tc.len], 16, &.{}, true);
            s.check("large-chunk strict with drafts", tc.chunk, &got, plain.text(), .length);
            if (tc.len == 4096) {
                if (ref_4k) |ref| {
                    s.check("chunk-8192 vs chunk-4096 (4096 prompt)", tc.chunk, &plain, ref.text(), .length);
                } else {
                    ref_4k = plain;
                }
            } else if (tc.len == 5122) {
                if (ref_5122) |ref| {
                    s.check("chunk-18432 vs chunk-8192 (5122 prompt, first step 5121)", tc.chunk, &plain, ref.text(), .length);
                } else {
                    ref_5122 = plain;
                }
            } else if (tc.len == 7170) {
                if (ref_7170) |ref| {
                    s.check("chunk-18432 vs chunk-8192 (7170 prompt, first step 7169)", tc.chunk, &plain, ref.text(), .length);
                } else {
                    ref_7170 = plain;
                }
            } else {
                if (ref_8k) |ref| {
                    s.check("chunk-18432 vs chunk-8192 (8192 prompt)", tc.chunk, &plain, ref.text(), .length);
                } else {
                    ref_8k = plain;
                }
            }
            const built = probe.dev.runtimeCompileCount() - compiled + qwen4.fc_dispatch.lateFcSpecializations() - late;
            if (built != 0) {
                s.wrong += 1;
                std.debug.print("[df2 engine] {s}, chunk-{d} len-{d}: {d} pipelines built while serving\n", .{ name, tc.chunk, tc.len, built });
            }
            wrong += s.wrong;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

var only_count = false;

/// The GPU commands of a plain token with sparse attention, for each call of a part. The real models have 30 GDN and 10
/// attention layers, 40 MoE, 81 hyper connections and one PLE. No times.
fn printCounts(s: *Server, prompt: []const u32) !void {
    const flow = qwen4.routes.forward_dataflow;
    var counts: flow.DispatchCounts = .{};
    flow.dispatch_counts = &counts;
    defer flow.dispatch_counts = null;
    const got = try s.ask(prompt[0..2100], 41, &.{}, false);
    try std.testing.expectEqual(entry.Reason.length, got.reason);
    const tokens = counts.calls.get(.lm_head);
    try std.testing.expect(tokens >= 40);
    var all: f64 = 0;
    for (std.enums.values(flow.DispatchCounts.Part)) |part| {
        const calls = counts.calls.get(part);
        const one = @as(f64, @floatFromInt(counts.commands.get(part))) / @as(f64, @floatFromInt(@max(calls, 1)));
        const real: f64 = switch (part) {
            .embed, .ple, .lm_head => 1,
            .hyper_connection => 80, // the last mixer counts with lm_head
            .gdn => 30,
            .attention => 10,
            .moe => 40,
        };
        all += one * real;
        std.debug.print("[commands] {s}, {s}: {d:.2} for each call ({d} calls in {d} tokens), {d:.1} in a token of the real model\n", .{ s.name, @tagName(part), one, calls, tokens, one * real });
    }
    std.debug.print("[commands] {s}: {d:.1} in a token of the real model\n", .{ s.name, all });
}

test "count the GPU commands of a plain token: HINT8-E4-P4, HINT4-E2-P4 and oQ4e" {
    only_count = true;
    defer only_count = false;
    try runPack(.hint4v2_s16d16);
    try runPackWithTrunk(.hint4v2_s16d16, .hint2v2_s4d8);

    const oq4e = @import("oq4e_synth_pack.zig");
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    alloc.free(try oq4e.write(alloc, io, tmp.dir));
    const dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir);
    var prng = std.Random.DefaultPrng.init(0xDF2_0003);
    var prompt: [2100]u32 = undefined;
    for (&prompt) |*t| t.* = prng.random().uintLessThan(u32, oq4e.VOCAB);
    var s = try Server.open("oQ4e", dir, "{\"route\":\"oq4e\",\"prefill_chunk\":512}", 4096);
    defer s.close();
    try printCounts(&s, &prompt);
}

test "DFlash2 through the engine: answers with drafts are the answers without, HINT8" {
    try runPack(.hint8);
}

test "DFlash2 through the engine: answers with drafts are the answers without, HINT4L" {
    try runPack(.hint4l);
}

test "DFlash2 through the engine: answers with drafts are the answers without, HINT4v2 s16d16" {
    try runPack(.hint4v2_s16d16);
}

test "DFlash2 through the engine: answers with drafts are the answers without, HINT5v2 s16d16" {
    try runPack(.hint5v2_s16d16);
}

test "DFlash2 through the engine: answers with drafts are the answers without, HINT6v2 s16d16" {
    try runPack(.hint6v2_s16d16);
}

test "DFlash2 through the engine: answers with drafts are the answers without, HINT6-E4-P4" {
    try runPackWithTrunk(.hint6v2_s16d16, .hint4v2_s16d16);
}

test "DFlash2 through the engine: answers with drafts are the answers without, HINT5-E3-P4" {
    try runPackWithTrunk(.hint5v2_s16d16, .hint3v2_s16d16);
}

test "DFlash2 through the engine: answers with drafts are the answers without, HINT4-E2-P4" {
    try runPackWithTrunk(.hint4v2_s16d16, .hint2v2_s4d8);
}
