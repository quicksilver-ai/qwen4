// SPDX-License-Identifier: Apache-2.0
//! Single-wait greedy DFlash2 rounds with `ple_mode="cached"` (`PleDiskTable`, qwen4#207 item 2).
//!
//! Proves on live Metal GPU (`rt_jit == 0`, `prewarm_late_fc == 0`, strict fallback mode) across
//! HINT4L (`ple_cache_mb: 1` and `ple_cache_mb: 0`) and HINT8 (`ple_cache_mb: 1`):
//!   - `lastDf21SyncRoundsForTest > 0` in cached-PLE mode (single host wait per DFlash2 round);
//!   - bit-exact parity of tokens, length, and finish reason against resident plain decode,
//!     cached-PLE plain decode, and cached-PLE explicit 2-wait fallback across dense (`len=20`)
//!     and multi-chunk sparse-QSA (`len=2100`, `prefill_chunk=512`) prompts;
//!   - exact `max_tokens` (`1..16`) truncation and EOS stops at the 64-vs-70 end-token boundary
//!     (63 request EOS + model EOS stays on 1-sync; 70 request EOS falls back cleanly to 2-sync).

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
const TEXT = 64;

fn isLive(token: usize) bool {
    return token % (VOCAB / LIVE) == 7;
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn fillHead(bytes: []u8) void {
    const levels = [4]i8{ -96, -32, 32, 96 };
    for (bytes) |*x| x.* = @bitCast(levels[x.* & 3]);
    const row = 2048;
    for (0..VOCAB / 2) |t| {
        if (!isLive(t)) continue;
        for (bytes[t * row ..][0..row], bytes[(t + VOCAB / 2) * row ..][0..row]) |x, *y| y.* = @bitCast(-@as(i8, @bitCast(x)));
    }
}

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
        if (has(e.name, "ple_embedding") and std.mem.eql(u8, e.dtype, "U8") and e.shape.len == 2 and e.shape[1] == 76) {
            const rows: usize = @intCast(e.shape[0]);
            for (0..rows) |ri| {
                const sc: f32 = 0.01 + r.float(f32) * 0.05;
                std.mem.writeInt(u32, bytes[ri * 76 + 72 ..][0..4], @bitCast(sc), .little);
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
    next_id: u64 = 1,

    var ctx: u8 = 0;
    const host: vt.Host = .{ .ctx = @ptrCast(&ctx), .log = noopLog, .wake = noopWake };
    fn noopLog(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
    fn noopWake(_: *anyopaque) callconv(.c) void {}

    fn open(model_dir: []const u8, options: []const u8, context: u32) !Server {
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
            std.debug.print("[df2 cached ple] open refused: {s}\n", .{v.whySlice()});
            return error.OpenRefused;
        };
        errdefer eng.close.?(eh);
        try std.testing.expect(info.caps.drafts);
        return .{ .eng = eng, .eh = eh };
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
};

fn runCachedPlePack(kind: layout.ExpertKind, cache_mb: u32) !void {
    return runCachedPlePackWithTrunk(.hint8, kind, cache_mb);
}

fn runCachedPlePackWithTrunk(trunk_kind: layout.TrunkKind, kind: layout.ExpertKind, cache_mb: u32) !void {
    var probe = try qs.Context.init(alloc);
    defer probe.deinit();
    if (probe.dev.vt.kind != .metal or !probe.dev.info.supportsNax()) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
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

    var spec: layout.Model = .{
        .vocab = VOCAB,
        .layers = 3,
        .attention_every = 3,
        .experts = 256,
        .kind = kind,
        .trunk_kind = trunk_kind,
        .quant_section = if (trunk_kind == .hint6v2_s16d16)
            layout.HINT6_E4_P4_SECTION ++ "," ++ layout.HINT4V2_PLE_SECTION
        else if (trunk_kind == .hint5v2_s16d16)
            layout.HINT5_E3_P4_SECTION ++ "," ++ layout.HINT4V2_PLE_SECTION
        else if (trunk_kind == .hint4v2_s16d16)
            layout.HINT4_E2_P4_SECTION ++ "," ++ layout.HINT4V2_PLE_SECTION
        else switch (kind) {
            .hint8 => layout.HINT8_SECTION,
            .hint4l => layout.HINT4L_SECTION,
            .hint2v2_s4d8 => layout.HINT4_E2_P4_SECTION ++ "," ++ layout.HINT4V2_PLE_SECTION,
            .hint3v2_s16d16 => layout.HINT5_E3_P4_SECTION ++ "," ++ layout.HINT4V2_PLE_SECTION,
            .hint4v2_s16d16 => layout.HINT4V2_S16D16_SECTION ++ "," ++ layout.HINT4V2_PLE_SECTION,
            .hint5v2_s16d16 => layout.HINT5V2_S16D16_SECTION ++ "," ++ layout.HINT4V2_PLE_SECTION,
            .hint6v2_s16d16 => layout.HINT6V2_S16D16_SECTION ++ "," ++ layout.HINT4V2_PLE_SECTION,
        },
        .norms = .folded,
        .ple_rows = 1,
        .ple_format = if (kind == .hint2v2_s4d8 or kind == .hint3v2_s16d16 or kind == .hint4v2_s16d16 or kind == .hint5v2_s16d16 or kind == .hint6v2_s16d16) .hint4v2_s16d16 else .bf16,
    };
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
    try writePack(io, model_tmp.dir, a, try layout.model(a, spec), 0xDF2_C001);
    try writePack(io, drafter_tmp.dir, a, try layout.drafter(a, .{ .vocab = VOCAB, .layers = 1, .target_layers = &.{ 0, 1 }, .conv = true }), 0xDF2_C002);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", a);
    const drafter_dir = try drafter_tmp.dir.realPathFileAlloc(io, ".", a);

    if (!v2_served or trunk_kind != .hint8) {
        var refusal: qwen4.metal_weights.Refusal = .{};
        if (qwen4.metal_executor.MetalExecutor.planOpenWithOptions(
            a,
            model_dir,
            cfg,
            .hint8,
            .cached,
            cache_mb,
            2560,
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

    var prng = std.Random.DefaultPrng.init(0xDF2_C003);
    var prompt: [2100]u32 = undefined;
    for (&prompt) |*t| t.* = prng.random().uintLessThan(u32, VOCAB);

    const res_opts = try std.fmt.allocPrint(
        a,
        "{{\"route\":\"hint8\",\"prefill_chunk\":512,\"ple_mode\":\"resident\",\"draft_model\":\"{s}\"}}",
        .{drafter_dir},
    );
    var ref_dense: Answer = undefined;
    var ref_sparse: Answer = undefined;
    {
        var s_res = try Server.open(model_dir, res_opts, 2560);
        defer s_res.close();
        ref_dense = try s_res.ask(prompt[0..20], TEXT, &.{}, false);
        try std.testing.expectEqual(entry.Reason.length, ref_dense.reason);
        ref_sparse = try s_res.ask(prompt[0..2100], TEXT, &.{}, false);
        try std.testing.expectEqual(entry.Reason.length, ref_sparse.reason);
    }

    const cached_opts = try std.fmt.allocPrint(
        a,
        "{{\"route\":\"hint8\",\"prefill_chunk\":512,\"ple_mode\":\"cached\",\"ple_cache_mb\":{d},\"draft_model\":\"{s}\"}}",
        .{ cache_mb, drafter_dir },
    );
    var s = try Server.open(model_dir, cached_opts, 2560);
    defer s.close();

    qwen4.fallback_guard.setFallbackDebugModeForTest(.strict);
    defer qwen4.fallback_guard.setFallbackDebugModeForTest(null);

    const rt_before = probe.dev.runtimeCompileCount();
    const late_before = qwen4.fc_dispatch.lateFcSpecializations();

    var total_accepted: u64 = 0;
    const cases = [_]struct { len: usize, ref: *const Answer }{
        .{ .len = 20, .ref = &ref_dense },
        .{ .len = 2100, .ref = &ref_sparse },
    };
    for (cases) |c| {
        const plain = try s.ask(prompt[0..c.len], TEXT, &.{}, false);
        try std.testing.expectEqual(entry.Reason.length, plain.reason);
        try std.testing.expectEqualSlices(u32, c.ref.text(), plain.text());

        entry.setDisableDf21SyncForTest(s.eh, false);
        const one_wait = try s.ask(prompt[0..c.len], TEXT, &.{}, true);
        try std.testing.expectEqual(entry.Reason.length, one_wait.reason);
        try std.testing.expectEqualSlices(u32, c.ref.text(), one_wait.text());
        try std.testing.expect(one_wait.single_wait > 0);
        total_accepted += one_wait.accepted;

        entry.setDisableDf21SyncForTest(s.eh, true);
        const two_wait = try s.ask(prompt[0..c.len], TEXT, &.{}, true);
        try std.testing.expectEqual(entry.Reason.length, two_wait.reason);
        try std.testing.expectEqualSlices(u32, c.ref.text(), two_wait.text());
        try std.testing.expectEqual(@as(u64, 0), two_wait.single_wait);
    }
    entry.setDisableDf21SyncForTest(s.eh, false);
    try std.testing.expect(total_accepted > 10);

    // Exact `max_tokens` truncation across 1..16 tokens in cached-PLE 1-sync mode.
    for (1..17) |n| {
        const got = try s.ask(prompt[0..20], @intCast(n), &.{}, true);
        try std.testing.expectEqual(entry.Reason.length, got.reason);
        try std.testing.expectEqualSlices(u32, ref_dense.toks[0..n], got.text());
    }

    // EOS stops: 63 request EOS (+ model EOS = 64) runs 1-sync; 70 request EOS falls back to 2-sync.
    var list: [70]u32 = undefined;
    var checked_eos: usize = 0;
    for (ref_dense.text(), 0..) |t, at| {
        if (at < 4 or std.mem.indexOfScalar(u32, ref_dense.toks[0..at], t) != null) continue;
        for ([_]usize{ 63, 70 }) |n| {
            for (list[0..n], 0..) |*own, i| own.* = @intCast(i * 8);
            list[n - 1] = t;
            const got = try s.ask(prompt[0..20], TEXT, list[0..n], true);
            try std.testing.expectEqual(entry.Reason.stop, got.reason);
            try std.testing.expectEqualSlices(u32, ref_dense.toks[0..at], got.text());
            if (n == 63) {
                try std.testing.expect(got.single_wait > 0);
            } else {
                try std.testing.expectEqual(@as(u64, 0), got.single_wait);
            }
        }
        checked_eos += 1;
        if (checked_eos >= 2) break;
    }
    try std.testing.expect(checked_eos >= 1);

    try std.testing.expectEqual(rt_before, probe.dev.runtimeCompileCount());
    try std.testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
}

test "DFlash2 1-sync with cached PLE (ple_cache_mb=1): bit-exact parity, HINT4L" {
    try runCachedPlePack(.hint4l, 1);
}

test "DFlash2 1-sync with cached PLE (ple_cache_mb=0): bit-exact parity, HINT4L" {
    try runCachedPlePack(.hint4l, 0);
}

test "DFlash2 1-sync with cached PLE (ple_cache_mb=1): bit-exact parity, HINT8" {
    try runCachedPlePack(.hint8, 1);
}

test "DFlash2 1-sync with cached PLE (ple_cache_mb=1): bit-exact parity, HINT4v2 (cached HINT4v2 table)" {
    try runCachedPlePack(.hint4v2_s16d16, 1);
}

test "DFlash2 1-sync with cached PLE (ple_cache_mb=0): bit-exact parity, HINT4v2 (cached HINT4v2 table)" {
    try runCachedPlePack(.hint4v2_s16d16, 0);
}

test "DFlash2 1-sync with cached PLE (ple_cache_mb=1): bit-exact parity, HINT5v2 (cached HINT4v2 table)" {
    try runCachedPlePack(.hint5v2_s16d16, 1);
}

test "DFlash2 1-sync with cached PLE (ple_cache_mb=1): bit-exact parity, HINT6v2 (cached HINT4v2 table)" {
    try runCachedPlePack(.hint6v2_s16d16, 1);
}

test "DFlash2 1-sync with cached PLE (ple_cache_mb=1): bit-exact parity, HINT6-E4-P4 (cached HINT4v2 table)" {
    try runCachedPlePackWithTrunk(.hint6v2_s16d16, .hint4v2_s16d16, 1);
}

test "DFlash2 1-sync with cached PLE (ple_cache_mb=1): bit-exact parity, HINT5-E3-P4 (cached HINT4v2 table)" {
    try runCachedPlePackWithTrunk(.hint5v2_s16d16, .hint3v2_s16d16, 1);
}

test "DFlash2 1-sync with cached PLE (ple_cache_mb=1): bit-exact parity, HINT4-E2-P4 (cached HINT4v2 table)" {
    try runCachedPlePackWithTrunk(.hint4v2_s16d16, .hint2v2_s4d8, 1);
}
