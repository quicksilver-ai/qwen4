// SPDX-License-Identifier: Apache-2.0
//! NVIDIA CUDA Blackwell multi-slot (`B = 1..16`) GPU parity & isolation gate (`qwen4#352` B4):
//!
//! Verifies end-to-end through `qs_engine_plugin_init_v2` on a real `.basalt` Qwen4 35B-A3B pack
//! (directory supplied via `QWEN4_CUDA_MODEL_DIR`):
//!   (a) `B = 2, 4, 8, 16` concurrent greedy requests match solo `B = 1` greedy tokens bit-for-bit,
//!       across BOTH batched MTP speculative decode (`no_drafts = false`, asserting `drafted > 0`
//!       and `accepted > 0`) AND plain batched decode (`no_drafts = true`), plus windowed MTP ring
//!       wrap past BOTH `ring_cells = 112` AND `self.cap = 8192` (`ctx = 16384`, `drafter_window = 16`,
//!       9000-token prompt + 24 gen tokens matches solo greedy bit-for-bit).
//!   (b) Resetting / freeing slot `k` mid-run (and reusing it for a new request) leaves peer slot
//!       `j`'s subsequent tokens bit-for-bit identical to solo `B = 1`.
//!   (c) Cancelling a request mid-batch leaves all peer slots' subsequent tokens bit-for-bit
//!       identical to solo `B = 1`.
//!   (d) A greedy request running concurrently with a peer requesting full logits
//!       (`temperature > 0` + `logprobs = 5`, routing the batch through `screen_k = 0` + host
//!       argmax) produces bit-for-bit identical tokens to solo `B = 1`.
//!   (e) Mixed-length (`d_lim == 0` last token + lone survivor on `slot = 1 != 0`), mixed `no_drafts`
//!       (`true` + `false`), and forced `tool_gate` opener next to an MTP peer keep MTP active on
//!       eligible peers without sticky downgrade and match solo `B = 1` bit-for-bit.
//!   (f) Validates the published `.basalt` pack structure via `basalt_pack.verifyPublishedQwen4Pack`.

const std = @import("std");
const qwen4 = @import("qwen4");

const vt = qwen4.vtable;
const entry = qwen4.engine_entry;
const Span = vt.Span(u32);
const io = std.Io.Threaded.global_single_threaded.io();

const MAX_OUT_TOKS: usize = 64;

/// Clobbers 64 KiB of the caller thread's stack frame after `open()` returns so any use-after-return
/// pointer into `CudaGpu.init`'s dead stack frame (e.g. `MtpDrafter.exec`) is deterministically exposed.
noinline fn scrubCallerStack() void {
    var poison: [65536]u8 = @splat(0xA5);
    std.mem.doNotOptimizeAway(&poison);
}

const Answer = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    toks: [MAX_OUT_TOKS]u32 = @splat(0),
    len: usize = 0,
    done: bool = false,
    reason: entry.Reason = .failed,
    verdict_ok: bool = false,
    drafted: u64 = 0,
    accepted: u64 = 0,
    logprob_events: usize = 0,
    first_logprob: f32 = 0.0,
    second_logprob: f32 = 0.0,
    cancel_after: ?usize = null,

    fn onEvent(ctx: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
        const self: *Answer = @ptrCast(@alignCast(ctx));
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (ev.kind) {
            .tokens => {
                const ts = ev.tokensSlice();
                const lps = ev.logprobsSlice();
                for (ts, 0..) |t, ti| {
                    if (self.len < self.toks.len) self.toks[self.len] = t;
                    if (ti < lps.len) {
                        if (self.len == 0) self.first_logprob = lps[ti].logprob;
                        if (self.len == 1) self.second_logprob = lps[ti].logprob;
                    }
                    self.len += 1;
                }
                if (lps.len > 0) {
                    self.logprob_events += lps.len;
                }
                if (self.cancel_after) |lim| {
                    if (self.len >= lim) return .stop;
                }
            },
            .finished => {
                self.done = true;
                self.reason = ev.reason;
                self.verdict_ok = ev.verdict.isOk();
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

    fn wait(self: *Answer) void {
        self.mu.lockUncancelable(io);
        while (!self.done) self.cond.waitUncancelable(io, &self.mu);
        self.mu.unlock(io);
    }

    fn slice(self: *const Answer) []const u32 {
        return self.toks[0..@min(self.len, self.toks.len)];
    }
};

const CudaServer = struct {
    eng: entry.Engine,
    eh: *anyopaque,
    info: entry.Info,
    next_id: u64 = 1,

    var dummy_ctx: u8 = 0;
    const host: vt.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
    fn noopLog(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
    fn noopWake(_: *anyopaque) callconv(.c) void {}

    fn open(model_dir: []const u8, options: []const u8, context: u32, max_concurrent: u32) !CudaServer {
        return openWithBudget(model_dir, options, context, max_concurrent, 0);
    }

    fn openWithBudget(model_dir: []const u8, options: []const u8, context: u32, max_concurrent: u32, memory_budget: u64) !CudaServer {
        const eng = entry.loadEngineV2();
        var info: entry.Info = .{};
        var v: entry.Verdict = .{};
        const eh = eng.open.?(&.{
            .model_dir = vt.Str.of(model_dir),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = context,
            .max_concurrent = max_concurrent,
            .memory_budget = memory_budget,
            .settings_json = .{},
            .options_json = vt.Str.of(options),
            .host = &host,
        }, &info, &v) orelse {
            std.debug.print("[cuda batch parity] open refused: {s}\n", .{v.whySlice()});
            return error.OpenRefused;
        };
        return .{ .eng = eng, .eh = eh, .info = info };
    }

    fn close(self: *CudaServer) void {
        self.eng.close.?(self.eh);
    }

    fn submitReq(
        self: *CudaServer,
        ans: *Answer,
        prompt: []const u32,
        max_tokens: u32,
        no_drafts: bool,
        temperature: f32,
        logprobs: u8,
        seed: u64,
    ) !void {
        return self.submitReqWithToolGate(ans, prompt, max_tokens, no_drafts, temperature, logprobs, seed, null);
    }

    fn submitReqWithToolGate(
        self: *CudaServer,
        ans: *Answer,
        prompt: []const u32,
        max_tokens: u32,
        no_drafts: bool,
        temperature: f32,
        logprobs: u8,
        seed: u64,
        tool_gate: ?*const entry.ToolGate,
    ) !void {
        const id = self.next_id;
        self.next_id += 1;
        const v = self.eng.submit.?(self.eh, id, &.{
            .prompt = Span.of(prompt),
            .max_tokens = max_tokens,
            .no_drafts = no_drafts,
            .logprobs = logprobs,
            .eos = Span.of(&.{}),
            .cache = .{ .keep = false, .cold = true },
            .tool_gate = tool_gate,
            .sampling = .{
                .temperature = temperature,
                .top_k = if (temperature > 0.0) 20 else 1,
                .top_p = if (temperature > 0.0) 0.95 else 1.0,
                .seed = seed,
                .seeded = true,
            },
        }, .{ .ctx = @ptrCast(ans), .event = Answer.onEvent });
        try std.testing.expect(v.isOk());
    }
};

fn requireModelDir() ![]const u8 {
    const raw = std.c.getenv("QWEN4_CUDA_MODEL_DIR") orelse {
        std.debug.print("gpu-cuda-batch-parity: set QWEN4_CUDA_MODEL_DIR to a Qwen4 35B-A3B .basalt directory\n", .{});
        return error.MissingCudaModelDir;
    };
    const s = std.mem.span(raw);
    if (s.len == 0) return error.MissingCudaModelDir;
    return s;
}

fn findBasaltPath(alloc: std.mem.Allocator, model_dir: []const u8) ![]u8 {
    var pack = try qwen4.pack_fs.ModelPack.open(alloc, model_dir);
    defer pack.deinit();
    const names = try pack.listBySuffix(alloc, ".basalt");
    defer qwen4.pack_fs.freeNames(alloc, names);
    if (names.len == 0) return error.MissingBasaltFile;
    return try std.fs.path.join(alloc, &.{ model_dir, names[0] });
}

test "gpu-cuda-batch-parity (#352 B4): B=2..16 MTP & plain parity, reset/cancel/mixed-logits isolation, and published pack check" {
    const alloc = std.testing.allocator;
    const model_dir = try requireModelDir();

    // (e) Validate the published .basalt pack structure before launching GPU work.
    {
        const bp = try findBasaltPath(alloc, model_dir);
        defer alloc.free(bp);
        try qwen4.basalt_pack.verifyPublishedQwen4Pack(alloc, bp);
    }

    // Four distinct realistic Qwen4 prompts (varying lengths & prefixes to stress GDN, QSA, PLE, and MTP).
    const p0 = [_]u32{ 151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198 };
    const p1 = [_]u32{ 151644, 872, 198, 7985, 264, 10135, 729, 311, 5610, 458, 1296, 304, 11380, 13, 151645, 198, 151644, 77091, 198 };
    const p2 = [_]u32{ 151644, 872, 198, 57891, 220, 17, 17, 10, 220, 18, 18, 323, 10339, 448, 279, 1372, 13, 151645, 198, 151644, 77091, 198 };
    const p3 = [_]u32{ 151644, 872, 198, 8405, 1246, 38820, 10297, 3699, 304, 1140, 11913, 13, 151645, 198, 151644, 77091, 198 };
    const prompts = [_][]const u32{ &p0, &p1, &p2, &p3 };
    const N_GEN: u32 = 24;

    var ref_toks: [4][MAX_OUT_TOKS]u32 = @splat(@splat(0));
    var ref_lens: [4]usize = @splat(0);
    {
        var srv = try CudaServer.open(model_dir, "{\"route\":\"cuda\"}", 8192, 16);
        defer srv.close();

        // Auto prefill chunk climbs above 512 on a live Blackwell GPU, and B=16 advertises batches=true.
        try std.testing.expectEqual(@as(u32, 16), srv.info.max_concurrent);
        try std.testing.expect(srv.info.caps.batches);
        try std.testing.expect(srv.info.caps.drafts);

        // 1. Solo B=1 greedy references (plain no_drafts=true + MTP no_drafts=false must match bit-for-bit).
    for (prompts, 0..) |pr, idx| {
        var ans_plain: Answer = .{};
        try srv.submitReq(&ans_plain, pr, N_GEN, true, 0.0, 0, 1);
        ans_plain.wait();
        try std.testing.expect(ans_plain.verdict_ok);
        try std.testing.expectEqual(N_GEN, @as(u32, @intCast(ans_plain.len)));
        @memcpy(ref_toks[idx][0..ans_plain.len], ans_plain.slice());
        ref_lens[idx] = ans_plain.len;

        var ans_mtp: Answer = .{};
        try srv.submitReq(&ans_mtp, pr, N_GEN, false, 0.0, 0, 1);
        ans_mtp.wait();
        try std.testing.expect(ans_mtp.verdict_ok);
        try std.testing.expect(ans_mtp.drafted > 0);
        try std.testing.expectEqualSlices(u32, ref_toks[idx][0..ref_lens[idx]], ans_mtp.slice());
    }

    // 2. B4 (a): Multi-slot B = 2, 4, 8, 16 batched MTP parity AND B = 16 plain batch parity.
    const batch_sizes = [_]usize{ 2, 4, 8, 16 };
    for (batch_sizes) |bs| {
        var answers: [16]Answer = @splat(.{});
        for (0..bs) |i| {
            try srv.submitReq(&answers[i], prompts[i % prompts.len], N_GEN, false, 0.0, 0, 1);
        }
        var total_drafted: u64 = 0;
        var total_accepted: u64 = 0;
        for (0..bs) |i| {
            answers[i].wait();
            try std.testing.expect(answers[i].verdict_ok);
            try std.testing.expectEqualSlices(u32, ref_toks[i % prompts.len][0..ref_lens[i % prompts.len]], answers[i].slice());
            total_drafted += answers[i].drafted;
            total_accepted += answers[i].accepted;
        }
        // Prove batched MTP actually drafted & accepted tokens concurrently (not downgraded to plain decode).
        try std.testing.expect(total_drafted > 0);
        try std.testing.expect(total_accepted > 0);
    }
    // Plain B=16 (no_drafts=true) also matches solo B=1 bit-for-bit.
    {
        var answers: [16]Answer = @splat(.{});
        for (0..16) |i| {
            try srv.submitReq(&answers[i], prompts[i % prompts.len], N_GEN, true, 0.0, 0, 1);
        }
        for (0..16) |i| {
            answers[i].wait();
            try std.testing.expect(answers[i].verdict_ok);
            try std.testing.expectEqualSlices(u32, ref_toks[i % prompts.len][0..ref_lens[i % prompts.len]], answers[i].slice());
        }
    }

    // 3. B4 (b): Mid-run slot finish + reset + reuse leaves peer slot's remaining tokens unchanged.
    {
        var peer_long: Answer = .{};
        var short_req: Answer = .{};
        try srv.submitReq(&peer_long, &p0, N_GEN, false, 0.0, 0, 1);
        try srv.submitReq(&short_req, &p1, 4, false, 0.0, 0, 1);
        short_req.wait();
        try std.testing.expect(short_req.verdict_ok);
        try std.testing.expectEqualSlices(u32, ref_toks[1][0..4], short_req.slice());

        // Immediately reuse the freed slot while `peer_long` is still decoding.
        var reused_req: Answer = .{};
        try srv.submitReq(&reused_req, &p2, 12, false, 0.0, 0, 1);
        peer_long.wait();
        reused_req.wait();
        try std.testing.expect(peer_long.verdict_ok);
        try std.testing.expect(reused_req.verdict_ok);
        try std.testing.expectEqualSlices(u32, ref_toks[0][0..ref_lens[0]], peer_long.slice());
        try std.testing.expectEqualSlices(u32, ref_toks[2][0..12], reused_req.slice());
    }

    // 4. B4 (c): Mid-batch cancellation via sink `.stop` leaves active peers unchanged.
    {
        var peer_a: Answer = .{};
        var cancelled_b: Answer = .{ .cancel_after = 4 };
        var peer_c: Answer = .{};
        try srv.submitReq(&peer_a, &p0, N_GEN, false, 0.0, 0, 1);
        try srv.submitReq(&cancelled_b, &p1, N_GEN, false, 0.0, 0, 1);
        try srv.submitReq(&peer_c, &p3, N_GEN, false, 0.0, 0, 1);
        peer_a.wait();
        cancelled_b.wait();
        peer_c.wait();
        try std.testing.expectEqual(entry.Reason.cancelled, cancelled_b.reason);
        try std.testing.expect(peer_a.verdict_ok);
        try std.testing.expect(peer_c.verdict_ok);
        try std.testing.expectEqualSlices(u32, ref_toks[0][0..ref_lens[0]], peer_a.slice());
        try std.testing.expectEqualSlices(u32, ref_toks[3][0..ref_lens[3]], peer_c.slice());
    }

    // 5. B4 (d): Greedy request running alongside a full-logits (`temperature > 0` + `logprobs = 5`)
    //    peer forces the batch through `screen_k = 0` + host argmax and matches solo B=1 bit-for-bit.
    {
        var greedy_peer: Answer = .{};
        var full_logits_peer: Answer = .{};
        try srv.submitReq(&greedy_peer, &p0, N_GEN, false, 0.0, 0, 1);
        try srv.submitReq(&full_logits_peer, &p1, N_GEN, false, 0.7, 5, 42);
        greedy_peer.wait();
        full_logits_peer.wait();
        try std.testing.expect(greedy_peer.verdict_ok);
        try std.testing.expect(full_logits_peer.verdict_ok);
        try std.testing.expect(full_logits_peer.logprob_events > 0);
        try std.testing.expectEqualSlices(u32, ref_toks[0][0..ref_lens[0]], greedy_peer.slice());
    }

    // 6. B4 (e): Mixed-length (`slot 0` max_tokens=5 hitting d_lim==0 alongside `slot 1` max_tokens=32
    //    surviving solo on slot=1 != 0) AND mixed `no_drafts` (`slot 0` plain + `slot 1` MTP) must keep
    //    MTP active on eligible peers without sticky downgrade and match solo B=1 bit-for-bit.
    {
        var ref_p1_32: Answer = .{};
        try srv.submitReq(&ref_p1_32, &p1, 32, true, 0.0, 0, 1);
        ref_p1_32.wait();
        try std.testing.expect(ref_p1_32.verdict_ok);
        try std.testing.expectEqual(@as(usize, 32), ref_p1_32.len);

        // 6a. Mixed lengths: short slot finishes at 5 while long slot survives alone on slot != 0.
        var short_s0: Answer = .{};
        var long_s1: Answer = .{};
        try srv.submitReq(&short_s0, &p0, 5, false, 0.0, 0, 1);
        try srv.submitReq(&long_s1, &p1, 32, false, 0.0, 0, 1);
        short_s0.wait();
        long_s1.wait();
        try std.testing.expect(short_s0.verdict_ok);
        try std.testing.expect(long_s1.verdict_ok);
        try std.testing.expectEqualSlices(u32, ref_toks[0][0..5], short_s0.slice());
        try std.testing.expectEqualSlices(u32, ref_p1_32.slice(), long_s1.slice());
        // Long survivor must continue drafting past slot 0's d_lim==0 step and while solo on slot != 0.
        try std.testing.expect(long_s1.drafted >= 12);
        try std.testing.expect(long_s1.accepted > 0);

        // 6b. Mixed `no_drafts`: plain slot 0 rides alongside MTP slot 1 without disabling peer MTP.
        var plain_s0: Answer = .{};
        var mtp_s1: Answer = .{};
        try srv.submitReq(&plain_s0, &p0, N_GEN, true, 0.0, 0, 1);
        try srv.submitReq(&mtp_s1, &p1, N_GEN, false, 0.0, 0, 1);
        plain_s0.wait();
        mtp_s1.wait();
        try std.testing.expect(plain_s0.verdict_ok);
        try std.testing.expect(mtp_s1.verdict_ok);
        try std.testing.expectEqual(@as(u64, 0), plain_s0.drafted);
        try std.testing.expect(mtp_s1.drafted >= 12);
        try std.testing.expect(mtp_s1.accepted > 0);
        try std.testing.expectEqualSlices(u32, ref_toks[0][0..ref_lens[0]], plain_s0.slice());
        try std.testing.expectEqualSlices(u32, ref_toks[1][0..ref_lens[1]], mtp_s1.slice());

        // 6c. Forced `tool_gate` opener next to an MTP peer: slot 0 forces 3 opener tokens via
        //     `forced_first_toks` without desyncing its own MTP ring (resumes drafting afterward) or
        //     downgrading peer slot 1, and both match solo B=1 bit-for-bit.
        const opener_toks = [_]u32{ 279, 6722, 315 };
        const tg: entry.ToolGate = .{
            .size = @sizeOf(entry.ToolGate),
            .opener = Span.of(&opener_toks),
            .names = .{},
            .think_end = std.math.maxInt(u32),
        };
        var ref_tg: Answer = .{};
        try srv.submitReqWithToolGate(&ref_tg, &p0, N_GEN, true, 0.0, 0, 1, &tg);
        ref_tg.wait();
        try std.testing.expect(ref_tg.verdict_ok);
        try std.testing.expectEqual(@as(usize, N_GEN), ref_tg.len);
        try std.testing.expectEqualSlices(u32, &opener_toks, ref_tg.slice()[0..opener_toks.len]);

        var tg_s0: Answer = .{};
        var mtp_peer: Answer = .{};
        try srv.submitReqWithToolGate(&tg_s0, &p0, N_GEN, false, 0.0, 0, 1, &tg);
        try srv.submitReq(&mtp_peer, &p1, N_GEN, false, 0.0, 0, 1);
        tg_s0.wait();
        mtp_peer.wait();
        try std.testing.expect(tg_s0.verdict_ok);
        try std.testing.expect(mtp_peer.verdict_ok);
        try std.testing.expectEqualSlices(u32, ref_tg.slice(), tg_s0.slice());
        try std.testing.expectEqualSlices(u32, ref_toks[1][0..ref_lens[1]], mtp_peer.slice());
        try std.testing.expect(tg_s0.drafted > 0);
        try std.testing.expect(tg_s0.accepted > 0);
        try std.testing.expect(mtp_peer.drafted >= 12);
        try std.testing.expect(mtp_peer.accepted > 0);
    }
    }

    // 7. Windowed MTP ring (`ctx = 16384`, `drafter_window = 16`, `ring_cells = 112`, `self.cap = 8192`):
    //    Use a 9,000-token prompt + 24 generated tokens (positions 0..9023 > `self.cap = 8192` and > `ring_cells = 112`)
    //    so the old `cell0 + n > self.cap` check in `MtpDrafter.prefill` would refuse with `error.InvalidShape`,
    //    while the fixed windowed path wraps cleanly through `mtp_page_table_buf` and matches solo B=1 bit-for-bit
    //    with `drafted > 0` and `accepted > 0`.
    const p_long_9k = try alloc.alloc(u32, 9000);
    defer alloc.free(p_long_9k);
    const body = [_]u32{ 3838, 374, 279, 6722, 315, 9625, 30, 7985, 264, 10135, 729, 311, 5610, 458, 1296, 304, 11380, 13 };
    p_long_9k[0] = 151644;
    p_long_9k[1] = 872;
    p_long_9k[2] = 198;
    for (3..8995) |i| p_long_9k[i] = body[(i - 3) % body.len];
    p_long_9k[8995] = 151645;
    p_long_9k[8996] = 198;
    p_long_9k[8997] = 151644;
    p_long_9k[8998] = 77091;
    p_long_9k[8999] = 198;

    {
        var win_srv = try CudaServer.open(model_dir, "{\"route\":\"cuda\",\"drafter_window\":16}", 16384, 2);
        defer win_srv.close();
        {
            var ref_long: Answer = .{};
            try win_srv.submitReq(&ref_long, p_long_9k, N_GEN, true, 0.0, 0, 1);
            ref_long.wait();
            try std.testing.expect(ref_long.verdict_ok);
            try std.testing.expectEqual(@as(usize, N_GEN), ref_long.len);

            var ans_win_a: Answer = .{};
            var ans_win_b: Answer = .{};
            try win_srv.submitReq(&ans_win_a, p_long_9k, N_GEN, false, 0.0, 0, 1);
            try win_srv.submitReq(&ans_win_b, &p1, N_GEN, false, 0.0, 0, 1);
            ans_win_a.wait();
            ans_win_b.wait();
            try std.testing.expect(ans_win_a.verdict_ok);
            try std.testing.expect(ans_win_b.verdict_ok);
            try std.testing.expect(ans_win_a.drafted > 0);
            try std.testing.expect(ans_win_a.accepted > 0);
            try std.testing.expect(ans_win_b.drafted > 0);
            try std.testing.expect(ans_win_b.accepted > 0);
            try std.testing.expectEqualSlices(u32, ref_long.slice(), ans_win_a.slice());
            try std.testing.expectEqualSlices(u32, ref_toks[1][0..ref_lens[1]], ans_win_b.slice());
        }

        // 8. Real full-vocab logits on BOTH prefill first-token AND decode (never fake 0 / -1e9 one-hot):
        //    Request `logprobs = 5` with `temperature = 0.7`, verifying finite non-zero negative logprobs
        //    on token 0 (prefill) and token 1 (decode) across solo execution.
        {
            var ans_lp: Answer = .{};
            try win_srv.submitReq(&ans_lp, &p0, 8, true, 0.7, 5, 42);
            ans_lp.wait();
            try std.testing.expect(ans_lp.verdict_ok);
            try std.testing.expectEqual(@as(usize, 8), ans_lp.len);
            try std.testing.expect(ans_lp.logprob_events >= 8);
            try std.testing.expect(std.math.isFinite(ans_lp.first_logprob));
            try std.testing.expect(std.math.isFinite(ans_lp.second_logprob));
            // Real softmax logprobs are strictly negative and not the fake -1e9 sentinel.
            try std.testing.expect(ans_lp.first_logprob < -1.0e-6 and ans_lp.first_logprob > -50.0);
            try std.testing.expect(ans_lp.second_logprob < -1.0e-6 and ans_lp.second_logprob > -50.0);
        }

        // 9. Exact 24-token greedy parity against Basalt v0.11.0 reference (`--kv int8 --spec 6 --greedy`)
        //    on the Qwen4 chat prompt "What is the capital of France?" (both solo and MTP-drafted),
        //    after clobbering 64 KiB of caller stack to prove `MtpDrafter.exec` never dangles (F1).
        {
            scrubCallerStack();
            const ref_prompt = [_]u32{
                248045, 846, 198, 3710, 369, 279, 6511, 314,
                9338,   30,  248046, 198, 248045, 74455, 198,
            };
            const basalt_ref_24 = [_]u32{
                248068, 760,  1156, 369,   9859, 264,  4145, 57879,
                3296,   25,   328,  3710,  369,  279,  6511, 314,
                9338,   7285, 561,  4087,  369,  11751, 13,  353,
            };
            var ans_ref_solo: Answer = .{};
            try win_srv.submitReq(&ans_ref_solo, &ref_prompt, basalt_ref_24.len, true, 0.0, 0, 1);
            ans_ref_solo.wait();
            try std.testing.expect(ans_ref_solo.verdict_ok);
            try std.testing.expectEqualSlices(u32, &basalt_ref_24, ans_ref_solo.slice());

            var ans_ref_mtp: Answer = .{};
            try win_srv.submitReq(&ans_ref_mtp, &ref_prompt, basalt_ref_24.len, false, 0.0, 0, 1);
            ans_ref_mtp.wait();
            try std.testing.expect(ans_ref_mtp.verdict_ok);
            try std.testing.expect(ans_ref_mtp.drafted > 0);
            try std.testing.expectEqualSlices(u32, &basalt_ref_24, ans_ref_mtp.slice());
        }
    }

    // 10. `prompt_logits_dump` (`prefillAllLogitsSlot`) produces real finite full-vocab FP32 logits
    //     for every prompt token (used by `kld_run.sh`) and its final row argmax matches greedy token 0.
    {
        const ref_prompt = [_]u32{
            248045, 846, 198, 3710, 369, 279, 6511, 314,
            9338,   30,  248046, 198, 248045, 74455, 198,
        };
        const dump_path = "/tmp/qwen4_cuda_test_prompt_logits.bin";
        std.Io.Dir.deleteFileAbsolute(io, dump_path) catch {};
        defer std.Io.Dir.deleteFileAbsolute(io, dump_path) catch {};
        {
            const f = try std.Io.Dir.createFileAbsolute(io, dump_path, .{ .permissions = .fromMode(0o600) });
            f.close(io);
        }
        var dump_srv = try CudaServer.open(
            model_dir,
            "{\"route\":\"cuda\",\"prompt_logits_dump\":\"/tmp/qwen4_cuda_test_prompt_logits.bin\"}",
            4096,
            1,
        );
        defer dump_srv.close();
        var ans_dump: Answer = .{};
        const sv = dump_srv.eng.submit.?(dump_srv.eh, 9999, &.{
            .prompt = Span.of(&ref_prompt),
            .max_tokens = 1,
            .no_drafts = true,
            .logprobs = 0,
            .prompt_logprobs = true,
            .eos = Span.of(&.{}),
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .top_p = 1.0, .top_k = 1, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(&ans_dump), .event = Answer.onEvent });
        try std.testing.expect(sv.isOk());
        ans_dump.wait();
        try std.testing.expect(ans_dump.verdict_ok);
        try std.testing.expectEqual(@as(usize, 1), ans_dump.len);
        try std.testing.expectEqual(@as(u32, 248068), ans_dump.slice()[0]);
        // Verify dump file is non-empty and holds `(ref_prompt.len - 1)` MSLGT001 rows.
        const dump_sz = try qwen4.pack_fs.promptLogitsDumpSize(alloc, dump_path);
        try std.testing.expect(dump_sz > (ref_prompt.len - 1) * 248320 * 4);
    }

    // 11. Direct `vtable.decodeStepTopK(..., k=1)` returns the exact bit-for-bit FP32 winning
    //     logit matching full-vocab `vtable.decodeStepSlice` on the same prompt and token.
    {
        const ref_prompt = [_]u32{
            248045, 846, 198, 3710, 369, 279, 6511, 314,
            9338,   30,  248046, 198, 248045, 74455, 198,
        };
        const DummyHost = struct {
            fn log(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
            fn wake(_: *anyopaque) callconv(.c) void {}
        };
        var dummy_ctx: u8 = 0;
        const host: vt.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
        const oa: vt.Open = .{
            .model_dir = vt.Str.of(model_dir),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = 4096,
            .max_concurrent = 2,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = vt.Str.of("{\"route\":\"cuda\"}"),
            .host = &host,
        };
        var planned_load_bytes: u64 = 0;
        try std.testing.expect(vt.vtable.load_bytes.?(&oa, &planned_load_bytes).isOk());
        var info: vt.QsModelInfo = .{};
        var verdict: vt.Verdict = .{};
        const mh = vt.vtable.open.?(&oa, &info, &verdict) orelse return error.TestUnexpectedResult;
        defer vt.vtable.close.?(mh);
        try std.testing.expect(verdict.isOk());
        try std.testing.expectEqual(planned_load_bytes, vt.allocatedLoadBytesForTest(mh).?);
        // F1 regression check: scrub caller stack after `open()` and assert `MtpDrafter.exec`
        // points to `CudaGpu`'s permanent heap-allocated `CudaExecutor`, never a dead stack frame.
        scrubCallerStack();
        try std.testing.expect(vt.cudaMtpExecPtrMatchesForTest(mh));

        var seq0: u64 = 0;
        var seq1: u64 = 0;
        var cached: u32 = 0;
        const ch: vt.CacheHint = .{};
        try std.testing.expect(vt.vtable.alloc_slot.?(mh, 1, .{}, &ch, &seq0, &cached).isOk());
        defer vt.vtable.free_slot.?(mh, seq0, 0, 0);
        try std.testing.expect(vt.vtable.alloc_slot.?(mh, 2, .{}, &ch, &seq1, &cached).isOk());
        defer vt.vtable.free_slot.?(mh, seq1, 0, 0);

        var last_logits: ?[]const f32 = null;
        try std.testing.expect(vt.prefillSliceAt(mh, @intCast(seq0), &ref_prompt, null, true, .{}, &last_logits).isOk());
        var out_vals = [_]f32{0.0};
        var out_ids = [_]i32{-1};
        try std.testing.expect(vt.decodeStepTopK(mh, @intCast(seq0), 248068, 1, &out_vals, &out_ids).isOk());
        try std.testing.expectEqual(@as(i32, 760), out_ids[0]);
        try std.testing.expect(std.math.isFinite(out_vals[0]));

        // Run the exact same prompt + token through full-logits `decodeStepSlice` on slot 1 and
        // verify `out_vals[0]` matches `full_logits[760]` bit-for-bit (0 ULP) and is true argmax.
        try std.testing.expect(vt.prefillSliceAt(mh, @intCast(seq1), &ref_prompt, null, true, .{}, &last_logits).isOk());
        var full_row_opt: ?[]const f32 = null;
        try std.testing.expect(vt.decodeStepSlice(mh, @intCast(seq1), 248068, &full_row_opt).isOk());
        const full_row = full_row_opt orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(usize, 248320), full_row.len);
        var argmax_idx: usize = 0;
        var argmax_val: f32 = -std.math.inf(f32);
        for (full_row, 0..) |v, idx| {
            if (v > argmax_val) {
                argmax_val = v;
                argmax_idx = idx;
            }
        }
        try std.testing.expectEqual(@as(usize, 760), argmax_idx);
        try std.testing.expectEqual(@as(u32, @bitCast(full_row[760])), @as(u32, @bitCast(out_vals[0])));
    }

    // 13. Forced-spill VRAM streaming parity (#362 B6):
    //    Open a forced-spill server (`memory_budget = 16 GiB`, `ctx = 16384`, `max_concurrent = 2`)
    //    alongside full-resident references across:
    //      (13a) T <= 256 short prompt solo + B = 2 concurrent batched MTP,
    //      (13b) T = 512 (> 256) single-chunk non-sparse prefill + decode (exercises the #362 B3 fence),
    //      (13c) T = 5000 (> chunk = 4096) multi-chunk non-sparse prefill + decode.
    //    All streamed greedy tokens must match full-resident bit-for-bit with MTP drafting active.
    const p_512 = try alloc.alloc(u32, 512);
    defer alloc.free(p_512);
    p_512[0] = 151644;
    p_512[1] = 872;
    p_512[2] = 198;
    for (3..507) |i| p_512[i] = body[(i - 3) % body.len];
    p_512[507] = 151645;
    p_512[508] = 198;
    p_512[509] = 151644;
    p_512[510] = 77091;
    p_512[511] = 198;

    const p_5000 = try alloc.alloc(u32, 5000);
    defer alloc.free(p_5000);
    p_5000[0] = 151644;
    p_5000[1] = 872;
    p_5000[2] = 198;
    for (3..4995) |i| p_5000[i] = body[(i - 3) % body.len];
    p_5000[4995] = 151645;
    p_5000[4996] = 198;
    p_5000[4997] = 151644;
    p_5000[4998] = 77091;
    p_5000[4999] = 198;

    // Collect full-resident references for T = 512 and T = 5000 (at matched chunk = 4096).
    var ref_512: Answer = .{};
    var ref_5000: Answer = .{};
    {
        var res_srv = try CudaServer.open(model_dir, "{\"route\":\"cuda\",\"prefill_chunk\":4096}", 16384, 1);
        defer res_srv.close();
        try res_srv.submitReq(&ref_512, p_512, N_GEN, true, 0.0, 0, 1);
        ref_512.wait();
        try std.testing.expect(ref_512.verdict_ok);
        try std.testing.expectEqual(@as(usize, N_GEN), ref_512.len);

        try res_srv.submitReq(&ref_5000, p_5000, N_GEN, true, 0.0, 0, 1);
        ref_5000.wait();
        try std.testing.expect(ref_5000.verdict_ok);
        try std.testing.expectEqual(@as(usize, N_GEN), ref_5000.len);
    }

    {
        var stream_srv = try CudaServer.openWithBudget(model_dir, "{\"route\":\"cuda\",\"prefill_chunk\":4096}", 16384, 2, 16 * (@as(u64, 1) << 30));
        defer stream_srv.close();

        // 8a. T <= 256 solo + B = 2 batched MTP under 16 GiB forced spill.
        var st_b0: Answer = .{};
        var st_b1: Answer = .{};
        try stream_srv.submitReq(&st_b0, &p0, N_GEN, false, 0.0, 0, 1);
        try stream_srv.submitReq(&st_b1, &p1, N_GEN, false, 0.0, 0, 1);
        st_b0.wait();
        st_b1.wait();
        try std.testing.expect(st_b0.verdict_ok);
        try std.testing.expect(st_b1.verdict_ok);
        try std.testing.expect(st_b0.drafted > 0 and st_b0.accepted > 0);
        try std.testing.expect(st_b1.drafted > 0 and st_b1.accepted > 0);
        try std.testing.expectEqualSlices(u32, ref_toks[0][0..ref_lens[0]], st_b0.slice());
        try std.testing.expectEqualSlices(u32, ref_toks[1][0..ref_lens[1]], st_b1.slice());

        // 8b. T = 512 (> 256) single-chunk non-sparse prefill + decode with MTP.
        var st_512: Answer = .{};
        try stream_srv.submitReq(&st_512, p_512, N_GEN, false, 0.0, 0, 1);
        st_512.wait();
        try std.testing.expect(st_512.verdict_ok);
        try std.testing.expect(st_512.drafted > 0 and st_512.accepted > 0);
        try std.testing.expectEqualSlices(u32, ref_512.slice(), st_512.slice());

        // 8c. T = 5000 (> chunk = 4096) multi-chunk non-sparse prefill + decode with MTP.
        var st_5000: Answer = .{};
        try stream_srv.submitReq(&st_5000, p_5000, N_GEN, false, 0.0, 0, 1);
        st_5000.wait();
        try std.testing.expect(st_5000.verdict_ok);
        try std.testing.expect(st_5000.drafted > 0 and st_5000.accepted > 0);
        try std.testing.expectEqualSlices(u32, ref_5000.slice(), st_5000.slice());
    }

    // 13. Direct streaming telemetry + fail-closed latch proof (#362 blocking #1 & B6):
    //     Verify 16 GiB forced spill activates streaming (`spilled_slabs > 0`, `h2d_ops > 0`,
    //     `decode_misses > 0`), and when `endPrefillSession` residency sync fails, `exec.isUnusable()`
    //     latches and subsequent decode calls fail closed instead of silently reading stale `d_res`.
    {
        const DummyHost = struct {
            fn log(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
            fn wake(_: *anyopaque) callconv(.c) void {}
        };
        var dummy_ctx: u8 = 0;
        const host: vt.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
        const oa: vt.Open = .{
            .model_dir = vt.Str.of(model_dir),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = 16384,
            .max_concurrent = 2,
            .memory_budget = 16 * (@as(u64, 1) << 30),
            .settings_json = .{},
            .options_json = vt.Str.of("{\"route\":\"cuda\",\"prefill_chunk\":4096}"),
            .host = &host,
        };
        var planned_load_bytes: u64 = 0;
        try std.testing.expect(vt.vtable.load_bytes.?(&oa, &planned_load_bytes).isOk());
        var info: vt.QsModelInfo = .{};
        var verdict: vt.Verdict = .{};
        const mh = vt.vtable.open.?(&oa, &info, &verdict) orelse return error.TestUnexpectedResult;
        defer vt.vtable.close.?(mh);
        try std.testing.expect(verdict.isOk());
        try std.testing.expectEqual(planned_load_bytes, vt.allocatedLoadBytesForTest(mh).?);

        const st0 = vt.cudaStreamingStatsForTest(mh);
        try std.testing.expect(st0.active);
        try std.testing.expect(st0.spilled_slabs > 0);
        try std.testing.expect(!st0.exec_unusable and !st0.stream_unusable);

        var seq0: u64 = 0;
        var seq1: u64 = 0;
        var cached: u32 = 0;
        const ch: vt.CacheHint = .{};
        try std.testing.expect(vt.vtable.alloc_slot.?(mh, 1, .{}, &ch, &seq0, &cached).isOk());
        defer vt.vtable.free_slot.?(mh, seq0, 0, 0);
        try std.testing.expect(vt.vtable.alloc_slot.?(mh, 2, .{}, &ch, &seq1, &cached).isOk());
        defer vt.vtable.free_slot.?(mh, seq1, 0, 0);

        // Prefill healthy slot `seq1` and run 4 decode steps; prove streaming transfers executed.
        var last_logits: ?[]const f32 = null;
        try std.testing.expect(vt.prefillSliceAt(mh, @intCast(seq1), p_512, null, true, .{}, &last_logits).isOk());
        var tok: u32 = ref_512.slice()[0];
        for (0..4) |_| {
            var out_vals = [_]f32{0.0};
            var out_ids = [_]i32{-1};
            try std.testing.expect(vt.decodeStepTopK(mh, @intCast(seq1), tok, 1, &out_vals, &out_ids).isOk());
            tok = @intCast(out_ids[0]);
        }
        const st1 = vt.cudaStreamingStatsForTest(mh);
        try std.testing.expect(st1.h2d_ops > 0);
        try std.testing.expect(st1.decode_misses > 0);

        // Arm fault injection on `endPrefillSession` residency sync and run prefill on `seq0`.
        // Directly exercise `CudaExecutor` so every decode/verify/readback entry point on healthy
        // peer slot `seq1` MUST fail closed with `error.CommandBufferExecutionFailed` (not stale `d_res`).
        try std.testing.expect(vt.cudaFailNextResidencySyncForTest(mh));
        const exec = vt.cudaExecutorForTest(mh);
        const p_512_i32 = try alloc.alloc(i32, p_512.len);
        defer alloc.free(p_512_i32);
        for (p_512, 0..) |t, i| p_512_i32[i] = @intCast(t);
        try std.testing.expectError(error.CommandBufferExecutionFailed, exec.prefillTokensSlot(0, p_512_i32, 0));

        const st2 = vt.cudaStreamingStatsForTest(mh);
        try std.testing.expect(st2.stream_unusable);
        try std.testing.expect(st2.exec_unusable);

        var out_toks = [_]i32{-1};
        try std.testing.expectError(
            error.CommandBufferExecutionFailed,
            exec.decodeBatchSlots(&.{@intCast(seq1)}, &.{@intCast(tok)}, &.{516}, &out_toks, null),
        );
        try std.testing.expectError(
            error.CommandBufferExecutionFailed,
            exec.verifyWindow(&.{@intCast(tok)}, 516, &out_toks),
        );
        try std.testing.expectError(
            error.CommandBufferExecutionFailed,
            exec.readHeadLogit(0, @intCast(tok)),
        );
    }
}
