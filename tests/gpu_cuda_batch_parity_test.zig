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
    cancel_after: ?usize = null,

    fn onEvent(ctx: *anyopaque, _: u64, ev: *const entry.Event) callconv(.c) entry.Action {
        const self: *Answer = @ptrCast(@alignCast(ctx));
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (ev.kind) {
            .tokens => {
                const ts = ev.tokensSlice();
                for (ts) |t| {
                    if (self.len < self.toks.len) self.toks[self.len] = t;
                    self.len += 1;
                }
                const lps = ev.logprobsSlice();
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
        const eng = entry.loadEngineV2();
        var info: entry.Info = .{};
        var v: entry.Verdict = .{};
        const eh = eng.open.?(&.{
            .model_dir = vt.Str.of(model_dir),
            .model_type = vt.Str.of("qwen4_moe"),
            .config_json = .{},
            .context = context,
            .max_concurrent = max_concurrent,
            .memory_budget = 0,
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
}
