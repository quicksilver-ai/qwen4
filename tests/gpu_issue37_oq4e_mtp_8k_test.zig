// SPDX-License-Identifier: Apache-2.0
//! Issue #37 / #67 point 1 GPU E2E tests: `> 8K` tokens on `routes/oq4e` with MTP drafting on.
//!
//! Proves on the real-layout 4-layer oQ4e + MTP pack (`oq4e_pack_layout.zig`):
//!   1. `engine_entry` E2E at `context_window = 10240`, `prefill_chunk = 2048` with default oQ4e
//!      MTP drafting (`depth = 4`, `caps.drafts == true`):
//!        - short prompt (`plen = 32`) drafts (`drafted > 0`) and matches `no_drafts = true`,
//!        - `> 8K` prompt (`plen = 8400`, 5 chunks crossing 2048/4096/6144/8192 with compact MoE
//!          prefill + sparse QSA) completes cleanly with zero OOM/crash, `drafted == 0`, and
//!          bit-identical decode tokens to `no_drafts = true`,
//!        - subsequent short prompt (`plen = 48`) on the same engine instance resets slot/MTP
//!          state cleanly and resumes drafting (`drafted > 0`) with exact parity.
//!   2. Direct `vtable` `> 8K` prefill (`plen = 8400`) + decode WITH MTP `encodeObserveTrunk`
//!      actively observing all 5 chunks (`MAX_OBSERVE_ROWS_OQ4E = 256` rows/step) into MTP KV/QSA
//!      caches past 8K:
//!        - zero `ArenaOutOfMemory` / crash,
//!        - 0-ULP bit-identical prefill & decode logits vs `MLX_SERVE_QWEN4_MTP_DEPTH=0`,
//!        - fail-closed verify refusal past `PROVED_OQ4E_VERIFY_MAX_KEYS` (`verifyLinearSlice` ->
//!          `.unsupported`, `runGreedySpeculativeRound` -> `ok` with `n_draft == 0`),
//!        - `rt_jit == 0` (zero runtime Metal shader compilations).

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const oq4e_pack_layout = @import("oq4e_pack_layout.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const SynthTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    bytes: []const u8,
};

fn noopLog(_: *anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
fn noopWake(_: *anyopaque) callconv(.c) void {}

fn writeSyntheticSafetensors(alloc: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, tensors: []const SynthTensor) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(alloc);
    try hdr.append(alloc, '{');
    var offset: u64 = 0;
    for (tensors, 0..) |t, i| {
        if (i > 0) try hdr.append(alloc, ',');
        const end = offset + t.bytes.len;
        var sb: [128]u8 = undefined;
        var s_len: usize = 0;
        for (t.shape, 0..) |d, di| {
            const part = try std.fmt.bufPrint(sb[s_len..], "{s}{d}", .{ if (di > 0) "," else "", d });
            s_len += part.len;
        }
        const entry = try std.fmt.allocPrint(alloc, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{
            t.name, t.dtype, sb[0..s_len], offset, end,
        });
        defer alloc.free(entry);
        try hdr.appendSlice(alloc, entry);
        offset = end;
    }
    try hdr.append(alloc, '}');

    const total = 8 + hdr.items.len + @as(usize, @intCast(offset));
    const buf = try alloc.alloc(u8, total);
    defer alloc.free(buf);
    std.mem.writeInt(u64, buf[0..8], hdr.items.len, .little);
    @memcpy(buf[8 .. 8 + hdr.items.len], hdr.items);
    var pos = 8 + hdr.items.len;
    for (tensors) |t| {
        @memcpy(buf[pos .. pos + t.bytes.len], t.bytes);
        pos += t.bytes.len;
    }
    const f = try dir.createFile(io, sub_path, .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, buf);
}

const VOCAB: usize = 1024;

fn buildOq4eMtpPack(alloc: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) ![]const u8 {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const PLE_BASE = 61;
    const hash = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
    const pack = try oq4e_pack_layout.build(a, .{
        .layers = 4,
        .vocab = VOCAB,
        .experts = 16,
        .ple_shards = 2,
        .ple_shard_rows = @divExact(hash.total_rows, 2),
        .ple_base = PLE_BASE,
    });
    var out: std.ArrayList(SynthTensor) = .empty;
    for (pack.tensors, 0..) |t, ti| {
        var elems: usize = 1;
        for (t.shape) |d| elems *= @intCast(d);
        const is_gate = std.mem.indexOf(u8, t.name, ".shared_expert_gate.") != null;
        var rng = std.Random.DefaultPrng.init(0x378A0000 + ti);
        const r = rng.random();
        if (std.mem.eql(u8, t.dtype, "U32")) {
            const bytes = try a.alloc(u8, elems * 4);
            r.bytes(bytes);
            try out.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = bytes });
        } else if (std.mem.eql(u8, t.dtype, "I64")) {
            const v = try a.alloc(i64, elems);
            const from: []const i64 = if (std.mem.endsWith(u8, t.name, "vocab_sizes"))
                &hash.vocab
            else if (std.mem.endsWith(u8, t.name, "offsets"))
                &hash.offsets
            else
                &hash.multipliers;
            @memcpy(v, from[0..v.len]);
            try out.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = std.mem.sliceAsBytes(v) });
        } else {
            const v = try a.alloc(u16, elems);
            const af = t.affine;
            for (v) |*e| e.* = qs.f32ToBf16(if (af) |q| blk: {
                if (is_gate) break :blk if (q.field == .scales) 1.0 / 1024.0 else 0.0;
                const k: f32 = @floatFromInt(t.shape[t.shape.len - 1] * q.group);
                const top: f32 = @floatFromInt((@as(u32, 1) << @intCast(q.bits)) - 1);
                const step = @sqrt(12.0 / k) / top;
                break :blk if (q.field == .scales) step else -step * top / 2.0;
            } else if (std.mem.endsWith(u8, t.name, "linear_attn.norm.weight"))
                1.0
            else if (std.mem.endsWith(u8, t.name, ".weight_scale"))
                0.5
            else if (std.mem.endsWith(u8, t.name, ".self_attn.q_norm.weight") or std.mem.endsWith(u8, t.name, ".self_attn.k_norm.weight"))
                r.floatNorm(f32) * 0.1
            else if (std.mem.indexOf(u8, t.name, "norm") != null)
                0.0
            else if (std.mem.endsWith(u8, t.name, ".mlp.gate.weight"))
                r.floatNorm(f32) * 0.02
            else
                r.floatNorm(f32) * 0.2);
            try out.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = std.mem.sliceAsBytes(v) });
        }
    }
    const f = try dir.createFile(io, "config.json", .{ .truncate = true });
    try f.writeStreamingAll(io, pack.config_json);
    f.close(io);
    try writeSyntheticSafetensors(a, io, dir, "model.safetensors", out.items);
    return alloc.dupe(u8, pack.config_json);
}

const SavedEnv = struct {
    name: [*:0]const u8,
    buf: [256:0]u8 = @splat(0),
    present: bool = false,

    fn save(name: [*:0]const u8) SavedEnv {
        var self: SavedEnv = .{ .name = name };
        if (std.c.getenv(name)) |p| {
            const s = std.mem.sliceTo(p, 0);
            const n = @min(s.len, self.buf.len);
            @memcpy(self.buf[0..n], s[0..n]);
            self.buf[n] = 0;
            self.present = true;
        }
        return self;
    }

    fn restore(self: *const SavedEnv) void {
        if (self.present) {
            _ = setenv(self.name, &self.buf, 1);
        } else {
            _ = unsetenv(self.name);
        }
    }
};

test "qwen4 #37/#67 GPU E2E: >8K tokens oQ4e with MTP drafting on (engine_entry + vtable observe, no OOM/crash, 0-ULP parity, rt_jit==0)" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const ok_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    const rt_before = probe_ctx.dev.runtimeCompileCount();
    probe_ctx.deinit();
    if (!ok_nax) return error.SkipZigTest;

    const prev_depth = SavedEnv.save("MLX_SERVE_QWEN4_MTP_DEPTH");
    defer prev_depth.restore();
    const prev_lad = SavedEnv.save("MLX_SERVE_QWEN4_ROUND_LADDER");
    defer prev_lad.restore();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);

    const PROMPT_OVER_8K: usize = 8400; // > 8192 tokens: 5 prefill chunks of 2048 (4*2048 + 208)
    const CONTEXT_WINDOW: u32 = 10240;
    const prompt_buf = try alloc.alloc(u32, PROMPT_OVER_8K);
    defer alloc.free(prompt_buf);
    for (prompt_buf, 0..) |*p, i| p.* = @intCast((i * 17 + 11) % VOCAB);

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(model_dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = CONTEXT_WINDOW,
        .max_concurrent = 1,
        .memory_budget = 16 * 1024 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":2048}"),
        .host = &host,
    };

    // ── Part 1: `engine_entry` E2E on `context = 10240` with default oQ4e MTP drafting (depth=4) ─
    {
        _ = unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
        _ = setenv(
            "MLX_SERVE_QWEN4_ROUND_LADDER",
            "10;10,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000;10.5,10.5,11,11.5,12",
            1,
        );

        const eng = qwen4.engine_entry.loadEngineV2();
        var e_info: qwen4.engine_entry.Info = .{};
        var e_v: qwen4.engine_entry.Verdict = .{};
        const eh = eng.open.?(&open_req, &e_info, &e_v) orelse {
            std.debug.print("[oq4e-mtp-8k] engine open failed: {s}\n", .{e_v.whySlice()});
            return error.TestUnexpectedResult;
        };
        defer eng.close.?(eh);
        try std.testing.expect(e_v.isOk());
        try std.testing.expectEqual(CONTEXT_WINDOW, e_info.context_window);
        try std.testing.expect(e_info.caps.drafts);

        const SyncCol = struct {
            mu: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            done: bool = false,
            reason: qwen4.engine_entry.Reason = .failed,
            drafted: u64 = 0,
            toks: [16]u32 = @splat(0),
            len: usize = 0,

            fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
                const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
                const t_io = std.Io.Threaded.global_single_threaded.io();
                st.mu.lockUncancelable(t_io);
                defer st.mu.unlock(t_io);
                switch (ev.kind) {
                    .tokens => {
                        for (ev.tokensSlice()) |tk| {
                            if (st.len < st.toks.len) {
                                st.toks[st.len] = tk;
                                st.len += 1;
                            }
                        }
                    },
                    .finished => {
                        st.done = true;
                        st.reason = ev.reason;
                        st.drafted = if (ev.has_stats != 0) ev.stats.drafted else 0;
                        st.cond.broadcast(t_io);
                    },
                    else => {},
                }
                return .go;
            }
        };

        const Case = struct { plen: usize, max_toks: u32, expect_drafted: bool };
        const cases = [_]Case{
            .{ .plen = 32, .max_toks = 8, .expect_drafted = true },
            .{ .plen = PROMPT_OVER_8K, .max_toks = 6, .expect_drafted = false },
            .{ .plen = 48, .max_toks = 8, .expect_drafted = true },
        };

        for (cases, 0..) |tc, ci| {
            var c_plain: SyncCol = .{};
            try std.testing.expect(eng.submit.?(eh, @intCast(10 + ci * 2), &.{
                .prompt = qwen4.vtable.Span(u32).of(prompt_buf[0..tc.plen]),
                .max_tokens = tc.max_toks,
                .no_drafts = true,
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, .{ .ctx = @ptrCast(&c_plain), .event = SyncCol.onEvent }).isOk());
            c_plain.mu.lockUncancelable(io);
            while (!c_plain.done) c_plain.cond.waitUncancelable(io, &c_plain.mu);
            c_plain.mu.unlock(io);
            try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_plain.reason);
            try std.testing.expectEqual(@as(usize, tc.max_toks), c_plain.len);

            var c_spec: SyncCol = .{};
            try std.testing.expect(eng.submit.?(eh, @intCast(11 + ci * 2), &.{
                .prompt = qwen4.vtable.Span(u32).of(prompt_buf[0..tc.plen]),
                .max_tokens = tc.max_toks,
                .no_drafts = false,
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, .{ .ctx = @ptrCast(&c_spec), .event = SyncCol.onEvent }).isOk());
            c_spec.mu.lockUncancelable(io);
            while (!c_spec.done) c_spec.cond.waitUncancelable(io, &c_spec.mu);
            c_spec.mu.unlock(io);
            try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_spec.reason);
            try std.testing.expectEqual(@as(usize, tc.max_toks), c_spec.len);
            if (tc.expect_drafted) {
                try std.testing.expect(c_spec.drafted > 0);
            } else {
                try std.testing.expectEqual(@as(u64, 0), c_spec.drafted);
            }
            try std.testing.expectEqualSlices(u32, c_plain.toks[0..tc.max_toks], c_spec.toks[0..tc.max_toks]);
            std.debug.print("[oq4e-mtp-8k] engine_entry PASS plen={d} max_tokens={d} drafted={d}\n", .{ tc.plen, tc.max_toks, c_spec.drafted });
        }
    }

    // ── Part 2: Direct `vtable` `> 8K` prefill + decode WITH MTP `encodeObserveTrunk` active ────
    // Proves 5 chunks of 2048 (`8400` tokens) with MTP trunk observation (`256` rows/step) into
    // MTP KV/QSA caches past 8K never OOMs or crashes and matches `MTP_DEPTH=0` at 0 ULP.
    {
        const vt = qwen4.vtable.loadVtableV3();
        var ref_pf: [VOCAB]f32 = undefined;
        var ref_dec0: [VOCAB]f32 = undefined;
        var ref_dec1: [VOCAB]f32 = undefined;
        var mtp_pf: [VOCAB]f32 = undefined;
        var mtp_dec0: [VOCAB]f32 = undefined;
        var mtp_dec1: [VOCAB]f32 = undefined;

        const runVtableOver8k = struct {
            fn run(
                vtable: qwen4.vtable.QsModelVtable,
                req: *const qwen4.vtable.Open,
                tokens: []const u32,
                depth_env: [*:0]const u8,
                expect_draft: u32,
                pf_out: *[VOCAB]f32,
                dec0_out: *[VOCAB]f32,
                dec1_out: *[VOCAB]f32,
                check_refusal: bool,
            ) !void {
                _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", depth_env, 1);
                var info: qwen4.vtable.QsModelInfo = .{};
                var ov: qwen4.vtable.Verdict = .{};
                const h = vtable.open.?(req, &info, &ov) orelse {
                    std.debug.print("[oq4e-mtp-8k] vtable open failed: {s}\n", .{ov.whySlice()});
                    return error.TestUnexpectedResult;
                };
                defer vtable.close.?(h);
                try std.testing.expect(ov.isOk());
                try std.testing.expectEqual(expect_draft, qwen4.vtable.internalMaxDraftTokens(h));
                try std.testing.expect(!qwen4.vtable.oq4eCanDraftPrompt(h, @intCast(tokens.len)));

                var slot: u64 = 99;
                var cached: u32 = 99;
                const hint: qwen4.vtable.CacheHint = .{};
                try std.testing.expect(vtable.alloc_slot.?(h, 1, qwen4.vtable.Span(u32).of(tokens), &hint, &slot, &cached).isOk());
                defer vtable.free_slot.?(h, slot, 0, 0);

                var pf_len: usize = 0;
                var pos: usize = 0;
                while (pos < tokens.len) {
                    const n: usize = @min(tokens.len - pos, 2048);
                    const is_last = (pos + n == tokens.len);
                    const pv = vtable.prefill.?(
                        h,
                        slot,
                        qwen4.vtable.Span(u32).of(tokens[pos..][0..n]),
                        @intCast(pos),
                        is_last,
                        if (is_last) pf_out else null,
                        if (is_last) VOCAB else 0,
                        &pf_len,
                    );
                    if (!pv.isOk()) {
                        std.debug.print("[oq4e-mtp-8k] vtable prefill pos={d} n={d} failed: {s}\n", .{ pos, n, pv.whySlice() });
                    }
                    try std.testing.expect(pv.isOk());
                    pos += n;
                }
                try std.testing.expectEqual(VOCAB, pf_len);

                const slots = [_]u64{slot};
                var dl_len: usize = 0;
                const t0 = [_]u32{73};
                try std.testing.expect(vtable.decode_step.?(h, qwen4.vtable.Span(u64).of(&slots), qwen4.vtable.Span(u32).of(&t0), dec0_out, VOCAB, &dl_len).isOk());
                try std.testing.expectEqual(VOCAB, dl_len);

                const t1 = [_]u32{199};
                try std.testing.expect(vtable.decode_step.?(h, qwen4.vtable.Span(u64).of(&slots), qwen4.vtable.Span(u32).of(&t1), dec1_out, VOCAB, &dl_len).isOk());
                try std.testing.expectEqual(VOCAB, dl_len);

                if (check_refusal) {
                    try std.testing.expect(!qwen4.vtable.oq4eCanVerifySlot(h, @intCast(slot)));
                    var vl: [8]?[]const f32 = @splat(null);
                    const vv = qwen4.vtable.verifyLinearSlice(h, @intCast(slot), 42, qwen4.vtable.Span(u32).of(&.{ 71, 72, 73 }), &vl);
                    try std.testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, vv.code);

                    var dbuf: [4]u32 = @splat(0);
                    var abuf: [5]u32 = @splat(0);
                    var nd: u32 = 99;
                    try std.testing.expect(qwen4.vtable.runGreedySpeculativeRound(h, @intCast(slot), 42, 4, &dbuf, &abuf, &nd).isOk());
                    try std.testing.expectEqual(@as(u32, 0), nd);
                }
            }
        }.run;

        try runVtableOver8k(vt, &open_req, prompt_buf, "0", 0, &ref_pf, &ref_dec0, &ref_dec1, false);
        try runVtableOver8k(vt, &open_req, prompt_buf, "4", 4, &mtp_pf, &mtp_dec0, &mtp_dec1, true);

        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&ref_pf), std.mem.asBytes(&mtp_pf));
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&ref_dec0), std.mem.asBytes(&mtp_dec0));
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&ref_dec1), std.mem.asBytes(&mtp_dec1));

        for (mtp_pf, mtp_dec0, mtp_dec1) |a, b, c| {
            try std.testing.expect(std.math.isFinite(a));
            try std.testing.expect(std.math.isFinite(b));
            try std.testing.expect(std.math.isFinite(c));
        }
        std.debug.print("[oq4e-mtp-8k] vtable observe PASS plen={d} (0-ULP vs MTP=0, fail-closed verify, finite logits)\n", .{PROMPT_OVER_8K});
    }

    var after_ctx = try qs.Context.init(alloc);
    const rt_after = after_ctx.dev.runtimeCompileCount();
    after_ctx.deinit();
    try std.testing.expectEqual(rt_before, rt_after);
}

test "qwen4 (#67 points 2-4): single-row sparse MTP draft parity, post-commit cursors, and sliced idx_k 0-ULP" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var probe_ctx = qs.Context.init(alloc) catch return error.SkipZigTest;
    const has_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "5", 1);
    defer _ = unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");

    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
    var refusal: qwen4.model_weights.Refusal = .{};
    var exec = try qwen4.metal_executor.MetalExecutor.initWithSuppressMask(
        alloc,
        dir_path,
        cfg,
        .oq4e,
        3072,
        2048,
        2,
        0,
        null,
        null,
        null,
        &refusal,
    );
    defer exec.deinit();

    const mtp_w = &exec.weights.mtp.?;
    try std.testing.expect(mtp_w.idx_k != null);
    try std.testing.expectEqual(@as(i32, 128), switch (mtp_w.idx_k.?) {
        .bf16 => |t| t.shape[0],
        .hint8 => |h8| h8.w_q.shape[0],
        .q4_g64 => |q4| q4.w_q.shape[0],
        .affine => |af| af.w_q.shape[0],
    });

    const kh: usize = @as(usize, @max(exec.cfg.hc_count, 1)) * exec.cfg.hidden_size;
    const fillDeterministicBf16 = struct {
        fn go(dst: []u16, seed: u64, scale: f32) void {
            var rng = std.Random.DefaultPrng.init(seed);
            const r = rng.random();
            for (dst) |*v| {
                const f: f32 = (r.float(f32) * 2.0 - 1.0) * scale;
                v.* = qs.f32ToBf16(f);
            }
        }
    }.go;

    // ── Point 4 + Point 3 GPU proof: `idx_k` row-slice observe == full `idx_qk` observe at 0 ULP
    //    (at `M = 4` where both take `affine_qmv_wide`, proving exact byte offsets & removed barrier),
    //    and `encodeObserveTrunk` never mutates `mtp_st` before `applyCursorState` ──
    {
        const s_len: usize = 5; // 4 observe pairs = 1 full QSA block (ratio=4)
        const h_in = try exec.scratch_arena.allocTensor(&.{ @intCast(s_len), @intCast(kh) }, .bfloat16);
        fillDeterministicBf16(h_in.hostSlice(u16).?, 0x67040001, 0.25);
        const obs_toks = [_]u32{ 11, 22, 33, 44, 55 };

        var mtp_w_full = mtp_w.*;
        mtp_w_full.idx_k = null;

        const runObs = struct {
            fn go(
                ex: *qwen4.metal_executor.MetalExecutor,
                mw_ptr: *const qwen4.model_weights.MtpTensorBlock,
                sl_idx: usize,
                h_stream: qs.Tensor,
                toks: []const u32,
            ) !qwen4.spec_decode.MtpCursorState {
                var st = &ex.slot_states[sl_idx].mtp.?;
                st.reset();
                const before = st.cursorState();

                var sc_arena = try ex.ctx.createArena(64 * 1024 * 1024);
                defer sc_arena.deinit();
                const host: qwen4.drafter_mtp.MtpHostScratch = .{
                    .tok_ids = try sc_arena.allocTensor(&.{@intCast(toks.len)}, .int32),
                    .qsa_offs = try sc_arena.allocTensor(&.{8}, .int32),
                };
                var sc_cur = qwen4.drafter_mtp.ScratchCursor.fromArena(&sc_arena);
                var cb = try ex.ctx.beginCommandBuffer(false);
                errdefer cb.release();
                var enc = try cb.beginComputeConcurrent();
                errdefer enc.end();
                const next_cur = try qwen4.drafter_mtp.encodeObserveTrunk(
                    ex.ctx.dev,
                    &ex.ctx.pipelines,
                    &enc,
                    &sc_cur,
                    host,
                    &ex.weights,
                    mw_ptr,
                    ex.cfg,
                    ex.active_route,
                    st,
                    h_stream,
                    toks,
                    0,
                );
                // Must NOT have mutated `st` prior to `commitAndWait` + `applyCursorState` (#67 item 3).
                try std.testing.expectEqual(before, st.cursorState());
                enc.end();
                _ = try cb.commitAndWait();
                st.applyCursorState(next_cur);
                return next_cur;
            }
        }.go;

        const cur_sliced = try runObs(&exec, mtp_w, 0, h_in, &obs_toks);
        const cur_full = try runObs(&exec, &mtp_w_full, 1, h_in, &obs_toks);
        try std.testing.expectEqual(cur_full, cur_sliced);
        try std.testing.expectEqual(@as(u32, 4), cur_sliced.head_seq_offset);
        try std.testing.expectEqual(@as(u32, 1), cur_sliced.qsa_nb_cached);
        try std.testing.expectEqual(@as(u32, 0), cur_sliced.qsa_tail_len);

        const st0 = &exec.slot_states[0].mtp.?;
        const st1 = &exec.slot_states[1].mtp.?;
        // 0-ULP bit-exact parity across live MTP K/V caches, QSA pool, and last_stream!
        const kv_row_elems: usize = 4 * 256;
        const k_stride: usize = @intCast(st0.k_cache.shape[2] * 256);
        for (0..2) |h_i| {
            try std.testing.expectEqualSlices(u16, st1.k_cache.hostSlice(u16).?[h_i * k_stride ..][0..kv_row_elems], st0.k_cache.hostSlice(u16).?[h_i * k_stride ..][0..kv_row_elems]);
            try std.testing.expectEqualSlices(u16, st1.v_cache.hostSlice(u16).?[h_i * k_stride ..][0..kv_row_elems], st0.v_cache.hostSlice(u16).?[h_i * k_stride ..][0..kv_row_elems]);
        }
        try std.testing.expectEqualSlices(u16, st1.qsa_k_pool.hostSlice(u16).?[0..128], st0.qsa_k_pool.hostSlice(u16).?[0..128]);
        try std.testing.expectEqualSlices(u16, st1.last_stream.hostSlice(u16).?[0..kh], st0.last_stream.hostSlice(u16).?[0..kh]);
    }

    // ── Point 2 GPU proof: single-row sparse `encodeDecodePartsTree` + `encodeDecodeMergeTree`
    //    with `ancb[di] = (1 << (di + 1)) - 1`, zero padding rows, 0-ULP bit-identical to
    //    5 sequential single-step live-KV sparse drafts crossing `n_extra_blk = 1, 2` ──
    {
        const live_len: u32 = 2051;
        const nb_init: u32 = live_len / 4; // 512
        const tail_init: u32 = live_len % 4; // 3
        const st0 = &exec.slot_states[0].mtp.?;
        const st1 = &exec.slot_states[1].mtp.?;
        st0.reset();
        st1.reset();

        const k_cap: usize = @intCast(st0.k_cache.shape[2]);
        fillDeterministicBf16(st0.k_cache.hostSlice(u16).?, 0x67020001, 0.2);
        fillDeterministicBf16(st0.v_cache.hostSlice(u16).?, 0x67020002, 0.2);
        fillDeterministicBf16(st0.qsa_k_pool.hostSlice(u16).?[0 .. nb_init * 128], 0x67020003, 0.25);
        fillDeterministicBf16(st0.qsa_k_raw_tail.hostSlice(u16).?[0 .. tail_init * 128], 0x67020004, 0.25);
        fillDeterministicBf16(st0.last_stream.hostSlice(u16).?[0..kh], 0x67020005, 0.25);

        // Clone exact initial state to slot 1 (reference sequential path).
        @memcpy(st1.k_cache.hostSlice(u16).?, st0.k_cache.hostSlice(u16).?);
        @memcpy(st1.v_cache.hostSlice(u16).?, st0.v_cache.hostSlice(u16).?);
        @memcpy(st1.qsa_k_pool.hostSlice(u16).?[0 .. nb_init * 128], st0.qsa_k_pool.hostSlice(u16).?[0 .. nb_init * 128]);
        @memcpy(st1.qsa_k_raw_tail.hostSlice(u16).?[0 .. tail_init * 128], st0.qsa_k_raw_tail.hostSlice(u16).?[0 .. tail_init * 128]);
        @memcpy(st1.last_stream.hostSlice(u16).?[0..kh], st0.last_stream.hostSlice(u16).?[0..kh]);

        const init_cur: qwen4.spec_decode.MtpCursorState = .{
            .qsa_nb_cached = nb_init,
            .qsa_tail_len = tail_init,
            .head_pos_base = 1,
            .head_seq_offset = live_len,
            .last_pos = live_len,
            .has_last_stream = true,
        };
        st0.applyCursorState(init_cur);
        st1.applyCursorState(init_cur);

        // Poison ALL overlay rows with BF16 quiet NaN (`0x7fc0`): any unwritten padding row read
        // by sparse SDPA would immediately fail with `error.NonFiniteLogits`!
        @memset(st0.draft_k.hostSlice(u16).?, 0x7fc0);
        @memset(st0.draft_v.hostSlice(u16).?, 0x7fc0);
        @memset(st0.draft_kraw.hostSlice(u16).?, 0x7fc0);
        @memset(st1.draft_k.hostSlice(u16).?, 0x7fc0);
        @memset(st1.draft_v.hostSlice(u16).?, 0x7fc0);
        @memset(st1.draft_kraw.hostSlice(u16).?, 0x7fc0);
        _ = k_cap;

        const root_tok: u32 = 42;
        var chain_toks: [5]u32 = @splat(0);
        const n_chain = try qwen4.drafter_mtp.runMtpDraftStep(
            &exec.ctx,
            &exec.scratch_arena,
            &exec.weights,
            mtp_w,
            exec.cfg,
            exec.active_route,
            st0,
            exec.slot_states[0].logits_f32,
            root_tok,
            5,
            &chain_toks,
        );
        try std.testing.expectEqual(@as(u32, 5), n_chain);

        // Reference: 5 sequential single-step drafts (`n_draft = 1`), committing row 0 into
        // live `st1` KV + QSA via `encodeMtpCommit(..., accepted=0)` after each step!
        var seq_toks: [5]u32 = @splat(0);
        var cur_tok: u32 = root_tok;
        var cm_arena = try exec.ctx.createArena(32 * 1024 * 1024);
        defer cm_arena.deinit();
        for (0..5) |di| {
            var one: [1]u32 = @splat(0);
            const n1 = try qwen4.drafter_mtp.runMtpDraftStep(
                &exec.ctx,
                &exec.scratch_arena,
                &exec.weights,
                mtp_w,
                exec.cfg,
                exec.active_route,
                st1,
                exec.slot_states[1].logits_f32,
                cur_tok,
                1,
                &one,
            );
            try std.testing.expectEqual(@as(u32, 1), n1);
            seq_toks[di] = one[0];
            if (di + 1 < 5) {
                try cm_arena.reset();
                const cm_host: qwen4.drafter_mtp.MtpHostScratch = .{
                    .tok_ids = try cm_arena.allocTensor(&.{2}, .int32),
                    .qsa_offs = try cm_arena.allocTensor(&.{2}, .int32),
                };
                var cm_cur = qwen4.drafter_mtp.ScratchCursor.fromArena(&cm_arena);
                var cb = try exec.ctx.beginCommandBuffer(false);
                errdefer cb.release();
                var enc = try cb.beginComputeConcurrent();
                errdefer enc.end();
                const base_pos = st1.draft_pos0;
                const next_c = try qwen4.drafter_mtp.encodeMtpCommit(
                    exec.ctx.dev,
                    &exec.ctx.pipelines,
                    &enc,
                    &cm_cur,
                    cm_host,
                    &exec.weights,
                    mtp_w,
                    exec.cfg,
                    st1,
                    0,
                    &.{cur_tok},
                    st1.draft_stream,
                    base_pos,
                );
                enc.end();
                _ = try cb.commitAndWait();
                st1.applyCursorState(next_c);
                cur_tok = one[0];
            }
        }

        // Exact token-for-token AND 0-ULP bit-exact `draft_stream` parity!
        try std.testing.expectEqualSlices(u32, &seq_toks, &chain_toks);
        try std.testing.expectEqualSlices(u16, st1.draft_stream.hostSlice(u16).?[0..kh], st0.draft_stream.hostSlice(u16).?[0..kh]);
        std.debug.print("[#67 points 2-4] PASS: idx_k 0-ULP, post-commit cursors, M=1 sparse MTP 5-step chain ({any}) 0-ULP vs sequential live-KV\n", .{chain_toks});
    }
}
