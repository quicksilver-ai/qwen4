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
