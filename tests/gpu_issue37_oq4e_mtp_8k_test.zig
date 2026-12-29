// SPDX-License-Identifier: Apache-2.0
//! Issue #37 / #67 point 1 GPU E2E tests: `> 8K` tokens on `routes/oq4e` with MTP drafting on.
//!
//! Proves on the real-layout 4-layer oQ4e + MTP pack (`oq4e_pack_layout.zig`):
//!   1. `engine_entry` E2E at `context_window = 10240`, `prefill_chunk = 2048` with default oQ4e
//!      MTP drafting (`depth = 4`, `caps.drafts == true`):
//!        - short prompt (`plen = 32`) drafts (`drafted > 0`) and matches `no_drafts = true`,
//!        - `> 8K` prompt (`plen = 8400`, 5 chunks crossing 2048/4096/6144/8192 with compact MoE
//!          prefill + sparse QSA) completes cleanly with zero OOM/crash, `drafted > 0`, and
//!          bit-identical decode tokens to `no_drafts = true`,
//!        - subsequent short prompt (`plen = 48`) on the same engine instance resets slot/MTP
//!          state cleanly and resumes drafting (`drafted > 0`) with exact parity.
//!   2. Direct `vtable` `> 8K` prefill (`plen = 8400`) + decode WITH MTP `encodeObserveTrunk`
//!      actively observing all 5 chunks (in passes of the size of the load plan) into MTP KV/QSA
//!      caches past 8K:
//!        - zero `ArenaOutOfMemory` / crash,
//!        - 0-ULP bit-identical prefill & decode logits vs `MLX_SERVE_QWEN4_MTP_DEPTH=0`,
//!        - sparse verify & chained drafting active past 8K (`verifyLinearSlice` -> `ok`,
//!          `runGreedySpeculativeRound` -> `ok` with `n_draft == 4`),
//!        - `rt_jit == 0` (zero runtime Metal shader compilations).

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const turbonax_qsa = @import("turbonax_qsa");
const oq4e_pack_layout = @import("oq4e_pack_layout.zig");
const mtp_observe_rows = @import("mtp_observe_rows.zig");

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

    // #146: a step that skips a faster path fails here instead of only warning.
    qwen4.routes.forward_dataflow.setFallbackDebugModeForTest(.strict);
    defer qwen4.routes.forward_dataflow.setFallbackDebugModeForTest(null);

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
            .{ .plen = PROMPT_OVER_8K, .max_toks = 6, .expect_drafted = true },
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
                try std.testing.expectEqual(std.math.maxInt(u32), qwen4.vtable.maxDraftAt(h, @intCast(tokens.len)));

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
                    var vl: [8]?[]const f32 = @splat(null);
                    try std.testing.expect(qwen4.vtable.verifyLinearSlice(h, @intCast(slot), 42, qwen4.vtable.Span(u32).of(&.{ 71, 72, 73 }), &vl).isOk());
                    for (0..4) |ri| {
                        for (vl[ri].?[0..VOCAB]) |v| try std.testing.expect(std.math.isFinite(v));
                    }

                    var dbuf: [4]u32 = @splat(0);
                    var abuf: [5]u32 = @splat(0);
                    var nd: u32 = 0;
                    try std.testing.expect(qwen4.vtable.runGreedySpeculativeRound(h, @intCast(slot), 42, 4, &dbuf, &abuf, &nd).isOk());
                    try std.testing.expectEqual(@as(u32, 4), nd);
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
        std.debug.print("[oq4e-mtp-8k] vtable observe PASS plen={d} (0-ULP vs MTP=0, sparse verify + draft active, finite logits)\n", .{PROMPT_OVER_8K});
    }

    var after_ctx = try qs.Context.init(alloc);
    const rt_after = after_ctx.dev.runtimeCompileCount();
    after_ctx.deinit();
    try std.testing.expectEqual(rt_before, rt_after);
}

test "qwen4 #145 GPU: oQ4e MTP observe passes of the load plan leave the state of 256-row passes, up to rounding" {
    const alloc = std.testing.allocator;
    var probe_ctx = qs.Context.init(alloc) catch return error.SkipZigTest;
    const has_nax = (probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax());
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);
    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
    const ple_nh = try qwen4.ple_hash.NgramHash.init(
        cfg.vocab_size,
        cfg.ple.ngram_size,
        cfg.ple.heads_per_ngram,
        cfg.ple.ngram_vocab_size_base,
        cfg.ple.divisible_by,
        cfg.ple.seed,
        0,
        cfg.ngram_eos,
    );
    var exec = try qwen4.metal_executor.MetalExecutor.init(alloc, dir_path, cfg, .oq4e, 8192, 4096, 1, 0, null, null);
    defer exec.deinit();
    var prompt: [4096 + 1701]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 13) % VOCAB);
    try mtp_observe_rows.expectSameState(alloc, &exec, &ple_nh, &prompt, .rounding, "oq4e");
}

test "qwen4 (#114) GPU: oQ4e sparse verify 0-ULP at 2K, 8K, 17.7K and every dense->sparse switch" {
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
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "4", 1);
    _ = setenv(
        "MLX_SERVE_QWEN4_ROUND_LADDER",
        "10;10,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000;10.5,10.5,11,11.5,12",
        1,
    );

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    const PROMPT_17K: usize = 17725;
    const CTX_18K: u32 = 18000;
    const prompt_buf = try alloc.alloc(u32, PROMPT_17K);
    defer alloc.free(prompt_buf);
    for (prompt_buf, 0..) |*t, i| t.* = @intCast((i * 19 + 13) % VOCAB);

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir_path),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = CTX_18K,
        .max_concurrent = 2,
        .memory_budget = 16 * 1024 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":2048}"),
        .host = &host,
    };

    // Part 1: Direct vtable 0-ULP verify vs sequential 1-row plain decode at 2K, every
    // dense->sparse boundary (2044..2054), 8K (all 4 tail remainders), and 17.7K (17,725).
    {
        const vt = qwen4.vtable.loadVtableV3();
        var info: qwen4.vtable.QsModelInfo = .{};
        var ov: qwen4.vtable.Verdict = .{};
        const h = vt.open.?(&open_req, &info, &ov) orelse {
            std.debug.print("[oq4e-114] vtable open failed: {s}\n", .{ov.whySlice()});
            return error.TestUnexpectedResult;
        };
        defer vt.close.?(h);
        try std.testing.expect(ov.isOk());

        const VerifyCase = struct {
            kv: usize,
            drafts: []const u32,
            accept: ?u32 = null,
            expect_cross_refuse: ?[]const u32 = null,
        };
        const d7 = [_]u32{ 17, 31, 47, 61, 79, 97, 113 };
        const cases = [_]VerifyCase{
            // 2K dense
            .{ .kv = 2040, .drafts = d7[0..7], .accept = 3 },
            // Every dense->sparse switch position (2044..2049): max allowed dense draft is 0-ULP; +1 refused!
            .{ .kv = 2044, .drafts = d7[0..6], .expect_cross_refuse = d7[0..7] },
            .{ .kv = 2045, .drafts = d7[0..5], .expect_cross_refuse = d7[0..6] },
            .{ .kv = 2046, .drafts = d7[0..4], .expect_cross_refuse = d7[0..5] },
            .{ .kv = 2047, .drafts = d7[0..3], .expect_cross_refuse = d7[0..4] },
            .{ .kv = 2048, .drafts = d7[0..2], .expect_cross_refuse = d7[0..3] },
            .{ .kv = 2049, .drafts = d7[0..1], .expect_cross_refuse = d7[0..2] },
            // First sparse positions covering all 4 tail remainders (3, 0, 1, 2) + NS=64 vs NS=65!
            .{ .kv = 2051, .drafts = d7[0..1] },
            .{ .kv = 2051, .drafts = d7[0..7], .accept = 4 },
            .{ .kv = 2052, .drafts = d7[0..7], .accept = 2 },
            .{ .kv = 2053, .drafts = d7[0..4] },
            .{ .kv = 2054, .drafts = d7[0..7] },
            // 8K: all 4 tail remainders (0, 1, 2, 3) with m=2..8
            .{ .kv = 8192, .drafts = d7[0..7], .accept = 3 },
            .{ .kv = 8193, .drafts = d7[0..4] },
            .{ .kv = 8194, .drafts = d7[0..7] },
            .{ .kv = 8195, .drafts = d7[0..1] },
            // 17.7K: standard prompt length (17,725 tokens, tail=1), m=2, m=5, m=8 + partial/full accept!
            .{ .kv = PROMPT_17K, .drafts = d7[0..1], .accept = 1 },
            .{ .kv = PROMPT_17K, .drafts = d7[0..4], .accept = 2 },
            .{ .kv = PROMPT_17K, .drafts = d7[0..7], .accept = 7 },
        };

        const prefillExact = struct {
            fn run(vtable: qwen4.vtable.QsModelVtable, handle: *anyopaque, sl: u64, toks: []const u32) !void {
                var pf_buf: [VOCAB]f32 = undefined;
                var pf_len: usize = 0;
                var pos: usize = 0;
                while (pos < toks.len) {
                    const n: usize = @min(toks.len - pos, 2048);
                    const is_last = (pos + n == toks.len);
                    try std.testing.expect(vtable.prefill.?(
                        handle,
                        sl,
                        qwen4.vtable.Span(u32).of(toks[pos..][0..n]),
                        @intCast(pos),
                        is_last,
                        if (is_last) &pf_buf else null,
                        if (is_last) VOCAB else 0,
                        &pf_len,
                    ).isOk());
                    pos += n;
                }
            }
        }.run;

        // Also check kv_pos == 2050 (`maxDraft == 0`): 1 draft refused, chained round returns n_draft == 0.
        {
            var sl_b: u64 = 99;
            var cb: u32 = 0;
            const hint: qwen4.vtable.CacheHint = .{};
            try std.testing.expect(vt.alloc_slot.?(h, 900, qwen4.vtable.Span(u32).of(prompt_buf[0..2050]), &hint, &sl_b, &cb).isOk());
            defer vt.free_slot.?(h, sl_b, 0, 0);
            try prefillExact(vt, h, sl_b, prompt_buf[0..2050]);
            var vl: [8]?[]const f32 = @splat(null);
            const vv = qwen4.vtable.verifyLinearSlice(h, @intCast(sl_b), 42, qwen4.vtable.Span(u32).of(d7[0..1]), &vl);
            try std.testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, vv.code);
            var dbuf: [4]u32 = @splat(0);
            var abuf: [5]u32 = @splat(0);
            var nd: u32 = 99;
            try std.testing.expect(qwen4.vtable.runGreedySpeculativeRound(h, @intCast(sl_b), 42, 4, &dbuf, &abuf, &nd).isOk());
            try std.testing.expectEqual(@as(u32, 0), nd);
        }

        for (cases, 0..) |tc, ci| {
            var sl_plain: u64 = 99;
            var sl_spec: u64 = 99;
            var cp: u32 = 0;
            var cs: u32 = 0;
            const hint: qwen4.vtable.CacheHint = .{};
            const pspan = qwen4.vtable.Span(u32).of(prompt_buf[0..tc.kv]);
            try std.testing.expect(vt.alloc_slot.?(h, @intCast(1000 + ci * 2), pspan, &hint, &sl_plain, &cp).isOk());
            defer vt.free_slot.?(h, sl_plain, 0, 0);
            try std.testing.expect(vt.alloc_slot.?(h, @intCast(1001 + ci * 2), pspan, &hint, &sl_spec, &cs).isOk());
            defer vt.free_slot.?(h, sl_spec, 0, 0);

            try prefillExact(vt, h, sl_plain, prompt_buf[0..tc.kv]);
            try prefillExact(vt, h, sl_spec, prompt_buf[0..tc.kv]);

            const root_tok: u32 = 90;
            var vl: [8]?[]const f32 = @splat(null);
            if (tc.expect_cross_refuse) |bad_d| {
                const vv_bad = qwen4.vtable.verifyLinearSlice(h, @intCast(sl_spec), root_tok, qwen4.vtable.Span(u32).of(bad_d), &vl);
                try std.testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, vv_bad.code);
            }

            const m_tot: usize = 1 + tc.drafts.len;
            var seq_toks: [8]u32 = undefined;
            seq_toks[0] = root_tok;
            @memcpy(seq_toks[1..m_tot], tc.drafts);

            const vv = qwen4.vtable.verifyLinearSlice(h, @intCast(sl_spec), root_tok, qwen4.vtable.Span(u32).of(tc.drafts), &vl);
            if (!vv.isOk()) {
                std.debug.print("[oq4e-114] verify failed kv={d} m={d}: {s}\n", .{ tc.kv, m_tot, vv.whySlice() });
            }
            try std.testing.expect(vv.isOk());
            var ver_logits: [8][VOCAB]f32 = undefined;
            for (0..m_tot) |ri| @memcpy(&ver_logits[ri], vl[ri].?[0..VOCAB]);

            for (0..m_tot) |ri| {
                var dl: ?[]const f32 = null;
                try std.testing.expect(qwen4.vtable.decodeStepSlice(h, @intCast(sl_plain), seq_toks[ri], &dl).isOk());
                const pl = dl.?[0..VOCAB];
                for (0..VOCAB) |vi| {
                    if (@as(u32, @bitCast(pl[vi])) != @as(u32, @bitCast(ver_logits[ri][vi]))) {
                        std.debug.print("[oq4e-114] BIT MISMATCH kv={d} m={d} row={d} vocab={d}: plain=0x{x} ver=0x{x}\n", .{
                            tc.kv, m_tot, ri, vi, @as(u32, @bitCast(pl[vi])), @as(u32, @bitCast(ver_logits[ri][vi])),
                        });
                        return error.TestExpectedEqual;
                    }
                }
            }

            if (tc.accept) |acc| {
                const k_commit: usize = 1 + @as(usize, acc);
                try std.testing.expect(qwen4.vtable.commitSpeculative(h, @intCast(sl_spec), acc, seq_toks[0..k_commit]).isOk());
                var dl_s: ?[]const f32 = null;
                try std.testing.expect(qwen4.vtable.decodeStepSlice(h, @intCast(sl_spec), 211, &dl_s).isOk());
                var spec_post: [VOCAB]f32 = undefined;
                @memcpy(&spec_post, dl_s.?[0..VOCAB]);

                vt.free_slot.?(h, sl_plain, 0, 0);
                try std.testing.expect(vt.alloc_slot.?(h, @intCast(2000 + ci), pspan, &hint, &sl_plain, &cp).isOk());
                try prefillExact(vt, h, sl_plain, prompt_buf[0..tc.kv]);
                for (0..k_commit) |ki| {
                    var dl_p: ?[]const f32 = null;
                    try std.testing.expect(qwen4.vtable.decodeStepSlice(h, @intCast(sl_plain), seq_toks[ki], &dl_p).isOk());
                }
                var dl_p2: ?[]const f32 = null;
                try std.testing.expect(qwen4.vtable.decodeStepSlice(h, @intCast(sl_plain), 211, &dl_p2).isOk());
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(dl_p2.?[0..VOCAB]), std.mem.sliceAsBytes(&spec_post));
            }
        }
        std.debug.print("[oq4e-114] vtable 0-ULP PASS across 2K, 2044..2054 switches, 8K (all tails), and 17.7K ({d})\n", .{PROMPT_17K});
    }

    // Part 2: End-to-end `engine_entry` greedy token equality (drafting vs `no_drafts=true`)
    // across EVERY dense->sparse switch start (2044..2051) AND at 17.7K (17,725 tokens).
    // The MTP head holds one token less than the prompt: 2052 starts its draft chain at 2051 (#168).
    {
        const eng = qwen4.engine_entry.loadEngineV2();
        var e_info: qwen4.engine_entry.Info = .{};
        var e_v: qwen4.engine_entry.Verdict = .{};
        var eng_req = open_req;
        eng_req.max_concurrent = 1;
        const eh = eng.open.?(&eng_req, &e_info, &e_v) orelse {
            std.debug.print("[oq4e-114] engine open failed: {s}\n", .{e_v.whySlice()});
            return error.TestUnexpectedResult;
        };
        defer eng.close.?(eh);
        try std.testing.expect(e_v.isOk());
        try std.testing.expect(e_info.caps.drafts);

        const N_TOK: u32 = 12;
        const SyncCol = struct {
            mu: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            done: bool = false,
            reason: qwen4.engine_entry.Reason = .failed,
            drafted: u64 = 0,
            toks: [N_TOK]u32 = @splat(0),
            len: usize = 0,

            fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
                const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
                const t_io = std.Io.Threaded.global_single_threaded.io();
                st.mu.lockUncancelable(t_io);
                defer st.mu.unlock(t_io);
                switch (ev.kind) {
                    .tokens => for (ev.tokensSlice()) |tk| {
                        if (st.len < st.toks.len) {
                            st.toks[st.len] = tk;
                            st.len += 1;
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

        const starts = [_]usize{ 2044, 2045, 2046, 2047, 2048, 2049, 2050, 2051, 2052, PROMPT_17K };
        for (starts, 0..) |plen, si| {
            var cols: [2]SyncCol = .{ .{}, .{} };
            for (&cols, 0..) |*c, arm| {
                try std.testing.expect(eng.submit.?(eh, @intCast(3000 + si * 2 + arm), &.{
                    .prompt = qwen4.vtable.Span(u32).of(prompt_buf[0..plen]),
                    .max_tokens = N_TOK,
                    .no_drafts = (arm == 0),
                    .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
                }, .{ .ctx = @ptrCast(c), .event = SyncCol.onEvent }).isOk());
                c.mu.lockUncancelable(io);
                while (!c.done) c.cond.waitUncancelable(io, &c.mu);
                c.mu.unlock(io);
                try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c.reason);
                try std.testing.expectEqual(@as(usize, N_TOK), c.len);
            }
            try std.testing.expectEqual(@as(u64, 0), cols[0].drafted);
            try std.testing.expect(cols[1].drafted > 0);
            try std.testing.expectEqualSlices(u32, &cols[0].toks, &cols[1].toks);
        }
        std.debug.print("[oq4e-114] engine_entry E2E PASS across 2044..2052 switches + 17.7K ({d})\n", .{PROMPT_17K});
    }

    var after_ctx = try qs.Context.init(alloc);
    const rt_after = after_ctx.dev.runtimeCompileCount();
    after_ctx.deinit();
    try std.testing.expectEqual(rt_before, rt_after);
}

/// Opens the synthetic oQ4e pack in `dir` with one slot and a drafting depth of 4.
fn openOq4eMtp(vt: qwen4.vtable.QsModelVtable, model_dir: []const u8, cfg_json: []const u8, context: u32) !*anyopaque {
    const Ctx = struct {
        var ctx: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&ctx), .log = noopLog, .wake = noopWake };
    };
    var info: qwen4.vtable.QsModelInfo = .{};
    var ov: qwen4.vtable.Verdict = .{};
    return vt.open.?(&.{
        .model_dir = qwen4.vtable.Str.of(model_dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = context,
        .max_concurrent = 1,
        .memory_budget = 16 * 1024 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":2048}"),
        .host = &Ctx.host,
    }, &info, &ov) orelse {
        std.debug.print("vtable open failed: {s}\n", .{ov.whySlice()});
        return error.TestUnexpectedResult;
    };
}

/// Allocates a slot and prefills `prompt` into it.
fn prefillSlot(vt: qwen4.vtable.QsModelVtable, h: *anyopaque, prompt: []const u32) !u64 {
    var slot: u64 = 99;
    var cached: u32 = 0;
    const hint: qwen4.vtable.CacheHint = .{};
    try std.testing.expect(vt.alloc_slot.?(h, 1, qwen4.vtable.Span(u32).of(prompt), &hint, &slot, &cached).isOk());
    var logits: [VOCAB]f32 = undefined;
    var logits_len: usize = 0;
    var pos: usize = 0;
    while (pos < prompt.len) {
        const n = @min(prompt.len - pos, 2048);
        const last = pos + n == prompt.len;
        try std.testing.expect(vt.prefill.?(h, slot, qwen4.vtable.Span(u32).of(prompt[pos..][0..n]), @intCast(pos), last, if (last) &logits else null, if (last) VOCAB else 0, &logits_len).isOk());
        pos += n;
    }
    return slot;
}

test "qwen4 GPU: a refused tree step on oQ4e leaves the slot usable" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const ok_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!ok_nax) return error.SkipZigTest;

    const prev_depth = SavedEnv.save("MLX_SERVE_QWEN4_MTP_DEPTH");
    defer prev_depth.restore();
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "4", 1);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);

    const vt = qwen4.vtable.loadVtableV3();
    const h = try openOq4eMtp(vt, model_dir, cfg_json, 4096);
    defer vt.close.?(h);
    var prompt: [32]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 17 + 11) % VOCAB);
    const slot = try prefillSlot(vt, h, &prompt);
    defer vt.free_slot.?(h, slot, 0, 0);
    const sl: u32 = @intCast(slot);

    // oQ4e has no kernels for a branching tree.
    const branching = try qwen4.spec_tree.SpecTree.fromNodes(&.{ 90, 17, 31 }, &.{ -1, 0, 0 });
    var picks: [3]u32 = undefined;
    var rows: [3]?[]const f32 = @splat(null);
    var vals: [6]f32 = undefined;
    var ids: [6]i32 = undefined;
    const Code = qwen4.vtable.Verdict.Code;
    try std.testing.expectEqual(Code.unsupported, qwen4.vtable.verifySpeculativeTree(h, sl, &branching, &picks).code);
    try std.testing.expect(qwen4.vtable.slotPositionSnapshotForTest(h, sl).usable);
    try std.testing.expectEqual(Code.unsupported, qwen4.vtable.verifySpeculativeTreeLogits(h, sl, &branching, &rows).code);
    try std.testing.expect(qwen4.vtable.slotPositionSnapshotForTest(h, sl).usable);
    try std.testing.expectEqual(Code.unsupported, qwen4.vtable.verifySpeculativeTreeTopK(h, sl, &branching, 2, &vals, &ids).code);
    try std.testing.expect(qwen4.vtable.slotPositionSnapshotForTest(h, sl).usable);

    // Without a DFlash2 selector there is no next tree, so nothing is committed either.
    const line = try qwen4.spec_tree.SpecTree.fromLinearChain(90, &.{ 17, 31 });
    try std.testing.expect(qwen4.vtable.verifySpeculativeTree(h, sl, &line, &picks).isOk());
    var next: qwen4.spec_tree.SpecTree = undefined;
    try std.testing.expect(!qwen4.vtable.commitAndDraftNextTree(h, sl, 1, &.{ 90, 17 }, &.{ 0, 1 }, 5, 2, &.{}, &next).isOk());
    const kept = qwen4.vtable.slotPositionSnapshotForTest(h, sl);
    try std.testing.expect(kept.usable);
    try std.testing.expectEqual(@as(u32, prompt.len), kept.seq_len);
    try std.testing.expectEqual(@as(?u32, prompt.len), kept.kv_pos);

    // The verified round is still there to commit, and decode goes on.
    try std.testing.expect(qwen4.vtable.commitSpeculative(h, sl, 1, &.{ 90, 17 }).isOk());
    var row: ?[]const f32 = null;
    try std.testing.expect(qwen4.vtable.decodeStepSlice(h, sl, 5, &row).isOk());
}

test "qwen4 GPU: an oQ4e check step past 64K has the bits of plain decode" {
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
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "4", 1);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);

    // The step starts below the split select's first block count and ends above it, and its rows see
    // different block counts.
    const kv = turbonax_qsa.SELECT_SPLIT_MIN_NB * 4 - 5;
    const prompt = try alloc.alloc(u32, kv);
    defer alloc.free(prompt);
    for (prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 13) % VOCAB);

    const vt = qwen4.vtable.loadVtableV3();
    const h = try openOq4eMtp(vt, model_dir, cfg_json, kv + 64);
    defer vt.close.?(h);
    const slot = try prefillSlot(vt, h, prompt);
    defer vt.free_slot.?(h, slot, 0, 0);
    const sl: u32 = @intCast(slot);

    // The check step is read-only, so plain decode can then run on the same slot. The second round
    // starts above the first block count.
    const toks = [_]u32{ 90, 17, 31, 47, 61, 79, 97, 113 };
    for (0..2) |round| {
        var checked: [toks.len]?[]const f32 = @splat(null);
        try std.testing.expect(qwen4.vtable.verifyLinearSlice(h, sl, toks[0], qwen4.vtable.Span(u32).of(toks[1..]), &checked).isOk());
        var copy: [toks.len][VOCAB]f32 = undefined;
        for (&copy, checked) |*c, r| @memcpy(c, r.?[0..VOCAB]);
        for (toks, &copy, 0..) |tok, *want, ri| {
            errdefer std.debug.print("round {d}, row {d}\n", .{ round, ri });
            var row: ?[]const f32 = null;
            try std.testing.expect(qwen4.vtable.decodeStepSlice(h, sl, tok, &row).isOk());
            try std.testing.expectEqualSlices(u32, @ptrCast(row.?[0..VOCAB]), @ptrCast(want));
        }
    }

    var after_ctx = try qs.Context.init(alloc);
    defer after_ctx.deinit();
    try std.testing.expectEqual(rt_before, after_ctx.dev.runtimeCompileCount());
}

test "qwen4 #168 GPU E2E: a sparse slot rewound to 0 drafts and decodes like a slot that was never used" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var probe_ctx = qs.Context.init(alloc) catch return error.SkipZigTest;
    const has_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    const prev_depth = SavedEnv.save("MLX_SERVE_QWEN4_MTP_DEPTH");
    defer prev_depth.restore();
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "4", 1);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopLog, .wake = noopWake };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir_path),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = 3072,
        .max_concurrent = 3,
        .memory_budget = 16 * 1024 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":2048}"),
        .host = &host,
    };
    const vt = qwen4.vtable.loadVtableV3();
    var info: qwen4.vtable.QsModelInfo = .{};
    var ov: qwen4.vtable.Verdict = .{};
    const h = vt.open.?(&open_req, &info, &ov) orelse {
        std.debug.print("[oq4e-168] open failed: {s}\n", .{ov.whySlice()});
        return error.TestUnexpectedResult;
    };
    defer vt.close.?(h);

    const Run = struct {
        vt: qwen4.vtable.QsModelVtable,
        h: *anyopaque,

        const Round = struct { drafts: [4]u32 = @splat(0), argmax: [5]u32 = @splat(0) };

        fn prefill(self: @This(), slot: u64, tokens: []const u32) !void {
            var logits: [VOCAB]f32 = undefined;
            var len: usize = 0;
            var pos: usize = 0;
            while (pos < tokens.len) {
                const n = @min(tokens.len - pos, 2048);
                const last = pos + n == tokens.len;
                try std.testing.expect(self.vt.prefill.?(self.h, slot, qwen4.vtable.Span(u32).of(tokens[pos..][0..n]), @intCast(pos), last, if (last) &logits else null, if (last) VOCAB else 0, &len).isOk());
                pos += n;
            }
        }

        fn draft(self: @This(), slot: u64) !Round {
            var r: Round = .{};
            var n: u32 = 0;
            try std.testing.expect(qwen4.vtable.runGreedySpeculativeRound(self.h, @intCast(slot), ROOT, 4, &r.drafts, &r.argmax, &n).isOk());
            try std.testing.expectEqual(@as(u32, 4), n);
            return r;
        }

        fn decode(self: @This(), slot: u64, token: u32) ![VOCAB]f32 {
            var row: ?[]const f32 = null;
            try std.testing.expect(qwen4.vtable.decodeStepSlice(self.h, @intCast(slot), token, &row).isOk());
            return row.?[0..VOCAB].*;
        }

        const ROOT: u32 = 42;
    };
    const run: Run = .{ .vt = vt, .h = h };

    var old_prompt: [2060]u32 = undefined;
    for (&old_prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 13) % VOCAB);
    var new_prompt: [2060]u32 = undefined;
    for (&new_prompt, 0..) |*t, i| t.* = @intCast((i * 29 + 5) % VOCAB);

    // One reused slot and, for each prompt length, a slot that no earlier step has touched.
    var slots: [3]u64 = undefined;
    const hint: qwen4.vtable.CacheHint = .{};
    for (&slots, 0..) |*s, i| {
        var cached: u32 = 0;
        try std.testing.expect(vt.alloc_slot.?(h, @intCast(1 + i), qwen4.vtable.Span(u32).of(&old_prompt), &hint, s, &cached).isOk());
    }
    defer for (slots) |s| vt.free_slot.?(h, s, 0, 0);
    const reused = slots[0];

    for ([_]usize{ 2060, 64 }, slots[1..]) |len, unused| {
        // Fill the sparse attention pools, their tails and the draft overlay, and commit a round.
        try run.prefill(reused, &old_prompt);
        const old = try run.draft(reused);
        const old_commit = [_]u32{Run.ROOT} ++ old.drafts[0..2].*;
        try std.testing.expect(qwen4.vtable.commitSpeculative(h, @intCast(reused), 2, &old_commit).isOk());
        try std.testing.expect(vt.rewind_slot.?(h, reused, 0).isOk());

        try run.prefill(reused, new_prompt[0..len]);
        try run.prefill(unused, new_prompt[0..len]);
        const got = try run.draft(reused);
        try std.testing.expectEqual(try run.draft(unused), got);

        // The check step of the reused slot against plain decode of the same tokens.
        const seq = [_]u32{Run.ROOT} ++ got.drafts;
        try std.testing.expect(qwen4.vtable.commitSpeculative(h, @intCast(reused), 4, &seq).isOk());
        for (seq, got.argmax) |token, want| {
            const row = try run.decode(unused, token);
            try std.testing.expectEqual(std.mem.findMax(f32, &row), want);
        }
        const plain = try run.decode(unused, 211);
        const after = try run.decode(reused, 211);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&plain), std.mem.asBytes(&after));
        try std.testing.expect(vt.rewind_slot.?(h, reused, 0).isOk());
    }
}

test "qwen4 (#114) GPU: ScoreDecodeExtra same-step completed block selection and 0-ULP logits" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const has_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    // Part A: Direct `qsa_ids` readback at kv_pos=8194 (nb_cached=2048, tail_len=2, m=8, n_new=2):
    //   - Row 0 (pos 8194): vb=2048 -> block 2048 NOT completed -> MUST NOT select 2048 or 2049.
    //   - Rows 1..4 (pos 8195..8198): row 1 completes block 2048 -> vb=2049 -> MUST select 2048 (and not 2049).
    //   - Rows 5..7 (pos 8199..8201): row 5 completes block 2049 -> vb=2050 -> MUST select BOTH 2048 and 2049.
    //   - Every row's 512 selected block IDs MUST match 8 sequential M=1 plain decode steps bit-for-bit.
    {
        var ctx = try qs.Context.init(alloc);
        defer ctx.deinit();
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        const KV_POS: u32 = 8194;
        const NB_HIST: u32 = 2048;
        const TAIL_LEN: u32 = 2;
        const M: u32 = 8;
        const N_NEW: u32 = 2;
        const RATIO: u32 = 4;
        const TOPK_BLK: u32 = 512;

        const q_idx = try arena.allocTensor(&.{ 1, 4, @intCast(M), 128 }, .bfloat16);
        const q_plain_rows = try arena.allocTensor(&.{ @intCast(M), 4, 1, 128 }, .bfloat16);
        const hist_pool = try arena.allocTensor(&.{ 1, @intCast(NB_HIST), 128 }, .bfloat16);
        const hist_tail = try arena.allocTensor(&.{ 1, @intCast(TAIL_LEN), 128 }, .bfloat16);
        const cand_kraw = try arena.allocTensor(&.{ 1, @intCast(M), 128 }, .bfloat16);
        const knorm = try arena.allocTensor(&.{128}, .bfloat16);
        const gids = try arena.allocTensor(&.{@intCast(N_NEW * M * RATIO)}, .int32);
        const vflags = try arena.allocTensor(&.{@intCast(N_NEW * M)}, .int32);
        const ver_scores = try arena.allocTensor(&.{ 1, @intCast(M), @intCast(NB_HIST + N_NEW) }, .float32);
        const ver_ids = try arena.allocTensor(&.{ 1, @intCast(M), @intCast(TOPK_BLK) }, .int32);

        // Historical blocks 0..2047 all 0.0 -> score 0.0; completing blocks 2048 & 2049 have
        // strong positive indexer scores (> 0.0) so later rows MUST select them in top-512.
        @memset(hist_pool.hostSlice(u16).?, qs.f32ToBf16(0.0));
        @memset(hist_tail.hostSlice(u16).?, qs.f32ToBf16(2.0));
        @memset(cand_kraw.hostSlice(u16).?, qs.f32ToBf16(2.0));
        @memset(knorm.hostSlice(u16).?, qs.f32ToBf16(1.0));
        const qi_s = q_idx.hostSlice(u16).?;
        const qp_s = q_plain_rows.hostSlice(u16).?;
        for (0..M) |ri| {
            for (0..4) |hi| {
                for (0..128) |di| {
                    const v = qs.f32ToBf16(0.5 + 0.125 * @as(f32, @floatFromInt((ri * 7 + hi * 3 + di) % 8)));
                    qi_s[(hi * M + ri) * 128 + di] = v;
                    qp_s[(ri * 4 + hi) * 128 + di] = v;
                }
            }
        }
        qwen4.drafter_mtp.fillLinearScoreExtraTables(gids.hostSlice(i32).?, vflags.hostSlice(i32).?, M, TAIL_LEN, N_NEW, RATIO);

        // Plain M=1 sequential reference state & outputs.
        const plain_pool = try arena.allocTensor(&.{ @intCast(NB_HIST + N_NEW), 128 }, .bfloat16);
        const plain_tail = try arena.allocTensor(&.{ @intCast(RATIO), 128 }, .bfloat16);
        @memset(plain_pool.hostSlice(u16).?, qs.f32ToBf16(0.0));
        @memset(plain_tail.hostSlice(u16).?, qs.f32ToBf16(0.0));
        @memcpy(plain_tail.hostSlice(u16).?[0 .. TAIL_LEN * 128], hist_tail.hostSlice(u16).?);
        const plain_scores = try arena.allocTensor(&.{ 1, 1, @intCast(NB_HIST + N_NEW) }, .float32);
        const plain_ids_all = try arena.allocTensor(&.{ @intCast(M), @intCast(TOPK_BLK) }, .int32);
        const plain_offs = try arena.allocTensor(&.{@intCast(N_NEW)}, .int32);
        plain_offs.hostSlice(i32).?[0] = @intCast(NB_HIST * RATIO);
        plain_offs.hostSlice(i32).?[1] = @intCast((NB_HIST + 1) * RATIO);

        var plain_cfg: qwen4.config.Config = .{};
        plain_cfg.qsa = .{ .n_heads = 4, .head_dim = 128, .budget = 2048, .compress_ratio = RATIO };
        const sc_base = arena.offset;

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginComputeConcurrent();
            // 1. Batched linear verify path (`encodeScoreDecodeExtra` + `encodeSelectPacked(q_offset=KV_POS)`).
            _ = try turbonax_qsa.encodeScoreDecodeExtra(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_idx,
                .pool = hist_pool,
                .tail = hist_tail,
                .kraw = cand_kraw,
                .knorm = knorm,
                .gids = gids,
                .vflags = vflags,
                .out = ver_scores,
                .nb_hist = NB_HIST,
                .n_extra = N_NEW,
                .ratio = RATIO,
                .n_htail = TAIL_LEN,
                .rope_dims = 64,
                .abs_blk0 = NB_HIST * RATIO,
                .rope_theta = plain_cfg.rope_theta,
                .eps = plain_cfg.rms_norm_eps,
            });
            enc.memoryBarrierBuffers();
            _ = try turbonax_qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = ver_scores,
                .ids = ver_ids,
                .q_offset = KV_POS,
                .ratio = RATIO,
                .policy = .f32_t512_k512_d11,
            });
            enc.memoryBarrierBuffers();

            // 2. Sequential M=1 plain decode reference (`r = 0..7`).
            var nb_plain: u32 = NB_HIST;
            var tlen_plain: u32 = TAIL_LEN;
            var off_idx: usize = 0;
            var sc = qwen4.drafter_mtp.ScratchCursor.fromArenaAt(&arena, sc_base);
            for (0..M) |ri| {
                const kraw_adv = if (ri == 0) cand_kraw else try cand_kraw.advanceBytes(ri * 128 * 2);
                var kraw_r = try qs.Tensor.initContiguous(kraw_adv.mtlBuf(), kraw_adv.byteOffset(), kraw_adv.hostPtr(), &.{ 1, 128 }, .bfloat16);
                kraw_r.owner = kraw_adv.owner;
                const will_blk = (tlen_plain + 1) >= RATIO;
                const off_r: ?qs.Tensor = if (will_blk) blk_o: {
                    const oa = if (off_idx == 0) plain_offs else try plain_offs.advanceBytes(off_idx * 4);
                    var ov = try qs.Tensor.initContiguous(oa.mtlBuf(), oa.byteOffset(), oa.hostPtr(), &.{1}, .int32);
                    ov.owner = oa.owner;
                    off_idx += 1;
                    break :blk_o ov;
                } else null;
                try qwen4.drafter_mtp.encodeQsaAppendRawKeys(
                    ctx.dev,
                    qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                    &enc,
                    &sc,
                    knorm,
                    kraw_r,
                    plain_pool,
                    plain_tail,
                    &nb_plain,
                    &tlen_plain,
                    1,
                    0,
                    plain_cfg,
                    off_r,
                );
                enc.memoryBarrierBuffers();

                const q_adv = if (ri == 0) q_plain_rows else try q_plain_rows.advanceBytes(ri * 4 * 128 * 2);
                var q_r = try qs.Tensor.initContiguous(q_adv.mtlBuf(), q_adv.byteOffset(), q_adv.hostPtr(), &.{ 1, 4, 1, 128 }, .bfloat16);
                q_r.owner = q_adv.owner;
                var pool_r = try qs.Tensor.initContiguous(plain_pool.mtlBuf(), plain_pool.byteOffset(), plain_pool.hostPtr(), &.{ 1, @intCast(nb_plain), 128 }, .bfloat16);
                pool_r.owner = plain_pool.owner;
                var sc_r = try qs.Tensor.initContiguous(plain_scores.mtlBuf(), plain_scores.byteOffset(), plain_scores.hostPtr(), &.{ 1, 1, @intCast(nb_plain) }, .float32);
                sc_r.owner = plain_scores.owner;
                _ = try turbonax_qsa.encodeScoreDecode(ctx.dev, &ctx.pipelines, &enc, .{
                    .q = q_r,
                    .pool = pool_r,
                    .out = sc_r,
                });
                enc.memoryBarrierBuffers();

                const id_adv = if (ri == 0) plain_ids_all else try plain_ids_all.advanceBytes(ri * TOPK_BLK * 4);
                var ids_r = try qs.Tensor.initContiguous(id_adv.mtlBuf(), id_adv.byteOffset(), id_adv.hostPtr(), &.{ 1, 1, @intCast(TOPK_BLK) }, .int32);
                ids_r.owner = id_adv.owner;
                _ = try turbonax_qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
                    .scores = sc_r,
                    .ids = ids_r,
                    .q_offset = @intCast(KV_POS + @as(u32, @intCast(ri))),
                    .ratio = RATIO,
                    .policy = .f32_t512_k512_d11,
                });
                enc.memoryBarrierBuffers();
                sc.rewind(sc_base);
            }
            enc.end();
            _ = try cb.commitAndWait();
        }

        const containsBlk = struct {
            fn has(slice: []const i32, blk_id: i32) bool {
                for (slice) |x| if (x == blk_id) return true;
                return false;
            }
        }.has;

        const v_all = ver_ids.hostSlice(i32).?;
        const p_all = plain_ids_all.hostSlice(i32).?;
        for (0..M) |ri| {
            const v_row = v_all[ri * TOPK_BLK .. (ri + 1) * TOPK_BLK];
            const p_row = p_all[ri * TOPK_BLK .. (ri + 1) * TOPK_BLK];
            try std.testing.expectEqualSlices(i32, p_row, v_row);
            try std.testing.expectEqual(ri >= 1, containsBlk(v_row, @intCast(NB_HIST)));
            try std.testing.expectEqual(ri >= 5, containsBlk(v_row, @intCast(NB_HIST + 1)));
        }
        std.debug.print("[oq4e-114] Part A PASS: ScoreDecodeExtra+SelectPacked qsa_ids bit-equal to M=1 (blk 2048 selected rows 1..7, blk 2049 selected rows 5..7)\n", .{});
    }

    // Part B: Full 4-layer model `verifyLinearChain(m=8)` vs 8x sequential `M=1` `runForwardStep`
    // at kv_pos=8194 with historical pool zeroed (blocks 0..511 = +1.0, 512..2047 = 0.0, tail = +32.0)
    // so block 2048 completed at row 1 enters top-512 for rows 1..7 (and NOT row 0):
    //   1. 0-ULP bit-equal logits across all 8 rows vs 8x sequential M=1 decode.
    //   2. Causal sensitivity: zeroing `qsa_k_raw_tails[0]` leaves row 0 logits 0-ULP unchanged while
    //      changing rows 1..7 logits (proving `DecodePartsBatched` genuinely read completed block 2048).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try buildOq4eMtpPack(alloc, io, tmp.dir);
        defer alloc.free(cfg_json);
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);

        const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);
        var refusal: qwen4.model_weights.Refusal = .{};
        var exec = try qwen4.metal_executor.MetalExecutor.initWithSuppressMask(
            alloc,
            dir_path,
            cfg,
            .oq4e,
            8400,
            2048,
            2,
            0,
            null,
            null,
            null,
            &refusal,
        );
        defer exec.deinit();

        const KV_POS: usize = 8194;
        const prompt_buf = try alloc.alloc(u32, KV_POS);
        defer alloc.free(prompt_buf);
        for (prompt_buf, 0..) |*t, i| t.* = @intCast((i * 19 + 13) % VOCAB);

        const ple_nh = try qwen4.ple_hash.NgramHash.init(
            cfg.vocab_size,
            cfg.ple.ngram_size,
            cfg.ple.heads_per_ngram,
            cfg.ple.ngram_vocab_size_base,
            cfg.ple.divisible_by,
            cfg.ple.seed,
            0,
            cfg.ngram_eos,
        );
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        for ([_]u32{ 0, 1 }) |slot| {
            var pos: usize = 0;
            while (pos < KV_POS) {
                const take = @min(@as(usize, 2048), KV_POS - pos);
                _ = try exec.runForwardStep(slot, prompt_buf[pos .. pos + take], .prefill, pos + take == KV_POS, &ple_nh, &tel);
                pos += take;
            }
            try std.testing.expectEqual(@as(u32, KV_POS), exec.slot_states[slot].kv_pos);
            try std.testing.expectEqual(@as(u32, 2048), exec.slot_states[slot].qsa_nb_cached[0]);
            try std.testing.expectEqual(@as(u32, 2), exec.slot_states[slot].qsa_k_tail_lens[0]);
        }

        // Shape the historical QSA key pool identically on both slots: blocks 0..511 = +0.5,
        // blocks 512..2047 = 0.0, and tail = +32.0 so block 2048 completed by row 1 beats blocks
        // 0..511 and enters top-512 on rows 1..7 (and is invisible to row 0).
        for ([_]u32{ 0, 1 }) |slot| {
            const pool_u16 = exec.slot_states[slot].qsa_k_pools[0].hostSlice(u16).?;
            @memset(pool_u16[0 .. 512 * 128], qs.f32ToBf16(0.5));
            @memset(pool_u16[512 * 128 .. 2048 * 128], qs.f32ToBf16(0.0));
            const tail_u16 = exec.slot_states[slot].qsa_k_raw_tails[0].hostSlice(u16).?;
            @memset(tail_u16[0 .. 2 * 128], qs.f32ToBf16(32.0));
        }

        const seq = [_]u32{ 90, 91, 92, 93, 94, 95, 96, 97 };
        _ = try exec.verifyLinearChain(0, seq[0], seq[1..8], &ple_nh, &tel);
        const ver_sl_a = exec.slot_states[0].logits_f32.hostSlice(f32).?;
        var ver_logits_a: [8][VOCAB]f32 = undefined;
        for (0..8) |ri| @memcpy(&ver_logits_a[ri], ver_sl_a[ri * VOCAB .. (ri + 1) * VOCAB]);

        for (0..8) |ri| {
            _ = try exec.runForwardStep(1, &.{seq[ri]}, .decode_batch, true, &ple_nh, &tel);
            const pl = exec.slot_states[1].logits_f32.hostSlice(f32).?[0..VOCAB];
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(pl), std.mem.sliceAsBytes(&ver_logits_a[ri]));
        }

        // Causal sensitivity check: zero `qsa_k_raw_tails[0]` on slot 0 (still at kv_pos=8194) so
        // block 2048's indexer score drops below blocks 0..511; row 0 MUST stay 0-ULP identical,
        // while later rows (1..7) MUST change because block 2048 left their top-512.
        const tail0_u16 = exec.slot_states[0].qsa_k_raw_tails[0].hostSlice(u16).?;
        @memset(tail0_u16[0 .. 2 * 128], qs.f32ToBf16(0.0));
        _ = try exec.verifyLinearChain(0, seq[0], seq[1..8], &ple_nh, &tel);
        const ver_sl_b = exec.slot_states[0].logits_f32.hostSlice(f32).?;
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&ver_logits_a[0]), std.mem.sliceAsBytes(ver_sl_b[0..VOCAB]));
        var later_changed = false;
        for (1..8) |ri| {
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(&ver_logits_a[ri]), std.mem.sliceAsBytes(ver_sl_b[ri * VOCAB .. (ri + 1) * VOCAB]))) {
                later_changed = true;
                break;
            }
        }
        try std.testing.expect(later_changed);
        std.debug.print("[oq4e-114] Part B PASS: 4-layer verifyLinearChain(m=8) 0-ULP vs 8x M=1 with completed block 2048 selected (row 0 invariant, rows 1..7 causally sensitive)\n", .{});
    }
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
    try std.testing.expect(exec.weights.layers[0].attn == .linear);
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
                    ex.fcCache(),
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
            exec.fcCtx(),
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
                exec.fcCtx(),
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
                    exec.fcCache(),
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

// Edges of the serving rules (#208).

const EDGE_TEXT = 72;

/// One greedy request.
const EdgeRequest = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = false,
    reason: qwen4.engine_entry.Reason = .failed,
    drafted: u64 = 0,
    accepted: u64 = 0,
    toks: [EDGE_TEXT]u32 = @splat(0),
    len: usize = 0,

    fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
        const st: *EdgeRequest = @ptrCast(@alignCast(ctx_ptr));
        const io = std.Io.Threaded.global_single_threaded.io();
        st.mu.lockUncancelable(io);
        defer st.mu.unlock(io);
        switch (ev.kind) {
            .tokens => for (ev.tokensSlice()) |tk| {
                if (st.len < st.toks.len) {
                    st.toks[st.len] = tk;
                    st.len += 1;
                }
            },
            .finished => {
                st.done = true;
                st.reason = ev.reason;
                if (ev.has_stats != 0) {
                    st.drafted = ev.stats.drafted;
                    st.accepted = ev.stats.accepted;
                }
                st.cond.broadcast(io);
            },
            else => {},
        }
        return .go;
    }

    fn run(self: *EdgeRequest, eng: qwen4.engine_entry.Engine, eh: *anyopaque, id: u64, prompt: []const u32, drafts: bool) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.* = .{};
        try std.testing.expect(eng.submit.?(eh, id, &.{
            .prompt = qwen4.vtable.Span(u32).of(prompt),
            .max_tokens = EDGE_TEXT,
            .no_drafts = !drafts,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(self), .event = onEvent }).isOk());
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        while (!self.done) self.cond.waitUncancelable(io, &self.mu);
    }
};

/// Cancels a request between the check and the commit of one of its draft rounds.
const EdgeCancel = struct {
    eng: qwen4.engine_entry.Engine,
    eh: *anyopaque,
    at_round: u32 = 0,
    rounds: u32 = 0,

    fn beforeCommit(ctx_ptr: ?*anyopaque, id: u64) void {
        const self: *EdgeCancel = @ptrCast(@alignCast(ctx_ptr.?));
        self.rounds += 1;
        if (self.rounds == self.at_round) self.eng.cancel.?(self.eh, id);
    }
};

/// The text without drafts, with drafts, and with drafts in a slot in which another request was cancelled in a draft
/// round. With chunks of 64 the last step of the prompt has `(length - 1) % 64` rows.
fn expectEdgeTexts(eng: qwen4.engine_entry.Engine, eh: *anyopaque, vocab: u32, label: []const u8) !void {
    var prompt: [4096]u32 = undefined;
    var other: [2100]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 13) % vocab);
    for (&other, 0..) |*t, i| t.* = @intCast((i * 23 + 5) % vocab);
    var cancel: EdgeCancel = .{ .eng = eng, .eh = eh };
    qwen4.engine_entry.setTestBeforeCommitHook(eh, EdgeCancel.beforeCommit, @ptrCast(&cancel));
    defer qwen4.engine_entry.setTestBeforeCommitHook(eh, null, null);

    var wrong: usize = 0;
    var id: u64 = 1;
    // Tails of 9 to 16 rows below 800, then starts from which the text runs over 800, 1024, 2048, 2052 and 4096.
    const starts = [_]usize{ 714, 715, 716, 717, 718, 719, 720, 721, 778, 785, 970, 973, 976, 1994, 1997, 2000, 2001, 4042, 4048 };
    for (starts, 0..) |plen, i| {
        var plain: EdgeRequest = .{};
        try plain.run(eng, eh, id, prompt[0..plen], false);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, plain.reason);
        var drafted: EdgeRequest = .{};
        try drafted.run(eng, eh, id + 1, prompt[0..plen], true);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, drafted.reason);
        try std.testing.expect(drafted.drafted > 0);

        cancel.rounds = 0;
        cancel.at_round = @intCast(1 + i % 3);
        var stopped: EdgeRequest = .{};
        try stopped.run(eng, eh, id + 2, other[0 .. other.len - i], true);
        cancel.at_round = 0;
        try std.testing.expectEqual(qwen4.engine_entry.Reason.cancelled, stopped.reason);
        var again: EdgeRequest = .{};
        try again.run(eng, eh, id + 3, prompt[0..plen], true);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, again.reason);
        id += 4;

        const same = std.mem.eql(u32, &plain.toks, &drafted.toks);
        const same_again = std.mem.eql(u32, &plain.toks, &again.toks);
        wrong += @intFromBool(!same) + @as(usize, @intFromBool(!same_again));
        std.debug.print("[edges] {s} prompt {d} (last step {d} rows): text {x:0>16}, {d} of {d} drafts accepted, with drafts {s}, after a cancelled request {s}\n", .{
            label, plen, (plen - 1) % 64, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(&plain.toks)), drafted.accepted, drafted.drafted,
            if (same) "same" else "DIFFERENT", if (same_again) "same" else "DIFFERENT",
        });
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

fn withOq4eEdgePack(body: *const fn (model_dir: []const u8, cfg_json: []const u8) anyerror!void) !void {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const ok_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!ok_nax) return error.SkipZigTest;

    const depth = SavedEnv.save("MLX_SERVE_QWEN4_MTP_DEPTH");
    defer depth.restore();
    const ladder = SavedEnv.save("MLX_SERVE_QWEN4_ROUND_LADDER");
    defer ladder.restore();
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "4", 1);
    _ = setenv("MLX_SERVE_QWEN4_ROUND_LADDER", "10;10,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000;10.5,10.5,11,11.5,12", 1);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);
    try body(model_dir, cfg_json);
}

test "edges: oQ4e text with drafts is the text without, over every kernel limit and in a used slot" {
    try withOq4eEdgePack(struct {
        fn body(model_dir: []const u8, cfg_json: []const u8) anyerror!void {
            var dummy: u8 = 0;
            const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy), .log = noopLog, .wake = noopWake };
            const eng = qwen4.engine_entry.loadEngineV2();
            var info: qwen4.engine_entry.Info = .{};
            var v: qwen4.engine_entry.Verdict = .{};
            const eh = eng.open.?(&.{
                .model_dir = qwen4.vtable.Str.of(model_dir),
                .model_type = qwen4.vtable.Str.of("qwen4_moe"),
                .config_json = qwen4.vtable.Str.of(cfg_json),
                .context = 4400,
                .max_concurrent = 1,
                .memory_budget = 16 * 1024 * 1024 * 1024,
                .settings_json = .{},
                .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":64}"),
                .host = &host,
            }, &info, &v) orelse {
                std.debug.print("open failed: {s}\n", .{v.whySlice()});
                return error.TestUnexpectedResult;
            };
            defer eng.close.?(eh);
            try std.testing.expect(info.caps.drafts);
            try expectEdgeTexts(eng, eh, VOCAB, "oq4e");
        }
    }.body);
}

test "edges: oQ4e check steps of 2 to 8 rows on both sides of every kernel limit" {
    try withOq4eEdgePack(struct {
        fn body(model_dir: []const u8, cfg_json: []const u8) anyerror!void {
            const vt = qwen4.vtable.loadVtableV3();
            const h = try openOq4eMtp(vt, model_dir, cfg_json, 8300);
            defer vt.close.?(h);
            const prompt = try std.testing.allocator.alloc(u32, 8192);
            defer std.testing.allocator.free(prompt);
            for (prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 13) % VOCAB);
            const toks = [_]u32{ 90, 17, 31, 47, 61, 79, 97, 113 };
            var wrong: usize = 0;
            var steps: usize = 0;
            for ([_]u32{ 1, 3, 8, 255, 256, 795, 797, 798, 799, 800, 1016, 1017, 1020, 1021, 1022, 1023, 1024, 1025, 2040, 2043, 2044, 2047, 2048, 2049, 2052, 2053, 4088, 4091, 4092, 4093, 4094, 4095, 4096, 8191, 8192 }) |kv| {
                const slot = try prefillSlot(vt, h, prompt[0..kv]);
                defer vt.free_slot.?(h, slot, 0, 0);
                const sl: u32 = @intCast(slot);
                // Check steps change nothing, so all of them and plain decode can use one slot.
                var got: [9][8][VOCAB]f32 = undefined;
                for (2..9) |n| {
                    var rows: [8]?[]const f32 = @splat(null);
                    const ok = qwen4.vtable.verifyLinearSlice(h, sl, toks[0], qwen4.vtable.Span(u32).of(toks[1..n]), &rows).isOk();
                    try std.testing.expectEqual(kv >= 2051 or kv + n < 2052, ok);
                    if (!ok) continue;
                    steps += 1;
                    for (got[n][0..n], rows[0..n]) |*g, r| @memcpy(g, r.?[0..VOCAB]);
                }
                for (toks, 0..) |tok, ri| {
                    var row: ?[]const f32 = null;
                    try std.testing.expect(qwen4.vtable.decodeStepSlice(h, sl, tok, &row).isOk());
                    for (@max(ri + 1, 2)..9) |n| {
                        if (!(kv >= 2051 or kv + n < 2052)) continue;
                        if (std.mem.eql(u8, std.mem.sliceAsBytes(row.?[0..VOCAB]), std.mem.asBytes(&got[n][ri]))) continue;
                        wrong += 1;
                        std.debug.print("[edges] oq4e, at {d} tokens, {d} rows: row {d} differs from plain decode\n", .{ kv, n, ri });
                    }
                }
            }
            std.debug.print("[edges] oq4e: {d} check steps, {d} wrong rows\n", .{ steps, wrong });
            try std.testing.expectEqual(@as(usize, 0), wrong);
        }
    }.body);
}

test "edges: oQ4e prompt sizes around every step size, then check and decode steps" {
    try withOq4eEdgePack(struct {
        fn body(model_dir: []const u8, cfg_json: []const u8) anyerror!void {
            const vt = qwen4.vtable.loadVtableV3();
            const h = try openOq4eMtp(vt, model_dir, cfg_json, 4200);
            defer vt.close.?(h);
            var prompt: [4096]u32 = undefined;
            for (&prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 13) % VOCAB);
            const toks = [_]u32{ 90, 17, 31, 47, 61, 79, 97, 113 };
            var wrong: usize = 0;
            for ([_]u32{ 17, 33, 62, 63, 64, 65, 66, 127, 128, 129, 130, 511, 512, 513, 514, 1024, 1025, 2047, 2048, 2049, 2050, 2052, 2053, 2114, 4096 }) |n| {
                const slot = try prefillSlot(vt, h, prompt[0..n]);
                defer vt.free_slot.?(h, slot, 0, 0);
                const sl: u32 = @intCast(slot);
                const drafts: usize = @min(qwen4.vtable.maxDraftAt(h, n), 7);
                const rows = drafts + 1;
                var checked: [8]?[]const f32 = @splat(null);
                var copy: [8][VOCAB]f32 = undefined;
                if (rows > 1) {
                    try std.testing.expect(qwen4.vtable.verifyLinearSlice(h, sl, toks[0], qwen4.vtable.Span(u32).of(toks[1..rows]), &checked).isOk());
                    for (copy[0..rows], checked[0..rows]) |*c, x| @memcpy(c, x.?[0..VOCAB]);
                }
                var sum: u64 = 0;
                for (toks, 0..) |tok, ri| {
                    var row: ?[]const f32 = null;
                    try std.testing.expect(qwen4.vtable.decodeStepSlice(h, sl, tok, &row).isOk());
                    const bytes = std.mem.sliceAsBytes(row.?[0..VOCAB]);
                    sum = std.hash.Wyhash.hash(sum, bytes);
                    for (row.?[0..VOCAB]) |x| try std.testing.expect(std.math.isFinite(x));
                    if (rows == 1 or ri >= rows or std.mem.eql(u8, bytes, std.mem.asBytes(&copy[ri]))) continue;
                    wrong += 1;
                    std.debug.print("[prompts] oq4e, {d} tokens: row {d} of {d} differs from plain decode\n", .{ n, ri, rows });
                }
                std.debug.print("[prompts] oq4e, {d} tokens: {x:0>16}\n", .{ n, sum });
            }
            try std.testing.expectEqual(@as(usize, 0), wrong);
        }
    }.body);
}

test "edges: oQ4e commits of partly accepted drafts over every kernel limit, in a slot that is used again" {
    try withOq4eEdgePack(struct {
        const ROUNDS = 60;

        fn body(model_dir: []const u8, cfg_json: []const u8) anyerror!void {
            const vt = qwen4.vtable.loadVtableV3();
            const h = try openOq4eMtp(vt, model_dir, cfg_json, 4600);
            defer vt.close.?(h);
            var prng = std.Random.DefaultPrng.init(0x208_3000);
            const r = prng.random();
            var prompt: [4085]u32 = undefined;
            for (&prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 13) % VOCAB);
            var wrong: usize = 0;
            var commits: usize = 0;
            var partial: usize = 0;
            var fused: usize = 0;
            var fused_checks: usize = 0;
            for ([_]u32{ 9, 760, 790, 985, 1010, 1990, 2020, 4060, 4085 }) |start| {
                var toks: [ROUNDS * 8]u32 = undefined;
                var hashes: [ROUNDS * 8]u64 = undefined;
                var best: [ROUNDS * 8]?u32 = @splat(null);
                var len: usize = 0;
                {
                    const slot = try prefillSlot(vt, h, prompt[0..start]);
                    defer vt.free_slot.?(h, slot, 0, 0);
                    const sl: u32 = @intCast(slot);
                    // The root and the drafts that the last commit made in the same command.
                    var next: [5]u32 = undefined;
                    var next_len: u32 = 0;
                    // True if that command also checked them; `picks` are then the best tokens after each row.
                    var checked = false;
                    var picks: [5]u32 = undefined;
                    for (0..ROUNDS + 1) |round| {
                        const kv: u32 = @intCast(start + len);
                        const most: u32 = if (next_len > 0) next_len else @min(qwen4.vtable.maxDraftAt(h, kv), 7);
                        var step: [8]u32 = undefined;
                        for (&step) |*t| t.* = r.uintLessThan(u32, VOCAB);
                        if (next_len > 0) @memcpy(step[0 .. next_len + 1], next[0 .. next_len + 1]);
                        next_len = 0;
                        if (most == 0) {
                            if (round == ROUNDS) break;
                            var row: ?[]const f32 = null;
                            try std.testing.expect(qwen4.vtable.decodeStepSlice(h, sl, step[0], &row).isOk());
                            toks[len] = step[0];
                            hashes[len] = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(row.?[0..VOCAB]));
                            len += 1;
                            continue;
                        }
                        const drafts = if (checked) most else 1 + r.uintLessThan(u32, most);
                        var rows: [8]?[]const f32 = @splat(null);
                        if (!checked) try std.testing.expect(qwen4.vtable.verifyLinearSlice(h, sl, step[0], qwen4.vtable.Span(u32).of(step[1 .. drafts + 1]), &rows).isOk());
                        if (round == ROUNDS) break; // the last round gets no commit, like a cancelled request
                        const accepted = r.uintAtMost(u32, drafts);
                        for (0..accepted + 1) |i| {
                            toks[len + i] = step[i];
                            if (checked) {
                                best[len + i] = picks[i];
                            } else hashes[len + i] = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(rows[i].?[0..VOCAB]));
                        }
                        len += accepted + 1;
                        checked = false;
                        const path = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
                        const cap: u32 = @min(qwen4.vtable.maxDraftAt(h, @intCast(start + len)), 4);
                        switch (round % 8) {
                            0, 1 => try std.testing.expect(qwen4.vtable.commitSpeculative(h, sl, accepted, step[0 .. accepted + 1]).isOk()),
                            // One command commits and drafts the next chain.
                            2, 3 => {
                                next[0] = r.uintLessThan(u32, VOCAB);
                                try std.testing.expect(qwen4.vtable.commitAndDraftNextMtp(h, sl, accepted, step[0 .. accepted + 1], path[0 .. accepted + 1], next[0], cap, next[1..][0..cap], &next_len).isOk());
                                fused += @intFromBool(next_len > 0);
                            },
                            // One command commits, drafts the next chain and checks it. It returns the best tokens, not the logits.
                            else => {
                                next[0] = r.uintLessThan(u32, VOCAB);
                                try std.testing.expect(qwen4.vtable.commitAndDraftVerifyNextMtp(h, sl, accepted, step[0 .. accepted + 1], path[0 .. accepted + 1], next[0], cap, next[1..][0..cap], &picks, &next_len).isOk());
                                checked = next_len > 0;
                                fused_checks += @intFromBool(checked);
                            },
                        }
                        commits += 1;
                        partial += @intFromBool(accepted < drafts);
                    }
                }
                // Plain decode of the same tokens, in the slot that was just used.
                const slot = try prefillSlot(vt, h, prompt[0..start]);
                defer vt.free_slot.?(h, slot, 0, 0);
                for (toks[0..len], hashes[0..len], best[0..len], 0..) |t, want, pick, i| {
                    var row: ?[]const f32 = null;
                    try std.testing.expect(qwen4.vtable.decodeStepSlice(h, @intCast(slot), t, &row).isOk());
                    const logits = row.?[0..VOCAB];
                    if (pick) |p| {
                        if (logits[p] == std.mem.max(f32, logits)) continue;
                    } else if (std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(logits)) == want) continue;
                    wrong += 1;
                    std.debug.print("[edges] oq4e, start {d}: the logits at {d} tokens differ from plain decode\n", .{ start, start + i });
                }
            }
            std.debug.print("[edges] oq4e: {d} commits, {d} partly accepted, {d} with the next draft in the same command, {d} with the next draft and its check, {d} wrong rows\n", .{ commits, partial, fused, fused_checks, wrong });
            try std.testing.expect(partial > 0 and fused > 0 and fused_checks > 0);
            try std.testing.expectEqual(@as(usize, 0), wrong);
        }
    }.body);
}

test "oQ4e perf-3: live copies_ms ladder calibration, .copy prompt-lookup E2E parity (0/partial/full accept, EOS, max_tokens), & rt_jit==0" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var probe_ctx = try qs.Context.init(alloc);
    const has_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    const rt_before = probe_ctx.dev.runtimeCompileCount();
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);

    defer _ = unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
    defer _ = unsetenv("MLX_SERVE_QWEN4_ROUND_LADDER");
    _ = unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
    _ = unsetenv("MLX_SERVE_QWEN4_ROUND_LADDER");

    var host_dummy: u8 = 0;
    const host: qwen4.vtable.Host = .{
        .ctx = @ptrCast(&host_dummy),
        .log = noopLog,
        .wake = noopWake,
    };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(model_dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = 4096,
        .max_concurrent = 1,
        .memory_budget = 16 * 1024 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":2048}"),
        .host = &host,
    };

    // 1. Live calibration via `calibrateMtpRounds` (NO env pin!) must produce finite `copies_ms[1..max_d] < +Inf`.
    //    Without these times the server never drafts, so a cached PLE table needs them too.
    for ([_][]const u8{
        "{\"route\":\"oq4e\",\"prefill_chunk\":2048,\"ple_mode\":\"resident\"}",
        "{\"route\":\"oq4e\",\"prefill_chunk\":2048,\"ple_mode\":\"cached\",\"ple_cache_mb\":1}",
    }) |options| {
        const vt = qwen4.vtable.loadVtableV3();
        var info: qwen4.vtable.QsModelInfo = .{};
        var ov: qwen4.vtable.Verdict = .{};
        var mode_req = open_req;
        mode_req.options_json = qwen4.vtable.Str.of(options);
        const mh = vt.open.?(&mode_req, &info, &ov) orelse {
            std.debug.print("[perf-3] vtable open failed: {s}\n", .{ov.whySlice()});
            return error.TestUnexpectedResult;
        };
        defer vt.close.?(mh);
        try std.testing.expect(ov.isOk());

        qwen4.vtable.calibrateMtpRounds(mh, 0);
        const lad = qwen4.vtable.mtpRoundLadderAt(mh, 0) orelse return error.TestUnexpectedResult;
        try std.testing.expect(std.math.isFinite(lad.plain) and lad.plain > 0.0);
        try std.testing.expectEqual(qwen4.metal_executor.MetalExecutor.OQ4E_MAX_DRAFTS, lad.block);
        const max_copy_d = qwen4.vtable.internalMaxCopyDraftTokens(mh);
        try std.testing.expectEqual(qwen4.spec_decode.MAX_DRAFT_TOKENS, max_copy_d);
        for (1..lad.block + 1) |k| {
            try std.testing.expect(std.math.isFinite(lad.drafts[k]) and lad.drafts[k] > 0.0);
        }
        for (lad.block + 1..max_copy_d + 1) |k| {
            try std.testing.expect(std.math.isInf(lad.drafts[k]));
        }
        // Decoupled copy ladder must time `k = 1..7` (`M = 2..8` verify rows, including 5..8 row kernels).
        for (1..max_copy_d + 1) |k| {
            try std.testing.expect(std.math.isFinite(lad.copies[k]) and lad.copies[k] > 0.0);
        }

        // Direct zero-draft-cost verify + commit (`.copy` GPU kernel sequence) across 0-accept,
        // partial-accept (2), and full-accept (4) must match plain decode at 0 ULP!
        var slot_id: u64 = 0;
        var cached: u32 = 0;
        const seed = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12 };
        const cache_opt: qwen4.vtable.CacheHint = .{};
        try std.testing.expect(vt.alloc_slot.?(mh, 1, qwen4.vtable.Span(u32).of(&seed), &cache_opt, &slot_id, &cached).isOk());
        var sl: u32 = @intCast(slot_id);
        const vocab_u32: u32 = @intCast(VOCAB);
        var pf_logits: ?[]const f32 = null;
        try std.testing.expect(qwen4.vtable.prefillSlice(mh, sl, &seed, true, &pf_logits).isOk());

        const argmaxF32 = struct {
            fn f(s: []const f32) u32 {
                var bi: usize = 0;
                var bv = s[0];
                for (s[1..], 1..) |v, i| {
                    if (v > bv) {
                        bv = v;
                        bi = i;
                    }
                }
                return @intCast(bi);
            }
        }.f;

        // Collect 8 plain decode tokens as exact oracle.
        var oracle_toks: [8]u32 = undefined;
        oracle_toks[0] = argmaxF32(pf_logits.?[0..VOCAB]);
        for (1..oracle_toks.len) |i| {
            var dl: ?[]const f32 = null;
            try std.testing.expect(qwen4.vtable.decodeStepSlice(mh, sl, oracle_toks[i - 1], &dl).isOk());
            oracle_toks[i] = argmaxF32(dl.?[0..VOCAB]);
        }
        vt.free_slot.?(mh, slot_id, 0, 0);

        // Replay the exact same 8 tokens via `.copy` (verifySpeculativeTree + commitSpeculativeTree,
        // ZERO MTP draft chain!) covering: round 0 = 0-accept, round 1 = partial-accept (2/4), round 2 = full-accept (4/4).
        try std.testing.expect(vt.alloc_slot.?(mh, 2, qwen4.vtable.Span(u32).of(&seed), &cache_opt, &slot_id, &cached).isOk());
        sl = @intCast(slot_id);
        try std.testing.expect(qwen4.vtable.prefillSlice(mh, sl, &seed, true, &pf_logits).isOk());
        try std.testing.expectEqual(oracle_toks[0], argmaxF32(pf_logits.?[0..VOCAB]));

        // Round 0: 0-accept (all 3 copied drafts wrong).
        {
            const wrong = [_]u32{ (oracle_toks[1] + 1) % vocab_u32, (oracle_toks[2] + 1) % vocab_u32, (oracle_toks[3] + 1) % vocab_u32 };
            const t0 = try qwen4.spec_tree.SpecTree.fromLinearChain(oracle_toks[0], &wrong);
            var am: [qwen4.spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
            try std.testing.expect(qwen4.vtable.verifySpeculativeTree(mh, sl, &t0, &am).isOk());
            try std.testing.expectEqual(oracle_toks[1], am[0]);
            try std.testing.expect(qwen4.vtable.commitSpeculativeTree(mh, sl, 0, &.{oracle_toks[0]}, &.{0}).isOk());
        }
        // Round 1: partial-accept (2 of 4 drafts match `oracle_toks[2..4]`, 3rd wrong).
        {
            const partial = [_]u32{ oracle_toks[2], oracle_toks[3], (oracle_toks[4] + 1) % vocab_u32, 7 };
            const t1 = try qwen4.spec_tree.SpecTree.fromLinearChain(oracle_toks[1], &partial);
            var am: [qwen4.spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
            try std.testing.expect(qwen4.vtable.verifySpeculativeTree(mh, sl, &t1, &am).isOk());
            try std.testing.expectEqual(oracle_toks[2], am[0]);
            try std.testing.expectEqual(oracle_toks[3], am[1]);
            try std.testing.expectEqual(oracle_toks[4], am[2]);
            try std.testing.expect(qwen4.vtable.commitSpeculativeTree(mh, sl, 2, &.{ oracle_toks[1], oracle_toks[2], oracle_toks[3] }, &.{ 0, 1, 2 }).isOk());
        }
        // Round 2: full-accept (3 of 3 drafts match `oracle_toks[5..8]`).
        {
            const full = [_]u32{ oracle_toks[5], oracle_toks[6], oracle_toks[7] };
            const t2 = try qwen4.spec_tree.SpecTree.fromLinearChain(oracle_toks[4], &full);
            var am: [qwen4.spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
            try std.testing.expect(qwen4.vtable.verifySpeculativeTree(mh, sl, &t2, &am).isOk());
            try std.testing.expectEqual(oracle_toks[5], am[0]);
            try std.testing.expectEqual(oracle_toks[6], am[1]);
            try std.testing.expectEqual(oracle_toks[7], am[2]);
            try std.testing.expect(qwen4.vtable.commitSpeculativeTree(mh, sl, 3, &.{ oracle_toks[4], oracle_toks[5], oracle_toks[6], oracle_toks[7] }, &.{ 0, 1, 2, 3 }).isOk());
        }
        vt.free_slot.?(mh, slot_id, 0, 0);
    }

    // 2. End-to-end `engine_entry` with `.copy`-favoring ladder (and live-calibrated ladder!):
    //    asserts bit-exact greedy parity vs `no_drafts = true`, EOS stopping, and `max_tokens` capping.
    {
        // Ladder where copies are cheap (`10.2..11.5ms`) and drafts are expensive (`500ms`),
        // so ANY suffix match fires `.copy` cleanly through `engine_entry`!
        _ = setenv(
            "MLX_SERVE_QWEN4_ROUND_LADDER",
            "10;10,10.2,10.4,10.6,10.8,11,11.2,11.4,11.6,11.8,12,12.2,12.4,12.6,12.8,13;500,500,500,500,500",
            1,
        );
        const eng = qwen4.engine_entry.loadEngineV2();
        var e_info: qwen4.engine_entry.Info = .{};
        var e_v: qwen4.engine_entry.Verdict = .{};
        const eh = eng.open.?(&open_req, &e_info, &e_v) orelse {
            std.debug.print("[perf-3] engine open failed: {s}\n", .{e_v.whySlice()});
            return error.TestUnexpectedResult;
        };
        defer eng.close.?(eh);
        try std.testing.expect(e_v.isOk());

        const SyncCol = struct {
            mu: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            done: bool = false,
            reason: qwen4.engine_entry.Reason = .failed,
            drafted: u64 = 0,
            toks: [32]u32 = @splat(0),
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

        // Guaranteed `.copy` firing test under V1 (`CopyRule.mtp_lookup`, `copy_min_suffix = 16`):
        // Prompt embeds `[100..116, 117..123]` (`opener_17` forces 17 tokens so 16 tokens `100..115`
        // are committed in `rs.lookup` with `tailAgreement() == 16 == STRONG_SUFFIX` and
        // `anchor = 116`, followed by 7 continuation tokens `117..123` exceeding MTP's
        // `OQ4E_MAX_DRAFTS = 4`).
        // Because `drafts_ms = 500ms >> plain_ms = 10ms`, `.draft` NEVER fires: `drafted >= 7` and
        // `lastCopyRoundsForTest >= 1` are ONLY possible via our real `.copy` GPU verify+commit path!
        const opener_17 = [_]u32{
            100, 101, 102, 103, 104, 105, 106, 107, 108,
            109, 110, 111, 112, 113, 114, 115, 116,
        };
        const p_copy = [_]u32{
            100, 101, 102, 103, 104, 105, 106, 107, 108,
            109, 110, 111, 112, 113, 114, 115, 116, 117,
            118, 119, 120, 121, 122, 123, 1,   2,   3,
            4,   5,   6,   7,   8,
        };
        var tg: qwen4.engine_entry.ToolGate = .{
            .opener = qwen4.vtable.Span(u32).of(&opener_17),
            .names = .{},
            .think_end = qwen4.engine_entry.no_token,
        };

        var c_plain: SyncCol = .{};
        try std.testing.expect(eng.submit.?(eh, 100, &.{
            .prompt = qwen4.vtable.Span(u32).of(&p_copy),
            .max_tokens = 28,
            .no_drafts = true,
            .tool_gate = &tg,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(&c_plain), .event = SyncCol.onEvent }).isOk());
        c_plain.mu.lockUncancelable(io);
        while (!c_plain.done) c_plain.cond.waitUncancelable(io, &c_plain.mu);
        c_plain.mu.unlock(io);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_plain.reason);
        try std.testing.expectEqual(@as(usize, 28), c_plain.len);
        try std.testing.expectEqual(@as(u64, 0), c_plain.drafted);

        var c_copy: SyncCol = .{};
        try std.testing.expect(eng.submit.?(eh, 101, &.{
            .prompt = qwen4.vtable.Span(u32).of(&p_copy),
            .max_tokens = 28,
            .no_drafts = false,
            .tool_gate = &tg,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(&c_copy), .event = SyncCol.onEvent }).isOk());
        c_copy.mu.lockUncancelable(io);
        while (!c_copy.done) c_copy.cond.waitUncancelable(io, &c_copy.mu);
        c_copy.mu.unlock(io);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.length, c_copy.reason);
        try std.testing.expectEqual(@as(usize, 28), c_copy.len);
        try std.testing.expect(c_copy.drafted >= 7);
        try std.testing.expect(qwen4.engine_entry.lastCopyRoundsForTest(eh) >= 1);
        try std.testing.expectEqualSlices(u32, c_plain.toks[0..28], c_copy.toks[0..28]);

        // EOS stop parity inside/after a `.copy` round: pick the first post-opener token not in
        // `opener_17` and assert exact stop at that index, bit-identical to plain decode.
        var eos_idx: usize = 17;
        while (eos_idx < 28) : (eos_idx += 1) {
            const cand = c_plain.toks[eos_idx];
            if (cand < 100 or cand > 116) break;
        }
        try std.testing.expect(eos_idx < 28);
        const eos_tok = [_]u32{c_plain.toks[eos_idx]};
        var c_eos: SyncCol = .{};
        try std.testing.expect(eng.submit.?(eh, 102, &.{
            .prompt = qwen4.vtable.Span(u32).of(&p_copy),
            .max_tokens = 28,
            .no_drafts = false,
            .tool_gate = &tg,
            .eos = qwen4.vtable.Span(u32).of(&eos_tok),
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(&c_eos), .event = SyncCol.onEvent }).isOk());
        c_eos.mu.lockUncancelable(io);
        while (!c_eos.done) c_eos.cond.waitUncancelable(io, &c_eos.mu);
        c_eos.mu.unlock(io);
        try std.testing.expectEqual(qwen4.engine_entry.Reason.stop, c_eos.reason);
        try std.testing.expectEqual(eos_idx, c_eos.len);
        try std.testing.expect(c_eos.drafted >= 7);
        try std.testing.expectEqualSlices(u32, c_plain.toks[0..eos_idx], c_eos.toks[0..eos_idx]);

        std.debug.print("[perf-3] PASS: live copies_ms[1..7] < +Inf, V1 CopyRule.mtp_lookup (min_suffix=16) 7-draft .copy fired (drafted={d}) + 0/partial/full accept + EOS + max_tokens 0-ULP parity\n", .{c_copy.drafted});
    }

    var after_ctx = try qs.Context.init(alloc);
    const rt_after = after_ctx.dev.runtimeCompileCount();
    after_ctx.deinit();
    try std.testing.expectEqual(rt_before, rt_after);
}

// End tokens: every path of the engine reads the whole list.

const DRAFT_LADDER = "10;10,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000;10.5,10.5,11,11.5,12";
const COPY_LADDER = "10;10,10.2,10.4,10.6,10.8,11,11.2,11.4,11.6,11.8,12,12.2,12.4,12.6,12.8,13;500,500,500,500,500";

const EndTokenEngine = struct {
    eng: qwen4.engine_entry.Engine,
    eh: *anyopaque,
    next_id: u64 = 1,

    var ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&ctx), .log = noopLog, .wake = noopWake };

    fn open(model_dir: []const u8, cfg_json: []const u8, ladder: [*:0]const u8) !EndTokenEngine {
        _ = setenv("MLX_SERVE_QWEN4_ROUND_LADDER", ladder, 1);
        const eng = qwen4.engine_entry.loadEngineV2();
        var info: qwen4.engine_entry.Info = .{};
        var v: qwen4.engine_entry.Verdict = .{};
        const eh = eng.open.?(&.{
            .model_dir = qwen4.vtable.Str.of(model_dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(cfg_json),
            .context = 4400,
            .max_concurrent = 1,
            .memory_budget = 16 * 1024 * 1024 * 1024,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":2048}"),
            .host = &host,
        }, &info, &v) orelse {
            std.debug.print("open failed: {s}\n", .{v.whySlice()});
            return error.TestUnexpectedResult;
        };
        return .{ .eng = eng, .eh = eh };
    }

    fn close(self: *EndTokenEngine) void {
        self.eng.close.?(self.eh);
    }

    fn run(self: *EndTokenEngine, prompt: []const u32, gate: ?*const qwen4.engine_entry.ToolGate, eos: []const u32, drafts: bool) !EdgeRequest {
        const io = std.Io.Threaded.global_single_threaded.io();
        var r: EdgeRequest = .{};
        try std.testing.expect(self.eng.submit.?(self.eh, self.next_id, &.{
            .prompt = qwen4.vtable.Span(u32).of(prompt),
            .max_tokens = EDGE_TEXT,
            .no_drafts = !drafts,
            .tool_gate = gate,
            .eos = qwen4.vtable.Span(u32).of(eos),
            .cache = .{ .keep = false, .cold = true },
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(&r), .event = EdgeRequest.onEvent }).isOk());
        self.next_id += 1;
        r.mu.lockUncancelable(io);
        while (!r.done) r.cond.waitUncancelable(io, &r.mu);
        r.mu.unlock(io);
        return r;
    }
};

test "end tokens: a request stops at any token of a long list, on every path" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var probe_ctx = try qs.Context.init(alloc);
    const has_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;
    const depth = SavedEnv.save("MLX_SERVE_QWEN4_MTP_DEPTH");
    defer depth.restore();
    const ladder = SavedEnv.save("MLX_SERVE_QWEN4_ROUND_LADDER");
    defer ladder.restore();
    _ = setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "4", 1);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);

    // The gate forces a text that is also in the prompt, so that the first free round copies from there.
    var opener: [18]u32 = undefined;
    for (&opener, 0..) |*t, i| t.* = @intCast(100 + i);
    const gate: qwen4.engine_entry.ToolGate = .{
        .opener = qwen4.vtable.Span(u32).of(&opener),
        .names = .{},
        .think_end = qwen4.engine_entry.no_token,
    };
    var prompt: [2060]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 13) % VOCAB);
    const copy_prompt = opener ++ [_]u32{ 118, 119, 120, 121, 1, 2, 3, 4, 5, 6, 7, 8 };

    const Case = struct { name: []const u8, ladder: [*:0]const u8, prompt: []const u32, gate: ?*const qwen4.engine_entry.ToolGate, stops: usize };
    const cases = [_]Case{
        .{ .name = "draft rounds", .ladder = DRAFT_LADDER, .prompt = prompt[0..700], .gate = null, .stops = 12 },
        .{ .name = "rounds drafted ahead", .ladder = DRAFT_LADDER, .prompt = &prompt, .gate = null, .stops = 12 },
        .{ .name = "copy round", .ladder = COPY_LADDER, .prompt = &copy_prompt, .gate = &gate, .stops = 1 },
    };
    var wrong: usize = 0;
    for (cases) |c| {
        var at_buf: [12]usize = undefined;
        var n_at: usize = 0;
        var text: EdgeRequest = undefined;
        var own: [70]u32 = undefined;
        {
            var e = try EndTokenEngine.open(model_dir, cfg_json, c.ladder);
            defer e.close();
            text = try e.run(c.prompt, c.gate, &.{}, false);
            try std.testing.expectEqual(qwen4.engine_entry.Reason.length, text.reason);

            // The end tokens to try: tokens at their first place in the text. A plain step between two rounds stops right
            // today, so one place alone could pass by luck.
            const from: usize = if (c.gate != null) opener.len else 3;
            for (from..text.len) |i| {
                if (n_at == c.stops) break;
                if (std.mem.indexOfScalar(u32, text.toks[0..i], text.toks[i]) != null) continue;
                at_buf[n_at] = i;
                n_at += 1;
            }
            try std.testing.expect(n_at > 0);
            if (c.gate != null) try std.testing.expectEqual(opener.len, at_buf[0]); // the copy round itself
            var id: u32 = 0;
            for (&own) |*t| {
                while (std.mem.indexOfScalar(u32, text.toks[0..text.len], id) != null) id += 1;
                t.* = id;
                id += 1;
            }

            for (at_buf[0..n_at]) |at| {
                var list = own;
                list[65] = text.toks[at];
                for ([_]bool{ false, true }) |drafts| {
                    const r = try e.run(c.prompt, c.gate, &list, drafts);
                    if (drafts) try std.testing.expect(r.drafted > 0);
                    if (r.reason == .stop and r.len == at) continue;
                    wrong += 1;
                    std.debug.print("[end tokens] {s}, {s}, own token at index 65: must stop after {d} tokens, ended after {d} with {s}\n", .{ c.name, if (drafts) "with drafts" else "plain", at, r.len, @tagName(r.reason) });
                }
            }
        }
        // The model's own end token, behind 64 of the request that never come.
        for (at_buf[0..@min(n_at, 3)]) |at| {
            var buf: [64]u8 = undefined;
            const f = try tmp.dir.createFile(io, "generation_config.json", .{ .truncate = true });
            try f.writeStreamingAll(io, try std.fmt.bufPrint(&buf, "{{\"eos_token_id\":{d}}}", .{text.toks[at]}));
            f.close(io);
            defer tmp.dir.deleteFile(io, "generation_config.json") catch {};
            var e = try EndTokenEngine.open(model_dir, cfg_json, c.ladder);
            defer e.close();
            for ([_]bool{ false, true }) |drafts| {
                const r = try e.run(c.prompt, c.gate, own[0..64], drafts);
                if (r.reason == .stop and r.len == at) continue;
                wrong += 1;
                std.debug.print("[end tokens] {s}, {s}, the model's token after 64 own: must stop after {d} tokens, ended after {d} with {s}\n", .{ c.name, if (drafts) "with drafts" else "plain", at, r.len, @tagName(r.reason) });
            }
        }
        std.debug.print("[end tokens] {s}: {d} places tried, {d} wrong ends so far\n", .{ c.name, n_at, wrong });
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}
