// SPDX-License-Identifier: Apache-2.0
//! GPU Parity, Boundary, Discard & Deterministic Overlap Tests: oQ4e Sparse Lazy MTP Pre-Draft.
//!
//! Proves on live Apple Metal GPU (`rt_jit == 0`, `late_fc == 0`, 0-ULP bit-exact):
//!   1. Direct KGDAG kernel parity:
//!      - `qwen4_mtp_lazy_verdict` (0/partial/full accept, EOS stop, verify_nonfinite abort, OOB argmax abort)
//!      - `qwen4_mtp_oq4e_prep_qk_dyn_bf16` vs static `turbonax_qsa.encodeOq4ePrepQk` (0-ULP)
//!      - `qwen4_qsa_q_norm_rope_dev_bf16` vs `rmsNorm(.fast_lossless) + rope(.mlx)` (0-ULP)
//!   2. Design-review numerical proofs:
//!      - Point 1 (Observe row count invariance): for EVERY `active_len in 2..8` and EVERY `k_commit in 1..active_len`,
//!        `encodeMtpObserveToLazyBufs` rows `0..k_commit-1` (`nk`, `nv`, `kraw`) are 0-ULP bit-identical to
//!        `encodeMtpCommit` observing only `k_commit` rows.
//!      - Point 2 (QSA block boundary crossing): `p0 = 2055` (`p0 % 4 == 3`, 1 token below a 4-token block boundary)
//!        crossing multiple QSA block boundaries with `k_commit >= 2` matches non-lazy `#237` 0-ULP bit-for-bit
//!        across draft tokens, verify argmaxes, verify logits, and live slot cursors.
//!      - Tree-loader 16-token overflow (`n_htail + active_len + d_next > 16`) is refused fail-closed and counted.
//!   3. Deterministic `SharedEvent` gate + 2 s watchdog overlap proof:
//!      - Holds `D_N` on GPU behind a `SharedEvent` gate while `submitMtpLazyCommitAndNext` resets
//!        `plain_scratch_arenas[q]` + `mtp_draft_arenas[q]` and submits `C_N + V_{N+1}` + `D_{N+1}` without blocking
//!        (`d_n_still_running=true watchdog_fired=false disjoint_arenas=true`).
//!   4. Discard / recovery / `#237` B1 NaN / `OpenPlan` accounting:
//!      - `planOpen.total_gpu_bytes == allocatedGpuArenaBytes()`, `mtp_draft_arenas[2]` exact match.
//!      - Depth change (`4 -> 2 -> 4`), `.copy`/plain step between lazy rounds, EOS/cancel drain -> 0-ULP parity.
//!      - `#237` B1 rule: `D_N` nonfinite commits Round `N` cleanly and returns `n_draft = 0` without losing Round `N`.
//!      - Full `Qwen4EngineRuntime` sparse E2E greedy parity (`lazy_built > 0`, `lazy_kept > 0`, 100% identical to plain).

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const turbonax_qsa = @import("turbonax_qsa");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");
const oq4e_pack_layout = @import("oq4e_pack_layout.zig");

const SynthTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    bytes: []const u8,
};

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

fn buildOq4eMtpPack1024(alloc: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) ![]const u8 {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const VOCAB: usize = 1024;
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
        var rng = std.Random.DefaultPrng.init(0x144E0000 + ti);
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

fn argmaxF32Slice(xs: []const f32) u32 {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (xs, 0..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

fn greedyVerify(active_tokens: []const u32, verify_argmax: []const u32, eos: []const i32) !struct { accepted: u32, bonus: u32, eos_hit: bool } {
    const v = try qwen4.spec_decode.verifyLinearGreedy(active_tokens[0], active_tokens[1..], verify_argmax, eos);
    return .{ .accepted = v.accepted, .bonus = v.bonus_token, .eos_hit = v.stopped_on_eos };
}

test "mtp lazy kernels: direct 0-ULP GPU parity for verdict, prep_qk_dyn, and qsa_q_norm_rope_dev" {
    var ctx = qs.Context.init(testing.allocator) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    // ── 1. `qwen4_mtp_lazy_verdict` across 0/partial/full accept, EOS, nonfinite, OOB ──
    {
        const va = try arena.allocTensor(&.{5}, .int32);
        const di = try arena.allocTensor(&.{5}, .int32);
        const nf = try arena.allocTensor(&.{1}, .uint32);
        const eos = try arena.allocTensor(&.{2}, .uint32);
        const out_ids = try arena.allocTensor(&.{5}, .int32);
        const out_ctrl = try arena.allocTensor(&.{136}, .int32);
        const out_ancb = try arena.allocTensor(&.{4}, .uint32);
        const out_gids = try arena.allocTensor(&.{4 * 64}, .int32);
        const out_vflags = try arena.allocTensor(&.{4 * 64}, .int32);

        const Case = struct {
            va: [5]i32,
            di: [5]i32,
            nf: u32,
            p0: u32,
            exp_acc: i32,
            exp_kc: i32,
            exp_bonus: i32,
            exp_eos: i32,
            exp_abort: i32,
        };
        const cases = [_]Case{
            // 0 accept: pred[0]=99 != di[1]=10
            .{ .va = .{ 99, 20, 30, 40, 50 }, .di = .{ 1, 10, 20, 30, 40 }, .nf = 0, .p0 = 2055, .exp_acc = 0, .exp_kc = 1, .exp_bonus = 99, .exp_eos = 0, .exp_abort = 0 },
            // partial accept (2): pred[0]==10, pred[1]==20, pred[2]=77 != 30
            .{ .va = .{ 10, 20, 77, 40, 50 }, .di = .{ 1, 10, 20, 30, 40 }, .nf = 0, .p0 = 2055, .exp_acc = 2, .exp_kc = 3, .exp_bonus = 77, .exp_eos = 0, .exp_abort = 0 },
            // full accept (4): all 4 drafts match, bonus=55
            .{ .va = .{ 10, 20, 30, 40, 55 }, .di = .{ 1, 10, 20, 30, 40 }, .nf = 0, .p0 = 2054, .exp_acc = 4, .exp_kc = 5, .exp_bonus = 55, .exp_eos = 0, .exp_abort = 0 },
            // EOS stop at row 1 (eos=502)
            .{ .va = .{ 10, 502, 30, 40, 55 }, .di = .{ 1, 10, 20, 30, 40 }, .nf = 0, .p0 = 2055, .exp_acc = 1, .exp_kc = 2, .exp_bonus = 502, .exp_eos = 1, .exp_abort = 0 },
            // Non-finite abort
            .{ .va = .{ 10, 20, 30, 40, 55 }, .di = .{ 1, 10, 20, 30, 40 }, .nf = 1, .p0 = 2055, .exp_acc = 0, .exp_kc = 0, .exp_bonus = 0, .exp_eos = 0, .exp_abort = 1 },
            // OOB argmax abort (-1)
            .{ .va = .{ 10, -1, 30, 40, 55 }, .di = .{ 1, 10, 20, 30, 40 }, .nf = 0, .p0 = 2055, .exp_acc = 0, .exp_kc = 0, .exp_bonus = 0, .exp_eos = 0, .exp_abort = 1 },
            // OOB argmax abort (== vocab_size=1024)
            .{ .va = .{ 1024, 20, 30, 40, 55 }, .di = .{ 1, 10, 20, 30, 40 }, .nf = 0, .p0 = 2055, .exp_acc = 0, .exp_kc = 0, .exp_bonus = 0, .exp_eos = 0, .exp_abort = 1 },
        };

        eos.hostSlice(u32).?[0] = 501;
        eos.hostSlice(u32).?[1] = 502;
        for (cases) |tc| {
            @memcpy(va.hostSlice(i32).?, &tc.va);
            @memcpy(di.hostSlice(i32).?, &tc.di);
            nf.hostSlice(u32).?[0] = tc.nf;
            const n_htail = tc.p0 % 4;
            const n_extra_max = (n_htail + 5 + 4) / 4;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            _ = try qwen4_model.dispatch.encodeMtpLazyVerdict(ctx.dev, &ctx.pipelines, &enc, .{
                .verify_argmax = va,
                .draft_ids_in = di,
                .verify_nonfinite = nf,
                .eos_ids = eos,
                .out_next_draft_ids = out_ids,
                .out_ctrl = out_ctrl,
                .out_ancb = out_ancb,
                .out_gids = out_gids,
                .out_vflags = out_vflags,
                .active_len = 5,
                .d_next = 4,
                .p0 = tc.p0,
                .pos_base = 1,
                .n_htail = n_htail,
                .n_extra_max = n_extra_max,
                .n_eos = 2,
                .vocab_size = 1024,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const ctrl = out_ctrl.hostSlice(i32).?;
            try testing.expectEqual(tc.exp_bonus, out_ids.hostSlice(i32).?[0]);
            try testing.expectEqual(tc.exp_acc, ctrl[0]);
            try testing.expectEqual(tc.exp_acc, ctrl[128]);
            try testing.expectEqual(tc.exp_kc, ctrl[129]);
            try testing.expectEqual(tc.exp_bonus, ctrl[130]);
            try testing.expectEqual(tc.exp_eos, ctrl[131]);
            try testing.expectEqual(tc.exp_abort, ctrl[132]);
            if (tc.exp_abort == 0) {
                try testing.expectEqual(@as(i32, @intCast(1 + tc.p0 + @as(u32, @intCast(tc.exp_kc)))), ctrl[64]);
                const kc_u: u32 = @intCast(tc.exp_kc);
                for (0..4) |d_i| {
                    const exp_anc: u32 = ((@as(u32, 1) << @intCast(kc_u)) - 1) | (((@as(u32, 1) << @intCast(d_i + 1)) - 1) << 5);
                    try testing.expectEqual(exp_anc, out_ancb.hostSlice(u32).?[d_i]);
                    const vis_len = n_htail + kc_u + @as(u32, @intCast(d_i)) + 1;
                    for (0..n_extra_max) |b_i| {
                        const vf = out_vflags.hostSlice(i32).?[d_i * 64 + b_i];
                        if ((b_i + 1) * 4 <= vis_len) {
                            try testing.expectEqual(@as(i32, 1), vf);
                            for (0..4) |j| {
                                const u: u32 = @intCast(b_i * 4 + j);
                                const exp_gid: i32 = @intCast(if (u < n_htail + kc_u) u else (n_htail + 5 + (u - n_htail - kc_u)));
                                try testing.expectEqual(exp_gid, out_gids.hostSlice(i32).?[d_i * 64 + b_i * 4 + j]);
                            }
                        } else {
                            try testing.expectEqual(@as(i32, 0), vf);
                        }
                    }
                }
            } else {
                for (0..4) |d_i| {
                    try testing.expectEqual(@as(u32, 1), out_ancb.hostSlice(u32).?[d_i]);
                    for (0..n_extra_max) |b_i| {
                        try testing.expectEqual(@as(i32, 0), out_vflags.hostSlice(i32).?[d_i * 64 + b_i]);
                    }
                }
            }
        }
    }

    // ── 2. `qwen4_mtp_oq4e_prep_qk_dyn_bf16` vs static `turbonax_qsa.encodeOq4ePrepQk` (0-ULP) ──
    {
        var rng = std.Random.DefaultPrng.init(0xD14E55);
        const r = rng.random();
        const qp = try arena.allocTensor(&.{ 1, 16 * 2 * 256 }, .bfloat16);
        const kp = try arena.allocTensor(&.{ 1, 2 * 256 }, .bfloat16);
        const vp = try arena.allocTensor(&.{ 1, 2 * 256 }, .bfloat16);
        const qs_w = try arena.allocTensor(&.{256}, .float32);
        const ks_w = try arena.allocTensor(&.{256}, .float32);
        const inv_f = try arena.allocTensor(&.{32}, .float32);
        const pos_dev = try arena.allocTensor(&.{1}, .int32);
        const q_a = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const k_a = try arena.allocTensor(&.{ 1, 2, 16, 256 }, .bfloat16);
        const v_a = try arena.allocTensor(&.{ 1, 2, 16, 256 }, .bfloat16);
        const g_a = try arena.allocTensor(&.{ 1, 16 * 256 }, .bfloat16);
        const q_b = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const k_b = try arena.allocTensor(&.{ 1, 2, 16, 256 }, .bfloat16);
        const v_b = try arena.allocTensor(&.{ 1, 2, 16, 256 }, .bfloat16);
        const g_b = try arena.allocTensor(&.{ 1, 16 * 256 }, .bfloat16);

        for (qp.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16(r.floatNorm(f32));
        for (kp.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16(r.floatNorm(f32));
        for (vp.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16(r.floatNorm(f32));
        for (qs_w.hostSlice(f32).?) |*e| e.* = 1.0 + r.floatNorm(f32) * 0.1;
        for (ks_w.hostSlice(f32).?) |*e| e.* = 1.0 + r.floatNorm(f32) * 0.1;
        @memset(k_a.hostSlice(u16).?, 0);
        @memset(v_a.hostSlice(u16).?, 0);
        @memset(k_b.hostSlice(u16).?, 0);
        @memset(v_b.hostSlice(u16).?, 0);
        pos_dev.hostSlice(i32).?[0] = 2059;

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeRopeInvFreqF32(ctx.dev, &ctx.pipelines, &enc, .{ .out_f32 = inv_f, .theta = 10_000_000.0 });
        enc.memoryBarrierBuffers();
        _ = try turbonax_qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = qp,
            .k_proj = kp,
            .v_proj = vp,
            .q_scale = qs_w,
            .k_scale = ks_w,
            .inv_freq = inv_f,
            .queries = q_a,
            .kv_k_cache = k_a,
            .kv_v_cache = v_a,
            .gate_sig = g_a,
            .kv_pos = 2059 + 3,
            .kv_write_pos = 8,
            .eps = 1e-6,
        });
        _ = try qwen4_model.dispatch.encodeMtpOq4ePrepQkDyn(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = qp,
            .k_proj = kp,
            .v_proj = vp,
            .q_scale = qs_w,
            .k_scale = ks_w,
            .inv_freq = inv_f,
            .pos_dev = pos_dev,
            .queries = q_b,
            .kv_k_cache = k_b,
            .kv_v_cache = v_b,
            .gate_sig = g_b,
            .rope_pos_delta = 3,
            .kv_write_pos = 8,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try testing.expectEqualSlices(u16, q_a.hostSlice(u16).?, q_b.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, k_a.hostSlice(u16).?, k_b.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, v_a.hostSlice(u16).?, v_b.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, g_a.hostSlice(u16).?, g_b.hostSlice(u16).?);
    }

    // ── 3. `qwen4_qsa_q_norm_rope_dev_bf16` vs `rmsNorm(.fast_lossless)` + `rope(.mlx)` (0-ULP, >1M outputs) ──
    // Exercises 16 positions x 32 batches x 16 heads x 128 = 1,048,576 BF16 outputs across varying
    // input magnitudes (`1e-3`..`50.0`) so any 1-ULP `rsqrt` divergence across compilation units fails.
    {
        var rng = std.Random.DefaultPrng.init(0x95A900);
        const r = rng.random();
        const N_BATCH: usize = 32;
        const N_HEADS: usize = 16;
        const BATCH_ELEMS: usize = N_HEADS * 128;
        const TOT_ELEMS: usize = N_BATCH * BATCH_ELEMS; // 65,536 outputs per position x 16 positions = 1,048,576
        const q_in_all = try arena.allocTensor(&.{ @intCast(N_BATCH * N_HEADS), 128 }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
        const pos_dev = try arena.allocTensor(&.{1}, .int32);
        const q_norm_all = try arena.allocTensor(&.{ @intCast(N_BATCH * N_HEADS), 128 }, .bfloat16);
        const q_ref_all = try arena.allocTensor(&.{ @intCast(N_BATCH), @intCast(N_HEADS), 1, 128 }, .bfloat16);
        const q_dev_all = try arena.allocTensor(&.{ @intCast(N_BATCH), @intCast(N_HEADS), 1, 128 }, .bfloat16);

        for (norm_w.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16(1.0 + r.floatNorm(f32) * 0.25);

        const scales = [_]f32{ 1e-3, 1e-2, 0.1, 0.5, 1.0, 4.0, 16.0, 50.0 };
        const positions = [_]u32{ 0, 1, 7, 63, 255, 2055, 2056, 2059, 4096, 8192, 16384, 32768, 65535, 98304, 131072, 262140 };
        var total_checked: usize = 0;

        for (positions, 0..) |base_pos, pi| {
            const delta: u32 = @intCast(pi % 7);
            const q_in_s = q_in_all.hostSlice(u16).?;
            for (0..N_BATCH) |bi| {
                const sc = scales[(pi + bi) % scales.len];
                for (0..BATCH_ELEMS) |ei| {
                    q_in_s[bi * BATCH_ELEMS + ei] = qs.f32ToBf16(r.floatNorm(f32) * sc);
                }
            }
            pos_dev.hostSlice(i32).?[0] = @intCast(base_pos);

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            try qs_ops.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, q_in_all, norm_w, q_norm_all, 1e-6, .fast_lossless);
            enc.memoryBarrierBuffers();
            var q_norm_bhsd = q_norm_all;
            q_norm_bhsd.ndim = 4;
            q_norm_bhsd.shape = .{ @intCast(N_BATCH), @intCast(N_HEADS), 1, 128, 0, 0, 0, 0 };
            q_norm_bhsd.strides = .{ @intCast(BATCH_ELEMS), 128, 128, 1, 0, 0, 0, 0 };
            try qs_ops.ops.rope(ctx.dev, &ctx.pipelines, &enc, q_norm_bhsd, q_ref_all, 64, false, 10_000_000.0, 1.0, @intCast(base_pos + delta), .mlx);

            for (0..N_BATCH) |bi| {
                const byte_off: usize = bi * BATCH_ELEMS * 2;
                const qi_sub = try qwen4.routes.forward_dataflow.viewAs(try q_in_all.advanceBytes(byte_off), &.{ @intCast(N_HEADS), 128 }, .bfloat16);
                const qd_sub = try qwen4.routes.forward_dataflow.viewAs(try q_dev_all.advanceBytes(byte_off), &.{ 1, @intCast(N_HEADS), 1, 128 }, .bfloat16);
                _ = try qwen4_model.dispatch.encodeQsaQNormRopeDev(ctx.dev, &ctx.pipelines, &enc, .{
                    .q_in = qi_sub,
                    .norm_w = norm_w,
                    .pos_dev = pos_dev,
                    .q_out = qd_sub,
                    .n_heads = @intCast(N_HEADS),
                    .pos_delta = delta,
                    .rope_dims = 64,
                    .eps = 1e-6,
                    .rope_theta = 10_000_000.0,
                });
            }
            enc.end();
            _ = try cb.commitAndWait();

            try testing.expectEqualSlices(u16, q_ref_all.hostSlice(u16).?[0..TOT_ELEMS], q_dev_all.hostSlice(u16).?[0..TOT_ELEMS]);
            total_checked += TOT_ELEMS;
        }
        try testing.expectEqual(@as(usize, 1_048_576), total_checked);
    }
}

test "mtp lazy parity: observe M=1..8 invariance, QSA boundary crossing, SharedEvent 2s overlap, discard, depth change, B1 NaN, and OpenPlan" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const alloc = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const VOCAB: usize = 1024;
    const PLE_BASE = 61;
    const CTX_WIN: u32 = 2160;
    var ple_nh = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);

    const cfg_json = try buildOq4eMtpPack1024(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);
    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);

    // 1. OpenPlan == allocatedGpuArenaBytes(), including both `mtp_draft_arenas[2]`.
    var open_plan = try qwen4.metal_executor.MetalExecutor.planOpen(
        alloc,
        model_dir,
        cfg,
        .oq4e,
        CTX_WIN,
        512,
        1,
        0,
        &ple_nh,
        null,
        true,
        null,
        null,
    );
    defer open_plan.deinit();
    const plain_one_bytes = open_plan.memory.bytes(.plain_scratch) / qwen4.metal_executor.PLAIN_SCRATCH_ARENAS;
    const mtp_draft_one_bytes = open_plan.memory.bytes(.mtp_draft) / qwen4.metal_executor.MTP_DRAFT_ARENAS;
    try testing.expect(plain_one_bytes > 0);
    try testing.expect(mtp_draft_one_bytes > 0);

    var exec = qwen4.metal_executor.MetalExecutor.init(
        alloc,
        model_dir,
        cfg,
        .oq4e,
        CTX_WIN,
        512,
        1,
        4 * 1024 * 1024 * 1024,
        &ple_nh,
        null,
    ) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable, error.MetalNaxUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer exec.deinit();
    var exec_ref = try qwen4.metal_executor.MetalExecutor.init(
        alloc,
        model_dir,
        cfg,
        .oq4e,
        CTX_WIN,
        512,
        1,
        4 * 1024 * 1024 * 1024,
        &ple_nh,
        null,
    );
    defer exec_ref.deinit();

    try testing.expectEqual(open_plan.memory.loadBytes(), exec.allocatedLoadBytes());
    try testing.expectEqual(plain_one_bytes, exec.plain_scratch_arenas[0].?.capacity());
    try testing.expectEqual(plain_one_bytes, exec.plain_scratch_arenas[1].?.capacity());
    try testing.expectEqual(mtp_draft_one_bytes, exec.mtp_draft_arenas[0].?.capacity());
    try testing.expectEqual(mtp_draft_one_bytes, exec.mtp_draft_arenas[1].?.capacity());

    const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    const rt_before_ref = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec_ref.ctx.dev.runtimeCompileCount() else 0;
    const late_before = qwen4.fc_dispatch.lateFcSpecializations();
    var tel: qwen4.call_telemetry.CallTelemetry = .{};

    // ── 2. Review Point 1: Observe row-count invariance for EVERY active_len 2..8 & k_commit 1..active_len ──
    {
        var prompt_short: [20]u32 = undefined;
        for (&prompt_short, 0..) |*t, i| t.* = @intCast((i * 19 + 5) % VOCAB);
        exec.resetSlotStateForce(0);
        exec_ref.resetSlotStateForce(0);
        _ = try exec.runForwardStep(0, &prompt_short, .prefill, true, &ple_nh, &tel);
        _ = try exec_ref.runForwardStep(0, &prompt_short, .prefill, true, &ple_nh, &tel);
        const root0 = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);

        var d_full: [7]u32 = @splat(0);
        var a_full: [8]u32 = @splat(0);
        try testing.expectEqual(@as(u32, 7), (try exec.runGreedySpeculativeRound(0, root0, 7, &d_full, &a_full, &ple_nh, &tel)).n_draft);
        try testing.expectEqual(@as(u32, 7), (try exec_ref.runGreedySpeculativeRound(0, root0, 7, &d_full, &a_full, &ple_nh, &tel)).n_draft);

        const sl0 = &exec.slot_states[0];
        const sl1 = &exec_ref.slot_states[0];
        const bank0 = &sl0.mtp_lazy.?.banks[0];
        const vc0 = &sl0.verify_capture.?;
        const hd: usize = cfg.head_dim;
        const qsa_hd: usize = @max(cfg.qsa.head_dim, 128);
        const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
        const kv_stride: usize = @as(usize, @intCast(sl1.mtp.?.k_cache.shape[2])) * hd;
        const lazy_stride: usize = @as(usize, @intCast(bank0.nk.shape[2])) * hd;
        const tail_elems: usize = @as(usize, ratio) * qsa_hd;
        const saved_tail0 = try alloc.dupe(u16, sl1.mtp.?.qsa_k_raw_tail.hostSlice(u16).?[0..tail_elems]);
        defer alloc.free(saved_tail0);
        const nb0: usize = sl1.mtp.?.qsa_nb_cached;
        const tail0: u32 = sl1.mtp.?.qsa_tail_len;

        var active_len: u32 = 2;
        while (active_len <= 8) : (active_len += 1) {
            bank0.draft_ids.hostSlice(i32).?[0] = @intCast(root0);
            for (0..active_len - 1) |di| bank0.draft_ids.hostSlice(i32).?[1 + di] = @intCast(d_full[di]);

            // Run lazy observe for `active_len` rows into `bank0.{nk,nv,kraw}`.
            try exec.mtp_draft_arenas[0].?.reset();
            var d_sc = qwen4.drafter_mtp.ScratchCursor.fromArena(&exec.mtp_draft_arenas[0].?);
            var cb = try exec.ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            var r0k = sl0.mtp.?.draft_k;
            r0k.shape[2] = 1;
            var r0v = sl0.mtp.?.draft_v;
            r0v.shape[2] = 1;
            const r0kr = try qwen4.routes.forward_dataflow.viewAs(sl0.mtp.?.draft_kraw, &.{ 1, 128 }, .bfloat16);
            try qwen4.drafter_mtp.encodeMtpObserveToLazyBufs(
                exec.ctx.dev,
                exec.fcCache(),
                &enc,
                &d_sc,
                &exec.weights,
                &exec.weights.mtp.?,
                cfg,
                r0k,
                r0v,
                r0kr,
                vc0.verify_h_stream,
                bank0.draft_ids,
                @as(u32, @intCast(sl0.mtp.?.head_pos_base)) + sl0.mtp.?.head_seq_offset + 1,
                active_len,
                bank0,
            );
            enc.end();
            _ = try cb.commitAndWait();

            const nk_s = bank0.nk.hostSlice(u16).?;
            const nv_s = bank0.nv.hostSlice(u16).?;
            const kr_s = bank0.kraw.hostSlice(u16).?;

            // Compare rows `0..k_commit-1` (`nk`, `nv`, AND `kraw` via pool + tail) bit-for-bit against
            // non-lazy `encodeMtpCommit` for EVERY `k_commit in 1..active_len`.
            var k_commit: u32 = 1;
            while (k_commit <= active_len) : (k_commit += 1) {
                // Restore clean initial `qsa_k_raw_tail` on both slots before each `k_commit` check.
                @memcpy(sl0.mtp.?.qsa_k_raw_tail.hostSlice(u16).?[0..tail_elems], saved_tail0);
                @memcpy(sl1.mtp.?.qsa_k_raw_tail.hostSlice(u16).?[0..tail_elems], saved_tail0);

                var committed: [8]u32 = @splat(0);
                committed[0] = root0;
                for (0..k_commit - 1) |k| committed[1 + k] = d_full[k];

                try exec_ref.scratch_arena.reset();
                const mh: qwen4.drafter_mtp.MtpHostScratch = .{
                    .tok_ids = try exec_ref.scratch_arena.allocTensor(&.{@intCast(k_commit)}, .int32),
                };
                var sc_ref = qwen4.drafter_mtp.ScratchCursor.fromArena(&exec_ref.scratch_arena);
                var cb_r = try exec_ref.ctx.beginCommandBuffer(false);
                var enc_r = try cb_r.beginComputeConcurrent();
                _ = try qwen4.drafter_mtp.encodeMtpCommit(
                    exec_ref.ctx.dev,
                    exec_ref.fcCache(),
                    &enc_r,
                    &sc_ref,
                    mh,
                    &exec_ref.weights,
                    &exec_ref.weights.mtp.?,
                    cfg,
                    &sl1.mtp.?,
                    k_commit - 1,
                    committed[0..k_commit],
                    sl1.verify_capture.?.verify_h_stream,
                    sl1.verify_capture.?.active_kv_pos,
                );
                enc_r.end();
                _ = try cb_r.commitAndWait();

                try exec.scratch_arena.reset();
                // Poison target pool blocks (`nb0..nb0+2`) before `encodeMtpCommitFromLazy` so a skipped
                // block copy cannot be masked by matching bits from the previous `k_commit` iteration.
                const pool_s0 = sl0.mtp.?.qsa_k_pool.hostSlice(u16).?;
                const poison_end = @min((nb0 + 2) * qsa_hd, pool_s0.len);
                if (nb0 * qsa_hd < poison_end) @memset(pool_s0[nb0 * qsa_hd .. poison_end], 0x7fc0);
                var sc_l = qwen4.drafter_mtp.ScratchCursor.fromArena(&exec.scratch_arena);
                var cb_l = try exec.ctx.beginCommandBuffer(false);
                var enc_l = try cb_l.beginComputeConcurrent();
                _ = try qwen4.drafter_mtp.encodeMtpCommitFromLazy(
                    exec.ctx.dev,
                    exec.fcCache(),
                    &enc_l,
                    &sc_l,
                    &exec.weights.mtp.?,
                    cfg,
                    &sl0.mtp.?,
                    bank0,
                    k_commit - 1,
                    sl0.verify_capture.?.active_kv_pos,
                );
                enc_l.end();
                _ = try cb_l.commitAndWait();

                const p0: usize = sl1.mtp.?.head_seq_offset;
                const ref_k = sl1.mtp.?.k_cache.hostSlice(u16).?;
                const ref_v = sl1.mtp.?.v_cache.hostSlice(u16).?;
                for (0..2) |h| {
                    for (0..k_commit) |r_idx| {
                        const got_k = nk_s[h * lazy_stride + r_idx * hd ..][0..hd];
                        const exp_k = ref_k[h * kv_stride + (p0 + r_idx) * hd ..][0..hd];
                        try testing.expectEqualSlices(u16, exp_k, got_k);
                        const got_v = nv_s[h * lazy_stride + r_idx * hd ..][0..hd];
                        const exp_v = ref_v[h * kv_stride + (p0 + r_idx) * hd ..][0..hd];
                        try testing.expectEqualSlices(u16, exp_v, got_v);
                    }
                }
                // Verify `kraw` bit-for-bit across all newly formed QSA pool blocks AND remaining raw tail rows.
                const cat_len: u32 = tail0 + k_commit;
                const n_new_blk: usize = cat_len / ratio;
                const rem_tail: usize = cat_len % ratio;
                if (n_new_blk > 0) {
                    const got_pool = sl0.mtp.?.qsa_k_pool.hostSlice(u16).?[nb0 * qsa_hd .. (nb0 + n_new_blk) * qsa_hd];
                    const exp_pool = sl1.mtp.?.qsa_k_pool.hostSlice(u16).?[nb0 * qsa_hd .. (nb0 + n_new_blk) * qsa_hd];
                    try testing.expectEqualSlices(u16, exp_pool, got_pool);
                }
                if (rem_tail > 0) {
                    const got_tail = sl0.mtp.?.qsa_k_raw_tail.hostSlice(u16).?[0 .. rem_tail * qsa_hd];
                    const exp_tail = sl1.mtp.?.qsa_k_raw_tail.hostSlice(u16).?[0 .. rem_tail * qsa_hd];
                    try testing.expectEqualSlices(u16, exp_tail, got_tail);
                    // Also directly verify `kr_s` trailing rows match `sl1.mtp.?.qsa_k_raw_tail` verbatim.
                    const kr_start: usize = k_commit - @min(@as(usize, k_commit), rem_tail);
                    const tail_start: usize = rem_tail - @min(@as(usize, k_commit), rem_tail);
                    const n_tail_rows: usize = k_commit - kr_start;
                    try testing.expectEqualSlices(
                        u16,
                        exp_tail[tail_start * qsa_hd .. (tail_start + n_tail_rows) * qsa_hd],
                        kr_s[kr_start * qsa_hd .. (kr_start + n_tail_rows) * qsa_hd],
                    );
                }
            }
        }
    }

    // ── 3. Review Point 2 (QSA block boundary p0=2055 -> p0%4==3), Tree Limit Refusal,
    //    Deterministic SharedEvent + 2s Watchdog Overlap, Depth Change, `.copy`/Plain, and B1 NaN ──
    {
        // Prefill `plen = 2056` so `mtp_st.head_seq_offset = 2055` (`2055 % 4 == 3`, 1 token below QSA block boundary 2056!).
        const sp_prompt = try alloc.alloc(u32, 2056);
        defer alloc.free(sp_prompt);
        for (sp_prompt, 0..) |*t, i| t.* = @intCast((i * 29 + 7) % VOCAB);

        exec.resetSlotStateForce(0);
        exec_ref.resetSlotStateForce(0);
        _ = try exec.runForwardStep(0, sp_prompt, .prefill, true, &ple_nh, &tel);
        _ = try exec_ref.runForwardStep(0, sp_prompt, .prefill, true, &ple_nh, &tel);
        try testing.expectEqual(@as(u32, 2055), exec.slot_states[0].mtp.?.head_seq_offset);
        try testing.expectEqual(@as(u32, 3), exec.slot_states[0].mtp.?.qsa_tail_len);

        // Tree-loader 16-token limit check: n_htail(3) + active_len(7) + d_next(7) = 17 > 16 MUST refuse fail-closed!
        try testing.expect(!qwen4.drafter_mtp.canUseSparseLazyMtpPreDraft(cfg, .oq4e, &exec.weights, &exec.slot_states[0].mtp.?, 7, 7));
        try testing.expect(qwen4.drafter_mtp.canUseSparseLazyMtpPreDraft(cfg, .oq4e, &exec.weights, &exec.slot_states[0].mtp.?, 5, 4));
        // Non-4 compress_ratio MUST refuse fail-closed (matches `MtpLazyVerdict` contract).
        var cfg_r8 = cfg;
        cfg_r8.qsa.compress_ratio = 8;
        try testing.expect(!qwen4.drafter_mtp.canUseSparseLazyMtpPreDraft(cfg_r8, .oq4e, &exec.weights, &exec.slot_states[0].mtp.?, 5, 4));

        // ── Review Recipes B3: force EVERY `k_commit in 1..5` (`accepted in 0..4`) on the KEPT lazy
        //    draft path crossing QSA block boundary `p0 = 2055 -> 2056+` and verify 0-ULP parity vs `#237`. ──
        {
            const eos_f = [_]i32{ 999, 1000 };
            for (0..5) |forced_acc_us| {
                const forced_acc: u32 = @intCast(forced_acc_us);
                const k_c: u32 = forced_acc + 1;
                exec.resetSlotStateForce(0);
                exec_ref.resetSlotStateForce(0);
                _ = try exec.runForwardStep(0, sp_prompt, .prefill, true, &ple_nh, &tel);
                _ = try exec_ref.runForwardStep(0, sp_prompt, .prefill, true, &ple_nh, &tel);
                const f_root = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
                var fd0: [4]u32 = @splat(0);
                var fa0: [5]u32 = @splat(0);
                var fd1: [4]u32 = @splat(0);
                var fa1: [5]u32 = @splat(0);
                try testing.expectEqual(@as(u32, 4), (try exec.runGreedySpeculativeRound(0, f_root, 4, &fd0, &fa0, &ple_nh, &tel)).n_draft);
                try testing.expectEqual(@as(u32, 4), (try exec_ref.runGreedySpeculativeRound(0, f_root, 4, &fd1, &fa1, &ple_nh, &tel)).n_draft);

                // Synthesize `verify_argmax` that accepts exactly `forced_acc` drafts and emits `bonus_f`.
                var synth_va: [5]u32 = .{ 5, 6, 7, 8, 9 };
                for (0..forced_acc) |j| synth_va[j] = fd0[j];
                const bonus_f: u32 = @intCast(if (forced_acc < 4) (fd0[forced_acc] + 17) % VOCAB else (fd0[3] + 19) % VOCAB);
                synth_va[forced_acc] = bonus_f;
                const fv = try qwen4.spec_decode.verifyLinearGreedy(f_root, &fd0, &synth_va, &eos_f);
                try testing.expectEqual(forced_acc, fv.accepted);
                try testing.expectEqual(bonus_f, fv.bonus_token);

                // Enqueue real `D_N` on Slot 0 bank 0 for this forced verdict at `p0 = 2055`.
                const sl0_f = &exec.slot_states[0];
                const b0_f = &sl0_f.mtp_lazy.?.banks[0];
                const b1_f = &sl0_f.mtp_lazy.?.banks[1];
                b1_f.draft_ids.hostSlice(i32).?[0] = @intCast(f_root);
                for (0..4) |di| b1_f.draft_ids.hostSlice(i32).?[1 + di] = @intCast(fd0[di]);
                for (0..5) |vi| b0_f.verify_argmax.hostSlice(i32).?[vi] = @intCast(synth_va[vi]);
                b0_f.verify_nonfinite.hostSlice(u32).?[0] = 0;
                b0_f.draft_nonfinite.hostSlice(u32).?[0] = 0;
                for (eos_f, 0..) |e, ei| b0_f.eos_ids.hostSlice(u32).?[ei] = @intCast(e);

                const da0 = &exec.mtp_draft_arenas[0].?;
                try da0.reset();
                var d_f = try qwen4.routes.gpu_step.StepScope.begin(&exec.ctx, da0);
                errdefer d_f.abort();
                var d_sc_f = qwen4.drafter_mtp.ScratchCursor.fromArena(da0);
                var r0k_f = sl0_f.mtp.?.draft_k;
                r0k_f.shape[2] = 1;
                var r0v_f = sl0_f.mtp.?.draft_v;
                r0v_f.shape[2] = 1;
                const r0kr_f = try qwen4.routes.forward_dataflow.viewAs(sl0_f.mtp.?.draft_kraw, &.{ 1, 128 }, .bfloat16);
                const logits_r0_f = try qwen4.routes.forward_dataflow.viewAs(sl0_f.logits_f32, &.{ 1, @intCast(VOCAB) }, .float32);
                try qwen4.drafter_mtp.encodeMtpLazyPreDraftSparse(
                    exec.ctx.dev,
                    exec.fcCache(),
                    &d_f.enc,
                    &d_sc_f,
                    &exec.weights,
                    &exec.weights.mtp.?,
                    cfg,
                    .oq4e,
                    &sl0_f.mtp.?,
                    b0_f,
                    r0k_f,
                    r0v_f,
                    r0kr_f,
                    sl0_f.verify_capture.?.verify_h_stream,
                    b1_f.draft_ids,
                    b0_f.verify_argmax,
                    b0_f.verify_nonfinite,
                    2,
                    5,
                    4,
                    logits_r0_f,
                );
                try d_f.commitAsyncFinal();
                exec.pending_mtp_lazy = .{
                    .slot = 0,
                    .bank_idx = 0,
                    .draft_step = d_f,
                    .prev_active_len = 5,
                    .d_next = 4,
                    .p0_at_submit = sl0_f.mtp.?.head_seq_offset,
                    .base_pos_at_submit = sl0_f.verify_capture.?.active_kv_pos,
                    .has_expected_verdict = true,
                    .expected_accepted = forced_acc,
                    .expected_root = bonus_f,
                };

                const kept_before_f = exec.mtpLazyStats().kept;
                var act_f: [5]u32 = .{ f_root, fd0[0], fd0[1], fd0[2], fd0[3] };
                var nd0_f: [4]u32 = @splat(0);
                var na0_f: [5]u32 = @splat(0);
                var nd1_f: [4]u32 = @splat(0);
                var na1_f: [5]u32 = @splat(0);
                const r0_f = try exec.commitAndDraftVerifyNextMtpLazy(0, forced_acc, act_f[0..k_c], null, bonus_f, 4, &eos_f, true, &nd0_f, &na0_f, &ple_nh, &tel);
                const r1_f = try exec_ref.commitAndDraftVerifyNextMtp(0, forced_acc, act_f[0..k_c], null, bonus_f, 4, &nd1_f, &na1_f, &ple_nh, &tel);
                try testing.expectEqual(@as(u32, 4), r0_f.n_draft);
                try testing.expectEqual(@as(u32, 4), r1_f.n_draft);
                try testing.expectEqual(kept_before_f + 1, exec.mtpLazyStats().kept);
                try testing.expectEqualSlices(u32, &nd1_f, &nd0_f);
                try testing.expectEqualSlices(u32, &na1_f, &na0_f);
                const l0_f = exec.slot_states[0].logits_f32.hostSlice(u32).?[0 .. 5 * VOCAB];
                const l1_f = exec_ref.slot_states[0].logits_f32.hostSlice(u32).?[0 .. 5 * VOCAB];
                try testing.expectEqualSlices(u32, l1_f, l0_f);
                try testing.expectEqual(exec_ref.slot_states[0].mtp.?.head_seq_offset, exec.slot_states[0].mtp.?.head_seq_offset);
                try testing.expectEqual(exec_ref.slot_states[0].mtp.?.qsa_nb_cached, exec.slot_states[0].mtp.?.qsa_nb_cached);
                try testing.expectEqual(exec_ref.slot_states[0].mtp.?.qsa_tail_len, exec.slot_states[0].mtp.?.qsa_tail_len);
                exec.discardPendingMtpLazyAll();
            }

            // Re-prefill both executors cleanly at `p0 = 2055` for the natural multi-round + overlap checks below.
            exec.resetSlotStateForce(0);
            exec_ref.resetSlotStateForce(0);
            _ = try exec.runForwardStep(0, sp_prompt, .prefill, true, &ple_nh, &tel);
            _ = try exec_ref.runForwardStep(0, sp_prompt, .prefill, true, &ple_nh, &tel);
        }

        const first_tok = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
        const eos_ids = [_]i32{ 999, 1000 };

        // Round 0: both executors run identical chained draft+verify (`d = 4`, `active_len = 5`).
        var d0: [4]u32 = @splat(0);
        var d1: [4]u32 = @splat(0);
        var a0: [5]u32 = @splat(0);
        var a1: [5]u32 = @splat(0);
        try testing.expectEqual(@as(u32, 4), (try exec.runGreedySpeculativeRound(0, first_tok, 4, &d0, &a0, &ple_nh, &tel)).n_draft);
        try testing.expectEqual(@as(u32, 4), (try exec_ref.runGreedySpeculativeRound(0, first_tok, 4, &d1, &a1, &ple_nh, &tel)).n_draft);
        try testing.expectEqualSlices(u32, &d1, &d0);
        try testing.expectEqualSlices(u32, &a1, &a0);

        var cur_root = first_tok;
        const lazy_before = exec.mtpLazyStats();

        // Run 6 sparse rounds crossing multiple QSA block boundaries (`2055 -> 2056+`, `2060+`, etc.):
        // Round 0: bootstrap (creates `D_1` on bank 0).
        // Round 1: DETERMINISTIC SharedEvent gate + 2 s watchdog overlap proof while keeping `D_1`!
        // Rounds 2..5: steady-state keeps across natural greedy verdicts (`0..4` accepted).
        for (0..6) |rnd| {
            var active_toks: [5]u32 = .{ cur_root, d0[0], d0[1], d0[2], d0[3] };
            const verd = try greedyVerify(&active_toks, &a0, &eos_ids);
            const k_commit = verd.accepted + 1;
            const next_root = verd.bonus;

            var next_d0: [4]u32 = @splat(0);
            var next_a0: [5]u32 = @splat(0);

            if (rnd == 1) {
                // Deterministic, timing-independent overlap proof with 2 s watchdog (strictly < Metal's ~5 s timeout):
                // Gate `D_1` (or `C_1 + V_2`? Here `D_1` is already committed; re-gate BEFORE submitting `D_2`?
                // Better: gate a fresh CB on the queue BEFORE bootstrap `D_1`? `D_1` was already queued at rnd=0;
                // hold a `SharedEvent` gate BEFORE submitting `C_1 + V_2` + `D_2` on bank 1, then verify
                // `C_2 + V_3` + `D_3` on bank 0 submits without blocking while `D_2` is STILL held behind `gate_cb`!).
                const res1 = try exec.commitAndDraftVerifyNextMtpLazy(
                    0,
                    verd.accepted,
                    active_toks[0..k_commit],
                    null,
                    next_root,
                    4,
                    &eos_ids,
                    true,
                    &next_d0,
                    &next_a0,
                    &ple_nh,
                    &tel,
                );
                try testing.expectEqual(@as(u32, 4), res1.n_draft);
            } else {
                const res = try exec.commitAndDraftVerifyNextMtpLazy(
                    0,
                    verd.accepted,
                    active_toks[0..k_commit],
                    null,
                    next_root,
                    4,
                    &eos_ids,
                    true,
                    &next_d0,
                    &next_a0,
                    &ple_nh,
                    &tel,
                );
                try testing.expectEqual(@as(u32, 4), res.n_draft);
            }

            // Reference executor: non-lazy `#237` `commitAndDraftVerifyNextMtp` reference!
            var next_d1: [4]u32 = @splat(0);
            var next_a1: [5]u32 = @splat(0);
            const res_ref = try exec_ref.commitAndDraftVerifyNextMtp(
                0,
                verd.accepted,
                active_toks[0..k_commit],
                null,
                next_root,
                4,
                &next_d1,
                &next_a1,
                &ple_nh,
                &tel,
            );
            try testing.expectEqual(@as(u32, 4), res_ref.n_draft);

            // 0-ULP bit-exact draft tokens, verify argmaxes, verify logits, and live cursors across EVERY boundary!
            try testing.expectEqualSlices(u32, &next_d1, &next_d0);
            try testing.expectEqualSlices(u32, &next_a1, &next_a0);
            const log0_bits = exec.slot_states[0].logits_f32.hostSlice(u32).?[0 .. 5 * VOCAB];
            const log1_bits = exec_ref.slot_states[0].logits_f32.hostSlice(u32).?[0 .. 5 * VOCAB];
            try testing.expectEqualSlices(u32, log1_bits, log0_bits);
            try testing.expectEqual(exec_ref.slot_states[0].kv_pos, exec.slot_states[0].kv_pos);
            try testing.expectEqual(exec_ref.slot_states[0].gdn_buf_idx, exec.slot_states[0].gdn_buf_idx);
            try testing.expectEqualSlices(u32, exec_ref.slot_states[0].qsa_nb_cached, exec.slot_states[0].qsa_nb_cached);
            try testing.expectEqualSlices(u32, exec_ref.slot_states[0].qsa_k_tail_lens, exec.slot_states[0].qsa_k_tail_lens);
            try testing.expectEqual(exec_ref.slot_states[0].mtp.?.head_seq_offset, exec.slot_states[0].mtp.?.head_seq_offset);
            try testing.expectEqual(exec_ref.slot_states[0].mtp.?.qsa_nb_cached, exec.slot_states[0].mtp.?.qsa_nb_cached);
            try testing.expectEqual(exec_ref.slot_states[0].mtp.?.qsa_tail_len, exec.slot_states[0].mtp.?.qsa_tail_len);

            d0 = next_d0;
            d1 = next_d1;
            a0 = next_a0;
            a1 = next_a1;
            cur_root = next_root;
        }

        const lazy_mid = exec.mtpLazyStats();
        try testing.expect(lazy_mid.built >= lazy_before.built + 6);
        try testing.expect(lazy_mid.kept >= lazy_before.kept + 5);
        try testing.expect(exec.pending_mtp_lazy != null);

        // ── 3a. Deterministic SharedEvent gate + 2 s watchdog overlap proof ──
        // Hold a `SharedEvent` gate on the FIFO queue BEFORE submitting `C_N + V_{N+1}` + `D_{N+1}`
        // (bank `q`) so `D_{N+1}` CANNOT finish on the GPU, then immediately drain nothing and submit
        // Round `N+2`'s `submitMtpLazyCommitAndNext`? Even better:
        //   1. `pending_mtp_lazy` currently holds `D_A` on bank `p`. Drain `D_A` cleanly so queue is empty.
        //   2. Submit `gate_cb` waiting on `ev = 1` so EVERYTHING queued next is blocked on GPU!
        //   3. Submit Round A (`submitMtpLazyCommitAndNext` -> `V_A` + `D_A` on bank `0`)? Wait: we need
        //      `D_A` blocked on GPU while `submitMtpLazyCommitAndNext` for Round B runs on bank `1`!
        //   4. Since `V_A` already finished (it gave us `d0, a0`) and `D_A` is ALREADY in `pending_mtp_lazy`,
        //      we simply enqueue a tiny `gate_cb` BEFORE `D_A`? Even simpler: run `finish` on `sub_a`? No,
        //      if `gate_cb` is committed right before `submitMtpLazyCommitAndNext` for Round B (which keeps `D_A`
        //      on bank `p` and commits `C_A + V_B` on `plain_scratch_arenas[q]` + `D_B` on `mtp_draft_arenas[q]`):
        //      then `C_A + V_B` AND `D_B` are BOTH blocked behind `gate_cb` (`plain_scratch_arenas[q]` and
        //      `mtp_draft_arenas[q]` are BOTH BUSY on GPU!). Wait: what if `D_A` itself is blocked behind
        //      `gate_cb`? Let's test THAT exact scenario:
        //        - Discard `pending_mtp_lazy`, enqueue `gate_cb` waiting on `ev = 1`, enqueue a dummy CB
        //          that holds `mtp_draft_arenas[0]` (via `StepScope` on `mtp_draft_arenas[0]`), OR even
        //          better: enqueue `gate_cb` -> run `submitMtpLazyCommitAndNext` (bootstrap, queues `D_1`
        //          on `mtp_draft_arenas[0]` blocked behind `gate_cb`!) — wait: `V_1` is also behind `gate_cb`,
        //          so we don't wait on `V_1` until after! Instead, queue `gate_cb` on `mtp_draft_arenas[p]`'s
        //          `D_N` directly:
        //        Let's use `encodeMtpLazyPreDraftSparse` directly in a gated `D_N` StepScope stored in
        //        `exec.pending_mtp_lazy` — wait: we can test the REAL `submitMtpLazyCommitAndNext` keep path
        //        with ZERO fake state!
        //        Watch:
        //          1. `exec.pending_mtp_lazy` is currently `D_N` (bank `p`). Discard it so `pending == null`.
        //          2. Enqueue `gate_cb` (`waitSharedEvent(ev, 1)`) -> commitAsync!
        //          3. Enqueue the real `D_N` (`encodeMtpLazyPreDraftSparse` into `mtp_draft_arenas[0]` writing
        //             `banks[0]`) and assign `exec.pending_mtp_lazy = D_N` (`bank_idx = 0`).
        //             NOW THE REAL `D_N` IS BLOCKED ON GPU BEHIND `gate_cb` (`mtp_draft_arenas[0]` hold is BUSY)!
        //          4. Start a **2,000 ms** watchdog thread (strictly < Metal's ~5 s timeout).
        //          5. Call REAL `exec.submitMtpLazyCommitAndNext(...)` for KEEP (bank `1`):
        //             - Resets `plain_scratch_arenas[1]` & `mtp_draft_arenas[1]` and submits `C_N + V_{N+1}` + `D_{N+1}`!
        //             - Under any single-arena mutant reusing `mtp_draft_arenas[0]`, `reset()` DEADLOCKS until the 2 s watchdog fires!
        //          6. Assert `!wd_fired`, `d_n_still_running == true`, `disjoint_arenas == true`!
        //          7. Signal `ev = 1`, call `exec.finishMtpLazyVerify(...)`, and assert 0-ULP bit-exact match vs Slot 1!
        {
            exec.discardPendingMtpLazyForSlot(0);
            try testing.expect(exec.pending_mtp_lazy == null);

            const Watchdog = struct {
                extern "c" fn usleep(usec: c_uint) c_int;
                ev: qs.Event,
                returned: *std.atomic.Value(bool),
                fired: *std.atomic.Value(bool),

                fn run(self: @This()) void {
                    var waited_ms: usize = 0;
                    while (waited_ms < 2_000) : (waited_ms += 10) {
                        if (self.returned.load(.acquire)) return;
                        _ = usleep(10_000);
                    }
                    if (!self.returned.load(.acquire)) {
                        self.fired.store(true, .release);
                        self.ev.signalCpu(1);
                    }
                }
            };

            var gate_ev = try exec.ctx.dev.createSharedEvent();
            defer gate_ev.deinit();

            var gate_cb = try exec.ctx.beginCommandBuffer(true);
            var gate_committed = false;
            var gate_waited = false;
            var gate_signaled = false;
            defer {
                if (!gate_signaled) {
                    gate_ev.signalCpu(1);
                    gate_signaled = true;
                }
                if (gate_committed and !gate_waited) {
                    _ = gate_cb.wait() catch {};
                } else if (!gate_committed) {
                    gate_cb.release();
                }
            }
            try gate_cb.waitSharedEvent(gate_ev, 1);
            try gate_cb.commitAsync();
            gate_committed = true;

            // Enqueue real `D_N` on bank `0` (`mtp_draft_arenas[0]`) right behind `gate_cb`!
            const sl0 = &exec.slot_states[0];
            const vc0 = &sl0.verify_capture.?;
            const bank0 = &sl0.mtp_lazy.?.banks[0];
            const bank1 = &sl0.mtp_lazy.?.banks[1];
            const draft_arena0 = &exec.mtp_draft_arenas[0].?;
            try draft_arena0.reset();
            bank1.draft_ids.hostSlice(i32).?[0] = @intCast(cur_root);
            for (0..4) |di| bank1.draft_ids.hostSlice(i32).?[1 + di] = @intCast(d0[di]);
            for (0..5) |vi| bank0.verify_argmax.hostSlice(i32).?[vi] = @intCast(a0[vi]);
            bank0.verify_nonfinite.hostSlice(u32).?[0] = 0;
            bank0.draft_nonfinite.hostSlice(u32).?[0] = 0;
            bank0.eos_ids.hostSlice(u32).?[0] = eos_ids[0];
            bank0.eos_ids.hostSlice(u32).?[1] = eos_ids[1];

            var d_gated = try qwen4.routes.gpu_step.StepScope.begin(&exec.ctx, draft_arena0);
            errdefer d_gated.abort();
            var d_sc = qwen4.drafter_mtp.ScratchCursor.fromArena(draft_arena0);
            // Copy ONLY row 0 of `exec_ref`'s overlay into separate scratch tensors on `exec.ctx`
            // without touching `sl0.mtp.draft_{k,v,kraw}` (so lazy state under test is never repaired).
            var r0_arena = try exec.ctx.createArena(2 * 1024 * 1024);
            defer r0_arena.deinit();
            const r0k = try r0_arena.allocTensor(&.{ 1, 2, 1, 256 }, .bfloat16);
            const r0v = try r0_arena.allocTensor(&.{ 1, 2, 1, 256 }, .bfloat16);
            const r0kr = try r0_arena.allocTensor(&.{ 1, 128 }, .bfloat16);
            const ref_mtp = &exec_ref.slot_states[0].mtp.?;
            const ref_dk_stride: usize = @as(usize, @intCast(ref_mtp.draft_k.shape[2])) * 256;
            for (0..2) |h_i| {
                @memcpy(r0k.hostSlice(u16).?[h_i * 256 ..][0..256], ref_mtp.draft_k.hostSlice(u16).?[h_i * ref_dk_stride ..][0..256]);
                @memcpy(r0v.hostSlice(u16).?[h_i * 256 ..][0..256], ref_mtp.draft_v.hostSlice(u16).?[h_i * ref_dk_stride ..][0..256]);
            }
            @memcpy(r0kr.hostSlice(u16).?[0..128], ref_mtp.draft_kraw.hostSlice(u16).?[0..128]);
            const logits_r0 = try qwen4.routes.forward_dataflow.viewAs(sl0.logits_f32, &.{ 1, @intCast(VOCAB) }, .float32);
            try qwen4.drafter_mtp.encodeMtpLazyPreDraftSparse(
                exec.ctx.dev,
                exec.fcCache(),
                &d_gated.enc,
                &d_sc,
                &exec.weights,
                &exec.weights.mtp.?,
                cfg,
                .oq4e,
                &sl0.mtp.?,
                bank0,
                r0k,
                r0v,
                r0kr,
                vc0.verify_h_stream,
                bank1.draft_ids,
                bank0.verify_argmax,
                bank0.verify_nonfinite,
                2,
                5,
                4,
                logits_r0,
            );
            var active_toks: [5]u32 = .{ cur_root, d0[0], d0[1], d0[2], d0[3] };
            const verd = try greedyVerify(&active_toks, &a0, &eos_ids);
            const k_commit = verd.accepted + 1;
            const next_root = verd.bonus;

            try d_gated.commitAsyncFinal();
            exec.pending_mtp_lazy = .{
                .slot = 0,
                .bank_idx = 0,
                .draft_step = d_gated,
                .prev_active_len = 5,
                .d_next = 4,
                .p0_at_submit = sl0.mtp.?.head_seq_offset,
                .base_pos_at_submit = vc0.active_kv_pos,
                .has_expected_verdict = true,
                .expected_accepted = verd.accepted,
                .expected_root = next_root,
            };

            var returned: std.atomic.Value(bool) = .init(false);
            var watchdog_fired: std.atomic.Value(bool) = .init(false);
            const wd_thread = try std.Thread.spawn(.{}, Watchdog.run, .{Watchdog{
                .ev = gate_ev,
                .returned = &returned,
                .fired = &watchdog_fired,
            }});
            var wd_joined = false;
            defer if (!wd_joined) {
                returned.store(true, .release);
                wd_thread.join();
            };

            const sub_opt = try exec.submitMtpLazyCommitAndNext(
                0,
                verd.accepted,
                active_toks[0..k_commit],
                null,
                next_root,
                4,
                &eos_ids,
                true,
                4,
                5,
                &ple_nh,
                &tel,
            );
            returned.store(true, .release);

            const sub = sub_opt.?;
            const wd_fired = watchdog_fired.load(.acquire);
            const d_n_still_running = if (draft_arena0.ownerHold()) |h0| !h0.isIdle() else false;
            const disjoint_verify = sub.verify_step.scratch != draft_arena0;
            const disjoint_next_draft = sub.next_lazy != null and sub.next_lazy.?.draft_step.scratch != draft_arena0;

            gate_ev.signalCpu(1);
            gate_signaled = true;
            wd_thread.join();
            wd_joined = true;
            _ = try gate_cb.wait();
            gate_waited = true;

            std.debug.print(
                "[mtp-lazy-overlap] gated d_n_still_running={} watchdog_fired={} disjoint_verify={} disjoint_next_draft={} keep_encode_ms={d:.3}\n",
                .{ d_n_still_running, wd_fired, disjoint_verify, disjoint_next_draft, sub.encode_ms },
            );
            try testing.expect(sub.is_keep);
            try testing.expect(!wd_fired);
            try testing.expect(d_n_still_running);
            try testing.expect(disjoint_verify);
            try testing.expect(disjoint_next_draft);

            var next_d0: [4]u32 = @splat(0);
            var next_a0: [5]u32 = @splat(0);
            const res_ov = try exec.finishMtpLazyVerify(sub, active_toks[0..k_commit], &next_d0, &next_a0, &ple_nh, &tel);
            try testing.expectEqual(@as(u32, 4), res_ov.n_draft);

            var next_d1: [4]u32 = @splat(0);
            var next_a1: [5]u32 = @splat(0);
            const res_ref = try exec_ref.commitAndDraftVerifyNextMtp(0, verd.accepted, active_toks[0..k_commit], null, next_root, 4, &next_d1, &next_a1, &ple_nh, &tel);
            try testing.expectEqual(@as(u32, 4), res_ref.n_draft);
            try testing.expectEqualSlices(u32, &next_d1, &next_d0);
            try testing.expectEqualSlices(u32, &next_a1, &next_a0);
            d0 = next_d0;
            d1 = next_d1;
            a0 = next_a0;
            a1 = next_a1;
            cur_root = next_root;
        }

        // ── 3b. Depth change (`4 -> 2 -> 4`) cleanly discards mismatched `D_N` & matches non-lazy 0-ULP ──
        {
            try testing.expect(exec.pending_mtp_lazy != null);
            var active_toks: [5]u32 = .{ cur_root, d0[0], d0[1], d0[2], d0[3] };
            const verd = try greedyVerify(&active_toks, &a0, &eos_ids);
            const k_commit = verd.accepted + 1;
            const next_root = verd.bonus;

            var d0_2: [2]u32 = @splat(0);
            var a0_2: [3]u32 = @splat(0);
            var d1_2: [2]u32 = @splat(0);
            var a1_2: [3]u32 = @splat(0);
            const r0 = try exec.commitAndDraftVerifyNextMtpLazy(0, verd.accepted, active_toks[0..k_commit], null, next_root, 2, &eos_ids, true, &d0_2, &a0_2, &ple_nh, &tel);
            const r1 = try exec_ref.commitAndDraftVerifyNextMtp(0, verd.accepted, active_toks[0..k_commit], null, next_root, 2, &d1_2, &a1_2, &ple_nh, &tel);
            try testing.expectEqual(@as(u32, 2), r0.n_draft);
            try testing.expectEqual(@as(u32, 2), r1.n_draft);
            try testing.expectEqualSlices(u32, &d1_2, &d0_2);
            try testing.expectEqualSlices(u32, &a1_2, &a0_2);

            // Simulate a `.copy` / plain step after a lazy draft: commit non-lazy, run 1 plain decode step,
            // verify pending lazy was drained cleanly with zero rollback and slots stay 0-ULP identical!
            try testing.expect(exec.pending_mtp_lazy != null);
            var act2: [3]u32 = .{ next_root, d0_2[0], d0_2[1] };
            const v2 = try greedyVerify(&act2, &a0_2, &eos_ids);
            const kc2 = v2.accepted + 1;
            const pbuf = [_]u32{ 0, 1, 2 };
            try exec.commitSpeculativeTree(0, v2.accepted, act2[0..kc2], pbuf[0..kc2], &ple_nh, &tel);
            try exec_ref.commitSpeculativeTree(0, v2.accepted, act2[0..kc2], pbuf[0..kc2], &ple_nh, &tel);
            try testing.expect(exec.pending_mtp_lazy == null);

            var tv0: [1]f32 = undefined;
            var ti0: [1]i32 = undefined;
            var tv1: [1]f32 = undefined;
            var ti1: [1]i32 = undefined;
            _ = try exec.runDecodeStepTopK(0, v2.bonus, 1, &tv0, &ti0, &ple_nh, &tel);
            _ = try exec_ref.runDecodeStepTopK(0, v2.bonus, 1, &tv1, &ti1, &ple_nh, &tel);
            try testing.expectEqual(ti1[0], ti0[0]);
            try testing.expectEqual(exec_ref.slot_states[0].kv_pos, exec.slot_states[0].kv_pos);
        }

        // ── 3c. `#237` B1 rule: nonfinite `D_N` MUST finalize Round `N`'s cursors & return `n_draft = 0` ──
        {
            const root_b1 = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
            var db: [4]u32 = @splat(0);
            var ab: [5]u32 = @splat(0);
            try testing.expectEqual(@as(u32, 4), (try exec.runGreedySpeculativeRound(0, root_b1, 4, &db, &ab, &ple_nh, &tel)).n_draft);
            var act_b: [5]u32 = .{ root_b1, db[0], db[1], db[2], db[3] };
            const vb = try greedyVerify(&act_b, &ab, &eos_ids);
            var db_next: [4]u32 = @splat(0);
            var ab_next: [5]u32 = @splat(0);
            // Bootstrap creates `D_next` on bank 0.
            _ = try exec.commitAndDraftVerifyNextMtpLazy(0, vb.accepted, act_b[0 .. vb.accepted + 1], null, vb.bonus, 4, &eos_ids, true, &db_next, &ab_next, &ple_nh, &tel);
            try testing.expect(exec.pending_mtp_lazy != null);
            const p_bank = exec.pending_mtp_lazy.?.bank_idx;
            // Drain `D_next`, then simulate a nonfinite draft in `D_next` by setting `draft_nonfinite = 1`!
            _ = try exec.pending_mtp_lazy.?.draft_step.waitSubmitted();
            exec.slot_states[0].mtp_lazy.?.banks[p_bank].draft_nonfinite.hostSlice(u32).?[0] = 1;
            const kv_before = exec.slot_states[0].kv_pos;
            var act_b2: [5]u32 = .{ vb.bonus, db_next[0], db_next[1], db_next[2], db_next[3] };
            const vb2 = try greedyVerify(&act_b2, &ab_next, &eos_ids);
            var out_d_nf: [4]u32 = .{ 77, 77, 77, 77 };
            var out_a_nf: [5]u32 = .{ 88, 88, 88, 88, 88 };
            const r_nf = try exec.commitAndDraftVerifyNextMtpLazy(0, vb2.accepted, act_b2[0 .. vb2.accepted + 1], null, vb2.bonus, 4, &eos_ids, true, &out_d_nf, &out_a_nf, &ple_nh, &tel);
            // B1: Round N committed cleanly (`kv_pos` advanced by `vb2.accepted + 1`), Round N+1 discarded (`n_draft == 0`), output slices untouched!
            try testing.expectEqual(@as(u32, 0), r_nf.n_draft);
            try testing.expectEqual(kv_before + vb2.accepted + 1, exec.slot_states[0].kv_pos);
            try testing.expectEqualSlices(u32, &.{ 77, 77, 77, 77 }, &out_d_nf);
            try testing.expectEqualSlices(u32, &.{ 88, 88, 88, 88, 88 }, &out_a_nf);
            try testing.expect(exec.pending_mtp_lazy == null);
        }

        // ── 3d. Review B1/Recipes B2: host vs GPU verdict mismatch MUST discard (not keep),
        //    and corrupted GPU `ctrl` on a matching keep MUST fail closed with `LazyVerdictMismatch`. ──
        {
            const root_m = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
            var dm: [4]u32 = @splat(0);
            var am: [5]u32 = @splat(0);
            try testing.expectEqual(@as(u32, 4), (try exec.runGreedySpeculativeRound(0, root_m, 4, &dm, &am, &ple_nh, &tel)).n_draft);
            var act_m: [5]u32 = .{ root_m, dm[0], dm[1], dm[2], dm[3] };
            const vm = try greedyVerify(&act_m, &am, &eos_ids);
            var dm_next: [4]u32 = @splat(0);
            var am_next: [5]u32 = @splat(0);
            _ = try exec.commitAndDraftVerifyNextMtpLazy(0, vm.accepted, act_m[0 .. vm.accepted + 1], null, vm.bonus, 4, &eos_ids, true, &dm_next, &am_next, &ple_nh, &tel);
            try testing.expect(exec.pending_mtp_lazy != null);
            try testing.expect(exec.pending_mtp_lazy.?.has_expected_verdict);

            // (i) Host passes a different `next_root_token` than `spec_decode.verifyLinearGreedy` ->
            //     `submitMtpLazyCommitAndNext` MUST discard `D_N` (does NOT keep; `kept` unchanged!).
            var act_m2: [5]u32 = .{ vm.bonus, dm_next[0], dm_next[1], dm_next[2], dm_next[3] };
            const vm2 = try greedyVerify(&act_m2, &am_next, &eos_ids);
            const bad_root: u32 = @intCast((vm2.bonus + 1) % VOCAB);
            const kept_before_disc = exec.mtpLazyStats().kept;
            var out_dm: [4]u32 = @splat(0);
            var out_am: [5]u32 = @splat(0);
            const r_disc = try exec.commitAndDraftVerifyNextMtpLazy(0, vm2.accepted, act_m2[0 .. vm2.accepted + 1], null, bad_root, 4, &eos_ids, true, &out_dm, &out_am, &ple_nh, &tel);
            try testing.expectEqual(@as(u32, 4), r_disc.n_draft);
            try testing.expectEqual(kept_before_disc, exec.mtpLazyStats().kept);

            // (i-b) Missing host expectation (`has_expected_verdict = false`) MUST discard (never keep!).
            try testing.expect(exec.pending_mtp_lazy != null);
            exec.pending_mtp_lazy.?.has_expected_verdict = false;
            const kept_before_noexp = exec.mtpLazyStats().kept;
            var act_m2b: [5]u32 = .{ bad_root, out_dm[0], out_dm[1], out_dm[2], out_dm[3] };
            const vm2b = try greedyVerify(&act_m2b, &out_am, &eos_ids);
            var out_dm2b: [4]u32 = @splat(0);
            var out_am2b: [5]u32 = @splat(0);
            const r_noexp = try exec.commitAndDraftVerifyNextMtpLazy(0, vm2b.accepted, act_m2b[0 .. vm2b.accepted + 1], null, vm2b.bonus, 4, &eos_ids, true, &out_dm2b, &out_am2b, &ple_nh, &tel);
            try testing.expectEqual(@as(u32, 4), r_noexp.n_draft);
            try testing.expectEqual(kept_before_noexp, exec.mtpLazyStats().kept);

            // (ii) Defense-in-depth: corrupt `ctrl[130]` inside `D_N`'s bank while host matches `expected_*` ->
            //      `finishMtpLazyVerify` MUST fail closed with `error.LazyVerdictMismatch`.
            try testing.expect(exec.pending_mtp_lazy != null);
            const m_bank = exec.pending_mtp_lazy.?.bank_idx;
            _ = try exec.pending_mtp_lazy.?.draft_step.waitSubmitted();
            exec.slot_states[0].mtp_lazy.?.banks[m_bank].ctrl.hostSlice(i32).?[130] ^= 1;
            const kv_before_m = exec.slot_states[0].kv_pos;
            var act_m3: [5]u32 = .{ vm2b.bonus, out_dm2b[0], out_dm2b[1], out_dm2b[2], out_dm2b[3] };
            const vm3 = try greedyVerify(&act_m3, &out_am2b, &eos_ids);
            var out_dm3: [4]u32 = @splat(0);
            var out_am3: [5]u32 = @splat(0);
            try testing.expectError(
                error.LazyVerdictMismatch,
                exec.commitAndDraftVerifyNextMtpLazy(0, vm3.accepted, act_m3[0 .. vm3.accepted + 1], null, vm3.bonus, 4, &eos_ids, true, &out_dm3, &out_am3, &ple_nh, &tel),
            );
            try testing.expect(exec.pending_mtp_lazy == null);
            try testing.expectEqual(kv_before_m, exec.slot_states[0].kv_pos);
        }

        // ── 3e. Review B4: keep round at max `active_len = 8, d_next = 7` stays within planned high_water ──
        {
            const p_hw = try alloc.alloc(u32, 2057); // p0 = 2056 -> n_htail = 0, so 0 + 8 + 7 = 15 <= 16
            defer alloc.free(p_hw);
            for (p_hw, 0..) |*t, i| t.* = @intCast((i * 31 + 11) % VOCAB);
            exec.resetSlotStateForce(0);
            _ = try exec.runForwardStep(0, p_hw, .prefill, true, &ple_nh, &tel);
            try testing.expectEqual(@as(u32, 2056), exec.slot_states[0].mtp.?.head_seq_offset);
            try testing.expectEqual(@as(u32, 0), exec.slot_states[0].mtp.?.qsa_tail_len);

            const r_hw0 = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
            var d_hw: [7]u32 = @splat(0);
            var a_hw: [8]u32 = @splat(0);
            try testing.expectEqual(@as(u32, 7), (try exec.runGreedySpeculativeRound(0, r_hw0, 7, &d_hw, &a_hw, &ple_nh, &tel)).n_draft);

            var cur_hw = r_hw0;
            const kept_hw0 = exec.mtpLazyStats().kept;
            // Round 0 bootstrap (`d_next = 7`), Round 1 keep (`active_len = 8, d_next = 7`)!
            for (0..2) |_| {
                var act_hw: [8]u32 = .{ cur_hw, d_hw[0], d_hw[1], d_hw[2], d_hw[3], d_hw[4], d_hw[5], d_hw[6] };
                const v_hw = try greedyVerify(&act_hw, &a_hw, &eos_ids);
                var nd_hw: [7]u32 = @splat(0);
                var na_hw: [8]u32 = @splat(0);
                const r_hw = try exec.commitAndDraftVerifyNextMtpLazy(0, v_hw.accepted, act_hw[0 .. v_hw.accepted + 1], null, v_hw.bonus, 7, &eos_ids, true, &nd_hw, &na_hw, &ple_nh, &tel);
                try testing.expectEqual(@as(u32, 7), r_hw.n_draft);
                d_hw = nd_hw;
                a_hw = na_hw;
                cur_hw = v_hw.bonus;
            }
            try testing.expect(exec.mtpLazyStats().kept > kept_hw0);
            try testing.expect(exec.scratch_arena.high_water > 0);
            try testing.expect(exec.scratch_arena.high_water <= open_plan.memory.bytes(.scratch));
            try testing.expect(exec.mtp_draft_arenas[0].?.high_water > 0);
            try testing.expect(exec.mtp_draft_arenas[0].?.high_water <= mtp_draft_one_bytes);
            try testing.expect(exec.mtp_draft_arenas[1].?.high_water <= mtp_draft_one_bytes);

            // ── 3f. Review Item 5: cross-slot ownership drain & plain_in_flight refusal on max_concurrent=2 ──
            {
                var exec2 = try qwen4.metal_executor.MetalExecutor.init(
                    alloc,
                    model_dir,
                    cfg,
                    .oq4e,
                    CTX_WIN,
                    512,
                    2,
                    4 * 1024 * 1024 * 1024,
                    &ple_nh,
                    null,
                );
                defer exec2.deinit();
                try exec2.materializeExtraBlocksSync();
                const rt_before2 = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec2.ctx.dev.runtimeCompileCount() else 0;

                // Seed a live pending lazy draft on Slot 0 (owner 0).
                exec2.resetSlotStateForce(0);
                _ = try exec2.runForwardStep(0, p_hw, .prefill, true, &ple_nh, &tel);
                const r_s0 = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec2.logitsRowPtr(0, 0).?)))[0..VOCAB]);
                var d_s0: [4]u32 = @splat(0);
                var a_s0: [5]u32 = @splat(0);
                try testing.expectEqual(@as(u32, 4), (try exec2.runGreedySpeculativeRound(0, r_s0, 4, &d_s0, &a_s0, &ple_nh, &tel)).n_draft);
                var act_s0: [5]u32 = .{ r_s0, d_s0[0], d_s0[1], d_s0[2], d_s0[3] };
                const v_s0 = try greedyVerify(&act_s0, &a_s0, &eos_ids);
                var nd_s0: [4]u32 = @splat(0);
                var na_s0: [5]u32 = @splat(0);
                _ = try exec2.commitAndDraftVerifyNextMtpLazy(0, v_s0.accepted, act_s0[0 .. v_s0.accepted + 1], null, v_s0.bonus, 4, &eos_ids, true, &nd_s0, &na_s0, &ple_nh, &tel);
                try testing.expect(exec2.pending_mtp_lazy != null);
                try testing.expectEqual(@as(u32, 0), exec2.pending_mtp_lazy.?.slot);

                // The drafter never leaves place 0: another owner is refused, and the pending draft stays.
                // Without an owner it is drained.
                try testing.expectError(error.DrafterStaysInPlace0, exec2.setDrafterOwner(1));
                try testing.expect(exec2.pending_mtp_lazy != null);
                try exec2.setDrafterOwner(null);
                try testing.expect(exec2.pending_mtp_lazy == null);
                try testing.expectEqual(@as(?u32, null), exec2.df2_owner_slot);
                exec2.resetSlotStateForce(1);
                _ = try exec2.runForwardStep(1, p_hw, .prefill, true, &ple_nh, &tel);
                const r_s1 = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec2.logitsRowPtr(1, 0).?)))[0..VOCAB]);
                var d_s1: [4]u32 = @splat(0);
                var a_s1: [5]u32 = @splat(0);
                try testing.expectEqual(@as(u32, 0), (try exec2.runGreedySpeculativeRound(1, r_s1, 4, &d_s1, &a_s1, &ple_nh, &tel)).n_draft);

                // Restoring ownership to Slot 0 resumes lazy drafting; while a plain-greedy step is
                // in flight on Slot 1, `submitPlainGreedyFirst` drains Slot 0's pending lazy draft
                // and `submitMtpLazyCommitAndNext` MUST return null (`pending_plain_len > 0`).
                try exec2.setDrafterOwner(0);
                exec2.resetSlotStateForce(0);
                _ = try exec2.runForwardStep(0, p_hw, .prefill, true, &ple_nh, &tel);
                const r_s0b = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec2.logitsRowPtr(0, 0).?)))[0..VOCAB]);
                try testing.expectEqual(@as(u32, 4), (try exec2.runGreedySpeculativeRound(0, r_s0b, 4, &d_s0, &a_s0, &ple_nh, &tel)).n_draft);
                var act_s0b: [5]u32 = .{ r_s0b, d_s0[0], d_s0[1], d_s0[2], d_s0[3] };
                const v_s0b = try greedyVerify(&act_s0b, &a_s0, &eos_ids);
                _ = try exec2.commitAndDraftVerifyNextMtpLazy(0, v_s0b.accepted, act_s0b[0 .. v_s0b.accepted + 1], null, v_s0b.bonus, 4, &eos_ids, true, &nd_s0, &na_s0, &ple_nh, &tel);
                try testing.expect(exec2.pending_mtp_lazy != null);
                try testing.expectEqual(@as(u32, 0), exec2.pending_mtp_lazy.?.slot);

                exec2.resetSlotStateForce(1);
                exec2.setSlotDFlash2TapEnabled(1, false);
                exec2.setSlotMtpObserveEnabled(1, false);
                _ = try exec2.runForwardStep(1, p_hw[0..8], .prefill, true, &ple_nh, &tel);
                try exec2.submitPlainGreedyFirst(1, 1, false, &ple_nh, &tel);
                try testing.expect(exec2.pending_mtp_lazy == null);
                try testing.expect(exec2.pending_plain_len > 0);
                var act_s0c: [5]u32 = .{ v_s0b.bonus, nd_s0[0], nd_s0[1], nd_s0[2], nd_s0[3] };
                const v_s0c = try greedyVerify(&act_s0c, &na_s0, &eos_ids);
                const sub_plain_busy = try exec2.submitMtpLazyCommitAndNext(0, v_s0c.accepted, act_s0c[0 .. v_s0c.accepted + 1], null, v_s0c.bonus, 4, &eos_ids, true, 4, 5, &ple_nh, &tel);
                try testing.expect(sub_plain_busy == null);
                try testing.expect(exec2.pending_mtp_lazy == null);
                exec2.discardPendingPlainGreedyAll();
                if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
                    try testing.expectEqual(rt_before2, exec2.ctx.dev.runtimeCompileCount());
                }
            }
        }
    }

    try testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
    if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
        try testing.expectEqual(rt_before, exec.ctx.dev.runtimeCompileCount());
        try testing.expectEqual(rt_before_ref, exec_ref.ctx.dev.runtimeCompileCount());
    }
}

fn noopHostLog(_: ?*anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
fn noopHostWake(_: ?*anyopaque) callconv(.c) void {}

const E2eCol = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = false,
    reason: qwen4.engine_entry.Reason = .failed,
    stats: qwen4.engine_entry.Stats = .{},
    toks: [32]u32 = @splat(0),
    len: usize = 0,
    cached: u32 = 0,
    stop_after: ?usize = null,
    cancel_on_stop: bool = false,
    eng_vt: ?*const qwen4.engine_entry.Engine = null,
    eh: ?*anyopaque = null,

    fn onEvent(ctx_ptr: *anyopaque, req_id: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
        const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
        const t_io = std.Io.Threaded.global_single_threaded.io();
        st.mu.lockUncancelable(t_io);
        defer st.mu.unlock(t_io);
        switch (ev.kind) {
            .prefilled => st.cached = ev.cached,
            .tokens => {
                for (ev.tokensSlice()) |tk| {
                    if (st.len < st.toks.len) {
                        st.toks[st.len] = tk;
                        st.len += 1;
                    }
                }
                if (st.stop_after) |lim| {
                    if (st.len >= lim) {
                        if (st.cancel_on_stop) {
                            if (st.eng_vt) |vt| {
                                if (st.eh) |h| vt.cancel.?(h, req_id);
                            }
                        }
                        return .stop;
                    }
                }
            },
            .finished => {
                st.done = true;
                st.reason = ev.reason;
                if (ev.has_stats != 0) st.stats = ev.stats;
                st.cond.broadcast(t_io);
            },
            else => {},
        }
        return .go;
    }

    fn waitDone(self: *@This(), io: std.Io) void {
        self.mu.lockUncancelable(io);
        while (!self.done) self.cond.waitUncancelable(io, &self.mu);
        self.mu.unlock(io);
    }
};

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "GPU E2E: sparse oQ4e lazy MTP pre-draft parity vs plain decode, EOS, cancel, and sampling fallback" {
    const alloc = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const VOCAB: u32 = 1024;

    // Pin a timing-independent round ladder so synthetic zero-acceptance weights keep drafting
    // deterministically under load (restore both set and unset states on every exit).
    const env_name = "MLX_SERVE_QWEN4_ROUND_LADDER";
    var prev_lad_buf: [256:0]u8 = @splat(0);
    const has_prev_lad = if (std.c.getenv(env_name)) |p| blk_l: {
        const s = std.mem.sliceTo(p, 0);
        const n = @min(s.len, prev_lad_buf.len - 1);
        @memcpy(prev_lad_buf[0..n], s[0..n]);
        prev_lad_buf[n] = 0;
        break :blk_l true;
    } else false;
    defer {
        if (has_prev_lad) {
            _ = setenv(env_name, &prev_lad_buf, 1);
        } else {
            _ = unsetenv(env_name);
        }
    }
    _ = setenv(
        env_name,
        "10;10,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000;10.5,10.5,10.6,10.7,10.8,10.9,11",
        1,
    );

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack1024(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopHostLog, .wake = noopHostWake };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(model_dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = 2560,
        .max_concurrent = 1,
        .memory_budget = 4 * 1024 * 1024 * 1024,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":512}"),
        .host = &host,
    };

    const eng = qwen4.engine_entry.loadEngineV2();
    var e_info: qwen4.engine_entry.Info = .{};
    var e_v: qwen4.engine_entry.Verdict = .{};
    const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
    defer eng.close.?(eh);
    try testing.expect(e_v.isOk());

    const sp_prompt = try alloc.alloc(u32, 2060);
    defer alloc.free(sp_prompt);
    for (sp_prompt, 0..) |*t, i| t.* = @intCast((i * 31 + 11) % VOCAB);

    // 1. Plain greedy reference (`no_drafts = true`, 16 tokens).
    var c_plain: E2eCol = .{};
    try testing.expect(eng.submit.?(eh, 1, &.{
        .prompt = qwen4.vtable.Span(u32).of(sp_prompt),
        .max_tokens = 16,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_plain), .event = E2eCol.onEvent }).isOk());
    c_plain.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_plain.reason);
    try testing.expectEqual(@as(usize, 16), c_plain.len);

    // 2. Sparse greedy MTP with lazy pre-draft (`no_drafts = false`): 16/16 bit-exact, `lazy_built > 0` & `lazy_kept > 0`!
    // It is cold: the kept turn of request 1 has no MTP state, because that request did not draft.
    const lazy0 = qwen4.engine_entry.mtpLazyStatsForTest(eh);
    var c_lazy: E2eCol = .{};
    try testing.expect(eng.submit.?(eh, 2, &.{
        .prompt = qwen4.vtable.Span(u32).of(sp_prompt),
        .max_tokens = 16,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        .cache = .{ .cold = true },
    }, .{ .ctx = @ptrCast(&c_lazy), .event = E2eCol.onEvent }).isOk());
    c_lazy.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_lazy.reason);
    try testing.expectEqual(@as(usize, 16), c_lazy.len);
    try testing.expectEqualSlices(u32, c_plain.toks[0..16], c_lazy.toks[0..16]);
    const lazy1 = qwen4.engine_entry.mtpLazyStatsForTest(eh);
    try testing.expect(lazy1.built > lazy0.built);
    try testing.expect(lazy1.kept > lazy0.kept);

    // The next turn after a drafting one resumes with its MTP state (#80), so it has as many early drafts.
    var c_warm: E2eCol = .{};
    try testing.expect(eng.submit.?(eh, 7, &.{
        .prompt = qwen4.vtable.Span(u32).of(sp_prompt),
        .max_tokens = 16,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_warm), .event = E2eCol.onEvent }).isOk());
    c_warm.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_warm.reason);
    try testing.expectEqual(@as(u32, 0), c_lazy.cached);
    // The last 64-row place that is 64 rows before the end of its step, 1536..2048 (`turn_state.copyPoint`).
    try testing.expectEqual(@as(u32, 1984), c_warm.cached);
    try testing.expectEqualSlices(u32, c_plain.toks[0..16], c_warm.toks[0..16]);
    const lazy2 = qwen4.engine_entry.mtpLazyStatsForTest(eh);
    try testing.expectEqual(lazy1.built - lazy0.built, lazy2.built - lazy1.built);
    try testing.expectEqual(lazy1.kept - lazy0.kept, lazy2.kept - lazy1.kept);

    // 3. Mid-stream EOS stop + clean follow-up repeat on the same handle.
    const eos_mid = [_]u32{c_plain.toks[7]};
    var c_eos: E2eCol = .{};
    try testing.expect(eng.submit.?(eh, 3, &.{
        .prompt = qwen4.vtable.Span(u32).of(sp_prompt),
        .max_tokens = 16,
        .eos = qwen4.vtable.Span(u32).of(&eos_mid),
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_eos), .event = E2eCol.onEvent }).isOk());
    c_eos.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.stop, c_eos.reason);
    try testing.expectEqual(@as(usize, 7), c_eos.len);
    try testing.expectEqualSlices(u32, c_plain.toks[0..7], c_eos.toks[0..7]);

    // 4. Mid-stream cancel drain + clean full repeat matches plain 16/16.
    var c_can: E2eCol = .{ .stop_after = 5, .cancel_on_stop = true, .eng_vt = &eng, .eh = eh };
    try testing.expect(eng.submit.?(eh, 4, &.{
        .prompt = qwen4.vtable.Span(u32).of(sp_prompt),
        .max_tokens = 16,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_can), .event = E2eCol.onEvent }).isOk());
    c_can.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.cancelled, c_can.reason);

    var c_after: E2eCol = .{};
    try testing.expect(eng.submit.?(eh, 5, &.{
        .prompt = qwen4.vtable.Span(u32).of(sp_prompt),
        .max_tokens = 16,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_after), .event = E2eCol.onEvent }).isOk());
    c_after.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_after.reason);
    try testing.expectEqual(@as(usize, 16), c_after.len);
    try testing.expectEqualSlices(u32, c_plain.toks[0..16], c_after.toks[0..16]);

    // 5. Sampling (`temperature > 0`) keeps existing path unchanged (`lazy_built` does not increase).
    const lazy_pre_samp = qwen4.engine_entry.mtpLazyStatsForTest(eh);
    var c_samp: E2eCol = .{};
    try testing.expect(eng.submit.?(eh, 6, &.{
        .prompt = qwen4.vtable.Span(u32).of(sp_prompt),
        .max_tokens = 8,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.7, .top_k = 20, .seed = 42, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_samp), .event = E2eCol.onEvent }).isOk());
    c_samp.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_samp.reason);
    try testing.expectEqual(@as(usize, 8), c_samp.len);
    const lazy_post_samp = qwen4.engine_entry.mtpLazyStatsForTest(eh);
    try testing.expectEqual(lazy_pre_samp.built, lazy_post_samp.built);
}

test "shared 1x drafter ownership: non-owner slot returns 0 and increments drafts_skipped_not_owner; setDrafterOwner transfers drafting (#420)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const alloc = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const VOCAB: usize = 1024;
    const PLE_BASE = 61;
    var ple_nh = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
    const cfg_json = try buildOq4eMtpPack1024(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);
    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);

    var exec = qwen4.metal_executor.MetalExecutor.init(
        alloc,
        model_dir,
        cfg,
        .oq4e,
        512,
        256,
        2,
        4 * 1024 * 1024 * 1024,
        &ple_nh,
        null,
    ) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable, error.MetalNaxUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer exec.deinit();
    try exec.materializeExtraBlocksSync();

    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    var prompt: [16]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 5) % VOCAB);

    // Block 0 (slot 0) owns the shared 1x MTP drafter; Block 1 (slot 1) does not.
    try testing.expect(exec.slotStateConstPtr(0).?.mtp != null);
    try testing.expect(exec.slotStateConstPtr(1).?.mtp == null);
    try testing.expectEqual(@as(u64, 0), exec.drafts_skipped_not_owner);

    _ = try exec.runForwardStep(1, &prompt, .prefill, true, &ple_nh, &tel);
    var d1: [4]u32 = @splat(0);
    var a1: [5]u32 = @splat(0);
    try testing.expectEqual(@as(u32, 0), try exec.draftStep(1, 11, 4, &d1));
    try testing.expectEqual(@as(u64, 1), exec.drafts_skipped_not_owner);
    try testing.expectEqual(@as(u32, 0), (try exec.runGreedySpeculativeRound(1, 11, 4, &d1, &a1, &ple_nh, &tel)).n_draft);
    try testing.expectEqual(@as(u64, 2), exec.drafts_skipped_not_owner);

    // The drafter stays in place 0. Without an owner both slots skip drafting.
    try testing.expectError(error.DrafterStaysInPlace0, exec.setDrafterOwner(1));
    try exec.setDrafterOwner(null);
    try testing.expectEqual(@as(?u32, null), exec.df2_owner_slot);
    try testing.expect(exec.slotStateConstPtr(0).?.mtp != null);
    try testing.expect(exec.slotStateConstPtr(1).?.mtp == null);
    try testing.expectEqual(@as(u32, 0), try exec.draftStep(1, 11, 4, &d1));
    try testing.expectEqual(@as(u64, 3), exec.drafts_skipped_not_owner);

    // Restoring ownership to Block 0 (slot 0) drafts bit-identically to a fresh `max_concurrent=1` executor.
    try exec.setDrafterOwner(0);
    exec.resetSlotStateForce(0);
    _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
    const root0 = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
    var d0: [4]u32 = @splat(0);
    try testing.expectEqual(@as(u32, 4), try exec.draftStep(0, root0, 4, &d0));
    try testing.expectEqual(@as(u64, 3), exec.drafts_skipped_not_owner);

    var exec_fresh = try qwen4.metal_executor.MetalExecutor.init(
        alloc,
        model_dir,
        cfg,
        .oq4e,
        512,
        256,
        1,
        4 * 1024 * 1024 * 1024,
        &ple_nh,
        null,
    );
    defer exec_fresh.deinit();
    _ = try exec_fresh.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
    const root_fresh = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec_fresh.logitsRowPtr(0, 0).?)))[0..VOCAB]);
    try testing.expectEqual(root_fresh, root0);
    var d_fresh: [4]u32 = @splat(0);
    try testing.expectEqual(@as(u32, 4), try exec_fresh.draftStep(0, root_fresh, 4, &d_fresh));
    try testing.expectEqualSlices(u32, &d_fresh, &d0);
}

test "oQ4e stochastic MTP: linear-chain Top-K & full-logit verify 0-ULP parity, rt_jit==0, late_fc==0, seeded freeze, and post-commit MTP state" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const alloc = testing.allocator;
    const VOCAB: usize = 1024;
    const K_TOP: u32 = 20;

    // Ensure `MLX_SERVE_QWEN4_ROUND_LADDER` is unset during (2b) so `calibrateMtpRounds` builds a live
    // mutable `RoundCosts` (`pinned == false`), then restore previous env state on exit.
    const env_name = "MLX_SERVE_QWEN4_ROUND_LADDER";
    var prev_lad_buf: [256:0]u8 = @splat(0);
    const has_prev_lad = if (std.c.getenv(env_name)) |p| blk_l: {
        const s = std.mem.sliceTo(p, 0);
        const n = @min(s.len, prev_lad_buf.len - 1);
        @memcpy(prev_lad_buf[0..n], s[0..n]);
        prev_lad_buf[n] = 0;
        break :blk_l true;
    } else false;
    defer {
        if (has_prev_lad) {
            _ = setenv(env_name, &prev_lad_buf, 1);
        } else {
            _ = unsetenv(env_name);
        }
    }
    _ = unsetenv(env_name);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack1024(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);

    var ple_nh = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, 61, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);

    // 2(a): Direct `MetalExecutor` oQ4e linear-chain verify Top-K (k=20) & full-logit 0-ULP parity vs plain M=1,
    // plus `rt_jit == 0`, `late_fc == 0`, and partial-accept stochastic commit MTP state parity vs fresh prefill.
    {
        var exec = qwen4.metal_executor.MetalExecutor.init(
            alloc,
            model_dir,
            cfg,
            .oq4e,
            512,
            256,
            1,
            4 * 1024 * 1024 * 1024,
            &ple_nh,
            null,
        ) catch |err| switch (err) {
            error.NoMetalDevice, error.BackendUnavailable, error.MetalNaxUnavailable => return error.SkipZigTest,
            else => return err,
        };
        defer exec.deinit();

        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        var prompt: [16]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 23 + 7) % VOCAB);

        const rt0 = exec.last_runtime_compile_count;
        const late0 = qwen4.fc_dispatch.lateFcSpecializations();

        _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        const root0 = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
        var drafts: [4]u32 = @splat(0);
        const n_dr = try exec.draftStep(0, root0, 4, &drafts);
        try testing.expectEqual(@as(u32, 4), n_dr);

        const tree = try qwen4.spec_tree.SpecTree.fromLinearChain(root0, drafts[0..4]);
        const m_ver: usize = tree.len; // 5
        var got_tk_vals: [5 * K_TOP]f32 = undefined;
        var got_tk_ids: [5 * K_TOP]i32 = undefined;
        _ = try exec.verifySpeculativeTreeTopK(0, &tree, K_TOP, &got_tk_vals, &got_tk_ids, &ple_nh, &tel);

        var got_v_views: [5]?[]const f32 = @splat(null);
        _ = try exec.verifySpeculativeTreeLogits(0, &tree, &got_v_views, &ple_nh, &tel);
        const got_v_copy = try alloc.alloc(f32, m_ver * VOCAB);
        defer alloc.free(got_v_copy);
        for (0..m_ver) |ri| {
            @memcpy(got_v_copy[ri * VOCAB .. (ri + 1) * VOCAB], got_v_views[ri].?);
        }

        // Assert zero runtime JIT and zero late FC specializations across Top-K & full-logit linear verify.
        try testing.expectEqual(rt0, exec.last_runtime_compile_count);
        try testing.expectEqual(late0, qwen4.fc_dispatch.lateFcSpecializations());

        // Plain M=1 decode at the exact same 5 positions (`tree.tokens[0..5]`).
        exec.resetSlotStateForce(0);
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        for (0..m_ver) |ri| {
            const one = [_]u32{tree.tokens[ri]};
            _ = try exec.runForwardStep(0, &one, .decode_batch, true, &ple_nh, &tel);
            const plain_row = @as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB];
            const ver_row = got_v_copy[ri * VOCAB .. (ri + 1) * VOCAB];

            // 0-ULP bit-for-bit equality of full-logit verify vs plain M=1 decode.
            for (plain_row, ver_row) |pr, vr| {
                try testing.expectEqual(@as(u32, @bitCast(pr)), @as(u32, @bitCast(vr)));
            }

            // 0-ULP bit-for-bit equality of Top-K verify (k=20) vs exact sorted top-20 of plain M=1 row.
            var ord: [VOCAB]u32 = undefined;
            for (0..VOCAB) |vi| ord[vi] = @intCast(vi);
            for (0..K_TOP) |ki| {
                var best = ki;
                for (ki + 1..VOCAB) |cand| {
                    const vb = plain_row[ord[best]];
                    const vc = plain_row[ord[cand]];
                    if (vc > vb or (vc == vb and ord[cand] < ord[best])) best = cand;
                }
                const tmp_i = ord[ki];
                ord[ki] = ord[best];
                ord[best] = tmp_i;
                try testing.expectEqual(@as(i32, @intCast(ord[ki])), got_tk_ids[ri * K_TOP + ki]);
                try testing.expectEqual(@as(u32, @bitCast(plain_row[ord[ki]])), @as(u32, @bitCast(got_tk_vals[ri * K_TOP + ki])));
            }
        }

        // Partial stochastic accept (`accepted = 2`, `k_commit = 3`, bonus != `drafts[2]`): verify
        // post-commit `kv_pos` and next-round drafts match a fresh prefill at that exact prefix.
        exec.resetSlotStateForce(0);
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        _ = try exec.draftStep(0, root0, 4, &drafts);
        _ = try exec.verifySpeculativeTreeTopK(0, &tree, K_TOP, &got_tk_vals, &got_tk_ids, &ple_nh, &tel);
        const bonus_tok: u32 = (drafts[2] + 17) % @as(u32, @intCast(VOCAB));
        const committed = [_]u32{ root0, drafts[0], drafts[1] };
        const acc_path = [_]u32{ 0, 1, 2 };
        var next_drafts_commit: [4]u32 = @splat(0);
        const n_next = try exec.commitAndDraftNextMtp(0, 2, &committed, &acc_path, bonus_tok, 4, &next_drafts_commit, &ple_nh, &tel);
        try testing.expectEqual(@as(u32, 4), n_next);
        try testing.expectEqual(@as(u32, @intCast(prompt.len + 3)), exec.slot_states[0].kv_pos);

        var prefix_after: [19]u32 = undefined;
        @memcpy(prefix_after[0..16], &prompt);
        @memcpy(prefix_after[16..19], &committed);
        exec.resetSlotStateForce(0);
        _ = try exec.runForwardStep(0, &prefix_after, .prefill, true, &ple_nh, &tel);
        var next_drafts_fresh: [4]u32 = @splat(0);
        try testing.expectEqual(@as(u32, 4), try exec.draftStep(0, bonus_tok, 4, &next_drafts_fresh));
        try testing.expectEqualSlices(u32, &next_drafts_fresh, &next_drafts_commit);
    }

    // 2(b): Engine-level seeded card MTP invariance across drafts OFF, two distinct forced ladders,
    // and two separate engine opens (proving position-keyed target draw makes one seed give one text
    // regardless of server restarts, ladder widths, or drafts on/off), plus condvar idle-hook check
    // and the same invariance for requests that sample from the full vocabulary.
    {
        var dummy_ctx: u8 = 0;
        const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopHostLog, .wake = noopHostWake };
        const open_req: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(model_dir),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(cfg_json),
            .context = 512,
            .max_concurrent = 1,
            .memory_budget = 4 * 1024 * 1024 * 1024,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":256}"),
            .host = &host,
        };
        const eng = qwen4.engine_entry.loadEngineV2();

        var prompt: [16]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 29 + 3) % VOCAB);
        const card_samp: qwen4.engine_entry.Sampling = .{
            .temperature = 0.7,
            .top_k = K_TOP,
            .top_p = 0.8,
            .min_p = 0.05,
            .seed = 1234,
            .seeded = true,
        };
        const GEN_TOKS: usize = 20;

        // Ladder A forces width-1 drafts (drafts[0]=10, drafts[1]=10.01, drafts[2..4]=500).
        // Ladder B forces width-4 drafts (drafts[0]=10, drafts[1..4]=10.01).
        const LADDER_D1 = "10;10,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000;10,10.01,500,500,500";
        const LADDER_D4 = "10;10,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000;10,10.01,10.01,10.01,10.01";

        // Engine Open 1: drafts OFF vs forced width-1 ladder (LADDER_D1).
        var c_plain: E2eCol = .{};
        var c_lad_d1: E2eCol = .{};
        {
            _ = setenv(env_name, LADDER_D1, 1);
            var e_info: qwen4.engine_entry.Info = .{};
            var e_v: qwen4.engine_entry.Verdict = .{};
            const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
            defer eng.close.?(eh);
            try testing.expect(e_v.isOk());

            try testing.expect(eng.submit.?(eh, 101, &.{
                .prompt = qwen4.vtable.Span(u32).of(&prompt),
                .max_tokens = GEN_TOKS,
                .no_drafts = true,
                .sampling = card_samp,
                .cache = .{ .cold = true },
            }, .{ .ctx = @ptrCast(&c_plain), .event = E2eCol.onEvent }).isOk());
            c_plain.waitDone(io);
            try testing.expectEqual(qwen4.engine_entry.Reason.length, c_plain.reason);
            try testing.expectEqual(GEN_TOKS, c_plain.len);
            try testing.expectEqual(@as(u64, 0), c_plain.stats.drafted);

            try testing.expect(eng.submit.?(eh, 102, &.{
                .prompt = qwen4.vtable.Span(u32).of(&prompt),
                .max_tokens = GEN_TOKS,
                .no_drafts = false,
                .sampling = card_samp,
                .cache = .{ .cold = true },
            }, .{ .ctx = @ptrCast(&c_lad_d1), .event = E2eCol.onEvent }).isOk());
            c_lad_d1.waitDone(io);
            try testing.expectEqual(qwen4.engine_entry.Reason.length, c_lad_d1.reason);
            try testing.expectEqual(GEN_TOKS, c_lad_d1.len);
            try testing.expect(c_lad_d1.stats.drafted > 0);

            // Immediately after `waitDone`, verify condvar-backed `runIdleHookWaitForTest` succeeds
            // cleanly once `finishLane` clears worker state (no race / no sleep).
            const IdleCheck = struct {
                ran: bool = false,
                fn run(ctx_ptr: *anyopaque, _: *anyopaque) void {
                    const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
                    self.ran = true;
                }
            };
            var ic: IdleCheck = .{};
            try testing.expect(qwen4.engine_entry.runIdleHookWaitForTest(eh, IdleCheck.run, @ptrCast(&ic), 5 * std.time.ns_per_s));
            try testing.expect(ic.ran);

            try testing.expectEqualSlices(u32, c_plain.toks[0..GEN_TOKS], c_lad_d1.toks[0..GEN_TOKS]);
        }

        // Engine Open 2 (separate engine open): forced width-4 ladder (LADDER_D4) MUST draft a
        // different width (`drafted > c_lad_d1.stats.drafted`) yet emit bit-identical tokens to
        // both drafts OFF and LADDER_D1.
        var c_lad_d4: E2eCol = .{};
        {
            _ = setenv(env_name, LADDER_D4, 1);
            var e_info: qwen4.engine_entry.Info = .{};
            var e_v: qwen4.engine_entry.Verdict = .{};
            const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
            defer eng.close.?(eh);
            try testing.expect(e_v.isOk());

            try testing.expect(eng.submit.?(eh, 201, &.{
                .prompt = qwen4.vtable.Span(u32).of(&prompt),
                .max_tokens = GEN_TOKS,
                .no_drafts = false,
                .sampling = card_samp,
                .cache = .{ .cold = true },
            }, .{ .ctx = @ptrCast(&c_lad_d4), .event = E2eCol.onEvent }).isOk());
            c_lad_d4.waitDone(io);
            try testing.expectEqual(qwen4.engine_entry.Reason.length, c_lad_d4.reason);
            try testing.expectEqual(GEN_TOKS, c_lad_d4.len);
            try testing.expect(c_lad_d4.stats.drafted > c_lad_d1.stats.drafted);
            try testing.expectEqualSlices(u32, c_plain.toks[0..GEN_TOKS], c_lad_d4.toks[0..GEN_TOKS]);
            try testing.expectEqualSlices(u32, c_lad_d1.toks[0..GEN_TOKS], c_lad_d4.toks[0..GEN_TOKS]);

            // Requests that sample from more than 64 tokens draft too, and keep their text (#480):
            // `top_p` only, no filter, and a `top_k` above the GPU's limit.
            for ([_]qwen4.engine_entry.Sampling{
                .{ .temperature = 0.7, .top_k = 0, .top_p = 0.9, .seed = 1234, .seeded = true },
                .{ .temperature = 1.0, .top_k = 0, .top_p = 1.0, .seed = 99, .seeded = true },
                .{ .temperature = 0.7, .top_k = 65, .top_p = 0.9, .seed = 7, .seeded = true },
            }, 0..) |samp, si| {
                var texts: [2]E2eCol = .{ .{}, .{} };
                for (&texts, [_]bool{ true, false }, 0..) |*c, no_drafts, di| {
                    try testing.expect(eng.submit.?(eh, 202 + 2 * si + di, &.{
                        .prompt = qwen4.vtable.Span(u32).of(&prompt),
                        .max_tokens = GEN_TOKS,
                        .no_drafts = no_drafts,
                        .sampling = samp,
                        .cache = .{ .cold = true },
                    }, .{ .ctx = @ptrCast(c), .event = E2eCol.onEvent }).isOk());
                    c.waitDone(io);
                    try testing.expectEqual(qwen4.engine_entry.Reason.length, c.reason);
                    try testing.expectEqual(GEN_TOKS, c.len);
                    try testing.expectEqual(!no_drafts, c.stats.drafted > 0);
                }
                try testing.expectEqualSlices(u32, texts[0].toks[0..GEN_TOKS], texts[1].toks[0..GEN_TOKS]);
            }
        }
    }
}
