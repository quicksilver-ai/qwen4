// SPDX-License-Identifier: Apache-2.0
//! Issue #144 GPU Parity & Repeatability Tests: oQ4e MTP P0 Speed Wins.
//!
//! Proves on live Apple10 Metal GPU:
//!   1. `qwen4_q6_g64_to_q2_g64` + `encodeOq4eQ2LmHeadGreedyArgmax` (`qwen4_q2_top32_rerank_q6_g64`):
//!      - Quantizer `(wq_q2, ws_q2, wb_q2)` matches an independent CPU reference 0-ULP bit-for-bit.
//!      - `M = 1, 2, 3, 4, 8`: Q2 coarse shortlist + exact Q6-G64 Top-32 rescore matches full-vocab
//!        `encodeOq4eLmHeadDecode` argmax (0-ULP on rescored rows), preserves strict lowest-index
//!        tie-breaking, respects `suppress_mask`, and catches `NaN` via `nonfinite_flag`.
//!   2. `turbonax_qsa.encodeOq4ePrepQk` with decoupled `kv_pos != kv_write_pos` (#252):
//!      - Matches `turbonax_qsa.encodeOq4ePrepQk` 0-ULP bit-for-bit across `queries`, `k_cache`,
//!        `v_cache`, and `gate_sig`.
//!   3. Zero-copy dense MTP draft KV (`live_len + d_idx` dead suffix + `encodeDenseSdpaUnified`)
//!      vs explicit `k_cat`/`v_cat` copy:
//!      - 0-ULP bit-identical SDPA+gate outputs on both Plan 1 (`< 1024` keys) and Plan 2 (`>= 1024` keys).
//!      - End-to-end synthetic real-layout oQ4e + MTP pack (`VOCAB=1024`): `lm_head_q2` active,
//!        live KV prefix `0..live_len-1` and `head_seq_offset` untouched across draft & abort,
//!        `draft_{k,v}[0]` bit-identical to `k_cache/v_cache[live_len]`, 100% lossless greedy parity
//!        vs `lm_head_q2 = null` and `no_drafts`, repeatable across 2 runs, `rt_jit == 0`.

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_qsa = @import("turbonax_qsa");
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

fn unpackQ6Val(w_bytes: []const u8, elem_in_g64: usize) u32 {
    const pack = elem_in_g64 / 4;
    const sub = elem_in_g64 % 4;
    const b0: u32 = w_bytes[pack * 3 + 0];
    const b1: u32 = w_bytes[pack * 3 + 1];
    const b2: u32 = w_bytes[pack * 3 + 2];
    return switch (sub) {
        0 => b0 & 0x3f,
        1 => ((b0 >> 6) & 0x03) | ((b1 & 0x0f) << 2),
        2 => ((b1 >> 4) & 0x0f) | ((b2 & 0x03) << 4),
        3 => (b2 >> 2) & 0x3f,
        else => unreachable,
    };
}

fn packQ6Group(dst_bytes: []u8, vals: [64]u8) void {
    for (0..16) |p| {
        const q0: u8 = vals[p * 4 + 0] & 0x3f;
        const q1: u8 = vals[p * 4 + 1] & 0x3f;
        const q2: u8 = vals[p * 4 + 2] & 0x3f;
        const q3: u8 = vals[p * 4 + 3] & 0x3f;
        dst_bytes[p * 3 + 0] = q0 | ((q1 & 0x03) << 6);
        dst_bytes[p * 3 + 1] = (q1 >> 2) | ((q2 & 0x0f) << 4);
        dst_bytes[p * 3 + 2] = (q2 >> 4) | (q3 << 2);
    }
}

fn f32ToF16Bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn rintF64(x: f64) f64 {
    // IEEE-754 round-half-to-even on exact rational quotient `d / qs_f`.
    const fl = @floor(x);
    const frac = x - fl;
    if (frac > 0.5) return fl + 1.0;
    if (frac < 0.5) return fl;
    const fl_i: i64 = @intFromFloat(fl);
    return if ((fl_i & 1) != 0) fl + 1.0 else fl;
}

fn cpuQ6G64ToQ2G64Group(
    w_bytes: []const u8,
    scale_bf16: u16,
    bias_bf16: u16,
    out_q2: *[16]u8,
    out_ws: *u16,
    out_wb: *u16,
) void {
    var qmin: u32 = 63;
    var qmax: u32 = 0;
    for (0..64) |i| {
        const q = unpackQ6Val(w_bytes, i);
        if (q < qmin) qmin = q;
        if (q > qmax) qmax = q;
    }
    const s = qs.bf16ToF32(scale_bf16);
    const bias = qs.bf16ToF32(bias_bf16);
    const v0 = @as(f32, @floatFromInt(qmin)) * s + bias;
    const v1 = @as(f32, @floatFromInt(qmax)) * s + bias;
    const w_min = @min(v0, v1);
    const w_max = @max(v0, v1);
    const span = w_max - w_min;
    const qs_h = f32ToF16Bits(if (span > 0.0) (span / 3.0) else 0.0);
    const qb_h = f32ToF16Bits(w_min);
    out_ws.* = qs_h;
    out_wb.* = qb_h;

    const qs_f = f16BitsToF32(qs_h);
    const qb_f = f16BitsToF32(qb_h);
    for (0..16) |bi| {
        var packed_b: u8 = 0;
        for (0..4) |j| {
            const q = unpackQ6Val(w_bytes, bi * 4 + j);
            const w = @as(f32, @floatFromInt(q)) * s + bias;
            const code: u8 = if (qs_f > 0.0)
                @intCast(std.math.clamp(@as(i32, @intFromFloat(rintF64(@as(f64, w - qb_f) / @as(f64, qs_f)))), 0, 3))
            else
                0;
            packed_b |= code << @intCast(j * 2);
        }
        out_q2[bi] = packed_b;
    }
}

test "qwen4 #144 GPU parity: Q6-G64 -> Q2-G64 quantizer + Top-32 exact Q6-G64 rescore (M=1,2,3,4,8, ties, mask, NaN)" {
    var ctx = qs.Context.init(testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const VOCAB: u32 = 2048;
    const K: u32 = 2048;
    const NG: u32 = K / 64;
    const Q6_WORDS: u32 = (K * 6) / 32;
    const MAX_M: u32 = 8;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const w_q = try arena.allocTensor(&.{ @intCast(VOCAB), @intCast(Q6_WORDS) }, .uint32);
    const scales = try arena.allocTensor(&.{ @intCast(VOCAB), @intCast(NG) }, .bfloat16);
    const biases = try arena.allocTensor(&.{ @intCast(VOCAB), @intCast(NG) }, .bfloat16);
    const wq_q2 = try arena.allocTensor(&.{ @intCast(VOCAB), @intCast(K / 4) }, .uint8);
    const ws_q2 = try arena.allocTensor(&.{ @intCast(VOCAB), @intCast(NG) }, .float16);
    const wb_q2 = try arena.allocTensor(&.{ @intCast(VOCAB), @intCast(NG) }, .float16);
    const suppress_mask = try arena.allocTensor(&.{@intCast(VOCAB)}, .uint8);
    const n_tgs_gemv = turbonax_nax_int8.q2_lm_head.numTgsForGemv(VOCAB);
    const n_tgs_nax = turbonax_nax_int8.q2_lm_head.numTgsForNaxSmallM(VOCAB);
    const ov_mask_gemv = try arena.allocTensor(&.{@intCast(n_tgs_gemv * 4)}, .uint8);
    const ov_mask_nax = try arena.allocTensor(&.{@intCast(n_tgs_nax * 4)}, .uint8);

    const x_bf16 = try arena.allocTensor(&.{ @intCast(MAX_M), @intCast(K) }, .bfloat16);
    const x_f16 = try arena.allocTensor(&.{ @intCast(MAX_M), @intCast(K) }, .float16);
    const out_v = try arena.allocTensor(&.{ @intCast(MAX_M), @intCast(n_tgs_nax), 4 }, .float32);
    const out_i = try arena.allocTensor(&.{ @intCast(MAX_M), @intCast(n_tgs_nax), 4 }, .int32);
    const top_ids_q2 = try arena.allocTensor(&.{@intCast(MAX_M)}, .int32);
    const top_ids_ref = try arena.allocTensor(&.{@intCast(MAX_M)}, .int32);
    const logits_ref = try arena.allocTensor(&.{ @intCast(MAX_M), @intCast(VOCAB) }, .float32);
    const part_val = try arena.allocTensor(&.{ @intCast(MAX_M), 64 }, .float32);
    const part_idx = try arena.allocTensor(&.{ @intCast(MAX_M), 64 }, .int32);
    const nf_flag = try arena.allocTensor(&.{1}, .uint32);

    var rng = std.Random.DefaultPrng.init(0x1440_6264);
    const rand = rng.random();

    const wq_bytes = std.mem.sliceAsBytes(w_q.hostSlice(u32).?);
    const sc_s = scales.hostSlice(u16).?;
    const bs_s = biases.hostSlice(u16).?;
    for (0..VOCAB) |v| {
        for (0..NG) |g| {
            var qvals: [64]u8 = undefined;
            for (&qvals) |*q| q.* = rand.intRangeAtMost(u8, 0, 63);
            const g_off = (v * NG + g) * 48;
            packQ6Group(wq_bytes[g_off .. g_off + 48], qvals);
            const step: f32 = 0.002 + rand.float(f32) * 0.004;
            sc_s[v * NG + g] = qs.f32ToBf16(step);
            bs_s[v * NG + g] = qs.f32ToBf16(-step * 31.5);
        }
    }

    // Plant realistic peaked signal on distinct rows so each row `m` has a clear top-1 winner,
    // plus an exact tie pair `(row_tie_lo = 137, row_tie_hi = 1793)` for row 0.
    const x_s = x_bf16.hostSlice(u16).?;
    for (0..MAX_M) |m| {
        for (0..K) |k| {
            x_s[m * K + k] = qs.f32ToBf16((rand.float(f32) - 0.5) * 2.0);
        }
        // Align a target vocab row with `x[m]` so Q2 and Q6 agree unambiguously on top-1.
        const win_v: usize = if (m == 0) 137 else (200 + m * 211);
        for (0..NG) |g| {
            var qvals: [64]u8 = undefined;
            for (0..64) |j| {
                const xv = qs.bf16ToF32(x_s[m * K + g * 64 + j]);
                qvals[j] = if (xv >= 0.0) 58 else 5;
            }
            const g_off = (win_v * NG + g) * 48;
            packQ6Group(wq_bytes[g_off .. g_off + 48], qvals);
            sc_s[win_v * NG + g] = qs.f32ToBf16(0.01);
            bs_s[win_v * NG + g] = qs.f32ToBf16(-0.315);
        }
    }
    // Exact tie on row 0: copy row 137 bit-for-bit into row 1793 -> lowest index 137 MUST win!
    {
        const row_b = Q6_WORDS * 4;
        @memcpy(wq_bytes[1793 * row_b .. 1794 * row_b], wq_bytes[137 * row_b .. 138 * row_b]);
        @memcpy(sc_s[1793 * NG .. 1794 * NG], sc_s[137 * NG .. 138 * NG]);
        @memcpy(bs_s[1793 * NG .. 1794 * NG], bs_s[137 * NG .. 138 * NG]);
    }
    @memset(suppress_mask.hostSlice(u8).?, 0);

    // 1. Run GPU Q6-G64 -> Q2-G64 quantizer and verify 0-ULP vs CPU reference.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeQ6G64ToQ2G64(ctx.dev, &ctx.pipelines, &enc, .{
            .w_q = w_q,
            .scales = scales,
            .biases = biases,
            .wq_q2 = wq_q2,
            .ws_q2 = ws_q2,
            .wb_q2 = wb_q2,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const gpu_wq2 = wq_q2.hostSlice(u8).?;
    const gpu_ws2 = ws_q2.hostSlice(u16).?;
    const gpu_wb2 = wb_q2.hostSlice(u16).?;
    for (0..VOCAB) |v| {
        for (0..NG) |g| {
            const idx = v * NG + g;
            var exp_q2: [16]u8 = undefined;
            var exp_ws: u16 = 0;
            var exp_wb: u16 = 0;
            cpuQ6G64ToQ2G64Group(wq_bytes[idx * 48 .. (idx + 1) * 48], sc_s[idx], bs_s[idx], &exp_q2, &exp_ws, &exp_wb);
            try testing.expectEqual(exp_ws, gpu_ws2[idx]);
            try testing.expectEqual(exp_wb, gpu_wb2[idx]);
            try testing.expectEqualSlices(u8, &exp_q2, gpu_wq2[idx * 16 .. (idx + 1) * 16]);
        }
    }

    const lm_af: @FieldType(qwen4.model_weights.LinearTensor, "affine") = .{
        .w_q = w_q,
        .scales = scales,
        .biases = biases,
        .bits = 6,
        .group_size = 64,
    };
    const lm_lin: qwen4.model_weights.LinearTensor = .{ .affine = lm_af };
    var q2: qwen4.model_weights.LmHeadQ2 = .{
        .wq_q2 = wq_q2,
        .ws_q2 = ws_q2,
        .wb_q2 = wb_q2,
        .suppress_mask = suppress_mask,
        .has_suppress_mask = false,
        .out_v_mask_gemv = ov_mask_gemv,
        .out_v_mask_nax = ov_mask_nax,
        .vocab = VOCAB,
        .k_dim = K,
    };

    // 2. Compare `encodeOq4eQ2LmHeadGreedyArgmax` vs full `encodeOq4eLmHeadDecode` + `encodeArgmaxFiniteF32` across M=1,2,3,4,8.
    for ([_]u32{ 1, 2, 3, 4, 8 }) |m| {
        const m_i32: i32 = @intCast(m);
        var xv = try qs.Tensor.initContiguous(x_bf16.mtlBuf(), x_bf16.byteOffset(), x_bf16.hostPtr(), &.{ m_i32, @intCast(K) }, .bfloat16);
        xv.owner = x_bf16.owner;
        var lv = try qs.Tensor.initContiguous(logits_ref.mtlBuf(), logits_ref.byteOffset(), logits_ref.hostPtr(), &.{ m_i32, @intCast(VOCAB) }, .float32);
        lv.owner = logits_ref.owner;
        var id_q2 = try qs.Tensor.initContiguous(top_ids_q2.mtlBuf(), top_ids_q2.byteOffset(), top_ids_q2.hostPtr(), &.{m_i32}, .int32);
        id_q2.owner = top_ids_q2.owner;
        var id_ref = try qs.Tensor.initContiguous(top_ids_ref.mtlBuf(), top_ids_ref.byteOffset(), top_ids_ref.hostPtr(), &.{m_i32}, .int32);
        id_ref.owner = top_ids_ref.owner;

        nf_flag.hostSlice(u32).?[0] = 0;
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.routes.forward_dataflow.encodeOq4eLmHeadDecode(ctx.dev, &ctx.pipelines, &enc, xv, lm_lin, lv);
        enc.memoryBarrierBuffers();
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = lv,
            .part_val = part_val,
            .part_idx = part_idx,
            .out_ids = id_ref,
            .nonfinite_flag = nf_flag,
        });
        enc.memoryBarrierBuffers();
        try qwen4.routes.forward_dataflow.encodeOq4eQ2LmHeadGreedyArgmax(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            xv,
            lm_af,
            q2,
            id_q2,
            nf_flag,
            .{
                .x_rot_f16 = x_f16,
                .out_v = out_v,
                .out_i = out_i,
                .part_val = part_val,
                .part_idx = part_idx,
            },
        );
        enc.end();
        _ = try cb.commitAndWait();

        try testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        const got = top_ids_q2.hostSlice(i32).?[0..m];
        const exp = top_ids_ref.hostSlice(i32).?[0..m];
        try testing.expectEqualSlices(i32, exp, got);
        // Row 0 tie MUST resolve to lowest index 137 (not 1793).
        try testing.expectEqual(@as(i32, 137), got[0]);
    }

    // 3. Suppress row 137 -> exact tie-partner 1793 MUST win!
    {
        const ms = suppress_mask.hostSlice(u8).?;
        ms[137] = 1;
        qwen4.suppress.fillQ2OutVMask(ov_mask_gemv.hostSlice(u8).?, ms, VOCAB, 128);
        qwen4.suppress.fillQ2OutVMask(ov_mask_nax.hostSlice(u8).?, ms, VOCAB, 64);
        q2.has_suppress_mask = true;

        var xv1 = try qs.Tensor.initContiguous(x_bf16.mtlBuf(), x_bf16.byteOffset(), x_bf16.hostPtr(), &.{ 1, @intCast(K) }, .bfloat16);
        xv1.owner = x_bf16.owner;
        var id1 = try qs.Tensor.initContiguous(top_ids_q2.mtlBuf(), top_ids_q2.byteOffset(), top_ids_q2.hostPtr(), &.{1}, .int32);
        id1.owner = top_ids_q2.owner;

        nf_flag.hostSlice(u32).?[0] = 0;
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.routes.forward_dataflow.encodeOq4eQ2LmHeadGreedyArgmax(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            xv1,
            lm_af,
            q2,
            id1,
            nf_flag,
            .{
                .x_rot_f16 = x_f16,
                .out_v = out_v,
                .out_i = out_i,
                .part_val = part_val,
                .part_idx = part_idx,
            },
        );
        enc.end();
        _ = try cb.commitAndWait();

        try testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        try testing.expectEqual(@as(i32, 1793), top_ids_q2.hostSlice(i32).?[0]);
        ms[137] = 0;
        q2.has_suppress_mask = false;
    }

    // 4. NaN guard: injecting NaN into x_bf16 MUST set nonfinite_flag = 1 AND emit VOCAB sentinel
    //    (rejected by `gpu_token_ids.read` with `error.NonFiniteLogits`, leaving output unchanged).
    {
        x_s[0] = 0x7FC0; // BF16 NaN
        var xv1 = try qs.Tensor.initContiguous(x_bf16.mtlBuf(), x_bf16.byteOffset(), x_bf16.hostPtr(), &.{ 1, @intCast(K) }, .bfloat16);
        xv1.owner = x_bf16.owner;
        var id1 = try qs.Tensor.initContiguous(top_ids_q2.mtlBuf(), top_ids_q2.byteOffset(), top_ids_q2.hostPtr(), &.{1}, .int32);
        id1.owner = top_ids_q2.owner;

        nf_flag.hostSlice(u32).?[0] = 0;
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.routes.forward_dataflow.encodeOq4eQ2LmHeadGreedyArgmax(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            xv1,
            lm_af,
            q2,
            id1,
            nf_flag,
            .{
                .x_rot_f16 = x_f16,
                .out_v = out_v,
                .out_i = out_i,
                .part_val = part_val,
                .part_idx = part_idx,
            },
        );
        enc.end();
        _ = try cb.commitAndWait();
        try testing.expectEqual(@as(u32, 1), nf_flag.hostSlice(u32).?[0]);
        const got_nan = top_ids_q2.hostSlice(i32).?[0..1];
        try testing.expectEqual(@as(i32, @intCast(VOCAB)), got_nan[0]);
        var checked_out = [_]u32{0xBEEF};
        try testing.expectError(error.NonFiniteLogits, qwen4.gpu_token_ids.read(got_nan, VOCAB, &checked_out));
        try testing.expectEqual(@as(u32, 0xBEEF), checked_out[0]);
    }
}

test "qwen4 #144 GPU parity: encodeOq4ePrepQk decoupled kv_pos/kv_write_pos vs reference + zero-copy dense SDPA Plan 1 & Plan 2" {
    var ctx = qs.Context.init(testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const KV_CAP: u32 = 1280;
    const q_proj = try arena.allocTensor(&.{ 1, 8192 }, .bfloat16);
    const k_proj = try arena.allocTensor(&.{ 1, 512 }, .bfloat16);
    const v_proj = try arena.allocTensor(&.{ 1, 512 }, .bfloat16);
    const q_scale = try arena.allocTensor(&.{256}, .float32);
    const k_scale = try arena.allocTensor(&.{256}, .float32);
    const inv_freq = try arena.allocTensor(&.{32}, .float32);

    const q_mtp = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
    const q_ref = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
    const gate_mtp = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);
    const gate_ref = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);

    const k_cache_zc = try arena.allocTensor(&.{ 1, 2, @intCast(KV_CAP), 256 }, .bfloat16);
    const v_cache_zc = try arena.allocTensor(&.{ 1, 2, @intCast(KV_CAP), 256 }, .bfloat16);
    const k_cache_ref = try arena.allocTensor(&.{ 1, 2, @intCast(KV_CAP), 256 }, .bfloat16);
    const v_cache_ref = try arena.allocTensor(&.{ 1, 2, @intCast(KV_CAP), 256 }, .bfloat16);

    const sdpa_out_zc = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);
    const sdpa_out_cat = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);
    const sdpa_maxs = try arena.allocTensor(&.{ 16 * 128 }, .float32);
    const sdpa_sums = try arena.allocTensor(&.{ 16 * 128 }, .float32);
    const sdpa_p1 = try arena.allocTensor(&.{ 16 * 256 * 32 }, .float32);
    const sdpa_p2 = try arena.allocTensor(&.{ 16 * 256 * 128 }, .bfloat16);

    var rng = std.Random.DefaultPrng.init(0x1440_AAAA);
    const rand = rng.random();
    for (q_proj.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16((rand.float(f32) - 0.5) * 2.0);
    for (k_proj.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16((rand.float(f32) - 0.5) * 2.0);
    for (v_proj.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16((rand.float(f32) - 0.5) * 2.0);
    for (q_scale.hostSlice(f32).?) |*e| e.* = 1.0 + (rand.float(f32) - 0.5) * 0.2;
    for (k_scale.hostSlice(f32).?) |*e| e.* = 1.0 + (rand.float(f32) - 0.5) * 0.2;
    for (k_cache_zc.hostSlice(u16).?, k_cache_ref.hostSlice(u16).?) |*a, *b| {
        const v = qs.f32ToBf16((rand.float(f32) - 0.5) * 1.5);
        a.* = v;
        b.* = v;
    }
    for (v_cache_zc.hostSlice(u16).?, v_cache_ref.hostSlice(u16).?) |*a, *b| {
        const v = qs.f32ToBf16((rand.float(f32) - 0.5) * 1.5);
        a.* = v;
        b.* = v;
    }

    // Populate inv_freq bit-exact on GPU.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeRopeInvFreqF32(ctx.dev, &ctx.pipelines, &enc, .{
            .out_f32 = inv_freq,
            .theta = 10_000_000.0,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const k_init = try testing.allocator.dupe(u16, k_cache_zc.hostSlice(u16).?);
    defer testing.allocator.free(k_init);
    const v_init = try testing.allocator.dupe(u16, v_cache_zc.hostSlice(u16).?);
    defer testing.allocator.free(v_init);

    // Test BOTH Plan 1 (`live_len = 63` -> `total_kv = 64 < 1024`) and Plan 2 (`live_len = 1050` -> `total_kv = 1051 >= 1024`).
    const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, 256.0));
    for ([_]u32{ 63, 1050 }) |live_len| {
        // Restore identical pre-draft KV history for each `live_len` case so Plan 1's writes at
        // `live_len=63` vs `rope_pos=64` do not leak into Plan 2's `0..1050` prefix.
        @memcpy(k_cache_zc.hostSlice(u16).?, k_init);
        @memcpy(k_cache_ref.hostSlice(u16).?, k_init);
        @memcpy(v_cache_zc.hostSlice(u16).?, v_init);
        @memcpy(v_cache_ref.hostSlice(u16).?, v_init);
        const rope_pos: u32 = live_len + 1; // pos_base == 1
        const total_kv: u32 = live_len + 1;
        const k_cat = try arena.allocTensor(&.{ 1, 2, @intCast(total_kv), 256 }, .bfloat16);
        const v_cat = try arena.allocTensor(&.{ 1, 2, @intCast(total_kv), 256 }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();

        // Reference: `encodeOq4ePrepQk` at `kv_pos = rope_pos` (writes KV to slot `rope_pos`).
        _ = try turbonax_qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .inv_freq = inv_freq,
            .queries = q_ref,
            .kv_k_cache = k_cache_ref,
            .kv_v_cache = v_cache_ref,
            .gate_sig = gate_ref,
            .kv_pos = rope_pos,
            .eps = 1e-6,
        });
        // New: `turbonax_qsa.encodeOq4ePrepQk` with decoupled `kv_pos = live_len + 1` and `kv_write_pos = live_len`.
        _ = try turbonax_qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .inv_freq = inv_freq,
            .queries = q_mtp,
            .kv_k_cache = k_cache_zc,
            .kv_v_cache = v_cache_zc,
            .gate_sig = gate_mtp,
            .kv_pos = rope_pos,
            .kv_write_pos = live_len,
            .eps = 1e-6,
        });
        enc.memoryBarrierBuffers();

        // Build explicit `k_cat`/`v_cat` from live prefix `0..live_len` + ref row `rope_pos`.
        var live_k = k_cache_ref;
        live_k.shape[2] = @intCast(live_len);
        var live_v = v_cache_ref;
        live_v.shape[2] = @intCast(live_len);
        try qs_ops.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &enc, live_k, live_v, k_cat, v_cat, 0);
        var ref_k1 = try k_cache_ref.advanceBytes(@as(usize, rope_pos) * 256 * 2);
        ref_k1.shape[2] = 1;
        var ref_v1 = try v_cache_ref.advanceBytes(@as(usize, rope_pos) * 256 * 2);
        ref_v1.shape[2] = 1;
        try qs_ops.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &enc, ref_k1, ref_v1, k_cat, v_cat, live_len);
        enc.memoryBarrierBuffers();

        // Zero-copy dense SDPA directly on `k_cache_zc`/`v_cache_zc` vs explicit `k_cat`/`v_cat`.
        _ = try turbonax_qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q_mtp,
            .kv_k_cache = k_cache_zc,
            .kv_v_cache = v_cache_zc,
            .gate_in = gate_mtp,
            .out = sdpa_out_zc,
            .n_keys = total_kv,
            .scale = sdpa_scale,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{
                .maxs = sdpa_maxs,
                .sums = sdpa_sums,
                .p1_outs = if (total_kv < 1024) sdpa_p1 else null,
                .p2_partials = if (total_kv >= 1024) sdpa_p2 else null,
            },
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q_ref,
            .kv_k_cache = k_cat,
            .kv_v_cache = v_cat,
            .gate_in = gate_ref,
            .out = sdpa_out_cat,
            .n_keys = total_kv,
            .scale = sdpa_scale,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{
                .maxs = sdpa_maxs,
                .sums = sdpa_sums,
                .p1_outs = if (total_kv < 1024) sdpa_p1 else null,
                .p2_partials = if (total_kv >= 1024) sdpa_p2 else null,
            },
        });
        enc.end();
        _ = try cb.commitAndWait();

        // 0-ULP bit-for-bit equality on queries, gate_sig, written KV row, and dense SDPA+gate output!
        try testing.expectEqualSlices(u16, q_ref.hostSlice(u16).?, q_mtp.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, gate_ref.hostSlice(u16).?, gate_mtp.hostSlice(u16).?);
        for (0..2) |kh| {
            const zc_off = (kh * KV_CAP + live_len) * 256;
            const rf_off = (kh * KV_CAP + rope_pos) * 256;
            try testing.expectEqualSlices(u16, k_cache_ref.hostSlice(u16).?[rf_off .. rf_off + 256], k_cache_zc.hostSlice(u16).?[zc_off .. zc_off + 256]);
            try testing.expectEqualSlices(u16, v_cache_ref.hostSlice(u16).?[rf_off .. rf_off + 256], v_cache_zc.hostSlice(u16).?[zc_off .. zc_off + 256]);
        }
        try testing.expectEqualSlices(u16, sdpa_out_cat.hostSlice(u16).?, sdpa_out_zc.hostSlice(u16).?);
    }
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

fn argmaxF32Slice(row: []const f32) u32 {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (row, 0..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

test "qwen4 #144 GPU E2E: oQ4e MTP with Q2 coarse LM-head + zero-copy dense KV (abort-safe, lossless greedy, rt_jit==0)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const VOCAB: usize = 1024;
    const PLE_BASE = 61;
    var ple_nh = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);

    const cfg_json = try buildOq4eMtpPack1024(testing.allocator, io, tmp.dir);
    defer testing.allocator.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(model_dir);

    const cfg = try qwen4.config.parseConfigJson(testing.allocator, cfg_json);
    var exec = qwen4.metal_executor.MetalExecutor.init(
        testing.allocator,
        model_dir,
        cfg,
        .oq4e,
        2048,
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

    // Verify Q2 coarse LM-head is materialized on oQ4e affine Q6-G64!
    try testing.expect(exec.weights.lm_head_q2 != null);
    try testing.expectEqual(@as(u32, VOCAB), exec.weights.lm_head_q2.?.vocab);
    try testing.expectEqual(@as(u32, 2048), exec.weights.lm_head_q2.?.k_dim);
    try testing.expect(exec.weights.mtp != null);
    try testing.expect(exec.slot_states[0].mtp != null);

    var prompt: [24]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % VOCAB);

    const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    var tel: qwen4.call_telemetry.CallTelemetry = .{};

    // 1. Prefill + verify live MTP KV prefix immutability & abort repeatability during `draftStep`.
    _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
    const first_tok = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
    const ms = &exec.slot_states[0].mtp.?;
    const live_len = ms.head_seq_offset;
    const kv_cap: usize = @intCast(ms.k_cache.shape[2]);
    try testing.expect(live_len > 0 and live_len + 4 <= kv_cap);

    // Snapshot live prefix `[0..live_len)` across both KV heads before drafting.
    const k_prefix_snap = try testing.allocator.alloc(u16, 2 * live_len * 256);
    defer testing.allocator.free(k_prefix_snap);
    const v_prefix_snap = try testing.allocator.alloc(u16, 2 * live_len * 256);
    defer testing.allocator.free(v_prefix_snap);
    for (0..2) |kh| {
        const src_off = kh * kv_cap * 256;
        @memcpy(k_prefix_snap[kh * live_len * 256 .. (kh + 1) * live_len * 256], ms.k_cache.hostSlice(u16).?[src_off .. src_off + live_len * 256]);
        @memcpy(v_prefix_snap[kh * live_len * 256 .. (kh + 1) * live_len * 256], ms.v_cache.hostSlice(u16).?[src_off .. src_off + live_len * 256]);
    }

    var d1: [4]u32 = undefined;
    var d2: [4]u32 = undefined;
    const n1 = try exec.draftStep(0, first_tok, 4, &d1);
    try testing.expectEqual(@as(u32, 4), n1);
    // `live_len` and live KV prefix MUST be untouched after draft!
    try testing.expectEqual(live_len, ms.head_seq_offset);
    for (0..2) |kh| {
        const src_off = kh * kv_cap * 256;
        try testing.expectEqualSlices(u16, k_prefix_snap[kh * live_len * 256 .. (kh + 1) * live_len * 256], ms.k_cache.hostSlice(u16).?[src_off .. src_off + live_len * 256]);
        try testing.expectEqualSlices(u16, v_prefix_snap[kh * live_len * 256 .. (kh + 1) * live_len * 256], ms.v_cache.hostSlice(u16).?[src_off .. src_off + live_len * 256]);
        // `draft_k[0]` / `draft_v[0]` MUST match dead suffix `k_cache[live_len]` / `v_cache[live_len]` 0-ULP!
        const suf_off = (kh * kv_cap + live_len) * 256;
        const dk_off = kh * @as(usize, @intCast(ms.draft_k.shape[2])) * 256;
        try testing.expectEqualSlices(u16, ms.k_cache.hostSlice(u16).?[suf_off .. suf_off + 256], ms.draft_k.hostSlice(u16).?[dk_off .. dk_off + 256]);
        try testing.expectEqualSlices(u16, ms.v_cache.hostSlice(u16).?[suf_off .. suf_off + 256], ms.draft_v.hostSlice(u16).?[dk_off .. dk_off + 256]);
    }

    // Abort & re-draft without committing -> must leave `live_len` unchanged and produce identical draft tokens.
    const n2 = try exec.draftStep(0, first_tok, 4, &d2);
    try testing.expectEqual(n1, n2);
    try testing.expectEqual(live_len, ms.head_seq_offset);
    try testing.expectEqualSlices(u32, &d1, &d2);

    // 2. Plain greedy baseline (8 tokens).
    var plain_toks: [8]u32 = undefined;
    exec.resetSlotState(0);
    _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
    var cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
    plain_toks[0] = cur;
    for (1..8) |i| {
        const one = [_]u32{cur};
        _ = try exec.runForwardStep(0, &one, .decode_batch, true, &ple_nh, &tel);
        cur = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
        plain_toks[i] = cur;
    }

    // 3. Speculative greedy with `lm_head_q2` active (2x repeatable) vs `lm_head_q2 = null`:
    //    MUST match `plain_toks` 100% lossless with `rt_jit == 0`!
    const saved_q2 = exec.weights.lm_head_q2;
    defer exec.weights.lm_head_q2 = saved_q2;
    for ([_]bool{ true, true, false }) |use_q2| {
        exec.weights.lm_head_q2 = if (use_q2) saved_q2 else null;
        exec.resetSlotState(0);
        var spec_toks: [8]u32 = undefined;
        var emitted: usize = 0;
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        var anchor = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
        spec_toks[emitted] = anchor;
        emitted += 1;

        while (emitted < 8) {
            const rem_n: usize = 8 - emitted;
            if (rem_n == 1) {
                const one = [_]u32{anchor};
                _ = try exec.runForwardStep(0, &one, .decode_batch, true, &ple_nh, &tel);
                anchor = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
                spec_toks[emitted] = anchor;
                emitted += 1;
                break;
            }
            var draft_buf: [4]u32 = undefined;
            var verify_out: [5]u32 = undefined;
            const d_lim: u32 = @intCast(@min(@as(usize, 4), rem_n - 1));
            const rr = try exec.runGreedySpeculativeRound(0, anchor, d_lim, &draft_buf, &verify_out, &ple_nh, &tel);
            var acc: u32 = 0;
            while (acc < rr.n_draft and verify_out[acc] == draft_buf[acc]) : (acc += 1) {}
            const bonus = verify_out[acc];
            var committed: [5]u32 = undefined;
            committed[0] = anchor;
            for (0..acc) |k| committed[1 + k] = draft_buf[k];
            try exec.commitSpeculativeRound(0, acc, committed[0 .. acc + 1], &ple_nh, &tel);
            for (0..acc) |k| {
                if (emitted < 8) {
                    spec_toks[emitted] = draft_buf[k];
                    emitted += 1;
                }
            }
            if (emitted < 8) {
                spec_toks[emitted] = bonus;
                emitted += 1;
            }
            anchor = bonus;
        }
        try testing.expectEqualSlices(u32, &plain_toks, &spec_toks);
    }

    const rt_after = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    try testing.expectEqual(rt_before, rt_after);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn noopHostLog(_: ?*anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
fn noopHostWake(_: ?*anyopaque) callconv(.c) void {}

fn fillDetBf16(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*e| e.* = qs.f32ToBf16((r.float(f32) - 0.5) * 2.0 * scale);
}

test "qwen4 #144 Part 2 GPU parity: single-sync commitAndDraftNextMtp vs unfused commit+draft (0/partial/full accept, dense & sparse, negative safety)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const VOCAB: usize = 1024;
    const PLE_BASE = 61;
    var ple_nh = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);

    const cfg_json = try buildOq4eMtpPack1024(testing.allocator, io, tmp.dir);
    defer testing.allocator.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(model_dir);

    const cfg = try qwen4.config.parseConfigJson(testing.allocator, cfg_json);
    var exec = qwen4.metal_executor.MetalExecutor.init(
        testing.allocator,
        model_dir,
        cfg,
        .oq4e,
        2112,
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
        testing.allocator,
        model_dir,
        cfg,
        .oq4e,
        2112,
        512,
        1,
        4 * 1024 * 1024 * 1024,
        &ple_nh,
        null,
    );
    defer exec_ref.deinit();

    const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    const rt_before_ref = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec_ref.ctx.dev.runtimeCompileCount() else 0;
    const kh: usize = @intCast(@max(cfg.hc_count, 1) * cfg.hidden_size);
    const qsa_hd: usize = @max(cfg.qsa.head_dim, 128);
    var tel: qwen4.call_telemetry.CallTelemetry = .{};

    // ── Part A: Dense (<= 2048) full 4-subsystem `commitAndDraftNextMtp` (`exec`) vs
    //    unfused `commitSpeculativeTree` + `draftStep` (`exec_ref`) across 0-accept, partial-accept (2),
    //    and full-accept (4) rounds! ──
    {
        var prompt: [24]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 41 + 9) % VOCAB);

        exec.resetSlotState(0);
        exec_ref.resetSlotState(0);
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        _ = try exec_ref.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        const first_tok = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);
        const first_tok_1 = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec_ref.logitsRowPtr(0, 0).?)))[0..VOCAB]);
        try testing.expectEqual(first_tok, first_tok_1);

        // Round 0 initial draft on both executors so both start with identical `draft_k/v/kraw[0]`.
        var d0: [4]u32 = @splat(0);
        var d1: [4]u32 = @splat(0);
        try testing.expectEqual(@as(u32, 4), try exec.draftStep(0, first_tok, 4, &d0));
        try testing.expectEqual(@as(u32, 4), try exec_ref.draftStep(0, first_tok, 4, &d1));
        try testing.expectEqualSlices(u32, &d1, &d0);

        var cur_root: u32 = first_tok;
        const accept_schedule = [_]u32{ 0, 2, 4 };
        for (accept_schedule, 0..) |forced_acc, r_idx| {
            const tree0 = try qwen4.spec_tree.SpecTree.fromLinearChain(cur_root, &d0);
            const tree1 = try qwen4.spec_tree.SpecTree.fromLinearChain(cur_root, &d1);
            var argmax0: [5]u32 = @splat(0);
            var argmax1: [5]u32 = @splat(0);
            _ = try exec.verifySpeculativeTree(0, &tree0, &argmax0, &ple_nh, &tel);
            _ = try exec_ref.verifySpeculativeTree(0, &tree1, &argmax1, &ple_nh, &tel);
            try testing.expectEqualSlices(u32, &argmax1, &argmax0);

            const k_commit: u32 = forced_acc + 1;
            var committed: [5]u32 = @splat(0);
            committed[0] = cur_root;
            for (0..forced_acc) |k| committed[1 + k] = d0[k];
            const next_root: u32 = argmax0[forced_acc];

            // `exec`: SINGLE-SYNC fused `commitAndDraftNextMtp`!
            const fused_before = exec.fused_commit_draft_rounds;
            var next_d0: [4]u32 = @splat(0);
            const n_fused = try exec.commitAndDraftNextMtp(
                0,
                forced_acc,
                committed[0..k_commit],
                null,
                next_root,
                4,
                &next_d0,
                &ple_nh,
                &tel,
            );
            try testing.expectEqual(@as(u32, 4), n_fused);
            try testing.expectEqual(fused_before + 1, exec.fused_commit_draft_rounds);
            try testing.expectEqual(@as(u32, 1), exec.last_receipt.?.command_buffers);
            try testing.expectEqual(@as(u32, 0), exec.last_receipt.?.host_sync_drains);

            // `exec_ref`: UNFUSED 2-CB `commitSpeculativeTree` -> `draftStep`!
            var path_buf: [5]u32 = .{ 0, 1, 2, 3, 4 };
            try exec_ref.commitSpeculativeTree(0, forced_acc, committed[0..k_commit], path_buf[0..k_commit], &ple_nh, &tel);
            var next_d1: [4]u32 = @splat(0);
            const n_unfused = try exec_ref.draftStep(0, next_root, 4, &next_d1);
            try testing.expectEqual(@as(u32, 4), n_unfused);

            // Bit-exact drafted token IDs AND full MTP/slot state parity!
            try testing.expectEqualSlices(u32, &next_d1, &next_d0);
            try testing.expectEqual(exec_ref.slot_states[0].kv_pos, exec.slot_states[0].kv_pos);
            const ms0 = &exec.slot_states[0].mtp.?;
            const ms1 = &exec_ref.slot_states[0].mtp.?;
            try testing.expectEqual(ms1.cursorState(), ms0.cursorState());
            try testing.expect(ms0.draft_k0_valid);
            try testing.expectEqual(exec.slot_states[0].kv_pos, ms0.draft_pos0);
            try testing.expectEqualSlices(u16, ms1.last_stream.hostSlice(u16).?[0..kh], ms0.last_stream.hostSlice(u16).?[0..kh]);
            try testing.expectEqualSlices(u16, ms1.draft_stream.hostSlice(u16).?[0..kh], ms0.draft_stream.hostSlice(u16).?[0..kh]);
            try testing.expectEqualSlices(u16, ms1.draft_kraw.hostSlice(u16).?[0..qsa_hd], ms0.draft_kraw.hostSlice(u16).?[0..qsa_hd]);
            for (0..2) |kv_h| {
                const dk_off = kv_h * @as(usize, @intCast(ms0.draft_k.shape[2])) * 256;
                try testing.expectEqualSlices(u16, ms1.draft_k.hostSlice(u16).?[dk_off .. dk_off + 256], ms0.draft_k.hostSlice(u16).?[dk_off .. dk_off + 256]);
                try testing.expectEqualSlices(u16, ms1.draft_v.hostSlice(u16).?[dk_off .. dk_off + 256], ms0.draft_v.hostSlice(u16).?[dk_off .. dk_off + 256]);
            }

            d0 = next_d0;
            d1 = next_d1;
            cur_root = next_root;
            _ = r_idx;
        }

        // Negative / safety check: out-of-vocabulary fused MTP draft ID (`id == vocab_size` with
        // `nonfinite_flag == 0`) MUST fail closed via `gpu_token_ids.read` BEFORE
        // `finalizeCommitSlotCursors` advances host slot cursors or overwrites `out_next_draft`!
        {
            const tree_nf = try qwen4.spec_tree.SpecTree.fromLinearChain(cur_root, &d0);
            var argmax_a: [5]u32 = @splat(0);
            var argmax_b: [5]u32 = @splat(0);
            _ = try exec.verifySpeculativeTree(0, &tree_nf, &argmax_a, &ple_nh, &tel);
            _ = try exec_ref.verifySpeculativeTree(0, &tree_nf, &argmax_b, &ple_nh, &tel);
            const c0 = [_]u32{cur_root};
            var ref_d = [_]u32{0};
            try testing.expectEqual(@as(u32, 1), try exec.commitAndDraftNextMtp(0, 0, &c0, null, 0, 1, &ref_d, &ple_nh, &tel));
            const drafted = ref_d[0];
            try testing.expect(drafted > 0);

            // `exec_ref` starts at the identical pre-commit state; lowering `vocab_size` to `drafted`
            // keeps `next_root (0) % vocab_size == 0` and `nonfinite_flag == 0` while making the
            // GPU-produced draft token equal `vocab_size`.
            const kv1_before = exec_ref.slot_states[0].kv_pos;
            const live1_before = exec_ref.slot_states[0].mtp.?.head_seq_offset;
            const saved_vocab = exec_ref.cfg.vocab_size;
            exec_ref.cfg.vocab_size = drafted;
            defer exec_ref.cfg.vocab_size = saved_vocab;

            var bad_d = [_]u32{0xCAFE};
            try testing.expectError(
                error.NonFiniteLogits,
                exec_ref.commitAndDraftNextMtp(0, 0, &c0, null, 0, 1, &bad_d, &ple_nh, &tel),
            );
            try testing.expectEqual(@as(u32, 0xCAFE), bad_d[0]);
            try testing.expectEqual(kv1_before, exec_ref.slot_states[0].kv_pos);
            try testing.expectEqual(live1_before, exec_ref.slot_states[0].mtp.?.head_seq_offset);
            try testing.expect(exec_ref.slot_states[0].dirty);
            try testing.expectEqual(@as(u32, 0), exec_ref.slot_states[0].verify_capture.?.active_len);
        }

        // Negative / safety check: `next_max_draft == 0` commits cleanly without drafting!
        {
            const tree0 = try qwen4.spec_tree.SpecTree.fromLinearChain(cur_root, &d0);
            var argmax0: [5]u32 = @splat(0);
            _ = try exec.verifySpeculativeTree(0, &tree0, &argmax0, &ple_nh, &tel);
            const kv_before = exec.slot_states[0].kv_pos;
            const live_before = exec.slot_states[0].mtp.?.head_seq_offset;
            const fused_before = exec.fused_commit_draft_rounds;
            var empty_d: [4]u32 = @splat(0xDEAD);
            const c0 = [_]u32{cur_root};
            const n0 = try exec.commitAndDraftNextMtp(0, 0, &c0, null, argmax0[0], 0, &empty_d, &ple_nh, &tel);
            try testing.expectEqual(@as(u32, 0), n0);
            try testing.expectEqual(fused_before, exec.fused_commit_draft_rounds);
            try testing.expectEqual(kv_before + 1, exec.slot_states[0].kv_pos);
            try testing.expectEqual(live_before + 1, exec.slot_states[0].mtp.?.head_seq_offset);
            try testing.expect(!exec.slot_states[0].mtp.?.draft_k0_valid);
        }
    }

    // ── Part B: Sparse (> 2051) MTP KV lengths — fused 1-CB `encodeMtpCommit` + barrier +
    //    `encodeMtpDraftChain` (`exec`) vs unfused 2-CB `encodeMtpCommit` + `runMtpDraftStep` (`exec_ref`)
    //    across 0-accept, partial-accept (2), and full-accept (4) rounds! ──
    {
        const mtp_w = &exec.weights.mtp.?;
        const mtp_w_ref = &exec_ref.weights.mtp.?;
        const live_init: u32 = 2051;
        const nb_init: u32 = live_init / 4; // 512
        const tail_init: u32 = live_init % 4; // 3
        const st0 = &exec.slot_states[0].mtp.?;
        const st1 = &exec_ref.slot_states[0].mtp.?;
        st0.reset();
        st1.reset();

        fillDetBf16(st0.k_cache.hostSlice(u16).?, 0x1442_0001, 0.2);
        fillDetBf16(st0.v_cache.hostSlice(u16).?, 0x1442_0002, 0.2);
        fillDetBf16(st0.qsa_k_pool.hostSlice(u16).?[0 .. nb_init * 128], 0x1442_0003, 0.25);
        fillDetBf16(st0.qsa_k_raw_tail.hostSlice(u16).?[0 .. tail_init * 128], 0x1442_0004, 0.25);
        fillDetBf16(st0.last_stream.hostSlice(u16).?[0..kh], 0x1442_0005, 0.25);
        @memcpy(st1.k_cache.hostSlice(u16).?, st0.k_cache.hostSlice(u16).?);
        @memcpy(st1.v_cache.hostSlice(u16).?, st0.v_cache.hostSlice(u16).?);
        @memcpy(st1.qsa_k_pool.hostSlice(u16).?[0 .. nb_init * 128], st0.qsa_k_pool.hostSlice(u16).?[0 .. nb_init * 128]);
        @memcpy(st1.qsa_k_raw_tail.hostSlice(u16).?[0 .. tail_init * 128], st0.qsa_k_raw_tail.hostSlice(u16).?[0 .. tail_init * 128]);
        @memcpy(st1.last_stream.hostSlice(u16).?[0..kh], st0.last_stream.hostSlice(u16).?[0..kh]);

        const init_cur: qwen4.spec_decode.MtpCursorState = .{
            .qsa_nb_cached = nb_init,
            .qsa_tail_len = tail_init,
            .head_pos_base = 1,
            .head_seq_offset = live_init,
            .last_pos = live_init,
            .has_last_stream = true,
        };
        st0.applyCursorState(init_cur);
        st1.applyCursorState(init_cur);

        var vh_arena = try exec.ctx.createArena(4 * 1024 * 1024);
        defer vh_arena.deinit();
        const verify_h = try vh_arena.allocTensor(&.{ 5, @intCast(kh) }, .bfloat16);
        var vh_arena_ref = try exec_ref.ctx.createArena(4 * 1024 * 1024);
        defer vh_arena_ref.deinit();
        const verify_h_ref = try vh_arena_ref.allocTensor(&.{ 5, @intCast(kh) }, .bfloat16);

        // Initial Round-0 sparse draft so both executors start with identical `draft_k/v/kraw[0]` at `2052`.
        var cur_tok: u32 = 77;
        var prev_d0: [4]u32 = @splat(0);
        var prev_d1: [4]u32 = @splat(0);
        try testing.expectEqual(@as(u32, 4), try qwen4.drafter_mtp.runMtpDraftStep(exec.fcCtx(), &exec.scratch_arena, &exec.weights, mtp_w, exec.cfg, exec.active_route, st0, exec.slot_states[0].logits_f32, cur_tok, 4, &prev_d0));
        try testing.expectEqual(@as(u32, 4), try qwen4.drafter_mtp.runMtpDraftStep(exec_ref.fcCtx(), &exec_ref.scratch_arena, &exec_ref.weights, mtp_w_ref, exec_ref.cfg, exec_ref.active_route, st1, exec_ref.slot_states[0].logits_f32, cur_tok, 4, &prev_d1));
        try testing.expectEqualSlices(u32, &prev_d1, &prev_d0);

        for ([_]u32{ 0, 2, 4 }, 0..) |acc, ri| {
            fillDetBf16(verify_h.hostSlice(u16).?, 0x1442_1000 + ri, 0.25);
            @memcpy(verify_h_ref.hostSlice(u16).?, verify_h.hostSlice(u16).?);
            const k_commit: u32 = acc + 1;
            var committed: [5]u32 = @splat(0);
            committed[0] = cur_tok;
            for (0..acc) |k| committed[1 + k] = prev_d0[k];
            const next_root: u32 = @intCast((cur_tok * 13 + 31 + ri) % VOCAB);
            const base_pos: u32 = st0.draft_pos0;

            // Slot 0: SINGLE-CB fused `encodeMtpCommit` + barrier + `encodeMtpDraftChain`!
            var fused_d: [4]u32 = @splat(0);
            {
                try exec.scratch_arena.reset();
                const cm_host: qwen4.drafter_mtp.MtpHostScratch = .{
                    .tok_ids = try exec.scratch_arena.allocTensor(&.{@intCast(k_commit)}, .int32),
                };
                var preview_ms = st0.*;
                preview_ms.head_seq_offset = st0.head_seq_offset + k_commit;
                const dh = try qwen4.drafter_mtp.stageMtpDraftChainHost(&exec.scratch_arena, exec.cfg, &preview_ms, next_root, 4, 1);
                var sc_cur = qwen4.drafter_mtp.ScratchCursor.fromArena(&exec.scratch_arena);
                const post_stage_off = sc_cur.offset;

                var cb = try exec.ctx.beginCommandBuffer(false);
                errdefer cb.release();
                var enc = try cb.beginComputeConcurrent();
                errdefer enc.end();
                var next_c = try qwen4.drafter_mtp.encodeMtpCommit(
                    exec.ctx.dev,
                    exec.fcCache(),
                    &enc,
                    &sc_cur,
                    cm_host,
                    &exec.weights,
                    mtp_w,
                    exec.cfg,
                    st0,
                    acc,
                    committed[0..k_commit],
                    verify_h,
                    base_pos,
                );
                try testing.expectEqual(preview_ms.head_seq_offset, next_c.head_seq_offset);
                enc.memoryBarrierBuffers();
                sc_cur.rewind(post_stage_off);
                var mtp_next = st0.*;
                mtp_next.applyCursorState(next_c);
                var logits_row0 = try qs.Tensor.initContiguous(
                    exec.slot_states[0].logits_f32.mtlBuf(),
                    exec.slot_states[0].logits_f32.byteOffset(),
                    exec.slot_states[0].logits_f32.hostPtr(),
                    &.{ 1, @intCast(VOCAB) },
                    .float32,
                );
                logits_row0.owner = exec.slot_states[0].logits_f32.owner;
                try qwen4.drafter_mtp.encodeMtpDraftChain(
                    exec.ctx.dev,
                    exec.fcCache(),
                    &enc,
                    &sc_cur,
                    dh,
                    &exec.weights,
                    mtp_w,
                    exec.cfg,
                    exec.active_route,
                    &mtp_next,
                    logits_row0,
                    4,
                    exec.speedBorders(),
                );
                enc.end();
                _ = try cb.commitAndWait();
                try testing.expectEqual(@as(u32, 0), dh.nonfinite_flag.hostSlice(u32).?[0]);
                const pos_base: u32 = @intCast(next_c.head_pos_base);
                next_c.draft_pos0 = pos_base + next_c.head_seq_offset;
                next_c.draft_k0_valid = true;
                st0.applyCursorState(next_c);
                const ids_s = dh.draft_ids_gpu.hostSlice(i32).?;
                for (0..4) |di| fused_d[di] = @intCast(ids_s[1 + di]);
            }

            // `exec_ref`: UNFUSED 2-CB `encodeMtpCommit` -> `runMtpDraftStep`!
            var unfused_d: [4]u32 = @splat(0);
            {
                try exec_ref.scratch_arena.reset();
                const cm_host: qwen4.drafter_mtp.MtpHostScratch = .{
                    .tok_ids = try exec_ref.scratch_arena.allocTensor(&.{@intCast(k_commit)}, .int32),
                };
                var sc_cur = qwen4.drafter_mtp.ScratchCursor.fromArena(&exec_ref.scratch_arena);
                var cb = try exec_ref.ctx.beginCommandBuffer(false);
                errdefer cb.release();
                var enc = try cb.beginComputeConcurrent();
                errdefer enc.end();
                const next_c = try qwen4.drafter_mtp.encodeMtpCommit(
                    exec_ref.ctx.dev,
                    exec_ref.fcCache(),
                    &enc,
                    &sc_cur,
                    cm_host,
                    &exec_ref.weights,
                    mtp_w_ref,
                    exec_ref.cfg,
                    st1,
                    acc,
                    committed[0..k_commit],
                    verify_h_ref,
                    base_pos,
                );
                enc.end();
                _ = try cb.commitAndWait();
                st1.applyCursorState(next_c);
                try testing.expectEqual(@as(u32, 4), try qwen4.drafter_mtp.runMtpDraftStep(exec_ref.fcCtx(), &exec_ref.scratch_arena, &exec_ref.weights, mtp_w_ref, exec_ref.cfg, exec_ref.active_route, st1, exec_ref.slot_states[0].logits_f32, next_root, 4, &unfused_d));
            }

            // Bit-exact sparse draft tokens + exact cursors + 0-ULP streams/overlay!
            try testing.expectEqualSlices(u32, &unfused_d, &fused_d);
            try testing.expectEqual(st1.cursorState(), st0.cursorState());
            try testing.expect(st0.head_seq_offset > 2051);
            try testing.expectEqualSlices(u16, st1.last_stream.hostSlice(u16).?[0..kh], st0.last_stream.hostSlice(u16).?[0..kh]);
            try testing.expectEqualSlices(u16, st1.draft_stream.hostSlice(u16).?[0..kh], st0.draft_stream.hostSlice(u16).?[0..kh]);
            try testing.expectEqualSlices(u16, st1.draft_kraw.hostSlice(u16).?[0..qsa_hd], st0.draft_kraw.hostSlice(u16).?[0..qsa_hd]);

            prev_d0 = fused_d;
            prev_d1 = unfused_d;
            cur_tok = next_root;
        }
    }

    const rt_after = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    try testing.expectEqual(rt_before, rt_after);
    const rt_after_ref = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec_ref.ctx.dev.runtimeCompileCount() else 0;
    try testing.expectEqual(rt_before_ref, rt_after_ref);
}

test "qwen4 #144 Part 2 GPU E2E: engine_entry fused commitAndDraftNextMtp parity, stop-token, and cancel safety" {
    try runFusedMtpEngineE2e(.resident);
}

test "GPU E2E: MTP drafts with a cached PLE table give the plain text, with stop-token and cancel safety" {
    try runFusedMtpEngineE2e(.cached);
}

fn runFusedMtpEngineE2e(ple_mode: qwen4.ple_storage.PleMode) !void {
    // A cached table needs the drafts on the host, so its rounds check them in a second command buffer.
    const one_sync = ple_mode == .resident;
    const options_json: []const u8 = switch (ple_mode) {
        .resident => "{\"route\":\"oq4e\",\"prefill_chunk\":512,\"ple_mode\":\"resident\"}",
        .cached => "{\"route\":\"oq4e\",\"prefill_chunk\":512,\"ple_mode\":\"cached\",\"ple_cache_mb\":1}",
    };
    const io = std.Io.Threaded.global_single_threaded.io();
    var probe_ctx = qs.Context.init(testing.allocator) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const ok_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    probe_ctx.deinit();
    if (!ok_nax) return error.SkipZigTest;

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
    const cfg_json = try buildOq4eMtpPack1024(testing.allocator, io, tmp.dir);
    defer testing.allocator.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(model_dir);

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
        .options_json = qwen4.vtable.Str.of(options_json),
        .host = &host,
    };

    const eng = qwen4.engine_entry.loadEngineV2();
    var e_info: qwen4.engine_entry.Info = .{};
    var e_v: qwen4.engine_entry.Verdict = .{};
    const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
    defer eng.close.?(eh);
    try testing.expect(e_v.isOk());
    try testing.expect(e_info.caps.drafts);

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

    var prompt: [24]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % 1024);

    // 1. Plain baseline (12 tokens).
    var c_plain: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 1, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_plain), .event = SyncCol.onEvent }).isOk());
    c_plain.mu.lockUncancelable(io);
    while (!c_plain.done) c_plain.cond.waitUncancelable(io, &c_plain.mu);
    c_plain.mu.unlock(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_plain.reason);
    try testing.expectEqual(@as(usize, 12), c_plain.len);

    // 2. Speculative MTP with fused `commitAndDraftNextMtp`: exact match + `fused_commit_draft_rounds > 0`!
    var c_spec: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 2, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_spec), .event = SyncCol.onEvent }).isOk());
    c_spec.mu.lockUncancelable(io);
    while (!c_spec.done) c_spec.cond.waitUncancelable(io, &c_spec.mu);
    c_spec.mu.unlock(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_spec.reason);
    try testing.expectEqual(@as(usize, 12), c_spec.len);
    try testing.expect(c_spec.drafted > 0);
    try testing.expect(qwen4.engine_entry.lastFusedCommitDraftRoundsForTest(eh) > 0);
    try testing.expectEqual(one_sync, qwen4.engine_entry.lastFusedMtpVerifyConsumedRoundsForTest(eh) > 0);
    try testing.expectEqualSlices(u32, c_plain.toks[0..12], c_spec.toks[0..12]);

    // 2b. Sparse (> 2051) prompt (`plen = 2060`): proves #150 lifted cap + fused `commitAndDraftNextMtp`
    //     parity AND #139 chained scratch high-water (`observed <= planned`) end-to-end!
    const sparse_prompt = try testing.allocator.alloc(u32, 2060);
    defer testing.allocator.free(sparse_prompt);
    for (sparse_prompt, 0..) |*t, i| t.* = @intCast((i * 29 + 7) % 1024);

    var c_sp_plain: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 20, &.{
        .prompt = qwen4.vtable.Span(u32).of(sparse_prompt),
        .max_tokens = 12,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_sp_plain), .event = SyncCol.onEvent }).isOk());
    c_sp_plain.mu.lockUncancelable(io);
    while (!c_sp_plain.done) c_sp_plain.cond.waitUncancelable(io, &c_sp_plain.mu);
    c_sp_plain.mu.unlock(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_sp_plain.reason);
    try testing.expectEqual(@as(usize, 12), c_sp_plain.len);

    var c_sp_spec: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 21, &.{
        .prompt = qwen4.vtable.Span(u32).of(sparse_prompt),
        .max_tokens = 12,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_sp_spec), .event = SyncCol.onEvent }).isOk());
    c_sp_spec.mu.lockUncancelable(io);
    while (!c_sp_spec.done) c_sp_spec.cond.waitUncancelable(io, &c_sp_spec.mu);
    c_sp_spec.mu.unlock(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_sp_spec.reason);
    try testing.expectEqual(@as(usize, 12), c_sp_spec.len);
    try testing.expect(c_sp_spec.drafted > 0);
    try testing.expect(qwen4.engine_entry.lastFusedCommitDraftRoundsForTest(eh) > 0);
    try testing.expectEqual(one_sync, qwen4.engine_entry.lastFusedMtpVerifyConsumedRoundsForTest(eh) > 0);
    try testing.expectEqualSlices(u32, c_sp_plain.toks[0..12], c_sp_spec.toks[0..12]);
    if (qwen4.engine_entry.mtpChainedScratchStatsForTest(eh)) |sc_stats| {
        try testing.expect(sc_stats.observed_high_water > 0);
        try testing.expect(sc_stats.observed_high_water <= sc_stats.planned);
    }

    // 3. Stop-token hit mid-generation (at token index 5): stops cleanly with exact prefix.
    const stop_tok = c_plain.toks[5];
    const eos_arr = [_]u32{stop_tok};
    var c_stop: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 3, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = false,
        .eos = qwen4.vtable.Span(u32).of(&eos_arr),
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_stop), .event = SyncCol.onEvent }).isOk());
    c_stop.mu.lockUncancelable(io);
    while (!c_stop.done) c_stop.cond.waitUncancelable(io, &c_stop.mu);
    c_stop.mu.unlock(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.stop, c_stop.reason);
    // Find first occurrence of `stop_tok` in `c_plain.toks[0..12]`.
    var exp_stop_len: usize = 0;
    while (exp_stop_len < 12 and c_plain.toks[exp_stop_len] != stop_tok) : (exp_stop_len += 1) {}
    try testing.expectEqual(exp_stop_len, c_stop.len);
    try testing.expectEqualSlices(u32, c_plain.toks[0..exp_stop_len], c_stop.toks[0..c_stop.len]);

    // 4. Cancel mid-request on Round 2 before commit (after Round 1 fused commit+draft!),
    //    then verify a follow-up request on the same engine handle has zero corruption & exact parity!
    const CancelCtx = struct {
        eng_vt: *const qwen4.engine_entry.Engine,
        eh: *anyopaque,
        calls: std.atomic.Value(u32) = .init(0),
        fn hook(raw: ?*anyopaque, req_id: u64) void {
            const c: *@This() = @ptrCast(@alignCast(raw.?));
            if (c.calls.fetchAdd(1, .acq_rel) == 1) {
                _ = c.eng_vt.cancel.?(c.eh, req_id);
            }
        }
    };
    var cancel_ctx: CancelCtx = .{ .eng_vt = &eng, .eh = eh };
    qwen4.engine_entry.setTestBeforeCommitHook(eh, CancelCtx.hook, @ptrCast(&cancel_ctx));
    defer qwen4.engine_entry.setTestBeforeCommitHook(eh, null, null);

    var c_cancel: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 4, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_cancel), .event = SyncCol.onEvent }).isOk());
    c_cancel.mu.lockUncancelable(io);
    while (!c_cancel.done) c_cancel.cond.waitUncancelable(io, &c_cancel.mu);
    c_cancel.mu.unlock(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.cancelled, c_cancel.reason);
    try testing.expect(cancel_ctx.calls.load(.acquire) >= 2);

    // Clear hook and run follow-up request -> must match `c_plain` 100%!
    qwen4.engine_entry.setTestBeforeCommitHook(eh, null, null);
    var c_after: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 5, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = false,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_after), .event = SyncCol.onEvent }).isOk());
    c_after.mu.lockUncancelable(io);
    while (!c_after.done) c_after.cond.waitUncancelable(io, &c_after.mu);
    c_after.mu.unlock(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_after.reason);
    try testing.expectEqual(@as(usize, 12), c_after.len);
    try testing.expect(qwen4.engine_entry.lastFusedCommitDraftRoundsForTest(eh) > 0);
    try testing.expectEqual(one_sync, qwen4.engine_entry.lastFusedMtpVerifyConsumedRoundsForTest(eh) > 0);
    try testing.expectEqualSlices(u32, c_plain.toks[0..12], c_after.toks[0..12]);
}

test "qwen4 #207 item 2 GPU parity: single-sync commitAndDraftVerifyNextMtp vs unfused commit+draft+verify (0/partial/full accept, dense & sparse, nonfinite, discard)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const VOCAB: usize = 1024;
    const PLE_BASE = 61;
    var ple_nh = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);

    const cfg_json = try buildOq4eMtpPack1024(testing.allocator, io, tmp.dir);
    defer testing.allocator.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(model_dir);

    const cfg = try qwen4.config.parseConfigJson(testing.allocator, cfg_json);
    var exec = qwen4.metal_executor.MetalExecutor.init(
        testing.allocator,
        model_dir,
        cfg,
        .oq4e,
        2112,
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
        testing.allocator,
        model_dir,
        cfg,
        .oq4e,
        2112,
        512,
        1,
        4 * 1024 * 1024 * 1024,
        &ple_nh,
        null,
    );
    defer exec_ref.deinit();

    const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    const rt_before_ref = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec_ref.ctx.dev.runtimeCompileCount() else 0;
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    const DRAFTS: u32 = qwen4.metal_executor.MetalExecutor.OQ4E_MAX_DRAFTS;
    const LINE_PATH = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };

    // ── Part A: Dense (<= 2048) multi-round chained 1-sync `commitAndDraftVerifyNextMtp` (`exec`)
    //    vs unfused 3-sync `commitSpeculativeTree` + `draftStep` + `verifySpeculativeTree` (`exec_ref`)
    //    at the served maximum of drafts, across no, partial, and full acceptance! ──
    {
        var prompt: [24]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 41 + 9) % VOCAB);

        exec.resetSlotState(0);
        exec_ref.resetSlotState(0);
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        _ = try exec_ref.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        const first_tok = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);

        // Round 0: both executors run identical chained draft+verify.
        var d0: [DRAFTS]u32 = @splat(0);
        var d1: [DRAFTS]u32 = @splat(0);
        var a0: [DRAFTS + 1]u32 = @splat(0);
        var a1: [DRAFTS + 1]u32 = @splat(0);
        try testing.expectEqual(DRAFTS, (try exec.runGreedySpeculativeRound(0, first_tok, DRAFTS, &d0, &a0, &ple_nh, &tel)).n_draft);
        try testing.expectEqual(DRAFTS, (try exec_ref.runGreedySpeculativeRound(0, first_tok, DRAFTS, &d1, &a1, &ple_nh, &tel)).n_draft);
        try testing.expectEqualSlices(u32, &d1, &d0);
        try testing.expectEqualSlices(u32, &a1, &a0);

        var cur_root: u32 = first_tok;
        const accept_schedule = [_]u32{ 0, 2, DRAFTS, 4, 1 };
        for (accept_schedule) |forced_acc| {
            const k_commit: u32 = forced_acc + 1;
            var committed: [DRAFTS + 1]u32 = @splat(0);
            committed[0] = cur_root;
            for (0..forced_acc) |k| committed[1 + k] = d0[k];
            const next_root: u32 = a0[forced_acc];

            // `exec`: 1-sync `commitAndDraftVerifyNextMtp` (commit(r) + draft(r+1) + verify(r+1) in 1 StepScope!).
            const fused_before = exec.fused_commit_draft_rounds;
            var next_d0: [DRAFTS]u32 = @splat(0);
            var next_a0: [DRAFTS + 1]u32 = @splat(0);
            const res = try exec.commitAndDraftVerifyNextMtp(
                0,
                forced_acc,
                committed[0..k_commit],
                null,
                next_root,
                DRAFTS,
                &next_d0,
                &next_a0,
                &ple_nh,
                &tel,
            );
            try testing.expectEqual(DRAFTS, res.n_draft);
            try testing.expect(res.receipt != null);
            try testing.expectEqual(@as(u32, 0), res.receipt.?.host_sync_drains);
            try testing.expectEqual(fused_before + 1, exec.fused_commit_draft_rounds);

            // `exec_ref`: unfused 3-sync `commitSpeculativeTree` -> `draftStep` -> `verifySpeculativeTree`.
            try exec_ref.commitSpeculativeTree(0, forced_acc, committed[0..k_commit], LINE_PATH[0..k_commit], &ple_nh, &tel);
            var next_d1: [DRAFTS]u32 = @splat(0);
            try testing.expectEqual(DRAFTS, try exec_ref.draftStep(0, next_root, DRAFTS, &next_d1));
            const tree1 = try qwen4.spec_tree.SpecTree.fromLinearChain(next_root, &next_d1);
            var next_a1: [DRAFTS + 1]u32 = @splat(0);
            _ = try exec_ref.verifySpeculativeTree(0, &tree1, &next_a1, &ple_nh, &tel);

            // 0-ULP bit-exact draft tokens, verify argmaxes, verify logits, cursors, and verify capture!
            try testing.expectEqualSlices(u32, &next_d1, &next_d0);
            try testing.expectEqualSlices(u32, &next_a1, &next_a0);
            const log0_bits = exec.slot_states[0].logits_f32.hostSlice(u32).?[0 .. (DRAFTS + 1) * VOCAB];
            const log1_bits = exec_ref.slot_states[0].logits_f32.hostSlice(u32).?[0 .. (DRAFTS + 1) * VOCAB];
            try testing.expectEqualSlices(u32, log1_bits, log0_bits);

            try testing.expectEqual(exec_ref.slot_states[0].kv_pos, exec.slot_states[0].kv_pos);
            try testing.expectEqual(exec_ref.slot_states[0].gdn_buf_idx, exec.slot_states[0].gdn_buf_idx);
            try testing.expectEqualSlices(u32, exec_ref.slot_states[0].qsa_nb_cached, exec.slot_states[0].qsa_nb_cached);
            try testing.expectEqualSlices(u32, exec_ref.slot_states[0].qsa_k_tail_lens, exec.slot_states[0].qsa_k_tail_lens);
            try testing.expectEqual(exec_ref.slot_states[0].ple_prev_valid, exec.slot_states[0].ple_prev_valid);
            try testing.expectEqual(exec_ref.slot_states[0].ple_conv_valid, exec.slot_states[0].ple_conv_valid);
            try testing.expectEqual(exec_ref.slot_states[0].ple_prev_toks, exec.slot_states[0].ple_prev_toks);
            try testing.expectEqual(exec_ref.slot_states[0].mtp.?.cursorState(), exec.slot_states[0].mtp.?.cursorState());

            const vc0 = &exec.slot_states[0].verify_capture.?;
            const vc1 = &exec_ref.slot_states[0].verify_capture.?;
            try testing.expectEqual(vc1.active_len, vc0.active_len);
            try testing.expectEqual(vc1.active_kv_pos, vc0.active_kv_pos);
            try testing.expectEqualSlices(u32, vc1.active_tokens[0 .. DRAFTS + 1], vc0.active_tokens[0 .. DRAFTS + 1]);
            try testing.expectEqual(vc1.gdn_full_accept_valid, vc0.gdn_full_accept_valid);
            try testing.expectEqual(vc1.gdn_replay_valid, vc0.gdn_replay_valid);

            d0 = next_d0;
            d1 = next_d1;
            a0 = next_a0;
            a1 = next_a1;
            cur_root = next_root;
        }

        // Discard safety (simulating `emitTokens == .stop` / cancel / kept turn after 1-sync):
        // `exec` already has Round `N+1` verified read-only; discarding it and running plain
        // `decode_batch` from `cur_root` MUST match `exec_ref` (which runs plain `decode_batch` at
        // the exact same post-commit state) 0-ULP bit-for-bit!
        {
            const dec_tok = [_]u32{cur_root};
            _ = try exec.runForwardStep(0, &dec_tok, .decode_batch, true, &ple_nh, &tel);
            _ = try exec_ref.runForwardStep(0, &dec_tok, .decode_batch, true, &ple_nh, &tel);
            const p0 = exec.slot_states[0].logits_f32.hostSlice(u32).?[0..VOCAB];
            const p1 = exec_ref.slot_states[0].logits_f32.hostSlice(u32).?[0..VOCAB];
            try testing.expectEqualSlices(u32, p1, p0);
        }

        // Negative / non-finite isolation checks (Round N+1 must NEVER lose Round N's tokens):
        {
            const path0 = [_]u32{0};
            const c0 = [_]u32{cur_root};

            // (1a) Draft non-finite: `exec` fused vs `exec_ref` unfused
            {
                const tree_nf = try qwen4.spec_tree.SpecTree.fromLinearChain(cur_root, &d0);
                var am_a: [DRAFTS + 1]u32 = @splat(0);
                var am_b: [DRAFTS + 1]u32 = @splat(0);
                _ = try exec.verifySpeculativeTree(0, &tree_nf, &am_a, &ple_nh, &tel);
                _ = try exec_ref.verifySpeculativeTree(0, &tree_nf, &am_b, &ple_nh, &tel);

                const mtp_norm_t = exec.weights.mtp.?.mixer.hc_norm_raw orelse exec.weights.mtp.?.mixer.hc_norm;
                const mtp_norm_s = mtp_norm_t.hostSlice(u16).?;
                const saved_w = mtp_norm_s[0];
                mtp_norm_s[0] = 0x7FC0; // BF16 NaN
                defer mtp_norm_s[0] = saved_w;

                const mtp_norm_ref_t = exec_ref.weights.mtp.?.mixer.hc_norm_raw orelse exec_ref.weights.mtp.?.mixer.hc_norm;
                const mtp_norm_ref_s = mtp_norm_ref_t.hostSlice(u16).?;
                const saved_w_ref = mtp_norm_ref_s[0];
                mtp_norm_ref_s[0] = 0x7FC0; // BF16 NaN
                defer mtp_norm_ref_s[0] = saved_w_ref;

                const fused_before = exec.fused_commit_draft_rounds;
                var bad_d = [_]u32{0xCAFE};
                var bad_a = [_]u32{ 0xBEEF, 0xDEAD };
                const r_nf = try exec.commitAndDraftVerifyNextMtp(0, 0, &c0, null, 0, 1, &bad_d, &bad_a, &ple_nh, &tel);
                try testing.expectEqual(@as(u32, 0), r_nf.n_draft);
                try testing.expect(r_nf.receipt == null);
                try testing.expectEqual(fused_before, exec.fused_commit_draft_rounds);
                try testing.expectEqual(@as(u32, 0xCAFE), bad_d[0]);
                try testing.expectEqual(@as(u32, 0xBEEF), bad_a[0]);
                try testing.expectEqual(@as(u32, 0xDEAD), bad_a[1]);
                try testing.expectEqual(@as(u32, 0), exec.slot_states[0].verify_capture.?.active_len);
                try testing.expect(!exec.slot_states[0].mtp.?.draft_k0_valid);

                // Unfused reference executor commits Round N cleanly with identical cursors.
                try exec_ref.commitSpeculativeTree(0, 0, &c0, &path0, &ple_nh, &tel);
                try testing.expectEqual(exec_ref.slot_states[0].kv_pos, exec.slot_states[0].kv_pos);
                try testing.expectEqual(exec_ref.slot_states[0].gdn_buf_idx, exec.slot_states[0].gdn_buf_idx);
                try testing.expectEqualSlices(u32, exec_ref.slot_states[0].qsa_nb_cached, exec.slot_states[0].qsa_nb_cached);
                try testing.expectEqualSlices(u32, exec_ref.slot_states[0].qsa_k_tail_lens, exec.slot_states[0].qsa_k_tail_lens);
                try testing.expectEqual(exec_ref.slot_states[0].ple_prev_toks, exec.slot_states[0].ple_prev_toks);
                try testing.expectEqual(exec_ref.slot_states[0].mtp.?.head_seq_offset, exec.slot_states[0].mtp.?.head_seq_offset);

                // Next round reports `error.NonFiniteLogits` on BOTH executors!
                try testing.expectError(error.NonFiniteLogits, exec.runGreedySpeculativeRound(0, 0, 1, &bad_d, &bad_a, &ple_nh, &tel));
                try testing.expectError(error.NonFiniteLogits, exec_ref.runGreedySpeculativeRound(0, 0, 1, &bad_d, &bad_a, &ple_nh, &tel));
            }

            // (1b) Verify non-finite (with finite draft!): `exec` fused vs `exec_ref` unfused
            {
                const tree_nf = try qwen4.spec_tree.SpecTree.fromLinearChain(cur_root, &d0);
                var am_a: [DRAFTS + 1]u32 = @splat(0);
                var am_b: [DRAFTS + 1]u32 = @splat(0);
                _ = try exec.verifySpeculativeTree(0, &tree_nf, &am_a, &ple_nh, &tel);
                _ = try exec_ref.verifySpeculativeTree(0, &tree_nf, &am_b, &ple_nh, &tel);

                const final_norm_t = exec.weights.final_mixer.hc_norm_raw orelse exec.weights.final_mixer.hc_norm;
                const final_norm_s = final_norm_t.hostSlice(u16).?;
                const saved_w = final_norm_s[0];
                final_norm_s[0] = 0x7FC0; // BF16 NaN
                defer final_norm_s[0] = saved_w;

                const final_norm_ref_t = exec_ref.weights.final_mixer.hc_norm_raw orelse exec_ref.weights.final_mixer.hc_norm;
                const final_norm_ref_s = final_norm_ref_t.hostSlice(u16).?;
                const saved_w_ref = final_norm_ref_s[0];
                final_norm_ref_s[0] = 0x7FC0; // BF16 NaN
                defer final_norm_ref_s[0] = saved_w_ref;

                const fused_before = exec.fused_commit_draft_rounds;
                var bad_d = [_]u32{0xCAFE};
                var bad_a = [_]u32{ 0xBEEF, 0xDEAD };
                const r_nf = try exec.commitAndDraftVerifyNextMtp(0, 0, &c0, null, 0, 1, &bad_d, &bad_a, &ple_nh, &tel);
                try testing.expectEqual(@as(u32, 0), r_nf.n_draft);
                try testing.expect(r_nf.receipt == null);
                try testing.expectEqual(fused_before, exec.fused_commit_draft_rounds);
                try testing.expectEqual(@as(u32, 0xCAFE), bad_d[0]);
                try testing.expectEqual(@as(u32, 0xBEEF), bad_a[0]);
                try testing.expectEqual(@as(u32, 0xDEAD), bad_a[1]);
                try testing.expectEqual(@as(u32, 0), exec.slot_states[0].verify_capture.?.active_len);
                try testing.expect(!exec.slot_states[0].mtp.?.draft_k0_valid);

                try exec_ref.commitSpeculativeTree(0, 0, &c0, &path0, &ple_nh, &tel);
                try testing.expectEqual(exec_ref.slot_states[0].kv_pos, exec.slot_states[0].kv_pos);
                try testing.expectEqual(exec_ref.slot_states[0].gdn_buf_idx, exec.slot_states[0].gdn_buf_idx);
                try testing.expectEqualSlices(u32, exec_ref.slot_states[0].qsa_nb_cached, exec.slot_states[0].qsa_nb_cached);
                try testing.expectEqualSlices(u32, exec_ref.slot_states[0].qsa_k_tail_lens, exec.slot_states[0].qsa_k_tail_lens);
                try testing.expectEqual(exec_ref.slot_states[0].ple_prev_toks, exec.slot_states[0].ple_prev_toks);
                try testing.expectEqual(exec_ref.slot_states[0].mtp.?.head_seq_offset, exec.slot_states[0].mtp.?.head_seq_offset);

                try testing.expectError(error.NonFiniteLogits, exec.runGreedySpeculativeRound(0, 0, 1, &bad_d, &bad_a, &ple_nh, &tel));
                try testing.expectError(error.NonFiniteLogits, exec_ref.runGreedySpeculativeRound(0, 0, 1, &bad_d, &bad_a, &ple_nh, &tel));
            }
        }

        // (2) `next_max_draft == 0` commits cleanly without drafting or verifying.
        {
            exec.resetSlotState(0);
            _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
            var d_z: [4]u32 = @splat(0);
            var a_z: [5]u32 = @splat(0);
            try testing.expectEqual(@as(u32, 4), (try exec.runGreedySpeculativeRound(0, first_tok, 4, &d_z, &a_z, &ple_nh, &tel)).n_draft);
            const kv_before = exec.slot_states[0].kv_pos;
            const live_before = exec.slot_states[0].mtp.?.head_seq_offset;
            const fused_before = exec.fused_commit_draft_rounds;
            var empty_d: [4]u32 = @splat(0xDEAD);
            var empty_a: [5]u32 = @splat(0xBEEF);
            const c0 = [_]u32{first_tok};
            const r0 = try exec.commitAndDraftVerifyNextMtp(0, 0, &c0, null, a_z[0], 0, &empty_d, &empty_a, &ple_nh, &tel);
            try testing.expectEqual(@as(u32, 0), r0.n_draft);
            try testing.expect(r0.receipt == null);
            try testing.expectEqual(fused_before, exec.fused_commit_draft_rounds);
            try testing.expectEqual(kv_before + 1, exec.slot_states[0].kv_pos);
            try testing.expectEqual(live_before + 1, exec.slot_states[0].mtp.?.head_seq_offset);
            try testing.expectEqual(@as(u32, 0), exec.slot_states[0].verify_capture.?.active_len);
            try testing.expectEqual(@as(u32, 0xDEAD), empty_d[0]);
            try testing.expectEqual(@as(u32, 0xBEEF), empty_a[0]);
        }
    }

    // ── Part B: Sparse (> 2051) KV length — full 4-subsystem 1-sync `commitAndDraftVerifyNextMtp`
    //    (`exec`) vs unfused `commitSpeculativeTree` + `draftStep` + `verifySpeculativeTree` (`exec_ref`)
    //    across no, partial, and full acceptance! ──
    {
        const sparse_prompt = try testing.allocator.alloc(u32, 2056);
        defer testing.allocator.free(sparse_prompt);
        for (sparse_prompt, 0..) |*t, i| t.* = @intCast((i * 29 + 7) % VOCAB);

        exec.resetSlotState(0);
        exec_ref.resetSlotState(0);
        var pos: usize = 0;
        while (pos < sparse_prompt.len) {
            const end = @min(pos + 512, sparse_prompt.len);
            const emit = (end == sparse_prompt.len);
            _ = try exec.runForwardStep(0, sparse_prompt[pos..end], .prefill, emit, &ple_nh, &tel);
            _ = try exec_ref.runForwardStep(0, sparse_prompt[pos..end], .prefill, emit, &ple_nh, &tel);
            pos = end;
        }
        try testing.expect(exec.slot_states[0].kv_pos > 2051);
        const first_tok = argmaxF32Slice(@as([*]const f32, @ptrCast(@alignCast(exec.logitsRowPtr(0, 0).?)))[0..VOCAB]);

        var d0: [DRAFTS]u32 = @splat(0);
        var d1: [DRAFTS]u32 = @splat(0);
        var a0: [DRAFTS + 1]u32 = @splat(0);
        var a1: [DRAFTS + 1]u32 = @splat(0);
        try testing.expectEqual(DRAFTS, (try exec.runGreedySpeculativeRound(0, first_tok, DRAFTS, &d0, &a0, &ple_nh, &tel)).n_draft);
        try testing.expectEqual(DRAFTS, (try exec_ref.runGreedySpeculativeRound(0, first_tok, DRAFTS, &d1, &a1, &ple_nh, &tel)).n_draft);
        try testing.expectEqualSlices(u32, &d1, &d0);
        try testing.expectEqualSlices(u32, &a1, &a0);

        var cur_root: u32 = first_tok;
        for ([_]u32{ 0, 2, DRAFTS, 4 }) |forced_acc| {
            const k_commit: u32 = forced_acc + 1;
            var committed: [DRAFTS + 1]u32 = @splat(0);
            committed[0] = cur_root;
            for (0..forced_acc) |k| committed[1 + k] = d0[k];
            const next_root: u32 = a0[forced_acc];

            var next_d0: [DRAFTS]u32 = @splat(0);
            var next_a0: [DRAFTS + 1]u32 = @splat(0);
            const res = try exec.commitAndDraftVerifyNextMtp(
                0,
                forced_acc,
                committed[0..k_commit],
                null,
                next_root,
                DRAFTS,
                &next_d0,
                &next_a0,
                &ple_nh,
                &tel,
            );
            try testing.expectEqual(DRAFTS, res.n_draft);
            try testing.expectEqual(@as(u32, 0), res.receipt.?.host_sync_drains);

            try exec_ref.commitSpeculativeTree(0, forced_acc, committed[0..k_commit], LINE_PATH[0..k_commit], &ple_nh, &tel);
            var next_d1: [DRAFTS]u32 = @splat(0);
            try testing.expectEqual(DRAFTS, try exec_ref.draftStep(0, next_root, DRAFTS, &next_d1));
            const tree1 = try qwen4.spec_tree.SpecTree.fromLinearChain(next_root, &next_d1);
            var next_a1: [DRAFTS + 1]u32 = @splat(0);
            _ = try exec_ref.verifySpeculativeTree(0, &tree1, &next_a1, &ple_nh, &tel);

            try testing.expectEqualSlices(u32, &next_d1, &next_d0);
            try testing.expectEqualSlices(u32, &next_a1, &next_a0);
            const log0_bits = exec.slot_states[0].logits_f32.hostSlice(u32).?[0 .. (DRAFTS + 1) * VOCAB];
            const log1_bits = exec_ref.slot_states[0].logits_f32.hostSlice(u32).?[0 .. (DRAFTS + 1) * VOCAB];
            try testing.expectEqualSlices(u32, log1_bits, log0_bits);
            try testing.expectEqual(exec_ref.slot_states[0].kv_pos, exec.slot_states[0].kv_pos);
            try testing.expectEqual(exec_ref.slot_states[0].mtp.?.cursorState(), exec.slot_states[0].mtp.?.cursorState());

            d0 = next_d0;
            d1 = next_d1;
            a0 = next_a0;
            a1 = next_a1;
            cur_root = next_root;
        }
        try testing.expect(exec.slot_states[0].mtp.?.chained_scratch_high_water > 0);
        try testing.expect(exec.slot_states[0].mtp.?.chained_scratch_high_water <= exec.planned_drafter_chained_scratch);
    }

    // ── Part C: the startup timing gives a time to every number of drafts and leaves the slot empty;
    //    served sparse rounds then change the sparse times only. ──
    {
        exec.resetSlotState(0);
        try testing.expect(exec.mtpRoundLadderAt(0) == null);
        exec.calibrateMtpRounds(0, &ple_nh);
        const startup = exec.mtpRoundLadderAt(0).?;
        try testing.expectEqual(DRAFTS, startup.block);
        try testing.expect(std.math.isFinite(startup.plain));
        for (startup.drafts[1 .. DRAFTS + 1]) |ms| try testing.expect(std.math.isFinite(ms) and ms > 0);
        try testing.expectEqual(@as(u32, 0), exec.slot_states[0].kv_pos);

        for (0..50) |_| exec.observeMtpRound(2051, 3, startup.drafts[3] * 1.2);
        try testing.expect(exec.mtpRoundLadderAt(2051).?.drafts[3] > startup.drafts[3] * 1.15);
        try testing.expectEqual(startup, exec.mtpRoundLadderAt(2050).?);
    }

    const rt_after = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    try testing.expectEqual(rt_before, rt_after);
    const rt_after_ref = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec_ref.ctx.dev.runtimeCompileCount() else 0;
    try testing.expectEqual(rt_before_ref, rt_after_ref);
}
