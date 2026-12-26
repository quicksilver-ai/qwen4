// SPDX-License-Identifier: Apache-2.0
//! Issue #144 GPU Parity & Repeatability Tests: oQ4e MTP P0 Speed Wins.
//!
//! Proves on live Apple10 Metal GPU:
//!   1. `qwen4_q6_g64_to_q2_g64` + `encodeOq4eQ2LmHeadGreedyArgmax` (`qwen4_q2_top32_rerank_q6_g64`):
//!      - Quantizer `(wq_q2, ws_q2, wb_q2)` matches an independent CPU reference 0-ULP bit-for-bit.
//!      - `M = 1, 2, 3, 4, 8`: Q2 coarse shortlist + exact Q6-G64 Top-32 rescore matches full-vocab
//!        `encodeOq4eLmHeadDecode` argmax (0-ULP on rescored rows), preserves strict lowest-index
//!        tie-breaking, respects `suppress_mask`, and catches `NaN` via `nonfinite_flag`.
//!   2. `qwen4_mtp_oq4e_prep_qk_bf16` (decoupled `rope_pos != kv_write_pos`):
//!      - Matches `turbonax_qsa.encodeOq4ePrepQk` 0-ULP bit-for-bit across `queries`, `k_cache`,
//!        `v_cache`, and `gate_sig`.
//!   3. Zero-copy dense MTP draft KV (`live_len + d_idx` dead suffix + `encodeOq4eDenseSdpaGate`)
//!      vs explicit `k_cat`/`v_cat` copy:
//!      - 0-ULP bit-identical SDPA+gate outputs on both Plan 1 (`< 1024` keys) and Plan 2 (`>= 1024` keys).
//!      - End-to-end synthetic real-layout oQ4e + MTP pack (`VOCAB=1024`): `lm_head_q2` active,
//!        live KV prefix `0..live_len-1` and `head_seq_offset` untouched across draft & abort,
//!        `draft_{k,v}[0]` bit-identical to `k_cache/v_cache[live_len]`, 100% lossless greedy parity
//!        vs `lm_head_q2 = null` and `no_drafts`, repeatable across 2 runs, `rt_jit == 0`.

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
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
            &ctx.pipelines,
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
            &ctx.pipelines,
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

    // 4. NaN guard: injecting NaN into x_bf16 MUST set nonfinite_flag = 1.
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
            &ctx.pipelines,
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
    }
}

test "qwen4 #144 GPU parity: encodeMtpOq4ePrepQk decoupled rope_pos vs encodeOq4ePrepQk + zero-copy dense SDPA Plan 1 & Plan 2" {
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
        // New: `encodeMtpOq4ePrepQk` with decoupled `rope_pos = live_len + 1` and `kv_write_pos = live_len`.
        _ = try qwen4_model.dispatch.encodeMtpOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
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
            .rope_pos = rope_pos,
            .kv_write_pos = live_len,
            .eps = 1e-6,
        });
        enc.memoryBarrierBuffers();

        // Build explicit `k_cat`/`v_cat` from live prefix `0..live_len` + ref row `rope_pos`.
        var live_k = k_cache_ref;
        live_k.shape[2] = @intCast(live_len);
        var live_v = v_cache_ref;
        live_v.shape[2] = @intCast(live_len);
        try qs.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &enc, live_k, live_v, k_cat, v_cat, 0);
        var ref_k1 = try k_cache_ref.advanceBytes(@as(usize, rope_pos) * 256 * 2);
        ref_k1.shape[2] = 1;
        var ref_v1 = try v_cache_ref.advanceBytes(@as(usize, rope_pos) * 256 * 2);
        ref_v1.shape[2] = 1;
        try qs.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &enc, ref_k1, ref_v1, k_cat, v_cat, live_len);
        enc.memoryBarrierBuffers();

        // Zero-copy dense SDPA directly on `k_cache_zc`/`v_cache_zc` vs explicit `k_cat`/`v_cat`.
        _ = try turbonax_qsa.encodeOq4eDenseSdpaGate(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q_mtp,
            .kv_k_cache = k_cache_zc,
            .kv_v_cache = v_cache_zc,
            .gate_sig = gate_mtp,
            .out = sdpa_out_zc,
            .n_keys = total_kv,
            .scale = sdpa_scale,
            .scratch = .{
                .maxs = sdpa_maxs,
                .sums = sdpa_sums,
                .p1_outs = if (total_kv < 1024) sdpa_p1 else null,
                .p2_partials = if (total_kv >= 1024) sdpa_p2 else null,
            },
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_qsa.encodeOq4eDenseSdpaGate(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q_ref,
            .kv_k_cache = k_cat,
            .kv_v_cache = v_cat,
            .gate_sig = gate_ref,
            .out = sdpa_out_cat,
            .n_keys = total_kv,
            .scale = sdpa_scale,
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
