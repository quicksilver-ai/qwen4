// SPDX-License-Identifier: Apache-2.0
//! Engine wiring stock-reference GPU tests for oQ4e GDN, full attention, and LM head decode
//! (1 to 16 rows, 0 differing bits vs Stock MLX 0.33.0, invented weights only).

const std = @import("std");
const qs = @import("quicksilver");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const qwen4 = @import("qwen4");
const fx = @import("oq4e_gdn_attn_lm_fixture.zig");
const flow = qwen4.routes.forward_dataflow;
const weights = qwen4.model_weights;

const ROW_COUNTS = fx.ROW_COUNTS;

fn affine(arena: *qs.Arena, a: fx.Affine) !weights.LinearTensor {
    const n: i32 = @intCast(a.n);
    const k: i32 = @intCast(a.k);
    const w = try arena.allocTensor(&.{ n, @divExact(k * @as(i32, @intCast(a.bits)), 32) }, .uint32);
    const s = try arena.allocTensor(&.{ n, @divExact(k, @as(i32, @intCast(a.group))) }, .bfloat16);
    const b = try arena.allocTensor(&.{ n, @divExact(k, @as(i32, @intCast(a.group))) }, .bfloat16);
    a.fill(w.hostSlice(u32).?, s.hostSlice(u16).?, b.hostSlice(u16).?);
    return .{ .affine = .{ .w_q = w, .scales = s, .biases = b, .bits = @intCast(a.bits), .group_size = @intCast(a.group) } };
}

fn firstRows(t: qs.Tensor, count: i32) qs.Tensor {
    var v = t;
    v.shape[0] = count;
    return v;
}

fn nax(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

fn sha256Of(comptime T: type, slice: []const T) [32]u8 {
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(slice), &out, .{});
    return out;
}

test "oq4e gdn/attn/lm reference: GDN decode block matches stock bits, 1 to 16 rows" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const g: weights.GdnTensorBlock = .{
        .in_proj_qkv = try affine(&arena, fx.gdn.in_qkv),
        .in_proj_z = try affine(&arena, fx.gdn.in_z),
        .in_proj_a = try affine(&arena, fx.gdn.in_a),
        .in_proj_b = try affine(&arena, fx.gdn.in_b),
        .out_proj = try affine(&arena, fx.gdn.out_proj),
        .conv1d_w = blk: {
            const t = try arena.allocTensor(&.{ fx.GDN_C, 4 }, .bfloat16);
            fx.gdn.convW(t.hostSlice(u16).?[0 .. fx.GDN_C * 4]);
            break :blk t;
        },
        .a_log = try arena.allocTensor(&.{fx.GDN_HV}, .float32),
        .a_log_bf16 = blk: {
            const t = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
            fx.gdn.aLog(t.hostSlice(u16).?[0..fx.GDN_HV]);
            break :blk t;
        },
        .dt_bias = blk: {
            const t = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
            fx.gdn.dtBias(t.hostSlice(u16).?[0..fx.GDN_HV]);
            break :blk t;
        },
        .norm_w = blk: {
            const t = try arena.allocTensor(&.{fx.GDN_DV}, .bfloat16);
            fx.gdn.normW(t.hostSlice(u16).?[0..fx.GDN_DV]);
            break :blk t;
        },
    };

    const x_full = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    fx.gdn.input(x_full.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    const conv_io = try arena.allocTensor(&.{ 1, 3, fx.GDN_C }, .bfloat16);
    const conv_next = try arena.allocTensor(&.{ 1, 3, fx.GDN_C }, .bfloat16);
    const state_io = try arena.allocTensor(&.{ 1, fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const qkv_buf = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_C }, .bfloat16);
    const z_buf = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const b_buf = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV }, .bfloat16);
    const a_buf = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV }, .bfloat16);
    const gated_buf = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const out_buf = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);

    var wrong: usize = 0;
    for (ROW_COUNTS, 0..) |m_u32, idx| {
        const m: i32 = @intCast(m_u32);
        fx.gdn.convState0(conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
        fx.gdn.state0(state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            firstRows(x_full, m),
            g,
            conv_io,
            state_io,
            .{
                .qkv = firstRows(qkv_buf, m),
                .z = firstRows(z_buf, m),
                .b = firstRows(b_buf, m),
                .a = firstRows(a_buf, m),
                .conv_next = conv_next,
                .gated = firstRows(gated_buf, m),
            },
            firstRows(out_buf, m),
            fx.EPS,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const n_out: usize = @as(usize, m_u32) * fx.H;
        const d_out = fx.differing(out_buf.hostSlice(u16).?[0..n_out], fx.gdn.output[0..n_out]);
        if (d_out > 0) std.debug.print("[oq4e-gdn] M={d} out diffs={d}/{d}\n", .{ m_u32, d_out, n_out });
        wrong += d_out;

        const c_sha = sha256Of(u16, conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
        const s_sha = sha256Of(f32, state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
        try std.testing.expectEqualSlices(u8, fx.gdn.convSha256(idx), &c_sha);
        try std.testing.expectEqualSlices(u8, fx.gdn.stateSha256(idx), &s_sha);
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "oq4e gdn/attn/lm reference: full attention dense decode (Plan 1 & Plan 2) matches stock bits, 1 to 16 rows" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const q_norm_bf16 = try arena.allocTensor(&.{fx.ATTN_HD}, .bfloat16);
    const k_norm_bf16 = try arena.allocTensor(&.{fx.ATTN_HD}, .bfloat16);
    const q_norm_f32 = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    const k_norm_f32 = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    fx.attn.qScaleF32(q_norm_f32.hostSlice(f32).?[0..fx.ATTN_HD]);
    fx.attn.kScaleF32(k_norm_f32.hostSlice(f32).?[0..fx.ATTN_HD]);

    const f: weights.FullAttnTensorBlock = .{
        .q_proj = try affine(&arena, fx.attn.q_proj),
        .k_proj = try affine(&arena, fx.attn.k_proj),
        .v_proj = try affine(&arena, fx.attn.v_proj),
        .o_proj = try affine(&arena, fx.attn.o_proj),
        .q_norm = q_norm_bf16,
        .k_norm = k_norm_bf16,
        .q_norm_f32 = q_norm_f32,
        .k_norm_f32 = k_norm_f32,
        .idx_qk = try affine(&arena, fx.attn.idx_qk),
        .idx_q_norm = try arena.allocTensor(&.{fx.IDX_HD}, .bfloat16),
        .idx_k_norm = try arena.allocTensor(&.{fx.IDX_HD}, .bfloat16),
    };

    const inv_freq = try arena.allocTensor(&.{fx.ATTN_ROT / 2}, .float32);
    fx.attn.invFreq(inv_freq.hostSlice(f32).?[0 .. fx.ATTN_ROT / 2]);
    const x_full = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    fx.attn.input(x_full.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    const past_k_src = try std.testing.allocator.alloc(u16, fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD);
    defer std.testing.allocator.free(past_k_src);
    const past_v_src = try std.testing.allocator.alloc(u16, fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD);
    defer std.testing.allocator.free(past_v_src);
    fx.attn.pastK(past_k_src[0 .. fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD]);
    fx.attn.pastV(past_v_src[0 .. fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD]);

    const kv_max_seq: i32 = fx.ATTN_PAST_P2 + fx.ROWS;
    const kv_k = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, kv_max_seq, fx.ATTN_HD }, .bfloat16);
    const kv_v = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, kv_max_seq, fx.ATTN_HD }, .bfloat16);
    const q_full = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * 2 * fx.ATTN_HD }, .bfloat16);
    const k_raw = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const v_raw = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const idx_qk_raw = try arena.allocTensor(&.{ fx.ROWS, (fx.IDX_NH + fx.IDX_KVH) * fx.IDX_HD }, .bfloat16);
    const gate_sig = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const sdpa_out = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const out_buf = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    const sdpa_maxs = try arena.allocTensor(&.{ fx.ROWS * fx.ATTN_HQ * 128 }, .float32);
    const sdpa_sums = try arena.allocTensor(&.{ fx.ROWS * fx.ATTN_HQ * 128 }, .float32);
    const sdpa_p1 = try arena.allocTensor(&.{ fx.ROWS * fx.ATTN_HQ * 32 * fx.ATTN_HD }, .float32);
    const sdpa_p2 = try arena.allocTensor(&.{ fx.ROWS * fx.ATTN_HQ * 128 * fx.ATTN_HD }, .bfloat16);
    const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(fx.ATTN_HD)));

    var wrong: usize = 0;
    for ([_]struct { past: u32, want_out: []const u16, rows: []const usize }{
        .{ .past = fx.ATTN_PAST_SHORT, .want_out = fx.attn.short_p1.output, .rows = &ROW_COUNTS },
        .{ .past = fx.ATTN_PAST_P1, .want_out = fx.attn.plan1.output, .rows = &ROW_COUNTS },
        .{ .past = fx.ATTN_PAST_STRADDLE, .want_out = fx.attn.straddle.output, .rows = &.{fx.ATTN_STRADDLE_ROWS} },
        .{ .past = fx.ATTN_PAST_P2, .want_out = fx.attn.plan2.output, .rows = &ROW_COUNTS },
    }) |plan_case| {
        for (plan_case.rows) |m_usize| {
            const m_u32: u32 = @intCast(m_usize);
            const m: i32 = @intCast(m_u32);
            const kv_k_h = kv_k.hostSlice(u16).?;
            const kv_v_h = kv_v.hostSlice(u16).?;
            @memset(kv_k_h, 0);
            @memset(kv_v_h, 0);
            for (0..fx.ATTN_HKV) |kh| {
                const dst_off = kh * @as(usize, @intCast(kv_max_seq)) * fx.ATTN_HD;
                const src_off = kh * fx.ATTN_PAST_P2 * fx.ATTN_HD;
                const copy_n = @as(usize, plan_case.past) * fx.ATTN_HD;
                @memcpy(kv_k_h[dst_off .. dst_off + copy_n], past_k_src[src_off .. src_off + copy_n]);
                @memcpy(kv_v_h[dst_off .. dst_off + copy_n], past_v_src[src_off .. src_off + copy_n]);
            }
            const q_rot = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, m, fx.ATTN_HD }, .bfloat16);
            const sc: flow.Oq4eFullAttnDecodeScratch = .{
                .q_full = firstRows(q_full, m),
                .k_raw = firstRows(k_raw, m),
                .v_raw = firstRows(v_raw, m),
                .idx_qk_raw = firstRows(idx_qk_raw, m),
                .q_rot = q_rot,
                .gate_sig = firstRows(gate_sig, m),
                .sdpa_out = firstRows(sdpa_out, m),
                .sdpa_maxs = sdpa_maxs,
                .sdpa_sums = sdpa_sums,
                .sdpa_p1_outs = sdpa_p1,
                .sdpa_p2_partials = sdpa_p2,
            };

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try flow.encodeOq4eFullAttnPrep(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                firstRows(x_full, m),
                f,
                inv_freq,
                kv_k,
                kv_v,
                plan_case.past,
                fx.EPS,
                .{
                    .q_full = sc.q_full,
                    .k_raw = sc.k_raw,
                    .v_raw = sc.v_raw,
                    .idx_qk_raw = sc.idx_qk_raw,
                    .q_rot = sc.q_rot,
                    .gate_sig = sc.gate_sig,
                },
            );
            enc.memoryBarrierBuffers();
            try flow.encodeOq4eFullAttnDenseSdpaAndOProj(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                f,
                kv_k,
                kv_v,
                plan_case.past + m_u32,
                sdpa_scale,
                sc,
                firstRows(out_buf, m),
            );
            enc.end();
            _ = try cb.commitAndWait();

            const n_out: usize = @as(usize, m_u32) * fx.H;
            const d_out = fx.differing(out_buf.hostSlice(u16).?[0..n_out], plan_case.want_out[0..n_out]);
            if (d_out > 0) std.debug.print("[oq4e-attn] past={d} M={d} out diffs={d}/{d}\n", .{ plan_case.past, m_u32, d_out, n_out });
            wrong += d_out;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "oq4e gdn/attn/lm reference: Q6-G64 LM head direct F32 matches stock bits, 1 to 16 rows" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const lm_head = try affine(&arena, fx.lm_head.proj);
    const x_full = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    fx.lm_head.input(x_full.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    const logits_f32 = try arena.allocTensor(&.{ fx.ROWS, fx.LM_VOCAB }, .float32);

    var wrong: usize = 0;
    for (ROW_COUNTS) |m_u32| {
        const m: i32 = @intCast(m_u32);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try flow.encodeOq4eLmHeadDecode(ctx.dev, &ctx.pipelines, &enc, firstRows(x_full, m), lm_head, firstRows(logits_f32, m));
        enc.end();
        _ = try cb.commitAndWait();

        const n_out: usize = @as(usize, m_u32) * fx.LM_VOCAB;
        const got = logits_f32.hostSlice(f32).?[0..n_out];
        var diffs: usize = 0;
        for (got, fx.lm_head.logits[0..n_out]) |gv, want_bf16| {
            const want_bits: u32 = @as(u32, want_bf16) << 16;
            if (@as(u32, @bitCast(gv)) != want_bits) diffs += 1;
        }
        if (diffs > 0) std.debug.print("[oq4e-lm] M={d} f32 diffs={d}/{d}\n", .{ m_u32, diffs, n_out });
        wrong += diffs;
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "oq4e gdn decode: 1x fc_dispatch.encodeQ8G64 (N=12352) vs 4x stock encodeAffineMatmul + ping-pong M=1/M=4 0-ULP + a/b swap mutant" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const in_qkv = try affine(&arena, fx.gdn.in_qkv);
    const in_z = try affine(&arena, fx.gdn.in_z);
    const in_a = try affine(&arena, fx.gdn.in_a);
    const in_b = try affine(&arena, fx.gdn.in_b);

    // Build contiguous [12352, 2048] Q8-G64 join in exact [qkv(8192), z(4096), a(32), b(32)] order.
    const k_packed: usize = @intCast(in_qkv.affine.w_q.shape[1]);
    const k_groups: usize = @intCast(in_qkv.affine.scales.shape[1]);
    const n_tot: i32 = @intCast(flow.OQ4E_GDN_JOINED_QKVZAB_N);
    const jw_q = try arena.allocTensor(&.{ n_tot, @intCast(k_packed) }, .uint32);
    const jw_s = try arena.allocTensor(&.{ n_tot, @intCast(k_groups) }, .bfloat16);
    const jw_b = try arena.allocTensor(&.{ n_tot, @intCast(k_groups) }, .bfloat16);
    const copyPart = struct {
        fn run(dst_w: qs.Tensor, dst_s: qs.Tensor, dst_b: qs.Tensor, src: weights.LinearTensor, row0: usize, kp: usize, kg: usize) void {
            const nr: usize = @intCast(src.affine.w_q.shape[0]);
            @memcpy(dst_w.hostSlice(u32).?[row0 * kp .. (row0 + nr) * kp], src.affine.w_q.hostSlice(u32).?[0 .. nr * kp]);
            @memcpy(dst_s.hostSlice(u16).?[row0 * kg .. (row0 + nr) * kg], src.affine.scales.hostSlice(u16).?[0 .. nr * kg]);
            @memcpy(dst_b.hostSlice(u16).?[row0 * kg .. (row0 + nr) * kg], src.affine.biases.hostSlice(u16).?[0 .. nr * kg]);
        }
    }.run;
    copyPart(jw_q, jw_s, jw_b, in_qkv, 0, k_packed, k_groups);
    copyPart(jw_q, jw_s, jw_b, in_z, 8192, k_packed, k_groups);
    copyPart(jw_q, jw_s, jw_b, in_a, 12288, k_packed, k_groups);
    copyPart(jw_q, jw_s, jw_b, in_b, 12320, k_packed, k_groups);

    const g: weights.GdnTensorBlock = .{
        .in_proj_qkv = in_qkv,
        .in_proj_z = in_z,
        .in_proj_a = in_a,
        .in_proj_b = in_b,
        .in_proj_qkvzab = .{ .affine = .{ .w_q = jw_q, .scales = jw_s, .biases = jw_b, .bits = 8, .group_size = 64 } },
        .out_proj = try affine(&arena, fx.gdn.out_proj),
        .conv1d_w = blk: {
            const t = try arena.allocTensor(&.{ fx.GDN_C, 4 }, .bfloat16);
            fx.gdn.convW(t.hostSlice(u16).?[0 .. fx.GDN_C * 4]);
            break :blk t;
        },
        .a_log = try arena.allocTensor(&.{fx.GDN_HV}, .float32),
        .a_log_bf16 = blk: {
            const t = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
            fx.gdn.aLog(t.hostSlice(u16).?[0..fx.GDN_HV]);
            break :blk t;
        },
        .dt_bias = blk: {
            const t = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
            fx.gdn.dtBias(t.hostSlice(u16).?[0..fx.GDN_HV]);
            break :blk t;
        },
        .norm_w = blk: {
            const t = try arena.allocTensor(&.{fx.GDN_DV}, .bfloat16);
            fx.gdn.normW(t.hostSlice(u16).?[0..fx.GDN_DV]);
            break :blk t;
        },
    };
    try std.testing.expect(flow.canUseOq4eJoinedGdnQkvzab(g));

    // Prewarm the exact M=1 FC PSOs used on the served path (`in_proj_qkvzab` + `out_proj`).
    _ = try turbonax_nax_bf16.prewarmQ8G64Fc(ctx.dev, &ctx.pipelines, 1, flow.OQ4E_GDN_JOINED_QKVZAB_N, fx.H);
    _ = try turbonax_nax_bf16.prewarmQ8G64Fc(ctx.dev, &ctx.pipelines, 1, fx.H, fx.GDN_HV * fx.GDN_DV);
    _ = try turbonax_nax_bf16.prewarmQ8G64Fc(ctx.dev, &ctx.pipelines, 4, fx.H, fx.GDN_HV * fx.GDN_DV);

    const x_full = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    fx.gdn.input(x_full.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    const x1 = firstRows(x_full, 1);

    // 1. Direct projection 0-ULP comparison: 1x `fc_dispatch.encodeQ8G64` (`require_fc=true`, N=12352)
    //    directly against trunk's exact 4 separate stock `encodeAffineMatmul` launches (`qkv`, `z`, `b`, `a`).
    const qkv_stock = try arena.allocTensor(&.{ 1, fx.GDN_C }, .bfloat16);
    const z_stock = try arena.allocTensor(&.{ 1, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const b_stock = try arena.allocTensor(&.{ 1, fx.GDN_HV }, .bfloat16);
    const a_stock = try arena.allocTensor(&.{ 1, fx.GDN_HV }, .bfloat16);
    const qkvzab_buf = try arena.allocTensor(&.{ 1, n_tot }, .bfloat16);
    const late0 = qwen4.fc_dispatch.lateFcSpecializations();
    {
        var cb_p = try ctx.beginCommandBuffer(true);
        var enc_p = try cb_p.beginCompute();
        const fmt: turbonax_nax_bf16.AffineFormat = .{ .bits = 8, .group_size = 64 };
        _ = try turbonax_nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc_p, fmt, x1, in_qkv.affine.w_q, in_qkv.affine.scales, in_qkv.affine.biases, qkv_stock, null);
        _ = try turbonax_nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc_p, fmt, x1, in_z.affine.w_q, in_z.affine.scales, in_z.affine.biases, z_stock, null);
        _ = try turbonax_nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc_p, fmt, x1, in_b.affine.w_q, in_b.affine.scales, in_b.affine.biases, b_stock, null);
        _ = try turbonax_nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc_p, fmt, x1, in_a.affine.w_q, in_a.affine.scales, in_a.affine.biases, a_stock, null);
        _ = try qwen4.fc_dispatch.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc_p, .{
            .x_in = x1,
            .w_q = jw_q,
            .scales = jw_s,
            .biases = jw_b,
            .y_out = qkvzab_buf,
        }, true);
        enc_p.end();
        _ = try cb_p.commitAndWait();
    }
    try std.testing.expectEqual(late0, qwen4.fc_dispatch.lateFcSpecializations());
    const j_all = qkvzab_buf.hostSlice(u16).?[0..@intCast(n_tot)];
    try std.testing.expectEqual(@as(usize, 0), fx.differing(j_all[0..8192], qkv_stock.hostSlice(u16).?[0..8192]));
    try std.testing.expectEqual(@as(usize, 0), fx.differing(j_all[8192..12288], z_stock.hostSlice(u16).?[0..4096]));
    try std.testing.expectEqual(@as(usize, 0), fx.differing(j_all[12288..12320], a_stock.hostSlice(u16).?[0..32]));
    try std.testing.expectEqual(@as(usize, 0), fx.differing(j_all[12320..12352], b_stock.hostSlice(u16).?[0..32]));

    // 2. Full `encodeOq4eGdnDecodeBlock` at M=1: joined + ping-pong (`require_fc=true`) vs unjoined
    //    trunk 4x stock `encodeAffineMatmul` fallback (`in_proj_qkvzab = null`) vs Stock MLX 0.33.0 oracle.
    const conv_io = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const conv_alt = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const conv_unjoined = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const conv_next_buf = try arena.allocTensor(&.{ 1, 3, fx.GDN_C }, .bfloat16);
    const state_io = try arena.allocTensor(&.{ 1, fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const state_alt = try arena.allocTensor(&.{ 1, fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const state_unjoined = try arena.allocTensor(&.{ 1, fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const qkv_buf = try arena.allocTensor(&.{ 4, fx.GDN_C }, .bfloat16);
    const z_buf = try arena.allocTensor(&.{ 4, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const b_buf = try arena.allocTensor(&.{ 4, fx.GDN_HV }, .bfloat16);
    const a_buf = try arena.allocTensor(&.{ 4, fx.GDN_HV }, .bfloat16);
    const gated_buf = try arena.allocTensor(&.{ 4, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const out_joined = try arena.allocTensor(&.{ 1, fx.H }, .bfloat16);
    const out_unjoined = try arena.allocTensor(&.{ 1, fx.H }, .bfloat16);

    fx.gdn.convState0(conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
    fx.gdn.state0(state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
    @memcpy(conv_unjoined.hostSlice(u16).?[0 .. 3 * fx.GDN_C], conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
    @memcpy(state_unjoined.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK], state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
    const orig_conv_sha = sha256Of(u16, conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
    const orig_state_sha = sha256Of(f32, state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
    @memset(conv_alt.hostSlice(u16).?, 0x7fc0);
    @memset(state_alt.hostSlice(f32).?, std.math.nan(f32));

    var g_unjoined = g;
    g_unjoined.in_proj_qkvzab = null;
    try std.testing.expect(!flow.canUseOq4eJoinedGdnQkvzab(g_unjoined));

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x1,
            g,
            conv_io,
            state_io,
            .{
                .qkv = firstRows(qkv_buf, 1),
                .z = firstRows(z_buf, 1),
                .b = firstRows(b_buf, 1),
                .a = firstRows(a_buf, 1),
                .conv_next = conv_next_buf,
                .gated = firstRows(gated_buf, 1),
                .require_fc = true,
                .qkvzab = qkvzab_buf,
                .conv_out_alt = conv_alt,
                .state_out_alt = state_alt,
            },
            out_joined,
            fx.EPS,
        );
        enc.memoryBarrierBuffers();
        try flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x1,
            g_unjoined,
            conv_unjoined,
            state_unjoined,
            .{
                .qkv = firstRows(qkv_buf, 1),
                .z = firstRows(z_buf, 1),
                .b = firstRows(b_buf, 1),
                .a = firstRows(a_buf, 1),
                .conv_next = conv_next_buf,
                .gated = firstRows(gated_buf, 1),
                .require_fc = true,
            },
            out_unjoined,
            fx.EPS,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(late0, qwen4.fc_dispatch.lateFcSpecializations());

    // 0-ULP match: joined+ping-pong vs unjoined 4x stock fallback AND vs Stock MLX 0.33.0 oracle.
    try std.testing.expectEqual(@as(usize, 0), fx.differing(out_joined.hostSlice(u16).?[0..fx.H], out_unjoined.hostSlice(u16).?[0..fx.H]));
    try std.testing.expectEqual(@as(usize, 0), fx.differing(out_joined.hostSlice(u16).?[0..fx.H], fx.gdn.output[0..fx.H]));
    const c_alt_sha = sha256Of(u16, conv_alt.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
    const s_alt_sha = sha256Of(f32, state_alt.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
    try std.testing.expectEqualSlices(u8, &c_alt_sha, &sha256Of(u16, conv_unjoined.hostSlice(u16).?[0 .. 3 * fx.GDN_C]));
    try std.testing.expectEqualSlices(u8, &s_alt_sha, &sha256Of(f32, state_unjoined.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]));
    try std.testing.expectEqualSlices(u8, fx.gdn.convSha256(0), &c_alt_sha);
    try std.testing.expectEqualSlices(u8, fx.gdn.stateSha256(0), &s_alt_sha);

    // Live `conv_io` / `state_io` were NEVER mutated (ping-pong skips copyStrided & writes only alt!).
    try std.testing.expectEqualSlices(u8, &orig_conv_sha, &sha256Of(u16, conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]));
    try std.testing.expectEqualSlices(u8, &orig_state_sha, &sha256Of(f32, state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]));

    // 3. Ping-pong at M=4 (batch/verify width): alt write vs in-place copyStrided -> 0-ULP vs Stock MLX 0.33.0 (M=4 = idx 3).
    {
        const out_m4_alt = try arena.allocTensor(&.{ 4, fx.H }, .bfloat16);
        @memset(conv_alt.hostSlice(u16).?, 0x7fc0);
        @memset(state_alt.hostSlice(f32).?, std.math.nan(f32));
        var cb4 = try ctx.beginCommandBuffer(true);
        var enc4 = try cb4.beginCompute();
        try flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            &ctx.pipelines,
            &enc4,
            firstRows(x_full, 4),
            g,
            conv_io,
            state_io,
            .{
                .qkv = qkv_buf,
                .z = z_buf,
                .b = b_buf,
                .a = a_buf,
                .conv_next = conv_next_buf,
                .gated = gated_buf,
                .require_fc = true,
                .conv_out_alt = conv_alt,
                .state_out_alt = state_alt,
            },
            out_m4_alt,
            fx.EPS,
        );
        enc4.end();
        _ = try cb4.commitAndWait();
        try std.testing.expectEqual(@as(usize, 0), fx.differing(out_m4_alt.hostSlice(u16).?[0 .. 4 * fx.H], fx.gdn.output[0 .. 4 * fx.H]));
        try std.testing.expectEqualSlices(u8, fx.gdn.convSha256(3), &sha256Of(u16, conv_alt.hostSlice(u16).?[0 .. 3 * fx.GDN_C]));
        try std.testing.expectEqualSlices(u8, fx.gdn.stateSha256(3), &sha256Of(f32, state_alt.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]));
        try std.testing.expectEqualSlices(u8, &orig_conv_sha, &sha256Of(u16, conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]));
        try std.testing.expectEqualSlices(u8, &orig_state_sha, &sha256Of(f32, state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]));
    }

    // 4. Mutant check: swap `a` and `b` rows in `in_proj_qkvzab` -> MUST produce differing output!
    copyPart(jw_q, jw_s, jw_b, in_b, 12288, k_packed, k_groups);
    copyPart(jw_q, jw_s, jw_b, in_a, 12320, k_packed, k_groups);
    var cb_m = try ctx.beginCommandBuffer(true);
    var enc_m = try cb_m.beginCompute();
    try flow.encodeOq4eGdnDecodeBlock(
        ctx.dev,
        &ctx.pipelines,
        &enc_m,
        x1,
        g,
        conv_io,
        state_io,
        .{
            .qkv = firstRows(qkv_buf, 1),
            .z = firstRows(z_buf, 1),
            .b = firstRows(b_buf, 1),
            .a = firstRows(a_buf, 1),
            .conv_next = conv_next_buf,
            .gated = firstRows(gated_buf, 1),
            .require_fc = true,
            .qkvzab = qkvzab_buf,
            .conv_out_alt = conv_alt,
            .state_out_alt = state_alt,
        },
        out_joined,
        fx.EPS,
    );
    enc_m.end();
    _ = try cb_m.commitAndWait();
    try std.testing.expect(fx.differing(out_joined.hostSlice(u16).?[0..fx.H], fx.gdn.output[0..fx.H]) > 0);
}
