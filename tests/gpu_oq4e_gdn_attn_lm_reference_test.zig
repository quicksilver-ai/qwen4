// SPDX-License-Identifier: Apache-2.0
//! Engine wiring stock-reference GPU tests for oQ4e GDN, full attention, and LM head decode
//! (1 to 16 rows, 0 differing bits vs Stock MLX 0.33.0, invented weights only).

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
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

test "oq4e gdn/attn/lm reference: GDN decode block F32 gate matches the recorded bits, plain == drafts, 1 to 16 rows" {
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
    const x_one = try arena.allocTensor(&.{ 1, fx.H }, .bfloat16);
    const conv_io = try arena.allocTensor(&.{ 1, 3, fx.GDN_C }, .bfloat16);
    const conv_next = try arena.allocTensor(&.{ 1, 3, fx.GDN_C }, .bfloat16);
    const state_io = try arena.allocTensor(&.{ 1, fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const qkv_buf = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_C }, .bfloat16);
    const z_buf = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const b_buf = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV }, .bfloat16);
    const a_buf = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV }, .bfloat16);
    const gated_buf = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const out_buf = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);

    // 1. Sequential M=1 plain decode across all 16 tokens (32-SG float4 s1_f32 + F32 gate g).
    const seq_out = try std.testing.allocator.alloc(u16, fx.ROWS * fx.H);
    defer std.testing.allocator.free(seq_out);
    var seq_conv_shas: [ROW_COUNTS.len][32]u8 = undefined;
    var seq_state_shas: [ROW_COUNTS.len][32]u8 = undefined;

    fx.gdn.convState0(conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
    fx.gdn.state0(state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
    for (0..fx.ROWS) |t| {
        @memcpy(x_one.hostSlice(u16).?[0..fx.H], x_full.hostSlice(u16).?[t * fx.H ..][0..fx.H]);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            x_one,
            g,
            conv_io,
            state_io,
            .{
                .qkv = firstRows(qkv_buf, 1),
                .z = firstRows(z_buf, 1),
                .b = firstRows(b_buf, 1),
                .a = firstRows(a_buf, 1),
                .conv_next = conv_next,
                .gated = firstRows(gated_buf, 1),
            },
            firstRows(out_buf, 1),
            fx.EPS,
        );
        enc.end();
        _ = try cb.commitAndWait();

        @memcpy(seq_out[t * fx.H ..][0..fx.H], out_buf.hostSlice(u16).?[0..fx.H]);
        for (ROW_COUNTS, 0..) |m_u32, idx| {
            if (t + 1 == m_u32) {
                seq_conv_shas[idx] = sha256Of(u16, conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
                seq_state_shas[idx] = sha256Of(f32, state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
                try std.testing.expectEqualSlices(u8, fx.gdn.convSha256(idx), &seq_conv_shas[idx]);
                try std.testing.expectEqualSlices(u8, fx.gdn.stateSha256(idx), &seq_state_shas[idx]);
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), fx.differing(seq_out, fx.gdn.output));

    // 2. Multi-row verify (M=1,2,3,4,8,15,16) MUST match sequential M=1 plain decode 0-ULP
    //    on output, trailing conv state, AND recurrent F32 state (`plain == drafts`).
    var wrong: usize = 0;
    for (ROW_COUNTS, 0..) |m_u32, idx| {
        const m: i32 = @intCast(m_u32);
        fx.gdn.convState0(conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
        fx.gdn.state0(state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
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
        const d_out = fx.differing(out_buf.hostSlice(u16).?[0..n_out], seq_out[0..n_out]);
        if (d_out > 0) std.debug.print("[oq4e-gdn] M={d} vs M=1 sequential diffs={d}/{d}\n", .{ m_u32, d_out, n_out });
        wrong += d_out;

        const c_sha = sha256Of(u16, conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
        const s_sha = sha256Of(f32, state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
        try std.testing.expectEqualSlices(u8, &seq_conv_shas[idx], &c_sha);
        try std.testing.expectEqualSlices(u8, &seq_state_shas[idx], &s_sha);
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "oq4e gdn + router: unified F32 gate across M=1..16 / M=17..63 / M>=64, apd=100 overflow, R1Rps1 & 32-SG dispatch" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // 1. Verify Batch 15 R1Rps1 256-TG router dispatch at M=1, N=256, K=2048 on 8B-aligned views
    //    and 0-ULP row invariance vs M=4.
    {
        const rx = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
        const rw = try arena.allocTensor(&.{ 256, 2048 }, .bfloat16);
        const ry1 = try arena.allocTensor(&.{ 1, 256 }, .bfloat16);
        const ry4 = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
        try std.testing.expectEqual(@as(usize, 0), rx.byteOffset() % 8);
        try std.testing.expectEqual(@as(usize, 0), rw.byteOffset() % 8);
        var prng = std.Random.DefaultPrng.init(0x212_0001);
        const rnd = prng.random();
        for (rx.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((rnd.float(f32) - 0.5) * 2.0);
        for (rw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((rnd.float(f32) - 0.5) * 0.25);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res1 = try turbonax_nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(rx, 1),
            .w_nk = rw,
            .y_out = ry1,
        });
        _ = try turbonax_nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = rx,
            .w_nk = rw,
            .y_out = ry4,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual([3]u32{ 256, 1, 1 }, res1.grid);
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, res1.tg);
        try std.testing.expectEqualSlices(u16, ry1.hostSlice(u16).?[0..256], ry4.hostSlice(u16).?[0..256]);
    }

    // 2. Verify M=1..16 (encodeOq4eDecodeStep, TG=(32,32,1) at M=1 & TG=(32,16,1) at M=4)
    //    == M=17..63 (encodeGdnDecayBeta .gate_f32=true)
    //    == M>=64 (encodeWyPrepV6 .gate_f32=true)
    //    on identical inputs, including apd = 100.0 overflow safety (`exp(100) == +Inf`).
    {
        try arena.reset();
        const m_wy: i32 = 64;
        const m_mid: i32 = 32;
        const hv: u32 = 32;
        const qkv_wy = try arena.allocTensor(&.{ 1, m_wy, 12288 }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
        const ab_wy = try arena.allocTensor(&.{ 1, m_wy, 64 }, .bfloat16);
        const a_log_f32 = try arena.allocTensor(&.{@intCast(hv)}, .float32);
        const a_log_bf16 = try arena.allocTensor(&.{@intCast(hv)}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{@intCast(hv)}, .bfloat16);
        const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const wy_w = try arena.allocTensor(&.{ 1, 32, 1, 64, 128 }, .bfloat16);
        const wy_u = try arena.allocTensor(&.{ 1, 32, 1, 64, 128 }, .bfloat16);
        const wy_a = try arena.allocTensor(&.{ 1, 32, 1, 64, 64 }, .bfloat16);
        const wy_gcum = try arena.allocTensor(&.{ 1, 32, 1, 64 }, .float32);
        const wy_q = try arena.allocTensor(&.{ 1, m_wy, 16, 128 }, .bfloat16);
        const wy_k = try arena.allocTensor(&.{ 1, m_wy, 16, 128 }, .bfloat16);
        const wy_co = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);

        const g_mid = try arena.allocTensor(&.{ m_mid, @intCast(hv) }, .float32);
        const beta_mid = try arena.allocTensor(&.{ m_mid, @intCast(hv) }, .float32);

        const d_qkv = try arena.allocTensor(&.{ 4, 8192 }, .bfloat16);
        const d_z = try arena.allocTensor(&.{ 4, 4096 }, .bfloat16);
        const d_b = try arena.allocTensor(&.{ 4, 32 }, .bfloat16);
        const d_a = try arena.allocTensor(&.{ 4, 32 }, .bfloat16);
        const d_cs = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        const d_co = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        const d_st_in = try arena.allocTensor(&.{ 32, 128, 128 }, .float32);
        const d_st_out1 = try arena.allocTensor(&.{ 32, 128, 128 }, .float32);
        const d_st_out4 = try arena.allocTensor(&.{ 32, 128, 128 }, .float32);
        const d_nw = try arena.allocTensor(&.{128}, .bfloat16);
        const d_out = try arena.allocTensor(&.{ 4, 4096 }, .bfloat16);

        try std.testing.expectEqual(@as(usize, 0), d_st_in.byteOffset() % 16);
        try std.testing.expectEqual(@as(usize, 0), d_st_out1.byteOffset() % 16);
        try std.testing.expectEqual(@as(usize, 0), d_st_out4.byteOffset() % 16);

        @memset(qkv_wy.hostSlice(u16).?, 0);
        @memset(conv_w.hostSlice(u16).?, 0);
        @memset(d_qkv.hostSlice(u16).?, 0);
        @memset(d_z.hostSlice(u16).?, qs.f32ToBf16(1.0));
        @memset(d_cs.hostSlice(u16).?, 0);
        @memset(d_nw.hostSlice(u16).?, qs.f32ToBf16(1.0));
        @memset(d_st_in.hostSlice(f32).?, 1.0);
        q_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / 128.0);
        k_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / @sqrt(128.0));

        var prng = std.Random.DefaultPrng.init(0x212_F320);
        const rnd = prng.random();
        for (0..hv) |h| {
            // BF16-exact a_log so f32 and bf16 paths have identical a_log inputs; even heads use 0.0 for overflow check.
            const al_b: u16 = if (h == 0) qs.f32ToBf16(0.0) else qs.f32ToBf16(-3.0 + 0.09 * @as(f32, @floatFromInt(h)));
            a_log_bf16.hostSlice(u16).?[h] = al_b;
            a_log_f32.hostSlice(f32).?[h] = qs.bf16ToF32(al_b);
            dt_bias.hostSlice(u16).?[h] = if (h == 0) qs.f32ToBf16(40.0) else qs.f32ToBf16((rnd.float(f32) - 0.5) * 4.0);
        }
        for (0..@intCast(m_wy)) |row| {
            for (0..hv) |h| {
                // Row 3 / head 0..31 includes extreme apd = 100.0 (a=60, dt=40 on h=0; a=100 on others).
                const a_b: u16 = if (row == 3) (if (h == 0) qs.f32ToBf16(60.0) else qs.f32ToBf16(100.0)) else qs.f32ToBf16((rnd.float(f32) - 0.5) * 10.0);
                const b_b: u16 = qs.f32ToBf16((rnd.float(f32) - 0.5) * 6.0);
                ab_wy.hostSlice(u16).?[row * 64 + h] = a_b;
                ab_wy.hostSlice(u16).?[row * 64 + 32 + h] = b_b;
                if (row < 4) {
                    d_a.hostSlice(u16).?[row * 32 + h] = a_b;
                    d_b.hostSlice(u16).?[row * 32 + h] = b_b;
                }
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // M >= 64: WY-Prep with gate_f32 = true
        _ = try turbonax_gdn.encodeWyPrepV6(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv_wy,
            .conv_state = null,
            .conv_w = conv_w,
            .a_in = ab_wy,
            .b_in = ab_wy,
            .a_log = a_log_f32,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .w = wy_w,
            .u = wy_u,
            .a = wy_a,
            .g_cum = wy_gcum,
            .q_out = wy_q,
            .k_out = wy_k,
            .conv_out = wy_co,
            .gate_f32 = true,
        });
        // M = 17..63: GdnDecayBetaCore with gate_f32 = true
        _ = try qwen4_model.dispatch.encodeGdnDecayBeta(ctx.dev, &ctx.pipelines, &enc, .{
            .a_in = ab_wy,
            .b_in = ab_wy,
            .a_log = a_log_f32,
            .dt_bias = dt_bias,
            .g_out = g_mid,
            .beta_out = beta_mid,
            .m_rows = @intCast(m_mid),
            .hv = hv,
            .a_stride = 64,
            .b_stride = 64,
            .b_off = 32,
            .gate_f32 = true,
        });
        // M = 1 (32-SG float4 s1_f32) and M = 4 (16-SG s4_f32) DecodeStep
        const dec1_res = try turbonax_gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = firstRows(d_qkv, 1),
            .z_in = firstRows(d_z, 1),
            .b_in = firstRows(d_b, 1),
            .a_in = firstRows(d_a, 1),
            .conv_state = d_cs,
            .conv_w = conv_w,
            .a_log = a_log_bf16,
            .dt_bias = dt_bias,
            .state_in = d_st_in,
            .norm_w = d_nw,
            .conv_out = d_co,
            .state_out = d_st_out1,
            .out = firstRows(d_out, 1),
            .eps = fx.EPS,
        });
        const dec4_res = try turbonax_gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = d_qkv,
            .z_in = d_z,
            .b_in = d_b,
            .a_in = d_a,
            .conv_state = d_cs,
            .conv_w = conv_w,
            .a_log = a_log_bf16,
            .dt_bias = dt_bias,
            .state_in = d_st_in,
            .norm_w = d_nw,
            .conv_out = d_co,
            .state_out = d_st_out4,
            .out = d_out,
            .eps = fx.EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Pin exact Batch 15 TG geometry: M=1 -> (32, 32, 1), M=4 -> (32, 16, 1).
        try std.testing.expectEqual([3]u32{ 32, 32, 1 }, dec1_res.tg);
        try std.testing.expectEqual([3]u32{ 32, 16, 1 }, dec4_res.tg);

        // Compare M=17..63 (g_mid) against M>=64 (wy_gcum) across all 32 rows x 32 heads (including row 3 apd=100).
        const gm = g_mid.hostSlice(f32).?;
        const gc = wy_gcum.hostSlice(f32).?;
        for (0..hv) |h| {
            // Row 0 is 0-ULP bit-identical between GdnDecayBetaCore(gate_f32=true) and GdnWyPrepV6Core(GateF32=true)!
            try std.testing.expectEqual(@as(u32, @bitCast(gm[0 * hv + h])), @as(u32, @bitCast(gc[h * 64 + 0])));
            var prev_cum: f32 = 0.0;
            for (0..@intCast(m_mid)) |row| {
                const v_mid = gm[row * hv + h];
                const v_wy_cum = gc[h * 64 + row];
                const v_wy_step = v_wy_cum - prev_cum;
                prev_cum = v_wy_cum;
                try std.testing.expect(std.math.isFinite(v_mid));
                try std.testing.expect(std.math.isFinite(v_wy_cum));
                // `v_wy_cum` is an F32 cumulative prefix sum across rows (magnitude ~100 after row 3
                // apd=100), so adjacent-row differences `v_wy_cum - prev_cum` incur ~1e-5 F32
                // cancellation vs direct step `v_mid` (row 0 above is already checked 0-ULP bit-exact).
                try std.testing.expect(@abs(v_mid - v_wy_step) <= 1e-4);
            }
            // Row 3, head 0: apd = 60 + 40 = 100.0, a_log = 0.0 -> g = -100.0 exact!
            if (h == 0) {
                try std.testing.expectEqual(@as(f32, -100.0), gm[3 * hv + 0]);
                // M=4 DecodeStep passed through row 3 (apd=100, a_log=0 -> decay=0.0): state_out == 0.0 finite!
                try std.testing.expectEqual(@as(f32, 0.0), d_st_out4.hostSlice(f32).?[0]);
            }
            // Compare M=1 pure-decay state_out[h, 0, 0] against exp(g_mid[0, h]):
            const dec1_g = d_st_out1.hostSlice(f32).?[h * 128 * 128];
            const mid_g = @exp(gm[0 * hv + h]);
            try std.testing.expect(std.math.isFinite(dec1_g));
            try std.testing.expect(@abs(dec1_g - mid_g) <= 1e-6);
            // Compare M=4 cumulative decay against exp(wy_gcum[h, 3]):
            const dec4_g = d_st_out4.hostSlice(f32).?[h * 128 * 128];
            const wy4_g = @exp(gc[h * 64 + 3]);
            try std.testing.expect(std.math.isFinite(dec4_g));
            try std.testing.expect(@abs(dec4_g - wy4_g) <= 1e-5);
        }
    }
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
            _ = try flow.encodeOq4eFullAttnPrep(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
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
                qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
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

test "oq4e prompt attention gate: reading in place gives the bits of the contiguous gate kernel, every BF16 gate value" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;
    const sigtab_gates = turbonax_nax_bf16.sigtab_gates;

    const HQ = 16;
    const D = 256;
    const MAX_M = 2048;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();
    const sigtab = try arena.allocTensor(&.{65536}, .bfloat16);
    sigtab_gates.buildSigtabHostBf16(sigtab.hostSlice(u16).?[0..65536]);
    const attn_buf = try arena.allocTensor(&.{ 1, HQ, MAX_M, D }, .bfloat16);
    const q_full_buf = try arena.allocTensor(&.{ MAX_M, HQ * 2 * D }, .bfloat16);
    const x_buf = try arena.allocTensor(&.{ MAX_M, HQ * D }, .bfloat16);
    const gate_buf = try arena.allocTensor(&.{ MAX_M, HQ * D }, .bfloat16);
    const want_buf = try arena.allocTensor(&.{ MAX_M, HQ * D }, .bfloat16);
    const got_buf = try arena.allocTensor(&.{ MAX_M, HQ * D }, .bfloat16);

    var rng = std.Random.DefaultPrng.init(145);
    rng.random().bytes(std.mem.sliceAsBytes(attn_buf.hostSlice(u16).?));
    for (q_full_buf.hostSlice(u16).?, 0..) |*v, i| v.* = @truncate(i *% 40503 +% (i >> 16));

    for ([_]usize{ 17, 64, 65, 511, 513, MAX_M }) |m| {
        const attn_h = attn_buf.hostSlice(u16).?;
        const q_full_h = q_full_buf.hostSlice(u16).?;
        for (0..m) |r| for (0..HQ) |h| {
            const to = (r * HQ + h) * D;
            @memcpy(x_buf.hostSlice(u16).?[to..][0..D], attn_h[(h * m + r) * D ..][0..D]);
            @memcpy(gate_buf.hostSlice(u16).?[to..][0..D], q_full_h[((r * HQ + h) * 2 + 1) * D ..][0..D]);
        };
        const rows: i32 = @intCast(m);
        var attn_out = attn_buf;
        attn_out.shape[2] = rows;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try sigtab_gates.encodeSigmoidGateMul(ctx.dev, &ctx.pipelines, &enc, .{
            .x = firstRows(x_buf, rows),
            .gate = firstRows(gate_buf, rows),
            .sigtab = sigtab,
            .y_out = firstRows(want_buf, rows),
        });
        try flow.encodeOq4ePromptAttnGate(ctx.dev, &ctx.pipelines, &enc, attn_out, firstRows(q_full_buf, rows), sigtab, firstRows(got_buf, rows));
        enc.end();
        _ = try cb.commitAndWait();

        const n = m * HQ * D;
        try std.testing.expectEqualSlices(u16, want_buf.hostSlice(u16).?[0..n], got_buf.hostSlice(u16).?[0..n]);
    }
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

test "oq4e gdn decode: ping-pong alt state/conv at M=1 and M=4 matches in-place 0-ULP (F32 gate)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(192 * 1024 * 1024);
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

    // Prewarm the exact M=1 and M=4 FC PSOs for `out_proj` used on the served path.
    _ = try turbonax_nax_bf16.prewarmQ8G64Fc(ctx.dev, &ctx.pipelines, 1, fx.H, fx.GDN_HV * fx.GDN_DV);
    _ = try turbonax_nax_bf16.prewarmQ8G64Fc(ctx.dev, &ctx.pipelines, 4, fx.H, fx.GDN_HV * fx.GDN_DV);

    const x_full = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    fx.gdn.input(x_full.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    const x1 = firstRows(x_full, 1);

    const conv_io = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const conv_alt = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const conv_inplace = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const conv_next_buf = try arena.allocTensor(&.{ 1, 3, fx.GDN_C }, .bfloat16);
    const state_io = try arena.allocTensor(&.{ 1, fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const state_alt = try arena.allocTensor(&.{ 1, fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const state_inplace = try arena.allocTensor(&.{ 1, fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const qkv_buf = try arena.allocTensor(&.{ 4, fx.GDN_C }, .bfloat16);
    const z_buf = try arena.allocTensor(&.{ 4, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const b_buf = try arena.allocTensor(&.{ 4, fx.GDN_HV }, .bfloat16);
    const a_buf = try arena.allocTensor(&.{ 4, fx.GDN_HV }, .bfloat16);
    const gated_buf = try arena.allocTensor(&.{ 4, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const out_alt = try arena.allocTensor(&.{ 1, fx.H }, .bfloat16);
    const out_inplace = try arena.allocTensor(&.{ 1, fx.H }, .bfloat16);

    fx.gdn.convState0(conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
    fx.gdn.state0(state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
    @memcpy(conv_inplace.hostSlice(u16).?[0 .. 3 * fx.GDN_C], conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
    @memcpy(state_inplace.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK], state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
    const orig_conv_sha = sha256Of(u16, conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
    const orig_state_sha = sha256Of(f32, state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
    @memset(conv_alt.hostSlice(u16).?, 0x7fc0);
    @memset(state_alt.hostSlice(f32).?, std.math.nan(f32));

    // 1. M=1 ping-pong (zero `copyStrided`) vs in-place `copyStrided` (Batch 16 F32 gate).
    const late0 = qwen4.fc_dispatch.lateFcSpecializations();
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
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
                .conv_out_alt = conv_alt,
                .state_out_alt = state_alt,
            },
            out_alt,
            fx.EPS,
        );
        enc.memoryBarrierBuffers();
        try flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc,
            x1,
            g,
            conv_inplace,
            state_inplace,
            .{
                .qkv = firstRows(qkv_buf, 1),
                .z = firstRows(z_buf, 1),
                .b = firstRows(b_buf, 1),
                .a = firstRows(a_buf, 1),
                .conv_next = conv_next_buf,
                .gated = firstRows(gated_buf, 1),
            },
            out_inplace,
            fx.EPS,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(late0, qwen4.fc_dispatch.lateFcSpecializations());

    // 0-ULP match: ping-pong vs in-place (output, conv state, F32 recurrent state); conv also matches stock fixture.
    try std.testing.expectEqual(@as(usize, 0), fx.differing(out_alt.hostSlice(u16).?[0..fx.H], out_inplace.hostSlice(u16).?[0..fx.H]));
    const c_alt_sha = sha256Of(u16, conv_alt.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
    const s_alt_sha = sha256Of(f32, state_alt.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
    try std.testing.expectEqualSlices(u8, &c_alt_sha, &sha256Of(u16, conv_inplace.hostSlice(u16).?[0 .. 3 * fx.GDN_C]));
    try std.testing.expectEqualSlices(u8, &s_alt_sha, &sha256Of(f32, state_inplace.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]));
    try std.testing.expectEqualSlices(u8, fx.gdn.convSha256(0), &c_alt_sha);

    // Live `conv_io` / `state_io` were NEVER mutated (ping-pong skips copyStrided & writes only alt!).
    try std.testing.expectEqualSlices(u8, &orig_conv_sha, &sha256Of(u16, conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]));
    try std.testing.expectEqualSlices(u8, &orig_state_sha, &sha256Of(f32, state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]));

    // 2. Ping-pong at M=4 (batch/verify width): alt write vs in-place `copyStrided` -> 0-ULP (F32 gate).
    {
        const out_m4_alt = try arena.allocTensor(&.{ 4, fx.H }, .bfloat16);
        const out_m4_inplace = try arena.allocTensor(&.{ 4, fx.H }, .bfloat16);
        @memcpy(conv_inplace.hostSlice(u16).?[0 .. 3 * fx.GDN_C], conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
        @memcpy(state_inplace.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK], state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
        @memset(conv_alt.hostSlice(u16).?, 0x7fc0);
        @memset(state_alt.hostSlice(f32).?, std.math.nan(f32));
        var cb4 = try ctx.beginCommandBuffer(true);
        var enc4 = try cb4.beginCompute();
        try flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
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
                .conv_out_alt = conv_alt,
                .state_out_alt = state_alt,
            },
            out_m4_alt,
            fx.EPS,
        );
        enc4.memoryBarrierBuffers();
        try flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc4,
            firstRows(x_full, 4),
            g,
            conv_inplace,
            state_inplace,
            .{
                .qkv = qkv_buf,
                .z = z_buf,
                .b = b_buf,
                .a = a_buf,
                .conv_next = conv_next_buf,
                .gated = gated_buf,
            },
            out_m4_inplace,
            fx.EPS,
        );
        enc4.end();
        _ = try cb4.commitAndWait();
        try std.testing.expectEqual(@as(usize, 0), fx.differing(out_m4_alt.hostSlice(u16).?[0 .. 4 * fx.H], out_m4_inplace.hostSlice(u16).?[0 .. 4 * fx.H]));
        const c4_alt_sha = sha256Of(u16, conv_alt.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
        const s4_alt_sha = sha256Of(f32, state_alt.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
        try std.testing.expectEqualSlices(u8, &c4_alt_sha, &sha256Of(u16, conv_inplace.hostSlice(u16).?[0 .. 3 * fx.GDN_C]));
        try std.testing.expectEqualSlices(u8, &s4_alt_sha, &sha256Of(f32, state_inplace.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]));
        try std.testing.expectEqualSlices(u8, fx.gdn.convSha256(3), &c4_alt_sha);
        try std.testing.expectEqualSlices(u8, &orig_conv_sha, &sha256Of(u16, conv_io.hostSlice(u16).?[0 .. 3 * fx.GDN_C]));
        try std.testing.expectEqualSlices(u8, &orig_state_sha, &sha256Of(f32, state_io.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]));
    }
}

fn f32ToBf16Local(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% 0x7FFF +% lsb;
    return @intCast(rounded >> 16);
}

fn fillCancelingBf16Input(dst: []u16, rows: usize, k: usize, seed: u64) void {
    var st = seed;
    for (0..rows) |r| {
        for (0..k) |j| {
            st = st *% 6364136223846793005 +% 1442695040888963407;
            const frac: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast((st >> 48) & 0xFFFF)) - 32768)) / 32768.0) * 0.0625;
            // Alternating +/-128.0 cancels across pairs while `frac` leaves non-trivial low-bit residue.
            const base: f32 = if ((j & 1) == 0) 128.0 else -128.0;
            dst[r * k + j] = f32ToBf16Local(base + frac);
        }
    }
}

fn allocQ8G64Canceling(arena: *qs.Arena, n: i32, k: i32, seed: u64) !weights.LinearTensor {
    const k_pack: i32 = @divExact(k, 4);
    const k_grp: i32 = @divExact(k, 64);
    const w = try arena.allocTensor(&.{ n, k_pack }, .uint32);
    const s = try arena.allocTensor(&.{ n, k_grp }, .bfloat16);
    const b = try arena.allocTensor(&.{ n, k_grp }, .bfloat16);
    var st = seed;
    for (w.hostSlice(u32).?) |*e| {
        st = st *% 6364136223846793005 +% 1442695040888963407;
        e.* = @truncate(st >> 32);
    }
    for (s.hostSlice(u16).?, 0..) |*e, idx| {
        st = st *% 6364136223846793005 +% 1442695040888963407;
        const mag: f32 = 0.002 + (@as(f32, @floatFromInt((st >> 48) & 0xFF)) / 255.0) * 0.006;
        e.* = f32ToBf16Local(if ((idx & 1) == 0) mag else -mag);
    }
    for (b.hostSlice(u16).?) |*e| {
        st = st *% 6364136223846793005 +% 1442695040888963407;
        const v: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast((st >> 48) & 0xFFFF)) - 32768)) / 32768.0) * 0.25;
        e.* = f32ToBf16Local(v);
    }
    return .{ .affine = .{ .w_q = w, .scales = s, .biases = b, .bits = 8, .group_size = 64 } };
}

fn cloneAffineSeparate(arena: *qs.Arena, src: weights.LinearTensor) !weights.LinearTensor {
    const af = src.affine;
    const w = try arena.allocTensor(af.w_q.shape[0..af.w_q.ndim], .uint32);
    const s = try arena.allocTensor(af.scales.shape[0..af.scales.ndim], .bfloat16);
    const b = try arena.allocTensor(af.biases.shape[0..af.biases.ndim], .bfloat16);
    @memcpy(w.hostSlice(u8).?, af.w_q.hostSlice(u8).?);
    @memcpy(s.hostSlice(u8).?, af.scales.hostSlice(u8).?);
    @memcpy(b.hostSlice(u8).?, af.biases.hostSlice(u8).?);
    return .{ .affine = .{ .w_q = w, .scales = s, .biases = b, .bits = af.bits, .group_size = af.group_size } };
}

test "oq4e joined M=1 r1_rps4: 0-ULP parity vs old served kernels (canceling inputs), M=4 sliced-view parity, and fail-closed MissingJoinedM1Scratch" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const P = flow.Oq4eJoinedM1Policy;
    const K: i32 = @intCast(fx.H);

    // Build contiguous joined Q8-G64 GDN (12352x2048) & FullAttn (9856x2048), slice views via
    // `sliceLinearRows` (single MTLBuffer, 0 extra bytes), and clone identical bytes into separate unjoined buffers.
    var sink: weights.WeightSink = .{ .mode = .{ .load = .{ .arena = &arena } } };
    var slice_bytes: u64 = 0;
    const gdn_joined = try allocQ8G64Canceling(&arena, P.GDN_TOTAL_ROWS, K, 0x283_0001);
    const gdn_qkv_view = try weights.sliceLinearRows(&sink, gdn_joined, 0, P.GDN_QKV_ROWS, &slice_bytes);
    const gdn_z_view = try weights.sliceLinearRows(&sink, gdn_joined, P.GDN_QKV_ROWS, P.GDN_Z_ROWS, &slice_bytes);
    const gdn_a_view = try weights.sliceLinearRows(&sink, gdn_joined, P.GDN_QKV_ROWS + P.GDN_Z_ROWS, P.GDN_A_ROWS, &slice_bytes);
    const gdn_b_view = try weights.sliceLinearRows(&sink, gdn_joined, P.GDN_QKV_ROWS + P.GDN_Z_ROWS + P.GDN_A_ROWS, P.GDN_B_ROWS, &slice_bytes);

    const gdn_qkv_sep = try cloneAffineSeparate(&arena, gdn_qkv_view);
    const gdn_z_sep = try cloneAffineSeparate(&arena, gdn_z_view);
    const gdn_a_sep = try cloneAffineSeparate(&arena, gdn_a_view);
    const gdn_b_sep = try cloneAffineSeparate(&arena, gdn_b_view);

    const attn_joined = try allocQ8G64Canceling(&arena, P.ATTN_TOTAL_ROWS, K, 0x283_0002);
    const attn_q_view = try weights.sliceLinearRows(&sink, attn_joined, 0, P.ATTN_Q_ROWS, &slice_bytes);
    const attn_k_view = try weights.sliceLinearRows(&sink, attn_joined, P.ATTN_Q_ROWS, P.ATTN_K_ROWS, &slice_bytes);
    const attn_v_view = try weights.sliceLinearRows(&sink, attn_joined, P.ATTN_Q_ROWS + P.ATTN_K_ROWS, P.ATTN_V_ROWS, &slice_bytes);
    const attn_idx_view = try weights.sliceLinearRows(&sink, attn_joined, P.ATTN_Q_ROWS + P.ATTN_K_ROWS + P.ATTN_V_ROWS, P.ATTN_IDX_QK_ROWS, &slice_bytes);
    try std.testing.expectEqual(@as(u64, 0), slice_bytes);

    const attn_q_sep = try cloneAffineSeparate(&arena, attn_q_view);
    const attn_k_sep = try cloneAffineSeparate(&arena, attn_k_view);
    const attn_v_sep = try cloneAffineSeparate(&arena, attn_v_view);
    const attn_idx_sep = try cloneAffineSeparate(&arena, attn_idx_view);

    // Prewarm the exact served M=1 FC PSOs (joined single r1_rps4 + GDN out_proj + attn Group4 M=1).
    _ = try turbonax_nax_bf16.prewarmQ8G64Fc(ctx.dev, &ctx.pipelines, 1, P.GDN_TOTAL_ROWS, fx.H);
    _ = try turbonax_nax_bf16.prewarmQ8G64Fc(ctx.dev, &ctx.pipelines, 1, P.ATTN_TOTAL_ROWS, fx.H);
    _ = try turbonax_nax_bf16.prewarmQ8G64Fc(ctx.dev, &ctx.pipelines, 1, fx.H, fx.GDN_HV * fx.GDN_DV);
    _ = try turbonax_nax_bf16.prewarmGroup4Q8G64M1Fc(
        ctx.dev,
        &ctx.pipelines,
        fx.H,
        P.ATTN_Q_ROWS,
        P.ATTN_K_ROWS,
        P.ATTN_V_ROWS,
        P.ATTN_IDX_QK_ROWS,
    );

    const x_m4 = try arena.allocTensor(&.{ 4, K }, .bfloat16);
    fillCancelingBf16Input(x_m4.hostSlice(u16).?, 4, fx.H, 0x283_CAFE);
    const x_m1 = firstRows(x_m4, 1);

    // ── 1. GDN block (joined M=1 r1_rps4 vs old served 4x stock affine_qmv_fast on same weights) ──
    const g_joined: weights.GdnTensorBlock = .{
        .in_proj_qkv = gdn_qkv_view,
        .in_proj_z = gdn_z_view,
        .in_proj_a = gdn_a_view,
        .in_proj_b = gdn_b_view,
        .in_proj_qkvab = gdn_joined,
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
    var g_unjoined = g_joined;
    g_unjoined.in_proj_qkv = gdn_qkv_sep;
    g_unjoined.in_proj_z = gdn_z_sep;
    g_unjoined.in_proj_a = gdn_a_sep;
    g_unjoined.in_proj_b = gdn_b_sep;
    g_unjoined.in_proj_qkvab = null;

    try std.testing.expect(P.supportsGdn(g_joined));
    try std.testing.expect(!P.supportsGdn(g_unjoined));

    const conv_in = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const state_in = try arena.allocTensor(&.{ 1, fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    fx.gdn.convState0(conv_in.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
    fx.gdn.state0(state_in.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);

    const conv_out_j = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const conv_out_s = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const state_out_j = try arena.allocTensor(&.{ 1, fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const state_out_s = try arena.allocTensor(&.{ 1, fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const conv_next_j = try arena.allocTensor(&.{ 1, 3, fx.GDN_C }, .bfloat16);
    const qkvab_j = try arena.allocTensor(&.{ 1, P.GDN_TOTAL_ROWS }, .bfloat16);
    const qkv_s = try arena.allocTensor(&.{ 1, P.GDN_QKV_ROWS }, .bfloat16);
    const z_s = try arena.allocTensor(&.{ 1, P.GDN_Z_ROWS }, .bfloat16);
    const a_s = try arena.allocTensor(&.{ 1, P.GDN_A_ROWS }, .bfloat16);
    const b_s = try arena.allocTensor(&.{ 1, P.GDN_B_ROWS }, .bfloat16);
    const gated_buf = try arena.allocTensor(&.{ 1, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const gdn_out_j = try arena.allocTensor(&.{ 1, K }, .bfloat16);
    const gdn_out_s = try arena.allocTensor(&.{ 1, K }, .bfloat16);

    // Fail-closed B1 check: joined GDN weights with `qkvab_joined == null` MUST return MissingJoinedM1Scratch.
    {
        var cb_err = try ctx.beginCommandBuffer(true);
        var enc_err = try cb_err.beginCompute();
        try std.testing.expectError(error.MissingJoinedM1Scratch, flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc_err,
            x_m1,
            g_joined,
            conv_in,
            state_in,
            .{
                .qkv = qkv_s,
                .z = z_s,
                .b = b_s,
                .a = a_s,
                .conv_next = conv_next_j,
                .gated = gated_buf,
                .conv_out_alt = conv_out_j,
                .state_out_alt = state_out_j,
                .qkvab_joined = null,
            },
            gdn_out_j,
            fx.EPS,
        ));
        enc_err.end();
    }

    const late_gdn0 = qwen4.fc_dispatch.lateFcSpecializations();
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc,
            x_m1,
            g_joined,
            conv_in,
            state_in,
            .{
                .qkv = qkv_s,
                .z = z_s,
                .b = b_s,
                .a = a_s,
                .conv_next = conv_next_j,
                .gated = gated_buf,
                .conv_out_alt = conv_out_j,
                .state_out_alt = state_out_j,
                .qkvab_joined = qkvab_j,
            },
            gdn_out_j,
            fx.EPS,
        );
        enc.memoryBarrierBuffers();
        try flow.encodeOq4eGdnDecodeBlock(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc,
            x_m1,
            g_unjoined,
            conv_in,
            state_in,
            .{
                .qkv = qkv_s,
                .z = z_s,
                .b = b_s,
                .a = a_s,
                .conv_next = conv_next_j,
                .gated = gated_buf,
                .conv_out_alt = conv_out_s,
                .state_out_alt = state_out_s,
            },
            gdn_out_s,
            fx.EPS,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(late_gdn0, qwen4.fc_dispatch.lateFcSpecializations());

    // 0-ULP on all 4 GDN input projections (`qkv`, `z`, `a`, `b`) AND full block output + states.
    const gdn_views = try P.sliceGdnOutput(qkvab_j);
    try std.testing.expectEqual(@as(usize, 0), fx.differing(gdn_views.qkv.hostSlice(u16).?[0..P.GDN_QKV_ROWS], qkv_s.hostSlice(u16).?[0..P.GDN_QKV_ROWS]));
    try std.testing.expectEqual(@as(usize, 0), fx.differing(gdn_views.z.hostSlice(u16).?[0..P.GDN_Z_ROWS], z_s.hostSlice(u16).?[0..P.GDN_Z_ROWS]));
    try std.testing.expectEqual(@as(usize, 0), fx.differing(gdn_views.a.hostSlice(u16).?[0..P.GDN_A_ROWS], a_s.hostSlice(u16).?[0..P.GDN_A_ROWS]));
    try std.testing.expectEqual(@as(usize, 0), fx.differing(gdn_views.b.hostSlice(u16).?[0..P.GDN_B_ROWS], b_s.hostSlice(u16).?[0..P.GDN_B_ROWS]));
    try std.testing.expectEqual(@as(usize, 0), fx.differing(gdn_out_j.hostSlice(u16).?[0..fx.H], gdn_out_s.hostSlice(u16).?[0..fx.H]));
    try std.testing.expectEqualSlices(u8, conv_out_j.hostSlice(u8).?, conv_out_s.hostSlice(u8).?);
    try std.testing.expectEqualSlices(u8, state_out_j.hostSlice(u8).?, state_out_s.hostSlice(u8).?);

    // ── 2. FullAttn prep (joined M=1 r1_rps4 vs old served Group4 M=1, plus M=4 sliced views vs separate) ──
    const q_norm_f32 = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    const k_norm_f32 = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    const q_norm_bf16 = try arena.allocTensor(&.{fx.ATTN_HD}, .bfloat16);
    const k_norm_bf16 = try arena.allocTensor(&.{fx.ATTN_HD}, .bfloat16);
    fx.attn.qScaleF32(q_norm_f32.hostSlice(f32).?[0..fx.ATTN_HD]);
    fx.attn.kScaleF32(k_norm_f32.hostSlice(f32).?[0..fx.ATTN_HD]);
    @memset(q_norm_bf16.hostSlice(u16).?, 0);
    @memset(k_norm_bf16.hostSlice(u16).?, 0);
    const idx_q_norm = try arena.allocTensor(&.{fx.IDX_HD}, .bfloat16);
    const idx_k_norm = try arena.allocTensor(&.{fx.IDX_HD}, .bfloat16);
    @memset(idx_q_norm.hostSlice(u16).?, 0);
    @memset(idx_k_norm.hostSlice(u16).?, 0);
    const inv_freq = try arena.allocTensor(&.{fx.ATTN_ROT / 2}, .float32);
    fx.attn.invFreq(inv_freq.hostSlice(f32).?[0 .. fx.ATTN_ROT / 2]);

    const f_joined: weights.FullAttnTensorBlock = .{
        .q_proj = attn_q_view,
        .k_proj = attn_k_view,
        .v_proj = attn_v_view,
        .o_proj = try affine(&arena, fx.attn.o_proj),
        .idx_qk = attn_idx_view,
        .q_norm = q_norm_bf16,
        .k_norm = k_norm_bf16,
        .q_norm_f32 = q_norm_f32,
        .k_norm_f32 = k_norm_f32,
        .idx_q_norm = idx_q_norm,
        .idx_k_norm = idx_k_norm,
        .joined_qkvi_q8 = attn_joined,
    };
    var f_unjoined = f_joined;
    f_unjoined.q_proj = attn_q_sep;
    f_unjoined.k_proj = attn_k_sep;
    f_unjoined.v_proj = attn_v_sep;
    f_unjoined.idx_qk = attn_idx_sep;
    f_unjoined.joined_qkvi_q8 = null;

    try std.testing.expect(P.supportsAttn(f_joined));
    try std.testing.expect(!P.supportsAttn(f_unjoined));

    const qkvi_j = try arena.allocTensor(&.{ 1, P.ATTN_TOTAL_ROWS }, .bfloat16);
    const q_full_s = try arena.allocTensor(&.{ 4, P.ATTN_Q_ROWS }, .bfloat16);
    const k_raw_s = try arena.allocTensor(&.{ 4, P.ATTN_K_ROWS }, .bfloat16);
    const v_raw_s = try arena.allocTensor(&.{ 4, P.ATTN_V_ROWS }, .bfloat16);
    const idx_raw_s = try arena.allocTensor(&.{ 4, P.ATTN_IDX_QK_ROWS }, .bfloat16);
    const q_full_v = try arena.allocTensor(&.{ 4, P.ATTN_Q_ROWS }, .bfloat16);
    const k_raw_v = try arena.allocTensor(&.{ 4, P.ATTN_K_ROWS }, .bfloat16);
    const v_raw_v = try arena.allocTensor(&.{ 4, P.ATTN_V_ROWS }, .bfloat16);
    const idx_raw_v = try arena.allocTensor(&.{ 4, P.ATTN_IDX_QK_ROWS }, .bfloat16);
    const q_rot_j = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, 4, fx.ATTN_HD }, .bfloat16);
    const q_rot_s = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, 4, fx.ATTN_HD }, .bfloat16);
    const gate_j = try arena.allocTensor(&.{ 4, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const gate_s = try arena.allocTensor(&.{ 4, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const kv_k_j = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, 16, fx.ATTN_HD }, .bfloat16);
    const kv_v_j = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, 16, fx.ATTN_HD }, .bfloat16);
    const kv_k_s = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, 16, fx.ATTN_HD }, .bfloat16);
    const kv_v_s = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, 16, fx.ATTN_HD }, .bfloat16);
    @memset(kv_k_j.hostSlice(u16).?, 0);
    @memset(kv_v_j.hostSlice(u16).?, 0);
    @memset(kv_k_s.hostSlice(u16).?, 0);
    @memset(kv_v_s.hostSlice(u16).?, 0);

    // Fail-closed B1 check: joined FullAttn weights with `qkvi_joined == null` MUST return MissingJoinedM1Scratch.
    {
        var cb_err = try ctx.beginCommandBuffer(true);
        var enc_err = try cb_err.beginCompute();
        try std.testing.expectError(error.MissingJoinedM1Scratch, flow.encodeOq4eFullAttnPrep(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc_err,
            x_m1,
            f_joined,
            inv_freq,
            kv_k_j,
            kv_v_j,
            0,
            fx.EPS,
            .{
                .q_full = firstRows(q_full_s, 1),
                .k_raw = firstRows(k_raw_s, 1),
                .v_raw = firstRows(v_raw_s, 1),
                .idx_qk_raw = firstRows(idx_raw_s, 1),
                .q_rot = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, 1, fx.ATTN_HD }, .bfloat16),
                .gate_sig = firstRows(gate_j, 1),
                .qkvi_joined = null,
            },
        ));
        enc_err.end();
    }

    const q_rot_j1 = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, 1, fx.ATTN_HD }, .bfloat16);
    const q_rot_s1 = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, 1, fx.ATTN_HD }, .bfloat16);
    const late_attn0 = qwen4.fc_dispatch.lateFcSpecializations();
    var idx_ret_j: qs.Tensor = undefined;
    var idx_ret_s: qs.Tensor = undefined;
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        idx_ret_j = try flow.encodeOq4eFullAttnPrep(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc,
            x_m1,
            f_joined,
            inv_freq,
            kv_k_j,
            kv_v_j,
            3,
            fx.EPS,
            .{
                .q_full = firstRows(q_full_v, 1),
                .k_raw = firstRows(k_raw_v, 1),
                .v_raw = firstRows(v_raw_v, 1),
                .idx_qk_raw = firstRows(idx_raw_v, 1),
                .q_rot = q_rot_j1,
                .gate_sig = firstRows(gate_j, 1),
                .qkvi_joined = qkvi_j,
            },
        );
        enc.memoryBarrierBuffers();
        idx_ret_s = try flow.encodeOq4eFullAttnPrep(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc,
            x_m1,
            f_unjoined,
            inv_freq,
            kv_k_s,
            kv_v_s,
            3,
            fx.EPS,
            .{
                .q_full = firstRows(q_full_s, 1),
                .k_raw = firstRows(k_raw_s, 1),
                .v_raw = firstRows(v_raw_s, 1),
                .idx_qk_raw = firstRows(idx_raw_s, 1),
                .q_rot = q_rot_s1,
                .gate_sig = firstRows(gate_s, 1),
            },
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(late_attn0, qwen4.fc_dispatch.lateFcSpecializations());

    // 0-ULP on all 4 FullAttn projections (`q_full`, `k_raw`, `v_raw`, `idx_qk_raw`) AND prep outputs.
    const attn_views = try P.sliceAttnOutput(qkvi_j);
    try std.testing.expectEqual(@as(usize, 0), fx.differing(attn_views.q_full.hostSlice(u16).?[0..P.ATTN_Q_ROWS], q_full_s.hostSlice(u16).?[0..P.ATTN_Q_ROWS]));
    try std.testing.expectEqual(@as(usize, 0), fx.differing(attn_views.k_raw.hostSlice(u16).?[0..P.ATTN_K_ROWS], k_raw_s.hostSlice(u16).?[0..P.ATTN_K_ROWS]));
    try std.testing.expectEqual(@as(usize, 0), fx.differing(attn_views.v_raw.hostSlice(u16).?[0..P.ATTN_V_ROWS], v_raw_s.hostSlice(u16).?[0..P.ATTN_V_ROWS]));
    try std.testing.expectEqual(@as(usize, 0), fx.differing(idx_ret_j.hostSlice(u16).?[0..P.ATTN_IDX_QK_ROWS], idx_ret_s.hostSlice(u16).?[0..P.ATTN_IDX_QK_ROWS]));
    try std.testing.expectEqualSlices(u8, q_rot_j1.hostSlice(u8).?, q_rot_s1.hostSlice(u8).?);
    try std.testing.expectEqual(@as(usize, 0), fx.differing(gate_j.hostSlice(u16).?[0 .. fx.ATTN_HQ * fx.ATTN_HD], gate_s.hostSlice(u16).?[0 .. fx.ATTN_HQ * fx.ATTN_HD]));
    try std.testing.expectEqualSlices(u8, kv_k_j.hostSlice(u8).?, kv_k_s.hostSlice(u8).?);
    try std.testing.expectEqualSlices(u8, kv_v_j.hostSlice(u8).?, kv_v_s.hostSlice(u8).?);

    // ── 3. M=4 sliced-view parity: Group4 reading non-zero-offset `sliceLinearRows` views into
    //       one joined MTLBuffer matches Group4 reading 4 independent separate buffers 0-ULP ──
    {
        var cb4 = try ctx.beginCommandBuffer(true);
        var enc4 = try cb4.beginCompute();
        const idx4_v = try flow.encodeOq4eFullAttnPrep(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc4,
            x_m4,
            f_joined,
            inv_freq,
            kv_k_j,
            kv_v_j,
            5,
            fx.EPS,
            .{
                .q_full = q_full_v,
                .k_raw = k_raw_v,
                .v_raw = v_raw_v,
                .idx_qk_raw = idx_raw_v,
                .q_rot = q_rot_j,
                .gate_sig = gate_j,
            },
        );
        enc4.memoryBarrierBuffers();
        const idx4_s = try flow.encodeOq4eFullAttnPrep(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines),
            &enc4,
            x_m4,
            f_unjoined,
            inv_freq,
            kv_k_s,
            kv_v_s,
            5,
            fx.EPS,
            .{
                .q_full = q_full_s,
                .k_raw = k_raw_s,
                .v_raw = v_raw_s,
                .idx_qk_raw = idx_raw_s,
                .q_rot = q_rot_s,
                .gate_sig = gate_s,
            },
        );
        enc4.end();
        _ = try cb4.commitAndWait();

        try std.testing.expectEqual(@as(usize, 0), fx.differing(q_full_v.hostSlice(u16).?[0 .. 4 * P.ATTN_Q_ROWS], q_full_s.hostSlice(u16).?[0 .. 4 * P.ATTN_Q_ROWS]));
        try std.testing.expectEqual(@as(usize, 0), fx.differing(k_raw_v.hostSlice(u16).?[0 .. 4 * P.ATTN_K_ROWS], k_raw_s.hostSlice(u16).?[0 .. 4 * P.ATTN_K_ROWS]));
        try std.testing.expectEqual(@as(usize, 0), fx.differing(v_raw_v.hostSlice(u16).?[0 .. 4 * P.ATTN_V_ROWS], v_raw_s.hostSlice(u16).?[0 .. 4 * P.ATTN_V_ROWS]));
        try std.testing.expectEqual(@as(usize, 0), fx.differing(idx4_v.hostSlice(u16).?[0 .. 4 * P.ATTN_IDX_QK_ROWS], idx4_s.hostSlice(u16).?[0 .. 4 * P.ATTN_IDX_QK_ROWS]));
        try std.testing.expectEqualSlices(u8, q_rot_j.hostSlice(u8).?, q_rot_s.hostSlice(u8).?);
        try std.testing.expectEqualSlices(u8, gate_j.hostSlice(u8).?, gate_s.hostSlice(u8).?);
        try std.testing.expectEqualSlices(u8, kv_k_j.hostSlice(u8).?, kv_k_s.hostSlice(u8).?);
        try std.testing.expectEqualSlices(u8, kv_v_j.hostSlice(u8).?, kv_v_s.hostSlice(u8).?);
    }
}

test "oq4e LM head Item 3: Q6-G64 .bf16 + Argmax/TopKFiniteBf16 matches Q6-G64 .f32 + Argmax/TopKFiniteF32 0-ULP across M=1..8" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const lm_head = try affine(&arena, fx.lm_head.proj);
    const x_full = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    fx.lm_head.input(x_full.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    const logits_f32 = try arena.allocTensor(&.{ 8, fx.LM_VOCAB }, .float32);
    const logits_bf16 = try arena.allocTensor(&.{ 8, fx.LM_VOCAB }, .bfloat16);

    const am_pv = try arena.allocTensor(&.{ 8, 64 }, .float32);
    const am_pi = try arena.allocTensor(&.{ 8, 64 }, .int32);
    const am_out_f32 = try arena.allocTensor(&.{8}, .int32);
    const am_out_bf16 = try arena.allocTensor(&.{8}, .int32);
    const tk_pv = try arena.allocTensor(&.{ 8, 64 * 32 }, .float32);
    const tk_pi = try arena.allocTensor(&.{ 8, 64 * 32 }, .int32);
    const tk_ov_f32 = try arena.allocTensor(&.{ 8, 32 }, .float32);
    const tk_oi_f32 = try arena.allocTensor(&.{ 8, 32 }, .int32);
    const tk_ov_bf16 = try arena.allocTensor(&.{ 8, 32 }, .float32);
    const tk_oi_bf16 = try arena.allocTensor(&.{ 8, 32 }, .int32);
    const nf_f32 = try arena.allocTensor(&.{1}, .uint32);
    const nf_bf16 = try arena.allocTensor(&.{1}, .uint32);

    var m_u32: u32 = 1;
    while (m_u32 <= 8) : (m_u32 += 1) {
        const m: i32 = @intCast(m_u32);
        const m_us: usize = m_u32;
        nf_f32.hostSlice(u32).?[0] = 0;
        nf_bf16.hostSlice(u32).?[0] = 0;

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try flow.encodeOq4eLmHeadDecode(ctx.dev, &ctx.pipelines, &enc, firstRows(x_full, m), lm_head, firstRows(logits_f32, m));
            try flow.encodeOq4eLmHeadDecode(ctx.dev, &ctx.pipelines, &enc, firstRows(x_full, m), lm_head, firstRows(logits_bf16, m));
            enc.memoryBarrierBuffers();
            _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = firstRows(logits_f32, m),
                .part_val = firstRows(am_pv, m),
                .part_idx = firstRows(am_pi, m),
                .out_ids = am_out_f32,
                .nonfinite_flag = nf_f32,
            });
            enc.memoryBarrierBuffers();
            _ = try qwen4_model.dispatch.encodeArgmaxFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = firstRows(logits_bf16, m),
                .part_val = firstRows(am_pv, m),
                .part_idx = firstRows(am_pi, m),
                .out_ids = am_out_bf16,
                .nonfinite_flag = nf_bf16,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(u32, 0), nf_f32.hostSlice(u32).?[0]);
        try std.testing.expectEqual(@as(u32, 0), nf_bf16.hostSlice(u32).?[0]);

        const n_out: usize = m_us * fx.LM_VOCAB;
        const got_f32 = logits_f32.hostSlice(f32).?[0..n_out];
        const got_bf16 = logits_bf16.hostSlice(u16).?[0..n_out];
        for (got_f32, got_bf16, fx.lm_head.logits[0..n_out]) |fv, bv, want_b| {
            try std.testing.expectEqual(want_b, bv);
            try std.testing.expectEqual(@as(u32, @bitCast(fv)), @as(u32, bv) << 16);
        }
        try std.testing.expectEqualSlices(i32, am_out_f32.hostSlice(i32).?[0..m_us], am_out_bf16.hostSlice(i32).?[0..m_us]);

        for ([_]u32{ 1, 8, 32 }) |k_req| {
            nf_f32.hostSlice(u32).?[0] = 0;
            nf_bf16.hostSlice(u32).?[0] = 0;
            const pv_k = try qs.Tensor.initContiguous(tk_pv.mtlBuf(), tk_pv.byteOffset(), tk_pv.hostPtr(), &.{ m, @intCast(64 * k_req) }, .float32);
            const pi_k = try qs.Tensor.initContiguous(tk_pi.mtlBuf(), tk_pi.byteOffset(), tk_pi.hostPtr(), &.{ m, @intCast(64 * k_req) }, .int32);
            const ov_f = try qs.Tensor.initContiguous(tk_ov_f32.mtlBuf(), tk_ov_f32.byteOffset(), tk_ov_f32.hostPtr(), &.{ m, @intCast(k_req) }, .float32);
            const oi_f = try qs.Tensor.initContiguous(tk_oi_f32.mtlBuf(), tk_oi_f32.byteOffset(), tk_oi_f32.hostPtr(), &.{ m, @intCast(k_req) }, .int32);
            const ov_b = try qs.Tensor.initContiguous(tk_ov_bf16.mtlBuf(), tk_ov_bf16.byteOffset(), tk_ov_bf16.hostPtr(), &.{ m, @intCast(k_req) }, .float32);
            const oi_b = try qs.Tensor.initContiguous(tk_oi_bf16.mtlBuf(), tk_oi_bf16.byteOffset(), tk_oi_bf16.hostPtr(), &.{ m, @intCast(k_req) }, .int32);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = firstRows(logits_f32, m),
                .part_val = pv_k,
                .part_idx = pi_k,
                .out_val = ov_f,
                .out_idx = oi_f,
                .nonfinite_flag = nf_f32,
                .k_req = k_req,
            });
            enc.memoryBarrierBuffers();
            _ = try qwen4_model.dispatch.encodeTopKFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = firstRows(logits_bf16, m),
                .part_val = pv_k,
                .part_idx = pi_k,
                .out_val = ov_b,
                .out_idx = oi_b,
                .nonfinite_flag = nf_bf16,
                .k_req = k_req,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqual(@as(u32, 0), nf_f32.hostSlice(u32).?[0]);
            try std.testing.expectEqual(@as(u32, 0), nf_bf16.hostSlice(u32).?[0]);
            const tk_n = m_us * @as(usize, k_req);
            try std.testing.expectEqualSlices(i32, oi_f.hostSlice(i32).?[0..tk_n], oi_b.hostSlice(i32).?[0..tk_n]);
            for (ov_f.hostSlice(f32).?[0..tk_n], ov_b.hostSlice(f32).?[0..tk_n]) |fv, bv| {
                try std.testing.expectEqual(@as(u32, @bitCast(fv)), @as(u32, @bitCast(bv)));
            }
        }
    }
}
