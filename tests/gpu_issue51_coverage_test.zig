// SPDX-License-Identifier: Apache-2.0
//! Issue #51 missing-path GPU coverage tests:
//!   1. `encodeQ2LmHeadGreedyArgmaxWithK` `x_rot_f16` bit-for-bit equality against an independent
//!      `.float16` `encodeHint8Rot` reference AND Pass-1 `out_v` values against a CPU Q2 dequant
//!      reference (kills the M3 `.bfloat16`-view mutant at `forward_dataflow.zig:3794`).
//!   2. `encodeMoeM1` generic `.hint8` branch (`encodeQuantB256` -> `generic_dispatch.encodeMoe` ->
//!      `silu_mul` -> `encodeQuantB256` -> `det_i32_scatter` -> `encodeDetI32FinalizeShared`)
//!      verified against an exact F64 CPU oracle across all output elements.
//!   3. `encodeMoeM1` generic `.bf16` branch (`turbonax_nax_bf16.moe_dispatch.encodeMoe` ->
//!      `silu_mul` -> `det_i32_scatter` -> `encodeDetI32FinalizePlain` + sigmoid-gated shared add)
//!      verified against an exact F64 CPU oracle across all output elements.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_quant = @import("turbonax_quant");

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| v.* = qs.f32ToBf16((r.float(f32) * 2.0 - 1.0) * scale);
}

fn f16BitsToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

test "qwen4 #51 GPU: encodeQ2LmHeadGreedyArgmaxWithK checks x_rot_f16 bit-for-bit and Pass-1 Q2 scores (kills M3 bf16-view mutant)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const vocab: u32 = 2048;
    const k_dim: u32 = 2048;
    const max_m: u32 = 4;
    const q2m = turbonax_nax_int8.q2_lm_head;
    const max_tgs: u32 = q2m.numTgsForNaxSmallM(vocab);

    const wq = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(k_dim / 256), @intCast(vocab) }, .float32);
    const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
    const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 64) }, .float16);
    const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 64) }, .float16);
    const dummy_mask = try arena.allocTensor(&.{1}, .uint8);
    dummy_mask.hostSlice(u8).?[0] = 0;

    const x_all = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .bfloat16);
    const x_rot_f16_ref = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .float16);
    const x_rot_f16_got = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .float16);
    const out_v = try arena.allocTensor(&.{ @intCast(max_m), @intCast(max_tgs), 4 }, .float32);
    const out_i = try arena.allocTensor(&.{ @intCast(max_m), @intCast(max_tgs), 4 }, .int32);
    const part_val = try arena.allocTensor(&.{ 1, 64 }, .float32);
    const part_idx = try arena.allocTensor(&.{ 1, 64 }, .int32);
    const dst_ids = try arena.allocTensor(&.{@intCast(max_m)}, .int32);
    const nf_flag = try arena.allocTensor(&.{1}, .uint32);

    fillBf16(x_all.hostSlice(u16).?, 0x5101_0001, 0.75);
    {
        var s: u64 = 0x5101_0002;
        for (wq.hostSlice(i8).?) |*v| {
            s = s *% 6364136223846793005 +% 1442695040888963407;
            v.* = @intCast(@as(i32, @intCast((s >> 58) & 63)) - 32);
        }
        for (ws.hostSlice(f32).?, 0..) |*v, i| {
            v.* = 0.005 + 0.0007 * @as(f32, @floatFromInt(i % 9));
        }
    }

    // Build independent F16 reference `x_rot_f16_ref` and quantize HINT8 -> Q2-G64 once.
    {
        const pso_q = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2m.hint8_to_q2_bundle);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x_all,
            .x_rot = x_rot_f16_ref,
        });
        try q2m.encodeHint8ToQ2WithPso(&enc, pso_q, .{ .n_rows = vocab, .k_dim = k_dim }, wq, ws, wq_q2, ws_q2, wb_q2);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const q2_struct: qwen4.model_weights.LmHeadQ2 = .{
        .wq_q2 = wq_q2,
        .ws_q2 = ws_q2,
        .wb_q2 = wb_q2,
        .suppress_mask = dummy_mask,
        .vocab = vocab,
        .k_dim = k_dim,
    };
    const h8_w = @FieldType(qwen4.model_weights.LinearTensor, "hint8"){ .w_q = wq, .w_s = ws };

    const q2_bytes = wq_q2.hostSlice(u8).?;
    const q2_sc = ws_q2.hostSlice(u16).?;
    const q2_bi = wb_q2.hostSlice(u16).?;
    const ref_rot_u16 = x_rot_f16_ref.hostSlice(u16).?;

    // Check BOTH M=1 (GEMV Pass-1 path) and M=4 (NAX SmallM Pass-1 path).
    for ([_]u32{ 1, 4 }) |m| {
        const mi: i32 = @intCast(m);
        var xv = try qs.Tensor.initContiguous(x_all.mtlBuf(), x_all.byteOffset(), x_all.hostPtr(), &.{ mi, @intCast(k_dim) }, .bfloat16);
        xv.owner = x_all.owner;
        var dst_v = try qs.Tensor.initContiguous(dst_ids.mtlBuf(), dst_ids.byteOffset(), dst_ids.hostPtr(), &.{mi}, .int32);
        dst_v.owner = dst_ids.owner;

        @memset(x_rot_f16_got.hostSlice(u16).?, 0xDEAD);
        @memset(out_v.hostSlice(f32).?, 0.0);
        @memset(out_i.hostSlice(i32).?, -1);
        nf_flag.hostSlice(u32).?[0] = 0;

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qwen4.routes.forward_dataflow.encodeQ2LmHeadGreedyArgmaxWithK(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            xv,
            h8_w,
            q2_struct,
            dst_v,
            nf_flag,
            .{
                .x_rot_f16 = x_rot_f16_got,
                .out_v = out_v,
                .out_i = out_i,
                .part_val = part_val,
                .part_idx = part_idx,
            },
            false,
        );
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);

        // 1. Bit-for-bit equality of `sc.x_rot_f16` against the true `.float16` reference.
        const got_rot_u16 = x_rot_f16_got.hostSlice(u16).?[0 .. @as(usize, m) * k_dim];
        try std.testing.expectEqualSlices(u16, ref_rot_u16[0 .. @as(usize, m) * k_dim], got_rot_u16);

        // 2. Verify Pass-1 `out_v` matches CPU exact Q2 dequant dot product at each emitted `out_i`.
        const num_tgs: usize = if (m <= 3) q2m.numTgsForGemv(vocab) else q2m.numTgsForNaxSmallM(vocab);
        const ov = out_v.hostSlice(f32).?;
        const oi = out_i.hostSlice(i32).?;
        var max_err: f64 = 0.0;
        for (0..m) |r| {
            const x_row = ref_rot_u16[r * k_dim .. (r + 1) * k_dim];
            for (0..num_tgs) |tg| {
                for (0..4) |slot| {
                    const flat = (r * num_tgs + tg) * 4 + slot;
                    const idx = oi[flat];
                    try std.testing.expect(idx >= 0 and idx < @as(i32, @intCast(vocab)));
                    const v_u: usize = @intCast(idx);
                    var acc: f64 = 0.0;
                    for (0..k_dim / 64) |g| {
                        const sc_f: f64 = @floatCast(f16BitsToF32(q2_sc[v_u * (k_dim / 64) + g]));
                        const bi_f: f64 = @floatCast(f16BitsToF32(q2_bi[v_u * (k_dim / 64) + g]));
                        for (0..16) |byte_j| {
                            const b = q2_bytes[v_u * (k_dim / 4) + g * 16 + byte_j];
                            inline for (0..4) |sub| {
                                const q2v: f64 = @floatFromInt((b >> @intCast(sub * 2)) & 3);
                                const k_idx = g * 64 + byte_j * 4 + sub;
                                const xv_f: f64 = @floatCast(f16BitsToF32(x_row[k_idx]));
                                acc += xv_f * (q2v * sc_f + bi_f);
                            }
                        }
                    }
                    const err = @abs(@as(f64, ov[flat]) - acc);
                    if (err > max_err) max_err = err;
                }
            }
        }
        try std.testing.expect(max_err < 0.05);
        std.debug.print("[issue51 q2 x_rot+pass1] M={d} x_rot_f16=0-ULP-exact pass1_max_err={d:.6}\n", .{ m, max_err });
    }
}

fn runMoeM1GenericOracleCheck(is_hint8_experts: bool) !void {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var w_arena = try ctx.createArena(128 * 1024 * 1024);
    defer w_arena.deinit();
    var sc_arena = try ctx.createArena(32 * 1024 * 1024);
    defer sc_arena.deinit();

    const h: i32 = 256;
    // `e_cnt >= 128` keeps `encodeMoeRouterDecode` on `nsg=8` (`tg=256 <= max_tg_threads`).
    const e_cnt: i32 = 128;
    const topk: i32 = 2;
    const i_moe: i32 = 256;
    const sh_inter: i32 = 256;

    const cfg: qwen4.config.Config = .{
        .vocab_size = 512,
        .hidden_size = @intCast(h),
        .num_hidden_layers = 1,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .max_position_embeddings = 64,
        .full_attention_interval = 1,
        .rms_norm_eps = 1e-6,
        .hc_count = 1,
        .hc_lowrank = 64,
        .has_ple = false,
        .num_experts = @intCast(e_cnt),
        .num_experts_per_tok = @intCast(topk),
        .moe_intermediate_size = @intCast(i_moe),
        .shared_expert_intermediate_size = @intCast(sh_inter),
        .hint8 = .{ .is_hint4l_experts = false, .block_size = 256, .hadamard = 256 },
    };

    const mixed = try w_arena.allocTensor(&.{ 1, h }, .bfloat16);
    fillBf16(mixed.hostSlice(u16).?, 0x5110_0001, 0.6);

    // Router weights with clear separation so experts 3 (0.14) and 1 (0.08) win unambiguously.
    const r_ke = try w_arena.allocTensor(&.{ h, e_cnt }, .bfloat16);
    {
        const rs = r_ke.hostSlice(u16).?;
        @memset(rs, 0);
        const mx = mixed.hostSlice(u16).?;
        for (0..@as(usize, @intCast(h))) |k| {
            const sgn: f32 = if (qs.bf16ToF32(mx[k]) >= 0.0) 1.0 else -1.0;
            for (0..@as(usize, @intCast(e_cnt))) |e| {
                const gain: f32 = switch (e) {
                    3 => 0.14,
                    1 => 0.08,
                    0 => 0.02,
                    else => -0.05,
                };
                rs[k * @as(usize, @intCast(e_cnt)) + e] = qs.f32ToBf16(sgn * gain);
            }
        }
    }
    const seg_bf = try w_arena.allocTensor(&.{ 1, h }, .bfloat16);
    fillBf16(seg_bf.hostSlice(u16).?, 0x5110_0002, 0.08);

    const sh_g_t = try w_arena.allocTensor(&.{ sh_inter, h }, .bfloat16);
    const sh_u_t = try w_arena.allocTensor(&.{ sh_inter, h }, .bfloat16);
    const sh_d_t = try w_arena.allocTensor(&.{ h, sh_inter }, .bfloat16);
    fillBf16(sh_g_t.hostSlice(u16).?, 0x5110_0003, 0.15);
    fillBf16(sh_u_t.hostSlice(u16).?, 0x5110_0004, 0.15);
    fillBf16(sh_d_t.hostSlice(u16).?, 0x5110_0005, 0.15);

    // Build BF16 expert weights (and quantize them into HINT8 when testing the generic .hint8 branch).
    const gu_bf = try w_arena.allocTensor(&.{ e_cnt, i_moe * 2, h }, .bfloat16);
    const dn_bf = try w_arena.allocTensor(&.{ e_cnt, h, i_moe }, .bfloat16);
    fillBf16(gu_bf.hostSlice(u16).?, 0x5110_0006, 0.15);
    fillBf16(dn_bf.hostSlice(u16).?, 0x5110_0007, 0.15);

    var experts: qwen4.model_weights.RoutedExpertsTensor = .{ .bf16 = .{ .gu_w = gu_bf, .dn_w = dn_bf } };
    if (is_hint8_experts) {
        const gu_q = try w_arena.allocTensor(&.{ e_cnt, i_moe * 2, h }, .int8);
        const gu_s = try w_arena.allocTensor(&.{ e_cnt, 1, i_moe * 2 }, .float32);
        const dn_q = try w_arena.allocTensor(&.{ e_cnt, h, i_moe }, .int8);
        const dn_s = try w_arena.allocTensor(&.{ e_cnt, 1, h }, .float32);
        var cbq = try ctx.beginCommandBuffer(false);
        defer cbq.release();
        var encq = try cbq.beginComputeConcurrent();
        for (0..@as(usize, @intCast(e_cnt))) |e| {
            var gu_src = try qs.Tensor.initContiguous(gu_bf.mtlBuf(), gu_bf.byteOffset() + e * @as(usize, @intCast(i_moe * 2 * h)) * 2, null, &.{ i_moe * 2, h }, .bfloat16);
            gu_src.owner = gu_bf.owner;
            var gu_dst_q = try qs.Tensor.initContiguous(gu_q.mtlBuf(), gu_q.byteOffset() + e * @as(usize, @intCast(i_moe * 2 * h)), null, &.{ i_moe * 2, h }, .int8);
            gu_dst_q.owner = gu_q.owner;
            var gu_dst_s = try qs.Tensor.initContiguous(gu_s.mtlBuf(), gu_s.byteOffset() + e * @as(usize, @intCast(i_moe * 2)) * 4, null, &.{ 1, i_moe * 2 }, .float32);
            gu_dst_s.owner = gu_s.owner;
            _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &encq, .{ .x = gu_src, .q = gu_dst_q, .s = gu_dst_s, .variant = .auto });

            var dn_src = try qs.Tensor.initContiguous(dn_bf.mtlBuf(), dn_bf.byteOffset() + e * @as(usize, @intCast(h * i_moe)) * 2, null, &.{ h, i_moe }, .bfloat16);
            dn_src.owner = dn_bf.owner;
            var dn_dst_q = try qs.Tensor.initContiguous(dn_q.mtlBuf(), dn_q.byteOffset() + e * @as(usize, @intCast(h * i_moe)), null, &.{ h, i_moe }, .int8);
            dn_dst_q.owner = dn_q.owner;
            var dn_dst_s = try qs.Tensor.initContiguous(dn_s.mtlBuf(), dn_s.byteOffset() + e * @as(usize, @intCast(h)) * 4, null, &.{ 1, h }, .float32);
            dn_dst_s.owner = dn_s.owner;
            _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &encq, .{ .x = dn_src, .q = dn_dst_q, .s = dn_dst_s, .variant = .auto });
        }
        encq.end();
        _ = try cbq.commitAndWait();
        experts = .{ .hint8 = .{
            .gu_w = gu_q,
            .gu_s = gu_s,
            .gu_s_enb = null,
            .dn_w = dn_q,
            .dn_s = dn_s,
            .dn_s_enb = null,
        } };
    }

    const moe_block: qwen4.model_weights.MoeTensorBlock = .{
        .router = .{ .bf16 = r_ke },
        .experts = experts,
        .shared_gate = .{ .bf16 = sh_g_t },
        .shared_up = .{ .bf16 = sh_u_t },
        .shared_down = .{ .bf16 = sh_d_t },
        .shared_expert_gate = .{ .bf16 = seg_bf },
    };

    const dummy_weights: qwen4.model_weights.LoadedQwen4Weights = .{
        .allocator = alloc,
        .prefix = "model",
        .active_route = .hint8,
        .embed_tokens = .{ .bf16 = mixed },
        .lm_head = .{ .bf16 = mixed },
        .final_mixer = .{ .hc_norm = mixed, .down = .{ .bf16 = mixed }, .up = .{ .bf16 = mixed } },
        .layers = &.{},
    };

    const br_out = try w_arena.allocTensor(&.{ 1, h }, .bfloat16);
    @memset(br_out.hostSlice(u16).?, 0xDEAD);

    // Crucial: `rot_bf16 = null` forces `use_hint8_dec == false`, driving `encodeMoeM1Impl`'s
    // generic `.hint8` branch (`encodeQuantB256` -> `generic_dispatch.encodeMoe` -> finalize);
    // and `.bf16` experts drive the `.bf16/.q4_g64` branch!
    const lin_sc_h: qwen4.linear_dispatch.LinearScratch = .{
        .rot_bf16 = null,
        .quant_i8 = try sc_arena.allocTensor(&.{ 1, h }, .int8),
        .quant_s = try sc_arena.allocTensor(&.{ 1, 1 }, .float32),
    };

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    qwen4.routes.forward_dataflow.encodeMoeM1(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        &sc_arena,
        &dummy_weights,
        &moe_block,
        cfg,
        .hint8,
        mixed,
        br_out,
        lin_sc_h,
    ) catch |err| {
        std.debug.print("[issue51 encodeMoeM1 hint8={}] ERROR: {s}\n", .{ is_hint8_experts, @errorName(err) });
        return err;
    };
    enc.end();
    _ = try cb.commitAndWait();

    // Compute exact F64 CPU reference over the BF16 weights (`gu_bf`, `dn_bf`, `sh_*`).
    const mx = mixed.hostSlice(u16).?;
    const r_s = r_ke.hostSlice(u16).?;
    var r_logits: [128]f64 = @splat(0.0);
    for (0..128) |e| {
        var acc: f64 = 0.0;
        for (0..256) |k| acc += @as(f64, qs.bf16ToF32(mx[k])) * @as(f64, qs.bf16ToF32(r_s[k * 128 + e]));
        r_logits[e] = acc;
    }
    var top_idx: [2]u32 = undefined;
    var top_w: [2]f64 = undefined;
    qwen4.qwen4_math_ref.moeRouterRowRef(&r_logits, 2, &top_idx, &top_w);

    var sg_logit: f64 = 0.0;
    const seg_s = seg_bf.hostSlice(u16).?;
    for (0..256) |k| sg_logit += @as(f64, qs.bf16ToF32(mx[k])) * @as(f64, qs.bf16ToF32(seg_s[k]));
    const sg_sig = sigmoidF64(sg_logit);

    const shg = sh_g_t.hostSlice(u16).?;
    const shu = sh_u_t.hostSlice(u16).?;
    const shd = sh_d_t.hostSlice(u16).?;
    var sh_mid: [256]f64 = undefined;
    for (0..256) |j| {
        var g_acc: f64 = 0.0;
        var u_acc: f64 = 0.0;
        for (0..256) |k| {
            const xk: f64 = qs.bf16ToF32(mx[k]);
            g_acc += xk * @as(f64, qs.bf16ToF32(shg[j * 256 + k]));
            u_acc += xk * @as(f64, qs.bf16ToF32(shu[j * 256 + k]));
        }
        sh_mid[j] = siluF64(g_acc) * u_acc;
    }

    const gu_s_bf = gu_bf.hostSlice(u16).?;
    const dn_s_bf = dn_bf.hostSlice(u16).?;
    var ref_out: [256]f64 = @splat(0.0);
    for (0..256) |o| {
        var sh_acc: f64 = 0.0;
        for (0..256) |j| sh_acc += sh_mid[j] * @as(f64, qs.bf16ToF32(shd[o * 256 + j]));
        ref_out[o] = sg_sig * sh_acc;
    }
    for (0..2) |ti| {
        const e: usize = top_idx[ti];
        const w_sc = top_w[ti];
        var e_mid: [256]f64 = undefined;
        for (0..256) |j| {
            var g_acc: f64 = 0.0;
            var u_acc: f64 = 0.0;
            for (0..256) |k| {
                const xk: f64 = qs.bf16ToF32(mx[k]);
                g_acc += xk * @as(f64, qs.bf16ToF32(gu_s_bf[(e * 512 + j) * 256 + k]));
                u_acc += xk * @as(f64, qs.bf16ToF32(gu_s_bf[(e * 512 + 256 + j) * 256 + k]));
            }
            e_mid[j] = siluF64(g_acc) * u_acc;
        }
        for (0..256) |o| {
            var dn_acc: f64 = 0.0;
            for (0..256) |j| dn_acc += e_mid[j] * @as(f64, qs.bf16ToF32(dn_s_bf[(e * 256 + o) * 256 + j]));
            ref_out[o] += w_sc * dn_acc;
        }
    }

    const got = br_out.hostSlice(u16).?;
    var max_abs: f64 = 0.0;
    var max_ref: f64 = 0.0;
    for (0..256) |o| {
        const g_f: f64 = qs.bf16ToF32(got[o]);
        try std.testing.expect(std.math.isFinite(g_f));
        const err = @abs(g_f - ref_out[o]);
        if (err > max_abs) max_abs = err;
        if (@abs(ref_out[o]) > max_ref) max_ref = @abs(ref_out[o]);
    }
    try std.testing.expect(max_ref > 0.05);
    const tol: f64 = if (is_hint8_experts) 0.03 else 0.01;
    try std.testing.expect(max_abs < tol);
    std.debug.print("[issue51 encodeMoeM1 {s}] PASS max_abs={d:.6} max_ref={d:.6} (tol={d:.3})\n", .{
        if (is_hint8_experts) "generic_hint8" else "generic_bf16",
        max_abs,
        max_ref,
        tol,
    });
}

test "qwen4 #51 GPU: encodeMoeM1 generic .hint8 branch matches F64 CPU oracle" {
    try runMoeM1GenericOracleCheck(true);
}

test "qwen4 #51 GPU: encodeMoeM1 generic .bf16 branch matches F64 CPU oracle" {
    try runMoeM1GenericOracleCheck(false);
}
