// SPDX-License-Identifier: Apache-2.0
//! GPU tests of single `qwen4_model` kernels against their stock op chains. They were in
//! `groups/qwen4_model/src/dispatch.zig`, but `zig build test` opens no device (#107).

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const dispatch = @import("qwen4_model").dispatch;

test "qwen4_model: encodeQsaPoolKPrep matches 6-op stock chain 0-ULP on Metal GPU" {
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const Cases = [_]struct { n_blocks: u32, nb_cached: u32, rope_dims: u32, pos_base: u32 }{
        .{ .n_blocks = 1, .nb_cached = 0, .rope_dims = 64, .pos_base = 0 },
        .{ .n_blocks = 1, .nb_cached = 512, .rope_dims = 64, .pos_base = 0 }, // one decode block
        .{ .n_blocks = 19, .nb_cached = 7, .rope_dims = 64, .pos_base = 0 },
        .{ .n_blocks = 9, .nb_cached = 3, .rope_dims = 128, .pos_base = 0 },
    };
    const ratio: u32 = 4;
    const eps: f32 = 1e-6;
    const theta: f32 = 10_000_000.0;

    for (Cases) |tc| {
        try arena.reset();
        const k_cat = try arena.allocTensor(&.{ @intCast(tc.n_blocks * ratio), 128 }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
        const k_pool_ref = try arena.allocTensor(&.{ @intCast(tc.nb_cached + tc.n_blocks), 128 }, .bfloat16);
        const k_pool_fus = try arena.allocTensor(&.{ @intCast(tc.nb_cached + tc.n_blocks), 128 }, .bfloat16);
        const in_f32 = try arena.allocTensor(&.{ @intCast(tc.n_blocks), @intCast(ratio), 128 }, .float32);
        const mean_f32 = try arena.allocTensor(&.{ @intCast(tc.n_blocks), 128 }, .float32);
        const mean_bf16 = try arena.allocTensor(&.{ @intCast(tc.n_blocks), 128 }, .bfloat16);
        const norm_bf16 = try arena.allocTensor(&.{ @intCast(tc.n_blocks), 128 }, .bfloat16);
        const rot_bf16 = try arena.allocTensor(&.{ 1, 1, @intCast(tc.n_blocks), 128 }, .bfloat16);

        var prng = std.Random.DefaultPrng.init(0x95a00001 ^ tc.n_blocks ^ tc.rope_dims);
        const k_s = k_cat.hostSlice(u16).?;
        for (k_s) |*dst| {
            const fv: f32 = (prng.random().float(f32) - 0.5) * 4.0;
            dst.* = @truncate(@as(u32, @bitCast(fv)) >> 16);
        }
        // Plant adversarial rounding-grouping row in block 0:
        // x[0] = 1.0 (bf16 0x3f80), x[1] = x[33] = 2^-12 (bf16 0x3980), all other channels 0.
        // Differentiates qs_rms_norm_bf16 vec8 grouping (ss = 1.0) from naive strided grouping (ss = 1 + 2^-23).
        for (0..ratio) |r| {
            const row = k_s[r * 128 .. (r + 1) * 128];
            @memset(row, 0);
            row[0] = 0x3f80;
            row[1] = 0x3980;
            row[33] = 0x3980;
        }
        for (norm_w.hostSlice(u16).?) |*dst| {
            const fv: f32 = 0.5 + prng.random().float(f32);
            dst.* = @truncate(@as(u32, @bitCast(fv)) >> 16);
        }
        @memset(k_pool_ref.hostSlice(u16).?, 0x3c00);
        @memset(k_pool_fus.hostSlice(u16).?, 0x3c00);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();

        // Reference 6-op chain
        var k_3d = try qs.Tensor.initContiguous(k_cat.mtlBuf(), k_cat.byteOffset(), k_cat.hostPtr(), &.{ @intCast(tc.n_blocks), @intCast(ratio), 128 }, .bfloat16);
        k_3d.owner = k_cat.owner;
        try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, k_3d, in_f32);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, in_f32, mean_f32, 1, .mean, .mlx);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, mean_f32, mean_bf16);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, mean_bf16, norm_w, norm_bf16, eps, .fast_lossless);
        enc.memoryBarrierBuffers();
        var norm_4d = try qs.Tensor.initContiguous(norm_bf16.mtlBuf(), norm_bf16.byteOffset(), norm_bf16.hostPtr(), &.{ 1, 1, @intCast(tc.n_blocks), 128 }, .bfloat16);
        norm_4d.owner = norm_bf16.owner;
        try qs_ops.ops.rope(ctx.dev, &ctx.pipelines, &enc, norm_4d, rot_bf16, tc.rope_dims, false, theta, @floatFromInt(ratio), @intCast(tc.nb_cached), .mlx);
        enc.memoryBarrierBuffers();
        const dst_off_b: usize = @as(usize, tc.nb_cached) * 128 * 2;
        const dst_ref_adv = try k_pool_ref.advanceBytes(dst_off_b);
        var dst_ref = try qs.Tensor.initContiguous(dst_ref_adv.mtlBuf(), dst_ref_adv.byteOffset(), dst_ref_adv.hostPtr(), &.{ @intCast(tc.n_blocks), 128 }, .bfloat16);
        dst_ref.owner = dst_ref_adv.owner;
        var rot_2d = try qs.Tensor.initContiguous(rot_bf16.mtlBuf(), rot_bf16.byteOffset(), rot_bf16.hostPtr(), &.{ @intCast(tc.n_blocks), 128 }, .bfloat16);
        rot_2d.owner = rot_bf16.owner;
        try qs_ops.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, rot_2d, dst_ref);

        // Fused 1-dispatch KGDAG
        _ = try dispatch.encodeQsaPoolKPrep(ctx.dev, &ctx.pipelines, &enc, .{
            .k_cat = k_cat,
            .norm_w = norm_w,
            .k_pool = k_pool_fus,
            .n_blocks = tc.n_blocks,
            .ratio = ratio,
            .nb_cached = tc.nb_cached,
            .rope_dims = tc.rope_dims,
            .pos_base = tc.pos_base,
            .eps = eps,
            .rope_theta = theta,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, k_pool_ref.hostSlice(u16).?, k_pool_fus.hostSlice(u16).?);
    }

    // Wide-range 100,000-block stress test (12.8M BF16 outputs, exponents across 2^-12..2^2)
    // run in 10 x 10,000-block batches to verify 0-ULP equivalence under rounding midpoints.
    var stress_arena = try ctx.createArena(64 * 1024 * 1024);
    defer stress_arena.deinit();
    const batch_blocks: u32 = 10_000;
    const total_batches: u32 = 10;
    var prng_s = std.Random.DefaultPrng.init(0x57ce5501);
    for (0..total_batches) |bi| {
        try stress_arena.reset();
        const k_cat = try stress_arena.allocTensor(&.{ @intCast(batch_blocks * ratio), 128 }, .bfloat16);
        const norm_w = try stress_arena.allocTensor(&.{128}, .bfloat16);
        const k_pool_ref = try stress_arena.allocTensor(&.{ @intCast(batch_blocks), 128 }, .bfloat16);
        const k_pool_fus = try stress_arena.allocTensor(&.{ @intCast(batch_blocks), 128 }, .bfloat16);
        const in_f32 = try stress_arena.allocTensor(&.{ @intCast(batch_blocks), @intCast(ratio), 128 }, .float32);
        const mean_f32 = try stress_arena.allocTensor(&.{ @intCast(batch_blocks), 128 }, .float32);
        const mean_bf16 = try stress_arena.allocTensor(&.{ @intCast(batch_blocks), 128 }, .bfloat16);
        const norm_bf16 = try stress_arena.allocTensor(&.{ @intCast(batch_blocks), 128 }, .bfloat16);
        const rot_bf16 = try stress_arena.allocTensor(&.{ 1, 1, @intCast(batch_blocks), 128 }, .bfloat16);

        const k_s = k_cat.hostSlice(u16).?;
        for (k_s) |*dst| {
            const rbits = prng_s.random().int(u32);
            const sign: u16 = @intCast((rbits & 1) << 15);
            // Exponent in [115..129] -> 2^-12 .. 2^2 (covers sub-ULP sum collisions & normal scales).
            const exp_u: u16 = @intCast(115 + ((rbits >> 1) % 15));
            const mant: u16 = @intCast((rbits >> 8) & 0x7f);
            dst.* = sign | (exp_u << 7) | mant;
        }
        // Re-plant the adversarial row on block 0 of batch 0 with unit weights and near-midpoint weight.
        if (bi == 0) {
            for (0..ratio) |r| {
                const row = k_s[r * 128 .. (r + 1) * 128];
                @memset(row, 0);
                row[0] = 0x3f80;
                row[1] = 0x3980;
                row[33] = 0x3980;
            }
        }
        for (norm_w.hostSlice(u16).?) |*dst| {
            const fv: f32 = 0.5 + prng_s.random().float(f32);
            dst.* = @truncate(@as(u32, @bitCast(fv)) >> 16);
        }

        const rope_d: u32 = if ((bi & 1) == 0) 64 else 128;
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();

        var k_3d = try qs.Tensor.initContiguous(k_cat.mtlBuf(), k_cat.byteOffset(), k_cat.hostPtr(), &.{ @intCast(batch_blocks), @intCast(ratio), 128 }, .bfloat16);
        k_3d.owner = k_cat.owner;
        try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, k_3d, in_f32);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, in_f32, mean_f32, 1, .mean, .mlx);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, mean_f32, mean_bf16);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, mean_bf16, norm_w, norm_bf16, eps, .fast_lossless);
        enc.memoryBarrierBuffers();
        var norm_4d = try qs.Tensor.initContiguous(norm_bf16.mtlBuf(), norm_bf16.byteOffset(), norm_bf16.hostPtr(), &.{ 1, 1, @intCast(batch_blocks), 128 }, .bfloat16);
        norm_4d.owner = norm_bf16.owner;
        try qs_ops.ops.rope(ctx.dev, &ctx.pipelines, &enc, norm_4d, rot_bf16, rope_d, false, theta, @floatFromInt(ratio), 0, .mlx);
        enc.memoryBarrierBuffers();
        var rot_2d = try qs.Tensor.initContiguous(rot_bf16.mtlBuf(), rot_bf16.byteOffset(), rot_bf16.hostPtr(), &.{ @intCast(batch_blocks), 128 }, .bfloat16);
        rot_2d.owner = rot_bf16.owner;
        try qs_ops.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, rot_2d, k_pool_ref);

        _ = try dispatch.encodeQsaPoolKPrep(ctx.dev, &ctx.pipelines, &enc, .{
            .k_cat = k_cat,
            .norm_w = norm_w,
            .k_pool = k_pool_fus,
            .n_blocks = batch_blocks,
            .ratio = ratio,
            .nb_cached = 0,
            .rope_dims = rope_d,
            .pos_base = 0,
            .eps = eps,
            .rope_theta = theta,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, k_pool_ref.hostSlice(u16).?, k_pool_fus.hostSlice(u16).?);
    }
}

test "qwen4_model: encodeHint8MoeDecodeS1+S2 M=2,4,8,16 matches M=1 0-ULP on Metal GPU" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch return error.SkipZigTest;
    defer ctx.deinit();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const e_dim: u32 = 16;
    const h_dim: u32 = 512;
    const i_dim: u32 = 256;
    const n_dim: u32 = i_dim * 2;
    const topk: u32 = 8;

    const w_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(n_dim), @intCast(h_dim) }, .int8);
    const s_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim / 256), @intCast(n_dim) }, .float32);
    const w_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(i_dim) }, .int8);
    const s_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(i_dim / 256), @intCast(h_dim) }, .float32);

    var prng = std.Random.DefaultPrng.init(0x38_8888_1234);
    for (w_gu.hostSlice(i8).?) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -120, 120));
    for (w_dn.hostSlice(i8).?) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -120, 120));
    for (s_gu.hostSlice(f32).?) |*v| v.* = prng.random().float(f32) * 0.02 + 0.001;
    for (s_dn.hostSlice(f32).?) |*v| v.* = prng.random().float(f32) * 0.02 + 0.001;

    for ([_]u32{ 2, 4, 8, 16 }) |m| {
        const x_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);
        const inds = try arena.allocTensor(&.{@intCast(m * topk)}, .uint32);
        const scores = try arena.allocTensor(&.{@intCast(m * topk)}, .bfloat16);
        const act_rot = try arena.allocTensor(&.{ @intCast(m * topk), @intCast(i_dim) }, .bfloat16);
        const sh_down = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);
        const sg_logit = try arena.allocTensor(&.{@intCast(m)}, .bfloat16);
        const y1_m = try arena.allocTensor(&.{ @intCast(m * topk), @intCast(n_dim) }, .bfloat16);
        const y2_m = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);

        for ([_]qs.Tensor{ x_rot, scores, act_rot, sh_down, sg_logit }) |t| {
            for (t.hostSlice(u16).?) |*dst| {
                const fv: f32 = (prng.random().float(f32) - 0.5) * 2.0;
                dst.* = @truncate(@as(u32, @bitCast(fv)) >> 16);
            }
        }
        for (inds.hostSlice(u32).?) |*v| v.* = prng.random().uintLessThan(u32, e_dim);

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try dispatch.encodeHint8MoeDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .x_rot = x_rot,
                .w_q = w_gu,
                .w_s = s_gu,
                .inds = inds,
                .y_out = y1_m,
            });
            _ = try dispatch.encodeHint8MoeDecodeS2WsumShared(ctx.dev, &ctx.pipelines, &enc, .{
                .act_rot = act_rot,
                .w_q = w_dn,
                .w_s = s_dn,
                .inds = inds,
                .scores = scores,
                .sh_down = sh_down,
                .sg_logit = sg_logit,
                .y_out = y2_m,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const x1 = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);
        const inds1 = try arena.allocTensor(&.{@intCast(topk)}, .uint32);
        const sc1 = try arena.allocTensor(&.{@intCast(topk)}, .bfloat16);
        const a1 = try arena.allocTensor(&.{ @intCast(topk), @intCast(i_dim) }, .bfloat16);
        const sh1 = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);
        const sg1 = try arena.allocTensor(&.{1}, .bfloat16);
        const y1_1 = try arena.allocTensor(&.{ @intCast(topk), @intCast(n_dim) }, .bfloat16);
        const y2_1 = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);

        for (0..m) |tok| {
            @memcpy(x1.hostSlice(u16).?, x_rot.hostSlice(u16).?[tok * h_dim .. (tok + 1) * h_dim]);
            @memcpy(inds1.hostSlice(u32).?, inds.hostSlice(u32).?[tok * topk .. (tok + 1) * topk]);
            @memcpy(sc1.hostSlice(u16).?, scores.hostSlice(u16).?[tok * topk .. (tok + 1) * topk]);
            @memcpy(a1.hostSlice(u16).?, act_rot.hostSlice(u16).?[tok * topk * i_dim .. (tok + 1) * topk * i_dim]);
            @memcpy(sh1.hostSlice(u16).?, sh_down.hostSlice(u16).?[tok * h_dim .. (tok + 1) * h_dim]);
            sg1.hostSlice(u16).?[0] = sg_logit.hostSlice(u16).?[tok];

            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try dispatch.encodeHint8MoeDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .x_rot = x1,
                .w_q = w_gu,
                .w_s = s_gu,
                .inds = inds1,
                .y_out = y1_1,
            });
            _ = try dispatch.encodeHint8MoeDecodeS2WsumShared(ctx.dev, &ctx.pipelines, &enc, .{
                .act_rot = a1,
                .w_q = w_dn,
                .w_s = s_dn,
                .inds = inds1,
                .scores = sc1,
                .sh_down = sh1,
                .sg_logit = sg1,
                .y_out = y2_1,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqualSlices(u16, y1_1.hostSlice(u16).?, y1_m.hostSlice(u16).?[tok * topk * n_dim .. (tok + 1) * topk * n_dim]);
            try std.testing.expectEqualSlices(u16, y2_1.hostSlice(u16).?, y2_m.hostSlice(u16).?[tok * h_dim .. (tok + 1) * h_dim]);
        }
    }
}

test "qwen4_model: Hint8MoeDecodeS1+S2 function-constant specialization matches runtime 0-ULP with zero request-time compiles" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const e_dim: u32 = 16;
    const h_dim: u32 = 256;
    const i_dim: u32 = 256;
    const n_dim: u32 = 512;
    const topk: u32 = 4;

    const w_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(n_dim), @intCast(h_dim) }, .int8);
    const s_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim / 256), @intCast(n_dim) }, .float32);
    const w_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(i_dim) }, .int8);
    const s_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(i_dim / 256), @intCast(h_dim) }, .float32);

    var seed: u64 = 0x51a7_7301;
    const nextRand = struct {
        fn u(s: *u64) u32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @truncate(s.* >> 32);
        }
        fn bf(s: *u64) u16 {
            const v: f32 = (@as(f32, @floatFromInt(u(s) & 0xFFFF)) / 32768.0 - 1.0) * 0.4;
            const b: u32 = @bitCast(v);
            return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
        }
    };
    for (w_gu.hostSlice(i8).?) |*v| v.* = @intCast(@as(i32, @intCast(nextRand.u(&seed) & 0xFF)) - 128);
    for (s_gu.hostSlice(f32).?) |*v| v.* = 0.01 + @as(f32, @floatFromInt(nextRand.u(&seed) & 0xFF)) * 0.0002;
    for (w_dn.hostSlice(i8).?) |*v| v.* = @intCast(@as(i32, @intCast(nextRand.u(&seed) & 0xFF)) - 128);
    for (s_dn.hostSlice(f32).?) |*v| v.* = 0.01 + @as(f32, @floatFromInt(nextRand.u(&seed) & 0xFF)) * 0.0002;

    const m: u32 = 4;
    const x_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);
    const inds = try arena.allocTensor(&.{@intCast(m * topk)}, .uint32);
    const scores = try arena.allocTensor(&.{@intCast(m * topk)}, .bfloat16);
    const act_rot = try arena.allocTensor(&.{ @intCast(m * topk), @intCast(i_dim) }, .bfloat16);
    const sh_down = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);
    const sg_logit = try arena.allocTensor(&.{@intCast(m)}, .bfloat16);
    const y1_base = try arena.allocTensor(&.{ @intCast(m * topk), @intCast(n_dim) }, .bfloat16);
    const y2_base = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);
    const y1_fc = try arena.allocTensor(&.{ @intCast(m * topk), @intCast(n_dim) }, .bfloat16);
    const y2_fc = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);

    for (x_rot.hostSlice(u16).?) |*v| v.* = nextRand.bf(&seed);
    for (inds.hostSlice(u32).?) |*v| v.* = nextRand.u(&seed) % e_dim;
    for (scores.hostSlice(u16).?) |*v| v.* = nextRand.bf(&seed);
    for (act_rot.hostSlice(u16).?) |*v| v.* = nextRand.bf(&seed);
    for (sh_down.hostSlice(u16).?) |*v| v.* = nextRand.bf(&seed);
    for (sg_logit.hostSlice(u16).?) |*v| v.* = nextRand.bf(&seed);

    // 1. Unprewarmed fail-closed FC dispatch returns PipelineNotPrepared; runtime path runs base PSO.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try std.testing.expectError(error.PipelineNotPrepared, dispatch.encodeHint8MoeDecodeS1Fc(ctx.dev, &ctx.pipelines, &enc, .{ .x_rot = x_rot, .w_q = w_gu, .w_s = s_gu, .inds = inds, .y_out = y1_fc }));
        try std.testing.expectError(error.PipelineNotPrepared, dispatch.encodeHint8MoeDecodeS2WsumSharedFc(ctx.dev, &ctx.pipelines, &enc, .{ .act_rot = act_rot, .w_q = w_dn, .w_s = s_dn, .inds = inds, .scores = scores, .sh_down = sh_down, .sg_logit = sg_logit, .y_out = y2_fc }));
        _ = try dispatch.encodeHint8MoeDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{ .x_rot = x_rot, .w_q = w_gu, .w_s = s_gu, .inds = inds, .y_out = y1_base });
        _ = try dispatch.encodeHint8MoeDecodeS2WsumShared(ctx.dev, &ctx.pipelines, &enc, .{ .act_rot = act_rot, .w_q = w_dn, .w_s = s_dn, .inds = inds, .scores = scores, .sh_down = sh_down, .sg_logit = sg_logit, .y_out = y2_base });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const base_count = ctx.pipelines.count();

    // 2. Load-time prewarm adds exactly 2 specialized FC pipelines (S1 + S2).
    _ = try dispatch.prewarmHint8MoeDecodeS1Fc(ctx.dev, &ctx.pipelines, e_dim, n_dim, h_dim, topk);
    _ = try dispatch.prewarmHint8MoeDecodeS2Fc(ctx.dev, &ctx.pipelines, e_dim, h_dim, i_dim, topk);
    try std.testing.expectEqual(base_count + 2, ctx.pipelines.count());

    // 3. Subsequent fail-closed FC dispatch hits prewarmed pipelines with zero request-time compiles & 0-ULP parity.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try dispatch.encodeHint8MoeDecodeS1Fc(ctx.dev, &ctx.pipelines, &enc, .{ .x_rot = x_rot, .w_q = w_gu, .w_s = s_gu, .inds = inds, .y_out = y1_fc });
        _ = try dispatch.encodeHint8MoeDecodeS2WsumSharedFc(ctx.dev, &ctx.pipelines, &enc, .{ .act_rot = act_rot, .w_q = w_dn, .w_s = s_dn, .inds = inds, .scores = scores, .sh_down = sh_down, .sg_logit = sg_logit, .y_out = y2_fc });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(base_count + 2, ctx.pipelines.count());
    try std.testing.expectEqualSlices(u16, y1_base.hostSlice(u16).?, y1_fc.hostSlice(u16).?);
    try std.testing.expectEqualSlices(u16, y2_base.hostSlice(u16).?, y2_fc.hostSlice(u16).?);
}

test "qwen4_model: Q4G64MoeDecodeS1+S2 function-constant specialization matches runtime 0-ULP and fails closed" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const e_dim: u32 = 16;
    const h_dim: u32 = 256;
    const i_dim: u32 = 128;
    const topk: u32 = 4;

    const w_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(2 * i_dim), @intCast(h_dim / 8) }, .uint32);
    const sc_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(2 * i_dim), @intCast(h_dim / 64) }, .bfloat16);
    const bi_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(2 * i_dim), @intCast(h_dim / 64) }, .bfloat16);
    const w_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(i_dim / 8) }, .uint32);
    const sc_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(i_dim / 64) }, .bfloat16);
    const bi_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(i_dim / 64) }, .bfloat16);
    const x_in = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);
    const inds = try arena.allocTensor(&.{@intCast(topk)}, .uint32);
    const scores = try arena.allocTensor(&.{@intCast(topk)}, .bfloat16);
    const sh_down = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);
    const sg_logit = try arena.allocTensor(&.{1}, .bfloat16);
    const act_base = try arena.allocTensor(&.{ @intCast(topk), @intCast(i_dim) }, .bfloat16);
    const act_fc = try arena.allocTensor(&.{ @intCast(topk), @intCast(i_dim) }, .bfloat16);
    const y_base = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);
    const y_fc = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);

    var seed: u64 = 0x51a7_7305;
    const nextRand = struct {
        fn u(s: *u64) u32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @truncate(s.* >> 32);
        }
        fn bf(s: *u64) u16 {
            const v: f32 = (@as(f32, @floatFromInt(u(s) & 0xFFFF)) / 32768.0 - 1.0) * 0.35;
            const b: u32 = @bitCast(v);
            return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
        }
    };
    for (w_gu.hostSlice(u32).?) |*v| v.* = nextRand.u(&seed);
    for (w_dn.hostSlice(u32).?) |*v| v.* = nextRand.u(&seed);
    for ([_]qs.Tensor{ sc_gu, bi_gu, sc_dn, bi_dn, x_in, scores, sh_down, sg_logit }) |t| {
        for (t.hostSlice(u16).?) |*v| v.* = nextRand.bf(&seed);
    }
    for (inds.hostSlice(u32).?) |*v| v.* = nextRand.u(&seed) % e_dim;

    // 1. Fail-closed before prewarm + runtime reference.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try std.testing.expectError(error.PipelineNotPrepared, dispatch.encodeQ4G64MoeDecodeS1SwigluFc(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .w_q = w_gu,
            .scales = sc_gu,
            .biases = bi_gu,
            .inds = inds,
            .act_out = act_fc,
        }));
        try std.testing.expectError(error.PipelineNotPrepared, dispatch.encodeQ4G64MoeDecodeS2SumSharedFc(ctx.dev, &ctx.pipelines, &enc, .{
            .act_in = act_base,
            .w_q = w_dn,
            .scales = sc_dn,
            .biases = bi_dn,
            .inds = inds,
            .scores = scores,
            .sh_down = sh_down,
            .sg_logit = sg_logit,
            .y_out = y_fc,
        }));
        _ = try dispatch.encodeQ4G64MoeDecodeS1Swiglu(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .w_q = w_gu,
            .scales = sc_gu,
            .biases = bi_gu,
            .inds = inds,
            .act_out = act_base,
        });
        enc.memoryBarrierBuffers();
        _ = try dispatch.encodeQ4G64MoeDecodeS2SumShared(ctx.dev, &ctx.pipelines, &enc, .{
            .act_in = act_base,
            .w_q = w_dn,
            .scales = sc_dn,
            .biases = bi_dn,
            .inds = inds,
            .scores = scores,
            .sh_down = sh_down,
            .sg_logit = sg_logit,
            .y_out = y_base,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const base_count = ctx.pipelines.count();

    // 2. Load-time prewarm adds exactly 2 specialized FC pipelines (S1 + S2).
    _ = try dispatch.prewarmQ4G64MoeDecodeS1Fc(ctx.dev, &ctx.pipelines, e_dim, i_dim, h_dim, topk);
    _ = try dispatch.prewarmQ4G64MoeDecodeS2Fc(ctx.dev, &ctx.pipelines, e_dim, h_dim, i_dim, topk);
    try std.testing.expectEqual(base_count + 2, ctx.pipelines.count());

    // 3. Fail-closed FC path executes with zero request-time compiles and 0-ULP parity.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try dispatch.encodeQ4G64MoeDecodeS1SwigluFc(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .w_q = w_gu,
            .scales = sc_gu,
            .biases = bi_gu,
            .inds = inds,
            .act_out = act_fc,
        });
        enc.memoryBarrierBuffers();
        _ = try dispatch.encodeQ4G64MoeDecodeS2SumSharedFc(ctx.dev, &ctx.pipelines, &enc, .{
            .act_in = act_fc,
            .w_q = w_dn,
            .scales = sc_dn,
            .biases = bi_dn,
            .inds = inds,
            .scores = scores,
            .sh_down = sh_down,
            .sg_logit = sg_logit,
            .y_out = y_fc,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(base_count + 2, ctx.pipelines.count());
    try std.testing.expectEqualSlices(u16, act_base.hostSlice(u16).?, act_fc.hostSlice(u16).?);
    try std.testing.expectEqualSlices(u16, y_base.hostSlice(u16).?, y_fc.hostSlice(u16).?);
}
