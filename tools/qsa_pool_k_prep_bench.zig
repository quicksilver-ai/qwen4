// SPDX-License-Identifier: Apache-2.0
//! Paired ABBA Metal 4.0 GPU microbenchmark & 0-ULP parity gate:
//! exact `QsaPoolKPrepCore` (1-dispatch KGDAG) vs exact 6-op stock chain
//! (`cast -> reduceAxis(.mean) -> cast -> rmsNorm(.fast_lossless) -> rope(.mlx) -> copyStrided`)
//! across all served Qwen4-35B-A3B Full-Attn prefill & decode block counts (`10` layers per CB).

const std = @import("std");
const qs = @import("quicksilver");
const qwen4_model = @import("qwen4_model");

const RATIO: u32 = 4;
const HD: u32 = 128;
const ROPE_DIMS: u32 = 64;
const NUM_FULL_LAYERS: u32 = 10;
const EPS: f32 = 1e-6;
const THETA: f32 = 10_000_000.0;
const WARMUPS: usize = 5;
const REPS: usize = 25;

fn medianSlice(vals: []f64) f64 {
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    const mid = vals.len / 2;
    return if (vals.len % 2 == 1) vals[mid] else 0.5 * (vals[mid - 1] + vals[mid]);
}

fn encodeSixOpChain(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    k_cat: qs.Tensor,
    norm_w: qs.Tensor,
    k_pool_dst: qs.Tensor,
    in_f32: qs.Tensor,
    mean_f32: qs.Tensor,
    mean_bf16: qs.Tensor,
    norm_bf16: qs.Tensor,
    rot_bf16: qs.Tensor,
    n_blocks: u32,
    nb_cached: u32,
) !void {
    var k_3d = try qs.Tensor.initContiguous(k_cat.mtlBuf(), k_cat.byteOffset(), k_cat.hostPtr(), &.{ @intCast(n_blocks), @intCast(RATIO), @intCast(HD) }, .bfloat16);
    k_3d.owner = k_cat.owner;
    try qs.ops.cast(dev, pcache, enc, k_3d, in_f32);
    enc.memoryBarrierBuffers();
    try qs.ops.reduceAxis(dev, pcache, enc, in_f32, mean_f32, 1, .mean, .mlx);
    enc.memoryBarrierBuffers();
    try qs.ops.cast(dev, pcache, enc, mean_f32, mean_bf16);
    enc.memoryBarrierBuffers();
    try qs.ops.rmsNorm(dev, pcache, enc, mean_bf16, norm_w, norm_bf16, EPS, .fast_lossless);
    enc.memoryBarrierBuffers();
    var norm_4d = try qs.Tensor.initContiguous(norm_bf16.mtlBuf(), norm_bf16.byteOffset(), norm_bf16.hostPtr(), &.{ 1, 1, @intCast(n_blocks), @intCast(HD) }, .bfloat16);
    norm_4d.owner = norm_bf16.owner;
    try qs.ops.rope(dev, pcache, enc, norm_4d, rot_bf16, ROPE_DIMS, false, THETA, @floatFromInt(RATIO), @intCast(nb_cached), .mlx);
    enc.memoryBarrierBuffers();
    const dst_off_b: usize = @as(usize, nb_cached) * HD * 2;
    const dst_adv = try k_pool_dst.advanceBytes(dst_off_b);
    var dst_2d = try qs.Tensor.initContiguous(dst_adv.mtlBuf(), dst_adv.byteOffset(), dst_adv.hostPtr(), &.{ @intCast(n_blocks), @intCast(HD) }, .bfloat16);
    dst_2d.owner = dst_adv.owner;
    var rot_2d = try qs.Tensor.initContiguous(rot_bf16.mtlBuf(), rot_bf16.byteOffset(), rot_bf16.hostPtr(), &.{ @intCast(n_blocks), @intCast(HD) }, .bfloat16);
    rot_2d.owner = rot_bf16.owner;
    try qs.ops.copyStrided(dev, pcache, enc, rot_2d, dst_2d);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    var parity_only = false;
    for (args[1..]) |a| {
        if (std.mem.eql(u8, a, "--parity-only")) parity_only = true;
    }

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const Cases = [_]struct { label: []const u8, m_tokens: u32, n_blocks: u32, nb_cached: u32 }{
        .{ .label = "dec_b1", .m_tokens = 4, .n_blocks = 1, .nb_cached = 512 },
        .{ .label = "m130", .m_tokens = 130, .n_blocks = 32, .nb_cached = 0 },
        .{ .label = "m562", .m_tokens = 562, .n_blocks = 140, .nb_cached = 0 },
        .{ .label = "m966", .m_tokens = 966, .n_blocks = 241, .nb_cached = 0 },
        .{ .label = "m1779", .m_tokens = 1779, .n_blocks = 444, .nb_cached = 0 },
        .{ .label = "m3401", .m_tokens = 3401, .n_blocks = 850, .nb_cached = 0 },
        .{ .label = "m17724", .m_tokens = 17724, .n_blocks = 4431, .nb_cached = 0 },
    };

    if (!parity_only) {
        std.debug.print(
            "=== QsaPoolKPrepCore (1-dispatch KGDAG) vs 6-op stock chain (10 Full-Attn layers/CB, ABBA x {d} reps) ===\n",
            .{REPS},
        );
        std.debug.print(
            "{s:<8} | {s:>8} | {s:>8} | {s:>14} | {s:>14} | {s:>14} | {s:>8} | {s:>6}\n",
            .{ "Case", "M_tok", "n_blocks", "6-op (us/10L)", "Fused (us/10L)", "Delta (us/10L)", "Speedup", "0-ULP" },
        );
        std.debug.print("----------------------------------------------------------------------------------------------------\n", .{});
    }

    var all_exact = true;
    var all_faster = true;

    for (Cases) |tc| {
        try arena.reset();
        const k_cat = try arena.allocTensor(&.{ @intCast(tc.n_blocks * RATIO), @intCast(HD) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
        const k_pool_ref = try arena.allocTensor(&.{ @intCast(tc.nb_cached + tc.n_blocks), @intCast(HD) }, .bfloat16);
        const k_pool_fus = try arena.allocTensor(&.{ @intCast(tc.nb_cached + tc.n_blocks), @intCast(HD) }, .bfloat16);
        const in_f32 = try arena.allocTensor(&.{ @intCast(tc.n_blocks), @intCast(RATIO), @intCast(HD) }, .float32);
        const mean_f32 = try arena.allocTensor(&.{ @intCast(tc.n_blocks), @intCast(HD) }, .float32);
        const mean_bf16 = try arena.allocTensor(&.{ @intCast(tc.n_blocks), @intCast(HD) }, .bfloat16);
        const norm_bf16 = try arena.allocTensor(&.{ @intCast(tc.n_blocks), @intCast(HD) }, .bfloat16);
        const rot_bf16 = try arena.allocTensor(&.{ 1, 1, @intCast(tc.n_blocks), @intCast(HD) }, .bfloat16);

        var prng = std.Random.DefaultPrng.init(0x95a0_beef ^ tc.n_blocks);
        const k_s = k_cat.hostSlice(u16).?;
        for (k_s) |*dst| {
            const fv: f32 = (prng.random().float(f32) - 0.5) * 4.0;
            dst.* = @truncate(@as(u32, @bitCast(fv)) >> 16);
        }
        // Plant exact adversarial rounding-grouping row in block 0.
        for (0..RATIO) |r| {
            const row = k_s[r * HD .. (r + 1) * HD];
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

        // 1. Exact 0-ULP parity check.
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try encodeSixOpChain(ctx.dev, &ctx.pipelines, &enc, k_cat, norm_w, k_pool_ref, in_f32, mean_f32, mean_bf16, norm_bf16, rot_bf16, tc.n_blocks, tc.nb_cached);
            _ = try qwen4_model.dispatch.encodeQsaPoolKPrep(ctx.dev, &ctx.pipelines, &enc, .{
                .k_cat = k_cat,
                .norm_w = norm_w,
                .k_pool = k_pool_fus,
                .n_blocks = tc.n_blocks,
                .ratio = RATIO,
                .nb_cached = tc.nb_cached,
                .rope_dims = ROPE_DIMS,
                .pos_base = 0,
                .eps = EPS,
                .rope_theta = THETA,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const ref_s = k_pool_ref.hostSlice(u16).?;
        const fus_s = k_pool_fus.hostSlice(u16).?;
        var bad: usize = 0;
        for (ref_s, fus_s) |rv, fv| {
            if (rv != fv) bad += 1;
        }
        if (bad != 0) all_exact = false;

        if (parity_only) {
            std.debug.print("PARITY {s:<8} n_blocks={d:4} bad_bits={d}\n", .{ tc.label, tc.n_blocks, bad });
            continue;
        }

        // 2. Warmup both arms.
        for (0..WARMUPS) |_| {
            for ([_]bool{ false, true }) |is_fused| {
                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                for (0..NUM_FULL_LAYERS) |_| {
                    if (is_fused) {
                        _ = try qwen4_model.dispatch.encodeQsaPoolKPrep(ctx.dev, &ctx.pipelines, &enc, .{
                            .k_cat = k_cat,
                            .norm_w = norm_w,
                            .k_pool = k_pool_fus,
                            .n_blocks = tc.n_blocks,
                            .ratio = RATIO,
                            .nb_cached = tc.nb_cached,
                            .rope_dims = ROPE_DIMS,
                            .pos_base = 0,
                            .eps = EPS,
                            .rope_theta = THETA,
                        });
                    } else {
                        try encodeSixOpChain(ctx.dev, &ctx.pipelines, &enc, k_cat, norm_w, k_pool_ref, in_f32, mean_f32, mean_bf16, norm_bf16, rot_bf16, tc.n_blocks, tc.nb_cached);
                    }
                    enc.memoryBarrierBuffers();
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
        }

        // 3. Paired ABBA timing (`A=6-op, B=fused, B=fused, A=6-op` x REPS -> 2*REPS samples each).
        var samples_6op: [REPS * 2]f64 = undefined;
        var samples_fus: [REPS * 2]f64 = undefined;
        const order = [_]bool{ false, true, true, false };
        var idx_6op: usize = 0;
        var idx_fus: usize = 0;
        for (0..REPS) |_| {
            for (order) |is_fused| {
                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                for (0..NUM_FULL_LAYERS) |_| {
                    if (is_fused) {
                        _ = try qwen4_model.dispatch.encodeQsaPoolKPrep(ctx.dev, &ctx.pipelines, &enc, .{
                            .k_cat = k_cat,
                            .norm_w = norm_w,
                            .k_pool = k_pool_fus,
                            .n_blocks = tc.n_blocks,
                            .ratio = RATIO,
                            .nb_cached = tc.nb_cached,
                            .rope_dims = ROPE_DIMS,
                            .pos_base = 0,
                            .eps = EPS,
                            .rope_theta = THETA,
                        });
                    } else {
                        try encodeSixOpChain(ctx.dev, &ctx.pipelines, &enc, k_cat, norm_w, k_pool_ref, in_f32, mean_f32, mean_bf16, norm_bf16, rot_bf16, tc.n_blocks, tc.nb_cached);
                    }
                    enc.memoryBarrierBuffers();
                }
                enc.end();
                const tm = try cb.commitAndWait();
                const us = tm.elapsedMs() * 1000.0;
                if (is_fused) {
                    samples_fus[idx_fus] = us;
                    idx_fus += 1;
                } else {
                    samples_6op[idx_6op] = us;
                    idx_6op += 1;
                }
            }
        }

        const med_6op = medianSlice(&samples_6op);
        const med_fus = medianSlice(&samples_fus);
        const delta_us = med_fus - med_6op;
        const speedup = if (med_fus > 0.0) med_6op / med_fus else 0.0;
        if (med_fus > med_6op) all_faster = false;
        std.debug.print(
            "{s:<8} | {d:>8} | {d:>8} | {d:>14.2} | {d:>14.2} | {d:>14.2} | {d:>7.2}x | {s:>6}\n",
            .{ tc.label, tc.m_tokens, tc.n_blocks, med_6op, med_fus, delta_us, speedup, if (bad == 0) "EXACT" else "FAIL" },
        );
    }

    if (!all_exact) return error.ParityMismatch;
    if (parity_only) {
        std.debug.print("POOL_K_PREP_PARITY_OK (7/7 shapes 0-ULP bit-exact incl. adversarial row)\n", .{});
    } else {
        std.debug.print("\nSUMMARY: parity=PASS (7/7 0-ULP) | fused_faster_all_sizes={}\n", .{all_faster});
    }
}
