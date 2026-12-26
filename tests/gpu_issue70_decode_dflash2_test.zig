// SPDX-License-Identifier: Apache-2.0
//! Issue #70 GPU Parity Test:
//! Fused `encodeDflash2DynConvRmsNorm` (`Dflash2DynConvRmsNormCore`) is 0-ULP bit-exact with
//! unfused `turbonax_dflash2.encodeDynConvWithPso(stage=1)` + `qs.ops.rmsNorm(..., .mlx)`
//! across `q_len in {2, 4, 8}` (`H=2048, KS=4, GS=128`).

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");
const turbonax_dflash2 = @import("turbonax_dflash2");

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| v.* = qs.f32ToBf16((r.float(f32) * 2.0 - 1.0) * scale);
}

test "qwen4 #70 GPU: fused Dflash2DynConvRmsNorm matches unfused stage-1 DynConv + rmsNorm 0-ULP" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const h: i32 = @intCast(turbonax_dflash2.graphs.SUPPORTED_HIDDEN);
    const ks: u32 = turbonax_dflash2.graphs.SUPPORTED_CONV_KS;
    const gs: u32 = turbonax_dflash2.graphs.SUPPORTED_CONV_GS;
    const g_cnt: i32 = @intCast(turbonax_dflash2.graphs.SUPPORTED_CONV_GROUPS);
    const eps: f32 = 1e-6;

    for ([_]u32{ 2, 4, 8 }) |q_len| {
        try arena.reset();
        const m: i32 = @intCast(q_len);
        const x_in = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const res = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const base_w = try arena.allocTensor(&.{ @intCast(2 * ks), h }, .bfloat16);
        const dyn_flat = try arena.allocTensor(&.{ m, @intCast(2 * ks * @as(u32, @intCast(g_cnt))) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{h}, .bfloat16);

        fillBf16(x_in.hostSlice(u16).?, 0x7001_0000 + q_len, 0.5);
        fillBf16(res.hostSlice(u16).?, 0x7002_0000 + q_len, 0.7);
        fillBf16(base_w.hostSlice(u16).?, 0x7003_0000 + q_len, 0.3);
        fillBf16(dyn_flat.hostSlice(u16).?, 0x7004_0000 + q_len, 0.2);
        fillBf16(norm_w.hostSlice(u16).?, 0x7005_0000 + q_len, 1.0);

        const ref_res = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const ref_norm = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const fus_res = try arena.allocTensor(&.{ m, h }, .bfloat16);
        const fus_norm = try arena.allocTensor(&.{ m, h }, .bfloat16);
        @memset(ref_res.hostSlice(u16).?, 0xDEAD);
        @memset(ref_norm.hostSlice(u16).?, 0xDEAD);
        @memset(fus_res.hostSlice(u16).?, 0xBEEF);
        @memset(fus_norm.hostSlice(u16).?, 0xBEEF);

        const conv_s1_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, try turbonax_dflash2.dynConvBundleFor(1, q_len));
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();

        // Unfused reference: turbonax_dflash2 stage-1 DynConv -> barrier -> qs.ops.rmsNorm(.mlx)
        try turbonax_dflash2.encodeDynConvWithPso(
            &enc,
            conv_s1_pso,
            .{ .l_len = q_len, .lb_len = q_len, .stage = 1 },
            x_in,
            dyn_flat,
            base_w,
            res,
            ref_res,
        );
        enc.memoryBarrierBuffers();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, ref_res, norm_w, ref_norm, eps, .mlx);

        // Fused single-dispatch KGDAG: Dflash2DynConvRmsNormCore
        _ = try qwen4_model.dispatch.encodeDflash2DynConvRmsNorm(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .base_w = base_w,
            .dyn_flat = dyn_flat,
            .res = res,
            .norm_w = norm_w,
            .res_out = fus_res,
            .norm_out = fus_norm,
        }, .{
            .b_dim = 1,
            .lb_dim = q_len,
            .h_dim = @intCast(h),
            .ks_dim = ks,
            .gs_dim = gs,
            .eps = eps,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, ref_res.hostSlice(u16).?, fus_res.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, ref_norm.hostSlice(u16).?, fus_norm.hostSlice(u16).?);
    }
    std.debug.print("[issue70-dflash2] Dflash2DynConvRmsNormCore PASS (0-ULP across q_len=2/4/8)\n", .{});
}
