// SPDX-License-Identifier: Apache-2.0
//! Focused GPU numerics parity test for GDN linear prefill `apd` BF16 rounding:
//!   - `GdnAbLinearInputLoader` (`M=16`, `13 <= M <= 63`) rounds `apd = bf16(a + dt_bias)`
//!     matching `GdnAbInputLoader` (`M <= 12` / `M >= 64`) and `GdnDecode1DispCore`.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4_model = @import("qwen4_model");

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "numerics F1 (Item 3): GdnAbLinearInputLoader (M=16) rounds apd to bf16 matching GdnAbInputLoader" {
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    const M: u32 = 16; // 13 <= M <= 63 HINT8 GDN prefill path
    const HV: u32 = 32;

    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    const ab = try arena.allocTensor(&.{ M, 64 }, .bfloat16);
    const ab_pre = try arena.allocTensor(&.{ M, 64 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{HV}, .float32);
    const dt_bias = try arena.allocTensor(&.{HV}, .bfloat16);
    const dt_zero = try arena.allocTensor(&.{HV}, .bfloat16);

    const g_lin = try arena.allocTensor(&.{ 1, M, HV }, .float32);
    const beta_lin = try arena.allocTensor(&.{ 1, M, HV }, .float32);
    const g_lin_pre = try arena.allocTensor(&.{ 1, M, HV }, .float32);
    const beta_lin_pre = try arena.allocTensor(&.{ 1, M, HV }, .float32);
    const g_log = try arena.allocTensor(&.{ 1, M, HV }, .float32);
    const beta_log = try arena.allocTensor(&.{ 1, M, HV }, .float32);
    const g_log_pre = try arena.allocTensor(&.{ 1, M, HV }, .float32);
    const beta_log_pre = try arena.allocTensor(&.{ 1, M, HV }, .float32);

    const a_log_s = a_log.hostSlice(f32).?;
    const dt_s = dt_bias.hostSlice(u16).?;
    const dt_zero_s = dt_zero.hostSlice(u16).?;
    @memset(dt_zero_s, 0);

    for (0..HV) |h| {
        a_log_s[h] = -3.0 + 0.08 * @as(f32, @floatFromInt(h));
        // Small exact BF16 dt_bias values chosen so a + dt_bias is NOT exact in BF16.
        dt_s[h] = switch (h % 4) {
            0 => qs.f32ToBf16(0.001953125), // 2^-9
            1 => qs.f32ToBf16(0.03125), // 2^-5
            2 => qs.f32ToBf16(0.0625), // 2^-4
            else => qs.f32ToBf16(-0.00390625), // -2^-8
        };
    }

    const ab_s = ab.hostSlice(u16).?;
    const ab_pre_s = ab_pre.hostSlice(u16).?;
    var prng = std.Random.DefaultPrng.init(0xF103_0016);
    const rnd = prng.random();
    var non_exact_count: usize = 0;

    for (0..M) |m| {
        for (0..HV) |h| {
            const a_bits: u16 = switch (m) {
                0 => qs.f32ToBf16(1.0), // mid regime: 1.0 + 2^-9 != bf16(1.0 + 2^-9)
                1 => qs.f32ToBf16(16.0), // mid regime: 16.0 + 2^-5 != bf16(16.0 + 2^-5)
                2 => qs.f32ToBf16(24.0), // clamp regime (apd > 20): 24.0 + 2^-4 != bf16(24.0 + 2^-4)
                3 => qs.f32ToBf16(-24.0), // low regime (apd < -20): -24.0 + 2^-4 != bf16(...)
                else => qs.f32ToBf16((rnd.float(f32) * 2.0 - 1.0) * 8.0),
            };
            const b_bits: u16 = qs.f32ToBf16((rnd.float(f32) * 2.0 - 1.0) * 4.0);
            ab_s[m * 64 + h] = a_bits;
            ab_s[m * 64 + 32 + h] = b_bits;

            const sum_f32: f32 = bf16ToF32(a_bits) + bf16ToF32(dt_s[h]);
            const sum_bf16: u16 = qs.f32ToBf16(sum_f32);
            if (@as(u32, @bitCast(sum_f32)) != @as(u32, @bitCast(bf16ToF32(sum_bf16)))) {
                non_exact_count += 1;
            }
            ab_pre_s[m * 64 + h] = sum_bf16;
            ab_pre_s[m * 64 + 32 + h] = b_bits;
        }
    }
    try std.testing.expect(non_exact_count >= 256);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    _ = try qwen4_model.dispatch.encodeGdnDecayBetaLinear(ctx.dev, &ctx.pipelines, &enc, .{
        .a_in = ab,
        .b_in = ab,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .g_out = g_lin,
        .beta_out = beta_lin,
        .m_rows = M,
        .hv = HV,
        .a_stride = 64,
        .b_stride = 64,
        .b_off = 32,
    });
    _ = try qwen4_model.dispatch.encodeGdnDecayBetaLinear(ctx.dev, &ctx.pipelines, &enc, .{
        .a_in = ab_pre,
        .b_in = ab_pre,
        .a_log = a_log,
        .dt_bias = dt_zero,
        .g_out = g_lin_pre,
        .beta_out = beta_lin_pre,
        .m_rows = M,
        .hv = HV,
        .a_stride = 64,
        .b_stride = 64,
        .b_off = 32,
    });
    _ = try qwen4_model.dispatch.encodeGdnDecayBeta(ctx.dev, &ctx.pipelines, &enc, .{
        .a_in = ab,
        .b_in = ab,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .g_out = g_log,
        .beta_out = beta_log,
        .m_rows = M,
        .hv = HV,
        .a_stride = 64,
        .b_stride = 64,
        .b_off = 32,
    });
    _ = try qwen4_model.dispatch.encodeGdnDecayBeta(ctx.dev, &ctx.pipelines, &enc, .{
        .a_in = ab_pre,
        .b_in = ab_pre,
        .a_log = a_log,
        .dt_bias = dt_zero,
        .g_out = g_log_pre,
        .beta_out = beta_log_pre,
        .m_rows = M,
        .hv = HV,
        .a_stride = 64,
        .b_stride = 64,
        .b_off = 32,
    });
    enc.end();
    _ = try cb.commitAndWait();

    // 1. Control: GdnAbInputLoader already rounds apd to bf16 (0-ULP).
    var log_diffs: usize = 0;
    for (g_log.hostSlice(u32).?, g_log_pre.hostSlice(u32).?) |a, b| {
        if (a != b) log_diffs += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), log_diffs);

    // 2. Target: GdnAbLinearInputLoader MUST also round apd to bf16 (0-ULP bit-identical).
    var lin_diffs: usize = 0;
    var first_m: usize = 0;
    var first_h: usize = 0;
    var first_got: u32 = 0;
    var first_want: u32 = 0;
    const gl = g_lin.hostSlice(u32).?;
    const glp = g_lin_pre.hostSlice(u32).?;
    for (0..M) |m| {
        for (0..HV) |h| {
            const idx = m * HV + h;
            if (gl[idx] != glp[idx]) {
                if (lin_diffs == 0) {
                    first_m = m;
                    first_h = h;
                    first_got = gl[idx];
                    first_want = glp[idx];
                }
                lin_diffs += 1;
            }
        }
    }
    std.debug.print(
        "[numerics F1] GdnAbLinearInputLoader M={d} non_exact={d}: g_lin_diffs={d} (first m={d} h={d} got=0x{x:0>8} want=0x{x:0>8})\n",
        .{ M, non_exact_count, lin_diffs, first_m, first_h, first_got, first_want },
    );
    try std.testing.expectEqual(@as(usize, 0), lin_diffs);

    // 3. Row 2 (apd > 20, both loaders clamp softplus(apd) = apd): exp(g_log) matches g_lin.
    const g_log_f = g_log.hostSlice(f32).?;
    const g_lin_f = g_lin.hostSlice(f32).?;
    for (0..HV) |h| {
        const exp_log: f32 = @exp(g_log_f[2 * HV + h]);
        const got_lin: f32 = g_lin_f[2 * HV + h];
        const ulp: u32 = @intCast(@abs(@as(i64, @as(u32, @bitCast(exp_log))) - @as(i64, @as(u32, @bitCast(got_lin)))));
        try std.testing.expect(ulp <= 1);
    }

    // 4. Beta outputs are bit-identical between GdnAbInputLoader and GdnAbLinearInputLoader.
    try std.testing.expectEqualSlices(u32, beta_log.hostSlice(u32).?, beta_lin.hostSlice(u32).?);
}
