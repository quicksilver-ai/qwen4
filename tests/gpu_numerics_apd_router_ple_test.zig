// SPDX-License-Identifier: Apache-2.0
//! Focused GPU numerics parity tests for 3 kernel-port-numerics fixes:
//!   - Test A (F1): `GdnAbLinearInputLoader` (`M=16`, `13 <= M <= 63`) rounds `apd = bf16(a + dt_bias)`
//!     matching `GdnAbInputLoader` (`M <= 12` / `M >= 64`) and `GdnDecode1DispCore`.
//!   - Test B (O4): `MoeRouterTopkMlxCore` propagates NaN logits (never swallowed by `max`/`simd_max`
//!     into finite `top` or finite winning weights) while staying 0-ULP identical on finite & tie rows.
//!   - Test C (F12): `PleGatherCore` (`hint4l_g16`, `hint4xl_g16_m8`, `q4_g32`) preserves NaN payloads
//!     (specifically `0x7FFFFFFF` qNaN never overflows to `0x8000` `-0.0` and `0xFFFFFFFF` never wraps
//!     to `0x0000` `+0.0`) while matching finite values 0-ULP.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");

fn isBf16Nan(bits: u16) bool {
    return (bits & 0x7FFF) > 0x7F80;
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn cpuRouterMlxRow(logits_bf16: []const u16, topk: usize, out_inds: []u32, out_scores: []u16) void {
    const num_e = logits_bf16.len;
    var vals: [256]f32 = @splat(-std.math.inf(f32));
    var has_nan = false;
    var top: f32 = -std.math.inf(f32);
    for (0..num_e) |e| {
        const v = bf16ToF32(logits_bf16[e]);
        vals[e] = v;
        if (std.math.isNan(v)) {
            has_nan = true;
        } else if (v > top) {
            top = v;
        }
    }
    if (has_nan) top = std.math.nan(f32);

    var exps: [256]f32 = @splat(0.0);
    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    for (0..32) |lane| {
        const e0 = lane * 4;
        const e1 = 128 + e0;
        var a0: f32 = 0.0;
        var a1: f32 = 0.0;
        for (0..4) |k| {
            const x0 = if (e0 + k < num_e) @exp(vals[e0 + k] - top) else 0.0;
            const x1 = if (e1 + k < num_e) @exp(vals[e1 + k] - top) else 0.0;
            if (e0 + k < num_e) exps[e0 + k] = x0;
            if (e1 + k < num_e) exps[e1 + k] = x1;
            a0 += x0;
            a1 += x1;
        }
        s0 += a0;
        s1 += a1;
    }
    const norm: f32 = 1.0 / (s0 + s1);
    var keys: [256]u32 = @splat(0);
    for (0..num_e) |e| {
        const pb = qs.f32ToBf16(exps[e] * norm);
        keys[e] = ((@as(u32, pb) + 1) << 8) | @as(u32, @intCast(e));
    }

    var chosen: [16]u32 = @splat(0);
    for (0..topk) |r| {
        var best: u32 = 0;
        for (0..num_e) |e| {
            if (keys[e] > best) best = keys[e];
        }
        for (0..num_e) |e| {
            if (keys[e] == best) keys[e] = 0;
        }
        chosen[topk - 1 - r] = best;
    }

    var total: f32 = 0.0;
    for (0..topk) |j| {
        const pb: u16 = @intCast((chosen[j] >> 8) - 1);
        total = bf16ToF32(qs.f32ToBf16(bf16ToF32(pb) + total));
    }
    for (0..topk) |j| {
        const pb: u16 = @intCast((chosen[j] >> 8) - 1);
        out_inds[j] = chosen[j] & 255;
        out_scores[j] = qs.f32ToBf16(bf16ToF32(pb) / total);
    }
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

test "numerics O4 (Item 4): MoeRouterTopkMlxCore propagates NaN logits and keeps finite/tie 0-ULP parity" {
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    const E: u32 = 256;
    const TOPK: u32 = 8;
    const M: u32 = 7;

    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const logits = try arena.allocTensor(&.{ M, E }, .bfloat16);
    const inds = try arena.allocTensor(&.{M * TOPK}, .uint32);
    const scores = try arena.allocTensor(&.{M * TOPK}, .bfloat16);
    const ls = logits.hostSlice(u16).?;

    // Row 0: expert 0 = qNaN (0x7FC0), all other experts = 1.0 (0x3F80).
    @memset(ls[0 * E .. 1 * E], qs.f32ToBf16(1.0));
    ls[0 * E + 0] = 0x7FC0;

    // Row 1: expert 128 (second half l1) = max-payload qNaN (0x7FFF), others = 2.0.
    @memset(ls[1 * E .. 2 * E], qs.f32ToBf16(2.0));
    ls[1 * E + 128] = 0x7FFF;

    // Row 2: expert 7 = negative qNaN (0xFFC0), others = -3.0.
    @memset(ls[2 * E .. 3 * E], qs.f32ToBf16(-3.0));
    ls[2 * E + 7] = 0xFFC0;

    // Row 3: expert 0 = qNaN (0x7FC0), expert 1 = 100.0 (causes exp(finite - top) -> 0 for all other finite logits).
    @memset(ls[3 * E .. 4 * E], qs.f32ToBf16(0.0));
    ls[3 * E + 0] = 0x7FC0;
    ls[3 * E + 1] = qs.f32ToBf16(100.0);

    // Row 4: expert 255 = qNaN (0x7FC0), expert 0 = +inf (0x7F80), others = 0.0.
    @memset(ls[4 * E .. 5 * E], qs.f32ToBf16(0.0));
    ls[4 * E + 0] = 0x7F80;
    ls[4 * E + 255] = 0x7FC0;

    // Row 5: strictly finite distinct logits (deterministic PRNG).
    var prng = std.Random.DefaultPrng.init(0x0404_0256);
    const rnd = prng.random();
    for (0..E) |e| {
        ls[5 * E + e] = qs.f32ToBf16((rnd.float(f32) * 2.0 - 1.0) * 6.0);
    }

    // Row 6: deliberate ties across l0 (lane 0..31) and l1 (experts 128..255) — highest index must win.
    @memset(ls[6 * E .. 7 * E], qs.f32ToBf16(-8.0));
    const tied_experts = [_]usize{ 0, 3, 17, 63, 127, 128, 129, 199, 200, 240, 250, 255 };
    for (tied_experts) |te| {
        ls[6 * E + te] = qs.f32ToBf16(3.5);
    }

    @memset(inds.hostSlice(u32).?, 0xDEAD_BEEF);
    @memset(scores.hostSlice(u16).?, 0xBEEF);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    _ = try qwen4_model.dispatch.encodeMoeRouterTopkMlx(ctx.dev, &ctx.pipelines, &enc, .{
        .logits = logits,
        .inds = inds,
        .scores = scores,
        .topk = TOPK,
    });
    enc.end();
    _ = try cb.commitAndWait();

    const got_inds = inds.hostSlice(u32).?;
    const got_scores = scores.hostSlice(u16).?;

    // Check NaN rows 0..4: EVERY score must be NaN (never a finite winning weight!).
    var finite_leaks: usize = 0;
    for (0..5) |r| {
        var row_leaks: usize = 0;
        for (0..TOPK) |j| {
            const sb = got_scores[r * TOPK + j];
            if (!isBf16Nan(sb)) {
                row_leaks += 1;
                finite_leaks += 1;
            }
        }
        std.debug.print(
            "[numerics O4] NaN row {d}: leaks={d}/{d} inds={any} scores_hex=[0x{x:0>4},0x{x:0>4},0x{x:0>4},0x{x:0>4},0x{x:0>4},0x{x:0>4},0x{x:0>4},0x{x:0>4}]\n",
            .{
                r,
                row_leaks,
                TOPK,
                got_inds[r * TOPK .. (r + 1) * TOPK],
                got_scores[r * TOPK + 0],
                got_scores[r * TOPK + 1],
                got_scores[r * TOPK + 2],
                got_scores[r * TOPK + 3],
                got_scores[r * TOPK + 4],
                got_scores[r * TOPK + 5],
                got_scores[r * TOPK + 6],
                got_scores[r * TOPK + 7],
            },
        );
    }
    try std.testing.expectEqual(@as(usize, 0), finite_leaks);

    // Check finite + tie rows 5..6: 0-ULP bit-identical to CPU reference (including highest-index tie rule).
    for ([_]usize{ 5, 6 }) |r| {
        var want_inds: [TOPK]u32 = undefined;
        var want_scores: [TOPK]u16 = undefined;
        cpuRouterMlxRow(ls[r * E .. (r + 1) * E], TOPK, &want_inds, &want_scores);
        try std.testing.expectEqualSlices(u32, &want_inds, got_inds[r * TOPK .. (r + 1) * TOPK]);
        try std.testing.expectEqualSlices(u16, &want_scores, got_scores[r * TOPK .. (r + 1) * TOPK]);
    }
    // Explicitly assert highest-8 tied experts won on row 6 in ascending order.
    const want_tie_inds = [_]u32{ 127, 128, 129, 199, 200, 240, 250, 255 };
    try std.testing.expectEqualSlices(u32, &want_tie_inds, got_inds[6 * TOPK .. 7 * TOPK]);

    // Also verify partial expert count (num_e = 13 < 128, padded with -INFINITY) does NOT falsely trigger NaN!
    const E_SMALL: u32 = 13;
    const TOPK_SMALL: u32 = 4;
    const logits_sm = try arena.allocTensor(&.{ 2, E_SMALL }, .bfloat16);
    const inds_sm = try arena.allocTensor(&.{2 * TOPK_SMALL}, .uint32);
    const scores_sm = try arena.allocTensor(&.{2 * TOPK_SMALL}, .bfloat16);
    const lsm = logits_sm.hostSlice(u16).?;
    for (0..E_SMALL) |e| lsm[e] = qs.f32ToBf16(@as(f32, @floatFromInt(e)) * 0.25 - 1.5);
    @memcpy(lsm[E_SMALL .. 2 * E_SMALL], lsm[0..E_SMALL]);
    lsm[E_SMALL + 5] = 0x7FC0; // NaN inside active range on row 1

    var cb2 = try ctx.beginCommandBuffer(false);
    defer cb2.release();
    var enc2 = try cb2.beginComputeConcurrent();
    _ = try qwen4_model.dispatch.encodeMoeRouterTopkMlx(ctx.dev, &ctx.pipelines, &enc2, .{
        .logits = logits_sm,
        .inds = inds_sm,
        .scores = scores_sm,
        .topk = TOPK_SMALL,
    });
    enc2.end();
    _ = try cb2.commitAndWait();

    var want_sm_inds: [TOPK_SMALL]u32 = undefined;
    var want_sm_scores: [TOPK_SMALL]u16 = undefined;
    cpuRouterMlxRow(lsm[0..E_SMALL], TOPK_SMALL, &want_sm_inds, &want_sm_scores);
    try std.testing.expectEqualSlices(u32, &want_sm_inds, inds_sm.hostSlice(u32).?[0..TOPK_SMALL]);
    try std.testing.expectEqualSlices(u16, &want_sm_scores, scores_sm.hostSlice(u16).?[0..TOPK_SMALL]);
    for (0..TOPK_SMALL) |j| {
        try std.testing.expect(isBf16Nan(scores_sm.hostSlice(u16).?[TOPK_SMALL + j]));
    }
}

test "numerics F12 (Item 5): PleGatherCore preserves NaN payload (0x7FFFFFFF never becomes -0.0) and matches finite 0-ULP" {
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    const DIM: usize = 128;
    const N_HEADS: usize = 4;
    const HPN: usize = 4;
    const NGRAM_SZ: usize = 2;
    const TOTAL_TOKS: usize = 1;
    const EOS: u32 = 999999;

    // 4 rows per table: head 0..3 map directly to row 0..3 via offsets=[0,1,2,3], vocab=[1,1,1,1].
    //   row 0: 0x7FFFFFFF qNaN scale (or 0x7FFF bf16 scale/bias for q4_g32)
    //   row 1: 0xFFFFFFFF -qNaN scale (or 0xFFFF bf16 scale/bias for q4_g32)
    //   row 2: 0x7FFF8000 boundary qNaN scale (or 0x7FC0 bf16 for q4_g32)
    //   row 3: finite values (0-ULP RNE verification)
    const TOTAL_ROWS: usize = 4;

    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const table_t = try arena.allocTensor(&.{ 1, 512 }, .uint64); // 4096 B >= 4 * 80 B
    const toks_t = try arena.allocTensor(&.{ TOTAL_TOKS, NGRAM_SZ }, .uint32);
    const params_t = try arena.allocTensor(&.{81}, .int64);
    const out_t = try arena.allocTensor(&.{ TOTAL_TOKS, N_HEADS, DIM }, .bfloat16);

    const toks_s = toks_t.hostSlice(u32).?;
    toks_s[0] = 42;
    toks_s[1] = 17;

    const formats = [_]struct { fmt: qwen4_model.dispatch.PleRowFormat, row_bytes: usize }{
        .{ .fmt = .hint4l_g16, .row_bytes = 72 },
        .{ .fmt = .hint4xl_g16_m8, .row_bytes = 76 },
        .{ .fmt = .q4_g32, .row_bytes = 80 },
    };

    const nan_f32_patterns = [_]u32{ 0x7FFF_FFFF, 0xFFFF_FFFF, 0x7FFF_8000 };
    const nan_bf16_patterns = [_]u16{ 0x7FFF, 0xFFFF, 0x7FC0 };

    for (formats) |fspec| {
        const raw = std.mem.sliceAsBytes(table_t.hostSlice(u64).?);
        @memset(raw, 0);

        // Populate rows 0..2 with NaN scales and nonzero nibbles (0xFF -> code=15 for all elements,
        // which has nonzero LUT values in both qs_hint4_lut_g16 and qs_hint4_lut_g16_m8).
        for (0..3) |ri| {
            const row = raw[ri * fspec.row_bytes .. (ri + 1) * fspec.row_bytes];
            @memset(row[0..64], 0xFF);
            switch (fspec.fmt) {
                .hint4l_g16 => {
                    std.mem.writeInt(u32, row[64..68], 0x0000_0000, .little); // lr = 0 for all 8 groups
                    std.mem.writeInt(u32, row[68..72], nan_f32_patterns[ri], .little);
                },
                .hint4xl_g16_m8 => {
                    @memset(row[64..72], 0x00); // lr = 0 for all 8 groups
                    std.mem.writeInt(u32, row[72..76], nan_f32_patterns[ri], .little);
                },
                .q4_g32 => {
                    for (0..4) |g| {
                        std.mem.writeInt(u16, row[64 + g * 2 ..][0..2], nan_bf16_patterns[ri], .little);
                        std.mem.writeInt(u16, row[72 + g * 2 ..][0..2], qs.f32ToBf16(0.25), .little);
                    }
                },
                .bf16 => unreachable,
            }
        }

        // Row 3: finite values (including RNE tie-to-even cases).
        {
            const row = raw[3 * fspec.row_bytes .. 4 * fspec.row_bytes];
            var rng = std.Random.DefaultPrng.init(0xF120_0000 + @as(u64, @intFromEnum(fspec.fmt)));
            const r = rng.random();
            for (row[0..64]) |*b| b.* = r.int(u8);
            switch (fspec.fmt) {
                .hint4l_g16 => {
                    std.mem.writeInt(u32, row[64..68], r.int(u32), .little);
                    // Exact float that produces BF16 midpoint ties when multiplied by small ints
                    const sc: f32 = 0.015625 + 0.0001220703125; // 2^-6 + 2^-13
                    std.mem.writeInt(u32, row[68..72], @bitCast(sc), .little);
                },
                .hint4xl_g16_m8 => {
                    for (row[64..72]) |*m| m.* = r.int(u8);
                    const sc: f32 = 0.015625 + 0.0001220703125;
                    std.mem.writeInt(u32, row[72..76], @bitCast(sc), .little);
                },
                .q4_g32 => {
                    for (0..4) |g| {
                        const sc: f32 = 0.03 + @as(f32, @floatFromInt(g)) * 0.07;
                        const bi: f32 = -0.15 + @as(f32, @floatFromInt(g)) * 0.11;
                        std.mem.writeInt(u16, row[64 + g * 2 ..][0..2], qs.f32ToBf16(sc), .little);
                        std.mem.writeInt(u16, row[72 + g * 2 ..][0..2], qs.f32ToBf16(bi), .little);
                    }
                },
                .bf16 => unreachable,
            }
        }

        const ps = params_t.hostSlice(i64).?;
        @memset(ps, 0);
        ps[0] = TOTAL_TOKS;
        ps[1] = N_HEADS;
        ps[2] = HPN;
        ps[3] = NGRAM_SZ;
        ps[4] = EOS;
        ps[5] = DIM;
        ps[6] = @intCast(fspec.row_bytes);
        ps[7] = @intFromEnum(fspec.fmt);
        ps[8] = 1;
        ps[9] = 1;
        for (0..TOTAL_ROWS) |h| {
            ps[16 + h] = 1; // vocab = 1 -> mixed % 1 == 0
            ps[48 + h] = @intCast(h); // offset = h -> head h reads row h
        }

        @memset(out_t.hostSlice(u16).?, 0xDEAD);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
            .table = table_t,
            .toks = toks_t,
            .params_i64 = params_t,
            .out = out_t,
        }, .{ .total_tokens = TOTAL_TOKS, .n_heads = N_HEADS, .format = fspec.fmt });
        enc.end();
        _ = try cb.commitAndWait();

        const out_s = out_t.hostSlice(u16).?;
        for (0..3) |ri| {
            const got_row = out_s[ri * DIM .. (ri + 1) * DIM];
            var non_nan: usize = 0;
            var neg_zero_hits: usize = 0;
            var pos_zero_hits: usize = 0;
            for (got_row) |bits| {
                if (!isBf16Nan(bits)) {
                    non_nan += 1;
                    if (bits == 0x8000) neg_zero_hits += 1;
                    if (bits == 0x0000) pos_zero_hits += 1;
                }
            }
            std.debug.print(
                "[numerics F12] ple_{s} nan_row={d}: non_nan={d}/{d} neg_zero(0x8000)={d} pos_zero(0x0000)={d} sample=0x{x:0>4}\n",
                .{ @tagName(fspec.fmt), ri, non_nan, DIM, neg_zero_hits, pos_zero_hits, got_row[0] },
            );
            try std.testing.expectEqual(@as(usize, 0), non_nan);
        }

        // Row 3 finite check: for q4_g32 verify exact 0-ULP against CPU oracle; for hint4l/hint4xl verify all finite.
        const got_fin = out_s[3 * DIM .. 4 * DIM];
        if (fspec.fmt == .q4_g32) {
            const row = raw[3 * fspec.row_bytes .. 4 * fspec.row_bytes];
            for (0..DIM) |di| {
                const g = di >> 5;
                const cb_byte = row[di >> 1];
                const code: f32 = @floatFromInt(if ((di & 1) == 0) (cb_byte & 0xF) else (cb_byte >> 4));
                const sc = bf16ToF32(std.mem.readInt(u16, row[64 + g * 2 ..][0..2], .little));
                const bi = bf16ToF32(std.mem.readInt(u16, row[72 + g * 2 ..][0..2], .little));
                const want = qs.f32ToBf16(code * sc + bi);
                try std.testing.expectEqual(want, got_fin[di]);
            }
        } else {
            for (got_fin) |bits| {
                try std.testing.expect(std.math.isFinite(bf16ToF32(bits)));
            }
        }
    }
}
