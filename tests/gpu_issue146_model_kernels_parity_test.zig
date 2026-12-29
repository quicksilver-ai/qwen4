// SPDX-License-Identifier: Apache-2.0
//! Issue #146 GPU parity tests for `groups/qwen4_model/kernels/*.qkh.hpp`:
//!   1. `PleGateSigCore` (`ple_gate_sig.qkh.hpp`) — Rule F8 exact MLX `Sigmoid<bfloat>` parity
//!      across all 65,536 BF16 bit patterns (including NaN, +/-Inf, +/-0, subnormals) against
//!      stock MLX v0.33.0 `Sigmoid<bfloat>` (`quickmlx.mlx.stock_unary.encodeUnary`).
//!   2. `PleGatherCore` / `PleDecodeQ4G32Store` (`ple_gather.qkh.hpp`) — Rule F12 NaN safety
//!      (no `0x7FFFFFFF -> 0x8000` `-0.0` overflow) + 0-ULP finite parity across pow2 (`nh=16, hpn=8`),
//!      non-pow2 (`nh=6, hpn=3`), and non-128 `dim=64` shapes on both host and device paths.
//!   3. `DenseSdpaTreeD256Core` (`dense_sdpa_tree.qkh.hpp`) — Rule O4 NaN propagation across
//!      `q`, `k_hist`, `k_cand`, and `v_hist`/`v_cand` (including tree branch isolation) +
//!      0-ULP bit-exact parity vs sequential `M=1` `qs.ops.sdpa(..., .mlx)`.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const quickmlx = @import("quickmlx");
const qwen4_model = @import("qwen4_model");

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn isBf16Nan(bits: u16) bool {
    return (bits & 0x7FFF) > 0x7F80;
}

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn fillRandBf16(t: qs.Tensor, state: *u64, lo: f32, hi: f32) void {
    for (t.hostSlice(u16).?) |*dst| {
        const u: f32 = @as(f32, @floatFromInt(splitmix64(state) >> 40)) / 16777216.0;
        dst.* = qs.f32ToBf16(lo + (hi - lo) * u);
    }
}

fn makeView(t: qs.Tensor, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
    var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), dims, dtype);
    v.owner = t.owner;
    return v;
}

/// GPU-FTZ-exact `g_signed` stage of `PleGateSigCore` (matching Apple Silicon FP32 ALU FTZ).
fn computePleGateGSignedBits(in_bits: u16, inv_sqrt_h: f32) u16 {
    if (isBf16Nan(in_bits) or std.math.isNan(inv_sqrt_h)) return 0x7FC0;
    const in_f = bf16ToF32(in_bits);
    // Apple Silicon Metal FP32 ALU flushes subnormal inputs and outputs to +/-0.0.
    const in_ftz: f32 = if ((in_bits & 0x7F80) == 0) @as(f32, @bitCast(@as(u32, in_bits & 0x8000) << 16)) else in_f;
    const prod = in_ftz * inv_sqrt_h;
    const prod_u: u32 = @bitCast(prod);
    const g_sc_bits: u16 = if ((prod_u & 0x7F80_0000) == 0)
        @intCast((prod_u >> 16) & 0x8000)
    else
        qs.f32ToBf16(prod);
    if (isBf16Nan(g_sc_bits)) return 0x7FC0;
    const g_sc = bf16ToF32(g_sc_bits);
    const g_floor = bf16ToF32(qs.f32ToBf16(1e-6));
    const g_max = @max(@abs(g_sc), g_floor);
    const g_sqrt = bf16ToF32(qs.f32ToBf16(@sqrt(g_max)));
    const g_sign: f32 = if (g_sc > 0.0) 1.0 else if (g_sc < 0.0) -1.0 else 0.0;
    return qs.f32ToBf16(g_sqrt * g_sign);
}

test "issue #146 item 1: PleGateSigCore matches stock MLX Sigmoid<bfloat> 0/65536 across all BF16 bit patterns" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const N: usize = 65536;
    const gate_sum = try arena.allocTensor(&.{@intCast(N)}, .bfloat16);
    const g_sig_out = try arena.allocTensor(&.{@intCast(N)}, .bfloat16);
    const g_signed_t = try arena.allocTensor(&.{@intCast(N)}, .bfloat16);
    const stock_sig_out = try arena.allocTensor(&.{@intCast(N)}, .bfloat16);

    const in_s = gate_sum.hostSlice(u16).?;
    const gs_s = g_signed_t.hostSlice(u16).?;
    for (0..N) |raw| {
        const u: u16 = @intCast(raw);
        in_s[raw] = u;
        gs_s[raw] = computePleGateGSignedBits(u, 1.0);
    }
    @memset(g_sig_out.hostSlice(u16).?, 0xDEAD);
    @memset(stock_sig_out.hostSlice(u16).?, 0xBEEF);

    const shape1 = [_]i32{@intCast(N)};
    const strides1 = [_]i64{1};
    const unary_plan = try quickmlx.mlx.stock_unary.planUnary(.Sigmoid, .bfloat16, &shape1, &strides1, N, N, true);

    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodePleGateSig(ctx.dev, &ctx.pipelines, &enc, .{
            .gate_sum = gate_sum,
            .g_sig_out = g_sig_out,
            .inv_sqrt_h = 1.0,
        });
        try quickmlx.mlx.stock_unary.encodeUnary(&ctx, &enc, g_signed_t, stock_sig_out, &unary_plan);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const got_s = g_sig_out.hostSlice(u16).?;
    const ref_s = stock_sig_out.hostSlice(u16).?;
    var finite_diffs: usize = 0;
    var nan_failures: usize = 0;
    var first_diff_in: u16 = 0;
    var first_diff_got: u16 = 0;
    var first_diff_ref: u16 = 0;
    for (0..N) |raw| {
        const u: u16 = @intCast(raw);
        if (isBf16Nan(u)) {
            if (!isBf16Nan(got_s[raw])) nan_failures += 1;
        } else if (got_s[raw] != ref_s[raw]) {
            if (finite_diffs == 0) {
                first_diff_in = u;
                first_diff_got = got_s[raw];
                first_diff_ref = ref_s[raw];
            }
            finite_diffs += 1;
        }
    }
    std.debug.print(
        "[issue #146 PleGateSigCore vs stock MLX Sigmoid<bfloat>] all 65536 BF16: finite_diffs={d} nan_failures={d} (first: in=0x{x:0>4} got=0x{x:0>4} ref=0x{x:0>4})\n",
        .{ finite_diffs, nan_failures, first_diff_in, first_diff_got, first_diff_ref },
    );
    try std.testing.expectEqual(@as(usize, 0), nan_failures);
    try std.testing.expectEqual(@as(usize, 0), finite_diffs);

    // Also test realistic inv_sqrt_h = 1 / sqrt(2048) across all 65,536 BF16 inputs.
    const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, 2048.0));
    for (0..N) |raw| {
        gs_s[raw] = computePleGateGSignedBits(@intCast(raw), inv_sqrt_h);
    }
    @memset(g_sig_out.hostSlice(u16).?, 0xDEAD);
    @memset(stock_sig_out.hostSlice(u16).?, 0xBEEF);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodePleGateSig(ctx.dev, &ctx.pipelines, &enc, .{
            .gate_sum = gate_sum,
            .g_sig_out = g_sig_out,
            .inv_sqrt_h = inv_sqrt_h,
        });
        try quickmlx.mlx.stock_unary.encodeUnary(&ctx, &enc, g_signed_t, stock_sig_out, &unary_plan);
        enc.end();
        _ = try cb.commitAndWait();
    }
    var scaled_diffs: usize = 0;
    for (0..N) |raw| {
        const u: u16 = @intCast(raw);
        if (isBf16Nan(u)) {
            try std.testing.expect(isBf16Nan(got_s[raw]));
        } else if (got_s[raw] != ref_s[raw]) {
            scaled_diffs += 1;
        }
    }
    std.debug.print("[issue #146 PleGateSigCore inv_sqrt_h=1/sqrt(2048)] all 65536 BF16: scaled_diffs={d}\n", .{scaled_diffs});
    try std.testing.expectEqual(@as(usize, 0), scaled_diffs);
}

test "issue #146 item 2: PleDecodeQ4G32Store + PleGatherCore F12 NaN safety and 0-ULP finite parity" {
    // Host-side RED-first proof of the old manual BF16 RNE overflow bug (Rule F12):
    // `(u + 0x7FFF + ((u >> 16) & 1)) >> 16` wraps FP32 quiet NaN `0x7FFFFFFF` to `0x8000` (`-0.0`)!
    {
        const u_max_qnan: u32 = 0x7FFF_FFFF;
        const old_manual_rne: u16 = @truncate((u_max_qnan +% 0x7FFF +% ((u_max_qnan >> 16) & 1)) >> 16);
        try std.testing.expectEqual(@as(u16, 0x8000), old_manual_rne); // proves old formula produced -0.0!
        try std.testing.expect(!isBf16Nan(old_manual_rne));
        const fixed_bf16 = qs.f32ToBf16(@bitCast(u_max_qnan));
        try std.testing.expect(isBf16Nan(fixed_bf16));
    }

    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // Part A: NaN safety across Q4-G32 (quiet/signaling NaN scales/biases + 0*Inf + Inf-Inf)
    // and HINT4L/HINT4XL (FP32 quiet NaN 0x7FFFFFFF / 0x7FC00001 scales).
    {
        const n_heads: u32 = 16;
        const hpn: u32 = 8;
        const ngram_sz: u32 = 3;
        const dim: u32 = 128;
        const total_toks: u32 = 1;
        const row_bytes: u32 = 80;

        // Allocate table with 16 rows (one per head, offset h, vocab 1).
        const table_t = try arena.allocTensor(&.{ 1, 512 }, .uint64); // 4096 B >= 16*80
        const toks_t = try arena.allocTensor(&.{ total_toks, ngram_sz }, .uint32);
        const params_t = try arena.allocTensor(&.{81}, .int64);
        const out_t = try arena.allocTensor(&.{ total_toks * n_heads, dim }, .bfloat16);

        const raw = std.mem.sliceAsBytes(table_t.hostSlice(u64).?);
        @memset(raw, 0);
        // Row 0..5: NaN stress cases in Q4-G32.
        const nan_scales = [_]u16{ 0x7FFF, 0x7FC0, 0x7F81, 0xFFFF, 0x7F80, 0x7F80 };
        const nan_biases = [_]u16{ 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0xFF80 };
        for (0..6) |r_idx| {
            const row = raw[r_idx * row_bytes .. (r_idx + 1) * row_bytes];
            // Row 4: code = 0 with sc = +Inf -> 0 * Inf = NaN.
            // Row 5: code = 1 with sc = +Inf, bi = -Inf -> Inf + (-Inf) = NaN.
            const fill_byte: u8 = if (r_idx == 4) 0x00 else 0x11;
            @memset(row[0..64], fill_byte);
            for (0..4) |g| {
                std.mem.writeInt(u16, row[64 + g * 2 ..][0..2], nan_scales[r_idx], .little);
                std.mem.writeInt(u16, row[72 + g * 2 ..][0..2], nan_biases[r_idx], .little);
            }
        }
        // Rows 6..15: finite patterns
        var seed: u64 = 0x146_0002;
        for (6..n_heads) |r_idx| {
            const row = raw[r_idx * row_bytes .. (r_idx + 1) * row_bytes];
            for (row[0..64]) |*b| b.* = @truncate(splitmix64(&seed));
            for (0..4) |g| {
                const sc: f32 = (@as(f32, @floatFromInt(splitmix64(&seed) >> 40)) / 16777216.0) * 0.5 - 0.25;
                const bi: f32 = (@as(f32, @floatFromInt(splitmix64(&seed) >> 40)) / 16777216.0) * 0.5 - 0.25;
                std.mem.writeInt(u16, row[64 + g * 2 ..][0..2], qs.f32ToBf16(sc), .little);
                std.mem.writeInt(u16, row[72 + g * 2 ..][0..2], qs.f32ToBf16(bi), .little);
            }
        }

        @memset(toks_t.hostSlice(u32).?, 1);
        const ps = params_t.hostSlice(i64).?;
        @memset(ps, 0);
        ps[0] = total_toks;
        ps[1] = n_heads;
        ps[2] = hpn;
        ps[3] = ngram_sz;
        ps[4] = 2; // eos
        ps[5] = dim;
        ps[6] = row_bytes;
        ps[7] = @intFromEnum(qwen4_model.dispatch.PleRowFormat.q4_g32);
        ps[8] = 1;
        ps[9] = 3;
        ps[10] = 5;
        for (0..n_heads) |h| {
            ps[16 + h] = 1; // vocab = 1 -> r = 0
            ps[48 + h] = @intCast(h); // row_id = h
        }

        @memset(out_t.hostSlice(u16).?, 0x3F80);
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
                .table = table_t,
                .toks = toks_t,
                .params_i64 = params_t,
                .out = out_t,
            }, .{ .total_tokens = total_toks, .n_heads = n_heads, .dim = dim, .ngram_sz = ngram_sz, .format = .q4_g32 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const out_s = out_t.hostSlice(u16).?;
        for (0..6) |r_idx| {
            for (0..dim) |di| {
                const got = out_s[r_idx * dim + di];
                if (!isBf16Nan(got)) {
                    std.debug.print("[issue #146 PleDecodeQ4G32Store NaN FAIL] row={d} d={d} got=0x{x:0>4}\n", .{ r_idx, di, got });
                    return error.TestExpectedEqual;
                }
            }
        }
        // Finite rows 6..15 must match CPU 0-ULP.
        for (6..n_heads) |r_idx| {
            const row = raw[r_idx * row_bytes .. (r_idx + 1) * row_bytes];
            for (0..dim) |di| {
                const g = di >> 5;
                const cb_byte = row[di >> 1];
                const code: f32 = @floatFromInt(if ((di & 1) == 0) (cb_byte & 0xF) else (cb_byte >> 4));
                const sc = bf16ToF32(std.mem.readInt(u16, row[64 + g * 2 ..][0..2], .little));
                const bi = bf16ToF32(std.mem.readInt(u16, row[72 + g * 2 ..][0..2], .little));
                const want = qs.f32ToBf16(code * sc + bi);
                try std.testing.expectEqual(want, out_s[r_idx * dim + di]);
            }
        }

        // Also test HINT4L (72 B/row), HINT4XL (76 B/row), and HINT4v2 s16d16 (76 B/row) with FP32 quiet NaN 0x7FFFFFFF & 0x7FC00001!
        for ([_]struct { fmt: qwen4_model.dispatch.PleRowFormat, rb: u32, sc_off: usize }{
            .{ .fmt = .hint4l_g16, .rb = 72, .sc_off = 68 },
            .{ .fmt = .hint4xl_g16_m8, .rb = 76, .sc_off = 72 },
            .{ .fmt = .hint4v2_s16d16, .rb = 76, .sc_off = 72 },
        }) |spec| {
            @memset(raw, 0);
            const f32_nans = [_]u32{ 0x7FFF_FFFF, 0x7FC0_0001, 0xFFFF_FFFF, 0x7F80_0001 };
            for (0..f32_nans.len) |r_idx| {
                const row = raw[r_idx * spec.rb .. (r_idx + 1) * spec.rb];
                @memset(row[0..64], 0x11);
                std.mem.writeInt(u32, row[spec.sc_off..][0..4], f32_nans[r_idx], .little);
            }
            ps[6] = spec.rb;
            ps[7] = @intFromEnum(spec.fmt);
            @memset(out_t.hostSlice(u16).?, 0x3F80);
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
                .table = table_t,
                .toks = toks_t,
                .params_i64 = params_t,
                .out = out_t,
            }, .{ .total_tokens = total_toks, .n_heads = n_heads, .dim = dim, .ngram_sz = ngram_sz, .format = spec.fmt });
            enc.end();
            _ = try cb.commitAndWait();
            for (0..f32_nans.len) |r_idx| {
                for (0..dim) |di| {
                    const got = out_s[r_idx * dim + di];
                    if (!isBf16Nan(got)) {
                        std.debug.print("[issue #146 {s} FP32 NaN FAIL] sc=0x{x:0>8} d={d} got=0x{x:0>4}\n", .{ @tagName(spec.fmt), f32_nans[r_idx], di, got });
                        return error.TestExpectedEqual;
                    }
                }
            }
        }
    }

    // Part B: 0-ULP finite parity across pow2 (nh=16, hpn=8, dim=128), non-pow2 (nh=6, hpn=3, dim=128),
    // and tail dim (nh=16, hpn=8, dim=64) on both Host and Device paths!
    const Cases = [_]struct { b: u32, w: u32, nh: u32, hpn: u32, dim: u32, rb: u32 }{
        .{ .b = 3, .w = 4, .nh = 16, .hpn = 8, .dim = 128, .rb = 80 }, // served pow2 fast path
        .{ .b = 2, .w = 3, .nh = 6, .hpn = 3, .dim = 128, .rb = 80 }, // non-pow2 nh/hpn/w fallback
        .{ .b = 2, .w = 2, .nh = 16, .hpn = 8, .dim = 64, .rb = 80 }, // non-128 dim fallback
        .{ .b = 2, .w = 2, .nh = 16, .hpn = 8, .dim = 128, .rb = 84 }, // non-16B-aligned row_bytes fallback
    };
    var seed: u64 = 0x146_00B2;
    for (Cases) |tc| {
        try arena.reset();
        const total_toks = tc.b * tc.w;
        const ngram_sz: u32 = 3;
        const eos: u32 = 99;
        const vocab_per_h: usize = 17;
        const total_rows: usize = @as(usize, tc.nh) * vocab_per_h;
        const pages = (total_rows * tc.rb + 4095) / 4096;

        const table_t = try arena.allocTensor(&.{ @intCast(pages), 512 }, .uint64);
        const toks_t = try arena.allocTensor(&.{ @intCast(total_toks), @intCast(ngram_sz) }, .uint32);
        const ids_2d_t = try arena.allocTensor(&.{ @intCast(tc.b), @intCast(tc.w) }, .int32);
        const prev_hist_t = try arena.allocTensor(&.{ @intCast(tc.b), @intCast(ngram_sz - 1) }, .uint32);
        const params_t = try arena.allocTensor(&.{81}, .int64);
        const out_host = try arena.allocTensor(&.{ @intCast(total_toks * tc.nh), @intCast(tc.dim) }, .bfloat16);
        const out_dev = try arena.allocTensor(&.{ @intCast(total_toks * tc.nh), @intCast(tc.dim) }, .bfloat16);

        const raw = std.mem.sliceAsBytes(table_t.hostSlice(u64).?);
        for (0..total_rows) |r_idx| {
            const row = raw[r_idx * tc.rb .. (r_idx + 1) * tc.rb];
            for (row[0..64]) |*byte| byte.* = @truncate(splitmix64(&seed));
            for (0..4) |g| {
                const sc: f32 = (@as(f32, @floatFromInt(splitmix64(&seed) >> 40)) / 16777216.0) * 2.0 - 1.0;
                const bi: f32 = (@as(f32, @floatFromInt(splitmix64(&seed) >> 40)) / 16777216.0) * 2.0 - 1.0;
                std.mem.writeInt(u16, row[64 + g * 2 ..][0..2], qs.f32ToBf16(sc), .little);
                std.mem.writeInt(u16, row[72 + g * 2 ..][0..2], qs.f32ToBf16(bi), .little);
            }
        }

        const ids_s = ids_2d_t.hostSlice(i32).?;
        const prev_s = prev_hist_t.hostSlice(u32).?;
        const toks_s = toks_t.hostSlice(u32).?;
        for (ids_s) |*v| v.* = @intCast((splitmix64(&seed) % 105) + 1);
        for (prev_s) |*v| v.* = @intCast((splitmix64(&seed) % 105) + 1);
        // Unpack toks_s matching PleDeviceIdsHashLoader semantics.
        for (0..tc.b) |bi| {
            for (0..tc.w) |ti| {
                const tf = bi * tc.w + ti;
                toks_s[tf * ngram_sz + 0] = @intCast(ids_s[bi * tc.w + ti]);
                for (1..ngram_sz) |pos| {
                    toks_s[tf * ngram_sz + pos] = if (ti >= pos)
                        @intCast(ids_s[bi * tc.w + ti - pos])
                    else
                        prev_s[bi * (ngram_sz - 1) + (ngram_sz - 1) + ti - pos];
                }
            }
        }

        const ps = params_t.hostSlice(i64).?;
        @memset(ps, 0);
        ps[0] = total_toks;
        ps[1] = tc.nh;
        ps[2] = tc.hpn;
        ps[3] = ngram_sz;
        ps[4] = eos;
        ps[5] = tc.dim;
        ps[6] = tc.rb;
        ps[7] = @intFromEnum(qwen4_model.dispatch.PleRowFormat.q4_g32);
        ps[8] = 6364136223846793005;
        ps[9] = 1442695040888963407;
        ps[10] = 2862933555777941757;
        for (0..tc.nh) |h| {
            ps[16 + h] = @intCast(vocab_per_h);
            ps[48 + h] = @intCast(h * vocab_per_h);
        }
        ps[80] = tc.w;

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
            .table = table_t,
            .toks = toks_t,
            .params_i64 = params_t,
            .out = out_host,
        }, .{ .total_tokens = total_toks, .n_heads = tc.nh, .dim = tc.dim, .ngram_sz = ngram_sz, .format = .q4_g32 });
        _ = try qwen4_model.dispatch.encodePleGatherDevice(ctx.dev, &ctx.pipelines, &enc, .{
            .table = table_t,
            .ids_2d = ids_2d_t,
            .prev_hist = prev_hist_t,
            .params_i64 = params_t,
            .out = out_dev,
        }, .{ .total_tokens = total_toks, .n_heads = tc.nh, .dim = tc.dim, .ngram_sz = ngram_sz, .w_len = tc.w, .format = .q4_g32 });
        enc.end();
        _ = try cb.commitAndWait();

        // Host vs Device 0-ULP
        try std.testing.expectEqualSlices(u16, out_host.hostSlice(u16).?, out_dev.hostSlice(u16).?);

        // Host vs CPU oracle 0-ULP
        const got_s = out_host.hostSlice(u16).?;
        for (0..total_toks) |tf| {
            for (0..tc.nh) |h| {
                var mixed: u64 = @as(u64, toks_s[tf * ngram_sz]) *% @as(u64, @bitCast(ps[8]));
                var cut = false;
                const order: usize = 2 + h / tc.hpn;
                for (1..order) |pos| {
                    const ptok = toks_s[tf * ngram_sz + pos];
                    cut = cut or (ptok == eos);
                    const eff: u32 = if (cut) eos else ptok;
                    mixed ^= @as(u64, eff) *% @as(u64, @bitCast(ps[8 + pos]));
                }
                const vocab = ps[16 + h];
                var rem: i64 = @rem(@as(i64, @bitCast(mixed)), vocab);
                if (rem < 0) rem += vocab;
                const row_id: usize = @intCast(rem + ps[48 + h]);
                const row = raw[row_id * tc.rb .. (row_id + 1) * tc.rb];
                for (0..tc.dim) |di| {
                    const g = di >> 5;
                    const cb_byte = row[di >> 1];
                    const code: f32 = @floatFromInt(if ((di & 1) == 0) (cb_byte & 0xF) else (cb_byte >> 4));
                    const sc = bf16ToF32(std.mem.readInt(u16, row[64 + g * 2 ..][0..2], .little));
                    const bi = bf16ToF32(std.mem.readInt(u16, row[72 + g * 2 ..][0..2], .little));
                    const want = qs.f32ToBf16(code * sc + bi);
                    try std.testing.expectEqual(want, got_s[(tf * tc.nh + h) * tc.dim + di]);
                }
            }
        }
    }
    std.debug.print("[issue #146 PleDecodeQ4G32Store + PleGatherCore] PASS: NaN safe + pow2/non-pow2/tail/unaligned 0-ULP\n", .{});
}

test "issue #146 item 3: DenseSdpaTreeD256Core O4 NaN propagation and 0-ULP finite parity" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    const HQ: usize = 16;
    const HKV: usize = 2;
    const HD: usize = 256;
    const SQ: usize = 8;
    const KV_CAP: usize = 272;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));

    var data_arena = try ctx.createArena(16 * 1024 * 1024);
    defer data_arena.deinit();
    var work_arena = try ctx.createArena(16 * 1024 * 1024);
    defer work_arena.deinit();

    const k_hist = try data_arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(KV_CAP), @intCast(HD) }, .bfloat16);
    const v_hist = try data_arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(KV_CAP), @intCast(HD) }, .bfloat16);
    const q_t = try data_arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(SQ), @intCast(HD) }, .bfloat16);
    const k_cand = try data_arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(SQ), @intCast(HD) }, .bfloat16);
    const v_cand = try data_arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(SQ), @intCast(HD) }, .bfloat16);
    const anc_t = try data_arena.allocTensor(&.{@intCast(SQ)}, .uint32);
    const out_t = try data_arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(SQ), @intCast(HD) }, .bfloat16);

    var seed: u64 = 0x146_D256;
    fillRandBf16(k_hist, &seed, -1.0, 1.0);
    fillRandBf16(v_hist, &seed, -1.0, 1.0);
    fillRandBf16(q_t, &seed, -1.0, 1.0);
    fillRandBf16(k_cand, &seed, -1.0, 1.0);
    fillRandBf16(v_cand, &seed, -1.0, 1.0);

    // Branching 8-node tree: parents {-1, 0, 0, 1, 1, 2, 3, 5}
    const tree8 = [_]u32{
        0b00000001, // 0: {0}
        0b00000011, // 1: {0,1}
        0b00000101, // 2: {0,2}
        0b00001011, // 3: {0,1,3}
        0b00010011, // 4: {0,1,4}
        0b00100101, // 5: {0,2,5}
        0b01001011, // 6: {0,1,3,6}
        0b10100101, // 7: {0,2,5,7}
    };
    @memcpy(anc_t.hostSlice(u32).?, &tree8);

    // 1. Finite 0-ULP parity vs M=1 qs.ops.sdpa(.mlx) at kv_pos = 0, 17, 65, 255
    for ([_]u32{ 0, 17, 65, 255 }) |kv_pos| {
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            const res = try qwen4_model.dispatch.encodeDenseSdpaTreeD256(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_t,
                .k_hist = k_hist,
                .v_hist = v_hist,
                .k_cand = k_cand,
                .v_cand = v_cand,
                .anc_masks = anc_t,
                .out = out_t,
                .kv_pos = kv_pos,
                .scale = scale,
            });
            try std.testing.expect(res.max_tg_threads >= 1024);
            enc.end();
            _ = try cb.commitAndWait();
        }

        try work_arena.reset();
        const q1 = try work_arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
        const out1 = try work_arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
        const k_mat = try work_arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_pos + SQ), @intCast(HD) }, .bfloat16);
        const v_mat = try work_arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_pos + SQ), @intCast(HD) }, .bfloat16);

        const kh_s = k_hist.hostSlice(u16).?;
        const vh_s = v_hist.hostSlice(u16).?;
        const kc_s = k_cand.hostSlice(u16).?;
        const vc_s = v_cand.hostSlice(u16).?;
        const q_s = q_t.hostSlice(u16).?;
        const got_s = out_t.hostSlice(u16).?;

        for (0..SQ) |sq| {
            var path: [SQ]usize = undefined;
            var depth: usize = 0;
            for (0..SQ) |j| {
                if (((tree8[sq] >> @intCast(j)) & 1) != 0) {
                    path[depth] = j;
                    depth += 1;
                }
            }
            const total_k: usize = @as(usize, kv_pos) + depth;
            const km_v = try makeView(k_mat, &.{ 1, @intCast(HKV), @intCast(total_k), @intCast(HD) }, .bfloat16);
            const vm_v = try makeView(v_mat, &.{ 1, @intCast(HKV), @intCast(total_k), @intCast(HD) }, .bfloat16);
            const km_s = km_v.hostSlice(u16).?;
            const vm_s = vm_v.hostSlice(u16).?;
            for (0..HKV) |h| {
                if (kv_pos > 0) {
                    @memcpy(km_s[h * total_k * HD ..][0 .. @as(usize, kv_pos) * HD], kh_s[h * KV_CAP * HD ..][0 .. @as(usize, kv_pos) * HD]);
                    @memcpy(vm_s[h * total_k * HD ..][0 .. @as(usize, kv_pos) * HD], vh_s[h * KV_CAP * HD ..][0 .. @as(usize, kv_pos) * HD]);
                }
                for (0..depth) |step| {
                    const cidx = path[step];
                    @memcpy(km_s[(h * total_k + kv_pos + step) * HD ..][0..HD], kc_s[(h * SQ + cidx) * HD ..][0..HD]);
                    @memcpy(vm_s[(h * total_k + kv_pos + step) * HD ..][0..HD], vc_s[(h * SQ + cidx) * HD ..][0..HD]);
                }
            }
            const q1_s = q1.hostSlice(u16).?;
            for (0..HQ) |h| {
                @memcpy(q1_s[h * HD .. (h + 1) * HD], q_s[(h * SQ + sq) * HD ..][0..HD]);
            }
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try qs_ops.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q1, km_v, vm_v, out1, scale, true, @intCast(total_k - 1), .mlx);
            enc.end();
            _ = try cb.commitAndWait();

            const ref_s = out1.hostSlice(u16).?;
            for (0..HQ) |h| {
                for (0..HD) |d| {
                    try std.testing.expectEqual(ref_s[h * HD + d], got_s[(h * SQ + sq) * HD + d]);
                }
            }
        }
    }

    // 2. O4 NaN propagation:
    // Case 2a: NaN in k_hist[hkv=0, k=0, d=3] with kv_pos=65 (sgi=0 sees NaN on k=0 then finite k=32,64;
    //          sgi=1..31 see only finite scores). All query heads in GQA group 0 (hq=0..7) MUST output NaN;
    //          GQA group 1 (hq=8..15) MUST remain finite!
    {
        const kh_s = k_hist.hostSlice(u16).?;
        const saved = kh_s[3];
        kh_s[3] = 0x7FC0; // +qNaN
        defer kh_s[3] = saved;

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeDenseSdpaTreeD256(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_t,
            .k_hist = k_hist,
            .v_hist = v_hist,
            .k_cand = k_cand,
            .v_cand = v_cand,
            .anc_masks = anc_t,
            .out = out_t,
            .kv_pos = 65,
            .scale = scale,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const got_s = out_t.hostSlice(u16).?;
        var g0_non_nan: usize = 0;
        var g1_nan: usize = 0;
        for (0..8) |h| {
            for (0..SQ * HD) |idx| {
                if (!isBf16Nan(got_s[h * SQ * HD + idx])) g0_non_nan += 1;
            }
        }
        for (8..HQ) |h| {
            for (0..SQ * HD) |idx| {
                if (isBf16Nan(got_s[h * SQ * HD + idx])) g1_nan += 1;
            }
        }
        std.debug.print("[issue #146 DenseSdpaTreeD256 k_hist NaN] g0_non_nan={d} g1_nan={d}\n", .{ g0_non_nan, g1_nan });
        try std.testing.expectEqual(@as(usize, 0), g0_non_nan);
        try std.testing.expectEqual(@as(usize, 0), g1_nan);
    }

    // Case 2b: NaN in k_cand[hkv=1, cand=5, d=17] on branching tree -> ONLY hq=8..15 at nodes {5, 7} MUST be NaN!
    {
        const kc_s = k_cand.hostSlice(u16).?;
        const idx = (1 * SQ + 5) * HD + 17;
        const saved = kc_s[idx];
        kc_s[idx] = 0x7FFF; // +qNaN max payload
        defer kc_s[idx] = saved;

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeDenseSdpaTreeD256(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_t,
            .k_hist = k_hist,
            .v_hist = v_hist,
            .k_cand = k_cand,
            .v_cand = v_cand,
            .anc_masks = anc_t,
            .out = out_t,
            .kv_pos = 35,
            .scale = scale,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const got_s = out_t.hostSlice(u16).?;
        for (8..HQ) |h| {
            for (0..SQ) |sq| {
                const want_nan = (sq == 5 or sq == 7);
                for (0..HD) |d| {
                    const got_nan = isBf16Nan(got_s[(h * SQ + sq) * HD + d]);
                    try std.testing.expectEqual(want_nan, got_nan);
                }
            }
        }
    }

    // Case 2c: NaN in q[hq=3, sq=2, d=9] -> all 256 dims of (hq=3, sq=2) MUST be NaN; others finite.
    {
        const q_s = q_t.hostSlice(u16).?;
        const idx = (3 * SQ + 2) * HD + 9;
        const saved = q_s[idx];
        q_s[idx] = 0x7F81; // +sNaN
        defer q_s[idx] = saved;

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeDenseSdpaTreeD256(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_t,
            .k_hist = k_hist,
            .v_hist = v_hist,
            .k_cand = k_cand,
            .v_cand = v_cand,
            .anc_masks = anc_t,
            .out = out_t,
            .kv_pos = 17,
            .scale = scale,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const got_s = out_t.hostSlice(u16).?;
        for (0..HD) |d| {
            try std.testing.expect(isBf16Nan(got_s[(3 * SQ + 2) * HD + d]));
        }
        try std.testing.expect(!isBf16Nan(got_s[(3 * SQ + 1) * HD + 0]));
    }

    // Case 2d: NaN in v_hist[hkv=0, k=0, d=41] -> dim 41 of hq=0..7 MUST be NaN.
    {
        const vh_s = v_hist.hostSlice(u16).?;
        const saved = vh_s[41];
        vh_s[41] = 0x7FC0;
        defer vh_s[41] = saved;

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeDenseSdpaTreeD256(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_t,
            .k_hist = k_hist,
            .v_hist = v_hist,
            .k_cand = k_cand,
            .v_cand = v_cand,
            .anc_masks = anc_t,
            .out = out_t,
            .kv_pos = 17,
            .scale = scale,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const got_s = out_t.hostSlice(u16).?;
        for (0..8) |h| {
            for (0..SQ) |sq| {
                try std.testing.expect(isBf16Nan(got_s[(h * SQ + sq) * HD + 41]));
            }
        }
    }

    std.debug.print("[issue #146 DenseSdpaTreeD256] PASS: 0-ULP finite parity + O4 NaN propagation (q/k_hist/k_cand/v_hist)\n", .{});
}
