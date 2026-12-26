// SPDX-License-Identifier: Apache-2.0
//! Dedicated GPU 0-ULP parity & edge-case tests for quicksilver-ai/qwen4#70 Item 5
//! (KGDAG micro-polish):
//!   1. `TopKFiniteF32` (warp-register bitonic networks, 3-barrier Stage 1, 16-SG 4-barrier Stage 2,
//!      1-barrier `k_req == 1` fast path): exhaustive 0-ULP parity across `k_req in {1, 2, 8, 20, 31, 32, 33, 48, 63, 64}`,
//!      multi-way & +/-0.0 ties, worst-case strictly increasing logits, tiny/large vocab, `suppress_mask`
//!      (including all-suppressed and masked NaN/Inf), +/-Inf & NaN detection, negative contracts, and mutant catch.
//!   2. `PleGatherCore` (coalesced vector loads/stores + parallel multi-lane 64-bit modulo across
//!      `rows_per_sg in {1, 4, 8, 32}`): exhaustive 0-ULP parity across ALL 4 formats
//!      (`bf16`, `hint4l_g16`, `hint4xl_g16_m8`, `q4_g32`), Host vs Device loaders, CPU oracles,
//!      fast-path vs scalar-fallback parity, EOS cut propagation, and non-multiple tail sizes.
//!   3. Branching-tree RoPE single-dispatch `encodeRowGatherF32` vs legacy `m`-copy `copyStrided`
//!      0-ULP bit-exact parity across varied branching trees (`m = 4, 12, 16, 32`) and `kv_pos`.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");

const HINT4_LUT_G16: [256]i8 = .{
    -36,  -27, -21, -16, -12, -9,  -5,  -2,  2,   5,   9,   12,  16,  21,  27,  36,
    -42,  -32, -25, -19, -14, -10, -6,  -2,  2,   6,   10,  14,  19,  25,  32,  42,
    -48,  -36, -28, -22, -16, -11, -7,  -2,  2,   7,   11,  16,  22,  28,  36,  48,
    -54,  -41, -32, -25, -19, -13, -8,  -3,  3,   8,   13,  19,  25,  32,  41,  54,
    -60,  -45, -35, -28, -21, -14, -9,  -3,  3,   9,   14,  21,  28,  35,  45,  60,
    -66,  -50, -39, -30, -23, -16, -9,  -3,  3,   9,   16,  23,  30,  39,  50,  66,
    -72,  -55, -43, -33, -25, -17, -10, -3,  3,   10,  17,  25,  33,  43,  55,  72,
    -78,  -59, -46, -36, -27, -19, -11, -4,  4,   11,  19,  27,  36,  46,  59,  78,
    -83,  -64, -50, -39, -29, -20, -12, -4,  4,   12,  20,  29,  39,  50,  64,  83,
    -90,  -68, -54, -42, -31, -22, -13, -4,  4,   13,  22,  31,  42,  54,  68,  90,
    -100, -71, -57, -44, -33, -23, -14, -5,  5,   14,  23,  33,  44,  57,  71,  100,
    -94,  -78, -61, -47, -35, -25, -15, -5,  5,   15,  25,  35,  47,  61,  78,  94,
    -110, -76, -64, -50, -37, -26, -15, -5,  5,   15,  26,  37,  50,  64,  76,  110,
    -104, -84, -68, -53, -40, -28, -16, -5,  5,   16,  28,  40,  53,  68,  84,  104,
    -117, -88, -73, -56, -42, -29, -17, -6,  6,   17,  29,  42,  56,  73,  88,  117,
    -127, -91, -75, -58, -44, -31, -18, -6,  6,   18,  31,  44,  58,  75,  91,  127,
};

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f32ToBf16Rne(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

const TopKPair = struct {
    v: f32,
    i: i32,

    fn better(a: TopKPair, b: TopKPair) bool {
        if (a.v != b.v) return a.v > b.v;
        return a.i < b.i;
    }
};

fn cpuTopK(row: []const f32, mask_opt: ?[]const u8, k: usize, out_pairs: []TopKPair) bool {
    var n_kept: usize = 0;
    var has_nonfinite = false;
    for (row, 0..) |v, idx| {
        if (!std.math.isFinite(v)) {
            has_nonfinite = true;
            continue;
        }
        if (mask_opt) |m| {
            if (m[idx] != 0) continue;
        }
        const cand: TopKPair = .{ .v = v, .i = @intCast(idx) };
        if (n_kept < k) {
            out_pairs[n_kept] = cand;
            n_kept += 1;
            var j = n_kept - 1;
            while (j > 0 and TopKPair.better(out_pairs[j], out_pairs[j - 1])) : (j -= 1) {
                const tmp = out_pairs[j - 1];
                out_pairs[j - 1] = out_pairs[j];
                out_pairs[j] = tmp;
            }
        } else if (TopKPair.better(cand, out_pairs[k - 1])) {
            out_pairs[k - 1] = cand;
            var j = k - 1;
            while (j > 0 and TopKPair.better(out_pairs[j], out_pairs[j - 1])) : (j -= 1) {
                const tmp = out_pairs[j - 1];
                out_pairs[j - 1] = out_pairs[j];
                out_pairs[j] = tmp;
            }
        }
    }
    while (n_kept < k) : (n_kept += 1) {
        out_pairs[n_kept] = .{ .v = -std.math.inf(f32), .i = std.math.maxInt(i32) };
    }
    return has_nonfinite;
}

test "issue70 polish: TopKFiniteF32 0-ULP parity across k=1..64, ties, masks, tiny/full vocab, NaN/Inf, mutant" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // 1. Negative contract tests: k_req == 0 and k_req == 65 MUST fail closed.
    {
        try arena.reset();
        const logits = try arena.allocTensor(&.{ 1, 256 }, .float32);
        const pv = try arena.allocTensor(&.{ 1, 64 * 64 }, .float32);
        const pi = try arena.allocTensor(&.{ 1, 64 * 64 }, .int32);
        const ov = try arena.allocTensor(&.{ 1, 64 }, .float32);
        const oi = try arena.allocTensor(&.{ 1, 64 }, .int32);
        const nf = try arena.allocTensor(&.{1}, .uint32);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidShape, qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = logits,
            .part_val = pv,
            .part_idx = pi,
            .out_val = ov,
            .out_idx = oi,
            .nonfinite_flag = nf,
            .k_req = 0,
        }));
        try std.testing.expectError(error.InvalidShape, qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = logits,
            .part_val = pv,
            .part_idx = pi,
            .out_val = ov,
            .out_idx = oi,
            .nonfinite_flag = nf,
            .k_req = 65,
        }));
        enc.end();
        cb.release();
    }

    // 2. Full sweep across tiny vocab (< 1 block), partial blocks, exact multiples, and Qwen4 full vocab (248320).
    const vocabs = [_]usize{ 17, 256, 4097, 248320 };
    const ks = [_]u32{ 1, 2, 8, 20, 31, 32, 33, 48, 63, 64 };
    const max_m: usize = 6;
    var ref_pairs: [64]TopKPair = undefined;

    for (vocabs) |vocab| {
        try arena.reset();
        const logits = try arena.allocTensor(&.{ @intCast(max_m), @intCast(vocab) }, .float32);
        const part_val = try arena.allocTensor(&.{ @intCast(max_m), 64 * 64 }, .float32);
        const part_idx = try arena.allocTensor(&.{ @intCast(max_m), 64 * 64 }, .int32);
        const out_val = try arena.allocTensor(&.{ @intCast(max_m), 64 }, .float32);
        const out_idx = try arena.allocTensor(&.{ @intCast(max_m), 64 }, .int32);
        const nf_flag = try arena.allocTensor(&.{1}, .uint32);
        const mask_t = try arena.allocTensor(&.{@intCast(vocab)}, .uint8);

        var rng = std.Random.DefaultPrng.init(0x7051_0000 ^ vocab);
        const r = rng.random();
        const lp = logits.hostSlice(f32).?;

        // Row 0: peaky random + distant multi-way ties spanning block boundaries
        // Row 1: all +/-0.0 ties (must pick 0..k-1 preserving exact +0.0 / -0.0 sign bits!)
        // Row 2: strictly increasing (every tile qualifies, worst-case reverse order!)
        // Row 3: strictly decreasing (only earliest indices qualify)
        // Row 4: all negative finite values (tests threshold < 0 and sentinel ordering)
        // Row 5: ties clustered across the k=32 / k=33 / k=64 boundary
        for (0..max_m) |row| {
            const rs = lp[row * vocab .. (row + 1) * vocab];
            switch (row) {
                0 => {
                    for (rs) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * 8.0;
                    var t: usize = 0;
                    while (t < 80 and t < vocab) : (t += 1) {
                        const pos = (t * 97 + 3) % vocab;
                        rs[pos] = 15.0 - @as(f32, @floatFromInt(t / 4)) * 0.25;
                    }
                    if (vocab > 16385) {
                        rs[5] = 16.5;
                        rs[16384] = 16.5;
                        rs[16385] = 16.5;
                        rs[vocab - 1] = 16.5;
                    }
                },
                1 => {
                    for (rs, 0..) |*v, i| v.* = if ((i & 1) == 0) @as(f32, 0.0) else @as(f32, -0.0);
                },
                2 => {
                    for (rs, 0..) |*v, i| v.* = -20.0 + @as(f32, @floatFromInt(i)) * 1.0e-4;
                },
                3 => {
                    for (rs, 0..) |*v, i| v.* = 20.0 - @as(f32, @floatFromInt(i)) * 1.0e-4;
                },
                4 => {
                    for (rs) |*v| v.* = -1000.0 - r.float(f32) * 500.0;
                },
                5 => {
                    for (rs, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast((i * 13) % 5)) - 2);
                },
                else => unreachable,
            }
        }

        // Mask: suppress ~25% of tokens including index 0 and last index.
        const ms = mask_t.hostSlice(u8).?;
        for (ms, 0..) |*m, i| m.* = if ((i % 4) == 0 or i == vocab - 1) 1 else 0;

        for ([_]?qs.Tensor{ null, mask_t }) |opt_mask| {
            const m_slice: ?[]const u8 = if (opt_mask != null) ms else null;
            for (ks) |k_req| {
                const ku: usize = @intCast(k_req);
                var pv = try qs.Tensor.initContiguous(part_val.mtlBuf(), part_val.byteOffset(), part_val.hostPtr(), &.{ @intCast(max_m), @intCast(64 * ku) }, .float32);
                pv.owner = part_val.owner;
                var pi = try qs.Tensor.initContiguous(part_idx.mtlBuf(), part_idx.byteOffset(), part_idx.hostPtr(), &.{ @intCast(max_m), @intCast(64 * ku) }, .int32);
                pi.owner = part_idx.owner;
                var ov = try qs.Tensor.initContiguous(out_val.mtlBuf(), out_val.byteOffset(), out_val.hostPtr(), &.{ @intCast(max_m), @intCast(ku) }, .float32);
                ov.owner = out_val.owner;
                var oi = try qs.Tensor.initContiguous(out_idx.mtlBuf(), out_idx.byteOffset(), out_idx.hostPtr(), &.{ @intCast(max_m), @intCast(ku) }, .int32);
                oi.owner = out_idx.owner;

                @memset(ov.hostSlice(f32).?, -777.0);
                @memset(oi.hostSlice(i32).?, -777);
                nf_flag.hostSlice(u32).?[0] = 0;

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = logits,
                    .part_val = pv,
                    .part_idx = pi,
                    .out_val = ov,
                    .out_idx = oi,
                    .nonfinite_flag = nf_flag,
                    .k_req = k_req,
                    .suppress_mask = opt_mask,
                });
                enc.end();
                _ = try cb.commitAndWait();

                try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
                const gv = ov.hostSlice(f32).?;
                const gi = oi.hostSlice(i32).?;
                for (0..max_m) |row| {
                    const exp_nf = cpuTopK(lp[row * vocab .. (row + 1) * vocab], m_slice, ku, ref_pairs[0..ku]);
                    try std.testing.expect(!exp_nf);
                    for (0..ku) |j| {
                        try std.testing.expectEqual(ref_pairs[j].i, gi[row * ku + j]);
                        try std.testing.expectEqual(@as(u32, @bitCast(ref_pairs[j].v)), @as(u32, @bitCast(gv[row * ku + j])));
                    }
                }
            }
        }
    }

    // 3. Edge cases: all-suppressed finite row (flag MUST stay 0), masked NaN/+Inf/-Inf (flag MUST become 1,
    //    matching CPU `verifyFiniteLogits` / #18), unmasked NaN/+Inf/-Inf (flag MUST be 1, excluded from top-K), and 1-bit mutant catch.
    {
        try arena.reset();
        const vocab: usize = 4096;
        const logits = try arena.allocTensor(&.{ 2, @intCast(vocab) }, .float32);
        const pv = try arena.allocTensor(&.{ 2, 64 * 64 }, .float32);
        const pi = try arena.allocTensor(&.{ 2, 64 * 64 }, .int32);
        const ov = try arena.allocTensor(&.{ 2, 64 }, .float32);
        const oi = try arena.allocTensor(&.{ 2, 64 }, .int32);
        const nf = try arena.allocTensor(&.{1}, .uint32);
        const mask = try arena.allocTensor(&.{@intCast(vocab)}, .uint8);

        const lp = logits.hostSlice(f32).?;
        for (lp, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 257)) * 0.1 - 5.0;

        // 3a-i. All-suppressed finite mask -> flag MUST remain 0, outputs MUST be (-Inf, maxInt(i32)).
        @memset(mask.hostSlice(u8).?, 1);

        for ([_]u32{ 1, 8, 32, 64 }) |k_req| {
            const ku: usize = @intCast(k_req);
            var ov_k = try qs.Tensor.initContiguous(ov.mtlBuf(), ov.byteOffset(), ov.hostPtr(), &.{ 2, @intCast(ku) }, .float32);
            ov_k.owner = ov.owner;
            var oi_k = try qs.Tensor.initContiguous(oi.mtlBuf(), oi.byteOffset(), oi.hostPtr(), &.{ 2, @intCast(ku) }, .int32);
            oi_k.owner = oi.owner;
            nf.hostSlice(u32).?[0] = 0;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = logits,
                .part_val = pv,
                .part_idx = pi,
                .out_val = ov_k,
                .out_idx = oi_k,
                .nonfinite_flag = nf,
                .k_req = k_req,
                .suppress_mask = mask,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqual(@as(u32, 0), nf.hostSlice(u32).?[0]);
            for (0..2 * ku) |j| {
                try std.testing.expectEqual(std.math.maxInt(i32), oi_k.hostSlice(i32).?[j]);
                try std.testing.expectEqual(@as(u32, @bitCast(-std.math.inf(f32))), @as(u32, @bitCast(ov_k.hostSlice(f32).?[j])));
            }
        }

        // 3a-ii. Suppressed NaN / +Inf / -Inf MUST still set nonfinite_flag == 1 (matching CPU `verifyFiniteLogits`, #18).
        for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad_v| {
            for (lp, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 257)) * 0.1 - 5.0;
            lp[vocab + 1025] = bad_v;
            for ([_]u32{ 1, 8, 32, 64 }) |k_req| {
                const ku: usize = @intCast(k_req);
                var ov_k = try qs.Tensor.initContiguous(ov.mtlBuf(), ov.byteOffset(), ov.hostPtr(), &.{ 2, @intCast(ku) }, .float32);
                ov_k.owner = ov.owner;
                var oi_k = try qs.Tensor.initContiguous(oi.mtlBuf(), oi.byteOffset(), oi.hostPtr(), &.{ 2, @intCast(ku) }, .int32);
                oi_k.owner = oi.owner;
                nf.hostSlice(u32).?[0] = 0;

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = logits,
                    .part_val = pv,
                    .part_idx = pi,
                    .out_val = ov_k,
                    .out_idx = oi_k,
                    .nonfinite_flag = nf,
                    .k_req = k_req,
                    .suppress_mask = mask,
                });
                enc.end();
                _ = try cb.commitAndWait();

                try std.testing.expectEqual(@as(u32, 1), nf.hostSlice(u32).?[0]);
            }
        }

        // 3b. Unmasked NaN, +Inf, -Inf -> flag MUST become 1, and top-K MUST match finite-only CPU oracle 0-ULP!
        const nf_vals = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
        for (nf_vals, 0..) |bad_v, bi| {
            for (lp, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 257)) * 0.1 - 5.0;
            lp[vocab + 1337 + bi] = bad_v;
            for ([_]u32{ 1, 8, 32, 64 }) |k_req| {
                const ku: usize = @intCast(k_req);
                var ov_k = try qs.Tensor.initContiguous(ov.mtlBuf(), ov.byteOffset(), ov.hostPtr(), &.{ 2, @intCast(ku) }, .float32);
                ov_k.owner = ov.owner;
                var oi_k = try qs.Tensor.initContiguous(oi.mtlBuf(), oi.byteOffset(), oi.hostPtr(), &.{ 2, @intCast(ku) }, .int32);
                oi_k.owner = oi.owner;
                nf.hostSlice(u32).?[0] = 0;

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = logits,
                    .part_val = pv,
                    .part_idx = pi,
                    .out_val = ov_k,
                    .out_idx = oi_k,
                    .nonfinite_flag = nf,
                    .k_req = k_req,
                });
                enc.end();
                _ = try cb.commitAndWait();

                try std.testing.expectEqual(@as(u32, 1), nf.hostSlice(u32).?[0]);
                for (0..2) |row| {
                    _ = cpuTopK(lp[row * vocab .. (row + 1) * vocab], null, ku, ref_pairs[0..ku]);
                    for (0..ku) |j| {
                        try std.testing.expectEqual(ref_pairs[j].i, oi_k.hostSlice(i32).?[row * ku + j]);
                        try std.testing.expectEqual(@as(u32, @bitCast(ref_pairs[j].v)), @as(u32, @bitCast(ov_k.hostSlice(f32).?[row * ku + j])));
                    }
                }
            }
        }

        // 3c. Mutant check: 1-ULP bump on a tied runner-up token MUST flip top-1 index.
        for (lp) |*v| v.* = 1.0;
        lp[77] = 5.0;
        lp[3000] = @bitCast(@as(u32, @bitCast(@as(f32, 5.0))) + 1);
        nf.hostSlice(u32).?[0] = 0;
        var ov1 = try qs.Tensor.initContiguous(ov.mtlBuf(), ov.byteOffset(), ov.hostPtr(), &.{ 2, 1 }, .float32);
        ov1.owner = ov.owner;
        var oi1 = try qs.Tensor.initContiguous(oi.mtlBuf(), oi.byteOffset(), oi.hostPtr(), &.{ 2, 1 }, .int32);
        oi1.owner = oi.owner;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = logits,
            .part_val = pv,
            .part_idx = pi,
            .out_val = ov1,
            .out_idx = oi1,
            .nonfinite_flag = nf,
            .k_req = 1,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(@as(i32, 3000), oi1.hostSlice(i32).?[0]);
    }
    std.debug.print("[issue70-polish] TopKFiniteF32 PASS (0-ULP across k=1..64, ties, masks, NaN/Inf, vocabs)\n", .{});
}

test "issue70 polish: PleGatherCore 0-ULP parity across all 4 formats and rows_per_sg={1,4,8,32}" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const NGRAM_SZ: u32 = 3;
    const HPN: u32 = 4;
    const N_HEADS: u32 = (NGRAM_SZ - 1) * HPN; // 8 heads
    const DIM: u32 = 128;
    const EOS: u32 = 151645;

    const nh = try qwen4.ple_hash.NgramHash.init(151936, NGRAM_SZ, HPN, 64, 16, 42, 0, EOS);
    const total_rows: usize = @intCast(nh.total_rows);

    const formats = [_]struct { fmt: qwen4_model.dispatch.PleRowFormat, row_bytes: usize }{
        .{ .fmt = .bf16, .row_bytes = DIM * 2 },
        .{ .fmt = .hint4l_g16, .row_bytes = 72 },
        .{ .fmt = .hint4xl_g16_m8, .row_bytes = 76 },
        .{ .fmt = .q4_g32, .row_bytes = 80 },
    };

    // Cover every `rows_per_sg` tier (1, 4, 8, 32) including non-multiple tails!
    // total_rows = B * W * 8:
    //   1 * 3 * 8  = 24   -> rows_per_sg = 1
    //   2 * 7 * 8  = 112  -> rows_per_sg = 4
    //   3 * 25 * 8 = 600  -> rows_per_sg = 8
    //   5 * 105 * 8 = 4200 -> rows_per_sg = 32 (with partial last SG of 8 rows!)
    const batches = [_]struct { b: u32, w: u32 }{
        .{ .b = 1, .w = 3 },
        .{ .b = 2, .w = 7 },
        .{ .b = 3, .w = 25 },
        .{ .b = 5, .w = 105 },
    };

    const max_bytes = total_rows * (DIM * 2);
    const pages = (max_bytes + 4095) / 4096;

    for (formats) |fspec| {
        for (batches) |bc| {
            try arena.reset();
            const total_toks = bc.b * bc.w;
            const table_t = try arena.allocTensor(&.{ @intCast(pages), 512 }, .uint64);
            const toks_t = try arena.allocTensor(&.{ @intCast(total_toks), @intCast(NGRAM_SZ) }, .uint32);
            const ids_2d_t = try arena.allocTensor(&.{ @intCast(bc.b), @intCast(bc.w) }, .int32);
            const prev_hist_t = try arena.allocTensor(&.{ @intCast(bc.b), @intCast(NGRAM_SZ - 1) }, .uint32);
            const params_t = try arena.allocTensor(&.{81}, .int64);
            const out_host_t = try arena.allocTensor(&.{ @intCast(total_toks), @intCast(N_HEADS), @intCast(DIM) }, .bfloat16);
            const out_dev_t = try arena.allocTensor(&.{ @intCast(total_toks), @intCast(N_HEADS), @intCast(DIM) }, .bfloat16);

            // Populate deterministic table data for this format.
            const raw_bytes = std.mem.sliceAsBytes(table_t.hostSlice(u64).?);
            var rng = std.Random.DefaultPrng.init(@as(u64, 0x701E_0000) + @as(u64, @intFromEnum(fspec.fmt)) * 1009 + total_toks);
            const r = rng.random();
            if (fspec.fmt == .bf16) {
                const u16s = std.mem.bytesAsSlice(u16, raw_bytes[0 .. total_rows * fspec.row_bytes]);
                for (u16s) |*dst| dst.* = f32ToBf16Rne((r.float(f32) - 0.5) * 3.0);
            } else {
                for (0..total_rows) |row_i| {
                    const row = raw_bytes[row_i * fspec.row_bytes .. (row_i + 1) * fspec.row_bytes];
                    for (row[0..64]) |*byte| byte.* = r.int(u8);
                    switch (fspec.fmt) {
                        .hint4l_g16 => {
                            std.mem.writeInt(u32, row[64..68], r.int(u32), .little);
                            const sc: f32 = 0.01 + r.float(f32) * 0.05;
                            std.mem.writeInt(u32, row[68..72], @bitCast(sc), .little);
                        },
                        .hint4xl_g16_m8 => {
                            for (row[64..72]) |*m| m.* = r.int(u8);
                            const sc: f32 = 0.01 + r.float(f32) * 0.05;
                            std.mem.writeInt(u32, row[72..76], @bitCast(sc), .little);
                        },
                        .q4_g32 => {
                            for (0..4) |g| {
                                const sc: f32 = 0.01 + r.float(f32) * 0.25;
                                const bi: f32 = (r.float(f32) - 0.5) * 0.4;
                                std.mem.writeInt(u16, row[64 + g * 2 ..][0..2], f32ToBf16Rne(sc), .little);
                                std.mem.writeInt(u16, row[72 + g * 2 ..][0..2], f32ToBf16Rne(bi), .little);
                            }
                        },
                        .bf16 => unreachable,
                    }
                }
            }

            // Populate matching host token windows & device ids_2d + prev_hist (with EOS cuts).
            const prev_s = prev_hist_t.hostSlice(u32).?;
            const ids_s = ids_2d_t.hostSlice(i32).?;
            const toks_s = toks_t.hostSlice(u32).?;
            for (0..bc.b) |bi| {
                prev_s[bi * 2 + 0] = if (bi == 0) EOS else @intCast(500 + bi * 17);
                prev_s[bi * 2 + 1] = @intCast(600 + bi * 23);
                for (0..bc.w) |ti| {
                    const tok: u32 = if ((ti % 19) == 7) EOS else @intCast(1000 + (bi * 131 + ti * 29) % 150000);
                    ids_s[bi * bc.w + ti] = @intCast(tok);
                    const t_flat = bi * bc.w + ti;
                    toks_s[t_flat * NGRAM_SZ + 0] = tok;
                    for (1..NGRAM_SZ) |pos| {
                        toks_s[t_flat * NGRAM_SZ + pos] = if (ti >= pos)
                            @intCast(ids_s[bi * bc.w + ti - pos])
                        else
                            prev_s[bi * (NGRAM_SZ - 1) + (NGRAM_SZ - 1) + ti - pos];
                    }
                }
            }

            const ps = params_t.hostSlice(i64).?;
            @memset(ps, 0);
            ps[0] = total_toks;
            ps[1] = N_HEADS;
            ps[2] = HPN;
            ps[3] = NGRAM_SZ;
            ps[4] = EOS;
            ps[5] = DIM;
            ps[6] = @intCast(fspec.row_bytes);
            ps[7] = @intFromEnum(fspec.fmt);
            for (0..NGRAM_SZ) |k| ps[8 + k] = nh.multipliers[k];
            for (0..N_HEADS) |h| {
                ps[16 + h] = nh.vocab[h];
                ps[48 + h] = nh.offsets[h];
            }
            ps[80] = bc.w;

            @memset(out_host_t.hostSlice(u16).?, 0xDEAD);
            @memset(out_dev_t.hostSlice(u16).?, 0xBEEF);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
                .table = table_t,
                .toks = toks_t,
                .params_i64 = params_t,
                .out = out_host_t,
            }, .{ .total_tokens = total_toks, .n_heads = N_HEADS, .dim = DIM, .ngram_sz = NGRAM_SZ, .format = fspec.fmt });
            _ = try qwen4_model.dispatch.encodePleGatherDevice(ctx.dev, &ctx.pipelines, &enc, .{
                .table = table_t,
                .ids_2d = ids_2d_t,
                .prev_hist = prev_hist_t,
                .params_i64 = params_t,
                .out = out_dev_t,
            }, .{ .total_tokens = total_toks, .n_heads = N_HEADS, .dim = DIM, .ngram_sz = NGRAM_SZ, .w_len = bc.w, .format = fspec.fmt });
            enc.end();
            _ = try cb.commitAndWait();

            // 1) Host vs Device 0-ULP bit-exact!
            try std.testing.expectEqualSlices(u16, out_host_t.hostSlice(u16).?, out_dev_t.hostSlice(u16).?);

            // 2) Exact CPU NgramHash + decoder 0-ULP verification for bf16, hint4l_g16, and q4_g32.
            if (fspec.fmt == .bf16 or fspec.fmt == .hint4l_g16 or fspec.fmt == .q4_g32) {
                const out_s = out_host_t.hostSlice(u16).?;
                const lane_ids = try alloc.alloc(u32, bc.w);
                defer alloc.free(lane_ids);
                const lane_rows = try alloc.alloc(i64, bc.w * N_HEADS);
                defer alloc.free(lane_rows);
                var exp_row: [DIM]u16 = undefined;

                for (0..bc.b) |bi| {
                    for (0..bc.w) |ti| lane_ids[ti] = @intCast(ids_s[bi * bc.w + ti]);
                    const prev_lane = prev_s[bi * (NGRAM_SZ - 1) .. (bi + 1) * (NGRAM_SZ - 1)];
                    nh.rowIds(prev_lane, lane_ids, lane_rows);
                    for (0..bc.w) |ti| {
                        const t_flat = bi * bc.w + ti;
                        for (0..N_HEADS) |h| {
                            const row_id: usize = @intCast(lane_rows[ti * N_HEADS + h]);
                            const row_raw = raw_bytes[row_id * fspec.row_bytes .. (row_id + 1) * fspec.row_bytes];
                            const got = out_s[(t_flat * N_HEADS + h) * DIM .. (t_flat * N_HEADS + h + 1) * DIM];
                            switch (fspec.fmt) {
                                .bf16 => {
                                    for (0..DIM) |di| {
                                        exp_row[di] = std.mem.readInt(u16, row_raw[di * 2 ..][0..2], .little);
                                    }
                                    try std.testing.expectEqualSlices(u16, &exp_row, got);
                                },
                                .hint4l_g16 => {
                                    const sel_word = std.mem.readInt(u32, row_raw[64..68], .little);
                                    const sc: f32 = @bitCast(std.mem.readInt(u32, row_raw[68..72], .little));
                                    for (0..DIM) |di| {
                                        const g: u5 = @intCast(di >> 4);
                                        const cb_b = row_raw[di >> 1];
                                        const code: usize = if ((di & 1) == 0) (cb_b & 0xF) else (cb_b >> 4);
                                        const lr: usize = (sel_word >> (4 * g)) & 0xF;
                                        const lv: f32 = @floatFromInt(HINT4_LUT_G16[(lr << 4) + code]);
                                        exp_row[di] = f32ToBf16Rne(sc * lv);
                                    }
                                    try std.testing.expectEqualSlices(u16, &exp_row, got);
                                },
                                .q4_g32 => {
                                    for (0..DIM) |di| {
                                        const g = di >> 5;
                                        const cb_b = row_raw[di >> 1];
                                        const code: f32 = @floatFromInt(if ((di & 1) == 0) (cb_b & 0xF) else (cb_b >> 4));
                                        const sc = bf16ToF32(std.mem.readInt(u16, row_raw[64 + g * 2 ..][0..2], .little));
                                        const bi_v = bf16ToF32(std.mem.readInt(u16, row_raw[72 + g * 2 ..][0..2], .little));
                                        exp_row[di] = f32ToBf16Rne(code * sc + bi_v);
                                    }
                                    try std.testing.expectEqualSlices(u16, &exp_row, got);
                                },
                                .hint4xl_g16_m8 => unreachable,
                            }
                        }
                    }
                }
            }

            // 3) For `hint4xl_g16_m8` (and all 4 formats on the smallest batch), also compare
            //    the vectorized `dim=128` fast path against the scalar byte-wise fallback (`dim=127`)
            //    across elements `0..126` -> proves 0-ULP equivalence of coalesced vs byte-wise loads!
            if (fspec.fmt == .hint4xl_g16_m8 or bc.w == 3) {
                const FALLBACK_DIM: u32 = 127;
                const out_fb_t = try arena.allocTensor(&.{ @intCast(total_toks), @intCast(N_HEADS), @intCast(FALLBACK_DIM) }, .bfloat16);
                @memset(out_fb_t.hostSlice(u16).?, 0xCAFE);
                ps[5] = FALLBACK_DIM;

                var cb_fb = try ctx.beginCommandBuffer(true);
                var enc_fb = try cb_fb.beginCompute();
                _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc_fb, .{
                    .table = table_t,
                    .toks = toks_t,
                    .params_i64 = params_t,
                    .out = out_fb_t,
                }, .{ .total_tokens = total_toks, .n_heads = N_HEADS, .dim = FALLBACK_DIM, .ngram_sz = NGRAM_SZ, .format = fspec.fmt });
                enc_fb.end();
                _ = try cb_fb.commitAndWait();

                const fast_s = out_host_t.hostSlice(u16).?;
                const fb_s = out_fb_t.hostSlice(u16).?;
                const n_rows_total: usize = @as(usize, total_toks) * @as(usize, N_HEADS);
                for (0..n_rows_total) |ri| {
                    try std.testing.expectEqualSlices(
                        u16,
                        fb_s[ri * FALLBACK_DIM .. (ri + 1) * FALLBACK_DIM],
                        fast_s[ri * DIM .. ri * DIM + FALLBACK_DIM],
                    );
                }
            }
        }
    }
    std.debug.print("[issue70-polish] PleGatherCore PASS (0-ULP across all 4 formats and rows_per_sg=1/4/8/32)\n", .{});
}

test "issue70 polish: PleByteLoad::f32_to_bf16_rne preserves 0x7FFFFFFF qNaN (F12)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const NGRAM_SZ: u32 = 3;
    const HPN: u32 = 4;
    const N_HEADS: u32 = 8;
    const DIM: u32 = 128;
    const EOS: u32 = 151645;
    const nh = try qwen4.ple_hash.NgramHash.init(151936, NGRAM_SZ, HPN, 64, 16, 42, 0, EOS);
    const total_rows: usize = @intCast(nh.total_rows);
    const row_bytes: usize = 72;
    const pages = (total_rows * row_bytes + 4095) / 4096;

    const table_t = try arena.allocTensor(&.{ @intCast(pages), 512 }, .uint64);
    const toks_t = try arena.allocTensor(&.{ 1, @intCast(NGRAM_SZ) }, .uint32);
    const params_t = try arena.allocTensor(&.{81}, .int64);
    const out_t = try arena.allocTensor(&.{ 1, @intCast(N_HEADS), @intCast(DIM) }, .bfloat16);

    // Fill every HINT4L row with scale = 0x7FFFFFFF (qNaN with all payload bits set; old bit-shift
    // RNE overflowed 0x7FFFFFFF + 0x7FFF + 1 -> 0x8000 = -0.0!).
    const raw_bytes = std.mem.sliceAsBytes(table_t.hostSlice(u64).?);
    @memset(raw_bytes, 0);
    for (0..total_rows) |row_i| {
        const row = raw_bytes[row_i * row_bytes .. (row_i + 1) * row_bytes];
        @memset(row[0..64], 0xFF);
        std.mem.writeInt(u32, row[64..68], 0, .little);
        std.mem.writeInt(u32, row[68..72], 0x7FFFFFFF, .little);
    }

    const toks_s = toks_t.hostSlice(u32).?;
    toks_s[0] = 1000;
    toks_s[1] = 1001;
    toks_s[2] = 1002;

    const ps = params_t.hostSlice(i64).?;
    @memset(ps, 0);
    ps[0] = 1;
    ps[1] = N_HEADS;
    ps[2] = HPN;
    ps[3] = NGRAM_SZ;
    ps[4] = EOS;
    ps[5] = DIM;
    ps[6] = @intCast(row_bytes);
    ps[7] = @intFromEnum(qwen4_model.dispatch.PleRowFormat.hint4l_g16);
    for (0..NGRAM_SZ) |k| ps[8 + k] = nh.multipliers[k];
    for (0..N_HEADS) |h| {
        ps[16 + h] = nh.vocab[h];
        ps[48 + h] = nh.offsets[h];
    }

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
        .table = table_t,
        .toks = toks_t,
        .params_i64 = params_t,
        .out = out_t,
    }, .{ .total_tokens = 1, .n_heads = N_HEADS, .dim = DIM, .ngram_sz = NGRAM_SZ, .format = .hint4l_g16 });
    enc.end();
    _ = try cb.commitAndWait();

    for (out_t.hostSlice(u16).?) |bits| {
        // Must be NaN (exponent 0x7F80 and non-zero mantissa), NEVER 0x8000 (-0.0)!
        try std.testing.expect((bits & 0x7FFF) > 0x7F80);
    }
    std.debug.print("[issue70-polish] PleByteLoad::f32_to_bf16_rne qNaN 0x7FFFFFFF preservation (F12): PASS\n", .{});
}

test "issue70 polish: branching-tree RoPE single-dispatch RowGatherF32 matches m-copy copyStrided 0-ULP" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    const theta: f32 = 10_000_000.0;
    const kv_positions = [_]i32{ 0, 137, 65537 };

    // Varied branching trees (depths are valid tree node depths starting at 0).
    const TreeCase = struct {
        depths: []const u16,
        max_depth: u32,
    };
    const cases = [_]TreeCase{
        .{ .depths = &.{ 0, 1, 1, 2 }, .max_depth = 2 },
        .{ .depths = &.{ 0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4 }, .max_depth = 4 },
        .{ .depths = &.{ 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5 }, .max_depth = 5 },
        .{ .depths = &.{ 0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 1, 2, 3, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7 }, .max_depth = 7 },
    };

    for (kv_positions) |kv_pos| {
        for (cases) |tc| {
            try arena.reset();
            const m_u32: u32 = @intCast(tc.depths.len);
            const m: i32 = @intCast(m_u32);
            const n_depths: i32 = @intCast(@min(tc.max_depth + 1, m_u32));

            const probe_t = try arena.allocTensor(&.{ 1, 1, m, 64 }, .float32);
            const depth_ang_ref = try arena.allocTensor(&.{ m, 64 }, .float32);
            const depth_ang_opt = try arena.allocTensor(&.{ m, 64 }, .float32);
            const out_ref = try arena.allocTensor(&.{ m, 64 }, .float32);
            const out_opt = try arena.allocTensor(&.{ m, 64 }, .float32);
            const depth_idx = try arena.allocTensor(&.{m}, .int32);

            const p_s = probe_t.hostSlice(f32).?;
            for (0..tc.depths.len) |r| {
                const row = p_s[r * 64 .. (r + 1) * 64];
                @memset(row[0..32], 1.0);
                @memset(row[32..64], 0.0);
                depth_idx.hostSlice(i32).?[r] = @intCast(tc.depths[r]);
            }
            @memset(out_ref.hostSlice(u32).?, 0xDEAD_BEEF);
            @memset(out_opt.hostSlice(u32).?, 0xCAFE_BABE);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginComputeConcurrent();

            // Legacy m-copy path: rope(m) + m separate copyStrided dispatches.
            var depth_ref_4d = try qs.Tensor.initContiguous(depth_ang_ref.mtlBuf(), depth_ang_ref.byteOffset(), depth_ang_ref.hostPtr(), &.{ 1, 1, m, 64 }, .float32);
            depth_ref_4d.owner = depth_ang_ref.owner;
            try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, probe_t, depth_ref_4d, 64, false, theta, 1.0, kv_pos, .mlx);
            enc.memoryBarrierBuffers();
            for (0..tc.depths.len) |r| {
                const d_idx: usize = @intCast(tc.depths[r]);
                const src_adv = try depth_ang_ref.advanceBytes(d_idx * 64 * 4);
                var src_row = try qs.Tensor.initContiguous(src_adv.mtlBuf(), src_adv.byteOffset(), src_adv.hostPtr(), &.{ 1, 64 }, .float32);
                src_row.owner = src_adv.owner;
                const dst_adv = try out_ref.advanceBytes(r * 64 * 4);
                var dst_row = try qs.Tensor.initContiguous(dst_adv.mtlBuf(), dst_adv.byteOffset(), dst_adv.hostPtr(), &.{ 1, 64 }, .float32);
                dst_row.owner = dst_adv.owner;
                try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, src_row, dst_row);
            }

            // Optimized single-dispatch path: rope(n_depths) + 1 native .float32 encodeRowGatherF32 (F11).
            var probe_nd = try qs.Tensor.initContiguous(probe_t.mtlBuf(), probe_t.byteOffset(), probe_t.hostPtr(), &.{ 1, 1, n_depths, 64 }, .float32);
            probe_nd.owner = probe_t.owner;
            var depth_opt_4d = try qs.Tensor.initContiguous(depth_ang_opt.mtlBuf(), depth_ang_opt.byteOffset(), depth_ang_opt.hostPtr(), &.{ 1, 1, n_depths, 64 }, .float32);
            depth_opt_4d.owner = depth_ang_opt.owner;
            try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, probe_nd, depth_opt_4d, 64, false, theta, 1.0, kv_pos, .mlx);
            enc.memoryBarrierBuffers();

            var src_f32 = try qs.Tensor.initContiguous(depth_ang_opt.mtlBuf(), depth_ang_opt.byteOffset(), depth_ang_opt.hostPtr(), &.{ n_depths, 64 }, .float32);
            src_f32.owner = depth_ang_opt.owner;
            var dst_f32 = try qs.Tensor.initContiguous(out_opt.mtlBuf(), out_opt.byteOffset(), out_opt.hostPtr(), &.{ m, 64 }, .float32);
            dst_f32.owner = out_opt.owner;
            _ = try qwen4_model.dispatch.encodeRowGatherF32(ctx.dev, &ctx.pipelines, &enc, .{
                .src = src_f32,
                .row_idx = depth_idx,
                .dst = dst_f32,
                .src_rows = @intCast(n_depths),
                .n_rows = m_u32,
                .width = 64,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqualSlices(u32, out_ref.hostSlice(u32).?, out_opt.hostSlice(u32).?);
        }
    }
    // Fail-closed dtype contract: encodeRowGatherF32 MUST reject .bfloat16 tensors.
    {
        try arena.reset();
        const bad_bf16 = try arena.allocTensor(&.{ 2, 64 }, .bfloat16);
        const good_f32 = try arena.allocTensor(&.{ 2, 64 }, .float32);
        const idx = try arena.allocTensor(&.{2}, .int32);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidDType, qwen4_model.dispatch.encodeRowGatherF32(ctx.dev, &ctx.pipelines, &enc, .{
            .src = bad_bf16,
            .row_idx = idx,
            .dst = good_f32,
            .src_rows = 2,
            .n_rows = 2,
            .width = 64,
        }));
        enc.end();
        cb.release();
    }
    std.debug.print("[issue70-polish] Branching-tree RoPE RowGatherF32 PASS (0-ULP across m=4/12/16/32)\n", .{});
}
