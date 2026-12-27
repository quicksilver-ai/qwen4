// SPDX-License-Identifier: Apache-2.0
//! Dedicated GPU 0-ULP parity & edge-case tests for quicksilver-ai/qwen4#70 Item 5
//! (KGDAG micro-polish):
//!   1. `TopKFiniteF32` (warp-register bitonic networks, 3-barrier Stage 1, 16-SG 4-barrier Stage 2,
//!      1-barrier `k_req == 1` fast path): exhaustive 0-ULP parity across `k_req in {1, 2, 8, 20, 31, 32, 33, 48, 63, 64}`,
//!      multi-way & +/-0.0 ties, worst-case strictly increasing logits, tiny/large vocab, `suppress_mask`
//!      (including all-suppressed and masked NaN/Inf), +/-Inf & NaN detection, negative contracts, and mutant catch.
//!   2. Branching-tree RoPE single-dispatch `encodeRowGatherF32` vs legacy `m`-copy `copyStrided`
//!      0-ULP bit-exact parity across varied branching trees (`m = 4, 12, 16, 32`) and `kv_pos`.

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");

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
            try qs_ops.ops.rope(ctx.dev, &ctx.pipelines, &enc, probe_t, depth_ref_4d, 64, false, theta, 1.0, kv_pos, .mlx);
            enc.memoryBarrierBuffers();
            for (0..tc.depths.len) |r| {
                const d_idx: usize = @intCast(tc.depths[r]);
                const src_adv = try depth_ang_ref.advanceBytes(d_idx * 64 * 4);
                var src_row = try qs.Tensor.initContiguous(src_adv.mtlBuf(), src_adv.byteOffset(), src_adv.hostPtr(), &.{ 1, 64 }, .float32);
                src_row.owner = src_adv.owner;
                const dst_adv = try out_ref.advanceBytes(r * 64 * 4);
                var dst_row = try qs.Tensor.initContiguous(dst_adv.mtlBuf(), dst_adv.byteOffset(), dst_adv.hostPtr(), &.{ 1, 64 }, .float32);
                dst_row.owner = dst_adv.owner;
                try qs_ops.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, src_row, dst_row);
            }

            // Optimized single-dispatch path: rope(n_depths) + 1 native .float32 encodeRowGatherF32 (F11).
            var probe_nd = try qs.Tensor.initContiguous(probe_t.mtlBuf(), probe_t.byteOffset(), probe_t.hostPtr(), &.{ 1, 1, n_depths, 64 }, .float32);
            probe_nd.owner = probe_t.owner;
            var depth_opt_4d = try qs.Tensor.initContiguous(depth_ang_opt.mtlBuf(), depth_ang_opt.byteOffset(), depth_ang_opt.hostPtr(), &.{ 1, 1, n_depths, 64 }, .float32);
            depth_opt_4d.owner = depth_ang_opt.owner;
            try qs_ops.ops.rope(ctx.dev, &ctx.pipelines, &enc, probe_nd, depth_opt_4d, 64, false, theta, 1.0, kv_pos, .mlx);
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

test "issue70 polish: PleGather host+device writes all 64 rows (4 tokens x 16 heads) matching CPU reference" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const NGRAM_SZ: u32 = 3;
    const HPN: u32 = 8;
    const N_HEADS: u32 = (NGRAM_SZ - 1) * HPN; // 16 heads
    const TOTAL_TOKS: u32 = 4; // 4 * 16 = 64 rows (>= 64 grid boundary)
    const DIM: u32 = 128;
    const ROW_BYTES: usize = DIM * 2;
    const EOS: u32 = 151645;

    const nh = try qwen4.ple_hash.NgramHash.init(151936, NGRAM_SZ, HPN, 64, 16, 42, 0, EOS);
    const total_rows: usize = @intCast(nh.total_rows);
    const pages = (total_rows * ROW_BYTES + 4095) / 4096;

    const table_t = try arena.allocTensor(&.{ @intCast(pages), 512 }, .uint64);
    const toks_t = try arena.allocTensor(&.{ @intCast(TOTAL_TOKS), @intCast(NGRAM_SZ) }, .uint32);
    const ids_2d_t = try arena.allocTensor(&.{ 1, @intCast(TOTAL_TOKS) }, .int32);
    const prev_hist_t = try arena.allocTensor(&.{ 1, @intCast(NGRAM_SZ - 1) }, .uint32);
    const params_t = try arena.allocTensor(&.{81}, .int64);
    const out_host_t = try arena.allocTensor(&.{ @intCast(TOTAL_TOKS), @intCast(N_HEADS), @intCast(DIM) }, .bfloat16);
    const out_dev_t = try arena.allocTensor(&.{ @intCast(TOTAL_TOKS), @intCast(N_HEADS), @intCast(DIM) }, .bfloat16);

    const raw_bytes = std.mem.sliceAsBytes(table_t.hostSlice(u64).?);
    var rng = std.Random.DefaultPrng.init(0x7064_1604);
    const r = rng.random();
    for (0..total_rows) |ri| {
        for (0..DIM) |di| {
            const val = qs.f32ToBf16((r.float(f32) - 0.5) * 3.0);
            std.mem.writeInt(u16, raw_bytes[ri * ROW_BYTES + di * 2 ..][0..2], val, .little);
        }
    }

    const prev_s = prev_hist_t.hostSlice(u32).?;
    prev_s[0] = 517;
    prev_s[1] = 623;
    const ids_s = ids_2d_t.hostSlice(i32).?;
    const toks_s = toks_t.hostSlice(u32).?;
    const lane_ids = [_]u32{ 1001, 2003, 3007, 4019 };
    for (0..TOTAL_TOKS) |ti| {
        ids_s[ti] = @intCast(lane_ids[ti]);
        toks_s[ti * NGRAM_SZ + 0] = lane_ids[ti];
        for (1..NGRAM_SZ) |pos| {
            toks_s[ti * NGRAM_SZ + pos] = if (ti >= pos)
                lane_ids[ti - pos]
            else
                prev_s[(NGRAM_SZ - 1) + ti - pos];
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
    ps[6] = @intCast(ROW_BYTES);
    ps[7] = @intFromEnum(qwen4_model.dispatch.PleRowFormat.bf16);
    for (0..NGRAM_SZ) |k| ps[8 + k] = nh.multipliers[k];
    for (0..N_HEADS) |h| {
        ps[16 + h] = nh.vocab[h];
        ps[48 + h] = nh.offsets[h];
    }
    ps[80] = TOTAL_TOKS;

    @memset(out_host_t.hostSlice(u16).?, 0xDEAD);
    @memset(out_dev_t.hostSlice(u16).?, 0xBEEF);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, &enc, .{
        .table = table_t,
        .toks = toks_t,
        .params_i64 = params_t,
        .out = out_host_t,
    }, .{ .total_tokens = TOTAL_TOKS, .n_heads = N_HEADS, .dim = DIM, .ngram_sz = NGRAM_SZ, .format = .bf16 });
    _ = try qwen4_model.dispatch.encodePleGatherDevice(ctx.dev, &ctx.pipelines, &enc, .{
        .table = table_t,
        .ids_2d = ids_2d_t,
        .prev_hist = prev_hist_t,
        .params_i64 = params_t,
        .out = out_dev_t,
    }, .{ .total_tokens = TOTAL_TOKS, .n_heads = N_HEADS, .dim = DIM, .ngram_sz = NGRAM_SZ, .w_len = TOTAL_TOKS, .format = .bf16 });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualSlices(u16, out_host_t.hostSlice(u16).?, out_dev_t.hostSlice(u16).?);

    var lane_rows: [TOTAL_TOKS * N_HEADS]i64 = undefined;
    nh.rowIds(prev_s[0 .. NGRAM_SZ - 1], &lane_ids, &lane_rows);
    const out_s = out_host_t.hostSlice(u16).?;
    var exp_row: [DIM]u16 = undefined;
    for (0..TOTAL_TOKS) |ti| {
        for (0..N_HEADS) |h| {
            const row_id: usize = @intCast(lane_rows[ti * N_HEADS + h]);
            const row_raw = raw_bytes[row_id * ROW_BYTES .. (row_id + 1) * ROW_BYTES];
            for (0..DIM) |di| {
                exp_row[di] = std.mem.readInt(u16, row_raw[di * 2 ..][0..2], .little);
            }
            const got = out_s[(ti * N_HEADS + h) * DIM .. (ti * N_HEADS + h + 1) * DIM];
            try std.testing.expectEqualSlices(u16, &exp_row, got);
        }
    }
    std.debug.print("[issue70-polish] PleGather 4x16=64-row grid regression PASS (0-ULP host+device vs CPU)\n", .{});
}
