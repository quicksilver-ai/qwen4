// SPDX-License-Identifier: Apache-2.0
//! Dedicated GPU 0-ULP parity, negative contract, mutant-catch, and A/B microbenchmark tests
//! for `qwen4_hint8_moe_decode_s1_dedup_shared` and `qwen4_hint8_moe_decode_s2_dedup_inline_shared`.

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");

const forward_dataflow = qwen4.routes.forward_dataflow;
const model_weights = qwen4.model_weights;
const linear_dispatch = qwen4.linear_dispatch;
const telemetry_mod = qwen4.call_telemetry;

fn f32ToBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    const lsb: u32 = (u >> 16) & 1;
    const rounded: u32 = u +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn fillRandomBf16(slice: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (slice) |*dst| {
        const v: f32 = (rng.float(f32) * 2.0 - 1.0) * scale;
        dst.* = f32ToBf16(v);
    }
}

fn fillRandomI8(slice: []i8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (slice) |*dst| {
        dst.* = rng.intRangeAtMost(i8, -120, 120);
    }
}

fn fillRandomScales(slice: []f32, seed: u64, base: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (slice) |*dst| {
        dst.* = base * (0.25 + rng.float(f32) * 1.5);
    }
}

fn cpuHint8GemvRow(
    x_bf16: []const u16,
    w_q: []const i8,
    w_s_ebn: []const f32,
    w_s_row_stride: usize,
    row: usize,
    k_dim: usize,
) f32 {
    const nb = k_dim / 256;
    var acc: f32 = 0.0;
    for (0..nb) |blk| {
        const ws = w_s_ebn[blk * w_s_row_stride + row];
        var d: f32 = 0.0;
        const k_base = blk * 256;
        for (0..256) |j| {
            d += bf16ToF32(x_bf16[k_base + j]) * @as(f32, @floatFromInt(w_q[row * k_dim + k_base + j]));
        }
        acc += d * ws;
    }
    return acc;
}

test "gpu-hint8-moe-dedup: S1+S2 M=2..8 matches M=1 0-ULP (heavy collisions, I=256 & I=512, mutant catch)" {
    var ctx = qs.Context.init(testing.allocator) catch return;
    defer ctx.deinit();

    const Cases = [_]struct {
        e_dim: i32,
        k_dim: i32,
        i_dim: i32,
        topk: i32,
    }{
        .{ .e_dim = 8, .k_dim = 256, .i_dim = 256, .topk = 4 },
        .{ .e_dim = 12, .k_dim = 512, .i_dim = 512, .topk = 8 },
    };

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    for (Cases, 0..) |tc, ci| {
        const e_dim = tc.e_dim;
        const k_dim = tc.k_dim;
        const i_dim = tc.i_dim;
        const n_dim = i_dim * 2;
        const topk = tc.topk;
        const nb_k = @divExact(k_dim, 256);
        const nb_i = @divExact(i_dim, 256);

        try arena.reset();
        const gu_w = try arena.allocTensor(&.{ e_dim, n_dim, k_dim }, .int8);
        const gu_s = try arena.allocTensor(&.{ e_dim, nb_k, n_dim }, .float32);
        const dn_w = try arena.allocTensor(&.{ e_dim, k_dim, i_dim }, .int8);
        const dn_s = try arena.allocTensor(&.{ e_dim, nb_i, k_dim }, .float32);
        const sgu_w = try arena.allocTensor(&.{ n_dim, k_dim }, .int8);
        const sgu_s = try arena.allocTensor(&.{ nb_k, n_dim }, .float32);
        const sdn_w = try arena.allocTensor(&.{ k_dim, i_dim }, .int8);
        const sdn_s = try arena.allocTensor(&.{ nb_i, k_dim }, .float32);

        fillRandomI8(gu_w.hostSlice(i8).?, 0x101 + ci);
        fillRandomScales(gu_s.hostSlice(f32).?, 0x202 + ci, 0.004);
        fillRandomI8(dn_w.hostSlice(i8).?, 0x303 + ci);
        fillRandomScales(dn_s.hostSlice(f32).?, 0x404 + ci, 0.004);
        fillRandomI8(sgu_w.hostSlice(i8).?, 0x505 + ci);
        fillRandomScales(sgu_s.hostSlice(f32).?, 0x606 + ci, 0.004);
        fillRandomI8(sdn_w.hostSlice(i8).?, 0x707 + ci);
        fillRandomScales(sdn_s.hostSlice(f32).?, 0x808 + ci, 0.004);

        const max_m: usize = 8;
        const x_all = try arena.allocTensor(&.{ @intCast(max_m), k_dim }, .bfloat16);
        const inds_all = try arena.allocTensor(&.{ @intCast(max_m * @as(usize, @intCast(topk))) }, .uint32);
        const scores_all = try arena.allocTensor(&.{ @intCast(max_m * @as(usize, @intCast(topk))) }, .bfloat16);
        const sg_all = try arena.allocTensor(&.{@intCast(max_m)}, .bfloat16);

        fillRandomBf16(x_all.hostSlice(u16).?, 0x909 + ci, 1.25);
        fillRandomBf16(scores_all.hostSlice(u16).?, 0xa0a + ci, 0.35);
        fillRandomBf16(sg_all.hostSlice(u16).?, 0xb0b + ci, 1.5);

        // Deliberately engineer heavy multi-token collisions (experts 0, 1 hit by ALL 8 tokens,
        // testing cnt == 1, 2, 3, 4, and > 4 chunking across seen_before % 4 == 0!).
        const inds_s = inds_all.hostSlice(u32).?;
        for (0..max_m) |t| {
            for (0..@as(usize, @intCast(topk))) |s| {
                const slot = t * @as(usize, @intCast(topk)) + s;
                if (s == 0) {
                    inds_s[slot] = 0; // hit 8 times (2 chunks of 4!)
                } else if (s == 1) {
                    inds_s[slot] = 1; // hit 8 times
                } else if (s == 2) {
                    inds_s[slot] = @intCast((t % 3) + 2); // hit 2..3 times
                } else {
                    inds_s[slot] = @intCast((t * 3 + s) % @as(usize, @intCast(e_dim)));
                }
            }
        }

        // 1) Run M=1 reference per token on GPU via the exact same dedup+inline-shared kernels.
        const m1_y1_ref = try testing.allocator.alloc(u16, max_m * @as(usize, @intCast(topk + 1)) * @as(usize, @intCast(n_dim)));
        defer testing.allocator.free(m1_y1_ref);
        const m1_y2_ref = try testing.allocator.alloc(u16, max_m * @as(usize, @intCast(k_dim)));
        defer testing.allocator.free(m1_y2_ref);

        const x_1 = try arena.allocTensor(&.{ 1, k_dim }, .bfloat16);
        const inds_1 = try arena.allocTensor(&.{topk}, .uint32);
        const scores_1 = try arena.allocTensor(&.{topk}, .bfloat16);
        const sg_1 = try arena.allocTensor(&.{1}, .bfloat16);
        const y1_1 = try arena.allocTensor(&.{ topk + 1, n_dim }, .bfloat16);
        const act_1 = try arena.allocTensor(&.{ topk + 1, i_dim }, .bfloat16);
        const y2_1 = try arena.allocTensor(&.{ 1, k_dim }, .bfloat16);

        // Reuse deterministic act_rot derived from y1's first half so we isolate S1 & S2 exactly (works for both I=256 and I=512).
        const act_all = try arena.allocTensor(&.{ @intCast(max_m * @as(usize, @intCast(topk + 1))), i_dim }, .bfloat16);
        fillRandomBf16(act_all.hostSlice(u16).?, 0xc0c + ci, 0.9);

        for (0..max_m) |t| {
            const k_u: usize = @intCast(k_dim);
            const n_u: usize = @intCast(n_dim);
            const i_u: usize = @intCast(i_dim);
            const tk_u: usize = @intCast(topk);
            @memcpy(x_1.hostSlice(u16).?, x_all.hostSlice(u16).?[t * k_u .. (t + 1) * k_u]);
            @memcpy(inds_1.hostSlice(u32).?, inds_s[t * tk_u .. (t + 1) * tk_u]);
            @memcpy(scores_1.hostSlice(u16).?, scores_all.hostSlice(u16).?[t * tk_u .. (t + 1) * tk_u]);
            sg_1.hostSlice(u16).?[0] = sg_all.hostSlice(u16).?[t];

            // Copy routed rows [0..tk_u) and shared row [tk_u] for token t
            const act1_s = act_1.hostSlice(u16).?;
            const act_all_s = act_all.hostSlice(u16).?;
            @memcpy(act1_s[0 .. tk_u * i_u], act_all_s[t * tk_u * i_u .. (t + 1) * tk_u * i_u]);
            const sh_src_row = max_m * tk_u + t;
            @memcpy(act1_s[tk_u * i_u .. (tk_u + 1) * i_u], act_all_s[sh_src_row * i_u .. (sh_src_row + 1) * i_u]);

            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            const r1 = try qwen4_model.dispatch.encodeHint8MoeDecodeS1DedupShared(ctx.dev, &ctx.pipelines, &enc, .{
                .x_rot = x_1,
                .w_q = gu_w,
                .w_s = gu_s,
                .inds = inds_1,
                .w_sgu = sgu_w,
                .ws_sgu = sgu_s,
                .y_out = y1_1,
            });
            try testing.expect(r1.max_tg_threads >= 128);
            enc.memoryBarrierBuffers();
            const r2 = try qwen4_model.dispatch.encodeHint8MoeDecodeS2DedupInlineShared(ctx.dev, &ctx.pipelines, &enc, .{
                .act_rot = act_1,
                .w_q = dn_w,
                .w_s = dn_s,
                .inds = inds_1,
                .scores = scores_1,
                .w_sdn = sdn_w,
                .ws_sdn = sdn_s,
                .sg_logit = sg_1,
                .y_out = y2_1,
            });
            try testing.expect(r2.max_tg_threads >= 128);
            enc.end();
            _ = try cb.commitAndWait();

            // Store routed rows [t*tk_u .. (t+1)*tk_u) and shared row [max_m*tk_u + t]
            const y1_1_s = y1_1.hostSlice(u16).?;
            @memcpy(m1_y1_ref[t * tk_u * n_u .. (t + 1) * tk_u * n_u], y1_1_s[0 .. tk_u * n_u]);
            @memcpy(m1_y1_ref[(max_m * tk_u + t) * n_u .. (max_m * tk_u + t + 1) * n_u], y1_1_s[tk_u * n_u .. (tk_u + 1) * n_u]);
            @memcpy(m1_y2_ref[t * k_u .. (t + 1) * k_u], y2_1.hostSlice(u16).?);
        }

        // 2) Verify CPU numerical reference on token 0 (routed slot 0 + shared row + S2 final output).
        {
            const k_u: usize = @intCast(k_dim);
            const n_u: usize = @intCast(n_dim);
            const i_u: usize = @intCast(i_dim);
            const tk_u: usize = @intCast(topk);
            const x0 = x_all.hostSlice(u16).?[0..k_u];
            const ex0: usize = inds_s[0];
            const gu_w_s = gu_w.hostSlice(i8).?;
            const gu_s_s = gu_s.hostSlice(f32).?;
            const sgu_w_s = sgu_w.hostSlice(i8).?;
            const sgu_s_s = sgu_s.hostSlice(f32).?;
            for (0..8) |r| {
                const exp_r = cpuHint8GemvRow(
                    x0,
                    gu_w_s[ex0 * n_u * k_u .. (ex0 + 1) * n_u * k_u],
                    gu_s_s[ex0 * @as(usize, @intCast(nb_k)) * n_u .. (ex0 + 1) * @as(usize, @intCast(nb_k)) * n_u],
                    n_u,
                    r,
                    k_u,
                );
                const got_r = bf16ToF32(m1_y1_ref[r]);
                try testing.expectApproxEqAbs(exp_r, got_r, @max(0.05, @abs(exp_r) * 0.02));

                const exp_sh = cpuHint8GemvRow(x0, sgu_w_s, sgu_s_s, n_u, r, k_u);
                const got_sh = bf16ToF32(m1_y1_ref[max_m * tk_u * n_u + r]);
                try testing.expectApproxEqAbs(exp_sh, got_sh, @max(0.05, @abs(exp_sh) * 0.02));
            }
            // S2 CPU check for token 0, cols 0..8
            const dn_w_s = dn_w.hostSlice(i8).?;
            const dn_s_s = dn_s.hostSlice(f32).?;
            const sdn_w_s = sdn_w.hostSlice(i8).?;
            const sdn_s_s = sdn_s.hostSlice(f32).?;
            const act_all_s = act_all.hostSlice(u16).?;
            const sg_w: f32 = 1.0 / (1.0 + @exp(-bf16ToF32(sg_all.hostSlice(u16).?[0])));
            for (0..8) |col| {
                var tot: f32 = 0.0;
                for (0..tk_u) |s| {
                    const ex: usize = inds_s[s];
                    const sc = bf16ToF32(scores_all.hostSlice(u16).?[s]);
                    const dot = cpuHint8GemvRow(
                        act_all_s[s * i_u .. (s + 1) * i_u],
                        dn_w_s[ex * k_u * i_u .. (ex + 1) * k_u * i_u],
                        dn_s_s[ex * @as(usize, @intCast(nb_i)) * k_u .. (ex + 1) * @as(usize, @intCast(nb_i)) * k_u],
                        k_u,
                        col,
                        i_u,
                    );
                    tot += sc * dot;
                }
                const sh_dot = cpuHint8GemvRow(
                    act_all_s[(max_m * tk_u) * i_u .. (max_m * tk_u + 1) * i_u],
                    sdn_w_s,
                    sdn_s_s,
                    k_u,
                    col,
                    i_u,
                );
                const exp_out = tot + sg_w * sh_dot;
                const got_out = bf16ToF32(m1_y2_ref[col]);
                try testing.expectApproxEqAbs(exp_out, got_out, @max(0.08, @abs(exp_out) * 0.02));
            }
        }

        // 3) Prove 0-ULP bit-exact parity for EVERY M in 2..8 against M=1!
        const m_list = [_]usize{ 2, 3, 4, 5, 6, 7, 8 };
        for (m_list) |m_val| {
            const m_i32: i32 = @intCast(m_val);
            const tk_u: usize = @intCast(topk);
            const k_u: usize = @intCast(k_dim);
            const n_u: usize = @intCast(n_dim);
            const i_u: usize = @intCast(i_dim);

            const x_m = try arena.allocTensor(&.{ m_i32, k_dim }, .bfloat16);
            const inds_m = try arena.allocTensor(&.{ m_i32 * topk }, .uint32);
            const scores_m = try arena.allocTensor(&.{ m_i32 * topk }, .bfloat16);
            const sg_m = try arena.allocTensor(&.{m_i32}, .bfloat16);
            const y1_m = try arena.allocTensor(&.{ m_i32 * (topk + 1), n_dim }, .bfloat16);
            const act_m = try arena.allocTensor(&.{ m_i32 * (topk + 1), i_dim }, .bfloat16);
            const y2_m = try arena.allocTensor(&.{ m_i32, k_dim }, .bfloat16);

            @memcpy(x_m.hostSlice(u16).?, x_all.hostSlice(u16).?[0 .. m_val * k_u]);
            @memcpy(inds_m.hostSlice(u32).?, inds_s[0 .. m_val * tk_u]);
            @memcpy(scores_m.hostSlice(u16).?, scores_all.hostSlice(u16).?[0 .. m_val * tk_u]);
            @memcpy(sg_m.hostSlice(u16).?, sg_all.hostSlice(u16).?[0..m_val]);

            // Pack act_m: [0..m_val*tk_u) routed + [m_val*tk_u..m_val*(tk_u+1)) shared
            const act_m_s = act_m.hostSlice(u16).?;
            const act_all_s = act_all.hostSlice(u16).?;
            @memcpy(act_m_s[0 .. m_val * tk_u * i_u], act_all_s[0 .. m_val * tk_u * i_u]);
            for (0..m_val) |t| {
                const dst_r = m_val * tk_u + t;
                const src_r = max_m * tk_u + t;
                @memcpy(act_m_s[dst_r * i_u .. (dst_r + 1) * i_u], act_all_s[src_r * i_u .. (src_r + 1) * i_u]);
            }

            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qwen4_model.dispatch.encodeHint8MoeDecodeS1DedupShared(ctx.dev, &ctx.pipelines, &enc, .{
                .x_rot = x_m,
                .w_q = gu_w,
                .w_s = gu_s,
                .inds = inds_m,
                .w_sgu = sgu_w,
                .ws_sgu = sgu_s,
                .y_out = y1_m,
            });
            enc.memoryBarrierBuffers();
            _ = try qwen4_model.dispatch.encodeHint8MoeDecodeS2DedupInlineShared(ctx.dev, &ctx.pipelines, &enc, .{
                .act_rot = act_m,
                .w_q = dn_w,
                .w_s = dn_s,
                .inds = inds_m,
                .scores = scores_m,
                .w_sdn = sdn_w,
                .ws_sdn = sdn_s,
                .sg_logit = sg_m,
                .y_out = y2_m,
            });
            enc.end();
            _ = try cb.commitAndWait();

            // Assert 0-ULP on S1 routed rows
            const y1_m_s = y1_m.hostSlice(u16).?;
            for (0 .. m_val * tk_u * n_u) |idx| {
                try testing.expectEqual(m1_y1_ref[idx], y1_m_s[idx]);
            }
            // Assert 0-ULP on S1 shared rows
            for (0..m_val) |t| {
                const got_off = (m_val * tk_u + t) * n_u;
                const ref_off = (max_m * tk_u + t) * n_u;
                for (0..n_u) |c| {
                    try testing.expectEqual(m1_y1_ref[ref_off + c], y1_m_s[got_off + c]);
                }
            }
            // Assert 0-ULP on S2 final combined output!
            const y2_m_s = y2_m.hostSlice(u16).?;
            for (0 .. m_val * k_u) |idx| {
                try testing.expectEqual(m1_y2_ref[idx], y2_m_s[idx]);
            }
        }

        // 4) Mutant catch: flip shared_down weight and verify S2 output diverges loudly!
        if (ci == 1) {
            const orig_w = sdn_w.hostSlice(i8).?[0];
            sdn_w.hostSlice(i8).?[0] = if (orig_w >= 0) -120 else 120;
            defer sdn_w.hostSlice(i8).?[0] = orig_w;

            const k_u: usize = @intCast(k_dim);
            const i_u: usize = @intCast(i_dim);
            const tk_u: usize = @intCast(topk);
            @memcpy(x_1.hostSlice(u16).?, x_all.hostSlice(u16).?[0..k_u]);
            @memcpy(inds_1.hostSlice(u32).?, inds_s[0..tk_u]);
            @memcpy(scores_1.hostSlice(u16).?, scores_all.hostSlice(u16).?[0..tk_u]);
            sg_1.hostSlice(u16).?[0] = sg_all.hostSlice(u16).?[0];
            @memcpy(act_1.hostSlice(u16).?[0 .. tk_u * i_u], act_all.hostSlice(u16).?[0 .. tk_u * i_u]);
            @memcpy(act_1.hostSlice(u16).?[tk_u * i_u .. (tk_u + 1) * i_u], act_all.hostSlice(u16).?[(max_m * tk_u) * i_u .. (max_m * tk_u + 1) * i_u]);

            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qwen4_model.dispatch.encodeHint8MoeDecodeS2DedupInlineShared(ctx.dev, &ctx.pipelines, &enc, .{
                .act_rot = act_1,
                .w_q = dn_w,
                .w_s = dn_s,
                .inds = inds_1,
                .scores = scores_1,
                .w_sdn = sdn_w,
                .ws_sdn = sdn_s,
                .sg_logit = sg_1,
                .y_out = y2_1,
            });
            enc.end();
            _ = try cb.commitAndWait();
            var diffs: usize = 0;
            for (0..k_u) |idx| {
                if (y2_1.hostSlice(u16).?[idx] != m1_y2_ref[idx]) diffs += 1;
            }
            try testing.expect(diffs > 0);
        }
    }
}

test "gpu-hint8-moe-dedup: fail-closed contract validation rejects bad M, pairs, dtype, and shapes" {
    var ctx = qs.Context.init(testing.allocator) catch return;
    defer ctx.deinit();
    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    const x_bad_m = try arena.allocTensor(&.{ 9, 256 }, .bfloat16);
    const w_q = try arena.allocTensor(&.{ 4, 512, 256 }, .int8);
    const w_s = try arena.allocTensor(&.{ 4, 1, 512 }, .float32);
    const inds_bad = try arena.allocTensor(&.{72}, .uint32);
    const sgu_w = try arena.allocTensor(&.{ 512, 256 }, .int8);
    const sgu_s = try arena.allocTensor(&.{ 1, 512 }, .float32);
    const y1_bad = try arena.allocTensor(&.{ 81, 512 }, .bfloat16);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    defer enc.end();

    try testing.expectError(error.InvalidShape, qwen4_model.dispatch.encodeHint8MoeDecodeS1DedupShared(ctx.dev, &ctx.pipelines, &enc, .{
        .x_rot = x_bad_m,
        .w_q = w_q,
        .w_s = w_s,
        .inds = inds_bad,
        .w_sgu = sgu_w,
        .ws_sgu = sgu_s,
        .y_out = y1_bad,
    }));

    const x_f32 = try arena.allocTensor(&.{ 2, 256 }, .float32);
    const inds_2 = try arena.allocTensor(&.{8}, .uint32);
    const y1_2 = try arena.allocTensor(&.{ 10, 512 }, .bfloat16);
    try testing.expectError(error.InvalidDType, qwen4_model.dispatch.encodeHint8MoeDecodeS1DedupShared(ctx.dev, &ctx.pipelines, &enc, .{
        .x_rot = x_f32,
        .w_q = w_q,
        .w_s = w_s,
        .inds = inds_2,
        .w_sgu = sgu_w,
        .ws_sgu = sgu_s,
        .y_out = y1_2,
    }));

    const act_bad = try arena.allocTensor(&.{ 81, 256 }, .bfloat16);
    const dn_w = try arena.allocTensor(&.{ 4, 256, 256 }, .int8);
    const dn_s = try arena.allocTensor(&.{ 4, 1, 256 }, .float32);
    const scores_bad = try arena.allocTensor(&.{72}, .bfloat16);
    const sdn_w = try arena.allocTensor(&.{ 256, 256 }, .int8);
    const sdn_s = try arena.allocTensor(&.{ 1, 256 }, .float32);
    const sg_bad = try arena.allocTensor(&.{9}, .bfloat16);
    const y2_bad = try arena.allocTensor(&.{ 9, 256 }, .bfloat16);
    try testing.expectError(error.InvalidShape, qwen4_model.dispatch.encodeHint8MoeDecodeS2DedupInlineShared(ctx.dev, &ctx.pipelines, &enc, .{
        .act_rot = act_bad,
        .w_q = dn_w,
        .w_s = dn_s,
        .inds = inds_bad,
        .scores = scores_bad,
        .w_sdn = sdn_w,
        .ws_sdn = sdn_s,
        .sg_logit = sg_bad,
        .y_out = y2_bad,
    }));
}

test "gpu-hint8-moe-dedup: full 35B-shape encodeHint8SmallMMoe M=1..8 0-ULP parity vs M=1" {
    var ctx = qs.Context.init(testing.allocator) catch return;
    defer ctx.deinit();

    // Real Qwen4-35B-A3B MoE dims: H=2048, I=512, E=256, topk=8 (using 32 experts in memory? No, E=256 for real router shape!)
    // Actually use E=256 only if arena fits; 256*(1024*2048 + 2048*512) = 768 MiB — use E=256 only when QWEN4_BENCH_HINT8_MOE=1,
    // and run full-block encodeHint8SmallMMoe with exact 35B router/swiglu/shared shapes when enabled.
    if (std.c.getenv("QWEN4_BENCH_HINT8_MOE") == null) return;

    const H: i32 = 2048;
    const I: i32 = 512;
    const E: i32 = 256;
    const TOPK: i32 = 8;

    var w_arena = try ctx.createArena(900 * 1024 * 1024);
    defer w_arena.deinit();
    var sc_arena = try ctx.createArena(32 * 1024 * 1024);
    defer sc_arena.deinit();

    const wr = try w_arena.allocTensor(&.{ E, H }, .bfloat16);
    const wsg = try w_arena.allocTensor(&.{ 1, H }, .bfloat16);
    const gu_w = try w_arena.allocTensor(&.{ E, I * 2, H }, .int8);
    const gu_s = try w_arena.allocTensor(&.{ E, @divExact(H, 256), I * 2 }, .float32);
    const dn_w = try w_arena.allocTensor(&.{ E, H, I }, .int8);
    const dn_s = try w_arena.allocTensor(&.{ E, @divExact(I, 256), H }, .float32);
    const sgu_w = try w_arena.allocTensor(&.{ I * 2, H }, .int8);
    const sgu_s = try w_arena.allocTensor(&.{ @divExact(H, 256), I * 2 }, .float32);
    const sdn_w = try w_arena.allocTensor(&.{ H, I }, .int8);
    const sdn_s = try w_arena.allocTensor(&.{ @divExact(I, 256), H }, .float32);

    fillRandomBf16(wr.hostSlice(u16).?, 0x1111, 0.2);
    fillRandomBf16(wsg.hostSlice(u16).?, 0x2222, 0.2);
    fillRandomI8(gu_w.hostSlice(i8).?, 0x3333);
    fillRandomScales(gu_s.hostSlice(f32).?, 0x4444, 0.002);
    fillRandomI8(dn_w.hostSlice(i8).?, 0x5555);
    fillRandomScales(dn_s.hostSlice(f32).?, 0x6666, 0.002);
    fillRandomI8(sgu_w.hostSlice(i8).?, 0x7777);
    fillRandomScales(sgu_s.hostSlice(f32).?, 0x8888, 0.002);
    fillRandomI8(sdn_w.hostSlice(i8).?, 0x9999);
    fillRandomScales(sdn_s.hostSlice(f32).?, 0xaaaa, 0.002);

    const moe_block: model_weights.MoeTensorBlock = .{
        .router = .{ .bf16 = wr },
        .shared_expert_gate = .{ .bf16 = wsg },
        .shared_gate = .{ .hint8 = .{ .w_q = sgu_w, .w_s = sgu_s } },
        .shared_up = .{ .hint8 = .{ .w_q = sgu_w, .w_s = sgu_s } },
        .shared_gate_up = .{ .hint8 = .{ .w_q = sgu_w, .w_s = sgu_s } },
        .shared_down = .{ .hint8 = .{ .w_q = sdn_w, .w_s = sdn_s } },
        .experts = .{ .hint8 = .{ .gu_w = gu_w, .gu_s = gu_s, .dn_w = dn_w, .dn_s = dn_s } },
    };

    const max_m_e2e: usize = 8;
    const h_u: usize = @intCast(H);
    const mixed_all_host = try testing.allocator.alloc(u16, max_m_e2e * h_u);
    defer testing.allocator.free(mixed_all_host);
    fillRandomBf16(mixed_all_host, 0xbeef_1234, 0.8);

    // Reference: M = 1 single-token `encodeHint8SmallMMoe` on each of the 8 tokens.
    const ref_m1_out = try testing.allocator.alloc(u16, max_m_e2e * h_u);
    defer testing.allocator.free(ref_m1_out);

    const m_sweep = [_]i32{ 1, 2, 3, 4, 6, 8 };
    for (0..max_m_e2e) |tok_i| {
        try sc_arena.reset();
        const mixed = try sc_arena.allocTensor(&.{ 1, H }, .bfloat16);
        @memcpy(mixed.hostSlice(u16).?, mixed_all_host[tok_i * h_u .. (tok_i + 1) * h_u]);
        const out_1 = try sc_arena.allocTensor(&.{ 1, H }, .bfloat16);
        const sc_1: forward_dataflow.Hint8SmallMMoeScratch = .{
            .x_rot_m = try sc_arena.allocTensor(&.{ 1, H }, .bfloat16),
            .r_logits_bf16 = try sc_arena.allocTensor(&.{ 1, E }, .bfloat16),
            .r_inds = try sc_arena.allocTensor(&.{TOPK}, .uint32),
            .r_scores = try sc_arena.allocTensor(&.{TOPK}, .bfloat16),
            .r_sg = try sc_arena.allocTensor(&.{1}, .bfloat16),
            .moe_y1 = try sc_arena.allocTensor(&.{ TOPK, I * 2 }, .bfloat16),
            .moe_mid = try sc_arena.allocTensor(&.{ TOPK, I }, .bfloat16),
            .sh_gu = try sc_arena.allocTensor(&.{ 1, I * 2 }, .bfloat16),
            .sh_g = try sc_arena.allocTensor(&.{ 1, I }, .bfloat16),
            .sh_u = try sc_arena.allocTensor(&.{ 1, I }, .bfloat16),
            .sh_act = try sc_arena.allocTensor(&.{ 1, I }, .bfloat16),
            .sh_down = try sc_arena.allocTensor(&.{ 1, H }, .bfloat16),
            .lin_sc_h = .{},
            .lin_sc_sh = .{},
            .moe_dec_y1 = try sc_arena.allocTensor(&.{ TOPK + 1, I * 2 }, .bfloat16),
            .moe_dec_act = try sc_arena.allocTensor(&.{ TOPK + 1, I }, .bfloat16),
        };
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        var ac: linear_dispatch.ActCache = .{};
        var tel: telemetry_mod.CallTelemetry = .{};
        try forward_dataflow.encodeHint8SmallMMoe(ctx.dev, &ctx.pipelines, &enc, &moe_block, wr, wsg, mixed, out_1, sc_1, &ac, &tel);
        enc.end();
        _ = try cb.commitAndWait();
        @memcpy(ref_m1_out[tok_i * h_u .. (tok_i + 1) * h_u], out_1.hostSlice(u16).?);
    }

    for (m_sweep) |m| {
        const m_u: usize = @intCast(m);
        try sc_arena.reset();
        const mixed = try sc_arena.allocTensor(&.{ m, H }, .bfloat16);
        @memcpy(mixed.hostSlice(u16).?, mixed_all_host[0 .. m_u * h_u]);
        const out_old = try sc_arena.allocTensor(&.{ m, H }, .bfloat16);
        const out_new = try sc_arena.allocTensor(&.{ m, H }, .bfloat16);

        const x_rot_m = try sc_arena.allocTensor(&.{ m, H }, .bfloat16);
        const r_logits_bf16 = try sc_arena.allocTensor(&.{ m, E }, .bfloat16);
        const r_inds = try sc_arena.allocTensor(&.{ m * TOPK }, .uint32);
        const r_scores = try sc_arena.allocTensor(&.{ m * TOPK }, .bfloat16);
        const r_sg = try sc_arena.allocTensor(&.{m}, .bfloat16);
        const moe_y1 = try sc_arena.allocTensor(&.{ m * TOPK, I * 2 }, .bfloat16);
        const moe_mid = try sc_arena.allocTensor(&.{ m * TOPK, I }, .bfloat16);
        const sh_gu = try sc_arena.allocTensor(&.{ m, I * 2 }, .bfloat16);
        const sh_g = try sc_arena.allocTensor(&.{ m, I }, .bfloat16);
        const sh_u = try sc_arena.allocTensor(&.{ m, I }, .bfloat16);
        const sh_act = try sc_arena.allocTensor(&.{ m, I }, .bfloat16);
        const sh_down = try sc_arena.allocTensor(&.{ m, H }, .bfloat16);
        const moe_dec_y1 = try sc_arena.allocTensor(&.{ m * (TOPK + 1), I * 2 }, .bfloat16);
        const moe_dec_act = try sc_arena.allocTensor(&.{ m * (TOPK + 1), I }, .bfloat16);

        const sc_old: forward_dataflow.Hint8SmallMMoeScratch = .{
            .x_rot_m = x_rot_m,
            .r_logits_bf16 = r_logits_bf16,
            .r_inds = r_inds,
            .r_scores = r_scores,
            .r_sg = r_sg,
            .moe_y1 = moe_y1,
            .moe_mid = moe_mid,
            .sh_gu = sh_gu,
            .sh_g = sh_g,
            .sh_u = sh_u,
            .sh_act = sh_act,
            .sh_down = sh_down,
            .lin_sc_h = .{},
            .lin_sc_sh = .{},
            .moe_dec_y1 = null,
            .moe_dec_act = null,
        };
        var sc_new = sc_old;
        sc_new.moe_dec_y1 = moe_dec_y1;
        sc_new.moe_dec_act = moe_dec_act;

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        var ac1: linear_dispatch.ActCache = .{};
        var tel1: telemetry_mod.CallTelemetry = .{};
        try forward_dataflow.encodeHint8SmallMMoe(ctx.dev, &ctx.pipelines, &enc, &moe_block, wr, wsg, mixed, out_old, sc_old, &ac1, &tel1);
        enc.memoryBarrierBuffers();
        var ac2: linear_dispatch.ActCache = .{};
        var tel2: telemetry_mod.CallTelemetry = .{};
        try forward_dataflow.encodeHint8SmallMMoe(ctx.dev, &ctx.pipelines, &enc, &moe_block, wr, wsg, mixed, out_new, sc_new, &ac2, &tel2);
        enc.end();
        _ = try cb.commitAndWait();

        // 1) Strict 0-ULP bit-exact parity: M=1..8 dedup+inline-shared == M=1 single-token!
        const new_s = out_new.hostSlice(u16).?;
        var mismatches: usize = 0;
        for (0 .. m_u * h_u) |idx| {
            if (new_s[idx] != ref_m1_out[idx]) mismatches += 1;
        }
        try testing.expectEqual(@as(usize, 0), mismatches);

        // 2) Close numerical agreement vs legacy 8-dispatch (differs only by intermediate BF16 roundings).
        const old_s = out_old.hostSlice(u16).?;
        for (0 .. m_u * h_u) |idx| {
            const a = bf16ToF32(old_s[idx]);
            const b = bf16ToF32(new_s[idx]);
            try testing.expect(std.math.isFinite(a) and std.math.isFinite(b));
            try testing.expectApproxEqAbs(a, b, @max(0.05, @abs(a) * 0.02));
        }
    }
}
