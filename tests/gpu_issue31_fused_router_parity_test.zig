// SPDX-License-Identifier: Apache-2.0
//! Issue #31 GPU parity test: both TurboNAX decode MoE routers (`encodeMoeRouterSoftmax` and
//! `encodeMoeRouterDecode`) rank BF16-rounded softmax probabilities with highest-index tie-break
//! (`davidtai/turbonax#135`), matching stock MLX 0.33.0 on 500 of 500 rows (0 mismatches),
//! including all 29 synthetic rows where BF16 probability rounding turns unequal logits into ties.
//!
//! Uses only compile-time `@embedFile` fixture data (zero raw filesystem opens; `#64` pack_fs rule).

const std = @import("std");
const qs = @import("quicksilver");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const qwen4 = @import("qwen4");

test "qwen4 #31 hint routing: both decode routers match stock MLX 0.33.0 on all 500 of 500 tie rows" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    const E = 256;
    const K = 2048;
    const TOPK = 8;
    // Row layout: 256 BF16 logits, stock MLX's 8 selected experts (u16), 8 BF16 scores.
    // 29 of the 500 rows are synthetic ties where BF16 probability rounding collapses unequal
    // logits to equal probabilities; ranking raw logits disagrees with stock on those 29 rows,
    // while ranking BF16-rounded probabilities (turbonax#135) must match stock on all 500 of 500.
    const EXPECTED_ROWS: usize = 500;
    const EXPECTED_BF16_PROB_TIE_ROWS: usize = 29;
    const TIES_RAW align(4) = @embedFile("data/oq4e_routing_ties.safetensors").*;
    const TIES = comptime @import("oq4e_decode_fixture.zig").safetensorsPayload(&TIES_RAW);
    const ROW = (E + 2 * TOPK) * 2;
    const rows = TIES.len / ROW;
    try std.testing.expectEqual(EXPECTED_ROWS, rows);
    try std.testing.expectEqual(rows * ROW, TIES.len);

    var arena = try ctx.createArena(8 << 20);
    defer arena.deinit();

    // The fused decode router computes x @ w_r: row r of w_r holds row r's 256 BF16 logits,
    // and one-hot x selects row r without modifying any logit bit.
    const w_r = try arena.allocTensor(&.{ K, E }, .bfloat16);
    const w_sg = try arena.allocTensor(&.{K}, .bfloat16);
    @memset(w_r.hostSlice(u16).?, 0);
    @memset(w_sg.hostSlice(u16).?, 0);
    for (0..rows) |r| {
        @memcpy(std.mem.sliceAsBytes(w_r.hostSlice(u16).?[r * E ..][0..E]), TIES[r * ROW ..][0 .. E * 2]);
    }

    const M = 16;
    const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const logits = try arena.allocTensor(&.{ M, E }, .bfloat16);
    const inds = [2]qs.Tensor{
        try arena.allocTensor(&.{ M, TOPK }, .uint32),
        try arena.allocTensor(&.{M * TOPK}, .uint32),
    };
    const scores = [2]qs.Tensor{
        try arena.allocTensor(&.{ M, TOPK }, .bfloat16),
        try arena.allocTensor(&.{M * TOPK}, .bfloat16),
    };
    const sg = try arena.allocTensor(&.{M}, .bfloat16);

    const stock = try alloc.alloc([E]bool, rows);
    defer alloc.free(stock);
    var logit_rank_diff: usize = 0;
    for (0..rows) |r| {
        stock[r] = @splat(false);
        for (0..TOPK) |j| {
            stock[r][std.mem.readInt(u16, TIES[r * ROW + 2 * (E + j) ..][0..2], .little)] = true;
        }
        // Confirm the fixture genuinely exercises all 29 BF16-prob-rounding tie rows where
        // raw-logit ranking disagrees with stock MLX.
        var row: [E]f64 = undefined;
        for (&row, w_r.hostSlice(u16).?[r * E ..][0..E]) |*v, bits| {
            v.* = qwen4.qwen4_math_ref.bf16ToF64(bits);
        }
        var top: [TOPK]u32 = undefined;
        var weights: [TOPK]f64 = undefined;
        qwen4.qwen4_math_ref.moeRouterRowRef(&row, TOPK, &top, &weights);
        var ranked: [E]bool = @splat(false);
        for (top) |e| ranked[e] = true;
        if (!std.mem.eql(bool, &ranked, &stock[r])) logit_rank_diff += 1;
    }
    try std.testing.expectEqual(EXPECTED_BF16_PROB_TIE_ROWS, logit_rank_diff);

    var wrong = [2]usize{ 0, 0 };
    var at: usize = 0;
    while (at < rows) : (at += M) {
        @memset(x.hostSlice(u16).?, 0);
        for (0..M) |m| {
            const r: usize = @min(at + m, rows - 1);
            x.hostSlice(u16).?[m * K + r] = 0x3F80;
            @memcpy(logits.hostSlice(u16).?[m * E ..][0..E], w_r.hostSlice(u16).?[r * E ..][0..E]);
        }
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = logits,
            .inds = inds[0],
            .scores = scores[0],
        });
        _ = try turbonax_nax_int8.moe_router.encodeMoeRouterDecode(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x,
            .w_r = w_r,
            .w_sg = w_sg,
            .inds = inds[1],
            .scores = scores[1],
            .sg_logit = sg,
            .topk = TOPK,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const here: usize = @min(M, rows - at);
        for (inds, &wrong) |got, *bad| {
            for (0..here) |m| {
                var picked: [E]bool = @splat(false);
                for (got.hostSlice(u32).?[m * TOPK ..][0..TOPK]) |e| picked[e] = true;
                if (!std.mem.eql(bool, &picked, &stock[at + m])) bad.* += 1;
            }
        }
    }

    std.debug.print(
        "[issue31-routing] rows with other experts than stock: softmax router {d}, fused router {d}, of {d} (includes {d} BF16-prob-tie rows)\n",
        .{ wrong[0], wrong[1], rows, logit_rank_diff },
    );
    try std.testing.expectEqual([2]usize{ 0, 0 }, wrong);
}
