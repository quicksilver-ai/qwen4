// SPDX-License-Identifier: Apache-2.0
//! Row invariance and lowest-index tie-break parity for the HINT8 LM head (#84):
//!   1. Plain decode (`M = 1`: BF16 logits -> cast F32 -> argmax) vs verify (`M = 2, 3, 4, 8`) on
//!      BOTH served paths (`V = 248320`, `K = 2048`, `ROWS = 64`, seed `0x84_0004`):
//!      - `encodeHint8LmHeadDirectF32Rounded` (`f32 -> bf16 -> f32`) checked via CPU `argmax`,
//!        GPU `encodeArgmaxFiniteF32`, and GPU `encodeTopKFiniteF32(k=1)`.
//!      - `encodeQ2LmHeadGreedyArgmaxWithK` (`x_rot_bf16`, Pass-2 BF16 HINT8 rerank, `use_k32=true`
//!        and `use_k32=false`) with `rt_jit == 0`.
//!      - Negative mutant control proving unrounded F32 logits and F16 rerank (`x_rot_bf16 = null`)
//!        both fail on the exact same seed `0x84_0004`.
//!   2. Explicit lowest-index tie-break proof across lanes, simdgroups, and threadgroups for
//!      `encodeArgmaxFiniteF32`, `encodeTopKFiniteF32(k=1)`, and `encodeQ2LmHeadGreedyArgmax`
//!      (`x_rot_bf16`, identical tied weight rows).

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");
const turbonax_nax_int8 = @import("turbonax_nax_int8");

fn fillBf16(t: qs.Tensor, r: std.Random, center: f32, amp: f32) void {
    for (t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(center + (r.float(f32) - 0.5) * 2.0 * amp);
}

fn rowsView(t: qs.Tensor, row: usize, m: i32, width: usize) !qs.Tensor {
    const off = row * width * 2;
    var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset() + off, t.hostPtr().? + off, &.{ m, @intCast(width) }, .bfloat16);
    v.owner = t.owner;
    return v;
}

/// Lowest index wins a tie, matching served CPU and GPU argmax.
fn argmaxLowest(v: []const f32) usize {
    var best: usize = 0;
    for (v, 0..) |x, i| {
        if (x > v[best]) best = i;
    }
    return best;
}

test "row invariance #84: LM head M=1 plain decode vs M=2,3,4,8 f32-rounded and Q2+BF16 rerank (0 diffs + mutant control)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    var arena = try ctx.createArena(1024 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x84_0004);
    const r = prng.random();
    const q2m = turbonax_nax_int8.q2_lm_head;
    const fd = qwen4.routes.forward_dataflow;
    const qm = qwen4_model.dispatch;

    const V: usize = 248320;
    const K: usize = 2048;
    const ROWS: usize = 64;
    const wq = try arena.allocTensor(&.{ @intCast(V), @intCast(K) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(K / 256), @intCast(V) }, .float32);
    r.bytes(wq.hostSlice(u8).?);
    for (ws.hostSlice(f32).?) |*v| v.* = (0.5 + 0.5 * r.float(f32)) * 0.0025;
    const x = try arena.allocTensor(&.{ @intCast(ROWS), @intCast(K) }, .bfloat16);
    fillBf16(x, r, 0, 0.75);
    const head: qwen4.model_weights.LinearTensor = .{ .hint8 = .{ .w_q = wq, .w_s = ws } };

    const mask = try arena.allocTensor(&.{1}, .uint8);
    mask.hostSlice(u8).?[0] = 0;
    const q2: qwen4.model_weights.LmHeadQ2 = .{
        .wq_q2 = try arena.allocTensor(&.{ @intCast(V), @intCast(K / 4) }, .uint8),
        .ws_q2 = try arena.allocTensor(&.{ @intCast(V), @intCast(K / 64) }, .float16),
        .wb_q2 = try arena.allocTensor(&.{ @intCast(V), @intCast(K / 64) }, .float16),
        .suppress_mask = mask,
        .vocab = @intCast(V),
        .k_dim = @intCast(K),
    };
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2m.hint8_to_q2_bundle);
        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        try q2m.encodeHint8ToQ2WithPso(&s.enc, pso, .{ .n_rows = @intCast(V), .k_dim = @intCast(K) }, wq, ws, q2.wq_q2, q2.ws_q2, q2.wb_q2);
        _ = try s.commitAndWait();
    }

    // Plain decode (M=1): BF16 logits -> cast F32 -> lowest-index argmax (both CPU and GPU k=1 topk).
    var plain_tok: [ROWS]usize = undefined;
    var ties: usize = 0;
    const rot = try arena.allocTensor(&.{ 1, @intCast(K) }, .bfloat16);
    const b16 = try arena.allocTensor(&.{ 8, @intCast(V) }, .bfloat16);
    const plain = try arena.allocTensor(&.{ 1, @intCast(V) }, .float32);
    const tk_pv_1 = try arena.allocTensor(&.{ 1, 64 }, .float32);
    const tk_pi_1 = try arena.allocTensor(&.{ 1, 64 }, .int32);
    const tk_ov_1 = try arena.allocTensor(&.{ 1, 1 }, .float32);
    const tk_oi_1 = try arena.allocTensor(&.{ 1, 1 }, .int32);
    const tk_nf_1 = try arena.allocTensor(&.{1}, .uint32);
    for (0..ROWS) |i| {
        tk_nf_1.hostSlice(u32).?[0] = 0;
        var act: qwen4.linear_dispatch.ActCache = .{};
        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        const dst = try rowsView(b16, i % 8, 1, V);
        try qwen4.linear_dispatch.encodeLinear(ctx.dev, &ctx.pipelines, &s.enc, try rowsView(x, ROWS - 1 - i, 1, K), head, dst, &act, .{ .rot_bf16 = rot });
        s.enc.memoryBarrierBuffers();
        try qs.ops.cast(ctx.dev, &ctx.pipelines, &s.enc, dst, plain);
        s.enc.memoryBarrierBuffers();
        _ = try qm.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &s.enc, .{
            .logits = plain,
            .part_val = tk_pv_1,
            .part_idx = tk_pi_1,
            .out_val = tk_ov_1,
            .out_idx = tk_oi_1,
            .nonfinite_flag = tk_nf_1,
            .k_req = 1,
        });
        _ = try s.commitAndWait();
        try std.testing.expectEqual(@as(u32, 0), tk_nf_1.hostSlice(u32).?[0]);
        const l = plain.hostSlice(f32).?;
        const best = argmaxLowest(l);
        try std.testing.expectEqual(@as(i32, @intCast(best)), tk_oi_1.hostSlice(i32).?[0]);
        plain_tok[ROWS - 1 - i] = best;
        var n: usize = 0;
        for (l) |v| n += @intFromBool(v == l[best]);
        ties += @intFromBool(n > 1);
    }
    try std.testing.expect(ties > 0);
    std.debug.print("[row invariance] LM head: {d} of {d} rows have a tie for the best rounded logit\n", .{ ties, ROWS });

    const max_tgs: i32 = @intCast(@max(q2m.numTgsForNaxSmallM(@intCast(V)), q2m.numTgsForGemv(@intCast(V))));
    const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) ctx.dev.runtimeCompileCount() else 0;

    // 1. Positive proof: BOTH served paths (encodeHint8LmHeadDirectF32Rounded + encodeQ2LmHeadGreedyArgmax with x_rot_bf16)
    //    must match M=1 plain decode with 0 differing tokens and 0 differing rounded logits across M=2,3,4,8.
    var failed = false;
    for ([_]usize{ 2, 3, 4, 8 }) |m| {
        const mi: i32 = @intCast(m);
        const f32_logits = try arena.allocTensor(&.{ mi, @intCast(V) }, .float32);
        const bf16_tmp = try arena.allocTensor(&.{ mi, @intCast(V) }, .bfloat16);
        const rot_m = try arena.allocTensor(&.{ mi, @intCast(K) }, .bfloat16);
        const q2_rot_bf16 = try arena.allocTensor(&.{ mi, @intCast(K) }, .bfloat16);
        const ids_q2 = try arena.allocTensor(&.{mi}, .int32);
        const ids_q2_k16 = try arena.allocTensor(&.{mi}, .int32);
        const ids_gpu_am = try arena.allocTensor(&.{mi}, .int32);
        const am_pv = try arena.allocTensor(&.{ mi, 64 }, .float32);
        const am_pi = try arena.allocTensor(&.{ mi, 64 }, .int32);
        const flag_am = try arena.allocTensor(&.{1}, .uint32);
        const flag_q2 = try arena.allocTensor(&.{1}, .uint32);
        const sc: fd.Q2LmHeadScratch = .{
            .x_rot_f16 = try arena.allocTensor(&.{ mi, @intCast(K) }, .float16),
            .x_rot_bf16 = q2_rot_bf16,
            .out_v = try arena.allocTensor(&.{ mi, max_tgs, 4 }, .float32),
            .out_i = try arena.allocTensor(&.{ mi, max_tgs, 4 }, .int32),
            .out_max = try arena.allocTensor(&.{ mi, max_tgs }, .float32),
            .out_sum = try arena.allocTensor(&.{ mi, max_tgs }, .float32),
            .top_lps = try arena.allocTensor(&.{mi}, .float32),
            .part_val = try arena.allocTensor(&.{ 1, 64 }, .float32),
            .part_idx = try arena.allocTensor(&.{ 1, 64 }, .int32),
        };
        var rows: usize = 0;
        var f32_cpu_other: usize = 0;
        var f32_gpu_other: usize = 0;
        var q2_k32_other: usize = 0;
        var q2_k16_other: usize = 0;
        var not_exact_bf16: usize = 0;
        var at: usize = 0;
        while (at + m <= ROWS) : (at += m) {
            const xm = try rowsView(x, at, mi, K);
            flag_am.hostSlice(u32).?[0] = 0;
            flag_q2.hostSlice(u32).?[0] = 0;
            var act: qwen4.linear_dispatch.ActCache = .{};
            var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
            errdefer s.abort();
            try fd.encodeHint8LmHeadDirectF32Rounded(ctx.dev, &ctx.pipelines, &s.enc, xm, head, f32_logits, bf16_tmp, &act, .{ .rot_bf16 = rot_m });
            s.enc.memoryBarrierBuffers();
            _ = try qm.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &s.enc, .{
                .logits = f32_logits,
                .part_val = am_pv,
                .part_idx = am_pi,
                .out_ids = ids_gpu_am,
                .nonfinite_flag = flag_am,
            });
            try fd.encodeQ2LmHeadGreedyArgmaxWithK(ctx.dev, &ctx.pipelines, &s.enc, xm, head.hint8, q2, ids_q2, flag_q2, sc, true);
            s.enc.memoryBarrierBuffers();
            try fd.encodeQ2LmHeadGreedyArgmaxWithK(ctx.dev, &ctx.pipelines, &s.enc, xm, head.hint8, q2, ids_q2_k16, flag_q2, sc, false);
            _ = try s.commitAndWait();
            try std.testing.expectEqual(@as(u32, 0), flag_am.hostSlice(u32).?[0]);
            try std.testing.expectEqual(@as(u32, 0), flag_q2.hostSlice(u32).?[0]);
            for (0..m) |i| {
                const row = at + i;
                const want = plain_tok[row];
                const l = f32_logits.hostSlice(f32).?[i * V ..][0..V];
                f32_cpu_other += @intFromBool(argmaxLowest(l) != want);
                f32_gpu_other += @intFromBool(ids_gpu_am.hostSlice(i32).?[i] != @as(i32, @intCast(want)));
                q2_k32_other += @intFromBool(ids_q2.hostSlice(i32).?[i] != @as(i32, @intCast(want)));
                q2_k16_other += @intFromBool(ids_q2_k16.hostSlice(i32).?[i] != @as(i32, @intCast(want)));
                rows += 1;
                if (row < 8) {
                    const plain_b16 = b16.hostSlice(u16).?[(7 - row) * V ..][0..V];
                    for (l, plain_b16) |f, b| {
                        // Every emitted F32 logit must equal the exact BF16-rounded value bit-for-bit.
                        const want_f32 = qs.bf16ToF32(b);
                        not_exact_bf16 += @intFromBool(@as(u32, @bitCast(f)) != @as(u32, @bitCast(want_f32)));
                    }
                }
            }
        }
        std.debug.print(
            "[row invariance] LM head M={d}: diffs cpu_f32={d} gpu_f32={d} q2_k32_bf16={d} q2_k16_bf16={d} of {d} rows; non_exact_bf16={d}\n",
            .{ m, f32_cpu_other, f32_gpu_other, q2_k32_other, q2_k16_other, rows, not_exact_bf16 },
        );
        if (f32_cpu_other + f32_gpu_other + q2_k32_other + q2_k16_other + not_exact_bf16 > 0) failed = true;
    }
    try std.testing.expect(!failed);
    // Verify AOT metallib covered every served LM-head kernel (rt_jit == 0).
    const rt_after = if (@hasDecl(qs.Device, "runtimeCompileCount")) ctx.dev.runtimeCompileCount() else 0;
    try std.testing.expectEqual(rt_before, rt_after);

    // 2. Mutant control (M=2): confirm unrounded F32 logits AND F16-rerank (`x_rot_bf16 = null`)
    //    both diverge on the exact same seed `0x84_0004`, proving the positive test has teeth.
    {
        const m: usize = 2;
        const mi: i32 = 2;
        const f32_unrounded = try arena.allocTensor(&.{ mi, @intCast(V) }, .float32);
        const rot_m = try arena.allocTensor(&.{ mi, @intCast(K) }, .bfloat16);
        const ids_q2_f16 = try arena.allocTensor(&.{mi}, .int32);
        const flag_q2 = try arena.allocTensor(&.{1}, .uint32);
        const sc_mut: fd.Q2LmHeadScratch = .{
            .x_rot_f16 = try arena.allocTensor(&.{ mi, @intCast(K) }, .float16),
            .x_rot_bf16 = null,
            .out_v = try arena.allocTensor(&.{ mi, max_tgs, 4 }, .float32),
            .out_i = try arena.allocTensor(&.{ mi, max_tgs, 4 }, .int32),
            .out_max = try arena.allocTensor(&.{ mi, max_tgs }, .float32),
            .out_sum = try arena.allocTensor(&.{ mi, max_tgs }, .float32),
            .top_lps = try arena.allocTensor(&.{mi}, .float32),
            .part_val = try arena.allocTensor(&.{ 1, 64 }, .float32),
            .part_idx = try arena.allocTensor(&.{ 1, 64 }, .int32),
        };
        var mut_f32_diffs: usize = 0;
        var mut_q2_f16_diffs: usize = 0;
        var at: usize = 0;
        while (at + m <= ROWS) : (at += m) {
            const xm = try rowsView(x, at, mi, K);
            flag_q2.hostSlice(u32).?[0] = 0;
            var act: qwen4.linear_dispatch.ActCache = .{};
            var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
            errdefer s.abort();
            try qwen4.linear_dispatch.encodeLinear(ctx.dev, &ctx.pipelines, &s.enc, xm, head, f32_unrounded, &act, .{ .rot_bf16 = rot_m });
            s.enc.memoryBarrierBuffers();
            try fd.encodeQ2LmHeadGreedyArgmaxWithK(ctx.dev, &ctx.pipelines, &s.enc, xm, head.hint8, q2, ids_q2_f16, flag_q2, sc_mut, true);
            _ = try s.commitAndWait();
            for (0..m) |i| {
                const want = plain_tok[at + i];
                const l = f32_unrounded.hostSlice(f32).?[i * V ..][0..V];
                mut_f32_diffs += @intFromBool(argmaxLowest(l) != want);
                mut_q2_f16_diffs += @intFromBool(ids_q2_f16.hostSlice(i32).?[i] != @as(i32, @intCast(want)));
            }
        }
        std.debug.print(
            "[row invariance] LM head mutant control (M=2): unrounded_f32_diffs={d} q2_f16_rerank_diffs={d} of {d}\n",
            .{ mut_f32_diffs, mut_q2_f16_diffs, ROWS },
        );
        try std.testing.expect(mut_f32_diffs > 0);
        try std.testing.expect(mut_q2_f16_diffs > 0);
    }
}

test "row invariance #84: lowest-index tie-break across lanes, simdgroups, and threadgroups on all LM-head selectors" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();
    const qm = qwen4_model.dispatch;
    const q2m = turbonax_nax_int8.q2_lm_head;
    const fd = qwen4.routes.forward_dataflow;

    // Part A: Explicit ties across lanes (17 vs 18), simdgroups (31 vs 32), threadgroups (255 vs 256),
    // and cross-stride TGs (17 vs 17 + 16384) on `encodeArgmaxFiniteF32` and `encodeTopKFiniteF32(k=1)`.
    const V_tie: usize = 32768;
    const tie_pairs = [_][2]usize{
        .{ 17, 18 }, // same simdgroup, adjacent lanes
        .{ 31, 32 }, // across simdgroups within same TG
        .{ 255, 256 }, // across TGs (block 0 vs block 1)
        .{ 17, 17 + 16384 }, // same thread across outer stride loop
        .{ V_tie - 2, V_tie - 1 }, // last two slots of vocab
    };
    const logits = try arena.allocTensor(&.{ @intCast(tie_pairs.len), @intCast(V_tie) }, .float32);
    const am_pv = try arena.allocTensor(&.{ @intCast(tie_pairs.len), 64 }, .float32);
    const am_pi = try arena.allocTensor(&.{ @intCast(tie_pairs.len), 64 }, .int32);
    const am_ids = try arena.allocTensor(&.{@intCast(tie_pairs.len)}, .int32);
    const tk_ov = try arena.allocTensor(&.{ @intCast(tie_pairs.len), 1 }, .float32);
    const tk_oi = try arena.allocTensor(&.{ @intCast(tie_pairs.len), 1 }, .int32);
    const nf = try arena.allocTensor(&.{1}, .uint32);
    nf.hostSlice(u32).?[0] = 0;

    const lslice = logits.hostSlice(f32).?;
    for (tie_pairs, 0..) |pair, r_idx| {
        const row = lslice[r_idx * V_tie ..][0..V_tie];
        @memset(row, -1.0);
        row[pair[0]] = 3.5;
        row[pair[1]] = 3.5;
    }
    {
        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        _ = try qm.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &s.enc, .{
            .logits = logits,
            .part_val = am_pv,
            .part_idx = am_pi,
            .out_ids = am_ids,
            .nonfinite_flag = nf,
        });
        s.enc.memoryBarrierBuffers();
        _ = try qm.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &s.enc, .{
            .logits = logits,
            .part_val = am_pv,
            .part_idx = am_pi,
            .out_val = tk_ov,
            .out_idx = tk_oi,
            .nonfinite_flag = nf,
            .k_req = 1,
        });
        _ = try s.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 0), nf.hostSlice(u32).?[0]);
    for (tie_pairs, 0..) |pair, r_idx| {
        const want: i32 = @intCast(pair[0]);
        try std.testing.expectEqual(want, am_ids.hostSlice(i32).?[r_idx]);
        try std.testing.expectEqual(want, tk_oi.hostSlice(i32).?[r_idx]);
    }

    // Part B: Identical tied winning rows in `encodeQ2LmHeadGreedyArgmaxWithK` (`x_rot_bf16`, both k=32 and k=16)
    // across different Q2 Pass-1 TGs (row 73 vs row 4096 + 73) -> lowest index 73 must win at M=1 and M=4.
    const V_q2: usize = 8192;
    const K_q2: usize = 2048;
    const tie_lo: usize = 73;
    const tie_hi: usize = 4096 + 73;
    const wq = try arena.allocTensor(&.{ @intCast(V_q2), @intCast(K_q2) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(K_q2 / 256), @intCast(V_q2) }, .float32);
    @memset(wq.hostSlice(i8).?, 0);
    @memset(ws.hostSlice(f32).?, 0.01);
    const wq_s = wq.hostSlice(i8).?;
    for (0..K_q2) |c| {
        wq_s[tie_lo * K_q2 + c] = 64;
        wq_s[tie_hi * K_q2 + c] = 64;
    }
    const x_q2 = try arena.allocTensor(&.{ 4, @intCast(K_q2) }, .bfloat16);
    @memset(x_q2.hostSlice(u16).?, qs.f32ToBf16(0.5));
    const mask = try arena.allocTensor(&.{1}, .uint8);
    mask.hostSlice(u8).?[0] = 0;
    const q2: qwen4.model_weights.LmHeadQ2 = .{
        .wq_q2 = try arena.allocTensor(&.{ @intCast(V_q2), @intCast(K_q2 / 4) }, .uint8),
        .ws_q2 = try arena.allocTensor(&.{ @intCast(V_q2), @intCast(K_q2 / 64) }, .float16),
        .wb_q2 = try arena.allocTensor(&.{ @intCast(V_q2), @intCast(K_q2 / 64) }, .float16),
        .suppress_mask = mask,
        .vocab = @intCast(V_q2),
        .k_dim = @intCast(K_q2),
    };
    const max_tgs: i32 = @intCast(@max(q2m.numTgsForNaxSmallM(@intCast(V_q2)), q2m.numTgsForGemv(@intCast(V_q2))));
    const sc: fd.Q2LmHeadScratch = .{
        .x_rot_f16 = try arena.allocTensor(&.{ 4, @intCast(K_q2) }, .float16),
        .x_rot_bf16 = try arena.allocTensor(&.{ 4, @intCast(K_q2) }, .bfloat16),
        .out_v = try arena.allocTensor(&.{ 4, max_tgs, 4 }, .float32),
        .out_i = try arena.allocTensor(&.{ 4, max_tgs, 4 }, .int32),
        .out_max = try arena.allocTensor(&.{ 4, max_tgs }, .float32),
        .out_sum = try arena.allocTensor(&.{ 4, max_tgs }, .float32),
        .top_lps = try arena.allocTensor(&.{4}, .float32),
        .part_val = try arena.allocTensor(&.{ 1, 64 }, .float32),
        .part_idx = try arena.allocTensor(&.{ 1, 64 }, .int32),
    };
    const ids_k32 = try arena.allocTensor(&.{4}, .int32);
    const ids_k16 = try arena.allocTensor(&.{4}, .int32);
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2m.hint8_to_q2_bundle);
        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        try q2m.encodeHint8ToQ2WithPso(&s.enc, pso, .{ .n_rows = @intCast(V_q2), .k_dim = @intCast(K_q2) }, wq, ws, q2.wq_q2, q2.ws_q2, q2.wb_q2);
        s.enc.memoryBarrierBuffers();
        try fd.encodeQ2LmHeadGreedyArgmaxWithK(ctx.dev, &ctx.pipelines, &s.enc, x_q2, .{ .w_q = wq, .w_s = ws }, q2, ids_k32, nf, sc, true);
        s.enc.memoryBarrierBuffers();
        try fd.encodeQ2LmHeadGreedyArgmaxWithK(ctx.dev, &ctx.pipelines, &s.enc, x_q2, .{ .w_q = wq, .w_s = ws }, q2, ids_k16, nf, sc, false);
        _ = try s.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 0), nf.hostSlice(u32).?[0]);
    for (0..4) |r_idx| {
        try std.testing.expectEqual(@as(i32, @intCast(tie_lo)), ids_k32.hostSlice(i32).?[r_idx]);
        try std.testing.expectEqual(@as(i32, @intCast(tie_lo)), ids_k16.hostSlice(i32).?[r_idx]);
    }

    // Part C: Wide tie exceeding Pass-1 capacity (6 tied rows inside TG 0 — more than TOP_K_P1=4
    // for BOTH BN=128 GEMV M=1 and BN=64 NAX M=4 — plus 39 more tied rows spread across 13 other
    // TGs = 45 total ties > 32 for k32 and > 16 for k16). Lowest index `7` must win for k32 and k16
    // at BOTH M=1 (Q2GemvTop32Core) and M=4 (Q2NaxSmallMCore).
    const wide_lo: usize = 7;
    const tg0_ties = [_]usize{ 7, 11, 19, 27, 43, 59 };
    @memset(wq.hostSlice(i8).?, 0);
    @memset(ws.hostSlice(f32).?, 0.01);
    for (tg0_ties) |row_idx| {
        for (0..K_q2) |c| wq_s[row_idx * K_q2 + c] = 64;
    }
    var total_wide_ties: usize = tg0_ties.len;
    for (1..14) |tg_i| {
        const base = tg_i * 512;
        for ([_]usize{ 5, 29, 53 }) |off| {
            const row_idx = base + off;
            for (0..K_q2) |c| wq_s[row_idx * K_q2 + c] = 64;
            total_wide_ties += 1;
        }
    }
    try std.testing.expect(tg0_ties.len >= 5);
    try std.testing.expect(total_wide_ties > 32);

    const x_q2_m1 = try rowsView(x_q2, 0, 1, K_q2);
    const ids_m1_k32 = try arena.allocTensor(&.{1}, .int32);
    const ids_m1_k16 = try arena.allocTensor(&.{1}, .int32);
    nf.hostSlice(u32).?[0] = 0;
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2m.hint8_to_q2_bundle);
        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        try q2m.encodeHint8ToQ2WithPso(&s.enc, pso, .{ .n_rows = @intCast(V_q2), .k_dim = @intCast(K_q2) }, wq, ws, q2.wq_q2, q2.ws_q2, q2.wb_q2);
        s.enc.memoryBarrierBuffers();
        try fd.encodeQ2LmHeadGreedyArgmaxWithK(ctx.dev, &ctx.pipelines, &s.enc, x_q2_m1, .{ .w_q = wq, .w_s = ws }, q2, ids_m1_k32, nf, sc, true);
        s.enc.memoryBarrierBuffers();
        try fd.encodeQ2LmHeadGreedyArgmaxWithK(ctx.dev, &ctx.pipelines, &s.enc, x_q2_m1, .{ .w_q = wq, .w_s = ws }, q2, ids_m1_k16, nf, sc, false);
        s.enc.memoryBarrierBuffers();
        try fd.encodeQ2LmHeadGreedyArgmaxWithK(ctx.dev, &ctx.pipelines, &s.enc, x_q2, .{ .w_q = wq, .w_s = ws }, q2, ids_k32, nf, sc, true);
        s.enc.memoryBarrierBuffers();
        try fd.encodeQ2LmHeadGreedyArgmaxWithK(ctx.dev, &ctx.pipelines, &s.enc, x_q2, .{ .w_q = wq, .w_s = ws }, q2, ids_k16, nf, sc, false);
        _ = try s.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 0), nf.hostSlice(u32).?[0]);
    try std.testing.expectEqual(@as(i32, @intCast(wide_lo)), ids_m1_k32.hostSlice(i32).?[0]);
    try std.testing.expectEqual(@as(i32, @intCast(wide_lo)), ids_m1_k16.hostSlice(i32).?[0]);
    for (0..4) |r_idx| {
        try std.testing.expectEqual(@as(i32, @intCast(wide_lo)), ids_k32.hostSlice(i32).?[r_idx]);
        try std.testing.expectEqual(@as(i32, @intCast(wide_lo)), ids_k16.hostSlice(i32).?[r_idx]);
    }

    // Fail-closed verify guard: served k_dim == 2048 verify must refuse null `rot_bf16`.
    try std.testing.expectError(error.InvalidShape, fd.requireVerifyRerankBf16(2048, null));
    try std.testing.expect((try fd.requireVerifyRerankBf16(2048, sc.x_rot_bf16.?)) != null);
    try std.testing.expect((try fd.requireVerifyRerankBf16(256, null)) == null);
}
