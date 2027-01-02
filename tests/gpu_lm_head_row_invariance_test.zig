// SPDX-License-Identifier: Apache-2.0
//! Issue #84 GPU parity tests for served HINT8 LM-head BF16 rounding and row invariance:
//!   1. Direct served HINT8 LM-head (`V=248320, K=2048`): `M=2, 3, 4, 8` via
//!      `encodeHint8LmHeadDirectF32Rounded` (`f32 -> bf16 -> f32`) matches `M=1` plain decode
//!      (`bf16 -> f32`) with 0 differing tokens across CPU argmax, GPU `encodeArgmaxFiniteF32`,
//!      and GPU `encodeTopKFiniteF32(k=1)`, 0 non-exact BF16 logits, `rt_jit == 0`, and a
//!      positive mutant control showing unrounded F32 diverges (`> 0` diffs).
//!   2. Explicit lowest-index tie-breaking across lanes, simdgroups, threadgroups, Stage-1
//!      outer strides, last two vocab slots, and a wide 45-row tie spanning 14 threadgroups
//!      on both `encodeArgmaxFiniteF32` and `encodeTopKFiniteF32(k=1)`.
//!   3. Served verify path end-to-end (`prepareForwardStepTree` + `encodeForwardStepIntoEncoder`
//!      + `encodeArgmaxFiniteF32` / `encodeTopKFiniteF32(k=1)`): `M=2, 3, 4, 8` `.tree_verify`
//!      matches `M=1` `.decode_batch` with 0 differing tokens, `prof_lm_direct_f32 == true`,
//!      `rt_jit == 0`, and zero fallback to Q2 even when `weights.lm_head_q2` is populated with
//!      corrupted all-zero weights.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");

const config = qwen4.config;
const model_weights = qwen4.model_weights;
const linear_dispatch = qwen4.linear_dispatch;
const forward_dataflow = qwen4.routes.forward_dataflow;
const spec_tree = qwen4.spec_tree;
const call_telemetry = qwen4.call_telemetry;

const V_SERVED: usize = 248320;
const K_SERVED: usize = 2048;
const HC_SERVED: usize = 4;
const LR_SERVED: usize = 256;
const GROUPS_K: usize = K_SERVED / 256;

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn randUniformF32(state: *u64, lo: f32, hi: f32) f32 {
    const u: f32 = @as(f32, @floatFromInt(splitmix64(state) >> 40)) / 16777216.0;
    return lo + (hi - lo) * u;
}

fn randI8NonZero(state: *u64) i8 {
    const raw: i32 = @as(i32, @intCast(splitmix64(state) % 255)) - 127;
    return @intCast(raw);
}

fn argmaxLowestF32(row: []const f32) i32 {
    var best_i: usize = 0;
    var best_v: f32 = row[0];
    for (row[1..], 1..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

fn isExactBf16(v: f32) bool {
    return qs.bf16ToF32(qs.f32ToBf16(v)) == v;
}

fn sliceRows(t: qs.Tensor, row0: usize, m: usize, cols: usize, dtype: qs.DType) qs.Error!qs.Tensor {
    const elem_b: usize = switch (dtype) {
        .float32, .int32, .uint32 => 4,
        .bfloat16, .float16 => 2,
        .int8, .uint8, .bool_ => 1,
        else => return error.InvalidDType,
    };
    const adv = try t.advanceBytes(row0 * cols * elem_b);
    var v = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ @intCast(m), @intCast(cols) }, dtype);
    v.owner = t.owner;
    return v;
}

fn fillHint8Weights(wq_t: qs.Tensor, ws_t: qs.Tensor, seed: *u64) void {
    const wq = wq_t.hostSlice(i8).?;
    const ws = ws_t.hostSlice(f32).?;
    for (wq) |*p| p.* = randI8NonZero(seed);
    for (ws) |*s| s.* = randUniformF32(seed, 0.004, 0.020);
}

/// Plants a deterministic sub-BF16-ULP near-tie at `(lo, hi)` using the existing winner `win`
/// of row 0 so that unrounded F32 strictly picks `hi` (`1.0002 * L > L`) while BF16 rounding
/// collapses both to the identical BF16 value and lowest-index tie-breaking picks `lo`.
fn plantBf16NearTie(wq_t: qs.Tensor, ws_t: qs.Tensor, win: usize, win_val: f32) struct { lo: usize, hi: usize } {
    const wq = wq_t.hostSlice(i8).?;
    const ws = ws_t.hostSlice(f32).?;
    const partner: usize = if (win + 1024 < V_SERVED) win + 1024 else win - 1024;
    const lo = @min(win, partner);
    const hi = @max(win, partner);

    // Ensure the base value is not straddling a BF16 rounding midpoint when multiplied by 1.0002.
    var mult: f32 = 1.0;
    if (qs.f32ToBf16(win_val) != qs.f32ToBf16(win_val * 1.0002)) {
        mult = 1.008;
    }

    // Copy winner's quantized row and scales (`w_s` is `[GROUPS_K, V_SERVED]`) to both `lo` and `hi`,
    // then nudge `hi` up by +0.02%.
    if (win != lo) {
        @memcpy(wq[lo * K_SERVED .. (lo + 1) * K_SERVED], wq[win * K_SERVED .. (win + 1) * K_SERVED]);
    }
    if (win != hi) {
        @memcpy(wq[hi * K_SERVED .. (hi + 1) * K_SERVED], wq[lo * K_SERVED .. (lo + 1) * K_SERVED]);
    }
    for (0..GROUPS_K) |g| {
        const base_s = ws[g * V_SERVED + win] * mult;
        ws[g * V_SERVED + lo] = base_s;
        ws[g * V_SERVED + hi] = base_s * 1.0002;
    }
    return .{ .lo = lo, .hi = hi };
}

test "LM-head #84: direct HINT8 M=2,3,4,8,9,12,13,16 BF16-rounded logits match M=1 plain decode 0 diffs (+ unrounded mutant)" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    _ = try qwen4.served_capture.warmServedPipelines(alloc, &ctx, .hint8, qwen4.step_forms.ServedKeys.forAotCapture(), qwen4.step_kernels.SpeedBorders.default);
    const rt_before = ctx.dev.runtimeCompileCount();

    const ROWS: usize = 64;
    const MAX_M: usize = 16;

    var w_arena = try ctx.createArena(640 * 1024 * 1024);
    defer w_arena.deinit();
    var sc_arena = try ctx.createArena(96 * 1024 * 1024);
    defer sc_arena.deinit();

    const w_q = try w_arena.allocTensor(&.{ @intCast(V_SERVED), @intCast(K_SERVED) }, .int8);
    const w_s = try w_arena.allocTensor(&.{ @intCast(GROUPS_K), @intCast(V_SERVED) }, .float32);
    const x_all = try w_arena.allocTensor(&.{ @intCast(ROWS), @intCast(K_SERVED) }, .bfloat16);

    var seed: u64 = 0x84_0004;
    fillHint8Weights(w_q, w_s, &seed);
    for (x_all.hostSlice(u16).?) |*v| {
        v.* = qs.f32ToBf16(randUniformF32(&seed, -1.0, 1.0));
    }

    const lm_head: model_weights.LinearTensor = .{ .hint8 = .{ .w_q = w_q, .w_s = w_s } };

    const rot_bf16 = try sc_arena.allocTensor(&.{ @intCast(MAX_M), @intCast(K_SERVED) }, .bfloat16);
    const quant_i8 = try sc_arena.allocTensor(&.{ @intCast(MAX_M), @intCast(K_SERVED) }, .int8);
    const quant_s = try sc_arena.allocTensor(&.{ @intCast(GROUPS_K), @intCast(MAX_M) }, .float32);
    const logits_bf16 = try sc_arena.allocTensor(&.{ @intCast(MAX_M), @intCast(V_SERVED) }, .bfloat16);
    const logits_f32 = try sc_arena.allocTensor(&.{ @intCast(MAX_M), @intCast(V_SERVED) }, .float32);
    const am_pv = try sc_arena.allocTensor(&.{ @intCast(MAX_M), 64 }, .float32);
    const am_pi = try sc_arena.allocTensor(&.{ @intCast(MAX_M), 64 }, .int32);
    const am_out = try sc_arena.allocTensor(&.{@intCast(MAX_M)}, .int32);
    const tk_pv = try sc_arena.allocTensor(&.{ @intCast(MAX_M), 64 }, .float32);
    const tk_pi = try sc_arena.allocTensor(&.{ @intCast(MAX_M), 64 }, .int32);
    const tk_ov = try sc_arena.allocTensor(&.{ @intCast(MAX_M), 1 }, .float32);
    const tk_oi = try sc_arena.allocTensor(&.{ @intCast(MAX_M), 1 }, .int32);
    const nf_flag = try sc_arena.allocTensor(&.{1}, .uint32);

    // Probe row 0 at M=1 and plant a deterministic sub-BF16-ULP near-tie so the unrounded
    // mutant check below is guaranteed to discriminate against unrounded F32 logits.
    {
        const x0 = try sliceRows(x_all, 0, 1, K_SERVED, .bfloat16);
        const lb1 = try sliceRows(logits_bf16, 0, 1, V_SERVED, .bfloat16);
        const lf1 = try sliceRows(logits_f32, 0, 1, V_SERVED, .float32);
        const lin_sc: linear_dispatch.LinearScratch = .{
            .rot_bf16 = try sliceRows(rot_bf16, 0, 1, K_SERVED, .bfloat16),
            .quant_i8 = try sliceRows(quant_i8, 0, 1, K_SERVED, .int8),
            .quant_s = try qs.Tensor.initContiguous(quant_s.mtlBuf(), quant_s.byteOffset(), quant_s.hostPtr(), &.{ @intCast(GROUPS_K), 1 }, .float32),
        };
        var act_cache: linear_dispatch.ActCache = .{};
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x0, lm_head, lb1, &act_cache, lin_sc);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, lb1, lf1);
        enc.end();
        _ = try cb.commitAndWait();

        const row0 = lf1.hostSlice(f32).?;
        const win0: usize = @intCast(argmaxLowestF32(row0));
        try std.testing.expect(row0[win0] > 0.0);
        _ = plantBf16NearTie(w_q, w_s, win0, row0[win0]);
    }

    // 1. Reference: M=1 plain decode (`encodeLinear(..., logits_bf16)` -> `cast(bf16 -> f32)`).
    var ref_ids: [ROWS]i32 = undefined;
    const ref_logits_bf16 = try alloc.alloc(u16, ROWS * V_SERVED);
    defer alloc.free(ref_logits_bf16);
    for (0..ROWS) |r| {
        const xr = try sliceRows(x_all, r, 1, K_SERVED, .bfloat16);
        const lb1 = try sliceRows(logits_bf16, 0, 1, V_SERVED, .bfloat16);
        const lf1 = try sliceRows(logits_f32, 0, 1, V_SERVED, .float32);
        const lin_sc: linear_dispatch.LinearScratch = .{
            .rot_bf16 = try sliceRows(rot_bf16, 0, 1, K_SERVED, .bfloat16),
            .quant_i8 = try sliceRows(quant_i8, 0, 1, K_SERVED, .int8),
            .quant_s = try qs.Tensor.initContiguous(quant_s.mtlBuf(), quant_s.byteOffset(), quant_s.hostPtr(), &.{ @intCast(GROUPS_K), 1 }, .float32),
        };
        nf_flag.hostSlice(u32).?[0] = 0;

        var act_cache: linear_dispatch.ActCache = .{};
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, xr, lm_head, lb1, &act_cache, lin_sc);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, lb1, lf1);
        enc.memoryBarrierBuffers();
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = lf1,
            .part_val = try sliceRows(am_pv, 0, 1, 64, .float32),
            .part_idx = try sliceRows(am_pi, 0, 1, 64, .int32),
            .out_ids = am_out,
            .nonfinite_flag = nf_flag,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        const row_f32 = lf1.hostSlice(f32).?;
        const dst_ref = ref_logits_bf16[r * V_SERVED .. (r + 1) * V_SERVED];
        for (row_f32, 0..) |v, j| {
            const b16 = qs.f32ToBf16(v);
            try std.testing.expectEqual(@as(u32, @bitCast(v)), @as(u32, @bitCast(qs.bf16ToF32(b16))));
            dst_ref[j] = b16;
        }
        const cpu_id = argmaxLowestF32(row_f32);
        const gpu_id = am_out.hostSlice(i32).?[0];
        try std.testing.expectEqual(cpu_id, gpu_id);
        ref_ids[r] = cpu_id;
    }

    // 2. Direct served HINT8 BF16-rounded (`encodeHint8LmHeadDirectF32Rounded`) at M=2, 3, 4, 8, 9, 12, 13, 16.
    // M=9..12 exercise `linear_dispatch`'s <=8-row F32 GEMV chunking; M=13, 16 exercise batched-decode
    // `forceChunkedDenseGemv(.batched_decode)` (8+5 and 8+8) while prompt/verify stays untouched.
    for ([_]usize{ 2, 3, 4, 8, 9, 12, 13, 16 }) |m| {
        var diffs_cpu: usize = 0;
        var diffs_argmax: usize = 0;
        var diffs_topk1: usize = 0;
        var non_exact_bf16: usize = 0;
        var bit_diffs: usize = 0;
        var first_diff_row: usize = 0;
        var first_diff_col: usize = 0;
        var first_ref_bits: u32 = 0;
        var first_got_bits: u32 = 0;

        var base: usize = 0;
        while (base + m <= ROWS) : (base += m) {
            const xm = try sliceRows(x_all, base, m, K_SERVED, .bfloat16);
            const lbm = try sliceRows(logits_bf16, 0, m, V_SERVED, .bfloat16);
            const lfm = try sliceRows(logits_f32, 0, m, V_SERVED, .float32);
            const lin_sc: linear_dispatch.LinearScratch = .{
                .rot_bf16 = try sliceRows(rot_bf16, 0, m, K_SERVED, .bfloat16),
                .quant_i8 = try sliceRows(quant_i8, 0, m, K_SERVED, .int8),
                .quant_s = try qs.Tensor.initContiguous(quant_s.mtlBuf(), quant_s.byteOffset(), quant_s.hostPtr(), &.{ @intCast(GROUPS_K), @intCast(m) }, .float32),
                .force_hint8_gemv_chunked = qwen4.step_kernels.forceChunkedDenseGemv(if (m > 12) .batched_decode else .prompt_or_verify),
            };
            nf_flag.hostSlice(u32).?[0] = 0;

            var act_cache: linear_dispatch.ActCache = .{};
            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try forward_dataflow.encodeHint8LmHeadDirectF32Rounded(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, xm, lm_head, lfm, lbm, &act_cache, lin_sc);
            enc.memoryBarrierBuffers();
            _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = lfm,
                .part_val = try sliceRows(am_pv, 0, m, 64, .float32),
                .part_idx = try sliceRows(am_pi, 0, m, 64, .int32),
                .out_ids = am_out,
                .nonfinite_flag = nf_flag,
            });
            _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = lfm,
                .part_val = try sliceRows(tk_pv, 0, m, 64, .float32),
                .part_idx = try sliceRows(tk_pi, 0, m, 64, .int32),
                .out_val = try sliceRows(tk_ov, 0, m, 1, .float32),
                .out_idx = try sliceRows(tk_oi, 0, m, 1, .int32),
                .nonfinite_flag = nf_flag,
                .k_req = 1,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
            const lf_s = lfm.hostSlice(f32).?;
            const am_s = am_out.hostSlice(i32).?;
            const tk_s = tk_oi.hostSlice(i32).?;
            for (0..m) |r| {
                const row_f32 = lf_s[r * V_SERVED .. (r + 1) * V_SERVED];
                const ref_row = ref_logits_bf16[(base + r) * V_SERVED .. (base + r + 1) * V_SERVED];
                for (row_f32, 0..) |v, j| {
                    if (!isExactBf16(v)) non_exact_bf16 += 1;
                    const got_bits: u32 = @bitCast(v);
                    const ref_bits: u32 = @bitCast(qs.bf16ToF32(ref_row[j]));
                    if (got_bits != ref_bits) {
                        if (bit_diffs == 0) {
                            first_diff_row = base + r;
                            first_diff_col = j;
                            first_ref_bits = ref_bits;
                            first_got_bits = got_bits;
                        }
                        bit_diffs += 1;
                    }
                }
                const want = ref_ids[base + r];
                if (argmaxLowestF32(row_f32) != want) diffs_cpu += 1;
                if (am_s[r] != want) diffs_argmax += 1;
                if (tk_s[r] != want) diffs_topk1 += 1;
            }
        }
        if (bit_diffs > 0) {
            std.debug.print(
                "FAIL direct HINT8 M={d}: bit_diffs={d} (first row={d} vocab={d} ref=0x{x:0>8} ({d}) got=0x{x:0>8} ({d}))\n",
                .{
                    m,
                    bit_diffs,
                    first_diff_row,
                    first_diff_col,
                    first_ref_bits,
                    @as(f32, @bitCast(first_ref_bits)),
                    first_got_bits,
                    @as(f32, @bitCast(first_got_bits)),
                },
            );
        }
        try std.testing.expectEqual(@as(usize, 0), non_exact_bf16);
        try std.testing.expectEqual(@as(usize, 0), bit_diffs);
        try std.testing.expectEqual(@as(usize, 0), diffs_cpu);
        try std.testing.expectEqual(@as(usize, 0), diffs_argmax);
        try std.testing.expectEqual(@as(usize, 0), diffs_topk1);
    }

    // 2b. F3 control (#415): with `.prompt_or_verify` (`force_hint8_gemv_chunked = false`),
    // M=13 and M=16 MUST keep the INT8-activation prompt path (never silently switched to BF16-act GEMV).
    for ([_]usize{ 13, 16 }) |m| {
        const xm = try sliceRows(x_all, 0, m, K_SERVED, .bfloat16);
        const lbm = try sliceRows(logits_bf16, 0, m, V_SERVED, .bfloat16);
        const lfm = try sliceRows(logits_f32, 0, m, V_SERVED, .float32);
        const lin_sc: linear_dispatch.LinearScratch = .{
            .rot_bf16 = try sliceRows(rot_bf16, 0, m, K_SERVED, .bfloat16),
            .quant_i8 = try sliceRows(quant_i8, 0, m, K_SERVED, .int8),
            .quant_s = try qs.Tensor.initContiguous(quant_s.mtlBuf(), quant_s.byteOffset(), quant_s.hostPtr(), &.{ @intCast(GROUPS_K), @intCast(m) }, .float32),
            .force_hint8_gemv_chunked = qwen4.step_kernels.forceChunkedDenseGemv(.prompt_or_verify),
        };
        var act_cache: linear_dispatch.ActCache = .{};
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, xm, lm_head, lbm, &act_cache, lin_sc);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, lbm, lfm);
        enc.end();
        _ = try cb.commitAndWait();

        var int8_prompt_diffs: usize = 0;
        const got_f32 = lfm.hostSlice(f32).?;
        for (0..m) |r| {
            const ref_row = ref_logits_bf16[r * V_SERVED .. (r + 1) * V_SERVED];
            const got_row = got_f32[r * V_SERVED .. (r + 1) * V_SERVED];
            for (0..V_SERVED) |j| {
                if (@as(u32, @bitCast(got_row[j])) != @as(u32, @bitCast(qs.bf16ToF32(ref_row[j])))) {
                    int8_prompt_diffs += 1;
                }
            }
        }
        try std.testing.expect(int8_prompt_diffs > 0);
    }

    // 3. Mutant control: unrounded direct F32 at M=4 MUST diverge from M=1 on the planted near-tie.
    {
        const m: usize = 4;
        const xm = try sliceRows(x_all, 0, m, K_SERVED, .bfloat16);
        const lfm = try sliceRows(logits_f32, 0, m, V_SERVED, .float32);
        const lin_sc: linear_dispatch.LinearScratch = .{
            .rot_bf16 = try sliceRows(rot_bf16, 0, m, K_SERVED, .bfloat16),
            .quant_i8 = try sliceRows(quant_i8, 0, m, K_SERVED, .int8),
            .quant_s = try qs.Tensor.initContiguous(quant_s.mtlBuf(), quant_s.byteOffset(), quant_s.hostPtr(), &.{ @intCast(GROUPS_K), @intCast(m) }, .float32),
        };
        nf_flag.hostSlice(u32).?[0] = 0;

        var act_cache: linear_dispatch.ActCache = .{};
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, xm, lm_head, lfm, &act_cache, lin_sc);
        enc.memoryBarrierBuffers();
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = lfm,
            .part_val = try sliceRows(am_pv, 0, m, 64, .float32),
            .part_idx = try sliceRows(am_pi, 0, m, 64, .int32),
            .out_ids = am_out,
            .nonfinite_flag = nf_flag,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        try std.testing.expect(am_out.hostSlice(i32).?[0] != ref_ids[0]);
    }

    try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
}

test "LM-head #84: explicit lowest-index tie-break across lanes, simdgroups, TGs, outer stride, and wide 45-row tie" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    _ = try qwen4.served_capture.warmServedPipelines(alloc, &ctx, .hint8, qwen4.step_forms.ServedKeys.forAotCapture(), qwen4.step_kernels.SpeedBorders.default);
    const rt_before = ctx.dev.runtimeCompileCount();

    const M_TIE: usize = 6;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const logits = try arena.allocTensor(&.{ @intCast(M_TIE), @intCast(V_SERVED) }, .float32);
    const am_pv = try arena.allocTensor(&.{ @intCast(M_TIE), 64 }, .float32);
    const am_pi = try arena.allocTensor(&.{ @intCast(M_TIE), 64 }, .int32);
    const am_out = try arena.allocTensor(&.{@intCast(M_TIE)}, .int32);
    const tk_pv = try arena.allocTensor(&.{ @intCast(M_TIE), 64 }, .float32);
    const tk_pi = try arena.allocTensor(&.{ @intCast(M_TIE), 64 }, .int32);
    const tk_ov = try arena.allocTensor(&.{ @intCast(M_TIE), 1 }, .float32);
    const tk_oi = try arena.allocTensor(&.{ @intCast(M_TIE), 1 }, .int32);
    const nf_flag = try arena.allocTensor(&.{1}, .uint32);

    const ls = logits.hostSlice(f32).?;
    @memset(ls, -3.5);
    const TIE_VAL: f32 = 7.5; // exact BF16

    // Row 0: adjacent lanes in same simdgroup
    ls[0 * V_SERVED + 17] = TIE_VAL;
    ls[0 * V_SERVED + 18] = TIE_VAL;
    // Row 1: across simdgroup boundary (lane 31 vs lane 0 of SG 1)
    ls[1 * V_SERVED + 31] = TIE_VAL;
    ls[1 * V_SERVED + 32] = TIE_VAL;
    // Row 2: across threadgroup boundary (TG 0 vs TG 1)
    ls[2 * V_SERVED + 255] = TIE_VAL;
    ls[2 * V_SERVED + 256] = TIE_VAL;
    // Row 3: across Stage-1 outer stride (64 * 256 = 16384)
    ls[3 * V_SERVED + 17] = TIE_VAL;
    ls[3 * V_SERVED + 17 + 16384] = TIE_VAL;
    // Row 4: last two vocab slots
    ls[4 * V_SERVED + (V_SERVED - 2)] = TIE_VAL;
    ls[4 * V_SERVED + (V_SERVED - 1)] = TIE_VAL;
    // Row 5: wide 45-row tie spanning 14 TGs (including 6 inside TG 0, lowest 7 wins)
    const tg0_ties = [_]usize{ 7, 13, 64, 129, 200, 255 };
    for (tg0_ties) |idx| ls[5 * V_SERVED + idx] = TIE_VAL;
    for (1..14) |tg| {
        ls[5 * V_SERVED + tg * 256 + 3] = TIE_VAL;
        ls[5 * V_SERVED + tg * 256 + 111] = TIE_VAL;
        ls[5 * V_SERVED + tg * 256 + 240] = TIE_VAL;
    }

    const want = [M_TIE]i32{ 17, 31, 255, 17, @intCast(V_SERVED - 2), 7 };
    nf_flag.hostSlice(u32).?[0] = 0;

    var cb = try ctx.beginCommandBuffer(false);
    errdefer cb.release();
    var enc = try cb.beginComputeConcurrent();
    _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
        .logits = logits,
        .part_val = am_pv,
        .part_idx = am_pi,
        .out_ids = am_out,
        .nonfinite_flag = nf_flag,
    });
    _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
        .logits = logits,
        .part_val = tk_pv,
        .part_idx = tk_pi,
        .out_val = tk_ov,
        .out_idx = tk_oi,
        .nonfinite_flag = nf_flag,
        .k_req = 1,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
    for (0..M_TIE) |r| {
        try std.testing.expectEqual(want[r], am_out.hostSlice(i32).?[r]);
        try std.testing.expectEqual(want[r], tk_oi.hostSlice(i32).?[r]);
        try std.testing.expectEqual(TIE_VAL, tk_ov.hostSlice(f32).?[r]);
    }
    try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
}

test "LM-head #84: served verify path (M=2,3,4,8) matches M=1 plain decode 0 diffs and never falls back to Q2" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    _ = try qwen4.served_capture.warmServedPipelines(alloc, &ctx, .hint8, qwen4.step_forms.ServedKeys.forAotCapture(), qwen4.step_kernels.SpeedBorders.default);
    const rt_before = ctx.dev.runtimeCompileCount();

    const N_TOKS: usize = 16;
    const MAX_M: usize = 8;

    // 1-layer served-geometry model (`V=248320, H=2048, HC=4, LR=256`, 1 verify-ready Full-Attention
    // + HINT8 MoE layer with zeroed residual projections so `h_final[r]` is row-invariant while
    // satisfying `verifyReady`): exercises the exact served `prepareForwardStepTree` ->
    // `encodeForwardStepIntoEncoder` (layer + `final_mixer` + `lm_head`) ->
    // `encodeArgmaxFiniteF32` / `encodeTopKFiniteF32` path for `.decode_batch` (M=1) and
    // `.tree_verify` (M=2, 3, 4, 8).
    const cfg = qwen4.served_model.withServedSizes(.{
        .vocab_size = @intCast(V_SERVED),
        .hidden_size = @intCast(K_SERVED),
        .num_hidden_layers = 1,
        .full_attention_interval = 1,
        .hc_count = @intCast(HC_SERVED),
        .hc_lowrank = @intCast(LR_SERVED),
        .has_ple = false,
        .hint8 = .{ .enabled = true, .is_hint4l_experts = false, .block_size = 256, .hadamard = 256 },
    });

    // Weight arena: embed_tokens (~1.02 GiB) + lm_head (~510 MiB) + corrupted Q2 (~130 MiB)
    // + 1 full-attn/HINT8-MoE layer (~900 MiB) + HC blocks (~30 MiB).
    var w_arena = try ctx.createArena(3072 * 1024 * 1024);
    defer w_arena.deinit();
    var sc_arena = try ctx.createArena(256 * 1024 * 1024);
    defer sc_arena.deinit();
    var slot_arena = try ctx.createArena(128 * 1024 * 1024);
    defer slot_arena.deinit();

    const allocZeroHint8 = struct {
        fn f(a: *qs.Arena, out_dim: i32, in_dim: i32) !model_weights.LinearTensor {
            const wq = try a.allocTensor(&.{ out_dim, in_dim }, .int8);
            const ws = try a.allocTensor(&.{ @divExact(in_dim, 256), out_dim }, .float32);
            @memset(wq.hostSlice(i8).?, 0);
            @memset(ws.hostSlice(f32).?, 0.0);
            return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
        }
    }.f;

    var seed: u64 = 0x84_5EED;

    // Embeddings: populate the 16 test token rows with diverse deterministic BF16 vectors.
    const embed_t = try w_arena.allocTensor(&.{ @intCast(V_SERVED), @intCast(K_SERVED) }, .bfloat16);
    {
        const es = embed_t.hostSlice(u16).?;
        for (0..N_TOKS) |tok| {
            const row = es[tok * K_SERVED .. (tok + 1) * K_SERVED];
            for (row) |*p| p.* = qs.f32ToBf16(randUniformF32(&seed, -1.0, 1.0));
        }
    }

    // Served HINT8 fused `turbonax_hc` blocks (`encodeHcDecodeL1/L2`, zero down/up/inject so
    // `final_mixer` mixes streams cleanly with 0 residual delta on layer 0).
    const hc_norm = try w_arena.allocTensor(&.{ @intCast(HC_SERVED), @intCast(K_SERVED) }, .bfloat16);
    @memset(hc_norm.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const hc_down = try allocZeroHint8(&w_arena, @intCast(LR_SERVED), @intCast(HC_SERVED * K_SERVED));
    const hc_up = try allocZeroHint8(&w_arena, @intCast(HC_SERVED * K_SERVED), @intCast(LR_SERVED));
    const hc_up_jhs_q = try w_arena.allocTensor(&.{ @intCast(K_SERVED), @intCast(HC_SERVED), @intCast(LR_SERVED) }, .int8);
    const hc_up_jhs_s = try w_arena.allocTensor(&.{ @intCast(K_SERVED), @intCast(HC_SERVED) }, .float32);
    const hc_inj_bf = try w_arena.allocTensor(&.{ @intCast(HC_SERVED), @intCast(HC_SERVED * K_SERVED) }, .bfloat16);
    const hc_inj_t = try w_arena.allocTensor(&.{ @intCast(HC_SERVED * K_SERVED), @intCast(HC_SERVED) }, .bfloat16);
    @memset(hc_up_jhs_q.hostSlice(i8).?, 0);
    @memset(hc_up_jhs_s.hostSlice(f32).?, 0.0);
    @memset(hc_inj_bf.hostSlice(u16).?, 0);
    @memset(hc_inj_t.hostSlice(u16).?, 0);

    const hc_with_inj: model_weights.HcTensorBlock = .{
        .hc_norm = hc_norm,
        .down = hc_down,
        .up = hc_up,
        .inject = .{ .bf16 = hc_inj_bf },
        .up_jhs_q = hc_up_jhs_q,
        .up_jhs_s = hc_up_jhs_s,
        .inject_t = .{ .raw = hc_inj_t },
    };
    const hc_final: model_weights.HcTensorBlock = .{
        .hc_norm = hc_norm,
        .down = hc_down,
        .up = hc_up,
        .up_jhs_q = hc_up_jhs_q,
        .up_jhs_s = hc_up_jhs_s,
    };

    // Layer 0: verify-ready Full-Attention + HINT8 MoE with zeroed residual projections (`o_proj`,
    // routed `dn_w`, `shared_down`) so `h_cur` stays finite, non-zero, and bit-identical across M.
    const norm_256 = try w_arena.allocTensor(&.{256}, .bfloat16);
    @memset(norm_256.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const norm_128 = try w_arena.allocTensor(&.{128}, .bfloat16);
    @memset(norm_128.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const full_block: model_weights.FullAttnTensorBlock = .{
        .q_proj = try allocZeroHint8(&w_arena, 8192, @intCast(K_SERVED)),
        .k_proj = try allocZeroHint8(&w_arena, 512, @intCast(K_SERVED)),
        .v_proj = try allocZeroHint8(&w_arena, 512, @intCast(K_SERVED)),
        .o_proj = try allocZeroHint8(&w_arena, @intCast(K_SERVED), 4096),
        .q_norm = norm_256,
        .k_norm = norm_256,
        .idx_qk = try allocZeroHint8(&w_arena, 640, @intCast(K_SERVED)),
        .idx_q_norm = norm_128,
        .idx_k_norm = norm_128,
        .joined_qkvi = try allocZeroHint8(&w_arena, 9856, @intCast(K_SERVED)),
    };

    const E_SERVED: i32 = 256;
    const I_SERVED: i32 = 512;
    const router_bf = try w_arena.allocTensor(&.{ E_SERVED, @intCast(K_SERVED) }, .bfloat16);
    const router_q = try w_arena.allocTensor(&.{ E_SERVED, @intCast(K_SERVED) }, .int8);
    const router_s = try w_arena.allocTensor(&.{ @intCast(GROUPS_K), E_SERVED }, .float32);
    const sg_rot = try w_arena.allocTensor(&.{@intCast(K_SERVED)}, .float32);
    const sh_gate_bf = try w_arena.allocTensor(&.{ 1, @intCast(K_SERVED) }, .bfloat16);
    const exp_gu_w = try w_arena.allocTensor(&.{ E_SERVED, 2 * I_SERVED, @intCast(K_SERVED) }, .int8);
    const exp_gu_s = try w_arena.allocTensor(&.{ E_SERVED, @intCast(GROUPS_K), 2 * I_SERVED }, .float32);
    const exp_gu_s_enb = try w_arena.allocTensor(&.{ E_SERVED, 2 * I_SERVED, @intCast(GROUPS_K) }, .float32);
    const exp_dn_w = try w_arena.allocTensor(&.{ E_SERVED, @intCast(K_SERVED), I_SERVED }, .int8);
    const exp_dn_s = try w_arena.allocTensor(&.{ E_SERVED, @divExact(I_SERVED, 256), @intCast(K_SERVED) }, .float32);
    const exp_dn_s_enb = try w_arena.allocTensor(&.{ E_SERVED, @intCast(K_SERVED), @divExact(I_SERVED, 256) }, .float32);
    @memset(router_bf.hostSlice(u16).?, 0);
    @memset(router_q.hostSlice(i8).?, 0);
    @memset(router_s.hostSlice(f32).?, 0.0);
    @memset(sg_rot.hostSlice(f32).?, 0.0);
    @memset(sh_gate_bf.hostSlice(u16).?, 0);
    @memset(exp_gu_w.hostSlice(i8).?, 0);
    @memset(exp_gu_s.hostSlice(f32).?, 0.0);
    @memset(exp_gu_s_enb.hostSlice(f32).?, 0.0);
    @memset(exp_dn_w.hostSlice(i8).?, 0);
    @memset(exp_dn_s.hostSlice(f32).?, 0.0);
    @memset(exp_dn_s_enb.hostSlice(f32).?, 0.0);

    const moe_block: model_weights.MoeTensorBlock = .{
        .router = .{ .bf16 = router_bf },
        .router_q = router_q,
        .router_s = router_s,
        .sg_rot_f32 = sg_rot,
        .experts = .{ .hint8 = .{
            .gu_w = exp_gu_w,
            .gu_s = exp_gu_s,
            .gu_s_enb = exp_gu_s_enb,
            .dn_w = exp_dn_w,
            .dn_s = exp_dn_s,
            .dn_s_enb = exp_dn_s_enb,
        } },
        .shared_gate = try allocZeroHint8(&w_arena, I_SERVED, @intCast(K_SERVED)),
        .shared_up = try allocZeroHint8(&w_arena, I_SERVED, @intCast(K_SERVED)),
        .shared_gate_up = try allocZeroHint8(&w_arena, 2 * I_SERVED, @intCast(K_SERVED)),
        .shared_down = try allocZeroHint8(&w_arena, @intCast(K_SERVED), I_SERVED),
        .shared_expert_gate = .{ .bf16 = sh_gate_bf },
    };

    var layers = [_]model_weights.LayerTensors{.{
        .hc_attn = hc_with_inj,
        .hc_mlp = hc_with_inj,
        .attn = .{ .full = full_block },
        .moe = moe_block,
    }};
    const gdn_q_scale = try w_arena.allocTensor(&.{1}, .bfloat16);
    const gdn_k_scale = try w_arena.allocTensor(&.{1}, .bfloat16);
    // Match the real model loader (`model_weights.zig`: `1/dk` and `1/sqrt(dk)` for `dk = 128`)
    // so GDN recurrence does not overflow `|k|^2` to NaN in the state tensor.
    gdn_q_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / 128.0);
    gdn_k_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / @sqrt(128.0));

    // Real served HINT8 LM head (`w_s` is `[GROUPS_K, V_SERVED]`).
    const lm_wq = try w_arena.allocTensor(&.{ @intCast(V_SERVED), @intCast(K_SERVED) }, .int8);
    const lm_ws = try w_arena.allocTensor(&.{ @intCast(GROUPS_K), @intCast(V_SERVED) }, .float32);
    fillHint8Weights(lm_wq, lm_ws, &seed);

    // Deliberately corrupted all-zero Q2 LM-head weights attached to `weights.lm_head_q2`:
    // if verify ever fell back to Q2, every token would collapse to garbage index 0.
    const q2_wq = try w_arena.allocTensor(&.{ @intCast(V_SERVED), @intCast(K_SERVED / 4) }, .uint8);
    const q2_ws = try w_arena.allocTensor(&.{ @intCast(V_SERVED), @intCast(K_SERVED / 64) }, .float16);
    const q2_wb = try w_arena.allocTensor(&.{ @intCast(V_SERVED), @intCast(K_SERVED / 64) }, .float16);
    const q2_sup = try w_arena.allocTensor(&.{@intCast(V_SERVED)}, .uint8);
    @memset(q2_wq.hostSlice(u8).?, 0);
    @memset(q2_ws.hostSlice(u16).?, 0);
    @memset(q2_wb.hostSlice(u16).?, 0);
    @memset(q2_sup.hostSlice(u8).?, 0);

    var weights: model_weights.LoadedQwen4Weights = .{
        .allocator = alloc,
        .prefix = "model",
        .active_route = .hint8,
        .embed_tokens = .{ .bf16 = embed_t },
        .lm_head = .{ .hint8 = .{ .w_q = lm_wq, .w_s = lm_ws } },
        .lm_head_q2 = .{
            .wq_q2 = q2_wq,
            .ws_q2 = q2_ws,
            .wb_q2 = q2_wb,
            .suppress_mask = q2_sup,
            .vocab = @intCast(V_SERVED),
            .k_dim = @intCast(K_SERVED),
        },
        .final_mixer = hc_final,
        .layers = &layers,
        .gdn_q_scale_bf16 = gdn_q_scale,
        .gdn_k_scale_bf16 = gdn_k_scale,
    };
    try std.testing.expect(forward_dataflow.verifyReady(.hint8, cfg, &weights, 16) == .ready);

    const logits_f32 = try slot_arena.allocTensor(&.{ @intCast(MAX_M), @intCast(V_SERVED) }, .float32);
    var kvk = [_]qs.Tensor{try slot_arena.allocTensor(&.{ 1, 2, 32, 256 }, .bfloat16)};
    var kvv = [_]qs.Tensor{try slot_arena.allocTensor(&.{ 1, 2, 32, 256 }, .bfloat16)};
    var qsa_kp = [_]qs.Tensor{try slot_arena.allocTensor(&.{ 16, 128 }, .bfloat16)};
    var qsa_kt = [_]qs.Tensor{try slot_arena.allocTensor(&.{ 4, 128 }, .bfloat16)};
    @memset(kvk[0].hostSlice(u16).?, 0);
    @memset(kvv[0].hostSlice(u16).?, 0);
    @memset(qsa_kp[0].hostSlice(u16).?, 0);
    @memset(qsa_kt[0].hostSlice(u16).?, 0);
    var qsa_tl = [_]u32{0};
    var qsa_nb = [_]u32{0};
    var cand_k = [_]qs.Tensor{try slot_arena.allocTensor(&.{ 1, 2, @intCast(MAX_M), 256 }, .bfloat16)};
    var cand_v = [_]qs.Tensor{try slot_arena.allocTensor(&.{ 1, 2, @intCast(MAX_M), 256 }, .bfloat16)};
    var cand_kr = [_]qs.Tensor{try slot_arena.allocTensor(&.{ @intCast(MAX_M), 128 }, .bfloat16)};
    const am_pv = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 64 }, .float32);
    const am_pi = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 64 }, .int32);
    const am_out = try slot_arena.allocTensor(&.{@intCast(MAX_M)}, .int32);
    const tk_pv = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 64 }, .float32);
    const tk_pi = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 64 }, .int32);
    const tk_ov = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 1 }, .float32);
    const tk_oi = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 1 }, .int32);
    const nf_flag = try slot_arena.allocTensor(&.{1}, .uint32);

    var slot: forward_dataflow.SlotDataflowState = .{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .kv_k_caches = &kvk,
        .kv_v_caches = &kvv,
        .qsa_k_pools = &qsa_kp,
        .qsa_k_raw_tails = &qsa_kt,
        .qsa_k_tail_lens = &qsa_tl,
        .qsa_nb_cached = &qsa_nb,
        .logits_f32 = logits_f32,
        .verify_capture = .{
            .attn_cand_k = &cand_k,
            .attn_cand_v = &cand_v,
            .attn_cand_kraw = &cand_kr,
        },
    };

    // Plant a deterministic sub-BF16-ULP near-tie on token 0 via an initial M=1 probe.
    {
        try sc_arena.reset();
        const tok0 = [_]u32{0};
        const prep0 = try forward_dataflow.prepareForwardStepTree(
            ctx.dev,
            &sc_arena,
            &weights,
            cfg,
            .hint8,
            .decode_batch,
            &tok0,
            null,
            null,
            &slot,
            true,
            null,
            null,
        );
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        var tel: call_telemetry.CallTelemetry = .{};
        _ = try forward_dataflow.encodeForwardStepIntoEncoder(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            null,
            null,
            false,
            &sc_arena,
            &prep0,
            &weights,
            cfg,
            .hint8,
            .decode_batch,
            &tok0,
            &slot,
            .f32_host,
            &tel,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const row0 = logits_f32.hostSlice(f32).?[0..V_SERVED];
        const win0: usize = @intCast(argmaxLowestF32(row0));
        try std.testing.expect(row0[win0] > 0.0);
        _ = plantBf16NearTie(lm_wq, lm_ws, win0, row0[win0]);
    }

    // 1. Plain decode reference (`M=1`, `.decode_batch`) through the served forward path.
    var ref_ids: [N_TOKS]i32 = undefined;
    const ref_logits_bf16 = try alloc.alloc(u16, N_TOKS * V_SERVED);
    defer alloc.free(ref_logits_bf16);
    var non_zero_count: usize = 0;
    for (0..N_TOKS) |ti| {
        try sc_arena.reset();
        const tok = [_]u32{@intCast(ti)};
        const prep = try forward_dataflow.prepareForwardStepTree(
            ctx.dev,
            &sc_arena,
            &weights,
            cfg,
            .hint8,
            .decode_batch,
            &tok,
            null,
            null,
            &slot,
            true,
            null,
            null,
        );
        nf_flag.hostSlice(u32).?[0] = 0;
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        var tel: call_telemetry.CallTelemetry = .{};
        const meta = try forward_dataflow.encodeForwardStepIntoEncoder(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            null,
            null,
            false,
            &sc_arena,
            &prep,
            &weights,
            cfg,
            .hint8,
            .decode_batch,
            &tok,
            &slot,
            .f32_host,
            &tel,
        );
        try std.testing.expect(!meta.prof_lm_direct_f32);
        enc.memoryBarrierBuffers();
        const lf1 = try sliceRows(logits_f32, 0, 1, V_SERVED, .float32);
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
            .logits = lf1,
            .part_val = try sliceRows(am_pv, 0, 1, 64, .float32),
            .part_idx = try sliceRows(am_pi, 0, 1, 64, .int32),
            .out_ids = am_out,
            .nonfinite_flag = nf_flag,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
        const row_f32 = lf1.hostSlice(f32).?;
        const dst_ref = ref_logits_bf16[ti * V_SERVED .. (ti + 1) * V_SERVED];
        for (row_f32, 0..) |v, j| {
            const b16 = qs.f32ToBf16(v);
            try std.testing.expectEqual(@as(u32, @bitCast(v)), @as(u32, @bitCast(qs.bf16ToF32(b16))));
            dst_ref[j] = b16;
        }
        const id = am_out.hostSlice(i32).?[0];
        try std.testing.expectEqual(argmaxLowestF32(row_f32), id);
        if (id != 0) non_zero_count += 1;
        ref_ids[ti] = id;
    }
    try std.testing.expect(non_zero_count >= N_TOKS - 1);

    // 2. Served verify path (`.tree_verify`) at M=2, 3, 4, 8: must match M=1 plain decode with
    //    0 bit differences across all logits and 0 differing tokens, take `prof_lm_direct_f32 == true`
    //    for M=2, 3 and direct BF16 (`prof_lm_direct_f32 == false`) for M=4, 8, emit exact BF16
    //    logits, and never touch the corrupted `weights.lm_head_q2`.
    for ([_]usize{ 2, 3, 4, 8 }) |m| {
        var diffs_argmax: usize = 0;
        var diffs_topk1: usize = 0;
        var non_exact_bf16: usize = 0;
        var bit_diffs: usize = 0;
        var first_diff_row: usize = 0;
        var first_diff_col: usize = 0;
        var first_ref_bits: u32 = 0;
        var first_got_bits: u32 = 0;

        var base: usize = 0;
        while (base + m <= N_TOKS) : (base += m) {
            var batch_toks: [MAX_M]u32 = undefined;
            for (0..m) |r| batch_toks[r] = @intCast(base + r);
            const tree = try spec_tree.SpecTree.fromLinearChain(batch_toks[0], batch_toks[1..m]);

            try sc_arena.reset();
            const prep = try forward_dataflow.prepareForwardStepTree(
                ctx.dev,
                &sc_arena,
                &weights,
                cfg,
                .hint8,
                .tree_verify,
                tree.tokens[0..tree.len],
                null,
                &tree,
                &slot,
                true,
                null,
                null,
            );
            nf_flag.hostSlice(u32).?[0] = 0;

            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var tel: call_telemetry.CallTelemetry = .{};
            const meta = try forward_dataflow.encodeForwardStepIntoEncoder(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                &enc,
                null,
                null,
                false,
                &sc_arena,
                &prep,
                &weights,
                cfg,
                .hint8,
                .tree_verify,
                tree.tokens[0..tree.len],
                &slot,
                .f32_host,
                &tel,
            );
            try std.testing.expectEqual(m == 2 or m == 3, meta.prof_lm_direct_f32);
            enc.memoryBarrierBuffers();

            const lfm = try sliceRows(logits_f32, 0, m, V_SERVED, .float32);
            _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = lfm,
                .part_val = try sliceRows(am_pv, 0, m, 64, .float32),
                .part_idx = try sliceRows(am_pi, 0, m, 64, .int32),
                .out_ids = am_out,
                .nonfinite_flag = nf_flag,
            });
            _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = lfm,
                .part_val = try sliceRows(tk_pv, 0, m, 64, .float32),
                .part_idx = try sliceRows(tk_pi, 0, m, 64, .int32),
                .out_val = try sliceRows(tk_ov, 0, m, 1, .float32),
                .out_idx = try sliceRows(tk_oi, 0, m, 1, .int32),
                .nonfinite_flag = nf_flag,
                .k_req = 1,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqual(@as(u32, 0), nf_flag.hostSlice(u32).?[0]);
            const lf_s = lfm.hostSlice(f32).?;
            const am_s = am_out.hostSlice(i32).?;
            const tk_s = tk_oi.hostSlice(i32).?;
            for (0..m) |r| {
                const row_f32 = lf_s[r * V_SERVED .. (r + 1) * V_SERVED];
                const ref_row = ref_logits_bf16[(base + r) * V_SERVED .. (base + r + 1) * V_SERVED];
                for (row_f32, 0..) |v, j| {
                    if (!isExactBf16(v)) non_exact_bf16 += 1;
                    const got_bits: u32 = @bitCast(v);
                    const ref_bits: u32 = @bitCast(qs.bf16ToF32(ref_row[j]));
                    if (got_bits != ref_bits) {
                        if (bit_diffs == 0) {
                            first_diff_row = base + r;
                            first_diff_col = j;
                            first_ref_bits = ref_bits;
                            first_got_bits = got_bits;
                        }
                        bit_diffs += 1;
                    }
                }
                const want = ref_ids[base + r];
                if (am_s[r] != want) diffs_argmax += 1;
                if (tk_s[r] != want) diffs_topk1 += 1;
            }
        }
        if (bit_diffs > 0) {
            std.debug.print(
                "FAIL served verify M={d}: bit_diffs={d} (first row={d} vocab={d} ref=0x{x:0>8} ({d}) got=0x{x:0>8} ({d}))\n",
                .{
                    m,
                    bit_diffs,
                    first_diff_row,
                    first_diff_col,
                    first_ref_bits,
                    @as(f32, @bitCast(first_ref_bits)),
                    first_got_bits,
                    @as(f32, @bitCast(first_got_bits)),
                },
            );
        }
        try std.testing.expectEqual(@as(usize, 0), non_exact_bf16);
        try std.testing.expectEqual(@as(usize, 0), bit_diffs);
        try std.testing.expectEqual(@as(usize, 0), diffs_argmax);
        try std.testing.expectEqual(@as(usize, 0), diffs_topk1);
    }

    try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
}

test "BF16 uint4 Argmax & TopK (k=1,8,32,64) match F32 0-ULP on V=248320 & odd V=1029 (+ ties, NaN/+Inf/-Inf, neg-only, mask, 1-bit mutant)" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    _ = try qwen4.served_capture.warmServedPipelines(std.testing.allocator, &ctx, .hint8, qwen4.step_forms.ServedKeys.forAotCapture(), qwen4.step_kernels.SpeedBorders.default);
    const rt_before = ctx.dev.runtimeCompileCount();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const M_ROWS: usize = 4;
    for ([_]usize{ V_SERVED, 1029 }) |vocab| {
        try arena.reset();
        const logits_bf16 = try arena.allocTensor(&.{ @intCast(M_ROWS), @intCast(vocab) }, .bfloat16);
        const logits_f32 = try arena.allocTensor(&.{ @intCast(M_ROWS), @intCast(vocab) }, .float32);
        const mask_t = try arena.allocTensor(&.{@intCast(vocab)}, .uint8);
        @memset(mask_t.hostSlice(u8).?, 0);

        const am_pv = try arena.allocTensor(&.{ @intCast(M_ROWS), 64 }, .float32);
        const am_pi = try arena.allocTensor(&.{ @intCast(M_ROWS), 64 }, .int32);
        const am_out_bf16 = try arena.allocTensor(&.{@intCast(M_ROWS)}, .int32);
        const am_out_f32 = try arena.allocTensor(&.{@intCast(M_ROWS)}, .int32);

        const tk_pv = try arena.allocTensor(&.{ @intCast(M_ROWS), 64 * 64 }, .float32);
        const tk_pi = try arena.allocTensor(&.{ @intCast(M_ROWS), 64 * 64 }, .int32);
        const tk_ov_bf16 = try arena.allocTensor(&.{ @intCast(M_ROWS), 64 }, .float32);
        const tk_oi_bf16 = try arena.allocTensor(&.{ @intCast(M_ROWS), 64 }, .int32);
        const tk_ov_f32 = try arena.allocTensor(&.{ @intCast(M_ROWS), 64 }, .float32);
        const tk_oi_f32 = try arena.allocTensor(&.{ @intCast(M_ROWS), 64 }, .int32);
        const nf_bf16 = try arena.allocTensor(&.{1}, .uint32);
        const nf_f32 = try arena.allocTensor(&.{1}, .uint32);

        const lb = logits_bf16.hostSlice(u16).?;
        const lf = logits_f32.hostSlice(f32).?;
        var seed: u64 = 0xBEEF_1000 +% vocab;
        for (0..M_ROWS) |r| {
            for (0..vocab) |c| {
                const val: f32 = if (r == 1)
                    // Row 1: strictly negative-only logits
                    randUniformF32(&seed, -120.0, -0.5)
                else
                    randUniformF32(&seed, -12.0, 12.0);
                const b = qs.f32ToBf16(val);
                lb[r * vocab + c] = b;
            }
        }
        // Row 0: exact ties spanning lanes, simdgroups, threadgroups, and odd tail (lowest index wins!).
        const tie_b = qs.f32ToBf16(31.5);
        const tie_positions = [_]usize{ 3, 7, 33, 255, 256, 513, vocab - 2, vocab - 1 };
        for (tie_positions) |tp| {
            if (tp < vocab) lb[tp] = tie_b;
        }
        // Row 2: plant top-1 at index 17 and suppress it in the masked run; runner-up at vocab - 1.
        lb[2 * vocab + 17] = qs.f32ToBf16(42.0);
        lb[2 * vocab + (vocab - 1)] = qs.f32ToBf16(40.0);
        // Row 3: plant close pair at indices 100 and 777 so a 1-bit BF16 increment flips winner!
        const base_r3 = qs.f32ToBf16(24.0);
        lb[3 * vocab + 100] = base_r3;
        lb[3 * vocab + 777] = base_r3;

        // Widen BF16 -> exact F32 reference buffer.
        for (lb, 0..) |b, i| lf[i] = qs.bf16ToF32(b);

        // 1. Unmasked & masked Argmax + TopK (k = 1, 8, 32, 64) 0-ULP parity vs F32
        for ([_]bool{ false, true }) |with_mask| {
            mask_t.hostSlice(u8).?[17] = if (with_mask) 1 else 0;
            const mask_opt: ?qs.Tensor = if (with_mask) mask_t else null;

            nf_bf16.hostSlice(u32).?[0] = 0;
            nf_f32.hostSlice(u32).?[0] = 0;
            {
                var cb = try ctx.beginCommandBuffer(false);
                errdefer cb.release();
                var enc = try cb.beginComputeConcurrent();
                _ = try qwen4_model.dispatch.encodeArgmaxFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = logits_bf16,
                    .part_val = am_pv,
                    .part_idx = am_pi,
                    .out_ids = am_out_bf16,
                    .nonfinite_flag = nf_bf16,
                    .suppress_mask = mask_opt,
                });
                enc.memoryBarrierBuffers();
                _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = logits_f32,
                    .part_val = am_pv,
                    .part_idx = am_pi,
                    .out_ids = am_out_f32,
                    .nonfinite_flag = nf_f32,
                    .suppress_mask = mask_opt,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqual(@as(u32, 0), nf_bf16.hostSlice(u32).?[0]);
            try std.testing.expectEqual(@as(u32, 0), nf_f32.hostSlice(u32).?[0]);
            try std.testing.expectEqualSlices(i32, am_out_f32.hostSlice(i32).?, am_out_bf16.hostSlice(i32).?);
            try std.testing.expectEqual(@as(i32, 3), am_out_bf16.hostSlice(i32).?[0]);
            try std.testing.expectEqual(@as(i32, if (with_mask) @intCast(vocab - 1) else 17), am_out_bf16.hostSlice(i32).?[2]);
            try std.testing.expectEqual(@as(i32, 100), am_out_bf16.hostSlice(i32).?[3]);

            for ([_]u32{ 1, 8, 32, 64 }) |k_req| {
                nf_bf16.hostSlice(u32).?[0] = 0;
                nf_f32.hostSlice(u32).?[0] = 0;
                const pv_k = try sliceRows(tk_pv, 0, M_ROWS, 64 * @as(usize, k_req), .float32);
                const pi_k = try sliceRows(tk_pi, 0, M_ROWS, 64 * @as(usize, k_req), .int32);
                const ov_b = try sliceRows(tk_ov_bf16, 0, M_ROWS, @as(usize, k_req), .float32);
                const oi_b = try sliceRows(tk_oi_bf16, 0, M_ROWS, @as(usize, k_req), .int32);
                const ov_f = try sliceRows(tk_ov_f32, 0, M_ROWS, @as(usize, k_req), .float32);
                const oi_f = try sliceRows(tk_oi_f32, 0, M_ROWS, @as(usize, k_req), .int32);
                var cb = try ctx.beginCommandBuffer(false);
                errdefer cb.release();
                var enc = try cb.beginComputeConcurrent();
                _ = try qwen4_model.dispatch.encodeTopKFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = logits_bf16,
                    .part_val = pv_k,
                    .part_idx = pi_k,
                    .out_val = ov_b,
                    .out_idx = oi_b,
                    .nonfinite_flag = nf_bf16,
                    .k_req = k_req,
                    .suppress_mask = mask_opt,
                });
                enc.memoryBarrierBuffers();
                _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = logits_f32,
                    .part_val = pv_k,
                    .part_idx = pi_k,
                    .out_val = ov_f,
                    .out_idx = oi_f,
                    .nonfinite_flag = nf_f32,
                    .k_req = k_req,
                    .suppress_mask = mask_opt,
                });
                enc.end();
                _ = try cb.commitAndWait();

                try std.testing.expectEqual(@as(u32, 0), nf_bf16.hostSlice(u32).?[0]);
                try std.testing.expectEqual(@as(u32, 0), nf_f32.hostSlice(u32).?[0]);
                const n_out = M_ROWS * @as(usize, k_req);
                try std.testing.expectEqualSlices(i32, oi_f.hostSlice(i32).?[0..n_out], oi_b.hostSlice(i32).?[0..n_out]);
                for (ov_f.hostSlice(f32).?[0..n_out], ov_b.hostSlice(f32).?[0..n_out]) |fv, bv| {
                    try std.testing.expectEqual(@as(u32, @bitCast(fv)), @as(u32, @bitCast(bv)));
                }
            }
        }

        // 2. 1-bit BF16 logit mutation flips Row 3 winner from 100 -> 777!
        lb[3 * vocab + 777] = base_r3 + 1;
        lf[3 * vocab + 777] = qs.bf16ToF32(base_r3 + 1);
        {
            nf_bf16.hostSlice(u32).?[0] = 0;
            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qwen4_model.dispatch.encodeArgmaxFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = logits_bf16,
                .part_val = am_pv,
                .part_idx = am_pi,
                .out_ids = am_out_bf16,
                .nonfinite_flag = nf_bf16,
            });
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expectEqual(@as(u32, 0), nf_bf16.hostSlice(u32).?[0]);
            try std.testing.expectEqual(@as(i32, 777), am_out_bf16.hostSlice(i32).?[3]);
        }

        // 3. Per-lane NaN / +Inf / -Inf detection at even lane, odd lane, and odd-vocab tail!
        const nonfinite_cases = [_]struct { bits: u16, pos: usize }{
            .{ .bits = 0x7FC0, .pos = 8 }, // qNaN in even lane of uint4.x
            .{ .bits = 0x7FC3, .pos = 9 }, // payload NaN in odd lane of uint4.x
            .{ .bits = 0x7F80, .pos = 259 }, // +Inf in odd lane
            .{ .bits = 0xFF80, .pos = vocab - 1 }, // -Inf in last slot (odd tail when V=1029)
        };
        for (nonfinite_cases) |nc| {
            const saved = lb[nc.pos];
            lb[nc.pos] = nc.bits;
            defer lb[nc.pos] = saved;

            for ([_]u32{ 0, 1, 32 }) |mode| {
                nf_bf16.hostSlice(u32).?[0] = 0;
                var cb = try ctx.beginCommandBuffer(false);
                errdefer cb.release();
                var enc = try cb.beginComputeConcurrent();
                if (mode == 0) {
                    _ = try qwen4_model.dispatch.encodeArgmaxFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
                        .logits = logits_bf16,
                        .part_val = am_pv,
                        .part_idx = am_pi,
                        .out_ids = am_out_bf16,
                        .nonfinite_flag = nf_bf16,
                    });
                } else {
                    const pv_k = try sliceRows(tk_pv, 0, M_ROWS, 64 * @as(usize, mode), .float32);
                    const pi_k = try sliceRows(tk_pi, 0, M_ROWS, 64 * @as(usize, mode), .int32);
                    const ov_b = try sliceRows(tk_ov_bf16, 0, M_ROWS, @as(usize, mode), .float32);
                    const oi_b = try sliceRows(tk_oi_bf16, 0, M_ROWS, @as(usize, mode), .int32);
                    _ = try qwen4_model.dispatch.encodeTopKFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
                        .logits = logits_bf16,
                        .part_val = pv_k,
                        .part_idx = pi_k,
                        .out_val = ov_b,
                        .out_idx = oi_b,
                        .nonfinite_flag = nf_bf16,
                        .k_req = mode,
                    });
                }
                enc.end();
                _ = try cb.commitAndWait();
                try std.testing.expectEqual(@as(u32, 1), nf_bf16.hostSlice(u32).?[0]);
            }
        }
    }

    try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
}

test "LM-head Item 3: HINT8 M in {1..8} .bf16_only matches .f32_host 0-ULP + M=2,3 keep F32 + non-circular oracle (rt_jit == 0)" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    _ = try qwen4.served_capture.warmServedPipelines(alloc, &ctx, .hint8, qwen4.step_forms.ServedKeys.forAotCapture(), qwen4.step_kernels.SpeedBorders.default);
    const rt_before = ctx.dev.runtimeCompileCount();

    const MAX_M: usize = 16;
    const cfg = qwen4.served_model.withServedSizes(.{
        .vocab_size = @intCast(V_SERVED),
        .hidden_size = @intCast(K_SERVED),
        .num_hidden_layers = 1,
        .full_attention_interval = 1,
        .hc_count = @intCast(HC_SERVED),
        .hc_lowrank = @intCast(LR_SERVED),
        .has_ple = false,
        .hint8 = .{ .enabled = true, .is_hint4l_experts = false, .block_size = 256, .hadamard = 256 },
    });

    var w_arena = try ctx.createArena(3072 * 1024 * 1024);
    defer w_arena.deinit();
    var slot_arena = try ctx.createArena(128 * 1024 * 1024);
    defer slot_arena.deinit();
    const max_batch: usize = qwen4.step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS;
    // Section 3 allocates rot_buf + 2 BF16 + 2 F32 [max_batch, V_SERVED] comparison tensors (12 B/elem).
    var sc_arena = try ctx.createArena(@max(256 * 1024 * 1024, max_batch * V_SERVED * 12 + 32 * 1024 * 1024));
    defer sc_arena.deinit();

    const allocZeroHint8 = struct {
        fn f(a: *qs.Arena, out_dim: i32, in_dim: i32) !model_weights.LinearTensor {
            const wq = try a.allocTensor(&.{ out_dim, in_dim }, .int8);
            const ws = try a.allocTensor(&.{ @divExact(in_dim, 256), out_dim }, .float32);
            @memset(wq.hostSlice(i8).?, 0);
            @memset(ws.hostSlice(f32).?, 0.0);
            return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
        }
    }.f;

    var seed: u64 = 0x173_0003;
    const embed_w = try w_arena.allocTensor(&.{ @intCast(V_SERVED), @intCast(K_SERVED) }, .bfloat16);
    {
        const es = embed_w.hostSlice(u16).?;
        for ([_]usize{ 3, 7, 11, 19, 23, 29, 31, 37, 41, 43 }) |tok| {
            const row = es[tok * K_SERVED .. (tok + 1) * K_SERVED];
            for (row) |*p| p.* = qs.f32ToBf16(randUniformF32(&seed, -1.0, 1.0));
        }
    }

    const hc_norm = try w_arena.allocTensor(&.{ @intCast(HC_SERVED), @intCast(K_SERVED) }, .bfloat16);
    @memset(hc_norm.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const hc_down = try allocZeroHint8(&w_arena, @intCast(LR_SERVED), @intCast(HC_SERVED * K_SERVED));
    const hc_up = try allocZeroHint8(&w_arena, @intCast(HC_SERVED * K_SERVED), @intCast(LR_SERVED));
    const hc_up_jhs_q = try w_arena.allocTensor(&.{ @intCast(K_SERVED), @intCast(HC_SERVED), @intCast(LR_SERVED) }, .int8);
    const hc_up_jhs_s = try w_arena.allocTensor(&.{ @intCast(K_SERVED), @intCast(HC_SERVED) }, .float32);
    const hc_inj_bf = try w_arena.allocTensor(&.{ @intCast(HC_SERVED), @intCast(HC_SERVED * K_SERVED) }, .bfloat16);
    const hc_inj_t = try w_arena.allocTensor(&.{ @intCast(HC_SERVED * K_SERVED), @intCast(HC_SERVED) }, .bfloat16);
    @memset(hc_up_jhs_q.hostSlice(i8).?, 0);
    @memset(hc_up_jhs_s.hostSlice(f32).?, 0.0);
    @memset(hc_inj_bf.hostSlice(u16).?, 0);
    @memset(hc_inj_t.hostSlice(u16).?, 0);

    const hc_with_inj: model_weights.HcTensorBlock = .{
        .hc_norm = hc_norm,
        .down = hc_down,
        .up = hc_up,
        .inject = .{ .bf16 = hc_inj_bf },
        .up_jhs_q = hc_up_jhs_q,
        .up_jhs_s = hc_up_jhs_s,
        .inject_t = .{ .raw = hc_inj_t },
    };
    const hc_final: model_weights.HcTensorBlock = .{
        .hc_norm = hc_norm,
        .down = hc_down,
        .up = hc_up,
        .up_jhs_q = hc_up_jhs_q,
        .up_jhs_s = hc_up_jhs_s,
    };

    const norm_256 = try w_arena.allocTensor(&.{256}, .bfloat16);
    @memset(norm_256.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const norm_128 = try w_arena.allocTensor(&.{128}, .bfloat16);
    @memset(norm_128.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const full_block: model_weights.FullAttnTensorBlock = .{
        .q_proj = try allocZeroHint8(&w_arena, 8192, @intCast(K_SERVED)),
        .k_proj = try allocZeroHint8(&w_arena, 512, @intCast(K_SERVED)),
        .v_proj = try allocZeroHint8(&w_arena, 512, @intCast(K_SERVED)),
        .o_proj = try allocZeroHint8(&w_arena, @intCast(K_SERVED), 4096),
        .q_norm = norm_256,
        .k_norm = norm_256,
        .idx_qk = try allocZeroHint8(&w_arena, 640, @intCast(K_SERVED)),
        .idx_q_norm = norm_128,
        .idx_k_norm = norm_128,
        .joined_qkvi = try allocZeroHint8(&w_arena, 9856, @intCast(K_SERVED)),
    };

    const E_SERVED: i32 = 256;
    const I_SERVED: i32 = 512;
    const router_bf = try w_arena.allocTensor(&.{ E_SERVED, @intCast(K_SERVED) }, .bfloat16);
    const router_q = try w_arena.allocTensor(&.{ E_SERVED, @intCast(K_SERVED) }, .int8);
    const router_s = try w_arena.allocTensor(&.{ @intCast(GROUPS_K), E_SERVED }, .float32);
    const sg_rot = try w_arena.allocTensor(&.{@intCast(K_SERVED)}, .float32);
    const sh_gate_bf = try w_arena.allocTensor(&.{ 1, @intCast(K_SERVED) }, .bfloat16);
    const exp_gu_w = try w_arena.allocTensor(&.{ E_SERVED, 2 * I_SERVED, @intCast(K_SERVED) }, .int8);
    const exp_gu_s = try w_arena.allocTensor(&.{ E_SERVED, @intCast(GROUPS_K), 2 * I_SERVED }, .float32);
    const exp_gu_s_enb = try w_arena.allocTensor(&.{ E_SERVED, 2 * I_SERVED, @intCast(GROUPS_K) }, .float32);
    const exp_dn_w = try w_arena.allocTensor(&.{ E_SERVED, @intCast(K_SERVED), I_SERVED }, .int8);
    const exp_dn_s = try w_arena.allocTensor(&.{ E_SERVED, @divExact(I_SERVED, 256), @intCast(K_SERVED) }, .float32);
    const exp_dn_s_enb = try w_arena.allocTensor(&.{ E_SERVED, @intCast(K_SERVED), @divExact(I_SERVED, 256) }, .float32);
    @memset(router_bf.hostSlice(u16).?, 0);
    @memset(router_q.hostSlice(i8).?, 0);
    @memset(router_s.hostSlice(f32).?, 0.0);
    @memset(sg_rot.hostSlice(f32).?, 0.0);
    @memset(sh_gate_bf.hostSlice(u16).?, 0);
    @memset(exp_gu_w.hostSlice(i8).?, 0);
    @memset(exp_gu_s.hostSlice(f32).?, 0.0);
    @memset(exp_gu_s_enb.hostSlice(f32).?, 0.0);
    @memset(exp_dn_w.hostSlice(i8).?, 0);
    @memset(exp_dn_s.hostSlice(f32).?, 0.0);
    @memset(exp_dn_s_enb.hostSlice(f32).?, 0.0);

    const moe_block: model_weights.MoeTensorBlock = .{
        .router = .{ .bf16 = router_bf },
        .router_q = router_q,
        .router_s = router_s,
        .sg_rot_f32 = sg_rot,
        .experts = .{ .hint8 = .{
            .gu_w = exp_gu_w,
            .gu_s = exp_gu_s,
            .gu_s_enb = exp_gu_s_enb,
            .dn_w = exp_dn_w,
            .dn_s = exp_dn_s,
            .dn_s_enb = exp_dn_s_enb,
        } },
        .shared_gate = try allocZeroHint8(&w_arena, I_SERVED, @intCast(K_SERVED)),
        .shared_up = try allocZeroHint8(&w_arena, I_SERVED, @intCast(K_SERVED)),
        .shared_gate_up = try allocZeroHint8(&w_arena, 2 * I_SERVED, @intCast(K_SERVED)),
        .shared_down = try allocZeroHint8(&w_arena, @intCast(K_SERVED), I_SERVED),
        .shared_expert_gate = .{ .bf16 = sh_gate_bf },
    };

    var layers = [_]model_weights.LayerTensors{.{
        .hc_attn = hc_with_inj,
        .hc_mlp = hc_with_inj,
        .attn = .{ .full = full_block },
        .moe = moe_block,
    }};
    const gdn_q_scale = try w_arena.allocTensor(&.{1}, .bfloat16);
    const gdn_k_scale = try w_arena.allocTensor(&.{1}, .bfloat16);
    gdn_q_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / 128.0);
    gdn_k_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / @sqrt(128.0));

    const lm_wq = try w_arena.allocTensor(&.{ @intCast(V_SERVED), @intCast(K_SERVED) }, .int8);
    const lm_ws = try w_arena.allocTensor(&.{ @intCast(GROUPS_K), @intCast(V_SERVED) }, .float32);
    fillHint8Weights(lm_wq, lm_ws, &seed);

    const weights: model_weights.LoadedQwen4Weights = .{
        .allocator = alloc,
        .prefix = "model",
        .active_route = .hint8,
        .embed_tokens = .{ .bf16 = embed_w },
        .lm_head = .{ .hint8 = .{ .w_q = lm_wq, .w_s = lm_ws } },
        .final_mixer = hc_final,
        .layers = &layers,
        .gdn_q_scale_bf16 = gdn_q_scale,
        .gdn_k_scale_bf16 = gdn_k_scale,
    };
    try std.testing.expect(forward_dataflow.verifyReady(.hint8, cfg, &weights, 16) == .ready);

    const logits_f32 = try slot_arena.allocTensor(&.{ @intCast(MAX_M), @intCast(V_SERVED) }, .float32);
    var kvk = [_]qs.Tensor{try slot_arena.allocTensor(&.{ 1, 2, 32, 256 }, .bfloat16)};
    var kvv = [_]qs.Tensor{try slot_arena.allocTensor(&.{ 1, 2, 32, 256 }, .bfloat16)};
    var qsa_kp = [_]qs.Tensor{try slot_arena.allocTensor(&.{ 16, 128 }, .bfloat16)};
    var qsa_kt = [_]qs.Tensor{try slot_arena.allocTensor(&.{ 4, 128 }, .bfloat16)};
    @memset(kvk[0].hostSlice(u16).?, 0);
    @memset(kvv[0].hostSlice(u16).?, 0);
    @memset(qsa_kp[0].hostSlice(u16).?, 0);
    @memset(qsa_kt[0].hostSlice(u16).?, 0);
    var qsa_tl = [_]u32{0};
    var qsa_nb = [_]u32{0};
    var cand_k = [_]qs.Tensor{try slot_arena.allocTensor(&.{ 1, 2, @intCast(MAX_M), 256 }, .bfloat16)};
    var cand_v = [_]qs.Tensor{try slot_arena.allocTensor(&.{ 1, 2, @intCast(MAX_M), 256 }, .bfloat16)};
    var cand_kr = [_]qs.Tensor{try slot_arena.allocTensor(&.{ @intCast(MAX_M), 128 }, .bfloat16)};
    const am_pv = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 64 }, .float32);
    const am_pi = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 64 }, .int32);
    const am_out_f32 = try slot_arena.allocTensor(&.{@intCast(MAX_M)}, .int32);
    const am_out_bf16 = try slot_arena.allocTensor(&.{@intCast(MAX_M)}, .int32);
    const tk_pv = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 64 * 8 }, .float32);
    const tk_pi = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 64 * 8 }, .int32);
    const tk_ov_f32 = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 8 }, .float32);
    const tk_oi_f32 = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 8 }, .int32);
    const tk_ov_bf16 = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 8 }, .float32);
    const tk_oi_bf16 = try slot_arena.allocTensor(&.{ @intCast(MAX_M), 8 }, .int32);
    const nf_f32 = try slot_arena.allocTensor(&.{1}, .uint32);
    const nf_bf16 = try slot_arena.allocTensor(&.{1}, .uint32);

    var slot: forward_dataflow.SlotDataflowState = .{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .kv_k_caches = &kvk,
        .kv_v_caches = &kvv,
        .qsa_k_pools = &qsa_kp,
        .qsa_k_raw_tails = &qsa_kt,
        .qsa_k_tail_lens = &qsa_tl,
        .qsa_nb_cached = &qsa_nb,
        .logits_f32 = logits_f32,
        .verify_capture = .{
            .attn_cand_k = &cand_k,
            .attn_cand_v = &cand_v,
            .attn_cand_kraw = &cand_kr,
        },
    };

    const ref_f32_buf = try alloc.alloc(f32, MAX_M * V_SERVED);
    defer alloc.free(ref_f32_buf);

    for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8 }) |m| {
        const toks = [_]u32{ 3, 7, 11, 19, 23, 29, 31, 37 };
        const expect_direct_f32 = (m == 2 or m == 3);
        const regime: qwen4.routes.forward_plan.ExecRegime = if (m == 1) .decode_batch else .tree_verify;
        const tree_opt: ?spec_tree.SpecTree = if (m > 1) try spec_tree.SpecTree.fromLinearChain(toks[0], toks[1..m]) else null;
        const tree_ptr: ?*const spec_tree.SpecTree = if (tree_opt) |*tp| tp else null;

        // 1. Run `.f32_host` reference
        try sc_arena.reset();
        const prep_f32 = try forward_dataflow.prepareForwardStepTree(
            ctx.dev,
            &sc_arena,
            &weights,
            cfg,
            .hint8,
            regime,
            toks[0..m],
            null,
            tree_ptr,
            &slot,
            true,
            null,
            null,
        );
        nf_f32.hostSlice(u32).?[0] = 0;
        {
            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var tel: call_telemetry.CallTelemetry = .{};
            const meta = try forward_dataflow.encodeForwardStepIntoEncoder(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                &enc,
                null,
                null,
                false,
                &sc_arena,
                &prep_f32,
                &weights,
                cfg,
                .hint8,
                regime,
                toks[0..m],
                &slot,
                .f32_host,
                &tel,
            );
            try std.testing.expect(meta.logits_bf16 == null);
            try std.testing.expectEqual(expect_direct_f32, meta.prof_lm_direct_f32);
            enc.memoryBarrierBuffers();
            const lfm = try sliceRows(logits_f32, 0, m, V_SERVED, .float32);
            _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = lfm,
                .part_val = try sliceRows(am_pv, 0, m, 64, .float32),
                .part_idx = try sliceRows(am_pi, 0, m, 64, .int32),
                .out_ids = am_out_f32,
                .nonfinite_flag = nf_f32,
            });
            _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = lfm,
                .part_val = try sliceRows(tk_pv, 0, m, 64 * 8, .float32),
                .part_idx = try sliceRows(tk_pi, 0, m, 64 * 8, .int32),
                .out_val = try sliceRows(tk_ov_f32, 0, m, 8, .float32),
                .out_idx = try sliceRows(tk_oi_f32, 0, m, 8, .int32),
                .nonfinite_flag = nf_f32,
                .k_req = 8,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(u32, 0), nf_f32.hostSlice(u32).?[0]);
        @memcpy(ref_f32_buf[0 .. m * V_SERVED], logits_f32.hostSlice(f32).?[0 .. m * V_SERVED]);

        // 2. Run `.bf16_only` + BF16 Argmax/TopK (k=8)
        try sc_arena.reset();
        const prep_bf16 = try forward_dataflow.prepareForwardStepTree(
            ctx.dev,
            &sc_arena,
            &weights,
            cfg,
            .hint8,
            regime,
            toks[0..m],
            null,
            tree_ptr,
            &slot,
            true,
            null,
            null,
        );
        nf_bf16.hostSlice(u32).?[0] = 0;
        var out_bf16_t: qs.Tensor = undefined;
        {
            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var tel: call_telemetry.CallTelemetry = .{};
            const meta = try forward_dataflow.encodeForwardStepIntoEncoder(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                &enc,
                null,
                null,
                false,
                &sc_arena,
                &prep_bf16,
                &weights,
                cfg,
                .hint8,
                regime,
                toks[0..m],
                &slot,
                .bf16_only,
                &tel,
            );
            out_bf16_t = meta.logits_bf16 orelse return error.InvalidShape;
            try std.testing.expectEqual(expect_direct_f32, meta.prof_lm_direct_f32);
            enc.memoryBarrierBuffers();
            _ = try qwen4_model.dispatch.encodeArgmaxFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = out_bf16_t,
                .part_val = try sliceRows(am_pv, 0, m, 64, .float32),
                .part_idx = try sliceRows(am_pi, 0, m, 64, .int32),
                .out_ids = am_out_bf16,
                .nonfinite_flag = nf_bf16,
            });
            _ = try qwen4_model.dispatch.encodeTopKFiniteBf16(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = out_bf16_t,
                .part_val = try sliceRows(tk_pv, 0, m, 64 * 8, .float32),
                .part_idx = try sliceRows(tk_pi, 0, m, 64 * 8, .int32),
                .out_val = try sliceRows(tk_ov_bf16, 0, m, 8, .float32),
                .out_idx = try sliceRows(tk_oi_bf16, 0, m, 8, .int32),
                .nonfinite_flag = nf_bf16,
                .k_req = 8,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(u32, 0), nf_bf16.hostSlice(u32).?[0]);
        const got_bf16 = out_bf16_t.hostSlice(u16).?[0 .. m * V_SERVED];
        for (ref_f32_buf[0 .. m * V_SERVED], got_bf16) |rf, gb| {
            try std.testing.expectEqual(@as(u32, @bitCast(rf)), @as(u32, gb) << 16);
        }
        try std.testing.expectEqualSlices(i32, am_out_f32.hostSlice(i32).?[0..m], am_out_bf16.hostSlice(i32).?[0..m]);
        try std.testing.expectEqualSlices(i32, tk_oi_f32.hostSlice(i32).?[0 .. m * 8], tk_oi_bf16.hostSlice(i32).?[0 .. m * 8]);
        for (tk_ov_f32.hostSlice(f32).?[0 .. m * 8], tk_ov_bf16.hostSlice(f32).?[0 .. m * 8]) |fv, bv| {
            try std.testing.expectEqual(@as(u32, @bitCast(fv)), @as(u32, @bitCast(bv)));
        }
    }

    // 3. Non-circular real-shape oracle (V=248320, K=2048): compare direct BF16 LM-head (+ single bf16->f32 cast)
    //    against today's `encodeHint8LmHeadDirectF32Rounded` (F32 GEMV -> f32->bf16 -> bf16->f32) across every
    //    served BF16 width `M in {4..16}` (M=1 uses F32 fast1_m1_f32 oracle in turbonax#263), and at 17, 24 and 32
    //    rows, where a batch takes the head in two halves.
    {
        const x_direct = try slot_arena.allocTensor(&.{ @intCast(max_batch), @intCast(K_SERVED) }, .bfloat16);
        for (x_direct.hostSlice(u16).?) |*p| p.* = qs.f32ToBf16(randUniformF32(&seed, -1.0, 1.0));
        for (4..max_batch + 1) |m| {
            if (m > MAX_M and m != MAX_M + 1 and m != 24 and m != max_batch) continue;
            try sc_arena.reset();
            const xm = try sliceRows(x_direct, 0, m, K_SERVED, .bfloat16);
            const rot_buf = try sc_arena.allocTensor(&.{ @intCast(m), @intCast(K_SERVED) }, .bfloat16);
            const bf16_ref = try sc_arena.allocTensor(&.{ @intCast(m), @intCast(V_SERVED) }, .bfloat16);
            const bf16_new = try sc_arena.allocTensor(&.{ @intCast(m), @intCast(V_SERVED) }, .bfloat16);
            const f32_ref = try sc_arena.allocTensor(&.{ @intCast(m), @intCast(V_SERVED) }, .float32);
            const f32_new = try sc_arena.allocTensor(&.{ @intCast(m), @intCast(V_SERVED) }, .float32);
            {
                var cb = try ctx.beginCommandBuffer(false);
                errdefer cb.release();
                var enc = try cb.beginComputeConcurrent();
                var ac_ref: qwen4.linear_dispatch.ActCache = .{};
                try forward_dataflow.encodeHint8LmHeadDirectF32Rounded(
                    ctx.dev,
                    qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                    &enc,
                    xm,
                    weights.lm_head,
                    f32_ref,
                    bf16_ref,
                    &ac_ref,
                    .{ .rot_bf16 = rot_buf, .force_hint8_gemv_chunked = m > 8 },
                );
                enc.memoryBarrierBuffers();
                var ac_new: qwen4.linear_dispatch.ActCache = .{};
                try qwen4.linear_dispatch.encodeLinear(
                    ctx.dev,
                    qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                    &enc,
                    xm,
                    weights.lm_head,
                    bf16_new,
                    &ac_new,
                    .{ .rot_bf16 = rot_buf, .force_hint8_gemv_chunked = m > 8 },
                );
                enc.memoryBarrierBuffers();
                try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, bf16_new, f32_new);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqualSlices(u16, bf16_ref.hostSlice(u16).?, bf16_new.hostSlice(u16).?);
            for (f32_ref.hostSlice(f32).?, f32_new.hostSlice(f32).?) |rf, nf| {
                try std.testing.expectEqual(@as(u32, @bitCast(rf)), @as(u32, @bitCast(nf)));
            }
        }
        // Verify M=10 chunked F32 LM-head (8 + 2) succeeds cleanly without hitting unserved M=2 BF16.
        {
            try sc_arena.reset();
            const xm = try sliceRows(x_direct, 0, 10, K_SERVED, .bfloat16);
            const rot_buf = try sc_arena.allocTensor(&.{ 10, @intCast(K_SERVED) }, .bfloat16);
            const bf16_ref = try sc_arena.allocTensor(&.{ 10, @intCast(V_SERVED) }, .bfloat16);
            const f32_ref = try sliceRows(logits_f32, 0, 10, V_SERVED, .float32);
            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            var ac_ref: qwen4.linear_dispatch.ActCache = .{};
            try forward_dataflow.encodeHint8LmHeadDirectF32Rounded(
                ctx.dev,
                qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                &enc,
                xm,
                weights.lm_head,
                f32_ref,
                bf16_ref,
                &ac_ref,
                .{ .rot_bf16 = rot_buf },
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
    }

    try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
}
