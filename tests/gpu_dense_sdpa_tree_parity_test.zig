// SPDX-License-Identifier: Apache-2.0
//! Issue #84 GPU parity & repeatability tests for `DenseSdpaTreeD256Core`:
//!   1. 0-ULP bit-exact match vs sequential `M=1` `qs.ops.sdpa(..., .mlx)` across linear chains
//!      (`M=2, 3, 4, 8`) and branching trees (`M=3, 8`) at `kv_pos = 0, 17, 255, 2043`, with
//!      `rt_jit == 0` against `qwen4_served.metallib`.
//!   2. 20-repeat determinism check on the 8-node branching tree at `kv_pos = 2043`.
//!   3. Fail-closed refusal of all 4 malformed `anc_masks` cases through `encodeDenseSdpaTreeD256`.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");

const HQ: usize = 16;
const HKV: usize = 2;
const HD: usize = 256;
const MAX_KV_CAP: usize = 2064;
const MAX_SQ: usize = 8;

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

fn runCaseAndCompare(
    ctx: *qs.Context,
    arena: *qs.Arena,
    k_hist: qs.Tensor,
    v_hist: qs.Tensor,
    q_full: qs.Tensor,
    k_cand_full: qs.Tensor,
    v_cand_full: qs.Tensor,
    kv_pos: u32,
    masks: []const u32,
) !void {
    const sq_len: usize = masks.len;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));

    try arena.reset();
    const q_t = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(sq_len), @intCast(HD) }, .bfloat16);
    const kc_t = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(sq_len), @intCast(HD) }, .bfloat16);
    const vc_t = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(sq_len), @intCast(HD) }, .bfloat16);
    const anc_t = try arena.allocTensor(&.{@intCast(sq_len)}, .uint32);
    const out_tree = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(sq_len), @intCast(HD) }, .bfloat16);

    // Slice leading `sq_len` rows per head into contiguous `[1, H, sq_len, HD]` tensors.
    {
        const q_src = q_full.hostSlice(u16).?;
        const q_dst = q_t.hostSlice(u16).?;
        for (0..HQ) |h| {
            @memcpy(
                q_dst[h * sq_len * HD .. (h + 1) * sq_len * HD],
                q_src[h * MAX_SQ * HD .. h * MAX_SQ * HD + sq_len * HD],
            );
        }
        const kc_src = k_cand_full.hostSlice(u16).?;
        const kc_dst = kc_t.hostSlice(u16).?;
        const vc_src = v_cand_full.hostSlice(u16).?;
        const vc_dst = vc_t.hostSlice(u16).?;
        for (0..HKV) |h| {
            @memcpy(
                kc_dst[h * sq_len * HD .. (h + 1) * sq_len * HD],
                kc_src[h * MAX_SQ * HD .. h * MAX_SQ * HD + sq_len * HD],
            );
            @memcpy(
                vc_dst[h * sq_len * HD .. (h + 1) * sq_len * HD],
                vc_src[h * MAX_SQ * HD .. h * MAX_SQ * HD + sq_len * HD],
            );
        }
        @memcpy(anc_t.hostSlice(u32).?, masks);
    }

    // 1. Run `encodeDenseSdpaTreeD256` in one CommandBuffer.
    {
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeDenseSdpaTreeD256(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_t,
            .k_hist = k_hist,
            .v_hist = v_hist,
            .k_cand = kc_t,
            .v_cand = vc_t,
            .anc_masks = anc_t,
            .out = out_tree,
            .kv_pos = kv_pos,
            .scale = scale,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 2. Reference: for each node `sq`, materialize `history[0..kv_pos]` + root-to-`sq` ancestor
    //    candidates and run served `M=1` `qs.ops.sdpa(..., .mlx)`.
    const q1 = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    const out1 = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    const k_mat = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_pos + sq_len), @intCast(HD) }, .bfloat16);
    const v_mat = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_pos + sq_len), @intCast(HD) }, .bfloat16);

    const kh_s = k_hist.hostSlice(u16).?;
    const vh_s = v_hist.hostSlice(u16).?;
    const kc_s = kc_t.hostSlice(u16).?;
    const vc_s = vc_t.hostSlice(u16).?;
    const q_s = q_t.hostSlice(u16).?;
    const got_s = out_tree.hostSlice(u16).?;

    for (0..sq_len) |sq| {
        const eff_mask: u32 = if (masks[sq] != 0) masks[sq] else ((@as(u32, 1) << @as(u5, @intCast(sq + 1))) - 1);
        var path: [MAX_SQ]usize = undefined;
        var depth: usize = 0;
        for (0..sq_len) |j| {
            if (((eff_mask >> @intCast(j)) & 1) != 0) {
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
                @memcpy(
                    km_s[h * total_k * HD .. h * total_k * HD + @as(usize, kv_pos) * HD],
                    kh_s[h * MAX_KV_CAP * HD .. h * MAX_KV_CAP * HD + @as(usize, kv_pos) * HD],
                );
                @memcpy(
                    vm_s[h * total_k * HD .. h * total_k * HD + @as(usize, kv_pos) * HD],
                    vh_s[h * MAX_KV_CAP * HD .. h * MAX_KV_CAP * HD + @as(usize, kv_pos) * HD],
                );
            }
            for (0..depth) |step| {
                const cidx = path[step];
                const dst_off = (h * total_k + @as(usize, kv_pos) + step) * HD;
                const src_off = (h * sq_len + cidx) * HD;
                @memcpy(km_s[dst_off .. dst_off + HD], kc_s[src_off .. src_off + HD]);
                @memcpy(vm_s[dst_off .. dst_off + HD], vc_s[src_off .. src_off + HD]);
            }
        }
        const q1_s = q1.hostSlice(u16).?;
        for (0..HQ) |h| {
            const src_off = (h * sq_len + sq) * HD;
            @memcpy(q1_s[h * HD .. (h + 1) * HD], q_s[src_off .. src_off + HD]);
        }

        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qs_ops.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q1, km_v, vm_v, out1, scale, true, @intCast(total_k - 1), .mlx);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_s = out1.hostSlice(u16).?;
        var bit_diffs: usize = 0;
        for (0..HQ) |h| {
            for (0..HD) |d| {
                const got_u16 = got_s[(h * sq_len + sq) * HD + d];
                const ref_u16 = ref_s[h * HD + d];
                if (got_u16 != ref_u16) bit_diffs += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 0), bit_diffs);
    }
}

test "DenseSdpaTreeD256 #84: 0-ULP bit-exact vs M=1 qs_ops.ops.sdpa(.mlx) across linear & branching trees, 20-repeat determinism, and rt_jit==0" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    _ = try qwen4.served_capture.warmServedPipelines(alloc, &ctx, .hint8, qwen4.step_forms.ServedKeys.forAotCapture(), qwen4.step_kernels.SpeedBorders.default);
    const rt_before = ctx.dev.runtimeCompileCount();

    var data_arena = try ctx.createArena(32 * 1024 * 1024);
    defer data_arena.deinit();
    var work_arena = try ctx.createArena(32 * 1024 * 1024);
    defer work_arena.deinit();

    const k_hist = try data_arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(MAX_KV_CAP), @intCast(HD) }, .bfloat16);
    const v_hist = try data_arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(MAX_KV_CAP), @intCast(HD) }, .bfloat16);
    const q_full = try data_arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(MAX_SQ), @intCast(HD) }, .bfloat16);
    const k_cand_full = try data_arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(MAX_SQ), @intCast(HD) }, .bfloat16);
    const v_cand_full = try data_arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(MAX_SQ), @intCast(HD) }, .bfloat16);

    var seed: u64 = 0x84_D256;
    fillRandBf16(k_hist, &seed, -1.0, 1.0);
    fillRandBf16(v_hist, &seed, -1.0, 1.0);
    fillRandBf16(q_full, &seed, -1.0, 1.0);
    fillRandBf16(k_cand_full, &seed, -1.0, 1.0);
    fillRandBf16(v_cand_full, &seed, -1.0, 1.0);

    const zero2 = [_]u32{ 0, 0 };
    const zero3 = [_]u32{ 0, 0, 0 };
    const zero4 = [_]u32{ 0, 0, 0, 0 };
    const zero8 = [_]u32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    // Branching 3-node: 0 <- 1, 0 <- 2
    const tree3 = [_]u32{ 0b001, 0b011, 0b101 };
    // Branching 8-node 3-branch tree: parents {-1, 0, 0, 1, 1, 2, 3, 5}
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

    for ([_]u32{ 0, 17, 255, 2043 }) |kv_pos| {
        try runCaseAndCompare(&ctx, &work_arena, k_hist, v_hist, q_full, k_cand_full, v_cand_full, kv_pos, &zero2);
        try runCaseAndCompare(&ctx, &work_arena, k_hist, v_hist, q_full, k_cand_full, v_cand_full, kv_pos, &zero3);
        try runCaseAndCompare(&ctx, &work_arena, k_hist, v_hist, q_full, k_cand_full, v_cand_full, kv_pos, &zero4);
        try runCaseAndCompare(&ctx, &work_arena, k_hist, v_hist, q_full, k_cand_full, v_cand_full, kv_pos, &zero8);
        try runCaseAndCompare(&ctx, &work_arena, k_hist, v_hist, q_full, k_cand_full, v_cand_full, kv_pos, &tree3);
        try runCaseAndCompare(&ctx, &work_arena, k_hist, v_hist, q_full, k_cand_full, v_cand_full, kv_pos, &tree8);
    }

    // 20-repeat determinism check on 8-node branching tree at kv_pos=2043.
    try work_arena.reset();
    const anc8 = try work_arena.allocTensor(&.{8}, .uint32);
    const out_a = try work_arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(MAX_SQ), @intCast(HD) }, .bfloat16);
    const out_b = try work_arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(MAX_SQ), @intCast(HD) }, .bfloat16);
    @memcpy(anc8.hostSlice(u32).?, &tree8);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
    for (0..20) |rep| {
        const dst = if (rep == 0) out_a else out_b;
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try qwen4_model.dispatch.encodeDenseSdpaTreeD256(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_full,
            .k_hist = k_hist,
            .v_hist = v_hist,
            .k_cand = k_cand_full,
            .v_cand = v_cand_full,
            .anc_masks = anc8,
            .out = dst,
            .kv_pos = 2043,
            .scale = scale,
        });
        enc.end();
        _ = try cb.commitAndWait();
        if (rep > 0) {
            try std.testing.expectEqualSlices(u16, out_a.hostSlice(u16).?, out_b.hostSlice(u16).?);
        }
    }

    // 4-case malformed anc_masks refusal through `encodeDenseSdpaTreeD256`.
    const bad_cases = [_][8]u32{
        .{ 0b0001, 0b0011, 0b0001, 0b1011, 0, 0, 0, 0 }, // missing self-bit on sq=2
        .{ 0b0001, 0b0111, 0b0101, 0b1011, 0, 0, 0, 0 }, // bit 2 set on sq=1
        .{ 0b0001, 0b0011, 0b0101, 0b1011, 0, 0, 0, (1 << 8) | 0b10000001 }, // bit >= sq_len
        .{ 0b0001, 0b0011, 0b0101, 0b1011, 0, 0, 0, (1 << 16) | 0b10000001 }, // bit >= 16
    };
    for (bad_cases) |bad_m| {
        @memcpy(anc8.hostSlice(u32).?, &bad_m);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try std.testing.expectError(error.InvalidShape, qwen4_model.dispatch.encodeDenseSdpaTreeD256(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_full,
            .k_hist = k_hist,
            .v_hist = v_hist,
            .k_cand = k_cand_full,
            .v_cand = v_cand_full,
            .anc_masks = anc8,
            .out = out_b,
            .kv_pos = 17,
            .scale = scale,
        }));
        enc.end();
    }

    try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
}
