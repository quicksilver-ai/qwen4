// SPDX-License-Identifier: Apache-2.0
//! Row invariance and read-only verify state immutability of the HINT8 decode path (#84):
//! - A row computed alone (M = 1, plain decode) and the same row inside a verify step (M = 2..8)
//!   must have the same bits across GDN, dense HINT8 projections, and linear dense attention.
//! - Read-only branching-tree verify (`regime == .tree_verify`, `is_branching_tree == true`) must
//!   never mutate `slot_state.ple_conv_state` (or any other live slot state) and must report
//!   `meta.ple_conv_updated == false`.

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const qwen4 = @import("qwen4");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_quant = @import("turbonax_quant");

const flow = qwen4.routes.forward_dataflow;
const MAX_M = 8;

fn fillBf16(t: qs.Tensor, r: std.Random, center: f32, amp: f32) void {
    for (t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(center + (r.float(f32) - 0.5) * 2.0 * amp);
}

/// Rows of `width` elements at the start of `t`, starting at row `row`.
fn rowsView(t: qs.Tensor, row: usize, m: i32, width: usize) !qs.Tensor {
    const off = row * width * 2;
    var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset() + off, t.hostPtr().? + off, &.{ m, @intCast(width) }, .bfloat16);
    v.owner = t.owner;
    return v;
}

/// Counts of values that differ, for M = 2..8.
const Diff = struct {
    family: []const u8,
    bad: [MAX_M + 1]usize = @splat(0),
    total: [MAX_M + 1]usize = @splat(0),
    max_abs: f32 = 0,
    finite: bool = true,
    varied: bool = false,

    fn add(self: *Diff, m: usize, alone: []const u16, in_step: []const u16) void {
        self.total[m] += alone.len;
        for (alone, in_step) |a, b| {
            if (!std.math.isFinite(qs.bf16ToF32(a))) self.finite = false;
            if (a != alone[0]) self.varied = true;
            if (a == b) continue;
            self.bad[m] += 1;
            self.max_abs = @max(self.max_abs, @abs(qs.bf16ToF32(a) - qs.bf16ToF32(b)));
        }
    }

    fn finish(self: *const Diff) !void {
        var sum: usize = 0;
        for (2..MAX_M + 1) |m| {
            std.debug.print("[row invariance] {s} M={d}: {d} of {d} values differ\n", .{ self.family, m, self.bad[m], self.total[m] });
            sum += self.bad[m];
        }
        std.debug.print("[row invariance] {s}: largest difference {d}\n", .{ self.family, self.max_abs });
        // Equal bits prove nothing when the output is constant or not finite.
        try std.testing.expect(self.finite and self.varied);
        try std.testing.expectEqual(@as(usize, 0), sum);
    }
};

test "row invariance: GDN input matrix and step, one row of plain decode against a linear verify step" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x84_0001);
    const r = prng.random();

    const qkvz = try arena.allocTensor(&.{ MAX_M, 12288 }, .bfloat16);
    const x = try arena.allocTensor(&.{ MAX_M, 2048 }, .bfloat16);
    const w_ab = try arena.allocTensor(&.{ 2048, 64 }, .bfloat16);
    const conv0 = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
    const state0 = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{32}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{32}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
    const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
    fillBf16(qkvz, r, 0, 0.4);
    fillBf16(x, r, 0, 0.75);
    fillBf16(w_ab, r, 0, 0.04);
    fillBf16(conv0, r, 0, 0.3);
    fillBf16(state0, r, 0, 0.15);
    fillBf16(conv_w, r, 0, 0.2);
    fillBf16(a_log, r, -2.0, 1.0);
    fillBf16(dt_bias, r, 0, 0.25);
    fillBf16(norm_w, r, 1.0, 0.2);
    fillBf16(q_scale, r, 1.0 / 128.0, 0);
    fillBf16(k_scale, r, 1.0 / @sqrt(128.0), 0);
    // The gate inputs are sums over 2048 products. Large products that cancel make each sum depend on the order in which
    // the kernel adds, so two kernels with another order cannot agree by chance.
    {
        const xs = x.hostSlice(u16).?;
        const ws = w_ab.hostSlice(u16).?;
        for (0..1016) |k| {
            @memcpy(ws[(k + 1024) * 64 ..][0..64], ws[k * 64 ..][0..64]);
            for (0..MAX_M) |i| {
                const v = (r.float(f32) - 0.5) * 6000.0;
                xs[i * 2048 + k] = qs.f32ToBf16(v);
                xs[i * 2048 + k + 1024] = qs.f32ToBf16(-v);
            }
        }
    }

    const in_q = try arena.allocTensor(&.{ 12288, 2048 }, .int8);
    const in_s = try arena.allocTensor(&.{ 8, 12288 }, .float32);
    r.bytes(in_q.hostSlice(u8).?);
    for (in_s.hostSlice(f32).?) |*v| v.* = (0.5 + 0.5 * r.float(f32)) * 0.0025;
    const in_alone = try arena.allocTensor(&.{ MAX_M, 12288 }, .bfloat16);

    // Plain decode: 8 steps of one row, each on the state of the step before.
    var conv: [MAX_M + 1]qs.Tensor = undefined;
    var state: [MAX_M + 1]qs.Tensor = undefined;
    conv[0] = conv0;
    state[0] = state0;
    const y_alone = try arena.allocTensor(&.{ MAX_M, 4096 }, .bfloat16);
    for (0..MAX_M) |i| {
        conv[i + 1] = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        state[i + 1] = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        const a = try arena.allocTensor(&.{ 1, 1, 32 }, .bfloat16);
        const b = try arena.allocTensor(&.{ 1, 1, 32 }, .bfloat16);
        // A packed trunk takes the gate inputs from this kernel.
        const packed_a = try arena.allocTensor(&.{ 1, 1, 32 }, .bfloat16);
        const packed_b = try arena.allocTensor(&.{ 1, 1, 32 }, .bfloat16);
        const row = try rowsView(qkvz, i, 1, 12288);
        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        _ = try qwen4.fc_dispatch.encodeGdnInInlineRot(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &s.enc, .{
            .x = try rowsView(x, i, 1, 2048),
            .w_q = in_q,
            .w_s = in_s,
            .w_ab = w_ab,
            .qkvz_out = try rowsView(in_alone, i, 1, 12288),
            .a_out = a,
            .b_out = b,
        });
        _ = try turbonax_gdn.encodeRotAndAbParity(ctx.dev, &ctx.pipelines, &s.enc, .{
            .x = try rowsView(x, i, 1, 2048),
            .w_ab = w_ab,
            .x_rot = try arena.allocTensor(&.{ 1, 2048 }, .bfloat16),
            .a_out = packed_a,
            .b_out = packed_b,
        });
        s.enc.memoryBarrierBuffers();
        const y_tmp = try arena.allocTensor(&.{ 1, 1, 32, 128 }, .bfloat16);
        _ = try qwen4.fc_dispatch.encodeGdnDecodeStep(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &s.enc, .{
            .step = .{
                .qkv = row,
                .a_in = a,
                .b_in = b,
                .conv_state = conv[i],
                .state_in = state[i],
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .y_out = y_tmp,
                .conv_out = conv[i + 1],
                .state_out = state[i + 1],
                .a_off = 0,
                .b_off = 0,
            },
            .z_buf = row,
            .norm_w = norm_w,
            .out = try rowsView(y_alone, i, 1, 4096),
            .epilogue = .fwht256_rot,
            .z_off = 8192,
            .eps = 1e-6,
        });
        _ = try s.commitAndWait();
        try std.testing.expectEqualSlices(u16, packed_a.hostSlice(u16).?, a.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, packed_b.hostSlice(u16).?, b.hostSlice(u16).?);
    }

    var in_d: Diff = .{ .family = "GDN input matrix" };
    var out: Diff = .{ .family = "GDN output" };
    var row0: Diff = .{ .family = "GDN output, row 0 only (same state)" };
    var conv_d: Diff = .{ .family = "GDN conv state after the step" };
    var state_d: Diff = .{ .family = "GDN state after the step" };
    for (2..MAX_M + 1) |m| {
        const mi: i32 = @intCast(m);
        const y = try arena.allocTensor(&.{ mi, 4096 }, .bfloat16);
        const conv_out = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        const state_out = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        const rows = try rowsView(qkvz, 0, mi, 12288);
        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        const y_tmp = try arena.allocTensor(&.{ 1, mi, 32, 128 }, .bfloat16);
        const in_step = try arena.allocTensor(&.{ mi, 12288 }, .bfloat16);
        var act: qwen4.linear_dispatch.ActCache = .{};
        try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &s.enc, try rowsView(x, 0, mi, 2048), .{ .hint8 = .{ .w_q = in_q, .w_s = in_s } }, in_step, &act, .{
            .rot_bf16 = try arena.allocTensor(&.{ mi, 2048 }, .bfloat16),
        });
        _ = try turbonax_gdn.encodeStepSplit4VerifyLinear2Disp(ctx.dev, &ctx.pipelines, &s.enc, .{
            .step = .{
                .qkv = rows,
                .x_in = try rowsView(x, 0, mi, 2048),
                .w_ab = w_ab,
                .conv_state = conv0,
                .state_in = state0,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .y_out = y_tmp,
                .pk = try arena.allocTensor(&.{ mi, 16, 128 }, .float32),
                .pv = try arena.allocTensor(&.{ mi, 32, 128 }, .float32),
                .pg = try arena.allocTensor(&.{ mi, 32, 2 }, .float32),
                .conv_in = try arena.allocTensor(&.{ 3 + mi, 8192 }, .bfloat16),
                .conv_out = conv_out,
                .state_out = state_out,
            },
            .z_buf = rows,
            .norm_w = norm_w,
            .x_rot = y,
            .z_off = 8192,
            .eps = 1e-6,
        });
        _ = try s.commitAndWait();
        in_d.add(m, in_alone.hostSlice(u16).?[0 .. m * 12288], in_step.hostSlice(u16).?);
        out.add(m, y_alone.hostSlice(u16).?[0 .. m * 4096], y.hostSlice(u16).?);
        row0.add(m, y_alone.hostSlice(u16).?[0..4096], y.hostSlice(u16).?[0..4096]);
        conv_d.add(m, conv[m].hostSlice(u16).?, conv_out.hostSlice(u16).?);
        state_d.add(m, state[m].hostSlice(u16).?, state_out.hostSlice(u16).?);
    }
    const results = [_]*const Diff{ &in_d, &row0, &out, &conv_d, &state_d };
    var failed = false;
    for (results) |d| d.finish() catch {
        failed = true;
    };
    try std.testing.expect(!failed);
}

test "row invariance: dense HINT8 projection" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x84_0002);
    const r = prng.random();

    // [N, K]: GDN in_proj_qkvz, attention joined_qkvi, and the two output projections (one shape).
    const shapes = [_][2]i32{ .{ 12288, 2048 }, .{ 9856, 2048 }, .{ 2048, 4096 } };
    var rotated_inside: usize = 0;
    var failed = false;
    for (shapes) |sh| {
        const n: usize = @intCast(sh[0]);
        const k: usize = @intCast(sh[1]);
        const w_q = try arena.allocTensor(&sh, .int8);
        const w_s = try arena.allocTensor(&.{ @divExact(sh[1], 256), sh[0] }, .float32);
        r.bytes(w_q.hostSlice(u8).?);
        for (w_s.hostSlice(f32).?) |*v| v.* = (0.5 + 0.5 * r.float(f32)) * 0.0025;
        const x = try arena.allocTensor(&.{ MAX_M, sh[1] }, .bfloat16);
        fillBf16(x, r, 0, 0.75);
        const w: qwen4.model_weights.LinearTensor = .{ .hint8 = .{ .w_q = w_q, .w_s = w_s } };

        const run = struct {
            fn call(c: *qs.Context, a: *qs.Arena, x_in: qs.Tensor, wt: qwen4.model_weights.LinearTensor, out: qs.Tensor) !void {
                const rot = try a.allocTensor(&.{ x_in.shape[0], x_in.shape[1] }, .bfloat16);
                var act: qwen4.linear_dispatch.ActCache = .{};
                var s = try qwen4.routes.gpu_step.StepScope.begin(c, null);
                errdefer s.abort();
                try qwen4.linear_dispatch.encodeLinear(c.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&c.pipelines), &s.enc, x_in, wt, out, &act, .{ .rot_bf16 = rot });
                _ = try s.commitAndWait();
            }
        }.call;

        const alone = try arena.allocTensor(&.{ MAX_M, sh[0] }, .bfloat16);
        for (0..MAX_M) |i| try run(&ctx, &arena, try rowsView(x, i, 1, k), w, try rowsView(alone, i, 1, n));
        if (qwen4.routes.forward_dataflow.qkviRotatesInside(w, 1)) {
            const inside = try arena.allocTensor(&.{ MAX_M, sh[0] }, .bfloat16);
            var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
            errdefer s.abort();
            for (0..MAX_M) |i| {
                _ = try qwen4.fc_dispatch.encodeGemvInlineRot(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &s.enc, .{
                    .x_in = try rowsView(x, i, 1, k),
                    .w_q = w_q,
                    .w_s = w_s,
                    .y_out = try rowsView(inside, i, 1, n),
                });
            }
            _ = try s.commitAndWait();
            try std.testing.expectEqualSlices(u16, alone.hostSlice(u16).?, inside.hostSlice(u16).?);
            rotated_inside += 1;
        }
        var name_buf: [64]u8 = undefined;
        var d: Diff = .{ .family = try std.fmt.bufPrint(&name_buf, "HINT8 projection {d}x{d}", .{ n, k }) };
        for (2..MAX_M + 1) |m| {
            const mi: i32 = @intCast(m);
            const y = try arena.allocTensor(&.{ mi, sh[0] }, .bfloat16);
            try run(&ctx, &arena, try rowsView(x, 0, mi, k), w, y);
            d.add(m, alone.hostSlice(u16).?[0 .. m * n], y.hostSlice(u16).?);
        }
        d.finish() catch {
            failed = true;
        };
    }
    try std.testing.expect(!failed);
    try std.testing.expectEqual(1, rotated_inside);
}

test "row invariance: dense attention, one row with .mlx against a linear verify step with .fast_lossless" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x84_0003);
    const r = prng.random();

    const HQ = 16;
    const HD = 256;
    const POS = 100;
    const scale: f32 = 1.0 / 16.0;
    // Rows are the third axis, so each length of keys is its own contiguous tensor.
    const q = try arena.allocTensor(&.{ 1, HQ, MAX_M, HD }, .bfloat16);
    const k = try arena.allocTensor(&.{ 1, 2, POS + MAX_M, HD }, .bfloat16);
    const v = try arena.allocTensor(&.{ 1, 2, POS + MAX_M, HD }, .bfloat16);
    fillBf16(q, r, 0, 1.0);
    fillBf16(k, r, 0, 1.0);
    fillBf16(v, r, 0, 1.0);

    // Copies `len` rows of every head from `first`.
    const slice = struct {
        fn call(a: *qs.Arena, t: qs.Tensor, first: usize, len: usize) !qs.Tensor {
            const heads: usize = @intCast(t.shape[1]);
            const rows: usize = @intCast(t.shape[2]);
            const c = try a.allocTensor(&.{ 1, t.shape[1], @intCast(len), HD }, .bfloat16);
            for (0..heads) |h| @memcpy(
                c.hostSlice(u16).?[h * len * HD ..][0 .. len * HD],
                t.hostSlice(u16).?[(h * rows + first) * HD ..][0 .. len * HD],
            );
            return c;
        }
    }.call;

    var alone: [MAX_M]qs.Tensor = undefined;
    for (0..MAX_M) |i| {
        alone[i] = try arena.allocTensor(&.{ 1, HQ, 1, HD }, .bfloat16);
        const q1 = try slice(&arena, q, i, 1);
        const k1 = try slice(&arena, k, 0, POS + i + 1);
        const v1 = try slice(&arena, v, 0, POS + i + 1);
        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        try qs_ops.ops.sdpa(ctx.dev, &ctx.pipelines, &s.enc, q1, k1, v1, alone[i], scale, true, @intCast(POS + i), .mlx);
        _ = try s.commitAndWait();
    }
    var served: Diff = .{ .family = "dense attention, served orders" };
    var same_order: Diff = .{ .family = "dense attention, .mlx for both" };
    for (2..MAX_M + 1) |m| {
        const qm = try slice(&arena, q, 0, m);
        const km = try slice(&arena, k, 0, POS + m);
        const vm = try slice(&arena, v, 0, POS + m);
        inline for (.{ .fast_lossless, .mlx }, .{ &served, &same_order }) |order, d| {
            const y = try arena.allocTensor(&.{ 1, HQ, @intCast(m), HD }, .bfloat16);
            var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
            errdefer s.abort();
            try qs_ops.ops.sdpa(ctx.dev, &ctx.pipelines, &s.enc, qm, km, vm, y, scale, true, POS, order);
            _ = try s.commitAndWait();
            for (0..m) |i| for (0..HQ) |h| {
                d.add(m, alone[i].hostSlice(u16).?[h * HD ..][0..HD], y.hostSlice(u16).?[(h * m + i) * HD ..][0..HD]);
            };
        }
    }
    try same_order.finish();
    try served.finish();
}

// ── Read-only branching-tree verify PLE & slot state immutability (#84) ──────

fn fillBf16NonZero(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| {
        const u = r.float(f32) * 2.0 - 1.0;
        const mag: f32 = if (@abs(u) < 0.05) (if (u < 0.0) @as(f32, -0.125) else @as(f32, 0.125)) else u;
        v.* = qs.f32ToBf16(mag * scale);
    }
}

fn fillI8Fast(dst: []i8, seed: u64) void {
    var state: u64 = seed ^ 0x9E3779B97F4A7C15;
    const bytes = std.mem.sliceAsBytes(dst);
    var i: usize = 0;
    while (i + 8 <= bytes.len) : (i += 8) {
        state +%= 0x9E3779B97F4A7C15;
        var z = state;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        z = z ^ (z >> 31);
        inline for (0..8) |b| {
            const raw: u8 = @truncate(z >> (b * 8));
            dst[i + b] = @as(i8, @intCast(@as(i32, raw & 0x3F) - 32));
        }
    }
    while (i < dst.len) : (i += 1) {
        state +%= 0x9E3779B97F4A7C15;
        dst[i] = @as(i8, @intCast(@as(i32, @intCast(state & 0x3F)) - 32));
    }
}

fn allocH8(a: *qs.Arena, n: i32, k: i32, seed: u64, sc: f32) !qwen4.model_weights.LinearTensor {
    const wq = try a.allocTensor(&.{ n, k }, .int8);
    const ws = try a.allocTensor(&.{ @divExact(k, 256), n }, .float32);
    fillI8Fast(wq.hostSlice(i8).?, seed);
    @memset(ws.hostSlice(f32).?, sc);
    return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
}

fn allocBf(a: *qs.Arena, n: i32, k: i32, seed: u64, sc: f32) !qwen4.model_weights.LinearTensor {
    const w = try a.allocTensor(&.{ n, k }, .bfloat16);
    fillBf16NonZero(w.hostSlice(u16).?, seed, sc);
    return .{ .bf16 = w };
}

fn makeHc(a: *qs.Arena, with_inj: bool, seed: u64) !qwen4.model_weights.HcTensorBlock {
    const norm = try a.allocTensor(&.{ 4, 2048 }, .bfloat16);
    @memset(norm.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const down = try allocH8(a, 256, 8192, seed + 1, 0.002);
    const up = try allocH8(a, 8192, 256, seed + 2, 0.002);
    const jhs_q = try a.allocTensor(&.{ 2048, 4, 256 }, .int8);
    const jhs_s = try a.allocTensor(&.{ 2048, 4 }, .float32);
    const src_q = up.hint8.w_q.hostSlice(i8).?;
    const dst_q = jhs_q.hostSlice(i8).?;
    const src_s = up.hint8.w_s.hostSlice(f32).?;
    const dst_s = jhs_s.hostSlice(f32).?;
    for (0..4) |s_i| {
        for (0..2048) |j_i| {
            const sr = s_i * 2048 + j_i;
            const dr = j_i * 4 + s_i;
            @memcpy(dst_q[dr * 256 .. (dr + 1) * 256], src_q[sr * 256 .. (sr + 1) * 256]);
            dst_s[dr] = src_s[sr];
        }
    }
    var inj: ?qwen4.model_weights.LinearTensor = null;
    var inj_t: ?qwen4.quickweights.WeightKN = null;
    if (with_inj) {
        const ij = try allocBf(a, 4, 8192, seed + 3, 0.04);
        const it = try a.allocTensor(&.{ 8192, 4 }, .bfloat16);
        const is = ij.bf16.hostSlice(u16).?;
        const id = it.hostSlice(u16).?;
        for (0..4) |r| {
            for (0..8192) |c| id[c * 4 + r] = is[r * 8192 + c];
        }
        inj = ij;
        inj_t = .{ .raw = it };
    }
    return .{
        .hc_norm = norm,
        .down = down,
        .up = up,
        .inject = inj,
        .up_jhs_q = jhs_q,
        .up_jhs_s = jhs_s,
        .inject_t = inj_t,
    };
}

fn tensorBytes(t: qs.Tensor) []const u8 {
    return std.mem.sliceAsBytes(t.hostSlice(u8).?[0..t.nbytes()]);
}

fn countByteDiffs(a: []const u8, b: []const u8) usize {
    std.debug.assert(a.len == b.len);
    var diffs: usize = 0;
    for (a, b) |x, y| {
        if (x != y) diffs += 1;
    }
    return diffs;
}

test "row invariance: read-only branching-tree verify keeps slot_state.ple_conv_state and all slot states bit-immutable" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);

    const vocab: usize = 512;
    const ctx_win: u32 = 256;
    const cfg: qwen4.config.Config = .{
        .vocab_size = @intCast(vocab),
        .hidden_size = 2048,
        .num_hidden_layers = 4, // L0=GDN, L1=GDN, L2=GDN+PLE, L3=Full-Attn+QSA
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .max_position_embeddings = ctx_win,
        .full_attention_interval = 4,
        .rms_norm_eps = 1e-6,
        .hc_count = 4,
        .hc_lowrank = 256,
        .has_ple = true,
        .ple_layer_idx = 2,
        .ple_conv_kernel = 4,
        .ple = .{
            .ngram_size = 3,
            .heads_per_ngram = 4,
            .ngram_vocab_size_base = 1024,
            .divisible_by = 512,
            .split_parts = 1,
            .seed = 10007,
        },
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .gdn_state_f32 = qwen4.config.gdnStateF32ForTrunk(.hint8),
        .qsa = .{
            .n_heads = 4,
            .head_dim = 128,
            .budget = 2048,
            .compress_ratio = 4,
        },
        .hint8 = .{
            .is_hint4l_experts = true,
            .block_size = 256,
            .hadamard = 256,
        },
    };

    var w_arena = try ctx.createArena(768 * 1024 * 1024);
    defer w_arena.deinit();

    const embed_t = try w_arena.allocTensor(&.{ @intCast(vocab), 2048 }, .bfloat16);
    fillBf16NonZero(embed_t.hostSlice(u16).?, 0x8401, 0.25);
    const lm_head = try allocH8(&w_arena, @intCast(vocab), 2048, 0x8402, 0.0012);
    const hc_attn = try makeHc(&w_arena, true, 0x8410);
    const hc_mlp = try makeHc(&w_arena, true, 0x8420);
    const final_mixer = try makeHc(&w_arena, false, 0x8430);

    // GDN block (shared across L0, L1, L2) with joined QKVZ and AB_T
    const gdn_qkvz = try allocH8(&w_arena, 12288, 2048, 0x8441, 0.0025);
    const gdn_qkv = try allocH8(&w_arena, 8192, 2048, 0x8441, 0.0025);
    const gdn_z = try allocH8(&w_arena, 4096, 2048, 0x8442, 0.0025);
    @memcpy(gdn_qkvz.hint8.w_q.hostSlice(i8).?[0 .. 8192 * 2048], gdn_qkv.hint8.w_q.hostSlice(i8).?);
    @memcpy(gdn_qkvz.hint8.w_q.hostSlice(i8).?[8192 * 2048 ..], gdn_z.hint8.w_q.hostSlice(i8).?);
    const gdn_ab = try allocBf(&w_arena, 64, 2048, 0x8443, 0.04);
    const gdn_a = try allocBf(&w_arena, 32, 2048, 0x8443, 0.04);
    const gdn_b = try allocBf(&w_arena, 32, 2048, 0x8444, 0.04);
    @memcpy(gdn_ab.bf16.hostSlice(u16).?[0 .. 32 * 2048], gdn_a.bf16.hostSlice(u16).?);
    @memcpy(gdn_ab.bf16.hostSlice(u16).?[32 * 2048 ..], gdn_b.bf16.hostSlice(u16).?);
    const gdn_ab_t = try w_arena.allocTensor(&.{ 2048, 64 }, .bfloat16);
    {
        const s = gdn_ab.bf16.hostSlice(u16).?;
        const d = gdn_ab_t.hostSlice(u16).?;
        for (0..64) |r| {
            for (0..2048) |c| d[c * 64 + r] = s[r * 2048 + c];
        }
    }
    const gdn_conv = try w_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    fillBf16NonZero(gdn_conv.hostSlice(u16).?, 0x8445, 0.15);
    const gdn_alog_f32 = try w_arena.allocTensor(&.{32}, .float32);
    const gdn_alog_bf16 = try w_arena.allocTensor(&.{32}, .bfloat16);
    @memset(gdn_alog_f32.hostSlice(f32).?, -0.25);
    @memset(gdn_alog_bf16.hostSlice(u16).?, qs.f32ToBf16(-0.25));
    const gdn_dt = try w_arena.allocTensor(&.{32}, .bfloat16);
    @memset(gdn_dt.hostSlice(u16).?, qs.f32ToBf16(0.1));
    const gdn_nw = try w_arena.allocTensor(&.{128}, .bfloat16);
    @memset(gdn_nw.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const gdn_block: qwen4.model_weights.GdnTensorBlock = .{
        .in_proj_qkv = gdn_qkv,
        .in_proj_z = gdn_z,
        .in_proj_a = gdn_a,
        .in_proj_b = gdn_b,
        .in_proj_qkvz = gdn_qkvz,
        .in_proj_ab = gdn_ab,
        .in_proj_ab_t = .{ .raw = gdn_ab_t },
        .out_proj = try allocH8(&w_arena, 2048, 4096, 0x8446, 0.0025),
        .conv1d_w = gdn_conv,
        .a_log = gdn_alog_f32,
        .a_log_bf16 = gdn_alog_bf16,
        .dt_bias = gdn_dt,
        .norm_w = gdn_nw,
    };

    // Full-Attn block (L3) with joined QKVI
    const jqkvi = try allocH8(&w_arena, 9856, 2048, 0x8451, 0.0025);
    const q_p = try allocH8(&w_arena, 8192, 2048, 0x8452, 0.0025);
    const k_p = try allocH8(&w_arena, 512, 2048, 0x8453, 0.0025);
    const v_p = try allocH8(&w_arena, 512, 2048, 0x8454, 0.0025);
    const idx_p = try allocH8(&w_arena, 640, 2048, 0x8455, 0.0025);
    {
        const dst = jqkvi.hint8.w_q.hostSlice(i8).?;
        @memcpy(dst[0 .. 8192 * 2048], q_p.hint8.w_q.hostSlice(i8).?);
        @memcpy(dst[8192 * 2048 .. 8704 * 2048], k_p.hint8.w_q.hostSlice(i8).?);
        @memcpy(dst[8704 * 2048 .. 9216 * 2048], v_p.hint8.w_q.hostSlice(i8).?);
        @memcpy(dst[9216 * 2048 .. 9856 * 2048], idx_p.hint8.w_q.hostSlice(i8).?);
    }
    const qn = try w_arena.allocTensor(&.{256}, .bfloat16);
    const kn = try w_arena.allocTensor(&.{256}, .bfloat16);
    const iqn = try w_arena.allocTensor(&.{128}, .bfloat16);
    const ikn = try w_arena.allocTensor(&.{128}, .bfloat16);
    @memset(qn.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(kn.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(iqn.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(ikn.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const full_block: qwen4.model_weights.FullAttnTensorBlock = .{
        .q_proj = q_p,
        .k_proj = k_p,
        .v_proj = v_p,
        .o_proj = try allocH8(&w_arena, 2048, 4096, 0x8456, 0.0025),
        .q_norm = qn,
        .k_norm = kn,
        .idx_qk = idx_p,
        .idx_q_norm = iqn,
        .idx_k_norm = ikn,
        .joined_qkvi = jqkvi,
    };

    // Shared HINT4L MoE block
    const gu_w = try w_arena.allocTensor(&.{ 256, 1024, 1024 }, .uint8);
    const gu_m = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .uint64);
    const gu_s = try w_arena.allocTensor(&.{ 256, 8, 1024 }, .float32);
    const gu_s_enb = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .float32);
    const dn_w = try w_arena.allocTensor(&.{ 256, 2048, 256 }, .uint8);
    const dn_m = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .uint64);
    const dn_s = try w_arena.allocTensor(&.{ 256, 2, 2048 }, .float32);
    const dn_s_enb = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .float32);
    {
        var rng = std.Random.DefaultPrng.init(0x8461);
        const rr = rng.random();
        rr.bytes(gu_w.hostSlice(u8).?);
        for (gu_m.hostSlice(u64).?) |*v| v.* = rr.int(u64);
        rr.bytes(dn_w.hostSlice(u8).?);
        for (dn_m.hostSlice(u64).?) |*v| v.* = rr.int(u64);
    }
    @memset(gu_s.hostSlice(f32).?, 0.0015);
    @memset(gu_s_enb.hostSlice(f32).?, 0.0015);
    @memset(dn_s.hostSlice(f32).?, 0.0015);
    @memset(dn_s_enb.hostSlice(f32).?, 0.0015);

    const r_ke = try allocBf(&w_arena, 2048, 256, 0x8465, 0.04);
    @memset(r_ke.bf16.hostSlice(u16).?, 0);
    const r_ek = try w_arena.allocTensor(&.{ 256, 2048 }, .bfloat16);
    @memset(r_ek.hostSlice(u16).?, 0);
    const r_q = try w_arena.allocTensor(&.{ 256, 2048 }, .int8);
    const r_s = try w_arena.allocTensor(&.{ 8, 256 }, .float32);
    const seg_bf = try allocBf(&w_arena, 1, 2048, 0x8466, 0.04);
    const sg_rot = try w_arena.allocTensor(&.{2048}, .float32);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = r_ek, .q = r_q, .s = r_s, .variant = .r1 });
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{
            .x = seg_bf.bf16,
            .x_rot = try qs.Tensor.initContiguous(sg_rot.mtlBuf(), sg_rot.byteOffset(), sg_rot.hostPtr(), &.{ 1, 2048 }, .float32),
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const sh_g = try allocH8(&w_arena, 512, 2048, 0x8467, 0.0025);
    const sh_u = try allocH8(&w_arena, 512, 2048, 0x8468, 0.0025);
    const sh_gu = try allocH8(&w_arena, 1024, 2048, 0x8467, 0.0025);
    @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[0 .. 512 * 2048], sh_g.hint8.w_q.hostSlice(i8).?);
    @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[512 * 2048 ..], sh_u.hint8.w_q.hostSlice(i8).?);
    const moe_block: qwen4.model_weights.MoeTensorBlock = .{
        .router = r_ke,
        .router_ek = r_ek,
        .router_q = r_q,
        .router_s = r_s,
        .sg_rot_f32 = sg_rot,
        .experts = .{ .hint4l = .{
            .gu_w = gu_w,
            .gu_m = gu_m,
            .gu_s = gu_s,
            .gu_s_enb = gu_s_enb,
            .gu_w_i8 = null,
            .dn_w = dn_w,
            .dn_m = dn_m,
            .dn_s = dn_s,
            .dn_s_enb = dn_s_enb,
            .dn_w_i8 = null,
        } },
        .shared_gate = sh_g,
        .shared_up = sh_u,
        .shared_gate_up = sh_gu,
        .shared_down = try allocH8(&w_arena, 2048, 512, 0x8469, 0.0025),
        .shared_expert_gate = seg_bf,
    };

    // PLE block on Layer 2 (`has_ple = true`, K=4, D=3, emb_dim=1024)
    const ple_nh = try qwen4.ple_hash.NgramHash.init(
        cfg.vocab_size,
        cfg.ple.ngram_size,
        cfg.ple.heads_per_ngram,
        cfg.ple.ngram_vocab_size_base,
        cfg.ple.divisible_by,
        cfg.ple.seed,
        0,
        cfg.ngram_eos,
    );
    const ple_emb_dim: i32 = @intCast(ple_nh.n_heads * 128);
    const ple_kp = try allocH8(&w_arena, 8192, ple_emb_dim, 0x8471, 0.0025);
    const ple_vp = try allocH8(&w_arena, 2048, ple_emb_dim, 0x8472, 0.0025);
    const ple_jkv = try allocH8(&w_arena, 10240, ple_emb_dim, 0x8471, 0.0025);
    @memcpy(ple_jkv.hint8.w_q.hostSlice(i8).?[0 .. 8192 * @as(usize, @intCast(ple_emb_dim))], ple_kp.hint8.w_q.hostSlice(i8).?);
    @memcpy(ple_jkv.hint8.w_q.hostSlice(i8).?[8192 * @as(usize, @intCast(ple_emb_dim)) ..], ple_vp.hint8.w_q.hostSlice(i8).?);
    const ple_nk = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_nq = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_nc = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_cw = try w_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    @memset(ple_nk.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(ple_nq.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(ple_nc.hostSlice(u16).?, qs.f32ToBf16(1.0));
    fillBf16NonZero(ple_cw.hostSlice(u16).?, 0x8473, 0.12);
    const ple_block: qwen4.model_weights.PleLayerTensors = .{
        .key_proj = ple_kp,
        .value_proj = ple_vp,
        .joined_kv = ple_jkv,
        .norm_key = ple_nk,
        .norm_query = ple_nq,
        .norm_conv = ple_nc,
        .conv_w = ple_cw,
    };

    const ple_pages: i32 = @intCast((@as(usize, @intCast(ple_nh.total_rows)) * 256 + 4095) / 4096);
    const ple_tbl = try w_arena.allocTensor(&.{ ple_pages, 512 }, .uint64);
    fillBf16NonZero(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(ple_tbl.hostSlice(u64).?)), 0x8474, 0.08);

    const layers = try alloc.alloc(qwen4.model_weights.LayerTensors, 4);
    layers[0] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = null };
    layers[1] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = null };
    layers[2] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = ple_block };
    layers[3] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .full = full_block }, .moe = moe_block, .ple = null };

    const gdn_qs = try w_arena.allocTensor(&.{1}, .bfloat16);
    const gdn_ks = try w_arena.allocTensor(&.{1}, .bfloat16);
    @memset(gdn_qs.hostSlice(u16).?, qs.f32ToBf16(1.0 / 128.0));
    @memset(gdn_ks.hostSlice(u16).?, qs.f32ToBf16(1.0 / @sqrt(128.0)));

    var weights: qwen4.model_weights.LoadedQwen4Weights = .{
        .allocator = alloc,
        .prefix = "model",
        .active_route = .hint8,
        .embed_tokens = .{ .bf16 = embed_t },
        .lm_head = lm_head,
        .final_mixer = final_mixer,
        .layers = layers,
        .gdn_q_scale_bf16 = gdn_qs,
        .gdn_k_scale_bf16 = gdn_ks,
        .ple_table = ple_tbl,
        .ple_format = .bf16,
        .ple_row_bytes = 256,
    };
    defer weights.deinit();

    const fast_caps = flow.FastWeightCaps.fromWeights(&weights, true);
    const scratch_bytes = flow.computeExecutorScratchBytesWithCaps(
        cfg,
        .hint8,
        ctx_win,
        8,
        8,
        32,
        16,
        128,
        512,
        @intCast(ple_emb_dim),
        4,
        true,
        ple_nh.n_heads,
        fast_caps,
    );
    var state_arena = try ctx.createArena(128 * 1024 * 1024);
    defer state_arena.deinit();
    var sc_arena = try ctx.createArena(@intCast(scratch_bytes));
    defer sc_arena.deinit();

    // Seed EVERY live slot state buffer with deterministic non-zero sentinel bits.
    var gdn_st: [3]qwen4.quickweights.GdnStateDvDk = undefined;
    var gdn_st_alt: [3]qwen4.quickweights.GdnStateDvDk = undefined;
    var gdn_cv: [3]qs.Tensor = undefined;
    var gdn_cv_alt: [3]qs.Tensor = undefined;
    var gdn_pk: [3]qs.Tensor = undefined;
    var gdn_pv: [3]qs.Tensor = undefined;
    var gdn_pg: [3]qs.Tensor = undefined;
    var gdn_ci: [3]qs.Tensor = undefined;
    for (0..3) |gi| {
        gdn_st[gi] = .{ .raw = try state_arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
        gdn_st_alt[gi] = .{ .raw = try state_arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
        gdn_cv[gi] = try state_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        gdn_cv_alt[gi] = try state_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
        gdn_pk[gi] = try state_arena.allocTensor(&.{ 8, 16, 128 }, .float32);
        gdn_pv[gi] = try state_arena.allocTensor(&.{ 8, 32, 128 }, .float32);
        gdn_pg[gi] = try state_arena.allocTensor(&.{ 8, 32, 2 }, .float32);
        gdn_ci[gi] = try state_arena.allocTensor(&.{ 11, 8192 }, .bfloat16);
        fillBf16NonZero(gdn_st[gi].raw.hostSlice(u16).?, 0x9100 + gi, 0.5);
        fillBf16NonZero(gdn_st_alt[gi].raw.hostSlice(u16).?, 0x9200 + gi, 0.5);
        fillBf16NonZero(gdn_cv[gi].hostSlice(u16).?, 0x9300 + gi, 0.5);
        fillBf16NonZero(gdn_cv_alt[gi].hostSlice(u16).?, 0x9400 + gi, 0.5);
    }
    var kvk = [_]qs.Tensor{try state_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
    var kvv = [_]qs.Tensor{try state_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
    var qkp = [_]qs.Tensor{try state_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .bfloat16)};
    var qkt = [_]qs.Tensor{try state_arena.allocTensor(&.{ 4, 128 }, .bfloat16)};
    var qtl = [_]u32{0};
    var qnb = [_]u32{1};
    var ck = [_]qs.Tensor{try state_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
    var cv = [_]qs.Tensor{try state_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
    var ckr = [_]qs.Tensor{try state_arena.allocTensor(&.{ 8, 128 }, .bfloat16)};
    fillBf16NonZero(kvk[0].hostSlice(u16).?, 0x9501, 0.5);
    fillBf16NonZero(kvv[0].hostSlice(u16).?, 0x9502, 0.5);
    fillBf16NonZero(qkp[0].hostSlice(u16).?, 0x9503, 0.5);
    fillBf16NonZero(qkt[0].hostSlice(u16).?, 0x9504, 0.5);

    const ple_cs = try state_arena.allocTensor(&.{ 1, 9, 8192 }, .bfloat16);
    const ple_cat = try state_arena.allocTensor(&.{ 1, 17, 8192 }, .bfloat16);
    const logits = try state_arena.allocTensor(&.{ 8, @intCast(vocab) }, .float32);
    const vh_stream = try state_arena.allocTensor(&.{ 8, 8192 }, .bfloat16);
    fillBf16NonZero(ple_cs.hostSlice(u16).?, 0x9601, 0.75);

    const init_prev_toks = [_]u32{ 7, 13, 19, 23, 29, 31, 37, 41 };
    var slot: flow.SlotDataflowState = .{
        .gdn_states = &gdn_st,
        .gdn_conv_states = &gdn_cv,
        .gdn_states_alt = &gdn_st_alt,
        .gdn_conv_states_alt = &gdn_cv_alt,
        .gdn_buf_idx = @splat(0),
        .kv_k_caches = &kvk,
        .kv_v_caches = &kvv,
        .qsa_k_pools = &qkp,
        .qsa_k_raw_tails = &qkt,
        .qsa_k_tail_lens = &qtl,
        .qsa_nb_cached = &qnb,
        .ple_conv_state = ple_cs,
        .ple_conv_valid = true,
        .ple_prev_toks = init_prev_toks,
        .ple_prev_valid = true,
        .kv_pos = 4,
        .logits_f32 = logits,
        .verify_capture = .{
            .gdn_pk = &gdn_pk,
            .gdn_pv = &gdn_pv,
            .gdn_pg = &gdn_pg,
            .gdn_conv_in = &gdn_ci,
            .attn_cand_k = &ck,
            .attn_cand_v = &cv,
            .attn_cand_kraw = &ckr,
            .ple_conv_cat = ple_cat,
            .verify_h_stream = vh_stream,
            .has_verify_h_stream = true,
        },
    };

    // Snapshot EVERY live slot state buffer byte-for-byte before the read-only verify step.
    const snap_ple = try alloc.dupe(u8, tensorBytes(ple_cs));
    defer alloc.free(snap_ple);
    var snap_gdn_st: [3][]u8 = undefined;
    var snap_gdn_st_alt: [3][]u8 = undefined;
    var snap_gdn_cv: [3][]u8 = undefined;
    var snap_gdn_cv_alt: [3][]u8 = undefined;
    for (0..3) |gi| {
        snap_gdn_st[gi] = try alloc.dupe(u8, tensorBytes(gdn_st[gi].raw));
        snap_gdn_st_alt[gi] = try alloc.dupe(u8, tensorBytes(gdn_st_alt[gi].raw));
        snap_gdn_cv[gi] = try alloc.dupe(u8, tensorBytes(gdn_cv[gi]));
        snap_gdn_cv_alt[gi] = try alloc.dupe(u8, tensorBytes(gdn_cv_alt[gi]));
    }
    defer for (0..3) |gi| {
        alloc.free(snap_gdn_st[gi]);
        alloc.free(snap_gdn_st_alt[gi]);
        alloc.free(snap_gdn_cv[gi]);
        alloc.free(snap_gdn_cv_alt[gi]);
    };
    const snap_kvk = try alloc.dupe(u8, tensorBytes(kvk[0]));
    defer alloc.free(snap_kvk);
    const snap_kvv = try alloc.dupe(u8, tensorBytes(kvv[0]));
    defer alloc.free(snap_kvv);
    const snap_qkp = try alloc.dupe(u8, tensorBytes(qkp[0]));
    defer alloc.free(snap_qkp);
    const snap_qkt = try alloc.dupe(u8, tensorBytes(qkt[0]));
    defer alloc.free(snap_qkt);

    // 4-node branching tree (`!tree.isLinearChain()`)
    const tree_tokens = [_]u32{ 101, 201, 202, 301 };
    const tree_parents = [_]i16{ -1, 0, 0, 1 };
    const tree = try qwen4.spec_tree.SpecTree.fromNodes(&tree_tokens, &tree_parents);
    try std.testing.expect(!tree.isLinearChain());
    try std.testing.expectEqual(@as(u32, 4), tree.len);

    // Poison scratch arena with a distinct sentinel byte pattern (0xA5) before reset so any
    // copy from uninitialized scratch `ple_conv_next` into `slot.ple_conv_state` is unmistakable.
    {
        try sc_arena.reset();
        const poison = try sc_arena.allocTensor(&.{@intCast(@min(scratch_bytes / 2, 16 * 1024 * 1024))}, .uint8);
        @memset(poison.hostSlice(u8).?, 0xA5);
    }

    // 1) Drive `prepareForwardStepTree` + `encodeForwardStepIntoEncoder` directly to assert
    //    `meta.ple_conv_updated == false` AND 0 differing bytes across every live slot state.
    try sc_arena.reset();
    const prep = try flow.prepareForwardStepTree(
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
        &ple_nh,
    );
    var step = try qwen4.routes.gpu_step.StepScope.begin(&ctx, &sc_arena);
    errdefer step.abort();
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    const meta = try flow.encodeForwardStepIntoEncoder(
        ctx.dev,
        qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
        &step.enc,
        &ctx,
        &step,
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
    _ = try step.commitAndWait();

    try std.testing.expect(meta.is_readonly_verify);
    const ple_diffs = countByteDiffs(snap_ple, tensorBytes(ple_cs));
    if (ple_diffs > 0) {
        std.debug.print(
            "[issue84-ple] FAIL: read-only branching-tree verify mutated slot_state.ple_conv_state: {d}/{d} bytes differ; meta.ple_conv_updated={}\n",
            .{ ple_diffs, snap_ple.len, meta.ple_conv_updated },
        );
    }
    try std.testing.expectEqual(@as(usize, 0), ple_diffs);
    try std.testing.expect(!meta.ple_conv_updated);

    for (0..3) |gi| {
        try std.testing.expectEqual(@as(usize, 0), countByteDiffs(snap_gdn_st[gi], tensorBytes(gdn_st[gi].raw)));
        try std.testing.expectEqual(@as(usize, 0), countByteDiffs(snap_gdn_st_alt[gi], tensorBytes(gdn_st_alt[gi].raw)));
        try std.testing.expectEqual(@as(usize, 0), countByteDiffs(snap_gdn_cv[gi], tensorBytes(gdn_cv[gi])));
        try std.testing.expectEqual(@as(usize, 0), countByteDiffs(snap_gdn_cv_alt[gi], tensorBytes(gdn_cv_alt[gi])));
    }
    try std.testing.expectEqual(@as(usize, 0), countByteDiffs(snap_kvk, tensorBytes(kvk[0])));
    try std.testing.expectEqual(@as(usize, 0), countByteDiffs(snap_kvv, tensorBytes(kvv[0])));
    try std.testing.expectEqual(@as(usize, 0), countByteDiffs(snap_qkp, tensorBytes(qkp[0])));
    try std.testing.expectEqual(@as(usize, 0), countByteDiffs(snap_qkt, tensorBytes(qkt[0])));
    try std.testing.expectEqual(@as(u32, 4), slot.kv_pos);
    try std.testing.expectEqual(@as([flow.SlotDataflowState.MAX_GDN_LAYERS]u1, @splat(0)), slot.gdn_buf_idx);
    try std.testing.expect(slot.ple_conv_valid);
    try std.testing.expect(slot.ple_prev_valid);
    try std.testing.expectEqualSlices(u32, &init_prev_toks, &slot.ple_prev_toks);
    try std.testing.expectEqual(@as(u32, 1), slot.qsa_nb_cached[0]);
    try std.testing.expectEqual(@as(u32, 0), slot.qsa_k_tail_lens[0]);

    // 2) Also verify `executeForwardStepTree` end-to-end leaves every live slot byte immutable.
    var tel_exec: qwen4.call_telemetry.CallTelemetry = .{};
    _ = try flow.executeForwardStepTree(
        qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx),
        &sc_arena,
        &weights,
        cfg,
        .hint8,
        .tree_verify,
        tree.tokens[0..tree.len],
        &tree,
        &slot,
        true,
        null,
        &ple_nh,
        &tel_exec,
    );
    try std.testing.expectEqual(@as(usize, 0), countByteDiffs(snap_ple, tensorBytes(ple_cs)));
    try std.testing.expectEqual(@as(u32, 4), slot.kv_pos);
    try std.testing.expectEqual(@as([flow.SlotDataflowState.MAX_GDN_LAYERS]u1, @splat(0)), slot.gdn_buf_idx);
    try std.testing.expect(slot.ple_conv_valid);
    try std.testing.expectEqualSlices(u32, &init_prev_toks, &slot.ple_prev_toks);
}
