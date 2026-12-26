//! Row invariance of the HINT8 decode path (#84): a row computed alone (M = 1, plain decode) and the same row inside a
//! verify step (M = 2..8) must have the same bits. Otherwise a draft can change the greedy text.
//!
//! Each test covers one kernel family with the calls that `routes/forward_dataflow.zig` makes, counts the values that
//! differ for every M, prints them, and fails at the end.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_nax_int8 = @import("turbonax_nax_int8");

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

test "row invariance: GDN step, decode_1disp alone against verify_1disp" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    var arena = try ctx.createArena(64 * 1024 * 1024);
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
        const x_rot = try arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
        const row = try rowsView(qkvz, i, 1, 12288);
        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        _ = try turbonax_gdn.encodeRotAndAb(ctx.dev, &ctx.pipelines, &s.enc, .{
            .x = try rowsView(x, i, 1, 2048),
            .w_ab = w_ab,
            .x_rot = x_rot,
            .a_out = a,
            .b_out = b,
        });
        s.enc.memoryBarrierBuffers();
        _ = try turbonax_gdn.encodeDecode1DispStrided(ctx.dev, &ctx.pipelines, &s.enc, .{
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
            .z_buf = row,
            .norm_w = norm_w,
            .x_rot = try rowsView(y_alone, i, 1, 4096),
            .conv_out = conv[i + 1],
            .state_out = state[i + 1],
            .a_off = 0,
            .b_off = 0,
            .z_off = 8192,
            .eps = 1e-6,
        });
        _ = try s.commitAndWait();
    }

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
        _ = try turbonax_gdn.encodeVerify1Disp(ctx.dev, &ctx.pipelines, &s.enc, .{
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
            .z_buf = rows,
            .norm_w = norm_w,
            .x_rot = y,
            .pk = try arena.allocTensor(&.{ mi, 16, 128 }, .float32),
            .pv = try arena.allocTensor(&.{ mi, 32, 128 }, .float32),
            .pg = try arena.allocTensor(&.{ mi, 32, 2 }, .float32),
            .conv_in = try arena.allocTensor(&.{ 3 + mi, 8192 }, .bfloat16),
            .conv_out = conv_out,
            .state_out = state_out,
            .z_off = 8192,
            .eps = 1e-6,
        });
        _ = try s.commitAndWait();
        out.add(m, y_alone.hostSlice(u16).?[0 .. m * 4096], y.hostSlice(u16).?);
        row0.add(m, y_alone.hostSlice(u16).?[0..4096], y.hostSlice(u16).?[0..4096]);
        conv_d.add(m, conv[m].hostSlice(u16).?, conv_out.hostSlice(u16).?);
        state_d.add(m, state[m].hostSlice(u16).?, state_out.hostSlice(u16).?);
    }
    const results = [_]*const Diff{ &row0, &out, &conv_d, &state_d };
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
                try qwen4.linear_dispatch.encodeLinear(c.dev, &c.pipelines, &s.enc, x_in, wt, out, &act, .{ .rot_bf16 = rot });
                _ = try s.commitAndWait();
            }
        }.call;

        const alone = try arena.allocTensor(&.{ MAX_M, sh[0] }, .bfloat16);
        for (0..MAX_M) |i| try run(&ctx, &arena, try rowsView(x, i, 1, k), w, try rowsView(alone, i, 1, n));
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
}

/// The lowest index wins a tie, as in the served argmax.
fn argmax(v: []const f32) usize {
    var best: usize = 0;
    for (v, 0..) |x, i| if (x > v[best]) {
        best = i;
    };
    return best;
}

// Plain decode rounds the logits to bf16 and casts them back to f32. A verify step picks the token with a Q2 pass and a
// HINT8 rerank, or, without the Q2 head, from f32 logits that were never rounded (`forward_dataflow.zig`, section 7).
test "row invariance: LM head, the greedy token of one row alone against the verify step" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    var arena = try ctx.createArena(1024 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x84_0004);
    const r = prng.random();
    const q2m = turbonax_nax_int8.q2_lm_head;

    const V = 248320;
    const K = 2048;
    const ROWS = 64;
    const wq = try arena.allocTensor(&.{ V, K }, .int8);
    const ws = try arena.allocTensor(&.{ K / 256, V }, .float32);
    r.bytes(wq.hostSlice(u8).?);
    for (ws.hostSlice(f32).?) |*v| v.* = (0.5 + 0.5 * r.float(f32)) * 0.0025;
    const x = try arena.allocTensor(&.{ ROWS, K }, .bfloat16);
    fillBf16(x, r, 0, 0.75);
    const head: qwen4.model_weights.LinearTensor = .{ .hint8 = .{ .w_q = wq, .w_s = ws } };

    const mask = try arena.allocTensor(&.{1}, .uint8);
    mask.hostSlice(u8).?[0] = 0;
    const q2: qwen4.model_weights.LmHeadQ2 = .{
        .wq_q2 = try arena.allocTensor(&.{ V, K / 4 }, .uint8),
        .ws_q2 = try arena.allocTensor(&.{ V, K / 64 }, .float16),
        .wb_q2 = try arena.allocTensor(&.{ V, K / 64 }, .float16),
        .suppress_mask = mask,
        .vocab = V,
        .k_dim = K,
    };
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2m.hint8_to_q2_bundle);
        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        try q2m.encodeHint8ToQ2WithPso(&s.enc, pso, .{ .n_rows = V, .k_dim = K }, wq, ws, q2.wq_q2, q2.ws_q2, q2.wb_q2);
        _ = try s.commitAndWait();
    }

    // Plain decode: bf16 logits, then the f32 cast.
    var plain_tok: [ROWS]usize = undefined;
    var ties: usize = 0;
    const rot = try arena.allocTensor(&.{ 1, K }, .bfloat16);
    const b16 = try arena.allocTensor(&.{ 8, V }, .bfloat16);
    const plain = try arena.allocTensor(&.{ 1, V }, .float32);
    for (0..ROWS) |i| {
        var act: qwen4.linear_dispatch.ActCache = .{};
        var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
        errdefer s.abort();
        // The first 8 rows stay in `b16` for the bit check below.
        const dst = try rowsView(b16, i % 8, 1, V);
        try qwen4.linear_dispatch.encodeLinear(ctx.dev, &ctx.pipelines, &s.enc, try rowsView(x, ROWS - 1 - i, 1, K), head, dst, &act, .{ .rot_bf16 = rot });
        s.enc.memoryBarrierBuffers();
        try qs.ops.cast(ctx.dev, &ctx.pipelines, &s.enc, dst, plain);
        _ = try s.commitAndWait();
        const l = plain.hostSlice(f32).?;
        const best = argmax(l);
        plain_tok[ROWS - 1 - i] = best;
        var n: usize = 0;
        for (l) |v| n += @intFromBool(v == l[best]);
        ties += @intFromBool(n > 1);
    }
    std.debug.print("[row invariance] LM head: {d} of {d} rows have a tie for the best rounded logit\n", .{ ties, ROWS });

    // Rows 7..0 were the last eight, so slot i of `b16` holds row 7 - i.
    const max_tgs: i32 = @intCast(@max(q2m.numTgsForNaxSmallM(V), q2m.numTgsForGemv(V)));
    var failed = false;
    for ([_]usize{ 2, 3, 4, 8 }) |m| {
        const mi: i32 = @intCast(m);
        const f32_logits = try arena.allocTensor(&.{ mi, V }, .float32);
        const rot_m = try arena.allocTensor(&.{ mi, K }, .bfloat16);
        const ids = try arena.allocTensor(&.{mi}, .int32);
        const flag = try arena.allocTensor(&.{1}, .uint32);
        const sc: qwen4.routes.forward_dataflow.Q2LmHeadScratch = .{
            .x_rot_f16 = try arena.allocTensor(&.{ mi, K }, .float16),
            .out_v = try arena.allocTensor(&.{ mi, max_tgs, 4 }, .float32),
            .out_i = try arena.allocTensor(&.{ mi, max_tgs, 4 }, .int32),
            .out_max = try arena.allocTensor(&.{ mi, max_tgs }, .float32),
            .out_sum = try arena.allocTensor(&.{ mi, max_tgs }, .float32),
            .top_lps = try arena.allocTensor(&.{mi}, .float32),
            .part_val = try arena.allocTensor(&.{ 1, 64 }, .float32),
            .part_idx = try arena.allocTensor(&.{ 1, 64 }, .int32),
        };
        var rows: usize = 0;
        var f32_other: usize = 0;
        var q2_other: usize = 0;
        var not_rounding: usize = 0;
        var at: usize = 0;
        while (at + m <= ROWS) : (at += m) {
            const xm = try rowsView(x, at, mi, K);
            flag.hostSlice(u32).?[0] = 0;
            var act: qwen4.linear_dispatch.ActCache = .{};
            var s = try qwen4.routes.gpu_step.StepScope.begin(&ctx, null);
            errdefer s.abort();
            try qwen4.linear_dispatch.encodeLinear(ctx.dev, &ctx.pipelines, &s.enc, xm, head, f32_logits, &act, .{ .rot_bf16 = rot_m });
            s.enc.memoryBarrierBuffers();
            try qwen4.routes.forward_dataflow.encodeQ2LmHeadGreedyArgmax(ctx.dev, &ctx.pipelines, &s.enc, xm, head.hint8, q2, ids, flag, sc);
            _ = try s.commitAndWait();
            try std.testing.expectEqual(@as(u32, 0), flag.hostSlice(u32).?[0]);
            for (0..m) |i| {
                const row = at + i;
                const l = f32_logits.hostSlice(f32).?[i * V ..][0..V];
                f32_other += @intFromBool(argmax(l) != plain_tok[row]);
                q2_other += @intFromBool(ids.hostSlice(i32).?[i] != @as(i32, @intCast(plain_tok[row])));
                rows += 1;
                if (row < 8) for (l, b16.hostSlice(u16).?[(7 - row) * V ..][0..V]) |f, b| {
                    not_rounding += @intFromBool(qs.f32ToBf16(f) != b);
                };
            }
        }
        std.debug.print(
            "[row invariance] LM head M={d}: other greedy token than plain decode in {d} (f32 logits) and {d} (Q2 + rerank) of {d} rows; {d} f32 logits do not round to the plain bf16 logit\n",
            .{ m, f32_other, q2_other, rows, not_rounding },
        );
        if (f32_other + q2_other + not_rounding > 0) failed = true;
    }
    try std.testing.expect(!failed);
}

test "row invariance: dense attention,one row with .mlx against a linear verify step with .fast_lossless" {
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
        try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &s.enc, q1, k1, v1, alone[i], scale, true, @intCast(POS + i), .mlx);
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
            try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &s.enc, qm, km, vm, y, scale, true, POS, order);
            _ = try s.commitAndWait();
            for (0..m) |i| for (0..HQ) |h| {
                d.add(m, alone[i].hostSlice(u16).?[h * HD ..][0..HD], y.hostSlice(u16).?[(h * m + i) * HD ..][0..HD]);
            };
        }
    }
    same_order.finish() catch {};
    try served.finish();
}
