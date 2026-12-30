// SPDX-License-Identifier: Apache-2.0
//! The engine's oQ4e decode steps against stock's bits (tests/oq4e_decode_fixture.zig).

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const fx = @import("oq4e_decode_fixture.zig");
const flow = qwen4.routes.forward_dataflow;
const weights = qwen4.model_weights;

const H: i32 = fx.H;
const HC: i32 = fx.HC;
const LR: i32 = fx.LR;
const ROW_COUNTS = [_]i32{ 1, 2, 3, 4, 8, 15, 16 };

fn affine(arena: *qs.Arena, a: fx.Affine) !weights.LinearTensor {
    const n: i32 = @intCast(a.n);
    const k: i32 = @intCast(a.k);
    const w = try arena.allocTensor(&.{ n, @divExact(k * @as(i32, @intCast(a.bits)), 32) }, .uint32);
    const s = try arena.allocTensor(&.{ n, @divExact(k, @as(i32, @intCast(a.group))) }, .bfloat16);
    const b = try arena.allocTensor(&.{ n, @divExact(k, @as(i32, @intCast(a.group))) }, .bfloat16);
    a.fill(w.hostSlice(u32).?, s.hostSlice(u16).?, b.hostSlice(u16).?);
    return .{ .affine = .{ .w_q = w, .scales = s, .biases = b, .bits = @intCast(a.bits), .group_size = @intCast(a.group) } };
}

/// First `count` rows of `t`, which has `ROWS` rows.
fn firstRows(t: qs.Tensor, count: i32) qs.Tensor {
    var v = t;
    v.shape[0] = count;
    return v;
}

fn differing(what: []const u8, rows: i32, got: qs.Tensor, want: []const u16) usize {
    const n = fx.differing(got.hostSlice(u16).?[0..want.len], want);
    if (n > 0) std.debug.print("[oq4e-decode] {d} rows, {s}: {d} of {d} values differ from stock\n", .{ rows, what, n, want.len });
    return n;
}

fn nax(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

test "oq4e decode reference: the fixture builds the generator's inputs" {
    const alloc = std.testing.allocator;
    const Sum = struct {
        fn of(comptime T: type, values: []const T) u64 {
            var s: u64 = 0;
            for (values, 1..) |v, i| s +%= @as(u64, v) *% i;
            return s;
        }
        fn weights(a: fx.Affine) !u64 {
            const w = try alloc.alloc(u32, a.words());
            defer alloc.free(w);
            const s = try alloc.alloc(u16, a.groups());
            defer alloc.free(s);
            const b = try alloc.alloc(u16, a.groups());
            defer alloc.free(b);
            a.fill(w, s, b);
            return of(u32, w) +% of(u16, s) +% of(u16, b);
        }
    };
    const buf = try alloc.alloc(u16, fx.ROWS * fx.HC * fx.H + fx.ROWS * fx.HC);
    defer alloc.free(buf);
    var got: u64 = 0;
    for ([_]fx.Affine{ fx.hyper.down, fx.hyper.up, fx.hyper.inject }) |a| got +%= try Sum.weights(a);
    fx.hyper.normDelta(buf[0 .. fx.HC * fx.H]);
    got +%= Sum.of(u16, buf[0 .. fx.HC * fx.H]);
    fx.hyper.stream(buf[0 .. fx.ROWS * fx.HC * fx.H]);
    got +%= Sum.of(u16, buf[0 .. fx.ROWS * fx.HC * fx.H]);
    fx.hyper.write(buf[0 .. fx.ROWS * fx.H], buf[fx.ROWS * fx.H ..][0 .. fx.ROWS * fx.HC]);
    got +%= Sum.of(u16, buf[0 .. fx.ROWS * fx.H]) +% Sum.of(u16, buf[fx.ROWS * fx.H ..][0 .. fx.ROWS * fx.HC]);
    try std.testing.expectEqual(fx.hyper.inputs_sum, got);

    got = 0;
    for ([_]fx.Affine{ fx.moe.gate_up, fx.moe.down, fx.moe.shared_gate, fx.moe.shared_up, fx.moe.shared_down, fx.moe.shared_expert_gate }) |a| got +%= try Sum.weights(a);
    fx.moe.router(buf[0 .. fx.EXPERTS * fx.H]);
    got +%= Sum.of(u16, buf[0 .. fx.EXPERTS * fx.H]);
    fx.moe.input(buf[0 .. fx.ROWS * fx.H]);
    got +%= Sum.of(u16, buf[0 .. fx.ROWS * fx.H]);
    try std.testing.expectEqual(fx.moe.inputs_sum, got);
}

test "oq4e decode reference: hyper-connection step has stock's bits, 1 to 16 rows" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // As the loader stores this block: 1 + delta in hc_norm, raw delta in hc_norm_raw (so fused
    // oQ4e decode computes 1 + delta in F32), and down and inject divided by HC.
    const norm_raw = try arena.allocTensor(&.{ HC, H }, .bfloat16);
    fx.hyper.normDelta(norm_raw.hostSlice(u16).?[0 .. fx.HC * fx.H]);
    const norm = try arena.allocTensor(&.{ HC, H }, .bfloat16);
    for (norm.hostSlice(u16).?, norm_raw.hostSlice(u16).?) |*v, raw| {
        v.* = qs.f32ToBf16(1.0 + @as(f32, @bitCast(@as(u32, raw) << 16)));
    }
    const hc: weights.HcTensorBlock = .{
        .hc_norm = norm,
        .hc_norm_raw = norm_raw,
        .down = try affine(&arena, fx.hyper.down),
        .up = try affine(&arena, fx.hyper.up),
        .inject = try affine(&arena, fx.hyper.inject),
    };
    for ([_]weights.LinearTensor{ hc.down, hc.inject.? }) |l| {
        for ([_]qs.Tensor{ l.affine.scales, l.affine.biases }) |t| {
            for (t.hostSlice(u16).?) |*v| v.* -= 2 << 7; // two powers of two less
        }
    }

    const stream = try arena.allocTensor(&.{ fx.ROWS, HC, H }, .bfloat16);
    const branch = try arena.allocTensor(&.{ fx.ROWS, H }, .bfloat16);
    const gate = try arena.allocTensor(&.{ fx.ROWS, HC }, .bfloat16);
    fx.hyper.stream(stream.hostSlice(u16).?[0 .. fx.ROWS * fx.HC * fx.H]);
    fx.hyper.write(branch.hostSlice(u16).?[0 .. fx.ROWS * fx.H], gate.hostSlice(u16).?[0 .. fx.ROWS * fx.HC]);
    const next = try arena.allocTensor(&.{ fx.ROWS, HC, H }, .bfloat16);
    const mixed = try arena.allocTensor(&.{ fx.ROWS, H }, .bfloat16);
    const inject = try arena.allocTensor(&.{ fx.ROWS, HC }, .bfloat16);
    const ones = try arena.allocTensor(&.{ fx.ROWS, LR }, .bfloat16);
    @memset(ones.hostSlice(u16).?, 0x3F80);
    const two = try arena.allocTensor(&.{1}, .bfloat16);
    two.hostSlice(u16).?[0] = 0x4000;
    const lin: qwen4.linear_dispatch.LinearScratch = .{ .affine_splitk_scratch = try arena.allocTensor(&.{qwen4.linear_dispatch.MTP_SPLITK_FLOATS}, .float32) };
    const sc: flow.HcScratch = .{
        .n4_unit = try arena.allocTensor(&.{ fx.ROWS, HC, H }, .bfloat16),
        .n4 = try arena.allocTensor(&.{ fx.ROWS, HC, H }, .bfloat16),
        .down = try arena.allocTensor(&.{ fx.ROWS, LR }, .bfloat16),
        .act = try arena.allocTensor(&.{ fx.ROWS, LR }, .bfloat16),
        .ones_lr = ones,
        .up = try arena.allocTensor(&.{ fx.ROWS, HC * H }, .bfloat16),
        .mix = try arena.allocTensor(&.{ fx.ROWS, HC, H }, .bfloat16),
        .prod = try arena.allocTensor(&.{ fx.ROWS, HC, H }, .bfloat16),
        .raw_inj = try arena.allocTensor(&.{ fx.ROWS, HC }, .bfloat16),
        .sig_inj = try arena.allocTensor(&.{ fx.ROWS, HC }, .bfloat16),
        .two_s = two,
        .add4 = try arena.allocTensor(&.{ fx.ROWS, HC, H }, .bfloat16),
        .lin_scratch_kh = lin,
        .lin_scratch_lr = lin,
        .affine_parts_f32 = try arena.allocTensor(&.{ fx.ROWS, HC, LR + HC }, .float32),
    };

    var wrong: usize = 0;
    for (ROW_COUNTS) |m| for ([_]bool{ false, true }) |write| {
        var s = sc;
        inline for (comptime std.meta.fieldNames(flow.HcScratch)) |name| {
            if (comptime @FieldType(flow.HcScratch, name) == ?qs.Tensor and !std.mem.eql(u8, name, "two_s")) {
                if (@field(sc, name)) |t| @field(s, name) = firstRows(t, m);
            }
        }
        const pending: ?flow.DeferredHcWrite = if (write) .{ .prev_out = firstRows(branch, m), .prev_inj = firstRows(gate, m), .h_next = firstRows(next, m) } else null;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try flow.encodeHcReadFused(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, firstRows(stream, m), hc, fx.EPS, firstRows(mixed, m), firstRows(inject, m), pending, s);
        enc.end();
        _ = try cb.commitAndWait();
        const n: usize = @intCast(m);
        const want_mixed: []const u16 = if (write) fx.hyper.written.mixed else fx.hyper.plain.mixed;
        const want_inject: []const u16 = if (write) fx.hyper.written.inject else fx.hyper.plain.inject;
        if (write) wrong += differing("written stream", m, next, fx.hyper.written.stream[0 .. n * fx.HC * fx.H]);
        wrong += differing(if (write) "mixed, with a write" else "mixed", m, mixed, want_mixed[0 .. n * fx.H]);
        wrong += differing(if (write) "inject, with a write" else "inject", m, inject, want_inject[0 .. n * fx.HC]);
    };
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "oq4e decode reference: routed and shared experts have stock's bits, 1 to 16 rows" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(160 * 1024 * 1024);
    defer arena.deinit();
    var scratch = try ctx.createArena(64 * 1024 * 1024);
    defer scratch.deinit();

    const router = try arena.allocTensor(&.{ fx.EXPERTS, H }, .bfloat16);
    fx.moe.router(router.hostSlice(u16).?[0 .. fx.EXPERTS * fx.H]);
    const gu = (try affine(&arena, fx.moe.gate_up)).affine;
    const dn = (try affine(&arena, fx.moe.down)).affine;
    const E: i32 = fx.EXPERTS;
    const I: i32 = fx.I;
    const shape3 = struct {
        fn f(t: qs.Tensor, a: i32, b: i32, c: i32) !qs.Tensor {
            var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), &.{ a, b, c }, t.dtype);
            v.owner = t.owner;
            return v;
        }
    }.f;
    const moe: weights.MoeTensorBlock = .{
        .router = .{ .bf16 = router },
        .experts = .{ .q4_g64 = .{
            .gu_w = try shape3(gu.w_q, E, 2 * I, @divExact(H, 8)),
            .gu_s = try shape3(gu.scales, E, 2 * I, @divExact(H, 64)),
            .gu_b = try shape3(gu.biases, E, 2 * I, @divExact(H, 64)),
            .dn_w = try shape3(dn.w_q, E, H, @divExact(I, 8)),
            .dn_s = try shape3(dn.scales, E, H, @divExact(I, 64)),
            .dn_b = try shape3(dn.biases, E, H, @divExact(I, 64)),
        } },
        .shared_gate = try affine(&arena, fx.moe.shared_gate),
        .shared_up = try affine(&arena, fx.moe.shared_up),
        .shared_down = try affine(&arena, fx.moe.shared_down),
        .shared_expert_gate = try affine(&arena, fx.moe.shared_expert_gate),
    };
    const input = try arena.allocTensor(&.{ fx.ROWS, H }, .bfloat16);
    fx.moe.input(input.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    const output = try arena.allocTensor(&.{ fx.ROWS, H }, .bfloat16);
    const splitk = try arena.allocTensor(&.{qwen4.linear_dispatch.MTP_SPLITK_FLOATS}, .float32);

    const cfg = qwen4.served_model.withServedSizes(.{
        .hidden_size = fx.H,
        .num_experts = fx.EXPERTS,
        .num_experts_per_tok = fx.TOPK,
        .moe_intermediate_size = fx.I,
    });

    var wrong: usize = 0;
    for (ROW_COUNTS) |m| {
        try scratch.reset();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try flow.encodeOq4eMoeDecode(
            ctx.dev,
            qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
            &enc,
            &scratch,
            &moe,
            cfg,
            firstRows(input, m),
            firstRows(output, m),
            .{ .affine_splitk_scratch = splitk },
        );
        enc.end();
        _ = try cb.commitAndWait();
        wrong += differing("experts, output", m, output, fx.moe.output[0 .. @as(usize, @intCast(m)) * fx.H]);
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "oq4e prefill HC: encodeHcReadFused (M=65, 129) matches unfused 0-ULP on h_next & mixed with null legacy scratch" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    const MAX_M: i32 = 129;
    const PREFILL_MS = [_]i32{ 65, 129 };
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const norm_raw = try arena.allocTensor(&.{ HC, H }, .bfloat16);
    fx.hyper.normDelta(norm_raw.hostSlice(u16).?[0 .. fx.HC * fx.H]);
    const norm = try arena.allocTensor(&.{ HC, H }, .bfloat16);
    for (norm.hostSlice(u16).?, norm_raw.hostSlice(u16).?) |*dst, raw| {
        dst.* = qs.f32ToBf16(1.0 + @as(f32, @bitCast(@as(u32, raw) << 16)));
    }
    const hc: weights.HcTensorBlock = .{
        .hc_norm = norm,
        .hc_norm_raw = norm_raw,
        .down = try affine(&arena, fx.hyper.down),
        .up = try affine(&arena, fx.hyper.up),
        .inject = try affine(&arena, fx.hyper.inject),
    };
    for ([_]weights.LinearTensor{ hc.down, hc.inject.? }) |l| {
        for ([_]qs.Tensor{ l.affine.scales, l.affine.biases }) |t| {
            for (t.hostSlice(u16).?) |*v| v.* -= 2 << 7;
        }
    }

    const sigtab = try arena.allocTensor(&.{65536}, .bfloat16);
    for (sigtab.hostSlice(u16).?[0..65536], 0..) |*dst, idx| {
        // Exact MLX Metal `Sigmoid<bfloat16_t>` (matching `model_weights.zig` / `buildSigtabHostBf16`).
        const xf: f32 = @bitCast(@as(u32, @intCast(idx)) << 16);
        if (std.math.isNan(xf)) {
            dst.* = 0x7FC0;
            continue;
        }
        const ex: f32 = @bitCast(@as(u32, qs.f32ToBf16(@exp(@abs(xf)))) << 16);
        const den: f32 = @bitCast(@as(u32, qs.f32ToBf16(1.0 + ex)) << 16);
        const y_b = qs.f32ToBf16(1.0 / den);
        const y_f: f32 = @bitCast(@as(u32, y_b) << 16);
        dst.* = if (xf < 0.0) y_b else qs.f32ToBf16(1.0 - y_f);
    }

    // Tile fixture's 16 rows cyclically across 129 rows so every prefill row has realistic activations.
    const stream = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16);
    const branch = try arena.allocTensor(&.{ MAX_M, H }, .bfloat16);
    const gate = try arena.allocTensor(&.{ MAX_M, HC }, .bfloat16);
    const s_sl = stream.hostSlice(u16).?;
    const b_sl = branch.hostSlice(u16).?;
    const g_sl = gate.hostSlice(u16).?;
    fx.hyper.stream(s_sl[0 .. fx.ROWS * fx.HC * fx.H]);
    fx.hyper.write(b_sl[0 .. fx.ROWS * fx.H], g_sl[0 .. fx.ROWS * fx.HC]);
    for (fx.ROWS..@as(usize, @intCast(MAX_M))) |r| {
        const src = r % fx.ROWS;
        @memcpy(s_sl[r * fx.HC * fx.H .. (r + 1) * fx.HC * fx.H], s_sl[src * fx.HC * fx.H .. (src + 1) * fx.HC * fx.H]);
        @memcpy(b_sl[r * fx.H .. (r + 1) * fx.H], b_sl[src * fx.H .. (src + 1) * fx.H]);
        @memcpy(g_sl[r * fx.HC .. (r + 1) * fx.HC], g_sl[src * fx.HC .. (src + 1) * fx.HC]);
    }

    const ones = try arena.allocTensor(&.{ MAX_M, LR }, .bfloat16);
    @memset(ones.hostSlice(u16).?, 0x3F80);
    const two = try arena.allocTensor(&.{1}, .bfloat16);
    two.hostSlice(u16).?[0] = 0x4000;
    const lin: qwen4.linear_dispatch.LinearScratch = .{
        .affine_splitk_scratch = try arena.allocTensor(&.{qwen4.linear_dispatch.TRUNK_SPLITK_FLOATS}, .float32),
    };

    const fused_next = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16);
    const fused_mixed = try arena.allocTensor(&.{ MAX_M, H }, .bfloat16);
    const fused_inj = try arena.allocTensor(&.{ MAX_M, HC }, .bfloat16);
    const ref_next = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16);
    const ref_mixed = try arena.allocTensor(&.{ MAX_M, H }, .bfloat16);
    const ref_inj = try arena.allocTensor(&.{ MAX_M, HC }, .bfloat16);

    // Fused prefill scratch has ONLY n4, down, act, ones_lr, sigtab_bf16, lin_scratch_kh (all 8 legacy slabs null!).
    const fused_sc: flow.HcScratch = .{
        .n4 = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16),
        .down = try arena.allocTensor(&.{ MAX_M, LR }, .bfloat16),
        .act = try arena.allocTensor(&.{ MAX_M, LR }, .bfloat16),
        .ones_lr = ones,
        .lin_scratch_kh = lin,
        .sigtab_bf16 = sigtab,
    };
    const legacy_sc: flow.HcScratch = .{
        .n4_unit = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16),
        .n4 = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16),
        .down = try arena.allocTensor(&.{ MAX_M, LR }, .bfloat16),
        .act = try arena.allocTensor(&.{ MAX_M, LR }, .bfloat16),
        .ones_lr = ones,
        .up = try arena.allocTensor(&.{ MAX_M, HC * H }, .bfloat16),
        .mix = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16),
        .prod = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16),
        .raw_inj = try arena.allocTensor(&.{ MAX_M, HC }, .bfloat16),
        .sig_inj = try arena.allocTensor(&.{ MAX_M, HC }, .bfloat16),
        .two_s = two,
        .add4 = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16),
        .lin_scratch_kh = lin,
        .lin_scratch_lr = lin,
    };

    var snap65_mixed: [65 * fx.H]u16 = undefined;
    var snap65_inj: [65 * fx.HC]u16 = undefined;
    for (PREFILL_MS) |m| {
        const mu: usize = @intCast(m);
        for ([_]bool{ false, true }) |with_write| {
            for ([_]bool{ false, true }) |with_inj| {
                var fs = fused_sc;
                fs.n4 = firstRows(fused_sc.n4.?, m);
                fs.down = firstRows(fused_sc.down.?, m);
                fs.act = firstRows(fused_sc.act.?, m);
                fs.ones_lr = firstRows(fused_sc.ones_lr.?, m);

                var ls = legacy_sc;
                inline for (comptime std.meta.fieldNames(flow.HcScratch)) |name| {
                    if (comptime @FieldType(flow.HcScratch, name) == ?qs.Tensor and !std.mem.eql(u8, name, "two_s") and !std.mem.eql(u8, name, "sigtab_bf16")) {
                        if (@field(legacy_sc, name)) |t| @field(ls, name) = firstRows(t, m);
                    }
                }

                const pending: ?flow.DeferredHcWrite = if (with_write) .{
                    .prev_out = firstRows(branch, m),
                    .prev_inj = firstRows(gate, m),
                    .h_next = firstRows(fused_next, m),
                } else null;
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try flow.encodeHcReadFused(
                    ctx.dev,
                    qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                    &enc,
                    firstRows(stream, m),
                    hc,
                    fx.EPS,
                    firstRows(fused_mixed, m),
                    if (with_inj) firstRows(fused_inj, m) else null,
                    pending,
                    fs,
                );
                if (with_write) {
                    try flow.encodeHcWrite(ctx.dev, &ctx.pipelines, &enc, firstRows(stream, m), firstRows(branch, m), firstRows(gate, m), firstRows(ref_next, m), ls.add4.?);
                    enc.memoryBarrierBuffers();
                }
                try flow.encodeHcRead(
                    ctx.dev,
                    qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines),
                    &enc,
                    if (with_write) firstRows(ref_next, m) else firstRows(stream, m),
                    hc,
                    fx.EPS,
                    firstRows(ref_mixed, m),
                    if (with_inj) firstRows(ref_inj, m) else null,
                    ls,
                );
                enc.end();
                _ = try cb.commitAndWait();

                if (with_write) {
                    try std.testing.expectEqualSlices(u16, ref_next.hostSlice(u16).?[0 .. mu * fx.HC * fx.H], fused_next.hostSlice(u16).?[0 .. mu * fx.HC * fx.H]);
                }
                // Exact 0-ULP check on `mixed` against Stock MLX BF16 4-stream mean of `legacy_sc.prod`
                // (`(((p0 + p1) + p2) + p3) * 0.25` in BF16, matching `HcAffineQ8G64PrefillUpMixCore`).
                const prod_sl = legacy_sc.prod.?.hostSlice(u16).?;
                const want_mixed_bf16 = try std.testing.allocator.alloc(u16, mu * fx.H);
                defer std.testing.allocator.free(want_mixed_bf16);
                for (0..mu) |row| {
                    for (0..fx.H) |col| {
                        const p0: f32 = @bitCast(@as(u32, prod_sl[(row * fx.HC + 0) * fx.H + col]) << 16);
                        const p1: f32 = @bitCast(@as(u32, prod_sl[(row * fx.HC + 1) * fx.H + col]) << 16);
                        const p2: f32 = @bitCast(@as(u32, prod_sl[(row * fx.HC + 2) * fx.H + col]) << 16);
                        const p3: f32 = @bitCast(@as(u32, prod_sl[(row * fx.HC + 3) * fx.H + col]) << 16);
                        const s01: f32 = @bitCast(@as(u32, qs.f32ToBf16(p0 + p1)) << 16);
                        const s012: f32 = @bitCast(@as(u32, qs.f32ToBf16(s01 + p2)) << 16);
                        const s0123: f32 = @bitCast(@as(u32, qs.f32ToBf16(s012 + p3)) << 16);
                        want_mixed_bf16[row * fx.H + col] = qs.f32ToBf16(s0123 * 0.25);
                    }
                }
                try std.testing.expectEqualSlices(u16, want_mixed_bf16, fused_mixed.hostSlice(u16).?[0 .. mu * fx.H]);
                if (with_inj) {
                    var max_ulp: u32 = 0;
                    for (ref_inj.hostSlice(u16).?[0 .. mu * fx.HC], fused_inj.hostSlice(u16).?[0 .. mu * fx.HC]) |a, b| {
                        const sa: i32 = if ((a & 0x8000) != 0) -@as(i32, a & 0x7FFF) else @as(i32, a & 0x7FFF);
                        const sb: i32 = if ((b & 0x8000) != 0) -@as(i32, b & 0x7FFF) else @as(i32, b & 0x7FFF);
                        max_ulp = @max(max_ulp, @as(u32, @intCast(@abs(sa - sb))));
                    }
                    try std.testing.expect(max_ulp <= 1);
                }
                if (with_write and with_inj) {
                    if (m == 65) {
                        @memcpy(&snap65_mixed, fused_mixed.hostSlice(u16).?[0 .. 65 * fx.H]);
                        @memcpy(&snap65_inj, fused_inj.hostSlice(u16).?[0 .. 65 * fx.HC]);
                    } else {
                        try std.testing.expectEqualSlices(u16, &snap65_mixed, fused_mixed.hostSlice(u16).?[0 .. 65 * fx.H]);
                        try std.testing.expectEqualSlices(u16, &snap65_inj, fused_inj.hostSlice(u16).?[0 .. 65 * fx.HC]);
                    }
                }
            }
        }
    }
}
