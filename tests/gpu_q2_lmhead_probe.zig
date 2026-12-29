// SPDX-License-Identifier: Apache-2.0
//! Exact-bound survivor-count probe for qwen4 #207 item 5 (exact 2-bit LM-head screen).
//!
//! Zero timing / zero benchmarking. Runs 64 real sequential greedy decode steps on a real
//! Qwen4 pack (`QWEN4_PROBE_PACK`), captures exact `mix_final` (`[2048]` BF16) and exact
//! top-1/top-2 GPU logits, and evaluates exact mathematical-bound survivor counts
//! (`N_surv` out of `vocab = 248,320` where `z_hat + bound >= z_best`) across 10 exact
//! bound families, plus activation PCA anisotropy, weight residual norms, and Q2 recall.
//!
//! Prints aggregate numeric telemetry only (zero prompt text, zero token IDs).

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");

const alloc = std.heap.smp_allocator;
const engine_mod = qwen4.engine;
const metal_executor = qwen4.metal_executor;
const forward_dataflow = qwen4.routes.forward_dataflow;
const gpu_step = qwen4.routes.gpu_step;
const call_telemetry = qwen4.call_telemetry;

const N_STEPS: usize = 64;
const K_DIM: usize = 2048;
const N_BLK256: usize = K_DIM / 256;
const N_GRP64: usize = K_DIM / 64;
const PCA_R: usize = 32;

fn getEnv(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return if (s.len > 0) s else null;
}

fn pctU32(sorted: []const u32, p: f64) u32 {
    if (sorted.len == 0) return 0;
    const idx_f = p * @as(f64, @floatFromInt(sorted.len - 1));
    const idx: usize = @min(sorted.len - 1, @as(usize, @intFromFloat(@round(idx_f))));
    return sorted[idx];
}

fn pctF64(sorted: []const f64, p: f64) f64 {
    if (sorted.len == 0) return 0.0;
    const idx_f = p * @as(f64, @floatFromInt(sorted.len - 1));
    const idx: usize = @min(sorted.len - 1, @as(usize, @intFromFloat(@round(idx_f))));
    return sorted[idx];
}

inline fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn readPromptIds(path: []const u8, max_len: usize) ![]u32 {
    const text = try qwen4.pack_fs.readOperatorFile(alloc, path, 32 * 1024 * 1024);
    defer alloc.free(text);
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n,");
    while (it.next()) |tok| {
        if (ids.items.len >= max_len) break;
        try ids.append(alloc, try std.fmt.parseInt(u32, tok, 10));
    }
    if (ids.items.len == 0) return error.EmptyPrompt;
    return try ids.toOwnedSlice(alloc);
}

fn argmaxRowF32(row: []const f32, suppress_mask: ?[]const u8) struct { id: u32, val: f32, second: f32 } {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    var second_v: f32 = -std.math.inf(f32);
    for (row, 0..) |v, i| {
        if (suppress_mask) |sm| {
            if (sm[i] != 0) continue;
        }
        if (v > best_v) {
            second_v = best_v;
            best_v = v;
            best_i = i;
        } else if (v > second_v) {
            second_v = v;
        }
    }
    return .{ .id = @intCast(best_i), .val = best_v, .second = second_v };
}

/// Runs one normal M=1 `.decode_batch` step (advancing slot state identically to `runDecodeStepTopK`),
/// capturing exact GPU top-2 logits/IDs and the exact `mix_final` (`[2048]` BF16) fed to `lm_head`.
fn decodeStepTopKAndCaptureMixFinal(
    exec: *metal_executor.MetalExecutor,
    token: u32,
    ple_ptr: ?*const qwen4.ple_hash.NgramHash,
    out_row0_bf16: *[K_DIM]u16,
    out_vals: *[2]f32,
    out_ids: *[2]i32,
) !void {
    const sl = &exec.slot_states[0];
    const one = [_]u32{token};
    const vocab: i32 = @intCast(exec.cfg.vocab_size);
    var tel: call_telemetry.CallTelemetry = .{};

    try exec.scratch_arena.reset();
    const tk_nonfinite = try exec.scratch_arena.allocTensor(&.{1}, .uint32);
    tk_nonfinite.hostSlice(u32).?[0] = 0;
    const tk_part_val = try exec.scratch_arena.allocTensor(&.{ 1, 64 * 2 }, .float32);
    const tk_part_idx = try exec.scratch_arena.allocTensor(&.{ 1, 64 * 2 }, .int32);
    const tk_out_val = try exec.scratch_arena.allocTensor(&.{ 1, 2 }, .float32);
    const tk_out_idx = try exec.scratch_arena.allocTensor(&.{ 1, 2 }, .int32);

    const cached_ple_opt: ?forward_dataflow.PleCachedStepInput = if (exec.ple_disk) |pd| .{
        .ple_disk = pd,
        .pregathered = null,
    } else null;

    const prep = try forward_dataflow.prepareForwardStepTreeWithCachedPle(
        exec.ctx.dev,
        &exec.scratch_arena,
        &exec.weights,
        exec.cfg,
        exec.active_route,
        .decode_batch,
        &one,
        null,
        null,
        sl,
        true,
        null,
        cached_ple_opt,
        ple_ptr,
        exec.hint4l_thresholds,
    );

    var step = try gpu_step.StepScope.begin(&exec.ctx, &exec.scratch_arena);
    errdefer step.abort();
    var enc = &step.enc;

    const lm_mode = forward_dataflow.selectLmHeadOutputMode(exec.weights.lm_head, 1, false, 2);
    const meta = try forward_dataflow.encodeForwardStepIntoEncoder(
        exec.ctx.dev,
        exec.fcCache(),
        enc,
        &exec.ctx,
        &step,
        false,
        &exec.scratch_arena,
        &prep,
        &exec.weights,
        exec.cfg,
        exec.active_route,
        .decode_batch,
        &one,
        sl,
        lm_mode,
        &tel,
    );
    enc.memoryBarrierBuffers();

    if (lm_mode == .bf16_only) {
        const logits_bf16 = meta.logits_bf16 orelse return error.InvalidShape;
        _ = try qwen4_model.dispatch.encodeTopKFiniteBf16(exec.ctx.dev, &exec.ctx.pipelines, enc, .{
            .logits = logits_bf16,
            .part_val = tk_part_val,
            .part_idx = tk_part_idx,
            .out_val = tk_out_val,
            .out_idx = tk_out_idx,
            .nonfinite_flag = tk_nonfinite,
            .k_req = 2,
            .suppress_mask = exec.weights.suppressMaskGpuOpt(),
        });
    } else {
        var logits_m = try qs.Tensor.initContiguous(
            sl.logits_f32.mtlBuf(),
            sl.logits_f32.byteOffset(),
            sl.logits_f32.hostPtr(),
            &.{ meta.lm_rows, vocab },
            .float32,
        );
        logits_m.owner = sl.logits_f32.owner;
        _ = try qwen4_model.dispatch.encodeTopKFiniteF32(exec.ctx.dev, &exec.ctx.pipelines, enc, .{
            .logits = logits_m,
            .part_val = tk_part_val,
            .part_idx = tk_part_idx,
            .out_val = tk_out_val,
            .out_idx = tk_out_idx,
            .nonfinite_flag = tk_nonfinite,
            .k_req = 2,
            .suppress_mask = exec.weights.suppressMaskGpuOpt(),
        });
    }

    _ = try step.commitAndWait();
    if (tk_nonfinite.hostSlice(u32).?[0] != 0) return error.NonFiniteLogits;

    const gv = tk_out_val.hostSlice(f32) orelse return error.InvalidShape;
    const gi = tk_out_idx.hostSlice(i32) orelse return error.InvalidShape;
    @memcpy(out_vals, gv[0..2]);
    @memcpy(out_ids, gi[0..2]);

    const mixed_s = prep.sc.mixed.hostSlice(u16) orelse return error.InvalidShape;
    @memcpy(out_row0_bf16, mixed_s[0..K_DIM]);

    sl.applyForwardStepMeta(&meta, 1);
    try prep.plan.expected_calls.verify(&tel);
}

/// Jacobi eigendecomposition of symmetric `N x N` matrix `A` (modifies `A` in-place to diagonal,
/// outputs eigenvectors in columns of `V`, sorted descending by eigenvalue).
fn symmetricEigen(comptime N: usize, a: *[N][N]f64, evals: *[N]f64, evecs: *[N][N]f64) void {
    for (0..N) |i| {
        for (0..N) |j| evecs[i][j] = if (i == j) 1.0 else 0.0;
    }
    var sweep: usize = 0;
    while (sweep < 20) : (sweep += 1) {
        var max_off: f64 = 0.0;
        for (0..N) |p| {
            for (p + 1..N) |q| {
                const apq = a[p][q];
                const v = @abs(apq);
                if (v > max_off) max_off = v;
                if (v < 1e-13) continue;
                const app = a[p][p];
                const aqq = a[q][q];
                const tau = (aqq - app) / (2.0 * apq);
                const t = if (tau >= 0.0)
                    1.0 / (tau + @sqrt(1.0 + tau * tau))
                else
                    -1.0 / (-tau + @sqrt(1.0 + tau * tau));
                const c = 1.0 / @sqrt(1.0 + t * t);
                const s = t * c;

                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for (0..N) |k| {
                    if (k == p or k == q) continue;
                    const akp = a[k][p];
                    const akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[p][k] = a[k][p];
                    a[k][q] = s * akp + c * akq;
                    a[q][k] = a[k][q];
                }
                for (0..N) |k| {
                    const vkp = evecs[k][p];
                    const vkq = evecs[k][q];
                    evecs[k][p] = c * vkp - s * vkq;
                    evecs[k][q] = s * vkp + c * vkq;
                }
            }
        }
        if (max_off < 1e-12) break;
    }
    for (0..N) |i| evals[i] = a[i][i];
    for (0..N) |i| {
        var best = i;
        for (i + 1..N) |j| {
            if (evals[j] > evals[best]) best = j;
        }
        if (best != i) {
            std.mem.swap(f64, &evals[i], &evals[best]);
            for (0..N) |k| std.mem.swap(f64, &evecs[k][i], &evecs[k][best]);
        }
    }
}

/// 1D Lloyd-Max 4-level quantization for one 64-element group (4 iterations from min-max init).
fn lloydMax4Group64(w: *const [64]f32, out_q: *[64]f32) void {
    var wmin = w[0];
    var wmax = w[0];
    for (w[1..]) |v| {
        if (v < wmin) wmin = v;
        if (v > wmax) wmax = v;
    }
    const span = wmax - wmin;
    if (span <= 0.0) {
        @memset(out_q, wmin);
        return;
    }
    var c: [4]f32 = .{
        wmin + 0.125 * span,
        wmin + 0.375 * span,
        wmin + 0.625 * span,
        wmin + 0.875 * span,
    };
    var assign: [64]u2 = undefined;
    for (0..4) |_| {
        const t0 = 0.5 * (c[0] + c[1]);
        const t1 = 0.5 * (c[1] + c[2]);
        const t2 = 0.5 * (c[2] + c[3]);
        var sums: [4]f32 = @splat(0.0);
        var cnts: [4]u32 = @splat(0);
        for (w, 0..) |v, i| {
            const idx: u2 = if (v <= t0) 0 else if (v <= t1) 1 else if (v <= t2) 2 else 3;
            assign[i] = idx;
            sums[idx] += v;
            cnts[idx] += 1;
        }
        for (0..4) |b| {
            if (cnts[b] > 0) c[b] = sums[b] / @as(f32, @floatFromInt(cnts[b]));
        }
    }
    for (0..64) |i| out_q[i] = c[assign[i]];
}

fn quant4Group64(w: *const [64]f32, out_q: *[64]f32) void {
    var wmin = w[0];
    var wmax = w[0];
    for (w[1..]) |v| {
        if (v < wmin) wmin = v;
        if (v > wmax) wmax = v;
    }
    const span = wmax - wmin;
    if (span <= 0.0) {
        @memset(out_q, wmin);
        return;
    }
    const s = span / 15.0;
    const inv_s = 1.0 / s;
    for (w, 0..) |v, i| {
        const q = std.math.clamp(@round((v - wmin) * inv_s), 0.0, 15.0);
        out_q[i] = wmin + q * s;
    }
}

const BoundKind = enum {
    b0_ws_l1,
    b0_exact_linf_l1,
    b1_global_l2,
    b2_blk256_l2,
    b3_grp64_l2,
    b4_lloyd2_l2,
    b5_pca1_l2,
    b5_pca16_l2,
    b6_pca32_l2,
    b7_q4_l2,
};
const NUM_BOUNDS = @typeInfo(BoundKind).@"enum".field_names.len;

const SharedAnalysis = struct {
    is_hint8: bool,
    vocab: usize,
    suppress_mask: ?[]const u8,
    h8_wq: []const i8,
    h8_ws: []const f32,
    q6_wq: []const u32,
    q6_scales: []const u16,
    q6_biases: []const u16,
    q2_wq: []const u8,
    q2_ws: []const u16,
    q2_wb: []const u16,
    x: *const [N_STEPS][K_DIM]f32,
    x_norm2: *const [N_STEPS]f32,
    x_blk_norm2: *const [N_STEPS][N_BLK256]f32,
    x_grp_norm2: *const [N_STEPS][N_GRP64]f32,
    x_grp_norm1: *const [N_STEPS][N_GRP64]f32,
    pca_u: *const [PCA_R][K_DIM]f32,
    x_proj: *const [N_STEPS][PCA_R]f32,
    x_perp_r1: *const [N_STEPS]f32,
    x_perp_r16: *const [N_STEPS]f32,
    x_perp_r32: *const [N_STEPS]f32,
    z_best: *const [N_STEPS]f32,
    best_id: *const [N_STEPS]u32,
    z_hat_winner: *const [N_STEPS]f32,
};

const ThreadAcc = struct {
    surv: [NUM_BOUNDS][N_STEPS]u32 = @splat(@splat(0)),
    q2_above_winner: [N_STEPS]u32 = @splat(0),
    exact_gt_best: [N_STEPS]u32 = @splat(0),
    q2_abs_err_max: f64 = 0.0,
    q2_abs_err_sum: f64 = 0.0,
    q2_abs_err_cnt: u64 = 0,
    w_norms: std.ArrayList(f64) = .empty,
    e_norms: std.ArrayList(f64) = .empty,
    rel_errs: std.ArrayList(f64) = .empty,
    lloyd_rels: std.ArrayList(f64) = .empty,
    q4_rels: std.ArrayList(f64) = .empty,
    q2_errs_sample: std.ArrayList(f64) = .empty,
};

fn dequantExactRow(sh: *const SharedAnalysis, n: usize, w_out: *[K_DIM]f32) void {
    if (sh.is_hint8) {
        const wq_row = sh.h8_wq[n * K_DIM .. (n + 1) * K_DIM];
        for (0..N_BLK256) |b| {
            const s = sh.h8_ws[b * sh.vocab + n];
            const base = b * 256;
            for (0..256) |i| {
                w_out[base + i] = @as(f32, @floatFromInt(wq_row[base + i])) * s;
            }
        }
    } else {
        const g_base = n * N_GRP64;
        for (0..N_GRP64) |g| {
            const s = bf16BitsToF32(sh.q6_scales[g_base + g]);
            const bias = bf16BitsToF32(sh.q6_biases[g_base + g]);
            const wptr = sh.q6_wq[(g_base + g) * 12 .. (g_base + g) * 12 + 12];
            const out_base = g * 64;
            for (0..4) |chunk| {
                const w0 = wptr[chunk * 3 + 0];
                const w1 = wptr[chunk * 3 + 1];
                const w2 = wptr[chunk * 3 + 2];
                const qs_u: [16]u32 = .{
                    w0 & 0x3f,
                    (w0 >> 6) & 0x3f,
                    (w0 >> 12) & 0x3f,
                    (w0 >> 18) & 0x3f,
                    (w0 >> 24) & 0x3f,
                    ((w0 >> 30) & 0x03) | ((w1 & 0x0f) << 2),
                    (w1 >> 4) & 0x3f,
                    (w1 >> 10) & 0x3f,
                    (w1 >> 16) & 0x3f,
                    (w1 >> 22) & 0x3f,
                    ((w1 >> 28) & 0x0f) | ((w2 & 0x03) << 4),
                    (w2 >> 2) & 0x3f,
                    (w2 >> 8) & 0x3f,
                    (w2 >> 14) & 0x3f,
                    (w2 >> 20) & 0x3f,
                    (w2 >> 26) & 0x3f,
                };
                for (0..16) |j| {
                    w_out[out_base + chunk * 16 + j] = @as(f32, @floatFromInt(qs_u[j])) * s + bias;
                }
            }
        }
    }
}

fn dequantQ2Row(sh: *const SharedAnalysis, n: usize, w_hat_out: *[K_DIM]f32, ws_out: *[N_GRP64]f32) void {
    const g_base = n * N_GRP64;
    const q_row = sh.q2_wq[n * (K_DIM / 4) .. (n + 1) * (K_DIM / 4)];
    for (0..N_GRP64) |g| {
        const s = f16BitsToF32(sh.q2_ws[g_base + g]);
        const b = f16BitsToF32(sh.q2_wb[g_base + g]);
        ws_out[g] = s;
        const b_off = g * 16;
        const k_off = g * 64;
        for (0..16) |bi| {
            const byte = q_row[b_off + bi];
            w_hat_out[k_off + bi * 4 + 0] = b + @as(f32, @floatFromInt(byte & 3)) * s;
            w_hat_out[k_off + bi * 4 + 1] = b + @as(f32, @floatFromInt((byte >> 2) & 3)) * s;
            w_hat_out[k_off + bi * 4 + 2] = b + @as(f32, @floatFromInt((byte >> 4) & 3)) * s;
            w_hat_out[k_off + bi * 4 + 3] = b + @as(f32, @floatFromInt((byte >> 6) & 3)) * s;
        }
    }
}

inline fn dotSimd2048(a: *const [K_DIM]f32, b: *const [K_DIM]f32) f32 {
    const V = @Vector(8, f32);
    var acc0: V = @splat(0.0);
    var acc1: V = @splat(0.0);
    var k: usize = 0;
    while (k < K_DIM) : (k += 16) {
        const va0: V = a[k..][0..8].*;
        const vb0: V = b[k..][0..8].*;
        const va1: V = a[k + 8 ..][0..8].*;
        const vb1: V = b[k + 8 ..][0..8].*;
        acc0 += va0 * vb0;
        acc1 += va1 * vb1;
    }
    return @reduce(.Add, acc0 + acc1);
}

inline fn boundSurvivesBf16(u: f32, zb: f32) bool {
    const eps: f32 = 1e-4 * (1.0 + @abs(u));
    return bf16BitsToF32(qs.f32ToBf16(u + eps)) >= zb;
}

fn analysisWorker(sh: *const SharedAnalysis, start_row: usize, end_row: usize, acc: *ThreadAcc) void {
    var w: [K_DIM]f32 = undefined;
    var w_hat: [K_DIM]f32 = undefined;
    var w_lloyd: [K_DIM]f32 = undefined;
    var w_q4: [K_DIM]f32 = undefined;
    var e: [K_DIM]f32 = undefined;
    var ws_q2: [N_GRP64]f32 = undefined;
    var r_blk: [N_BLK256]f32 = undefined;
    var r_grp: [N_GRP64]f32 = undefined;
    var e_inf_grp: [N_GRP64]f32 = undefined;
    var e_proj: [PCA_R]f32 = undefined;

    for (start_row..end_row) |n| {
        if (sh.suppress_mask) |sm| {
            if (sm[n] != 0) continue;
        }
        dequantExactRow(sh, n, &w);
        dequantQ2Row(sh, n, &w_hat, &ws_q2);

        var w_ss: f64 = 0.0;
        var e_ss: f64 = 0.0;
        var lloyd_ss: f64 = 0.0;
        var q4_ss: f64 = 0.0;
        for (0..N_BLK256) |b| r_blk[b] = 0.0;

        for (0..N_GRP64) |g| {
            const off = g * 64;
            var g_ss: f64 = 0.0;
            var g_inf: f32 = 0.0;
            for (0..64) |i| {
                const wi = w[off + i];
                const ei = wi - w_hat[off + i];
                e[off + i] = ei;
                w_ss += @as(f64, wi) * @as(f64, wi);
                g_ss += @as(f64, ei) * @as(f64, ei);
                const ae = @abs(ei);
                if (ae > g_inf) g_inf = ae;
            }
            e_ss += g_ss;
            r_grp[g] = @floatCast(@sqrt(g_ss));
            e_inf_grp[g] = g_inf;
            r_blk[g / 4] += @floatCast(g_ss);

            lloydMax4Group64(w[off..][0..64], w_lloyd[off..][0..64]);
            quant4Group64(w[off..][0..64], w_q4[off..][0..64]);
            for (0..64) |i| {
                const el = @as(f64, w[off + i] - w_lloyd[off + i]);
                const eq = @as(f64, w[off + i] - w_q4[off + i]);
                lloyd_ss += el * el;
                q4_ss += eq * eq;
            }
        }
        for (0..N_BLK256) |b| r_blk[b] = @sqrt(r_blk[b]);

        const w_norm = @sqrt(w_ss);
        const e_norm = @sqrt(e_ss);
        const lloyd_norm = @sqrt(lloyd_ss);
        const q4_norm = @sqrt(q4_ss);
        const r_global: f32 = @floatCast(e_norm);
        const r_lloyd: f32 = @floatCast(lloyd_norm);
        const r_q4: f32 = @floatCast(q4_norm);

        var p_ss: f64 = 0.0;
        var p_ss_r1: f64 = 0.0;
        var p_ss_r16: f64 = 0.0;
        for (0..PCA_R) |r| {
            const pj = dotSimd2048(&e, &sh.pca_u[r]);
            e_proj[r] = pj;
            p_ss += @as(f64, pj) * @as(f64, pj);
            if (r == 0) p_ss_r1 = p_ss;
            if (r == 15) p_ss_r16 = p_ss;
        }
        const r_perp_1: f32 = @floatCast(@sqrt(@max(0.0, e_ss - p_ss_r1)));
        const r_perp_16: f32 = @floatCast(@sqrt(@max(0.0, e_ss - p_ss_r16)));
        const r_perp_32: f32 = @floatCast(@sqrt(@max(0.0, e_ss - p_ss)));

        if ((n & 15) == 0) {
            acc.w_norms.append(alloc, w_norm) catch {};
            acc.e_norms.append(alloc, e_norm) catch {};
            if (w_norm > 0.0) {
                acc.rel_errs.append(alloc, e_norm / w_norm) catch {};
                acc.lloyd_rels.append(alloc, lloyd_norm / w_norm) catch {};
                acc.q4_rels.append(alloc, q4_norm / w_norm) catch {};
            }
        }

        for (0..N_STEPS) |t| {
            const xt = &sh.x[t];
            const z_exact = bf16BitsToF32(qs.f32ToBf16(dotSimd2048(&w, xt)));
            const z_hat = dotSimd2048(&w_hat, xt);
            const zb = sh.z_best[t];

            if (z_exact > zb) acc.exact_gt_best[t] += 1;
            if (z_hat >= sh.z_hat_winner[t]) acc.q2_above_winner[t] += 1;

            const ae = @abs(@as(f64, z_exact) - @as(f64, z_hat));
            if (ae > acc.q2_abs_err_max) acc.q2_abs_err_max = ae;
            acc.q2_abs_err_sum += ae;
            acc.q2_abs_err_cnt += 1;
            if ((n & 255) == 0) acc.q2_errs_sample.append(alloc, ae) catch {};

            var b0_ws: f32 = 0.0;
            var b0_inf: f32 = 0.0;
            var b3_g64: f32 = 0.0;
            for (0..N_GRP64) |g| {
                const xg1 = sh.x_grp_norm1[t][g];
                b0_ws += 0.5 * ws_q2[g] * xg1;
                b0_inf += e_inf_grp[g] * xg1;
                b3_g64 += r_grp[g] * sh.x_grp_norm2[t][g];
            }
            if (boundSurvivesBf16(z_hat + b0_ws, zb)) acc.surv[@intFromEnum(BoundKind.b0_ws_l1)][t] += 1;
            if (boundSurvivesBf16(z_hat + b0_inf, zb)) acc.surv[@intFromEnum(BoundKind.b0_exact_linf_l1)][t] += 1;
            if (boundSurvivesBf16(z_hat + r_global * sh.x_norm2[t], zb)) acc.surv[@intFromEnum(BoundKind.b1_global_l2)][t] += 1;

            var b2_blk: f32 = 0.0;
            for (0..N_BLK256) |b| b2_blk += r_blk[b] * sh.x_blk_norm2[t][b];
            if (boundSurvivesBf16(z_hat + b2_blk, zb)) acc.surv[@intFromEnum(BoundKind.b2_blk256_l2)][t] += 1;
            if (boundSurvivesBf16(z_hat + b3_g64, zb)) acc.surv[@intFromEnum(BoundKind.b3_grp64_l2)][t] += 1;

            const z_lloyd = dotSimd2048(&w_lloyd, xt);
            if (boundSurvivesBf16(z_lloyd + r_lloyd * sh.x_norm2[t], zb)) acc.surv[@intFromEnum(BoundKind.b4_lloyd2_l2)][t] += 1;

            const corr1: f32 = e_proj[0] * sh.x_proj[t][0];
            var corr16: f32 = corr1;
            for (1..16) |r| corr16 += e_proj[r] * sh.x_proj[t][r];
            var corr32: f32 = corr16;
            for (16..PCA_R) |r| corr32 += e_proj[r] * sh.x_proj[t][r];
            if (boundSurvivesBf16(z_hat + corr1 + r_perp_1 * sh.x_perp_r1[t], zb)) acc.surv[@intFromEnum(BoundKind.b5_pca1_l2)][t] += 1;
            if (boundSurvivesBf16(z_hat + corr16 + r_perp_16 * sh.x_perp_r16[t], zb)) acc.surv[@intFromEnum(BoundKind.b5_pca16_l2)][t] += 1;
            if (boundSurvivesBf16(z_hat + corr32 + r_perp_32 * sh.x_perp_r32[t], zb)) acc.surv[@intFromEnum(BoundKind.b6_pca32_l2)][t] += 1;

            const z_q4 = dotSimd2048(&w_q4, xt);
            if (boundSurvivesBf16(z_q4 + r_q4 * sh.x_norm2[t], zb)) acc.surv[@intFromEnum(BoundKind.b7_q4_l2)][t] += 1;
        }
    }
}

pub fn main() !void {
    const pack = getEnv("QWEN4_PROBE_PACK") orelse return error.MissingPack;
    const pack_label = getEnv("QWEN4_PROBE_LABEL") orelse "pack";
    const opts_json = getEnv("QWEN4_PROBE_OPTIONS") orelse "{}";
    const prompt_path = getEnv("QWEN4_PROBE_PROMPT") orelse return error.MissingPrompt;
    const prompt_len = try std.fmt.parseInt(usize, getEnv("QWEN4_PROBE_PROMPT_LEN") orelse "1024", 10);

    const prompt_ids = try readPromptIds(prompt_path, prompt_len);
    defer alloc.free(prompt_ids);
    const ctx_win: u32 = @intCast(prompt_ids.len + N_STEPS + 128);

    var eng = try engine_mod.Engine.openFromDir(alloc, .{
        .model_dir = pack,
        .options_json = opts_json,
        .context_window = ctx_win,
        .max_concurrent = 1,
    });
    defer eng.close();

    var exec = try metal_executor.MetalExecutor.init(
        alloc,
        pack,
        eng.cfg,
        eng.active_route,
        eng.context_window,
        eng.prefill_chunk,
        1,
        0,
        if (eng.ple_ngram) |*nh| nh else null,
        null,
    );
    defer exec.deinit();

    const ple_ptr: ?*const qwen4.ple_hash.NgramHash = if (eng.ple_ngram) |*nh| nh else null;
    const vocab: usize = @intCast(exec.cfg.vocab_size);
    const q2 = exec.weights.lm_head_q2 orelse return error.MissingLmHeadQ2;

    var tel: call_telemetry.CallTelemetry = .{};
    _ = try exec.runForwardStep(0, prompt_ids, .prefill, true, ple_ptr, &tel);
    std.debug.print(
        "[Q2PROBE_PREFILL] pack={s} ctx={d} rt_jit={d}\n",
        .{ pack_label, prompt_ids.len, exec.last_runtime_compile_count },
    );
    const suppress_mask_slice: ?[]const u8 = if (exec.weights.suppressMaskGpuOpt()) |t| t.hostSlice(u8) else null;
    const pf_logits: [*]const f32 = @ptrCast(@alignCast(exec.logitsRowPtr(0, 0) orelse return error.MissingLogits));
    var cur_tok: u32 = argmaxRowF32(pf_logits[0..vocab], suppress_mask_slice).id;

    // Capture exact mix_final `[2048]` BF16 and exact top-1/top-2 GPU logits over 64 real greedy steps.
    var captured_x_bf16 = try alloc.alloc([K_DIM]u16, N_STEPS);
    defer alloc.free(captured_x_bf16);
    var z_best: [N_STEPS]f32 = undefined;
    var z_second: [N_STEPS]f32 = undefined;
    var best_id: [N_STEPS]u32 = undefined;

    for (0..N_STEPS) |s| {
        var top_v: [2]f32 = undefined;
        var top_i: [2]i32 = undefined;
        try decodeStepTopKAndCaptureMixFinal(&exec, cur_tok, ple_ptr, &captured_x_bf16[s], &top_v, &top_i);
        z_best[s] = top_v[0];
        z_second[s] = top_v[1];
        best_id[s] = @intCast(top_i[0]);
        cur_tok = best_id[s];
    }

    const is_h8 = exec.weights.lm_head == .hint8;
    var x_f32: [N_STEPS][K_DIM]f32 = undefined;
    if (is_h8) {
        var rot_arena = try exec.ctx.createArena(2 * 1024 * 1024);
        defer rot_arena.deinit();
        const x_in_t = try rot_arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
        const x_rot_t = try rot_arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
        const src_u16 = x_in_t.hostSlice(u16).?;
        const rot_u16 = x_rot_t.hostSlice(u16).?;
        for (0..N_STEPS) |t| {
            @memcpy(src_u16, &captured_x_bf16[t]);
            var cb = try exec.ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            _ = try qwen4.fc_dispatch.encodeHint8Rot(exec.ctx.dev, exec.fcCache(), &enc, .{
                .x = x_in_t,
                .x_rot = x_rot_t,
            });
            enc.end();
            _ = try cb.commitAndWait();
            for (0..K_DIM) |k| x_f32[t][k] = bf16BitsToF32(rot_u16[k]);
        }
    } else {
        for (0..N_STEPS) |t| {
            for (0..K_DIM) |k| x_f32[t][k] = bf16BitsToF32(captured_x_bf16[t][k]);
        }
    }

    var x_norm2: [N_STEPS]f32 = undefined;
    var x_blk_norm2: [N_STEPS][N_BLK256]f32 = undefined;
    var x_grp_norm2: [N_STEPS][N_GRP64]f32 = undefined;
    var x_grp_norm1: [N_STEPS][N_GRP64]f32 = undefined;
    var gram: [N_STEPS][N_STEPS]f64 = undefined;

    for (0..N_STEPS) |t| {
        var ss: f64 = 0.0;
        for (0..N_BLK256) |b| {
            var bss: f64 = 0.0;
            for (0..4) |jg| {
                const g = b * 4 + jg;
                var gss: f64 = 0.0;
                var gl1: f64 = 0.0;
                for (0..64) |i| {
                    const v = @as(f64, x_f32[t][g * 64 + i]);
                    gss += v * v;
                    gl1 += @abs(v);
                }
                x_grp_norm2[t][g] = @floatCast(@sqrt(gss));
                x_grp_norm1[t][g] = @floatCast(gl1);
                bss += gss;
            }
            x_blk_norm2[t][b] = @floatCast(@sqrt(bss));
            ss += bss;
        }
        x_norm2[t] = @floatCast(@sqrt(ss));
    }

    for (0..N_STEPS) |i| {
        for (i..N_STEPS) |j| {
            const d = @as(f64, dotSimd2048(&x_f32[i], &x_f32[j]));
            gram[i][j] = d;
            gram[j][i] = d;
        }
    }
    var evals: [N_STEPS]f64 = undefined;
    var evecs: [N_STEPS][N_STEPS]f64 = undefined;
    symmetricEigen(N_STEPS, &gram, &evals, &evecs);

    var total_var: f64 = 0.0;
    for (evals) |ev| {
        if (ev > 0.0) total_var += ev;
    }
    var cum1: f64 = 0.0;
    var cum8: f64 = 0.0;
    var cum16: f64 = 0.0;
    var cum32: f64 = 0.0;
    for (0..N_STEPS) |r| {
        const ev = @max(0.0, evals[r]);
        if (r < 1) cum1 += ev;
        if (r < 8) cum8 += ev;
        if (r < 16) cum16 += ev;
        if (r < 32) cum32 += ev;
    }
    std.debug.print(
        "[Q2PROBE_PCA] pack={s} ctx={d} var_r1={d:.4} var_r8={d:.4} var_r16={d:.4} var_r32={d:.4}\n",
        .{ pack_label, prompt_ids.len, cum1 / total_var, cum8 / total_var, cum16 / total_var, cum32 / total_var },
    );

    var pca_u: [PCA_R][K_DIM]f32 = @splat(@splat(0.0));
    for (0..PCA_R) |r| {
        if (evals[r] <= 1e-9) continue;
        var u_acc: [K_DIM]f64 = @splat(0.0);
        for (0..N_STEPS) |t| {
            const c = evecs[t][r];
            for (0..K_DIM) |k| u_acc[k] += c * @as(f64, x_f32[t][k]);
        }
        for (0..r) |prev| {
            var dp: f64 = 0.0;
            for (0..K_DIM) |k| dp += u_acc[k] * @as(f64, pca_u[prev][k]);
            for (0..K_DIM) |k| u_acc[k] -= dp * @as(f64, pca_u[prev][k]);
        }
        var nrm_ss: f64 = 0.0;
        for (0..K_DIM) |k| nrm_ss += u_acc[k] * u_acc[k];
        const inv_nrm = if (nrm_ss > 1e-18) 1.0 / @sqrt(nrm_ss) else 0.0;
        for (0..K_DIM) |k| pca_u[r][k] = @floatCast(u_acc[k] * inv_nrm);
    }

    var x_proj: [N_STEPS][PCA_R]f32 = undefined;
    var x_perp_r1: [N_STEPS]f32 = undefined;
    var x_perp_r16: [N_STEPS]f32 = undefined;
    var x_perp_r32: [N_STEPS]f32 = undefined;
    for (0..N_STEPS) |t| {
        const x_ss = @as(f64, x_norm2[t]) * @as(f64, x_norm2[t]);
        var p_ss: f64 = 0.0;
        for (0..PCA_R) |r| {
            const pj = dotSimd2048(&x_f32[t], &pca_u[r]);
            x_proj[t][r] = pj;
            p_ss += @as(f64, pj) * @as(f64, pj);
            if (r == 0) x_perp_r1[t] = @floatCast(@sqrt(@max(0.0, x_ss - p_ss)));
            if (r == 15) x_perp_r16[t] = @floatCast(@sqrt(@max(0.0, x_ss - p_ss)));
            if (r == 31) x_perp_r32[t] = @floatCast(@sqrt(@max(0.0, x_ss - p_ss)));
        }
    }

    var z_hat_winner: [N_STEPS]f32 = undefined;
    const sh: SharedAnalysis = .{
        .is_hint8 = is_h8,
        .vocab = vocab,
        .suppress_mask = suppress_mask_slice,
        .h8_wq = if (is_h8) exec.weights.lm_head.hint8.w_q.hostSlice(i8).? else &.{},
        .h8_ws = if (is_h8) exec.weights.lm_head.hint8.w_s.hostSlice(f32).? else &.{},
        .q6_wq = if (!is_h8) exec.weights.lm_head.affine.w_q.hostSlice(u32).? else &.{},
        .q6_scales = if (!is_h8) exec.weights.lm_head.affine.scales.hostSlice(u16).? else &.{},
        .q6_biases = if (!is_h8) exec.weights.lm_head.affine.biases.hostSlice(u16).? else &.{},
        .q2_wq = q2.wq_q2.hostSlice(u8).?,
        .q2_ws = q2.ws_q2.hostSlice(u16).?,
        .q2_wb = q2.wb_q2.hostSlice(u16).?,
        .x = &x_f32,
        .x_norm2 = &x_norm2,
        .x_blk_norm2 = &x_blk_norm2,
        .x_grp_norm2 = &x_grp_norm2,
        .x_grp_norm1 = &x_grp_norm1,
        .pca_u = &pca_u,
        .x_proj = &x_proj,
        .x_perp_r1 = &x_perp_r1,
        .x_perp_r16 = &x_perp_r16,
        .x_perp_r32 = &x_perp_r32,
        .z_best = &z_best,
        .best_id = &best_id,
        .z_hat_winner = &z_hat_winner,
    };

    var cos_top1: [N_STEPS]f64 = undefined;
    var margins: [N_STEPS]f64 = undefined;
    var z1_arr: [N_STEPS]f64 = undefined;
    var x_norm_arr: [N_STEPS]f64 = undefined;
    var cpu_match: usize = 0;
    {
        var w_tmp: [K_DIM]f32 = undefined;
        var wh_tmp: [K_DIM]f32 = undefined;
        var ws_tmp: [N_GRP64]f32 = undefined;
        for (0..N_STEPS) |t| {
            const bid: usize = best_id[t];
            dequantExactRow(&sh, bid, &w_tmp);
            dequantQ2Row(&sh, bid, &wh_tmp, &ws_tmp);
            const z_cpu = bf16BitsToF32(qs.f32ToBf16(dotSimd2048(&w_tmp, &x_f32[t])));
            if (z_cpu == z_best[t]) cpu_match += 1;
            z_hat_winner[t] = dotSimd2048(&wh_tmp, &x_f32[t]);
            const wn = @sqrt(@as(f64, dotSimd2048(&w_tmp, &w_tmp)));
            const xn = @as(f64, x_norm2[t]);
            cos_top1[t] = if (wn > 0.0 and xn > 0.0) @as(f64, z_best[t]) / (wn * xn) else 0.0;
            margins[t] = @as(f64, z_best[t]) - @as(f64, z_second[t]);
            z1_arr[t] = @as(f64, z_best[t]);
            x_norm_arr[t] = xn;
        }
    }

    const N_THREADS: usize = 12;
    var accs: [N_THREADS]ThreadAcc = @splat(.{});
    defer {
        for (&accs) |*a| {
            a.w_norms.deinit(alloc);
            a.e_norms.deinit(alloc);
            a.rel_errs.deinit(alloc);
            a.lloyd_rels.deinit(alloc);
            a.q4_rels.deinit(alloc);
            a.q2_errs_sample.deinit(alloc);
        }
    }
    var threads: [N_THREADS]std.Thread = undefined;
    const rows_per = (vocab + N_THREADS - 1) / N_THREADS;
    var spawned: usize = 0;
    for (0..N_THREADS) |ti| {
        const s_row = ti * rows_per;
        const e_row = @min(vocab, s_row + rows_per);
        if (s_row >= e_row) break;
        threads[ti] = try std.Thread.spawn(.{}, analysisWorker, .{ &sh, s_row, e_row, &accs[ti] });
        spawned += 1;
    }
    for (0..spawned) |ti| threads[ti].join();

    var surv_tot: [NUM_BOUNDS][N_STEPS]u32 = @splat(@splat(0));
    var q2_rank: [N_STEPS]u32 = @splat(0);
    var exact_gt_tot: [N_STEPS]u32 = @splat(0);
    var q2_err_max: f64 = 0.0;
    var all_w_norms: std.ArrayList(f64) = .empty;
    defer all_w_norms.deinit(alloc);
    var all_e_norms: std.ArrayList(f64) = .empty;
    defer all_e_norms.deinit(alloc);
    var all_rel: std.ArrayList(f64) = .empty;
    defer all_rel.deinit(alloc);
    var all_lloyd: std.ArrayList(f64) = .empty;
    defer all_lloyd.deinit(alloc);
    var all_q4: std.ArrayList(f64) = .empty;
    defer all_q4.deinit(alloc);
    var all_q2_err: std.ArrayList(f64) = .empty;
    defer all_q2_err.deinit(alloc);

    for (0..spawned) |ti| {
        for (0..NUM_BOUNDS) |bi| {
            for (0..N_STEPS) |t| surv_tot[bi][t] += accs[ti].surv[bi][t];
        }
        for (0..N_STEPS) |t| {
            q2_rank[t] += accs[ti].q2_above_winner[t];
            exact_gt_tot[t] += accs[ti].exact_gt_best[t];
        }
        if (accs[ti].q2_abs_err_max > q2_err_max) q2_err_max = accs[ti].q2_abs_err_max;
        try all_w_norms.appendSlice(alloc, accs[ti].w_norms.items);
        try all_e_norms.appendSlice(alloc, accs[ti].e_norms.items);
        try all_rel.appendSlice(alloc, accs[ti].rel_errs.items);
        try all_lloyd.appendSlice(alloc, accs[ti].lloyd_rels.items);
        try all_q4.appendSlice(alloc, accs[ti].q4_rels.items);
        try all_q2_err.appendSlice(alloc, accs[ti].q2_errs_sample.items);
    }

    std.mem.sort(f64, all_w_norms.items, {}, std.sort.asc(f64));
    std.mem.sort(f64, all_e_norms.items, {}, std.sort.asc(f64));
    std.mem.sort(f64, all_rel.items, {}, std.sort.asc(f64));
    std.mem.sort(f64, all_lloyd.items, {}, std.sort.asc(f64));
    std.mem.sort(f64, all_q4.items, {}, std.sort.asc(f64));
    std.mem.sort(f64, all_q2_err.items, {}, std.sort.asc(f64));
    std.mem.sort(f64, &cos_top1, {}, std.sort.asc(f64));
    std.mem.sort(f64, &margins, {}, std.sort.asc(f64));
    std.mem.sort(f64, &z1_arr, {}, std.sort.asc(f64));
    std.mem.sort(f64, &x_norm_arr, {}, std.sort.asc(f64));

    var rec16: usize = 0;
    var rec32: usize = 0;
    var rec64: usize = 0;
    var rec256: usize = 0;
    var gt_steps: usize = 0;
    for (0..N_STEPS) |t| {
        if (q2_rank[t] <= 16) rec16 += 1;
        if (q2_rank[t] <= 32) rec32 += 1;
        if (q2_rank[t] <= 64) rec64 += 1;
        if (q2_rank[t] <= 256) rec256 += 1;
        if (exact_gt_tot[t] > 0) gt_steps += 1;
    }

    std.debug.print(
        "[Q2PROBE_WEIGHTS] pack={s} vocab={d} k={d} w_norm_p50={d:.4} e_norm_p50={d:.4} rel_err_p10={d:.4} rel_err_p50={d:.4} rel_err_p90={d:.4} rel_err_max={d:.4} lloyd_rel_p50={d:.4} q4_rel_p50={d:.4}\n",
        .{
            pack_label,
            vocab,
            K_DIM,
            pctF64(all_w_norms.items, 0.5),
            pctF64(all_e_norms.items, 0.5),
            pctF64(all_rel.items, 0.1),
            pctF64(all_rel.items, 0.5),
            pctF64(all_rel.items, 0.9),
            pctF64(all_rel.items, 1.0),
            pctF64(all_lloyd.items, 0.5),
            pctF64(all_q4.items, 0.5),
        },
    );
    std.debug.print(
        "[Q2PROBE_ACTS] pack={s} ctx={d} steps={d} x_norm_p50={d:.3} cos_top1_p10={d:.4} cos_top1_p50={d:.4} cos_top1_p90={d:.4} z1_p50={d:.3} margin_p10={d:.3} margin_p50={d:.3} margin_p90={d:.3} q2_err_p50={d:.3} q2_err_p99={d:.3} q2_err_max={d:.3} cpu_match={d}/{d} gt_steps={d} rec16={d}/{d} rec32={d}/{d} rec64={d}/{d} rec256={d}/{d}\n",
        .{
            pack_label,
            prompt_ids.len,
            N_STEPS,
            pctF64(&x_norm_arr, 0.5),
            pctF64(&cos_top1, 0.1),
            pctF64(&cos_top1, 0.5),
            pctF64(&cos_top1, 0.9),
            pctF64(&z1_arr, 0.5),
            pctF64(&margins, 0.1),
            pctF64(&margins, 0.5),
            pctF64(&margins, 0.9),
            pctF64(all_q2_err.items, 0.5),
            pctF64(all_q2_err.items, 0.99),
            q2_err_max,
            cpu_match,
            N_STEPS,
            gt_steps,
            rec16,
            N_STEPS,
            rec32,
            N_STEPS,
            rec64,
            N_STEPS,
            rec256,
            N_STEPS,
        },
    );

    inline for (@typeInfo(BoundKind).@"enum".field_names, @typeInfo(BoundKind).@"enum".field_values) |fld_name, bi| {
        var arr = surv_tot[bi];
        std.mem.sort(u32, &arr, {}, std.sort.asc(u32));
        if (arr[0] == 0 and cpu_match == N_STEPS) return error.InvalidBound;
        var sum_s: u64 = 0;
        var le32: usize = 0;
        var le256: usize = 0;
        var le4k: usize = 0;
        var le32k: usize = 0;
        var le64k: usize = 0;
        for (arr) |sv| {
            sum_s += sv;
            if (sv <= 32) le32 += 1;
            if (sv <= 256) le256 += 1;
            if (sv <= 4096) le4k += 1;
            if (sv <= 32768) le32k += 1;
            if (sv <= 65536) le64k += 1;
        }
        const mean_s = @as(f64, @floatFromInt(sum_s)) / @as(f64, N_STEPS);
        const pct_div = 100.0 / @as(f64, N_STEPS);
        std.debug.print(
            "[Q2PROBE_BOUND] pack={s} ctx={d} bound={s} surv_min={d} surv_p25={d} surv_p50={d} surv_p75={d} surv_max={d} surv_mean={d:.1} mean_vocab_pct={d:.2} pct_le32={d:.1} pct_le256={d:.1} pct_le4k={d:.1} pct_le32k={d:.1} pct_le64k={d:.1}\n",
            .{
                pack_label,
                prompt_ids.len,
                fld_name,
                arr[0],
                pctU32(&arr, 0.25),
                pctU32(&arr, 0.50),
                pctU32(&arr, 0.75),
                arr[N_STEPS - 1],
                mean_s,
                100.0 * mean_s / @as(f64, @floatFromInt(vocab)),
                @as(f64, @floatFromInt(le32)) * pct_div,
                @as(f64, @floatFromInt(le256)) * pct_div,
                @as(f64, @floatFromInt(le4k)) * pct_div,
                @as(f64, @floatFromInt(le32k)) * pct_div,
                @as(f64, @floatFromInt(le64k)) * pct_div,
            },
        );
    }
}
