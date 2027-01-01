// SPDX-License-Identifier: Apache-2.0
//! Issue #1 permanent GPU chunk-size invariance & kernel-path parity regression test:
//! Verifies Qwen4-35B-A3B geometry across every row-count kernel-path boundary
//! (`1`, `<=12`, `13..16`, `17..32`, `33..64`, `>64`: chunks `1, 12, 16, 32, 64, 82, 128` vs
//! `ref_chunk=32`, plus `P=160` `chunk=80` vs `32`) for BOTH HINT8 and HINT4L (both direct
//! chunked prefill and `tail_decode_one` Phase 1A + 1B matching `MetalExecutor.forward`), plus
//! direct kernel A/B isolation with strict 0-ULP bit-exact checks, derived magnitude-relative
//! rounding bounds, and inline chunk-boundary defect-rejection proofs for every `M >= 64` path:
//!   - QuantB256 `.auto` at `M = 64, 81, 82, 128, K = 512` vs tiled `M = 32` (#32 / turbonax#97, 0-ULP)
//!   - Router tie-breaking (planted equal logits -> highest index matching stock MLX 0.33.0, #28 / turbonax#95)
//!   - GDN WY (`encodeWyPrepV6 + encodeWyStateOutV6Dv8`, normal + high-decay `ok_flag==0`,
//!     aligned/tail/multi-chunk `state_in != null`) vs small-M GDN (`conv_out` 0-ULP, `y`/`state_out` derived)
//!   - GDN NormGateQuant (`rps4` `M >= 64` vs `rps1` `M < 64`, `xq` and `xs` 0-ULP)
//!   - PLE V2 (`encodePleGateNormConvAddV2`, with/without deferred write) vs PLE Joined+Conv,
//!     plus multi-chunk `has_prev == true` at `M = 80 > 64` (generic PLE fallback)
//!   - MoE Prefill Router I8 (`M = 64, 81, 82, 128` vs tiled `M = 32`: `inds`, `scores`, `sg_logit` 0-ULP)
//!   - DenseFold vs DenseNarrow across all 5 served Qwen4 projection shapes
//!   - HC Prefill (`M > 64`, with/without deferred write) vs tiled HC Decode L1+L2 (`h_next` 0-ULP)
//!   - Full-Attention Prep + SDPA (`M > 32` QkviSplit vs tiled `M = 32` JoinedPrep; `v` 0-ULP)
//!   - Shared Expert Stage 1 (`L129`, `M = 64, 81, 82, 128` vs tiled `M = 32`: `act_q` and `act_s` 0-ULP)
//!   - HINT8 MoE Coop B256 (256 distinct experts, hot+cold routing, `M = 64, 81, 82, 128` vs tiled `32`: 0-ULP)
//!   - HINT4L MoE Hybrid (256 distinct experts, varied microscales+scales, hot+cold routing,
//!     `M = 64, 81, 82, 128` vs tiled `32` Hybrid and tiled `13..16` Grouped)
//!   - 8-layer HINT8 (exercises `shouldFlushLayerAsync` 2-CB flush after L3 at `M >= 64`)

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");
const turbonax_quant = @import("turbonax_quant");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_hc = @import("turbonax_hc");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const storedRouter = @import("support/stored_router.zig").storedRouter;

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    // Fast LUT-backed fill (64 precomputed values) so multi-million-element tensors init in <1ms in Debug.
    var lut: [64]u16 = undefined;
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (&lut) |*v| {
        const x: f32 = (r.float(f32) * 2.0 - 1.0) * scale;
        v.* = qs.f32ToBf16(x);
    }
    var st: u64 = seed ^ 0x9E3779B97F4A7C15;
    for (dst) |*v| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        v.* = lut[@as(usize, @intCast(st & 63))];
    }
}

fn fillI8(t: qs.Tensor, seed: u64) void {
    // Fast word-at-a-time fill in [-32, 31] (~50x faster than per-byte PRNG in Debug).
    const dst_bytes = std.mem.sliceAsBytes(t.hostSlice(i8).?);
    const words = std.mem.bytesAsSlice(u64, dst_bytes);
    var st: u64 = seed ^ 0xD1B54A32D192ED03;
    for (words) |*w| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        // Keep each byte in 0..63 then subtract 32 -> [-32, 31]
        const masked = st & 0x3F3F3F3F3F3F3F3F;
        w.* = masked -% 0x2020202020202020;
    }
    const tail_off = words.len * 8;
    for (dst_bytes[tail_off..]) |*b| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        b.* = @as(u8, @truncate((st & 63) -% 32));
    }
}

fn fillU8(t: qs.Tensor, seed: u64) void {
    const dst = t.hostSlice(u8).?;
    const words = std.mem.bytesAsSlice(u64, dst);
    var st: u64 = seed ^ 0xA0761D6478BD642F;
    for (words) |*w| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        w.* = st;
    }
    const tail_off = words.len * 8;
    for (dst[tail_off..]) |*b| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        b.* = @truncate(st);
    }
}

fn fillU64MicroscalesVaried(t: qs.Tensor, seed: u64) void {
    // Realistic varied 8-bit microscales in [1, 8] per byte so every 16-element group has a distinct scale.
    const dst = t.hostSlice(u64).?;
    var st: u64 = seed ^ 0x6A09E667F3BCC909;
    for (dst) |*w| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        w.* = (st & 0x0707070707070707) +% 0x0101010101010101;
    }
}

fn fillF32(t: qs.Tensor, val: f32) void {
    @memset(t.hostSlice(f32).?, val);
}

fn fillF32Varied(t: qs.Tensor, seed: u64, base: f32, span: f32) void {
    var lut: [64]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (&lut) |*v| v.* = base + (r.float(f32) * 2.0 - 1.0) * span;
    var st: u64 = seed ^ 0x517CC1B727220A95;
    for (t.hostSlice(f32).?) |*v| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        v.* = lut[@as(usize, @intCast(st & 63))];
    }
}

fn fillBf16Varied(t: qs.Tensor, seed: u64, base: f32, span: f32) void {
    var lut: [64]u16 = undefined;
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (&lut) |*v| v.* = qs.f32ToBf16(base + (r.float(f32) * 2.0 - 1.0) * span);
    var st: u64 = seed ^ 0x94D049BB133111EB;
    for (t.hostSlice(u16).?) |*v| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        v.* = lut[@as(usize, @intCast(st & 63))];
    }
}

fn fillBf16Const(t: qs.Tensor, val: f32) void {
    @memset(t.hostSlice(u16).?, qs.f32ToBf16(val));
}

fn allocH8(a: *qs.Arena, n: i32, k: i32, seed: u64, sc: f32) !qwen4.model_weights.LinearTensor {
    const wq = try a.allocTensor(&.{ n, k }, .int8);
    const ws = try a.allocTensor(&.{ @divExact(k, 256), n }, .float32);
    fillI8(wq, seed);
    fillF32Varied(ws, seed ^ 0x5CA1E, sc, sc * 0.45);
    return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
}

fn copyJoinedH8(dst: qwen4.model_weights.LinearTensor, parts: []const qwen4.model_weights.LinearTensor) void {
    const k: usize = @intCast(dst.hint8.w_q.shape[1]);
    const n_tot: usize = @intCast(dst.hint8.w_q.shape[0]);
    const kb: usize = @intCast(dst.hint8.w_s.shape[0]);
    const dst_q = dst.hint8.w_q.hostSlice(i8).?;
    const dst_s = dst.hint8.w_s.hostSlice(f32).?;
    var n_off: usize = 0;
    for (parts) |p| {
        const pn: usize = @intCast(p.hint8.w_q.shape[0]);
        @memcpy(dst_q[n_off * k .. (n_off + pn) * k], p.hint8.w_q.hostSlice(i8).?);
        const ps = p.hint8.w_s.hostSlice(f32).?;
        for (0..kb) |bi| {
            @memcpy(dst_s[bi * n_tot + n_off .. bi * n_tot + n_off + pn], ps[bi * pn .. (bi + 1) * pn]);
        }
        n_off += pn;
    }
}

fn allocBf(a: *qs.Arena, n: i32, k: i32, seed: u64, sc: f32) !qwen4.model_weights.LinearTensor {
    const w = try a.allocTensor(&.{ n, k }, .bfloat16);
    fillBf16(w.hostSlice(u16).?, seed, sc);
    return .{ .bf16 = w };
}

fn viewAt(t: qs.Tensor, extra_bytes: usize, dims: []const i32, dtype: qs.DType) !qs.Tensor {
    const hp: ?[*]u8 = if (t.hostPtr()) |p| p + extra_bytes else null;
    var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset() + extra_bytes, hp, dims, dtype);
    v.owner = t.owner;
    return v;
}

const BF16_ULP: f32 = 1.0 / 128.0; // 2^-7: 1 ULP for BF16 in [1, 2)
const U_I8: f32 = 1.0 / 127.0; // symmetric INT8 quantization step

fn maxAbsBf16(a: qs.Tensor, b: qs.Tensor) f32 {
    const as = a.hostSlice(u16).?;
    const bs = b.hostSlice(u16).?;
    var m: f32 = 0.0;
    for (as, bs) |av, bv| {
        const d = @abs(qs.bf16ToF32(av) - qs.bf16ToF32(bv));
        if (std.math.isNan(d) or std.math.isInf(d)) return d;
        if (d > m) m = d;
    }
    return m;
}

fn maxMagBf16(t: qs.Tensor) f32 {
    var m: f32 = 0.0;
    for (t.hostSlice(u16).?) |v| {
        const a = @abs(qs.bf16ToF32(v));
        if (a > m) m = a;
    }
    return m;
}

fn maxAbsF32(a: []const f32, b: []const f32) f32 {
    var m: f32 = 0.0;
    for (a, b) |av, bv| {
        const d = @abs(av - bv);
        if (std.math.isNan(d) or std.math.isInf(d)) return d;
        if (d > m) m = d;
    }
    return m;
}

fn expectBitExactBf16(label: []const u8, a: qs.Tensor, b: qs.Tensor) !void {
    const as = a.hostSlice(u16).?;
    const bs = b.hostSlice(u16).?;
    if (as.len != bs.len) return error.LengthMismatch;
    var mismatches: usize = 0;
    var max_abs: f32 = 0.0;
    for (as, bs) |av, bv| {
        if (av != bv) {
            mismatches += 1;
            const d = @abs(qs.bf16ToF32(av) - qs.bf16ToF32(bv));
            if (d > max_abs) max_abs = d;
        }
    }
    if (mismatches != 0) {
        std.debug.print("FAIL bit-exact BF16 [{s}]: mismatches={d}/{d} max_abs={d:.6}\n", .{ label, mismatches, as.len, max_abs });
        return error.NotBitExact;
    }
}

fn expectBitExactI8(label: []const u8, a: qs.Tensor, b: qs.Tensor) !void {
    const as = a.hostSlice(i8).?;
    const bs = b.hostSlice(i8).?;
    if (as.len != bs.len) return error.LengthMismatch;
    var mismatches: usize = 0;
    var max_dq: i32 = 0;
    for (as, bs) |av, bv| {
        if (av != bv) {
            mismatches += 1;
            const d: i32 = @intCast(@abs(@as(i32, av) - @as(i32, bv)));
            if (d > max_dq) max_dq = d;
        }
    }
    if (mismatches != 0) {
        std.debug.print("FAIL bit-exact I8 [{s}]: mismatches={d}/{d} max_dq={d}\n", .{ label, mismatches, as.len, max_dq });
        return error.NotBitExact;
    }
}

fn expectBitExactU32(label: []const u8, a: []const u32, b: []const u32) !void {
    if (a.len != b.len) return error.LengthMismatch;
    var mismatches: usize = 0;
    for (a, b) |av, bv| {
        if (av != bv) mismatches += 1;
    }
    if (mismatches != 0) {
        std.debug.print("FAIL bit-exact U32 [{s}]: mismatches={d}/{d}\n", .{ label, mismatches, a.len });
        return error.NotBitExact;
    }
}

fn expectBitExactF32(label: []const u8, a: []const f32, b: []const f32) !void {
    if (a.len != b.len) return error.LengthMismatch;
    var mismatches: usize = 0;
    var max_abs: f32 = 0.0;
    for (a, b) |av, bv| {
        if (@as(u32, @bitCast(av)) != @as(u32, @bitCast(bv))) {
            mismatches += 1;
            const d = @abs(av - bv);
            if (d > max_abs) max_abs = d;
        }
    }
    if (mismatches != 0) {
        std.debug.print("FAIL bit-exact F32 [{s}]: mismatches={d}/{d} max_abs={d:.6}\n", .{ label, mismatches, a.len, max_abs });
        return error.NotBitExact;
    }
}

fn expectDefectRejected(label: []const u8, defect_abs: f32, bound: f32, min_ratio: f32) !void {
    const ratio = defect_abs / @max(bound, 1e-9);
    std.debug.print("defect_reject[{s}]: defect_max_abs={d:.6} bound={d:.6} ratio={d:.1}x\n", .{ label, defect_abs, bound, ratio });
    if (!(defect_abs > bound * min_ratio)) return error.BoundTooLooseToRejectDefect;
}

fn argmaxSlice(vals: []const f32) struct { idx: usize, val: f32 } {
    var best_i: usize = 0;
    var best_v: f32 = vals[0];
    for (vals[1..], 1..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return .{ .idx = best_i, .val = best_v };
}

fn expectClose(label: []const u8, max_abs: f32, tol: f32, top_match: bool) !void {
    if (std.math.isNan(max_abs) or std.math.isInf(max_abs)) {
        std.debug.print("FAIL issue1[{s}]: max_abs={d:.6} tol={d:.4} top_match={}\n", .{ label, max_abs, tol, top_match });
        return error.DiffNonFinite;
    }
    if (max_abs < tol and top_match) return;
    std.debug.print("FAIL issue1[{s}]: max_abs={d:.6} tol={d:.4} top_match={}\n", .{ label, max_abs, tol, top_match });
    if (max_abs >= 10.0) return if (top_match) error.DiffGe10_TopSame else error.DiffGe10_TopDiff;
    if (max_abs >= 1.0) return if (top_match) error.DiffGe1_TopSame else error.DiffGe1_TopDiff;
    if (max_abs >= 0.25) return if (top_match) error.DiffGe0_25_TopSame else error.DiffGe0_25_TopDiff;
    return if (top_match) error.DiffOverTol_TopSame else error.DiffOverTol_TopDiff;
}

fn makeHc(a: *qs.Arena, with_inj: bool, seed: u64) !qwen4.model_weights.HcTensorBlock {
    const norm = try a.allocTensor(&.{ 4, 2048 }, .bfloat16);
    fillBf16Varied(norm, seed + 99, 1.0, 0.35);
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

// =============================================================================
// 1. Direct Kernel A/B Suite (GDN WY, GDN NGQ, PLE V2, DenseFold, HC, Router)
// =============================================================================

fn runGdnWyCheck(ctx: *qs.Context, m_tot: i32, chunk_wy: i32, alog_val: f32) !void {
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const qkvz = try arena.allocTensor(&.{ m_tot, 12288 }, .bfloat16);
    const ab = try arena.allocTensor(&.{ m_tot, 64 }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{32}, .float32);
    const dt_bias = try arena.allocTensor(&.{32}, .bfloat16);
    const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
    fillBf16(qkvz.hostSlice(u16).?, 0xA101, 0.4);
    fillBf16(ab.hostSlice(u16).?, 0xA102, 0.6);
    fillBf16(conv_w.hostSlice(u16).?, 0xA103, 0.25);
    fillF32Varied(a_log, 0xA104, alog_val, 0.35);
    fillBf16Varied(dt_bias, 0xA105, 0.1, 0.4);
    fillBf16Const(q_sc, 1.0 / 128.0);
    fillBf16Const(k_sc, 1.0 / @sqrt(128.0));

    // Reference: small-M GDN in chunks of 32 (encodeGdnConvQkNorm + encodeGdnDecayBetaLinear + encodeGdnStock)
    const y_ref = try arena.allocTensor(&.{ 1, m_tot, 32, 128 }, .bfloat16);
    const st_ref = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
    const cv_ref = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
    @memset(st_ref.hostSlice(u16).?, 0);
    @memset(cv_ref.hostSlice(u16).?, 0);
    const q_t = try arena.allocTensor(&.{ 1, 32, 16, 128 }, .bfloat16);
    const k_t = try arena.allocTensor(&.{ 1, 32, 16, 128 }, .bfloat16);
    const v_t = try arena.allocTensor(&.{ 1, 32, 32, 128 }, .bfloat16);
    const g_t = try arena.allocTensor(&.{ 1, 32, 32 }, .float32);
    const b_t = try arena.allocTensor(&.{ 1, 32, 32 }, .float32);

    // Test: GDN WY in chunks of `chunk_wy` (>=64 uses WY; trailing <64 uses small-M)
    const y_wy = try arena.allocTensor(&.{ 1, m_tot, 32, 128 }, .bfloat16);
    const st_wy_a = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
    const st_wy_b = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
    const cv_wy_a = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
    const cv_wy_b = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
    @memset(st_wy_a.hostSlice(u16).?, 0);
    @memset(st_wy_b.hostSlice(u16).?, 0);
    @memset(cv_wy_a.hostSlice(u16).?, 0);
    @memset(cv_wy_b.hostSlice(u16).?, 0);

    const max_nc: i32 = @divTrunc(chunk_wy + 63, 64);
    const wy_w = try arena.allocTensor(&.{ 1, 32, max_nc, 64, 128 }, .bfloat16);
    const wy_u = try arena.allocTensor(&.{ 1, 32, max_nc, 64, 128 }, .bfloat16);
    const wy_a = try arena.allocTensor(&.{ 1, 32, max_nc, 64, 64 }, .bfloat16);
    const wy_gc = try arena.allocTensor(&.{ 1, 32, max_nc, 64 }, .float32);
    const wy_q = try arena.allocTensor(&.{ 1, max_nc * 64, 16, 128 }, .bfloat16);
    const wy_k = try arena.allocTensor(&.{ 1, max_nc * 64, 16, 128 }, .bfloat16);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();

    // Run ref in chunks of 32
    var row: i32 = 0;
    while (row < m_tot) {
        const bm: i32 = @min(32, m_tot - row);
        const ru: usize = @intCast(row);
        const qkvz_sl = try viewAt(qkvz, ru * 12288 * 2, &.{ bm, 12288 }, .bfloat16);
        const ab_sl = try viewAt(ab, ru * 64 * 2, &.{ bm, 64 }, .bfloat16);
        const y_sl = try viewAt(y_ref, ru * 4096 * 2, &.{ 1, bm, 32, 128 }, .bfloat16);
        const q_sl = try viewAt(q_t, 0, &.{ 1, bm, 16, 128 }, .bfloat16);
        const k_sl = try viewAt(k_t, 0, &.{ 1, bm, 16, 128 }, .bfloat16);
        const v_sl = try viewAt(v_t, 0, &.{ 1, bm, 32, 128 }, .bfloat16);
        const g_sl = try viewAt(g_t, 0, &.{ 1, bm, 32 }, .float32);
        const b_sl = try viewAt(b_t, 0, &.{ 1, bm, 32 }, .float32);
        _ = try qwen4_model.dispatch.encodeGdnConvQkNorm(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv_in = qkvz_sl,
            .conv_w = conv_w,
            .conv_state_io = cv_ref,
            .q_out = q_sl,
            .k_out = k_sl,
            .v_out = v_sl,
            .m_rows = @intCast(bm),
            .hk = 16,
            .hv = 32,
            .dk = 128,
            .conv_k = 4,
            .eps = 1e-6,
            .qkv_stride = 12288,
        });
        _ = try qwen4_model.dispatch.encodeGdnDecayBetaLinear(ctx.dev, &ctx.pipelines, &enc, .{
            .a_in = ab_sl,
            .b_in = ab_sl,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .g_out = g_sl,
            .beta_out = b_sl,
            .m_rows = @intCast(bm),
            .hv = 32,
            .a_stride = 64,
            .b_stride = 64,
            .b_off = 32,
        });
        enc.memoryBarrierBuffers();
        _ = try qwen4_model.dispatch.encodeGdnStock(ctx.dev, &ctx.pipelines, &enc, .{
            .q_in = q_sl,
            .k_in = k_sl,
            .v_in = v_sl,
            .g_in = g_sl,
            .beta_in = b_sl,
            .state_io = st_ref,
            .y_out = y_sl,
            .m_rows = @intCast(bm),
            .hk = 16,
            .hv = 32,
        });
        enc.memoryBarrierBuffers();
        row += bm;
    }

    // Run WY in chunks of chunk_wy
    var st_cur = st_wy_a;
    var st_alt = st_wy_b;
    var cv_cur = cv_wy_a;
    var cv_alt = cv_wy_b;
    row = 0;
    while (row < m_tot) {
        const bm: i32 = @min(chunk_wy, m_tot - row);
        const ru: usize = @intCast(row);
        const y_sl = try viewAt(y_wy, ru * 4096 * 2, &.{ 1, bm, 32, 128 }, .bfloat16);
        if (bm >= 64) {
            const nc: i32 = @divTrunc(bm + 63, 64);
            const qkvz_3d = try viewAt(qkvz, ru * 12288 * 2, &.{ 1, bm, 12288 }, .bfloat16);
            const ab_3d = try viewAt(ab, ru * 64 * 2, &.{ 1, bm, 64 }, .bfloat16);
            const cv_in: ?qs.Tensor = if (row > 0) try viewAt(cv_cur, 0, &.{ 1, 3, 8192 }, .bfloat16) else null;
            const cv_out = try viewAt(cv_alt, 0, &.{ 1, 3, 8192 }, .bfloat16);
            const w_v = try viewAt(wy_w, 0, &.{ 1, 32, nc, 64, 128 }, .bfloat16);
            const u_v = try viewAt(wy_u, 0, &.{ 1, 32, nc, 64, 128 }, .bfloat16);
            const a_v = try viewAt(wy_a, 0, &.{ 1, 32, nc, 64, 64 }, .bfloat16);
            const gc_v = try viewAt(wy_gc, 0, &.{ 1, 32, nc, 64 }, .float32);
            const q_v = try viewAt(wy_q, 0, &.{ 1, nc * 64, 16, 128 }, .bfloat16);
            const k_v = try viewAt(wy_k, 0, &.{ 1, nc * 64, 16, 128 }, .bfloat16);
            _ = try turbonax_gdn.encodeWyPrepV6(ctx.dev, &ctx.pipelines, &enc, .{
                .qkv = qkvz_3d,
                .conv_state = cv_in,
                .conv_w = conv_w,
                .a_in = ab_3d,
                .b_in = ab_3d,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .w = w_v,
                .u = u_v,
                .a = a_v,
                .g_cum = gc_v,
                .q_out = q_v,
                .k_out = k_v,
                .conv_out = cv_out,
            });
            enc.memoryBarrierBuffers();
            _ = try turbonax_gdn.encodeWyStateOutV6Dv8(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_v,
                .k = k_v,
                .w = w_v,
                .u = u_v,
                .a = a_v,
                .g_cum = gc_v,
                .state_in = if (row > 0) st_cur else null,
                .y = y_sl,
                .state_out = st_alt,
            });
            enc.memoryBarrierBuffers();
            std.mem.swap(qs.Tensor, &st_cur, &st_alt);
            std.mem.swap(qs.Tensor, &cv_cur, &cv_alt);
        } else {
            const qkvz_sl = try viewAt(qkvz, ru * 12288 * 2, &.{ bm, 12288 }, .bfloat16);
            const ab_sl = try viewAt(ab, ru * 64 * 2, &.{ bm, 64 }, .bfloat16);
            const q_sl = try viewAt(q_t, 0, &.{ 1, bm, 16, 128 }, .bfloat16);
            const k_sl = try viewAt(k_t, 0, &.{ 1, bm, 16, 128 }, .bfloat16);
            const v_sl = try viewAt(v_t, 0, &.{ 1, bm, 32, 128 }, .bfloat16);
            const g_sl = try viewAt(g_t, 0, &.{ 1, bm, 32 }, .float32);
            const b_sl = try viewAt(b_t, 0, &.{ 1, bm, 32 }, .float32);
            _ = try qwen4_model.dispatch.encodeGdnConvQkNorm(ctx.dev, &ctx.pipelines, &enc, .{
                .qkv_in = qkvz_sl,
                .conv_w = conv_w,
                .conv_state_io = cv_cur,
                .q_out = q_sl,
                .k_out = k_sl,
                .v_out = v_sl,
                .m_rows = @intCast(bm),
                .hk = 16,
                .hv = 32,
                .dk = 128,
                .conv_k = 4,
                .eps = 1e-6,
                .qkv_stride = 12288,
            });
            _ = try qwen4_model.dispatch.encodeGdnDecayBetaLinear(ctx.dev, &ctx.pipelines, &enc, .{
                .a_in = ab_sl,
                .b_in = ab_sl,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .g_out = g_sl,
                .beta_out = b_sl,
                .m_rows = @intCast(bm),
                .hv = 32,
                .a_stride = 64,
                .b_stride = 64,
                .b_off = 32,
            });
            enc.memoryBarrierBuffers();
            _ = try qwen4_model.dispatch.encodeGdnStock(ctx.dev, &ctx.pipelines, &enc, .{
                .q_in = q_sl,
                .k_in = k_sl,
                .v_in = v_sl,
                .g_in = g_sl,
                .beta_in = b_sl,
                .state_io = st_cur,
                .y_out = y_sl,
                .m_rows = @intCast(bm),
                .hk = 16,
                .hv = 32,
            });
            enc.memoryBarrierBuffers();
        }
        row += bm;
    }

    enc.end();
    _ = try cb.commitAndWait();

    // Strict bit-exact 0-ULP check on conv_out (identical causal 4-tap BF16 conv shift register).
    var lbl_cv: [64]u8 = undefined;
    const s_cv = std.fmt.bufPrint(&lbl_cv, "GDN_WY_CONV M={d} c={d}", .{ m_tot, chunk_wy }) catch "GDN_WY_CONV";
    try expectBitExactBf16(s_cv, cv_cur, cv_ref);

    // Derived relative bounds for `y` and `state_out`:
    // Chunk-64 WY re-associates intra-chunk updates via Gram matrix A = I + tril(beta * K K^T)
    // in BF16/FP32 block algebra vs sequential token-by-token recurrence in encodeGdnStock,
    // yielding <= 2 BF16 ULPs of peak reference magnitude.
    const dy = maxAbsBf16(y_wy, y_ref);
    const ds = maxAbsBf16(st_cur, st_ref);
    const mag_y = @max(maxMagBf16(y_ref), 1e-3);
    const mag_s = @max(maxMagBf16(st_ref), 1e-3);
    const bound_y = 2.0 * BF16_ULP * mag_y;
    // Across 2 chunk-64 WY state updates (`ok_flag==0` high-decay path), state accumulation
    // can differ by up to ~2.5 BF16 ULPs of peak state magnitude; bound at 4 BF16 ULPs.
    const bound_s = 4.0 * BF16_ULP * mag_s;
    var lbl_y: [96]u8 = undefined;
    const s_y = std.fmt.bufPrint(&lbl_y, "GDN_WY_Y M={d} c={d} (mag={d:.4})", .{ m_tot, chunk_wy, mag_y }) catch "GDN_WY_Y";
    try expectClose(s_y, dy, bound_y, true);
    var lbl_s: [96]u8 = undefined;
    const s_s = std.fmt.bufPrint(&lbl_s, "GDN_WY_ST M={d} c={d} (mag={d:.4})", .{ m_tot, chunk_wy, mag_s }) catch "GDN_WY_ST";
    try expectClose(s_s, ds, bound_s, true);

    // Inline chunk-boundary defect-rejection proof (once, on M=128 c=64 normal decay):
    // Dropping carried `state_in` on chunk 2 (`state_in = null`) must exceed bound_y by >10x.
    if (m_tot == 128 and chunk_wy == 64 and alog_val < 0.0) {
        const y_bug = try arena.allocTensor(&.{ 1, 128, 32, 128 }, .bfloat16);
        const st_bug = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        var cb_b = try ctx.beginCommandBuffer(false);
        defer cb_b.release();
        var enc_b = try cb_b.beginComputeConcurrent();
        for ([_]i32{ 0, 64 }) |r0| {
            const ru: usize = @intCast(r0);
            const qkvz_3d = try viewAt(qkvz, ru * 12288 * 2, &.{ 1, 64, 12288 }, .bfloat16);
            const ab_3d = try viewAt(ab, ru * 64 * 2, &.{ 1, 64, 64 }, .bfloat16);
            const cv_in: ?qs.Tensor = if (r0 > 0) try viewAt(cv_wy_b, 0, &.{ 1, 3, 8192 }, .bfloat16) else null;
            const cv_out = try viewAt(if (r0 == 0) cv_wy_b else cv_wy_a, 0, &.{ 1, 3, 8192 }, .bfloat16);
            _ = try turbonax_gdn.encodeWyPrepV6(ctx.dev, &ctx.pipelines, &enc_b, .{
                .qkv = qkvz_3d,
                .conv_state = cv_in,
                .conv_w = conv_w,
                .a_in = ab_3d,
                .b_in = ab_3d,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .w = try viewAt(wy_w, 0, &.{ 1, 32, 1, 64, 128 }, .bfloat16),
                .u = try viewAt(wy_u, 0, &.{ 1, 32, 1, 64, 128 }, .bfloat16),
                .a = try viewAt(wy_a, 0, &.{ 1, 32, 1, 64, 64 }, .bfloat16),
                .g_cum = try viewAt(wy_gc, 0, &.{ 1, 32, 1, 64 }, .float32),
                .q_out = try viewAt(wy_q, 0, &.{ 1, 64, 16, 128 }, .bfloat16),
                .k_out = try viewAt(wy_k, 0, &.{ 1, 64, 16, 128 }, .bfloat16),
                .conv_out = cv_out,
            });
            enc_b.memoryBarrierBuffers();
            // Intentional defect: `state_in = null` even on chunk 2 (`r0 == 64`).
            _ = try turbonax_gdn.encodeWyStateOutV6Dv8(ctx.dev, &ctx.pipelines, &enc_b, .{
                .q = try viewAt(wy_q, 0, &.{ 1, 64, 16, 128 }, .bfloat16),
                .k = try viewAt(wy_k, 0, &.{ 1, 64, 16, 128 }, .bfloat16),
                .w = try viewAt(wy_w, 0, &.{ 1, 32, 1, 64, 128 }, .bfloat16),
                .u = try viewAt(wy_u, 0, &.{ 1, 32, 1, 64, 128 }, .bfloat16),
                .a = try viewAt(wy_a, 0, &.{ 1, 32, 1, 64, 64 }, .bfloat16),
                .g_cum = try viewAt(wy_gc, 0, &.{ 1, 32, 1, 64 }, .float32),
                .state_in = null,
                .y = try viewAt(y_bug, ru * 4096 * 2, &.{ 1, 64, 32, 128 }, .bfloat16),
                .state_out = st_bug,
            });
            enc_b.memoryBarrierBuffers();
        }
        enc_b.end();
        _ = try cb_b.commitAndWait();
        try expectDefectRejected("GDN_WY_drop_state_in", maxAbsBf16(y_bug, y_ref), bound_y, 10.0);
    }
}

fn runGdnNgqCheck(ctx: *qs.Context, m_tot: i32) !void {
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const y = try arena.allocTensor(&.{ 1, m_tot, 32, 128 }, .bfloat16);
    const z_buf = try arena.allocTensor(&.{ m_tot, 12288 }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
    fillBf16(y.hostSlice(u16).?, 0xA201, 0.5);
    fillBf16(z_buf.hostSlice(u16).?, 0xA202, 0.5);
    fillBf16Varied(norm_w, 0xA203, 1.0, 0.35);

    const xq_big = try arena.allocTensor(&.{ m_tot, 4096 }, .int8);
    const xs_big = try arena.allocTensor(&.{ 16, m_tot }, .float32);
    const xq_ref = try arena.allocTensor(&.{ m_tot, 4096 }, .int8);
    const xs_ref_t = try arena.allocTensor(&.{ 16, 32 }, .float32);
    var xs_ref_all: [16 * 128]f32 = @splat(0.0);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    _ = try turbonax_gdn.encodeNormGateUnifiedQuant(ctx.dev, &ctx.pipelines, &enc, .{
        .y_in = y,
        .z_buf = z_buf,
        .norm_w = norm_w,
        .xq_out = xq_big,
        .xs_out = xs_big,
        .z_off = 8192,
        .eps = 1e-6,
    });
    enc.end();
    _ = try cb.commitAndWait();

    const mu: usize = @intCast(m_tot);
    var row: i32 = 0;
    while (row < m_tot) {
        const bm: i32 = @min(32, m_tot - row);
        const ru: usize = @intCast(row);
        const bmu: usize = @intCast(bm);
        var cb_t = try ctx.beginCommandBuffer(false);
        defer cb_t.release();
        var enc_t = try cb_t.beginComputeConcurrent();
        const y_sl = try viewAt(y, ru * 4096 * 2, &.{ 1, bm, 32, 128 }, .bfloat16);
        const z_sl = try viewAt(z_buf, ru * 12288 * 2, &.{ bm, 12288 }, .bfloat16);
        const xq_sl = try viewAt(xq_ref, ru * 4096, &.{ bm, 4096 }, .int8);
        const xs_sl = try viewAt(xs_ref_t, 0, &.{ 16, bm }, .float32);
        _ = try turbonax_gdn.encodeNormGateUnifiedQuant(ctx.dev, &ctx.pipelines, &enc_t, .{
            .y_in = y_sl,
            .z_buf = z_sl,
            .norm_w = norm_w,
            .xq_out = xq_sl,
            .xs_out = xs_sl,
            .z_off = 8192,
            .eps = 1e-6,
        });
        enc_t.end();
        _ = try cb_t.commitAndWait();
        const src_s = xs_sl.hostSlice(f32).?;
        for (0..16) |bi| {
            @memcpy(xs_ref_all[bi * mu + ru .. bi * mu + ru + bmu], src_s[bi * bmu .. (bi + 1) * bmu]);
        }
        row += bm;
    }

    // Strict 0-ULP bit-exact check on both `xq` (i8) and `xs` (f32) across rps4 (M>=64) vs rps1 (M<64).
    var lbl_q: [64]u8 = undefined;
    const s_q = std.fmt.bufPrint(&lbl_q, "GDN_NGQ_XQ M={d}", .{m_tot}) catch "GDN_NGQ_XQ";
    try expectBitExactI8(s_q, xq_big, xq_ref);
    var lbl_s: [64]u8 = undefined;
    const s_s = std.fmt.bufPrint(&lbl_s, "GDN_NGQ_XS M={d}", .{m_tot}) catch "GDN_NGQ_XS";
    try expectBitExactF32(s_s, xs_big.hostSlice(f32).?, xs_ref_all[0 .. 16 * mu]);
}

fn runPleV2Check(ctx: *qs.Context, m_tot: i32, with_write: bool) !void {
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const j_out = try arena.allocTensor(&.{ m_tot, 10240 }, .bfloat16);
    const stream_in = try arena.allocTensor(&.{ m_tot, 4, 2048 }, .bfloat16);
    const prev_out = try arena.allocTensor(&.{ m_tot, 2048 }, .bfloat16);
    const prev_inj = try arena.allocTensor(&.{ m_tot, 4 }, .bfloat16);
    const nk = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const nq = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const nc = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const cw = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    fillBf16(j_out.hostSlice(u16).?, 0xA301, 0.4);
    fillBf16(stream_in.hostSlice(u16).?, 0xA302, 0.4);
    fillBf16(prev_out.hostSlice(u16).?, 0xA303, 0.3);
    fillBf16(prev_inj.hostSlice(u16).?, 0xA304, 0.5);
    fillBf16Varied(nk, 0xA310, 1.0, 0.35);
    fillBf16Varied(nq, 0xA311, 1.0, 0.35);
    fillBf16Varied(nc, 0xA312, 1.0, 0.35);
    fillBf16(cw.hostSlice(u16).?, 0xA305, 0.2);

    const out_v2 = try arena.allocTensor(&.{ m_tot, 4, 2048 }, .bfloat16);
    const st_v2 = try arena.allocTensor(&.{ 1, 9, 8192 }, .bfloat16);

    const stream_ref_in = try arena.allocTensor(&.{ m_tot, 4, 2048 }, .bfloat16);
    const out_ref = try arena.allocTensor(&.{ m_tot, 4, 2048 }, .bfloat16);
    const st_ref_a = try arena.allocTensor(&.{ 1, 9, 8192 }, .bfloat16);
    const st_ref_b = try arena.allocTensor(&.{ 1, 9, 8192 }, .bfloat16);
    const gv_t = try arena.allocTensor(&.{ 32, 4, 2048 }, .bfloat16);
    const gvn_t = try arena.allocTensor(&.{ 32, 4, 2048 }, .bfloat16);
    const add4_t = try arena.allocTensor(&.{ m_tot, 4, 2048 }, .bfloat16);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();

    // V2 single launch
    _ = try turbonax_hc.encodePleGateNormConvAddV2(ctx.dev, &ctx.pipelines, &enc, .{
        .j_out = j_out,
        .stream_in = stream_in,
        .norm_key = nk,
        .norm_query = nq,
        .norm_conv = nc,
        .conv_w = cw,
        .prev_out = if (with_write) prev_out else null,
        .prev_inj = if (with_write) prev_inj else null,
        .out = out_v2,
        .new_state = st_v2,
        .eps = 1e-6,
    });
    enc.memoryBarrierBuffers();

    // Ref: optional HC write + tiled M=32 Joined+DilatedConvAdd
    const ref_src = if (with_write) blk_w: {
        try qwen4.routes.forward_dataflow.encodeHcWrite(ctx.dev, &ctx.pipelines, &enc, stream_in, prev_out, prev_inj, stream_ref_in, add4_t);
        break :blk_w stream_ref_in;
    } else stream_in;

    var st_cur = st_ref_a;
    var st_nxt = st_ref_b;
    var row: i32 = 0;
    while (row < m_tot) {
        const bm: i32 = @min(32, m_tot - row);
        const ru: usize = @intCast(row);
        const j_sl = try viewAt(j_out, ru * 10240 * 2, &.{ bm, 10240 }, .bfloat16);
        const s_sl = try viewAt(ref_src, ru * 8192 * 2, &.{ bm, 4, 2048 }, .bfloat16);
        const o_sl = try viewAt(out_ref, ru * 8192 * 2, &.{ bm, 4, 2048 }, .bfloat16);
        const gv_sl = try viewAt(gv_t, 0, &.{ bm, 4, 2048 }, .bfloat16);
        const gvn_sl = try viewAt(gvn_t, 0, &.{ bm, 4, 2048 }, .bfloat16);
        _ = try turbonax_hc.encodePleGateNormJoined(ctx.dev, &ctx.pipelines, &enc, .{
            .j_out = j_sl,
            .stream_in = s_sl,
            .norm_key = nk,
            .norm_query = nq,
            .norm_conv = nc,
            .gv = gv_sl,
            .gvn = gvn_sl,
            .eps = 1e-6,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_hc.encodePleDilatedConvAdd(ctx.dev, &ctx.pipelines, &enc, .{
            .prev_state = if (row > 0) st_cur else null,
            .gvn = gvn_sl,
            .gv = gv_sl,
            .stream_in = s_sl,
            .conv_w = cw,
            .out = o_sl,
            .new_state = st_nxt,
        });
        enc.memoryBarrierBuffers();
        std.mem.swap(qs.Tensor, &st_cur, &st_nxt);
        row += bm;
    }
    enc.end();
    _ = try cb.commitAndWait();

    // Derived relative bounds for PLE V2:
    // encodePleGateNormConvAddV2 keeps stream_in/gv/gvn in FP32 registers across the fused stages,
    // whereas the 3-dispatch tiled path rounds stream_in, gv, and gvn through BF16 memory between
    // kernels (up to ~3 BF16 ULPs of peak magnitude).
    const do = maxAbsBf16(out_v2, out_ref);
    const ds = maxAbsBf16(st_v2, st_cur);
    const mag_o = @max(maxMagBf16(out_ref), 1e-3);
    const mag_s = @max(maxMagBf16(st_cur), 1e-3);
    const bound_o = 4.0 * BF16_ULP * mag_o;
    const bound_s = 4.0 * BF16_ULP * mag_s;
    var lbl_o: [96]u8 = undefined;
    const s_o = std.fmt.bufPrint(&lbl_o, "PLE_V2_OUT M={d} w={} (mag={d:.3})", .{ m_tot, with_write, mag_o }) catch "PLE_V2_OUT";
    try expectClose(s_o, do, bound_o, true);
    var lbl_s: [96]u8 = undefined;
    const s_s = std.fmt.bufPrint(&lbl_s, "PLE_V2_ST M={d} w={} (mag={d:.3})", .{ m_tot, with_write, mag_s }) catch "PLE_V2_ST";
    try expectClose(s_s, ds, bound_s, true);

    // Inline chunk-boundary defect-rejection proof (once, on M=128 w=true):
    // Dropping carried `prev_state` across chunk boundary (`prev_state = null` on chunk 2)
    // must exceed bound_o by >5x.
    if (m_tot == 128 and with_write) {
        const out_bug = try arena.allocTensor(&.{ 128, 4, 2048 }, .bfloat16);
        var cb_b = try ctx.beginCommandBuffer(false);
        defer cb_b.release();
        var enc_b = try cb_b.beginComputeConcurrent();
        var rb: i32 = 0;
        while (rb < 128) : (rb += 32) {
            const ru: usize = @intCast(rb);
            const j_sl = try viewAt(j_out, ru * 10240 * 2, &.{ 32, 10240 }, .bfloat16);
            const s_sl = try viewAt(ref_src, ru * 8192 * 2, &.{ 32, 4, 2048 }, .bfloat16);
            const o_sl = try viewAt(out_bug, ru * 8192 * 2, &.{ 32, 4, 2048 }, .bfloat16);
            _ = try turbonax_hc.encodePleGateNormJoined(ctx.dev, &ctx.pipelines, &enc_b, .{
                .j_out = j_sl,
                .stream_in = s_sl,
                .norm_key = nk,
                .norm_query = nq,
                .norm_conv = nc,
                .gv = gv_t,
                .gvn = gvn_t,
                .eps = 1e-6,
            });
            enc_b.memoryBarrierBuffers();
            // Intentional defect: `prev_state = null` on every chunk (ignores has_prev).
            _ = try turbonax_hc.encodePleDilatedConvAdd(ctx.dev, &ctx.pipelines, &enc_b, .{
                .prev_state = null,
                .gvn = gvn_t,
                .gv = gv_t,
                .stream_in = s_sl,
                .conv_w = cw,
                .out = o_sl,
                .new_state = st_nxt,
            });
            enc_b.memoryBarrierBuffers();
        }
        enc_b.end();
        _ = try cb_b.commitAndWait();
        try expectDefectRejected("PLE_drop_prev_state", maxAbsBf16(out_bug, out_ref), bound_o, 5.0);
    }
}

fn runDenseFoldCheck(ctx: *qs.Context, n_out: i32, k_in: i32, m_tot: i32) !void {
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ m_tot, k_in }, .bfloat16);
    fillBf16(x_all.hostSlice(u16).?, 0xD101, 0.5);
    const w = try allocH8(&arena, n_out, k_in, 0xD102, 0.0025);
    const y_fold = try arena.allocTensor(&.{ m_tot, n_out }, .bfloat16);
    const y_ref = try arena.allocTensor(&.{ m_tot, n_out }, .bfloat16);
    const q_all = try arena.allocTensor(&.{ m_tot, k_in }, .int8);
    const s_all = try arena.allocTensor(&.{ @divExact(k_in, 256), m_tot }, .float32);
    const q_tile = try arena.allocTensor(&.{ 32, k_in }, .int8);
    const s_tile = try arena.allocTensor(&.{ @divExact(k_in, 256), 32 }, .float32);
    const rot_tile = try arena.allocTensor(&.{ 32, k_in }, .bfloat16);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    var ac_full: qwen4.linear_dispatch.ActCache = .{};
    try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x_all, w, y_fold, &ac_full, .{
        .quant_i8 = q_all,
        .quant_s = s_all,
    });
    enc.memoryBarrierBuffers();

    var row: i32 = 0;
    while (row < m_tot) {
        const bm: i32 = @min(32, m_tot - row);
        const ru: usize = @intCast(row);
        const x_sl = try viewAt(x_all, ru * @as(usize, @intCast(k_in)) * 2, &.{ bm, k_in }, .bfloat16);
        const y_sl = try viewAt(y_ref, ru * @as(usize, @intCast(n_out)) * 2, &.{ bm, n_out }, .bfloat16);
        const q_sl = try viewAt(q_tile, 0, &.{ bm, k_in }, .int8);
        const s_sl = try viewAt(s_tile, 0, &.{ @divExact(k_in, 256), bm }, .float32);
        const r_sl = try viewAt(rot_tile, 0, &.{ bm, k_in }, .bfloat16);
        var ac_t: qwen4.linear_dispatch.ActCache = .{};
        try qwen4.linear_dispatch.encodeLinear(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, x_sl, w, y_sl, &ac_t, .{
            .rot_bf16 = r_sl,
            .quant_i8 = q_sl,
            .quant_s = s_sl,
        });
        enc.memoryBarrierBuffers();
        row += bm;
    }
    enc.end();
    _ = try cb.commitAndWait();

    // Derived relative bound for DenseFold vs DenseNarrow/tiled:
    // Exact INT32 NAX dot products with differing K/256 block-scale FP32 summation order -> <= 2 BF16 ULPs.
    const d = maxAbsBf16(y_fold, y_ref);
    const mag = @max(maxMagBf16(y_ref), 1e-3);
    const bound = 2.0 * BF16_ULP * mag;
    var lbl: [96]u8 = undefined;
    const s = std.fmt.bufPrint(&lbl, "DENSE_FOLD {d}x{d} M={d} (mag={d:.3})", .{ n_out, k_in, m_tot, mag }) catch "DENSE_FOLD";
    try expectClose(s, d, bound, true);

    // Inline partial-tile defect-rejection proof (once, on 12288x2048 M=82):
    // Dropping the partial tail tile rows [64..82) (zeroed) must exceed bound by >20x.
    if (n_out == 12288 and k_in == 2048 and m_tot == 82) {
        const y_bug = try arena.allocTensor(&.{ m_tot, n_out }, .bfloat16);
        const nu: usize = @intCast(n_out);
        @memcpy(y_bug.hostSlice(u16).?[0 .. 64 * nu], y_fold.hostSlice(u16).?[0 .. 64 * nu]);
        @memset(y_bug.hostSlice(u16).?[64 * nu ..], 0);
        try expectDefectRejected("DENSE_FOLD_drop_tail_tile", maxAbsBf16(y_bug, y_ref), bound, 20.0);
    }
}

fn runHcPrefillCheck(ctx: *qs.Context, m_tot: i32, with_deferred: bool) !void {
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const hc = try makeHc(&arena, true, 0xE101);
    const h_in = try arena.allocTensor(&.{ m_tot, 4, 2048 }, .bfloat16);
    const prev_out = try arena.allocTensor(&.{ m_tot, 2048 }, .bfloat16);
    const prev_inj = try arena.allocTensor(&.{ m_tot, 4 }, .bfloat16);
    fillBf16(h_in.hostSlice(u16).?, 0xE110, 0.5);
    fillBf16(prev_out.hostSlice(u16).?, 0xE111, 0.25);
    fillBf16(prev_inj.hostSlice(u16).?, 0xE112, 0.5);

    const h_next_pf = try arena.allocTensor(&.{ m_tot, 4, 2048 }, .bfloat16);
    const h_next_ref = try arena.allocTensor(&.{ m_tot, 4, 2048 }, .bfloat16);
    const mix_pf = try arena.allocTensor(&.{ m_tot, 2048 }, .bfloat16);
    const mix_ref = try arena.allocTensor(&.{ m_tot, 2048 }, .bfloat16);
    const inj_pf = try arena.allocTensor(&.{ m_tot, 4 }, .bfloat16);
    const inj_ref = try arena.allocTensor(&.{ m_tot, 4 }, .bfloat16);

    const sc_pf: qwen4.routes.forward_dataflow.HcScratch = .{
        .inv_rms_f32 = try arena.allocTensor(&.{ m_tot, 4 }, .float32),
        .down_part_f16 = try arena.allocTensor(&.{ 4, m_tot, 256 }, .float16),
        .inj_part_pf_f32 = try arena.allocTensor(&.{ 4, m_tot, 4 }, .float32),
        .act_q_i8 = try arena.allocTensor(&.{ m_tot, 256 }, .int8),
        .act_s_f32 = try arena.allocTensor(&.{m_tot}, .float32),
    };
    const round_rows = qwen4.routes.forward_dataflow.HC_DEC_ROUND_ROWS;
    const sc_ref: qwen4.routes.forward_dataflow.HcScratch = .{
        .n4 = try arena.allocTensor(&.{ round_rows, 4, 2048 }, .bfloat16),
        .down_part_f32 = try arena.allocTensor(&.{ round_rows, 4, 256 }, .float32),
        .inj_part_f32 = try arena.allocTensor(&.{ round_rows, 4, 4 }, .float32),
    };

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    const def_pf: ?qwen4.routes.forward_dataflow.DeferredHcWrite = if (with_deferred) .{
        .prev_out = prev_out,
        .prev_inj = prev_inj,
        .h_next = h_next_pf,
    } else null;
    try qwen4.routes.forward_dataflow.encodeHcReadFused(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, h_in, hc, 1e-6, mix_pf, inj_pf, def_pf, sc_pf);

    var row: i32 = 0;
    while (row < m_tot) {
        const bm: i32 = @min(32, m_tot - row);
        const ru: usize = @intCast(row);
        const h_sl = try viewAt(h_in, ru * 4 * 2048 * 2, &.{ bm, 4, 2048 }, .bfloat16);
        const m_sl = try viewAt(mix_ref, ru * 2048 * 2, &.{ bm, 2048 }, .bfloat16);
        const i_sl = try viewAt(inj_ref, ru * 4 * 2, &.{ bm, 4 }, .bfloat16);
        const def_ref: ?qwen4.routes.forward_dataflow.DeferredHcWrite = if (with_deferred) .{
            .prev_out = try viewAt(prev_out, ru * 2048 * 2, &.{ bm, 2048 }, .bfloat16),
            .prev_inj = try viewAt(prev_inj, ru * 4 * 2, &.{ bm, 4 }, .bfloat16),
            .h_next = try viewAt(h_next_ref, ru * 4 * 2048 * 2, &.{ bm, 4, 2048 }, .bfloat16),
        } else null;
        try qwen4.routes.forward_dataflow.encodeHcReadFused(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, h_sl, hc, 1e-6, m_sl, i_sl, def_ref, sc_ref);
        row += bm;
    }
    enc.end();
    _ = try cb.commitAndWait();

    // Strict bit-exact 0-ULP check on deferred write `h_next` (identical BF16 FMA: h_in + prev_out * prev_inj).
    if (with_deferred) {
        var lbl_h: [64]u8 = undefined;
        const s_h = std.fmt.bufPrint(&lbl_h, "HC_PREFILL_HNEXT M={d}", .{m_tot}) catch "HC_PREFILL_HNEXT";
        try expectBitExactBf16(s_h, h_next_pf, h_next_ref);
    }

    // Derived relative bounds for `mix` and `inj`:
    // HC Prefill (M > 64) INT8-quantizes the 256-dim HC bottleneck (`u_i8 = 1/127`) with FP16 partials
    // vs FP32 bottleneck in HC Decode L1+L2 (M <= 64) -> <= 2 * U_I8 * max_ref.
    const dm = maxAbsBf16(mix_pf, mix_ref);
    const di = maxAbsBf16(inj_pf, inj_ref);
    const mag_m = @max(maxMagBf16(mix_ref), 1e-3);
    const mag_i = @max(maxMagBf16(inj_ref), 1e-3);
    const bound_m = 2.0 * U_I8 * mag_m;
    const bound_i = 2.0 * U_I8 * mag_i;
    var lbl_m: [96]u8 = undefined;
    const s_m = std.fmt.bufPrint(&lbl_m, "HC_PREFILL_MIX M={d} def={} (mag={d:.3})", .{ m_tot, with_deferred, mag_m }) catch "HC_PREFILL_MIX";
    try expectClose(s_m, dm, bound_m, true);
    var lbl_i: [96]u8 = undefined;
    const s_i = std.fmt.bufPrint(&lbl_i, "HC_PREFILL_INJ M={d} def={} (mag={d:.3})", .{ m_tot, with_deferred, mag_i }) catch "HC_PREFILL_INJ";
    try expectClose(s_i, di, bound_i, true);

    // Inline defect-rejection proof (once, on M=82 with_deferred=true):
    // Skipping deferred write (`def = null`) must exceed bound_m by >10x.
    if (m_tot == 82 and with_deferred) {
        const mix_bug = try arena.allocTensor(&.{ m_tot, 2048 }, .bfloat16);
        const inj_bug = try arena.allocTensor(&.{ m_tot, 4 }, .bfloat16);
        var cb_b = try ctx.beginCommandBuffer(false);
        defer cb_b.release();
        var enc_b = try cb_b.beginComputeConcurrent();
        try qwen4.routes.forward_dataflow.encodeHcReadFused(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc_b, h_in, hc, 1e-6, mix_bug, inj_bug, null, sc_pf);
        enc_b.end();
        _ = try cb_b.commitAndWait();
        try expectDefectRejected("HC_skip_deferred_write", maxAbsBf16(mix_bug, mix_ref), bound_m, 10.0);
    }
}

/// The size of `a - b` over the size of `b`.
fn relativeRmsBf16(a: qs.Tensor, b: qs.Tensor) f64 {
    var diff: f64 = 0;
    var size: f64 = 0;
    for (a.hostSlice(u16).?, b.hostSlice(u16).?) |x_bits, y_bits| {
        const x: f64 = qs.bf16ToF32(x_bits);
        const y: f64 = qs.bf16ToF32(y_bits);
        diff += (x - y) * (x - y);
        size += y * y;
    }
    return @sqrt(diff / @max(size, 1e-30));
}

/// The three launches that `encodeHcReadFused` makes for a prompt step of more than 64 rows, here for any row count.
fn encodePromptHc(
    ctx: *qs.Context,
    arena: *qs.Arena,
    hc: qwen4.model_weights.HcTensorBlock,
    h_in: qs.Tensor,
    deferred: ?qwen4.routes.forward_dataflow.DeferredHcWrite,
    mixed: qs.Tensor,
    inj: qs.Tensor,
) !void {
    const rows = h_in.shape[0];
    const inv_rms = try arena.allocTensor(&.{ rows, 4 }, .float32);
    const down_part = try arena.allocTensor(&.{ 4, rows, 256 }, .float16);
    const inj_part = try arena.allocTensor(&.{ 4, rows, 4 }, .float32);
    const act_q = try arena.allocTensor(&.{ rows, 256 }, .int8);
    const act_s = try arena.allocTensor(&.{rows}, .float32);
    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    _ = try turbonax_hc.encodeHcPrefillDown(ctx.dev, &ctx.pipelines, &enc, .{
        .h_in = h_in,
        .norm_w = hc.hc_norm,
        .down_q = hc.down.hint8.w_q,
        .down_s = hc.down.hint8.w_s,
        .inj_w = hc.inject_t.?.raw,
        .prev_out = if (deferred) |d| d.prev_out else null,
        .prev_inj = if (deferred) |d| d.prev_inj else null,
        .h_next = if (deferred) |d| d.h_next else null,
        .inv_rms = inv_rms,
        .down_part = down_part,
        .inj_part = inj_part,
    });
    enc.memoryBarrierBuffers();
    _ = try qwen4.fc_dispatch.encodeHcSiluQuantRfPart(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, .{
        .down_part = down_part,
        .inj_part = inj_part,
        .act_q = act_q,
        .act_s = act_s,
        .inj = inj,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_hc.encodeHcUpMixPrefillFromH(ctx.dev, &ctx.pipelines, &enc, .{
        .act_q = act_q,
        .act_s = act_s,
        .up_q = hc.up.hint8.w_q,
        .up_s = hc.up.hint8.w_s,
        .h_cur = if (deferred) |d| d.h_next else h_in,
        .norm_w = hc.hc_norm,
        .inv_rms = inv_rms,
        .mixed = mixed,
        .variant = .bn128_swz1,
    });
    enc.end();
    _ = try cb.commitAndWait();
}

/// The hyper connection read of a group step (`GroupHcPolicy`), all rows in one launch, against the launches of 8 rows.
/// `with_inj = false` is the final mixer. The bound is the one of the prompt form above: both quantize the 256 values
/// between down and up to INT8. The group form also quantizes the rows before down.
fn runHcGroupCheck(ctx: *qs.Context, m_tot: i32, with_deferred: bool, with_inj: bool) !void {
    const flow = qwen4.routes.forward_dataflow;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();
    const hc = try makeHc(&arena, true, 0xE201);
    const h_in = try arena.allocTensor(&.{ m_tot, 4, 2048 }, .bfloat16);
    const prev_out = try arena.allocTensor(&.{ m_tot, 2048 }, .bfloat16);
    const prev_inj = try arena.allocTensor(&.{ m_tot, 4 }, .bfloat16);
    fillBf16(h_in.hostSlice(u16).?, 0xE210, 0.5);
    fillBf16(prev_out.hostSlice(u16).?, 0xE211, 0.25);
    fillBf16(prev_inj.hostSlice(u16).?, 0xE212, 0.5);

    const split_k: i32 = @intCast(turbonax_hc.legacy_hc.smallMDownPolicy(@intCast(m_tot)).split_k);
    const group_sc: flow.HcScratch = .{
        .inv_rms_f32 = try arena.allocTensor(&.{ m_tot, 4 }, .float32),
        .down_part_f16 = try arena.allocTensor(&.{ split_k, m_tot, 256 }, .float16),
        .inj_part_pf_f32 = try arena.allocTensor(&.{ 4, m_tot, 4 }, .float32),
        .act_q_i8 = try arena.allocTensor(&.{ m_tot, 256 }, .int8),
        .act_s_f32 = try arena.allocTensor(&.{m_tot}, .float32),
        .group_xq_i8 = try arena.allocTensor(&.{ m_tot, 8192 }, .int8),
        .group_xs_f32 = try arena.allocTensor(&.{ 32, m_tot }, .float32),
    };
    const today_sc: flow.HcScratch = .{
        .n4 = try arena.allocTensor(&.{ m_tot, 4, 2048 }, .bfloat16),
        .down_part_f32 = try arena.allocTensor(&.{ m_tot, 4, 256 }, .float32),
        .inj_part_f32 = try arena.allocTensor(&.{ m_tot, 4, 4 }, .float32),
    };
    const Out = struct { h_next: qs.Tensor, mixed: qs.Tensor, inj: qs.Tensor };
    var outs: [2]Out = undefined;
    for (&outs, [_]flow.HcScratch{ today_sc, group_sc }) |*out, sc| {
        out.* = .{
            .h_next = try arena.allocTensor(&.{ m_tot, 4, 2048 }, .bfloat16),
            .mixed = try arena.allocTensor(&.{ m_tot, 2048 }, .bfloat16),
            .inj = try arena.allocTensor(&.{ m_tot, 4 }, .bfloat16),
        };
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        const deferred: ?flow.DeferredHcWrite = if (with_deferred) .{ .prev_out = prev_out, .prev_inj = prev_inj, .h_next = out.h_next } else null;
        try flow.encodeHcReadFused(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, h_in, hc, 1e-6, out.mixed, if (with_inj) out.inj else null, deferred, sc);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const today = outs[0];
    const group = outs[1];
    var label: [96]u8 = undefined;
    if (with_deferred) {
        try expectBitExactBf16(try std.fmt.bufPrint(&label, "HC_GROUP_HNEXT M={d} inj={}", .{ m_tot, with_inj }), group.h_next, today.h_next);
    }
    const bound_mixed = 2.0 * U_I8 * @max(maxMagBf16(today.mixed), 1e-3);
    try expectClose(try std.fmt.bufPrint(&label, "HC_GROUP_MIX M={d} def={} inj={}", .{ m_tot, with_deferred, with_inj }), maxAbsBf16(group.mixed, today.mixed), bound_mixed, true);
    if (with_inj) {
        const bound_inj = 2.0 * U_I8 * @max(maxMagBf16(today.inj), 1e-3);
        try expectClose(try std.fmt.bufPrint(&label, "HC_GROUP_INJ M={d} def={}", .{ m_tot, with_deferred }), maxAbsBf16(group.inj, today.inj), bound_inj, true);

        // The kernels of a long prompt, which are served, also have INT8 inputs. They round at other places: the group
        // form rounds the normed rows to BF16 first, the prompt form applies the norm behind the down matrix. So the two
        // are not equal, but the group form must not be further from today's step kernels than the prompt form is.
        const prompt: Out = .{
            .h_next = try arena.allocTensor(&.{ m_tot, 4, 2048 }, .bfloat16),
            .mixed = try arena.allocTensor(&.{ m_tot, 2048 }, .bfloat16),
            .inj = try arena.allocTensor(&.{ m_tot, 4 }, .bfloat16),
        };
        try encodePromptHc(ctx, &arena, hc, h_in, if (with_deferred) .{ .prev_out = prev_out, .prev_inj = prev_inj, .h_next = prompt.h_next } else null, prompt.mixed, prompt.inj);
        if (with_deferred) {
            try expectBitExactBf16(try std.fmt.bufPrint(&label, "HC_GROUP_PROMPT_HNEXT M={d}", .{m_tot}), group.h_next, prompt.h_next);
        }
        const to_prompt = relativeRmsBf16(group.mixed, prompt.mixed);
        const to_today = relativeRmsBf16(group.mixed, today.mixed);
        const prompt_to_today = relativeRmsBf16(prompt.mixed, today.mixed);
        const inj_to_prompt = relativeRmsBf16(group.inj, prompt.inj);
        std.debug.print("[group-hc read] M={d} def={}: mixed, group to step {e:.3}, prompt to step {e:.3}, group to prompt {e:.3}; inject, group to prompt {e:.3}\n", .{ m_tot, with_deferred, to_today, prompt_to_today, to_prompt, inj_to_prompt });
        try std.testing.expect(to_today < 1.25 * prompt_to_today);
        // Inject is not quantized. The group form has the bits of today's step kernels.
        try expectBitExactBf16(try std.fmt.bufPrint(&label, "HC_GROUP_INJ_BITS M={d}", .{m_tot}), group.inj, today.inj);
        try std.testing.expect(inj_to_prompt < BF16_ULP);

        // The bounds see a wrong matrix, each of the three.
        if (m_tot != 17 or !with_deferred) return;
        const other = try makeHc(&arena, true, 0xE301);
        for ([_]enum { down, up, inject }{ .down, .up, .inject }) |wrong| {
            var bad = hc;
            switch (wrong) {
                .down => bad.down = other.down,
                .up => bad.up = other.up,
                .inject => bad.inject_t = other.inject_t,
            }
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try flow.encodeHcReadFused(ctx.dev, qwen4.fc_dispatch.FcCache.runtimeOnly(&ctx.pipelines), &enc, h_in, bad, 1e-6, group.mixed, group.inj, .{ .prev_out = prev_out, .prev_inj = prev_inj, .h_next = group.h_next }, group_sc);
            enc.end();
            _ = try cb.commitAndWait();
            const defect_name = try std.fmt.bufPrint(&label, "HC_GROUP_wrong_{s}", .{@tagName(wrong)});
            if (wrong == .inject) {
                try expectDefectRejected(defect_name, maxAbsBf16(group.inj, today.inj), bound_inj, 5.0);
            } else {
                try expectDefectRejected(defect_name, maxAbsBf16(group.mixed, today.mixed), bound_mixed, 5.0);
            }
        }
    }
}

test "gpu-issue1: group hyper connections, one launch for all rows stays within the INT8 bound of today's launches" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    for ([_]i32{ 17, 24, 31, 32 }) |rows| {
        for ([_]bool{ false, true }) |with_deferred| {
            for ([_]bool{ true, false }) |with_inj| try runHcGroupCheck(&ctx, rows, with_deferred, with_inj);
        }
    }
}

fn viewBhsdFromMhdLocal(t: qs.Tensor, m: i32, h: i32, d: i32) qs.Tensor {
    var out = t;
    out.ndim = 4;
    out.shape = .{ 1, h, m, d, 0, 0, 0, 0 };
    out.strides = .{ @as(i64, m) * @as(i64, h) * @as(i64, d), @as(i64, d), @as(i64, h) * @as(i64, d), 1, 0, 0, 0, 0 };
    return out;
}

fn runFullAttnPrepSdpaCheck(ctx: *qs.Context, m_tot: i32) !void {
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const qkvi = try arena.allocTensor(&.{ m_tot, 9856 }, .bfloat16);
    const qn = try arena.allocTensor(&.{256}, .bfloat16);
    const kn = try arena.allocTensor(&.{256}, .bfloat16);
    const iqn = try arena.allocTensor(&.{128}, .bfloat16);
    fillBf16(qkvi.hostSlice(u16).?, 0xF101, 0.5);
    fillBf16Varied(qn, 0xF102, 1.0, 0.35);
    fillBf16Varied(kn, 0xF103, 1.0, 0.35);
    fillBf16Varied(iqn, 0xF104, 1.0, 0.35);

    // Path A: M > 32 (`encodeQkviSplit` + `rmsNorm` + `rope` + `kvAppendPairBf16` + `mlx_sdpa_stock.dispatchFull`)
    const q_raw = try arena.allocTensor(&.{ m_tot, 16, 256 }, .bfloat16);
    const q_gate = try arena.allocTensor(&.{ m_tot, 16, 256 }, .bfloat16);
    const q_norm = try arena.allocTensor(&.{ m_tot, 16, 256 }, .bfloat16);
    const q_rot_a = try arena.allocTensor(&.{ 1, 16, m_tot, 256 }, .bfloat16);
    const k_raw = try arena.allocTensor(&.{ m_tot, 2, 256 }, .bfloat16);
    const k_norm = try arena.allocTensor(&.{ m_tot, 2, 256 }, .bfloat16);
    const k_rot_a = try arena.allocTensor(&.{ 1, 2, m_tot, 256 }, .bfloat16);
    const v_raw = try arena.allocTensor(&.{ m_tot, 2, 256 }, .bfloat16);
    const qsa_qk = try arena.allocTensor(&.{ m_tot, 640 }, .bfloat16);
    const qsa_k = try arena.allocTensor(&.{ m_tot, 128 }, .bfloat16);
    const kvk_a = try arena.allocTensor(&.{ 1, 2, m_tot, 256 }, .bfloat16);
    const kvv_a = try arena.allocTensor(&.{ 1, 2, m_tot, 256 }, .bfloat16);
    const sdpa_a = try arena.allocTensor(&.{ 1, 16, m_tot, 256 }, .bfloat16);

    // Path B: Tiled M=32 (`encodeAttnPrepJoinedDirectKv` + `mlx_sdpa_stock.dispatchFull`)
    const probe = try arena.allocTensor(&.{ 1, 1, 32, 64 }, .float32);
    {
        const dst = probe.hostSlice(f32).?;
        for (0..32) |s_i| {
            @memset(dst[s_i * 64 .. s_i * 64 + 32], 1.0);
            @memset(dst[s_i * 64 + 32 .. (s_i + 1) * 64], 0.0);
        }
    }
    const angles = try arena.allocTensor(&.{ 32, 64 }, .float32);
    const q_rot_b = try arena.allocTensor(&.{ 1, 16, 32, 256 }, .bfloat16);
    const qsa_k_b = try arena.allocTensor(&.{ 32, 128 }, .bfloat16);
    const qsa_q_b = try arena.allocTensor(&.{ 1, 4, 32, 128 }, .bfloat16);
    const kvk_b = try arena.allocTensor(&.{ 1, 2, m_tot, 256 }, .bfloat16);
    const kvv_b = try arena.allocTensor(&.{ 1, 2, m_tot, 256 }, .bfloat16);
    const sdpa_b_all = try arena.allocTensor(&.{ 1, 16, m_tot, 256 }, .bfloat16);
    const sdpa_b_tile = try arena.allocTensor(&.{ 1, 16, 32, 256 }, .bfloat16);

    const scale: f32 = 1.0 / @sqrt(256.0);
    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();

    // Path A
    _ = try qwen4_model.dispatch.encodeQkviSplit(ctx.dev, &ctx.pipelines, &enc, .{
        .qkvi = qkvi,
        .q_raw = q_raw,
        .q_gate = q_gate,
        .k_raw = k_raw,
        .v_raw = v_raw,
        .qsa_qk_raw = qsa_qk,
        .qsa_k_raw = qsa_k,
        .m_rows = @intCast(m_tot),
    });
    enc.memoryBarrierBuffers();
    try qs_ops.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, try viewAt(q_raw, 0, &.{ m_tot * 16, 256 }, .bfloat16), qn, try viewAt(q_norm, 0, &.{ m_tot * 16, 256 }, .bfloat16), 1e-6, .fast_lossless);
    try qs_ops.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, try viewAt(k_raw, 0, &.{ m_tot * 2, 256 }, .bfloat16), kn, try viewAt(k_norm, 0, &.{ m_tot * 2, 256 }, .bfloat16), 1e-6, .fast_lossless);
    enc.memoryBarrierBuffers();
    const q_bhsd = viewBhsdFromMhdLocal(q_norm, m_tot, 16, 256);
    const k_bhsd = viewBhsdFromMhdLocal(k_norm, m_tot, 2, 256);
    const v_bhsd = viewBhsdFromMhdLocal(v_raw, m_tot, 2, 256);
    try qs_ops.ops.rope(ctx.dev, &ctx.pipelines, &enc, q_bhsd, q_rot_a, 64, false, 10_000_000.0, 1.0, 0, .mlx);
    try qs_ops.ops.rope(ctx.dev, &ctx.pipelines, &enc, k_bhsd, k_rot_a, 64, false, 10_000_000.0, 1.0, 0, .mlx);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &enc, k_rot_a, v_bhsd, kvk_a, kvv_a, 0);
    enc.memoryBarrierBuffers();
    try qs_ops.mlx_sdpa_stock.dispatchFull(ctx.dev, &ctx.pipelines, &enc, q_rot_a, kvk_a, kvv_a, null, .{ 0, 0, 0 }, null, sdpa_a, scale, true, -1, true, 64, 32, 4, 2, .mlx_abi);
    enc.memoryBarrierBuffers();

    // Path B (tiled 32)
    var row: i32 = 0;
    while (row < m_tot) {
        const bm: i32 = @min(32, m_tot - row);
        const ru: usize = @intCast(row);
        const pr_sl = try viewAt(probe, 0, &.{ 1, 1, bm, 64 }, .float32);
        const an_sl = try viewAt(angles, 0, &.{ bm, 64 }, .float32);
        try qs_ops.ops.rope(ctx.dev, &ctx.pipelines, &enc, pr_sl, try viewAt(an_sl, 0, &.{ 1, 1, bm, 64 }, .float32), 64, false, 10_000_000.0, 1.0, @intCast(row), .mlx);
        enc.memoryBarrierBuffers();
        const j_sl = try viewAt(qkvi, ru * 9856 * 2, &.{ bm, 9856 }, .bfloat16);
        const oq_sl = try viewAt(q_rot_b, 0, &.{ 1, 16, bm, 256 }, .bfloat16);
        const okr_sl = try viewAt(qsa_k_b, 0, &.{ bm, 128 }, .bfloat16);
        const oqi_sl = try viewAt(qsa_q_b, 0, &.{ 1, 4, bm, 128 }, .bfloat16);
        _ = try turbonax_qsa.encodeAttnPrepJoinedDirectKv(ctx.dev, &ctx.pipelines, &enc, .{
            .j_all = j_sl,
            .qw = qn,
            .kw = kn,
            .angles = an_sl,
            .iqw = iqn,
            .oq = oq_sl,
            .kv_k_cache = kvk_b,
            .kv_v_cache = kvv_b,
            .ok_raw = okr_sl,
            .oq_idx = oqi_sl,
            .kv_write_off = @intCast(row),
            .eps = 1e-6,
        });
        enc.memoryBarrierBuffers();

        var k_act = kvk_b;
        k_act.shape[2] = row + bm;
        var v_act = kvv_b;
        v_act.shape[2] = row + bm;
        const out_sl = try viewAt(sdpa_b_tile, 0, &.{ 1, 16, bm, 256 }, .bfloat16);
        try qs_ops.mlx_sdpa_stock.dispatchFull(ctx.dev, &ctx.pipelines, &enc, oq_sl, k_act, v_act, null, .{ 0, 0, 0 }, null, out_sl, scale, true, -1, true, 64, 32, 4, 2, .mlx_abi);
        enc.memoryBarrierBuffers();
        // Copy [1, 16, bm, 256] into [1, 16, m_tot, 256] at seq offset `row`
        for (0..16) |h_i| {
            const src_h = try viewAt(out_sl, h_i * @as(usize, @intCast(bm)) * 256 * 2, &.{ bm, 256 }, .bfloat16);
            const dst_h = try viewAt(sdpa_b_all, (h_i * @as(usize, @intCast(m_tot)) + ru) * 256 * 2, &.{ bm, 256 }, .bfloat16);
            try qs_ops.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, src_h, dst_h);
        }
        enc.memoryBarrierBuffers();
        row += bm;
    }
    enc.end();
    _ = try cb.commitAndWait();

    // Strict bit-exact 0-ULP check on V cache (pure transpose + append, no arithmetic).
    var lbl_v: [64]u8 = undefined;
    const s_v = std.fmt.bufPrint(&lbl_v, "FULL_ATTN_V M={d}", .{m_tot}) catch "FULL_ATTN_V";
    try expectBitExactBf16(s_v, kvv_a, kvv_b);

    // Derived relative bounds for K and SDPA:
    // M > 32 stores BF16 rmsNorm before on-the-fly RoPE vs FP32-fused norm+precomputed-angle RoPE
    // in encodeAttnPrepJoinedKrawIdxQ (<= 2 BF16 ULPs in K and Q, propagating into SDPA).
    const dk = maxAbsBf16(kvk_a, kvk_b);
    const ds = maxAbsBf16(sdpa_a, sdpa_b_all);
    const mag_k = @max(maxMagBf16(kvk_b), 1e-3);
    const mag_s = @max(maxMagBf16(sdpa_b_all), 1e-3);
    const bound_k = 3.0 * BF16_ULP * mag_k;
    const bound_s = 3.0 * BF16_ULP * mag_s;
    var lbl_k: [96]u8 = undefined;
    const s_k = std.fmt.bufPrint(&lbl_k, "FULL_ATTN_K M={d} (mag={d:.3})", .{ m_tot, mag_k }) catch "FULL_ATTN_K";
    try expectClose(s_k, dk, bound_k, true);
    var lbl_s: [96]u8 = undefined;
    const s_s = std.fmt.bufPrint(&lbl_s, "FULL_ATTN_SDPA M={d} (mag={d:.3})", .{ m_tot, mag_s }) catch "FULL_ATTN_SDPA";
    try expectClose(s_s, ds, bound_s, true);

    // Inline chunk-boundary defect-rejection proof (once, on M=82):
    // Resetting RoPE offset to 0 on chunk 2 (`row >= 32`) must exceed bound_k by >10x.
    if (m_tot == 82) {
        const kvk_bug = try arena.allocTensor(&.{ 1, 2, m_tot, 256 }, .bfloat16);
        var cb_b = try ctx.beginCommandBuffer(false);
        defer cb_b.release();
        var enc_b = try cb_b.beginComputeConcurrent();
        var rb: i32 = 0;
        while (rb < m_tot) {
            const bm: i32 = @min(32, m_tot - rb);
            const ru: usize = @intCast(rb);
            const pr_sl = try viewAt(probe, 0, &.{ 1, 1, bm, 64 }, .float32);
            const an_sl = try viewAt(angles, 0, &.{ bm, 64 }, .float32);
            // Intentional defect: RoPE position offset reset to 0 on every chunk!
            try qs_ops.ops.rope(ctx.dev, &ctx.pipelines, &enc_b, pr_sl, try viewAt(an_sl, 0, &.{ 1, 1, bm, 64 }, .float32), 64, false, 10_000_000.0, 1.0, 0, .mlx);
            enc_b.memoryBarrierBuffers();
            _ = try turbonax_qsa.encodeAttnPrepJoinedDirectKv(ctx.dev, &ctx.pipelines, &enc_b, .{
                .j_all = try viewAt(qkvi, ru * 9856 * 2, &.{ bm, 9856 }, .bfloat16),
                .qw = qn,
                .kw = kn,
                .angles = an_sl,
                .iqw = iqn,
                .oq = try viewAt(q_rot_b, 0, &.{ 1, 16, bm, 256 }, .bfloat16),
                .kv_k_cache = kvk_bug,
                .kv_v_cache = kvv_b,
                .ok_raw = try viewAt(qsa_k_b, 0, &.{ bm, 128 }, .bfloat16),
                .oq_idx = try viewAt(qsa_q_b, 0, &.{ 1, 4, bm, 128 }, .bfloat16),
                .kv_write_off = @intCast(rb),
                .eps = 1e-6,
            });
            enc_b.memoryBarrierBuffers();
            rb += bm;
        }
        enc_b.end();
        _ = try cb_b.commitAndWait();
        try expectDefectRejected("FULL_ATTN_rope_offset_reset", maxAbsBf16(kvk_bug, kvk_b), bound_k, 10.0);
    }
}

fn runQuantB256AutoK512Check(ctx: *qs.Context) !void {
    // Regression check targeting PR #32 / turbonax#97 (`f15e012a`):
    // Pre-#32, `QuantB256 .auto` switched K=512 from `.generic` to `.moe_fast2` at M == 64;
    // post-#32 (`MOE_FAST2_M_THRESHOLD = 8192`), M = 32, 64, 81, 82, 128 all stay `.generic`
    // and match tiled M = 32 bit-for-bit on both `q` (i8) and `s` (f32).
    const v32 = turbonax_quant.quant_b256.resolveVariant(.auto, 32, 512);
    const v64 = turbonax_quant.quant_b256.resolveVariant(.auto, 64, 512);
    const v82 = turbonax_quant.quant_b256.resolveVariant(.auto, 82, 512);
    if (v64 != v32 or v82 != v32 or v64 != .generic) {
        std.debug.print("FAIL QUANT_B256_AUTO_K512: v32={s} v64={s} v82={s} (expected all .generic)\n", .{ @tagName(v32), @tagName(v64), @tagName(v82) });
        return error.QuantAutoThresholdMismatch;
    }

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();
    const x_all = try arena.allocTensor(&.{ 128, 512 }, .bfloat16);
    fillBf16(x_all.hostSlice(u16).?, 0xA451, 0.5);
    const q_big = try arena.allocTensor(&.{ 128, 512 }, .int8);
    const s_big = try arena.allocTensor(&.{ 2, 128 }, .float32);
    const q_ref = try arena.allocTensor(&.{ 128, 512 }, .int8);
    const s_tile = try arena.allocTensor(&.{ 2, 32 }, .float32);
    var s_ref_all: [2 * 128]f32 = @splat(0.0);

    for ([_]i32{ 64, 81, 82, 128 }) |m_tot| {
        const mu: usize = @intCast(m_tot);
        const x_m = try viewAt(x_all, 0, &.{ m_tot, 512 }, .bfloat16);
        const q_m = try viewAt(q_big, 0, &.{ m_tot, 512 }, .int8);
        const s_m = try viewAt(s_big, 0, &.{ 2, m_tot }, .float32);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x_m, .q = q_m, .s = s_m, .variant = .auto });
        enc.end();
        _ = try cb.commitAndWait();

        var row: i32 = 0;
        while (row < m_tot) {
            const bm: i32 = @min(32, m_tot - row);
            const ru: usize = @intCast(row);
            const bmu: usize = @intCast(bm);
            var cb_t = try ctx.beginCommandBuffer(false);
            defer cb_t.release();
            var enc_t = try cb_t.beginComputeConcurrent();
            const x_sl = try viewAt(x_all, ru * 512 * 2, &.{ bm, 512 }, .bfloat16);
            const q_sl = try viewAt(q_ref, ru * 512, &.{ bm, 512 }, .int8);
            const s_sl = try viewAt(s_tile, 0, &.{ 2, bm }, .float32);
            _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc_t, .{ .x = x_sl, .q = q_sl, .s = s_sl, .variant = .auto });
            enc_t.end();
            _ = try cb_t.commitAndWait();
            const src_s = s_sl.hostSlice(f32).?;
            for (0..2) |bi| @memcpy(s_ref_all[bi * mu + ru .. bi * mu + ru + bmu], src_s[bi * bmu .. (bi + 1) * bmu]);
            row += bm;
        }
        var lq: [64]u8 = undefined;
        var ls: [64]u8 = undefined;
        try expectBitExactI8(std.fmt.bufPrint(&lq, "QUANT_AUTO_K512_Q M={d}", .{m_tot}) catch "QUANT_AUTO_Q", q_m, try viewAt(q_ref, 0, &.{ m_tot, 512 }, .int8));
        try expectBitExactF32(std.fmt.bufPrint(&ls, "QUANT_AUTO_K512_S M={d}", .{m_tot}) catch "QUANT_AUTO_S", s_m.hostSlice(f32).?, s_ref_all[0 .. 2 * mu]);
    }
}

fn runRouterTieBreakCheck(ctx: *qs.Context) !void {
    // Regression check targeting PR #28 / turbonax#95 (`174923e3`) and PR #31 / turbonax#135 (`7297d2a`):
    // Equal BF16-rounded softmax probabilities MUST go to the HIGHEST expert index, matching stock
    // MLX 0.33.0 (`mx.softmax(logits, axis=-1, precise=True)` -> `mx.argpartition(gates, kth=-8)`).
    // Tests both:
    //   1) `encodeMoeRouterTopkGatePrefillI8` at M=64 and M=32 (all-256 tie + rank-8 4-way tie +
    //      softmax-underflow prob==0 tie matching stock MLX 0.33.0)
    //   2) `encodeMoeRotRouterGateEk + encodeMoeRouterSoftmax` at M=12 (rank-8 4-way tie)
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // --- Part A: Prefill I8 Router (M=64 and M=32) ---
    const xq = try arena.allocTensor(&.{ 64, 2048 }, .int8);
    const xs = try arena.allocTensor(&.{ 8, 64 }, .float32);
    const wr_q_all = try arena.allocTensor(&.{ 256, 2048 }, .int8);
    const wr_q_rank8 = try arena.allocTensor(&.{ 256, 2048 }, .int8);
    const wr_s = try arena.allocTensor(&.{ 8, 256 }, .float32);
    const wr_s_unscaled = try arena.allocTensor(&.{ 8, 256 }, .float32);
    const wsg_rot = try arena.allocTensor(&.{2048}, .float32);
    @memset(xq.hostSlice(i8).?, 0);
    for (0..64) |r| @memset(xq.hostSlice(i8).?[r * 2048 .. r * 2048 + 256], 1);
    fillF32(xs, 1.0);
    // Exact power-of-2 scale `1/32` produces logits +16.0 / +8.0 / 0.0 (matching Part B), so
    // `exp(8 - 16)/7 ≈ 4.79e-5 > exp(0 - 16)/7 ≈ 1.61e-8` stays nonzero in BF16 softmax.
    fillF32(wr_s, 1.0 / 32.0);
    // Unscaled `1.0` produces logits +512.0 / +256.0 / 0.0 where `exp(256 - 512) == exp(-512) == 0.0`
    // in both FP32 and BF16 softmax, tying all 249 non-winners at prob 0.0 -> stock MLX picks 255.
    fillF32(wr_s_unscaled, 1.0);
    fillF32(wsg_rot, 0.01);
    // All-256 tie: every expert has identical weight row -> exact equal logit 8.0
    @memset(wr_q_all.hostSlice(i8).?, 0);
    for (0..256) |e| @memset(wr_q_all.hostSlice(i8).?[e * 2048 .. e * 2048 + 256], 1);
    // Rank-8 4-way tie: 7 winners {10,20,30,40,50,60,70} at +16.0 (or +512.0 unscaled),
    // 4 tied {5,100,200,250} at +8.0 (or +256.0 unscaled), rest 0.0
    @memset(wr_q_rank8.hostSlice(i8).?, 0);
    for ([_]usize{ 10, 20, 30, 40, 50, 60, 70 }) |e| @memset(wr_q_rank8.hostSlice(i8).?[e * 2048 .. e * 2048 + 256], 2);
    for ([_]usize{ 5, 100, 200, 250 }) |e| @memset(wr_q_rank8.hostSlice(i8).?[e * 2048 .. e * 2048 + 256], 1);

    const inds_out = try arena.allocTensor(&.{64 * 8}, .uint32);
    const scores_out = try arena.allocTensor(&.{ 64, 8 }, .bfloat16);
    const sg_out = try arena.allocTensor(&.{64}, .bfloat16);

    for ([_]i32{ 32, 64 }) |m_tot| {
        const mu: usize = @intCast(m_tot);
        // 1) All-256 equal tie -> MUST pick {255, 254, 253, 252, 251, 250, 249, 248}
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try turbonax_nax_int8.encodeMoeRouterTopkGatePrefillI8(ctx.dev, &ctx.pipelines, &enc, .{
                .xq = try viewAt(xq, 0, &.{ m_tot, 2048 }, .int8),
                .xs = try viewAt(xs, 0, &.{ 8, m_tot }, .float32),
                .wr_q = wr_q_all,
                .wr_s = wr_s,
                .wsg_rot = wsg_rot,
                .inds = try viewAt(inds_out, 0, &.{m_tot * 8}, .uint32),
                .scores = try viewAt(scores_out, 0, &.{ m_tot, 8 }, .bfloat16),
                .sg_logit = try viewAt(sg_out, 0, &.{m_tot}, .bfloat16),
            });
            enc.end();
            _ = try cb.commitAndWait();
            const got = inds_out.hostSlice(u32).?;
            for (0..mu) |r| {
                for (0..8) |k| {
                    const exp: u32 = @intCast(255 - k);
                    if (got[r * 8 + k] != exp) {
                        std.debug.print("FAIL ROUTER_TIE_ALL256_I8 M={d} row={d} slot={d}: got={d} expected={d}\n", .{ m_tot, r, k, got[r * 8 + k], exp });
                        return error.RouterTieBreakMismatch;
                    }
                }
            }
        }
        // 2) Rank-8 4-way tie among {5, 100, 200, 250} at logit +8.0 vs winners +16.0 -> MUST pick 250
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try turbonax_nax_int8.encodeMoeRouterTopkGatePrefillI8(ctx.dev, &ctx.pipelines, &enc, .{
                .xq = try viewAt(xq, 0, &.{ m_tot, 2048 }, .int8),
                .xs = try viewAt(xs, 0, &.{ 8, m_tot }, .float32),
                .wr_q = wr_q_rank8,
                .wr_s = wr_s,
                .wsg_rot = wsg_rot,
                .inds = try viewAt(inds_out, 0, &.{m_tot * 8}, .uint32),
                .scores = try viewAt(scores_out, 0, &.{ m_tot, 8 }, .bfloat16),
                .sg_logit = try viewAt(sg_out, 0, &.{m_tot}, .bfloat16),
            });
            enc.end();
            _ = try cb.commitAndWait();
            const got = inds_out.hostSlice(u32).?;
            for (0..mu) |r| {
                if (got[r * 8 + 7] != 250) {
                    std.debug.print("FAIL ROUTER_TIE_RANK8_I8 M={d} row={d} slot=7: got={d} expected=250\n", .{ m_tot, r, got[r * 8 + 7] });
                    return error.RouterTieBreakMismatch;
                }
            }
        }
        // 3) Softmax underflow tie (+512 / +256 / 0): exp(-256) == exp(-512) == 0.0 in FP32 & BF16,
        // so all 249 non-winners tie at prob 0.0 and stock MLX 0.33.0 picks highest index 255 (#31).
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try turbonax_nax_int8.encodeMoeRouterTopkGatePrefillI8(ctx.dev, &ctx.pipelines, &enc, .{
                .xq = try viewAt(xq, 0, &.{ m_tot, 2048 }, .int8),
                .xs = try viewAt(xs, 0, &.{ 8, m_tot }, .float32),
                .wr_q = wr_q_rank8,
                .wr_s = wr_s_unscaled,
                .wsg_rot = wsg_rot,
                .inds = try viewAt(inds_out, 0, &.{m_tot * 8}, .uint32),
                .scores = try viewAt(scores_out, 0, &.{ m_tot, 8 }, .bfloat16),
                .sg_logit = try viewAt(sg_out, 0, &.{m_tot}, .bfloat16),
            });
            enc.end();
            _ = try cb.commitAndWait();
            const got = inds_out.hostSlice(u32).?;
            for (0..mu) |r| {
                if (got[r * 8 + 7] != 255) {
                    std.debug.print("FAIL ROUTER_TIE_UNDERFLOW_I8 M={d} row={d} slot=7: got={d} expected=255\n", .{ m_tot, r, got[r * 8 + 7] });
                    return error.RouterTieBreakMismatch;
                }
            }
        }
    }

    // --- Part B: Decode BF16 Router (`encodeMoeRotRouterGateEk + encodeMoeRouterSoftmax`, M=12) ---
    const x_dec = try arena.allocTensor(&.{ 12, 2048 }, .bfloat16);
    const x_rot = try arena.allocTensor(&.{ 12, 2048 }, .bfloat16);
    const wr_by_hidden = try arena.allocTensor(&.{ 2048, 256 }, .bfloat16);
    const wsg_dec = try arena.allocTensor(&.{ 2048, 1 }, .bfloat16);
    const r_log = try arena.allocTensor(&.{ 12, 256 }, .bfloat16);
    const r_sg_dec = try arena.allocTensor(&.{12}, .bfloat16);
    const inds_dec = try arena.allocTensor(&.{ 12, 8 }, .uint32);
    const scores_dec = try arena.allocTensor(&.{ 12, 8 }, .bfloat16);
    @memset(x_dec.hostSlice(u16).?, 0);
    for (0..12) |r| @memset(x_dec.hostSlice(u16).?[r * 2048 .. r * 2048 + 32], qs.f32ToBf16(1.0));
    @memset(wsg_dec.hostSlice(u16).?, qs.f32ToBf16(0.01));
    @memset(wr_by_hidden.hostSlice(u16).?, 0);
    for (0..32) |k| {
        for ([_]usize{ 10, 20, 30, 40, 50, 60, 70 }) |e| wr_by_hidden.hostSlice(u16).?[k * 256 + e] = qs.f32ToBf16(0.5);
        for ([_]usize{ 5, 100, 200, 250 }) |e| wr_by_hidden.hostSlice(u16).?[k * 256 + e] = qs.f32ToBf16(0.25);
    }
    const wr_dec = try storedRouter(&arena, 256, 2048, wr_by_hidden.hostSlice(u16).?);
    var cb_d = try ctx.beginCommandBuffer(false);
    defer cb_d.release();
    var enc_d = try cb_d.beginComputeConcurrent();
    _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRotRouterGateEk(ctx.dev, &ctx.pipelines, &enc_d, .{
        .x_in = x_dec,
        .w_r = wr_dec.bf16,
        .w_sg = wsg_dec,
        .x_rot = x_rot,
        .r_logits = r_log,
        .sg_logit = r_sg_dec,
    });
    enc_d.memoryBarrierBuffers();
    _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc_d, .{
        .logits = r_log,
        .inds = inds_dec,
        .scores = scores_dec,
    });
    enc_d.end();
    _ = try cb_d.commitAndWait();
    const got_d = inds_dec.hostSlice(u32).?;
    for (0..12) |r| {
        if (got_d[r * 8 + 7] != 250) {
            std.debug.print("FAIL ROUTER_TIE_RANK8_DEC M=12 row={d} slot=7: got={d} expected=250\n", .{ r, got_d[r * 8 + 7] });
            return error.RouterTieBreakMismatch;
        }
    }
}

fn runRouterI8Check(ctx: *qs.Context, m_tot: i32) !void {
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const x = try arena.allocTensor(&.{ m_tot, 2048 }, .bfloat16);
    fillBf16(x.hostSlice(u16).?, 0xA401, 0.5);
    const wr_q = try arena.allocTensor(&.{ 256, 2048 }, .int8);
    const wr_s = try arena.allocTensor(&.{ 8, 256 }, .float32);
    const wsg_rot = try arena.allocTensor(&.{2048}, .float32);
    fillI8(wr_q, 0xA402);
    fillF32(wr_s, 0.002);
    fillF32(wsg_rot, 0.01);

    const xq = try arena.allocTensor(&.{ m_tot, 2048 }, .int8);
    const xs = try arena.allocTensor(&.{ 8, m_tot }, .float32);
    const inds_big = try arena.allocTensor(&.{m_tot * 8}, .uint32);
    const scores_big = try arena.allocTensor(&.{ m_tot, 8 }, .bfloat16);
    const sg_big = try arena.allocTensor(&.{m_tot}, .bfloat16);

    const xq_t = try arena.allocTensor(&.{ 32, 2048 }, .int8);
    const xs_t = try arena.allocTensor(&.{ 8, 32 }, .float32);
    const inds_ref = try arena.allocTensor(&.{m_tot * 8}, .uint32);
    const scores_ref = try arena.allocTensor(&.{ m_tot, 8 }, .bfloat16);
    const sg_ref = try arena.allocTensor(&.{m_tot}, .bfloat16);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = xq, .s = xs, .variant = .auto });
    enc.memoryBarrierBuffers();
    _ = try turbonax_nax_int8.encodeMoeRouterTopkGatePrefillI8(ctx.dev, &ctx.pipelines, &enc, .{
        .xq = xq,
        .xs = xs,
        .wr_q = wr_q,
        .wr_s = wr_s,
        .wsg_rot = wsg_rot,
        .inds = inds_big,
        .scores = scores_big,
        .sg_logit = sg_big,
    });
    enc.memoryBarrierBuffers();

    var row: i32 = 0;
    while (row < m_tot) {
        const bm: i32 = @min(32, m_tot - row);
        const ru: usize = @intCast(row);
        const x_sl = try viewAt(x, ru * 2048 * 2, &.{ bm, 2048 }, .bfloat16);
        const xq_sl = try viewAt(xq_t, 0, &.{ bm, 2048 }, .int8);
        const xs_sl = try viewAt(xs_t, 0, &.{ 8, bm }, .float32);
        const ind_sl = try viewAt(inds_ref, ru * 8 * 4, &.{bm * 8}, .uint32);
        const sc_sl = try viewAt(scores_ref, ru * 8 * 2, &.{ bm, 8 }, .bfloat16);
        const sg_sl = try viewAt(sg_ref, ru * 2, &.{bm}, .bfloat16);
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x_sl, .q = xq_sl, .s = xs_sl, .variant = .auto });
        enc.memoryBarrierBuffers();
        _ = try turbonax_nax_int8.encodeMoeRouterTopkGatePrefillI8(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq_sl,
            .xs = xs_sl,
            .wr_q = wr_q,
            .wr_s = wr_s,
            .wsg_rot = wsg_rot,
            .inds = ind_sl,
            .scores = sc_sl,
            .sg_logit = sg_sl,
        });
        enc.memoryBarrierBuffers();
        row += bm;
    }
    enc.end();
    _ = try cb.commitAndWait();

    // Strict bit-exact 0-ULP checks on `inds`, `scores`, and `sg_logit`.
    var li: [64]u8 = undefined;
    var lsc: [64]u8 = undefined;
    var lsg: [64]u8 = undefined;
    try expectBitExactU32(std.fmt.bufPrint(&li, "ROUTER_I8_INDS M={d}", .{m_tot}) catch "ROUTER_INDS", inds_big.hostSlice(u32).?, inds_ref.hostSlice(u32).?);
    try expectBitExactBf16(std.fmt.bufPrint(&lsc, "ROUTER_I8_SCORES M={d}", .{m_tot}) catch "ROUTER_SCORES", scores_big, scores_ref);
    try expectBitExactBf16(std.fmt.bufPrint(&lsg, "ROUTER_I8_SG M={d}", .{m_tot}) catch "ROUTER_SG", sg_big, sg_ref);
}

fn fillHotColdInds(dst: []u32, m_tot: usize, seed: u64) void {
    // Realistic hot+cold routing across 256 experts:
    //   slot 0: expert 0 (very hot: every token -> m_tot tokens)
    //   slot 1: expert 1 + (tok % 2) (very hot: ~m_tot/2 tokens)
    //   slot 2: expert 3 + (tok % 7) (medium hot: ~m_tot/7 tokens, hits partial hot tiles 5, 7, 11, 13)
    //   slot 3: expert 10 + (tok % 17) (borderline hot/cold: 3..8 tokens)
    //   slots 4..7: pseudo-random distinct cold experts in [32..255]
    var st: u64 = seed ^ 0x9E3779B97F4A7C15;
    for (0..m_tot) |t| {
        var row: [8]u32 = .{
            0,
            @intCast(1 + (t % 2)),
            @intCast(3 + (t % 7)),
            @intCast(10 + (t % 17)),
            0,
            0,
            0,
            0,
        };
        var s_i: usize = 4;
        while (s_i < 8) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            const cand: u32 = @intCast(32 + (st % 224));
            var dup = false;
            for (row[0..s_i]) |prev| {
                if (prev == cand) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                row[s_i] = cand;
                s_i += 1;
            }
        }
        @memcpy(dst[t * 8 .. (t + 1) * 8], &row);
    }
}

fn runSharedStage1Check(ctx: *qs.Context, m_tot: i32) !void {
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const x = try arena.allocTensor(&.{ m_tot, 2048 }, .bfloat16);
    fillBf16(x.hostSlice(u16).?, 0xB101, 0.5);
    const w_gu = try allocH8(&arena, 1024, 2048, 0xB102, 0.0025);

    const xq_big = try arena.allocTensor(&.{ m_tot, 2048 }, .int8);
    const xs_big = try arena.allocTensor(&.{ 8, m_tot }, .float32);
    const aq_big = try arena.allocTensor(&.{ m_tot, 512 }, .int8);
    const as_big = try arena.allocTensor(&.{ 2, m_tot }, .float32);

    const xq_t = try arena.allocTensor(&.{ 32, 2048 }, .int8);
    const xs_t = try arena.allocTensor(&.{ 8, 32 }, .float32);
    const aq_ref = try arena.allocTensor(&.{ m_tot, 512 }, .int8);
    const as_ref_t = try arena.allocTensor(&.{ 2, 32 }, .float32);
    var as_ref_all: [2 * 128]f32 = @splat(0.0);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();
    _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = xq_big, .s = xs_big, .variant = .auto });
    enc.memoryBarrierBuffers();
    _ = try turbonax_nax_int8.encodeMoeDenseStage1SwigluQuantB256(ctx.dev, &ctx.pipelines, &enc, .{
        .xq = xq_big,
        .w_gu = w_gu.hint8.w_q,
        .xs = xs_big,
        .ws_gu = w_gu.hint8.w_s,
        .act_q = aq_big,
        .act_s = as_big,
    });
    enc.memoryBarrierBuffers();
    enc.end();
    _ = try cb.commitAndWait();

    // Tiled M=32 reference (commit per tile so we can also compare `act_s` per block!)
    var row: i32 = 0;
    while (row < m_tot) {
        const bm: i32 = @min(32, m_tot - row);
        const ru: usize = @intCast(row);
        const bmu: usize = @intCast(bm);
        var cb_t = try ctx.beginCommandBuffer(false);
        defer cb_t.release();
        var enc_t = try cb_t.beginComputeConcurrent();
        const x_sl = try viewAt(x, ru * 2048 * 2, &.{ bm, 2048 }, .bfloat16);
        const xq_sl = try viewAt(xq_t, 0, &.{ bm, 2048 }, .int8);
        const xs_sl = try viewAt(xs_t, 0, &.{ 8, bm }, .float32);
        const aq_sl = try viewAt(aq_ref, ru * 512, &.{ bm, 512 }, .int8);
        const as_sl = try viewAt(as_ref_t, 0, &.{ 2, bm }, .float32);
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc_t, .{ .x = x_sl, .q = xq_sl, .s = xs_sl, .variant = .auto });
        enc_t.memoryBarrierBuffers();
        _ = try turbonax_nax_int8.encodeMoeDenseStage1SwigluQuantB256(ctx.dev, &ctx.pipelines, &enc_t, .{
            .xq = xq_sl,
            .w_gu = w_gu.hint8.w_q,
            .xs = xs_sl,
            .ws_gu = w_gu.hint8.w_s,
            .act_q = aq_sl,
            .act_s = as_sl,
        });
        enc_t.end();
        _ = try cb_t.commitAndWait();
        const src_s = as_sl.hostSlice(f32).?;
        const mu: usize = @intCast(m_tot);
        for (0..2) |bi| {
            @memcpy(as_ref_all[bi * mu + ru .. bi * mu + ru + bmu], src_s[bi * bmu .. (bi + 1) * bmu]);
        }
        row += bm;
    }

    // Strict bit-exact 0-ULP checks on both `act_q` (i8) and `act_s` (f32).
    const mu: usize = @intCast(m_tot);
    var lq: [64]u8 = undefined;
    var ls: [64]u8 = undefined;
    try expectBitExactI8(std.fmt.bufPrint(&lq, "SHARED_S1_Q M={d}", .{m_tot}) catch "SHARED_S1_Q", aq_big, aq_ref);
    try expectBitExactF32(std.fmt.bufPrint(&ls, "SHARED_S1_S M={d}", .{m_tot}) catch "SHARED_S1_S", as_big.hostSlice(f32).?, as_ref_all[0 .. 2 * mu]);
}

fn encodeCoopH8Range(
    ctx: *qs.Context,
    enc: *qs.Encoder,
    m: i32,
    x_sl: qs.Tensor,
    inds_sl: qs.Tensor,
    scores_sl: qs.Tensor,
    sg_sl: qs.Tensor,
    sh_down_sl: qs.Tensor,
    gu_w: qs.Tensor,
    gu_s_enb: qs.Tensor,
    dn_w: qs.Tensor,
    dn_s_enb: qs.Tensor,
    out_sl: qs.Tensor,
    xq_buf: qs.Tensor,
    xs_buf: qs.Tensor,
    tiles_buf: qs.Tensor,
    tcount: qs.Tensor,
    rmap_buf: qs.Tensor,
    order_buf: qs.Tensor,
    tg_cnt: qs.Tensor,
    tg_base: qs.Tensor,
    sg_off: qs.Tensor,
    moe_mid_buf: qs.Tensor,
    moe_mid_q_buf: qs.Tensor,
    moe_mid_s_buf: qs.Tensor,
    y2_acc_buf: qs.Tensor,
    ovf_idx: qs.Tensor,
    ovf_val: qs.Tensor,
    ovf_cnt: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
) !void {
    const ta: i32 = m * 8;
    const ta_u32: u32 = @intCast(ta);
    const max_tiles: i32 = @intCast(turbonax_nax_int8.prefill_route_sort.b256MaxTiles(ta_u32));
    const xq = try viewAt(xq_buf, 0, &.{ m, 2048 }, .int8);
    const xs = try viewAt(xs_buf, 0, &.{ 8, m }, .float32);
    const tiles_2d = try viewAt(tiles_buf, 0, &.{ max_tiles, 4 }, .uint32);
    const tiles_1d = try viewAt(tiles_buf, 0, &.{ max_tiles * 4 }, .uint32);
    const rmap = try viewAt(rmap_buf, 0, &.{ta}, .uint32);
    const order = try viewAt(order_buf, 0, &.{ta}, .uint32);
    const moe_mid = try viewAt(moe_mid_buf, 0, &.{ ta, 512 }, .bfloat16);
    const moe_mid_q = try viewAt(moe_mid_q_buf, 0, &.{ ta, 512 }, .int8);
    const moe_mid_s = try viewAt(moe_mid_s_buf, 0, &.{ 2, ta }, .float32);
    const y2_acc = try viewAt(y2_acc_buf, 0, &.{ m, 2048 }, .int32);

    _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, enc, .{ .x = x_sl, .q = xq, .s = xs, .variant = .auto });
    if (ta_u32 <= turbonax_nax_int8.prefill_route_sort.B256_SINGLE_TG_MAX_PAIRS) {
        _ = try turbonax_nax_int8.encodeMoeRouteTilesB256(ctx.dev, &ctx.pipelines, enc, .{
            .inds = inds_sl,
            .tiles = tiles_1d,
            .tcount = tcount,
            .rmap = rmap,
            .order = order,
        });
        enc.memoryBarrierBuffers();
    } else {
        _ = try turbonax_nax_int8.encodeMoeRouteHistB256(ctx.dev, &ctx.pipelines, enc, .{
            .inds = inds_sl,
            .tg_cnt = tg_cnt,
            .sg_off = sg_off,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_nax_int8.encodeMoeRouteScanB256(ctx.dev, &ctx.pipelines, enc, .{
            .total_pairs = ta_u32,
            .tg_cnt = tg_cnt,
            .tiles = tiles_1d,
            .tcount = tcount,
            .tg_base = tg_base,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_nax_int8.encodeMoeRouteScatterB256(ctx.dev, &ctx.pipelines, enc, .{
            .inds = inds_sl,
            .tg_base = tg_base,
            .sg_off = sg_off,
            .rmap = rmap,
            .order = order,
        });
        enc.memoryBarrierBuffers();
    }
    _ = try turbonax_nax_int8.encodeMoeCoopStage1DirectB256(ctx.dev, &ctx.pipelines, enc, .{
        .xq = xq,
        .w_gu = gu_w,
        .xs = xs,
        .ws_gu = gu_s_enb,
        .tiles = tiles_2d,
        .tcount = tcount,
        .rmap = rmap,
        .act_sw = moe_mid,
    });
    try qs_ops.ops.fillU32(ctx.dev, &ctx.pipelines, enc, try viewAt(y2_acc, 0, &.{m * 2048}, .uint32), 0);
    try qs_ops.ops.fillU32(ctx.dev, &ctx.pipelines, enc, ovf_cnt, 0);
    try qs_ops.ops.fillU32(ctx.dev, &ctx.pipelines, enc, ht_key, 0);
    try qs_ops.ops.fillU32(ctx.dev, &ctx.pipelines, enc, try viewAt(ht_val, 0, &.{ht_val.shape[0]}, .uint32), 0);
    try qs_ops.ops.fillU32(ctx.dev, &ctx.pipelines, enc, ovf_bloom, 0);
    try qs_ops.ops.fillU32(ctx.dev, &ctx.pipelines, enc, ht_stat, 0);
    enc.memoryBarrierBuffers();
    _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, enc, .{ .x = moe_mid, .q = moe_mid_q, .s = moe_mid_s, .variant = .moe_fast2 });
    enc.memoryBarrierBuffers();
    _ = try turbonax_nax_int8.encodeMoeCoopStage2Det5B256(ctx.dev, &ctx.pipelines, enc, .{
        .act_q = moe_mid_q,
        .w_dn = dn_w,
        .act_s = moe_mid_s,
        .ws_dn = dn_s_enb,
        .tiles = tiles_2d,
        .tcount = tcount,
        .order = order,
        .scores = scores_sl,
        .y = y2_acc,
        .ovf_idx = ovf_idx,
        .ovf_val = ovf_val,
        .ovf_cnt = ovf_cnt,
        .variant = .bm32,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_nax_int8.encodeMoeDet5BuildTable(ctx.dev, &ctx.pipelines, enc, .{
        .ovf_idx = ovf_idx,
        .ovf_val = ovf_val,
        .ovf_cnt = ovf_cnt,
        .ht_key = ht_key,
        .ht_val = ht_val,
        .ovf_bloom = ovf_bloom,
        .ht_stat = ht_stat,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_nax_int8.encodeMoeDetI32FinDet5SharedBf16(ctx.dev, &ctx.pipelines, enc, .{
        .y_acc = y2_acc,
        .ht_key = ht_key,
        .ht_val = ht_val,
        .ovf_bloom = ovf_bloom,
        .ht_stat = ht_stat,
        .shared = sh_down_sl,
        .gate = sg_sl,
        .y = out_sl,
    });
    enc.memoryBarrierBuffers();
}

fn runMoeCoopH8Checks(ctx: *qs.Context) !void {
    // Allocate 256 COMPLETELY DISTINCT HINT8 experts ONCE and test M = 64, 81, 82, 128 vs tiled M = 32!
    var arena = try ctx.createArena(1100 * 1024 * 1024);
    defer arena.deinit();

    const gu_w = try arena.allocTensor(&.{ 256, 1024, 2048 }, .int8);
    const gu_s_enb = try arena.allocTensor(&.{ 256, 1024, 8 }, .float32);
    const dn_w = try arena.allocTensor(&.{ 256, 2048, 512 }, .int8);
    const dn_s_enb = try arena.allocTensor(&.{ 256, 2048, 2 }, .float32);
    fillI8(gu_w, 0xB201);
    fillF32Varied(gu_s_enb, 0xB202, 0.0025, 0.0012);
    fillI8(dn_w, 0xB203);
    fillF32Varied(dn_s_enb, 0xB204, 0.0025, 0.0012);

    const max_m: i32 = 128;
    const max_ta: i32 = max_m * 8;
    const x_all = try arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{max_ta}, .uint32);
    const scores_all = try arena.allocTensor(&.{max_ta}, .bfloat16);
    const sg_all = try arena.allocTensor(&.{max_m}, .bfloat16);
    const sh_down_all = try arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
    fillBf16(x_all.hostSlice(u16).?, 0xB210, 0.5);
    fillHotColdInds(inds_all.hostSlice(u32).?, @intCast(max_m), 0xB211);
    fillBf16Varied(scores_all, 0xB212, 0.125, 0.08);
    fillBf16(sg_all.hostSlice(u16).?, 0xB213, 1.0);
    fillBf16(sh_down_all.hostSlice(u16).?, 0xB214, 0.3);

    const out_big = try arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
    const out_ref = try arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);

    const xq_buf = try arena.allocTensor(&.{ max_m, 2048 }, .int8);
    const xs_buf = try arena.allocTensor(&.{ 8, max_m }, .float32);
    const max_tiles: i32 = @intCast(turbonax_nax_int8.prefill_route_sort.b256MaxTiles(@intCast(max_ta)));
    const tiles_buf = try arena.allocTensor(&.{ max_tiles, 4 }, .uint32);
    const tcount = try arena.allocTensor(&.{1}, .uint32);
    const rmap_buf = try arena.allocTensor(&.{max_ta}, .uint32);
    const order_buf = try arena.allocTensor(&.{max_ta}, .uint32);
    const tg_cnt = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.prefill_route_sort.B256_NTG * turbonax_nax_int8.prefill_route_sort.E_DIM)}, .uint32);
    const tg_base = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.prefill_route_sort.B256_NTG * turbonax_nax_int8.prefill_route_sort.E_DIM)}, .uint32);
    const sg_off = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.prefill_route_sort.B256_NTG * turbonax_nax_int8.prefill_route_sort.B256_NSG * turbonax_nax_int8.prefill_route_sort.E_DIM)}, .uint32);
    const moe_mid_buf = try arena.allocTensor(&.{ max_ta, 512 }, .bfloat16);
    const moe_mid_q_buf = try arena.allocTensor(&.{ max_ta, 512 }, .int8);
    const moe_mid_s_buf = try arena.allocTensor(&.{ 2, max_ta }, .float32);
    const y2_acc_buf = try arena.allocTensor(&.{ max_m, 2048 }, .int32);
    const ovf_idx = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.moe_det5_finalize.DET5_MAX_OVF)}, .uint32);
    const ovf_val = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.moe_det5_finalize.DET5_MAX_OVF)}, .int32);
    const ovf_cnt = try arena.allocTensor(&.{1}, .uint32);
    const ht_key = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.moe_det5_finalize.DET5_HT_SIZE)}, .uint32);
    const ht_val = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.moe_det5_finalize.DET5_HT_SIZE)}, .int32);
    const ovf_bloom = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.moe_det5_finalize.DET5_BLOOM_WORDS)}, .uint32);
    const ht_stat = try arena.allocTensor(&.{1}, .uint32);

    for ([_]i32{ 64, 81, 82, 128 }) |m_tot| {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try encodeCoopH8Range(
            ctx,
            &enc,
            m_tot,
            try viewAt(x_all, 0, &.{ m_tot, 2048 }, .bfloat16),
            try viewAt(inds_all, 0, &.{m_tot * 8}, .uint32),
            try viewAt(scores_all, 0, &.{m_tot * 8}, .bfloat16),
            try viewAt(sg_all, 0, &.{m_tot}, .bfloat16),
            try viewAt(sh_down_all, 0, &.{ m_tot, 2048 }, .bfloat16),
            gu_w,
            gu_s_enb,
            dn_w,
            dn_s_enb,
            try viewAt(out_big, 0, &.{ m_tot, 2048 }, .bfloat16),
            xq_buf,
            xs_buf,
            tiles_buf,
            tcount,
            rmap_buf,
            order_buf,
            tg_cnt,
            tg_base,
            sg_off,
            moe_mid_buf,
            moe_mid_q_buf,
            moe_mid_s_buf,
            y2_acc_buf,
            ovf_idx,
            ovf_val,
            ovf_cnt,
            ht_key,
            ht_val,
            ovf_bloom,
            ht_stat,
        );

        var row: i32 = 0;
        while (row < m_tot) {
            const bm: i32 = @min(32, m_tot - row);
            const ru: usize = @intCast(row);
            try encodeCoopH8Range(
                ctx,
                &enc,
                bm,
                try viewAt(x_all, ru * 2048 * 2, &.{ bm, 2048 }, .bfloat16),
                try viewAt(inds_all, ru * 8 * 4, &.{bm * 8}, .uint32),
                try viewAt(scores_all, ru * 8 * 2, &.{bm * 8}, .bfloat16),
                try viewAt(sg_all, ru * 2, &.{bm}, .bfloat16),
                try viewAt(sh_down_all, ru * 2048 * 2, &.{ bm, 2048 }, .bfloat16),
                gu_w,
                gu_s_enb,
                dn_w,
                dn_s_enb,
                try viewAt(out_ref, ru * 2048 * 2, &.{ bm, 2048 }, .bfloat16),
                xq_buf,
                xs_buf,
                tiles_buf,
                tcount,
                rmap_buf,
                order_buf,
                tg_cnt,
                tg_base,
                sg_off,
                moe_mid_buf,
                moe_mid_q_buf,
                moe_mid_s_buf,
                y2_acc_buf,
                ovf_idx,
                ovf_val,
                ovf_cnt,
                ht_key,
                ht_val,
                ovf_bloom,
                ht_stat,
            );
            row += bm;
        }
        enc.end();
        _ = try cb.commitAndWait();

        // Strict bit-exact 0-ULP check on HINT8 Coop MoE (256 distinct experts, deterministic DET5).
        var lbl: [96]u8 = undefined;
        const s = std.fmt.bufPrint(&lbl, "MOE_COOP_H8 M={d} vs tiled32 (256 distinct experts)", .{m_tot}) catch "MOE_COOP_H8";
        try expectBitExactBf16(
            s,
            try viewAt(out_big, 0, &.{ m_tot, 2048 }, .bfloat16),
            try viewAt(out_ref, 0, &.{ m_tot, 2048 }, .bfloat16),
        );
    }
}

fn encodeHybridH4lRange(
    ctx: *qs.Context,
    enc: *qs.Encoder,
    m: i32,
    x_rot_sl: qs.Tensor,
    inds_sl: qs.Tensor,
    scores_2d_sl: qs.Tensor,
    sg_sl: qs.Tensor,
    sh_down_sl: qs.Tensor,
    gu_w: qs.Tensor,
    gu_m: qs.Tensor,
    gu_s_enb: qs.Tensor,
    dn_w: qs.Tensor,
    dn_m: qs.Tensor,
    dn_s_enb: qs.Tensor,
    sgu_w: qs.Tensor,
    sgu_s: qs.Tensor,
    sdn_w: qs.Tensor,
    sdn_s: qs.Tensor,
    out_sl: qs.Tensor,
    hyb_ae_buf: qs.Tensor,
    hyb_eo_buf: qs.Tensor,
    hyb_na: qs.Tensor,
    hyb_sp_buf: qs.Tensor,
    hyb_ip_buf: qs.Tensor,
    hyb_ht_buf: qs.Tensor,
    hyb_hm: qs.Tensor,
    y1_buf: qs.Tensor,
    mid_buf: qs.Tensor,
    y2_buf: qs.Tensor,
    u_sw_buf: qs.Tensor,
    u_act_buf: qs.Tensor,
) !void {
    const ta: i32 = m * 8;
    const ta_u32: u32 = @intCast(ta);
    const max_u: i32 = @intCast(@min(ta_u32, 256));
    const max_ht: i32 = @intCast(turbonax_nax_int8.moe_route_gate.hybridMaxHotTiles(ta_u32));
    const hyb_ae = try viewAt(hyb_ae_buf, 0, &.{max_u}, .uint32);
    const hyb_eo = try viewAt(hyb_eo_buf, 0, &.{max_u + 1}, .uint32);
    const hyb_sp = try viewAt(hyb_sp_buf, 0, &.{ta}, .uint32);
    const hyb_ip = try viewAt(hyb_ip_buf, 0, &.{ta}, .uint32);
    const hyb_ht = try viewAt(hyb_ht_buf, 0, &.{ max_ht, 4 }, .uint32);
    const y1 = try viewAt(y1_buf, 0, &.{ ta, 1024 }, .bfloat16);
    const mid = try viewAt(mid_buf, 0, &.{ ta, 512 }, .bfloat16);
    const y2 = try viewAt(y2_buf, 0, &.{ ta, 2048 }, .bfloat16);

    if (m <= 16) {
        const m_u32: u32 = @intCast(m);
        const sw_elems: i32 = @intCast(turbonax_nax_int8.moe_unified.verifySwScratchElems(.hint4l, m_u32, 512, 512));
        const act_elems: i32 = @intCast(turbonax_nax_int8.moe_unified.verifyActScratchElems(.hint4l, m_u32, 512, 512));
        const sw_sl = try viewAt(u_sw_buf, 0, &.{sw_elems}, .float32);
        const act_sl = try viewAt(u_act_buf, 0, &.{act_elems}, .bfloat16);
        const scores_1d = try viewAt(scores_2d_sl, 0, &.{ta}, .bfloat16);
        if (m_u32 == 1) {
            _ = try turbonax_nax_int8.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, enc, .{
                .pack = .hint4l,
                .k_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 256,
                .x_in = x_rot_sl,
                .inds = inds_sl,
                .w_q = gu_w,
                .w_ms = gu_m,
                .w_s = gu_s_enb,
                .w_sgu = sgu_w,
                .ws_sgu = sgu_s,
                .sw_scratch_f32 = sw_sl,
                .act_out = act_sl,
            });
            enc.memoryBarrierBuffers();
            _ = try turbonax_nax_int8.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, enc, .{
                .pack = .hint4l,
                .h_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 256,
                .act_in = act_sl,
                .inds = inds_sl,
                .scores = scores_1d,
                .gate = sg_sl,
                .w_q = dn_w,
                .w_ms = dn_m,
                .w_s = dn_s_enb,
                .w_sdn = sdn_w,
                .ws_sdn = sdn_s,
                .out = out_sl,
            });
        } else {
            _ = try turbonax_nax_int8.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, enc, .{
                .pack = .hint4l,
                .m_rows = m_u32,
                .k_dim = 2048,
                .h_dim = 2048,
                .inter = 512,
                .ns = 512,
                .e_dim = 256,
                .x_in = x_rot_sl,
                .inds = inds_sl,
                .scores = scores_1d,
                .gate = sg_sl,
                .w_gu_q = gu_w,
                .w_gu_ms = gu_m,
                .w_gu_s = gu_s_enb,
                .w_sgu = sgu_w,
                .ws_sgu = sgu_s,
                .w_dn_q = dn_w,
                .w_dn_ms = dn_m,
                .w_dn_s = dn_s_enb,
                .w_sdn = sdn_w,
                .ws_sdn = sdn_s,
                .sw_scratch_f32 = sw_sl,
                .act_scratch = act_sl,
                .out = out_sl,
            });
        }
        enc.memoryBarrierBuffers();
    } else {
        _ = try turbonax_nax_int8.moe_route_gate.encodeMoeGroupSmallMHybrid(ctx.dev, &ctx.pipelines, enc, .{
            .inds = inds_sl,
            .active_exp = hyb_ae,
            .exp_off = hyb_eo,
            .num_active = hyb_na,
            .sorted_pair = hyb_sp,
            .inv_pair = hyb_ip,
            .hot_tiles = hyb_ht,
            .hot_meta = hyb_hm,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_nax_int8.hint4l_moe_hybrid.encodeHint4lMoeColdS1(ctx.dev, &ctx.pipelines, enc, .{
            .x_rot = x_rot_sl,
            .w = gu_w,
            .ms = gu_m,
            .ws = gu_s_enb,
            .active_exp = hyb_ae,
            .exp_off = hyb_eo,
            .num_active = hyb_na,
            .sorted_pair = hyb_sp,
            .hot_meta = hyb_hm,
            .y = y1,
        });
        _ = try turbonax_nax_int8.hint4l_moe_hybrid.encodeHint4lMoeHotS1(ctx.dev, &ctx.pipelines, enc, .{
            .x_rot = x_rot_sl,
            .w = gu_w,
            .ms = gu_m,
            .ws = gu_s_enb,
            .sorted_pair = hyb_sp,
            .hot_tiles = hyb_ht,
            .hot_meta = hyb_hm,
            .y = y1,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_nax_int8.swiglu_rot.encodeSwigluRot(ctx.dev, &ctx.pipelines, enc, .{ .y1 = y1, .act_rot = mid });
        enc.memoryBarrierBuffers();
        _ = try turbonax_nax_int8.hint4l_moe_hybrid.encodeHint4lMoeColdS2(ctx.dev, &ctx.pipelines, enc, .{
            .x_rot = mid,
            .w = dn_w,
            .ms = dn_m,
            .ws = dn_s_enb,
            .active_exp = hyb_ae,
            .exp_off = hyb_eo,
            .num_active = hyb_na,
            .sorted_pair = hyb_sp,
            .scores = scores_2d_sl,
            .hot_meta = hyb_hm,
            .y = y2,
        });
        _ = try turbonax_nax_int8.hint4l_moe_hybrid.encodeHint4lMoeHotS2(ctx.dev, &ctx.pipelines, enc, .{
            .act_rot = mid,
            .w = dn_w,
            .ms = dn_m,
            .ws = dn_s_enb,
            .sorted_pair = hyb_sp,
            .scores = scores_2d_sl,
            .hot_tiles = hyb_ht,
            .hot_meta = hyb_hm,
            .y = y2,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_nax_int8.sum_topk_shared.encodeSumTopkSharedInv(ctx.dev, &ctx.pipelines, enc, .{
            .y_pairs = y2,
            .inv_pair = hyb_ip,
            .shared = sh_down_sl,
            .gate = sg_sl,
            .out = out_sl,
        });
        enc.memoryBarrierBuffers();
    }
}

fn runMoeHybridH4lChecks(ctx: *qs.Context) !void {
    // Allocate 256 COMPLETELY DISTINCT HINT4L experts (varied weights + microscales + block scales)
    // plus real HINT8 shared expert weights, and test M = 64, 81, 82, 128 Hybrid vs BOTH tiled
    // M = 32 Hybrid AND tiled M = 1..16 Form-2 Unified HINT4L (`encodeMoeUnifiedVerify`/`Decode`).
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    const gu_w = try arena.allocTensor(&.{ 256, 1024, 1024 }, .uint8);
    const gu_m = try arena.allocTensor(&.{ 256, 1024, 8 }, .uint64);
    const gu_s_enb = try arena.allocTensor(&.{ 256, 1024, 8 }, .float32);
    const dn_w = try arena.allocTensor(&.{ 256, 2048, 256 }, .uint8);
    const dn_m = try arena.allocTensor(&.{ 256, 2048, 2 }, .uint64);
    const dn_s_enb = try arena.allocTensor(&.{ 256, 2048, 2 }, .float32);
    const sgu_w = try arena.allocTensor(&.{ 1024, 2048 }, .int8);
    const sgu_s = try arena.allocTensor(&.{ 8, 1024 }, .float32);
    const sdn_w = try arena.allocTensor(&.{ 2048, 512 }, .int8);
    const sdn_s = try arena.allocTensor(&.{ 2, 2048 }, .float32);
    fillU8(gu_w, 0xB301);
    fillU64MicroscalesVaried(gu_m, 0xB302);
    fillF32Varied(gu_s_enb, 0xB303, 0.0015, 0.0007);
    fillU8(dn_w, 0xB304);
    fillU64MicroscalesVaried(dn_m, 0xB305);
    fillF32Varied(dn_s_enb, 0xB306, 0.0015, 0.0007);
    fillI8(sgu_w, 0xB307);
    fillF32Varied(sgu_s, 0xB308, 0.0015, 0.0005);
    fillI8(sdn_w, 0xB309);
    fillF32Varied(sdn_s, 0xB30A, 0.0015, 0.0005);

    const max_m: i32 = 128;
    const max_ta: i32 = max_m * 8;
    const x_rot_all = try arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{max_ta}, .uint32);
    const scores_all = try arena.allocTensor(&.{ max_m, 8 }, .bfloat16);
    const sg_all = try arena.allocTensor(&.{max_m}, .bfloat16);
    const sh_gu_all = try arena.allocTensor(&.{ max_m, 1024 }, .bfloat16);
    const sh_act_all = try arena.allocTensor(&.{ max_m, 512 }, .bfloat16);
    const sh_down_all = try arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
    fillBf16(x_rot_all.hostSlice(u16).?, 0xB310, 0.5);
    fillHotColdInds(inds_all.hostSlice(u32).?, @intCast(max_m), 0xB311);
    fillBf16Varied(scores_all, 0xB312, 0.125, 0.08);
    fillBf16(sg_all.hostSlice(u16).?, 0xB313, 1.0);
    // Compute `sh_down_all` once from `(sgu_w, sgu_s, sdn_w, sdn_s)` so Hybrid (`SumTopkSharedInv`)
    // and Form-2 Unified (`encodeMoeUnifiedVerify`) evaluate identical shared-expert outputs.
    {
        var sh_cb = try ctx.beginCommandBuffer(false);
        defer sh_cb.release();
        var sh_enc = try sh_cb.beginComputeConcurrent();
        var r_sh: i32 = 0;
        while (r_sh < max_m) {
            const bm: i32 = @min(8, max_m - r_sh);
            const ru: usize = @intCast(r_sh);
            _ = try turbonax_nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &sh_enc, .{
                .x_in = try viewAt(x_rot_all, ru * 2048 * 2, &.{ bm, 2048 }, .bfloat16),
                .w_q = sgu_w,
                .w_s = sgu_s,
                .y_out = try viewAt(sh_gu_all, ru * 1024 * 2, &.{ bm, 1024 }, .bfloat16),
            });
            r_sh += bm;
        }
        sh_enc.memoryBarrierBuffers();
        _ = try turbonax_nax_int8.swiglu_rot.encodeSwigluRot(ctx.dev, &ctx.pipelines, &sh_enc, .{
            .y1 = sh_gu_all,
            .act_rot = sh_act_all,
        });
        sh_enc.memoryBarrierBuffers();
        r_sh = 0;
        while (r_sh < max_m) {
            const bm: i32 = @min(8, max_m - r_sh);
            const ru: usize = @intCast(r_sh);
            _ = try turbonax_nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &sh_enc, .{
                .x_in = try viewAt(sh_act_all, ru * 512 * 2, &.{ bm, 512 }, .bfloat16),
                .w_q = sdn_w,
                .w_s = sdn_s,
                .y_out = try viewAt(sh_down_all, ru * 2048 * 2, &.{ bm, 2048 }, .bfloat16),
            });
            r_sh += bm;
        }
        sh_enc.end();
        _ = try sh_cb.commitAndWait();
    }

    const out_big = try arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
    const out_ref32 = try arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
    const out_ref16 = try arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);

    const max_ht: i32 = @intCast(turbonax_nax_int8.moe_route_gate.hybridMaxHotTiles(@intCast(max_ta)));
    const hyb_ae_buf = try arena.allocTensor(&.{256}, .uint32);
    const hyb_eo_buf = try arena.allocTensor(&.{257}, .uint32);
    const hyb_na = try arena.allocTensor(&.{1}, .uint32);
    const hyb_sp_buf = try arena.allocTensor(&.{max_ta}, .uint32);
    const hyb_ip_buf = try arena.allocTensor(&.{max_ta}, .uint32);
    const hyb_ht_buf = try arena.allocTensor(&.{ max_ht, 4 }, .uint32);
    const hyb_hm = try arena.allocTensor(&.{2}, .uint32);
    const y1_buf = try arena.allocTensor(&.{ max_ta, 1024 }, .bfloat16);
    const mid_buf = try arena.allocTensor(&.{ max_ta, 512 }, .bfloat16);
    const y2_buf = try arena.allocTensor(&.{ max_ta, 2048 }, .bfloat16);
    const u_sw_buf = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.moe_unified.verifySwScratchElems(.hint4l, 16, 512, 512))}, .float32);
    const u_act_buf = try arena.allocTensor(&.{@intCast(turbonax_nax_int8.moe_unified.verifyActScratchElems(.hint4l, 16, 512, 512))}, .bfloat16);

    for ([_]i32{ 64, 81, 82, 128 }) |m_tot| {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try encodeHybridH4lRange(
            ctx,
            &enc,
            m_tot,
            try viewAt(x_rot_all, 0, &.{ m_tot, 2048 }, .bfloat16),
            try viewAt(inds_all, 0, &.{m_tot * 8}, .uint32),
            try viewAt(scores_all, 0, &.{ m_tot, 8 }, .bfloat16),
            try viewAt(sg_all, 0, &.{m_tot}, .bfloat16),
            try viewAt(sh_down_all, 0, &.{ m_tot, 2048 }, .bfloat16),
            gu_w,
            gu_m,
            gu_s_enb,
            dn_w,
            dn_m,
            dn_s_enb,
            sgu_w,
            sgu_s,
            sdn_w,
            sdn_s,
            try viewAt(out_big, 0, &.{ m_tot, 2048 }, .bfloat16),
            hyb_ae_buf,
            hyb_eo_buf,
            hyb_na,
            hyb_sp_buf,
            hyb_ip_buf,
            hyb_ht_buf,
            hyb_hm,
            y1_buf,
            mid_buf,
            y2_buf,
            u_sw_buf,
            u_act_buf,
        );

        for ([_]struct { tile: i32, dst: qs.Tensor }{
            .{ .tile = 32, .dst = out_ref32 },
            .{ .tile = 16, .dst = out_ref16 },
        }) |ref_cfg| {
            var row: i32 = 0;
            while (row < m_tot) {
                const rem = m_tot - row;
                const bm: i32 = @min(ref_cfg.tile, rem);
                const ru: usize = @intCast(row);
                try encodeHybridH4lRange(
                    ctx,
                    &enc,
                    bm,
                    try viewAt(x_rot_all, ru * 2048 * 2, &.{ bm, 2048 }, .bfloat16),
                    try viewAt(inds_all, ru * 8 * 4, &.{bm * 8}, .uint32),
                    try viewAt(scores_all, ru * 8 * 2, &.{ bm, 8 }, .bfloat16),
                    try viewAt(sg_all, ru * 2, &.{bm}, .bfloat16),
                    try viewAt(sh_down_all, ru * 2048 * 2, &.{ bm, 2048 }, .bfloat16),
                    gu_w,
                    gu_m,
                    gu_s_enb,
                    dn_w,
                    dn_m,
                    dn_s_enb,
                    sgu_w,
                    sgu_s,
                    sdn_w,
                    sdn_s,
                    try viewAt(ref_cfg.dst, ru * 2048 * 2, &.{ bm, 2048 }, .bfloat16),
                    hyb_ae_buf,
                    hyb_eo_buf,
                    hyb_na,
                    hyb_sp_buf,
                    hyb_ip_buf,
                    hyb_ht_buf,
                    hyb_hm,
                    y1_buf,
                    mid_buf,
                    y2_buf,
                    u_sw_buf,
                    u_act_buf,
                );
                row += bm;
            }
        }
        enc.end();
        _ = try cb.commitAndWait();

        // Derived relative bound for HINT4L Hybrid vs tiled M=32 Hybrid and M=1..16 Form-2 Unified:
        // Hot tiles (>=4 tokens/expert) use 4-row NAX accumulation order vs per-row Cold/Unified
        // accumulation before BF16 cast -> <= 3 BF16 ULPs of peak output magnitude.
        const out_big_v = try viewAt(out_big, 0, &.{ m_tot, 2048 }, .bfloat16);
        const out_ref32_v = try viewAt(out_ref32, 0, &.{ m_tot, 2048 }, .bfloat16);
        const out_ref16_v = try viewAt(out_ref16, 0, &.{ m_tot, 2048 }, .bfloat16);
        const d32 = maxAbsBf16(out_big_v, out_ref32_v);
        const d16 = maxAbsBf16(out_big_v, out_ref16_v);
        const mag = @max(maxMagBf16(out_ref32_v), 1e-3);
        const bound = 3.0 * BF16_ULP * mag;
        var lbl: [112]u8 = undefined;
        const s = std.fmt.bufPrint(&lbl, "MOE_HYBRID_H4L M={d} (vs32={d:.5} vs16uni={d:.5} mag={d:.3})", .{ m_tot, d32, d16, mag }) catch "MOE_HYBRID_H4L";
        try expectClose(s, @max(d32, d16), bound, true);

        // Inline defect-rejection proof (once, on M=82):
        // Permuting expert index 0 -> 1 on a single hot slot must exceed bound by >10x.
        if (m_tot == 82) {
            const inds_bug = try arena.allocTensor(&.{82 * 8}, .uint32);
            @memcpy(inds_bug.hostSlice(u32).?, inds_all.hostSlice(u32).?[0 .. 82 * 8]);
            for (0..82) |t| inds_bug.hostSlice(u32).?[t * 8] = 1; // corrupt hot expert 0 -> 1
            const out_bug = try arena.allocTensor(&.{ 82, 2048 }, .bfloat16);
            var cb_b = try ctx.beginCommandBuffer(false);
            defer cb_b.release();
            var enc_b = try cb_b.beginComputeConcurrent();
            try encodeHybridH4lRange(
                ctx,
                &enc_b,
                82,
                try viewAt(x_rot_all, 0, &.{ 82, 2048 }, .bfloat16),
                inds_bug,
                try viewAt(scores_all, 0, &.{ 82, 8 }, .bfloat16),
                try viewAt(sg_all, 0, &.{82}, .bfloat16),
                try viewAt(sh_down_all, 0, &.{ 82, 2048 }, .bfloat16),
                gu_w,
                gu_m,
                gu_s_enb,
                dn_w,
                dn_m,
                dn_s_enb,
                sgu_w,
                sgu_s,
                sdn_w,
                sdn_s,
                out_bug,
                hyb_ae_buf,
                hyb_eo_buf,
                hyb_na,
                hyb_sp_buf,
                hyb_ip_buf,
                hyb_ht_buf,
                hyb_hm,
                y1_buf,
                mid_buf,
                y2_buf,
                u_sw_buf,
                u_act_buf,
            );
            enc_b.end();
            _ = try cb_b.commitAndWait();
            try expectDefectRejected("MOE_HYBRID_wrong_hot_expert", maxAbsBf16(out_bug, out_ref32_v), bound, 10.0);
        }
    }
}

// =============================================================================
// 2. Full Model Harness (Fast Shared Weights, Separated Router, Phase 1A+1B)
// =============================================================================

const MAX_LAYERS: usize = 8;

const SlotN = struct {
    n_gdn: usize,
    n_full: usize,
    has_ple: bool,
    gdn_st: [MAX_LAYERS]qwen4.quickweights.GdnStateDvDk,
    gdn_st_alt: [MAX_LAYERS]qwen4.quickweights.GdnStateDvDk,
    gdn_cv: [MAX_LAYERS]qs.Tensor,
    gdn_cv_alt: [MAX_LAYERS]qs.Tensor,
    kvk: [MAX_LAYERS]qs.Tensor,
    kvv: [MAX_LAYERS]qs.Tensor,
    qkp: [MAX_LAYERS]qs.Tensor,
    qkt: [MAX_LAYERS]qs.Tensor,
    qtl: [MAX_LAYERS]u32,
    qnb: [MAX_LAYERS]u32,
    ple_cs: ?qs.Tensor,
    ple_cs_alt: ?qs.Tensor,
    logits: qs.Tensor,

    fn init(a: *qs.Arena, n_gdn: usize, n_full: usize, has_ple: bool, cw: u32, v_sz: usize) !@This() {
        var self: @This() = .{
            .n_gdn = n_gdn,
            .n_full = n_full,
            .has_ple = has_ple,
            .gdn_st = undefined,
            .gdn_st_alt = undefined,
            .gdn_cv = undefined,
            .gdn_cv_alt = undefined,
            .kvk = undefined,
            .kvv = undefined,
            .qkp = undefined,
            .qkt = undefined,
            .qtl = @splat(0),
            .qnb = @splat(0),
            .ple_cs = if (has_ple) try a.allocTensor(&.{ 1, 9, 8192 }, .bfloat16) else null,
            .ple_cs_alt = if (has_ple) try a.allocTensor(&.{ 1, 9, 8192 }, .bfloat16) else null,
            .logits = try a.allocTensor(&.{ 1, @intCast(v_sz) }, .float32),
        };
        for (0..n_gdn) |i| {
            self.gdn_st[i] = .{ .raw = try a.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
            self.gdn_st_alt[i] = .{ .raw = try a.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16) };
            self.gdn_cv[i] = try a.allocTensor(&.{ 3, 8192 }, .bfloat16);
            self.gdn_cv_alt[i] = try a.allocTensor(&.{ 3, 8192 }, .bfloat16);
        }
        for (0..n_full) |i| {
            self.kvk[i] = try a.allocTensor(&.{ 1, 2, @intCast(cw), 256 }, .bfloat16);
            self.kvv[i] = try a.allocTensor(&.{ 1, 2, @intCast(cw), 256 }, .bfloat16);
            self.qkp[i] = try a.allocTensor(&.{ @intCast(cw / 4), 128 }, .bfloat16);
            self.qkt[i] = try a.allocTensor(&.{ 4, 128 }, .bfloat16);
        }
        return self;
    }

    fn reset(self: *@This()) qwen4.routes.forward_dataflow.SlotDataflowState {
        for (0..self.n_gdn) |i| {
            @memset(self.gdn_st[i].raw.hostSlice(u16).?, 0);
            @memset(self.gdn_st_alt[i].raw.hostSlice(u16).?, 0);
            @memset(self.gdn_cv[i].hostSlice(u16).?, 0);
            @memset(self.gdn_cv_alt[i].hostSlice(u16).?, 0);
        }
        for (0..self.n_full) |i| {
            @memset(self.kvk[i].hostSlice(u16).?, 0);
            @memset(self.kvv[i].hostSlice(u16).?, 0);
            @memset(self.qkp[i].hostSlice(u16).?, 0);
            @memset(self.qkt[i].hostSlice(u16).?, 0);
            self.qtl[i] = 0;
            self.qnb[i] = 0;
        }
        if (self.ple_cs) |pcs| @memset(pcs.hostSlice(u16).?, 0);
        if (self.ple_cs_alt) |pcs| @memset(pcs.hostSlice(u16).?, 0);
        @memset(self.logits.hostSlice(f32).?, 0.0);
        return .{
            .gdn_states = self.gdn_st[0..self.n_gdn],
            .gdn_conv_states = self.gdn_cv[0..self.n_gdn],
            .gdn_states_alt = if (self.n_gdn > 0) self.gdn_st_alt[0..self.n_gdn] else null,
            .gdn_conv_states_alt = if (self.n_gdn > 0) self.gdn_cv_alt[0..self.n_gdn] else null,
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = self.kvk[0..self.n_full],
            .kv_v_caches = self.kvv[0..self.n_full],
            .qsa_k_pools = self.qkp[0..self.n_full],
            .qsa_k_raw_tails = self.qkt[0..self.n_full],
            .qsa_k_tail_lens = self.qtl[0..self.n_full],
            .qsa_nb_cached = self.qnb[0..self.n_full],
            .ple_conv_state = self.ple_cs,
            .ple_conv_state_alt = self.ple_cs_alt,
            .ple_conv_buf_idx = 0,
            .ple_conv_valid = false,
            .ple_prev_toks = @splat(0),
            .ple_prev_valid = false,
            .kv_pos = 0,
            .logits_f32 = self.logits,
        };
    }
};

fn runPromptChunked(
    ctx: *qs.Context,
    sc_arena: *qs.Arena,
    weights: *const qwen4.model_weights.LoadedQwen4Weights,
    cfg: qwen4.config.Config,
    ple_nh: ?*const qwen4.ple_hash.NgramHash,
    slot_b: *SlotN,
    prompt: []const u32,
    chunk_sz: usize,
    tail_decode_one: bool,
    out_logits: []f32,
) !void {
    var slot = slot_b.reset();
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    const prefix_len: usize = if (tail_decode_one and prompt.len > 1) prompt.len - 1 else prompt.len;
    var pos: usize = 0;
    while (pos < prefix_len) {
        const end = @min(pos + chunk_sz, prefix_len);
        const is_last = (!tail_decode_one) and (end == prefix_len);
        try sc_arena.reset();
        _ = try qwen4.routes.forward_dataflow.executeForwardStep(
            qwen4.fc_dispatch.FcContext.runtimeOnly(ctx),
            sc_arena,
            weights,
            cfg,
            .hint8,
            .prefill,
            prompt[pos..end],
            &slot,
            is_last,
            null,
            ple_nh,
            &tel,
        );
        pos = end;
    }
    if (tail_decode_one and prompt.len > 1) {
        try sc_arena.reset();
        _ = try qwen4.routes.forward_dataflow.executeForwardStep(
            qwen4.fc_dispatch.FcContext.runtimeOnly(ctx),
            sc_arena,
            weights,
            cfg,
            .hint8,
            .decode_batch,
            prompt[prompt.len - 1 .. prompt.len],
            &slot,
            true,
            null,
            ple_nh,
            &tel,
        );
    }
    @memcpy(out_logits, slot.logits_f32.hostSlice(f32).?[0..out_logits.len]);
}

fn maxAbsSlice(vals: []const f32) f32 {
    var m: f32 = 0.0;
    for (vals) |v| {
        const a = @abs(v);
        if (a > m) m = a;
    }
    return m;
}

const ModelSuiteOpts = struct {
    n_layers: u32,
    full_interval: u32,
    has_ple: bool,
    ple_idx: u32,
    is_hint4l: bool,
    ref_chunk: usize = 32,
    chunks_82: []const usize = &.{},
    chunks_128: []const usize = &.{},
    test_p160_c80: bool = false,
    test_boundary_defect: bool = false,
    ple_cont_golden: ?*const PleContGolden = null,
};

fn derivedModelBound(n_layers: u32, ref_mag: f32, same_regime: bool) f32 {
    // Derived relative random-walk rounding bound across `L` stacked layers of peak magnitude `ref_mag`:
    //   - Same quant regime (c in {16, 64} vs ref=32): per-layer BF16 intermediate + summation-order
    //     noise accumulates as O(sqrt(L)) -> 5 * sqrt(L) * BF16_ULP * ref_mag (~7.8% at L=4, ~11.0% at L=8).
    //   - Cross-regime (c in {1, 12} W8A16 vs W8A8; c in {80, 82, 128} HC Prefill INT8 bottleneck
    //     vs FP32 HC): adds INT8 step `U_I8 = 1/127` -> sqrt(L) * (4 * BF16_ULP + 3.5 * U_I8) * ref_mag.
    const sqrt_l: f32 = @sqrt(@as(f32, @floatFromInt(n_layers)));
    const mag = @max(ref_mag, 0.25);
    return if (same_regime)
        sqrt_l * (5.0 * BF16_ULP) * mag
    else
        sqrt_l * (4.0 * BF16_ULP + 3.5 * U_I8) * mag;
}

fn runModelSuite(comptime label_prefix: []const u8, opts: ModelSuiteOpts) !void {
    const n_layers = opts.n_layers;
    const full_interval = opts.full_interval;
    const has_ple = opts.has_ple;
    const ple_idx = opts.ple_idx;
    const is_hint4l = opts.is_hint4l;
    const separated_router = true;
    const zero_routed_experts = false;
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const vocab: usize = 512;
    const ctx_win: u32 = 256;
    const cfg = qwen4.served_model.withServedSizes(.{
        .vocab_size = @intCast(vocab),
        .num_hidden_layers = n_layers,
        .max_position_embeddings = ctx_win,
        .full_attention_interval = full_interval,
        .has_ple = has_ple,
        .ple_layer_idx = ple_idx,
        .ple_conv_kernel = 4,
        .ple = .{
            .ngram_size = 3,
            .heads_per_ngram = 4,
            .ngram_vocab_size_base = 1024,
            .divisible_by = 512,
            .split_parts = 1,
            .seed = 10007,
        },
        .gdn_state_f32 = qwen4.config.gdnStateF32ForTrunk(.hint8),
        .hint8 = .{ .is_hint4l_experts = is_hint4l, .block_size = 256, .hadamard = 256 },
    });

    var w_arena = try ctx.createArena(1280 * 1024 * 1024);
    defer w_arena.deinit();

    const embed_t = try w_arena.allocTensor(&.{ @intCast(vocab), 2048 }, .bfloat16);
    fillBf16(embed_t.hostSlice(u16).?, 0xC101, 0.25);
    const lm_head = try allocH8(&w_arena, @intCast(vocab), 2048, 0xC102, 0.0012);
    const hc_attn = try makeHc(&w_arena, true, 0xC110);
    const hc_mlp = try makeHc(&w_arena, true, 0xC120);
    const final_mixer = try makeHc(&w_arena, false, 0xC130);

    // GDN block
    const gdn_qkvz = try allocH8(&w_arena, 12288, 2048, 0xC201, 0.0025);
    const gdn_qkv = try allocH8(&w_arena, 8192, 2048, 0xC201, 0.0025);
    const gdn_z = try allocH8(&w_arena, 4096, 2048, 0xC202, 0.0025);
    copyJoinedH8(gdn_qkvz, &.{ gdn_qkv, gdn_z });
    const gdn_ab = try allocBf(&w_arena, 64, 2048, 0xC203, 0.04);
    const gdn_a = try allocBf(&w_arena, 32, 2048, 0xC203, 0.04);
    const gdn_b = try allocBf(&w_arena, 32, 2048, 0xC204, 0.04);
    @memcpy(gdn_ab.bf16.hostSlice(u16).?[0 .. 32 * 2048], gdn_a.bf16.hostSlice(u16).?);
    @memcpy(gdn_ab.bf16.hostSlice(u16).?[32 * 2048 ..], gdn_b.bf16.hostSlice(u16).?);
    const gdn_ab_t = try w_arena.allocTensor(&.{ 2048, 64 }, .bfloat16);
    {
        const s = gdn_ab.bf16.hostSlice(u16).?;
        const d = gdn_ab_t.hostSlice(u16).?;
        for (0..64) |r| for (0..2048) |c| {
            d[c * 64 + r] = s[r * 2048 + c];
        };
    }
    const gdn_conv = try w_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    fillBf16(gdn_conv.hostSlice(u16).?, 0xC205, 0.15);
    const gdn_alog_f32 = try w_arena.allocTensor(&.{32}, .float32);
    const gdn_alog_bf16 = try w_arena.allocTensor(&.{32}, .bfloat16);
    fillF32Varied(gdn_alog_f32, 0xC207, -0.25, 0.35);
    for (gdn_alog_f32.hostSlice(f32).?, gdn_alog_bf16.hostSlice(u16).?) |fv, *bv| bv.* = qs.f32ToBf16(fv);
    const gdn_dt = try w_arena.allocTensor(&.{32}, .bfloat16);
    fillBf16Varied(gdn_dt, 0xC208, 0.1, 0.4);
    const gdn_nw = try w_arena.allocTensor(&.{128}, .bfloat16);
    fillBf16Varied(gdn_nw, 0xC209, 1.0, 0.35);
    const gdn_block: qwen4.model_weights.GdnTensorBlock = .{
        .in_proj_qkv = gdn_qkv,
        .in_proj_z = gdn_z,
        .in_proj_a = gdn_a,
        .in_proj_b = gdn_b,
        .in_proj_qkvz = gdn_qkvz,
        .in_proj_ab = gdn_ab,
        .in_proj_ab_t = .{ .raw = gdn_ab_t },
        .out_proj = try allocH8(&w_arena, 2048, 4096, 0xC206, 0.0025),
        .conv1d_w = gdn_conv,
        .a_log = gdn_alog_f32,
        .a_log_bf16 = gdn_alog_bf16,
        .dt_bias = gdn_dt,
        .norm_w = gdn_nw,
    };

    // Full-Attn block
    const jqkvi = try allocH8(&w_arena, 9856, 2048, 0xC301, 0.0025);
    const q_p = try allocH8(&w_arena, 8192, 2048, 0xC310, 0.0025);
    const k_p = try allocH8(&w_arena, 512, 2048, 0xC311, 0.0025);
    const v_p = try allocH8(&w_arena, 512, 2048, 0xC312, 0.0025);
    const idx_p = try allocH8(&w_arena, 640, 2048, 0xC313, 0.0025);
    copyJoinedH8(jqkvi, &.{ q_p, k_p, v_p, idx_p });
    const qn = try w_arena.allocTensor(&.{256}, .bfloat16);
    const kn = try w_arena.allocTensor(&.{256}, .bfloat16);
    const iqn = try w_arena.allocTensor(&.{128}, .bfloat16);
    const ikn = try w_arena.allocTensor(&.{128}, .bfloat16);
    fillBf16Varied(qn, 0xC320, 1.0, 0.35);
    fillBf16Varied(kn, 0xC321, 1.0, 0.35);
    fillBf16Varied(iqn, 0xC322, 1.0, 0.35);
    fillBf16Varied(ikn, 0xC323, 1.0, 0.35);
    const full_block: qwen4.model_weights.FullAttnTensorBlock = .{
        .q_proj = q_p,
        .k_proj = k_p,
        .v_proj = v_p,
        .o_proj = try allocH8(&w_arena, 2048, 4096, 0xC314, 0.0025),
        .q_norm = qn,
        .k_norm = kn,
        .idx_qk = idx_p,
        .idx_q_norm = iqn,
        .idx_k_norm = ikn,
        .joined_qkvi = jqkvi,
    };

    // Router + experts
    const router_values = try allocBf(&w_arena, 2048, 256, 0xC410, if (separated_router) 0.005 else 0.04);
    const router = try storedRouter(&w_arena, 256, 2048, router_values.bf16.hostSlice(u16).?);
    if (separated_router) {
        // Give experts 0..7 a clear positive projection along channels 0..31 so 1-ULP noise never flips top-8.
        for (0..8) |e| @memset(router.bf16.hostSlice(u16).?[e * 2048 ..][0..32], qs.f32ToBf16(0.5));
    }
    const r_q = try w_arena.allocTensor(&.{ 256, 2048 }, .int8);
    const r_s = try w_arena.allocTensor(&.{ 8, 256 }, .float32);
    const seg_bf = try allocBf(&w_arena, 1, 2048, 0xC411, 0.04);
    const sg_rot = try w_arena.allocTensor(&.{2048}, .float32);
    {
        var sg_rot_2d = try qs.Tensor.initContiguous(sg_rot.mtlBuf(), sg_rot.byteOffset(), sg_rot.hostPtr(), &.{ 1, 2048 }, .float32);
        sg_rot_2d.owner = sg_rot.owner;
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = router.bf16, .q = r_q, .s = r_s, .variant = .r1 });
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{ .x = seg_bf.bf16, .x_rot = sg_rot_2d });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const sh_g = try allocH8(&w_arena, 512, 2048, 0xC420, 0.0025);
    const sh_u = try allocH8(&w_arena, 512, 2048, 0xC421, 0.0025);
    const sh_gu = try allocH8(&w_arena, 1024, 2048, 0xC420, 0.0025);
    copyJoinedH8(sh_gu, &.{ sh_g, sh_u });

    const experts_val: qwen4.model_weights.RoutedExpertsTensor = if (is_hint4l) blk_h4: {
        const gu_w = try w_arena.allocTensor(&.{ 256, 1024, 1024 }, .uint8);
        const gu_m = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .uint64);
        const gu_s = try w_arena.allocTensor(&.{ 256, 8, 1024 }, .float32);
        const gu_s_enb = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .float32);
        const dn_w = try w_arena.allocTensor(&.{ 256, 2048, 256 }, .uint8);
        const dn_m = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .uint64);
        const dn_s = try w_arena.allocTensor(&.{ 256, 2, 2048 }, .float32);
        const dn_s_enb = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .float32);
        const exp_sc: f32 = if (zero_routed_experts) 0.0 else 0.0015;
        fillU8(gu_w, 0xC401);
        fillU64MicroscalesVaried(gu_m, 0xC402);
        fillF32(gu_s, exp_sc);
        fillF32(gu_s_enb, exp_sc);
        fillU8(dn_w, 0xC403);
        fillU64MicroscalesVaried(dn_m, 0xC404);
        fillF32(dn_s, exp_sc);
        fillF32(dn_s_enb, exp_sc);
        if (separated_router) {
            // Identical non-zero expert weights + microscales across all 256 experts so 1-ULP router
            // tie-flips between W8A16 (c<=12) and W8A8 (c>=16) cannot add synthetic noise; distinct-expert
            // MoE routing/math across all 256 experts is verified separately at 0.0000..0.0020 in the
            // direct MOE_COOP_H8 and MOE_HYBRID_H4L kernel A/B suite.
            const gu_b = gu_w.hostSlice(u8).?;
            const gu_stride = 1024 * 1024;
            for (1..256) |e| @memcpy(gu_b[e * gu_stride .. (e + 1) * gu_stride], gu_b[0..gu_stride]);
            const gu_mb = gu_m.hostSlice(u64).?;
            const gu_m_stride = 1024 * 8;
            for (1..256) |e| @memcpy(gu_mb[e * gu_m_stride .. (e + 1) * gu_m_stride], gu_mb[0..gu_m_stride]);
            const dn_b = dn_w.hostSlice(u8).?;
            const dn_stride = 2048 * 256;
            for (1..256) |e| @memcpy(dn_b[e * dn_stride .. (e + 1) * dn_stride], dn_b[0..dn_stride]);
            const dn_mb = dn_m.hostSlice(u64).?;
            const dn_m_stride = 2048 * 2;
            for (1..256) |e| @memcpy(dn_mb[e * dn_m_stride .. (e + 1) * dn_m_stride], dn_mb[0..dn_m_stride]);
        }
        break :blk_h4 .{ .hint4l = .{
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
        } };
    } else blk_h8: {
        const gu_w = try w_arena.allocTensor(&.{ 256, 1024, 2048 }, .int8);
        const gu_s = try w_arena.allocTensor(&.{ 256, 8, 1024 }, .float32);
        const gu_s_enb = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .float32);
        const dn_w = try w_arena.allocTensor(&.{ 256, 2048, 512 }, .int8);
        const dn_s = try w_arena.allocTensor(&.{ 256, 2, 2048 }, .float32);
        const dn_s_enb = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .float32);
        const exp_sc: f32 = if (zero_routed_experts) 0.0 else 0.0015;
        fillI8(gu_w, 0xC405);
        fillF32(gu_s, exp_sc);
        fillF32(gu_s_enb, exp_sc);
        fillI8(dn_w, 0xC406);
        fillF32(dn_s, exp_sc);
        fillF32(dn_s_enb, exp_sc);
        if (separated_router) {
            const gu_b = gu_w.hostSlice(i8).?;
            const gu_stride = 1024 * 2048;
            for (1..256) |e| @memcpy(gu_b[e * gu_stride .. (e + 1) * gu_stride], gu_b[0..gu_stride]);
            const dn_b = dn_w.hostSlice(i8).?;
            const dn_stride = 2048 * 512;
            for (1..256) |e| @memcpy(dn_b[e * dn_stride .. (e + 1) * dn_stride], dn_b[0..dn_stride]);
        }
        break :blk_h8 .{ .hint8 = .{
            .gu_w = gu_w,
            .gu_s = gu_s,
            .gu_s_enb = gu_s_enb,
            .dn_w = dn_w,
            .dn_s = dn_s,
            .dn_s_enb = dn_s_enb,
        } };
    };

    const moe_block: qwen4.model_weights.MoeTensorBlock = .{
        .router = router,
        .router_q = r_q,
        .router_s = r_s,
        .sg_rot_f32 = sg_rot,
        .experts = experts_val,
        .shared_gate = sh_g,
        .shared_up = sh_u,
        .shared_gate_up = sh_gu,
        .shared_down = try allocH8(&w_arena, 2048, 512, 0xC422, 0.0025),
        .shared_expert_gate = seg_bf,
    };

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
    const ple_kp = try allocH8(&w_arena, 8192, ple_emb_dim, 0xC501, 0.0025);
    const ple_vp = try allocH8(&w_arena, 2048, ple_emb_dim, 0xC502, 0.0025);
    const ple_jkv = try allocH8(&w_arena, 10240, ple_emb_dim, 0xC501, 0.0025);
    copyJoinedH8(ple_jkv, &.{ ple_kp, ple_vp });
    const ple_nk = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_nq = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_nc = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_cw = try w_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    fillBf16Varied(ple_nk, 0xC504, 1.0, 0.35);
    fillBf16Varied(ple_nq, 0xC505, 1.0, 0.35);
    fillBf16Varied(ple_nc, 0xC506, 1.0, 0.35);
    fillBf16(ple_cw.hostSlice(u16).?, 0xC503, 0.12);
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
    fillBf16(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(ple_tbl.hostSlice(u64).?)), 0xC510, 0.08);

    const layers = try alloc.alloc(qwen4.model_weights.LayerTensors, n_layers);
    var n_gdn: usize = 0;
    var n_full: usize = 0;
    for (0..n_layers) |li| {
        const is_full = cfg.isFullAttnLayer(@intCast(li));
        if (is_full) n_full += 1 else n_gdn += 1;
        layers[li] = .{
            .hc_attn = hc_attn,
            .hc_mlp = hc_mlp,
            .attn = if (is_full) .{ .full = full_block } else .{ .linear = gdn_block },
            .moe = moe_block,
            .ple = if (has_ple and li == ple_idx) ple_block else null,
        };
    }

    const gdn_qs = try w_arena.allocTensor(&.{1}, .bfloat16);
    const gdn_ks = try w_arena.allocTensor(&.{1}, .bfloat16);
    fillBf16Const(gdn_qs, 1.0 / 128.0);
    fillBf16Const(gdn_ks, 1.0 / @sqrt(128.0));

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
        .ple_table = if (has_ple) ple_tbl else null,
        .ple_format = .bf16,
        .ple_row_bytes = 256,
    };
    defer weights.deinit();

    const fast_caps = qwen4.routes.forward_dataflow.FastWeightCaps.fromWeights(&weights, true);
    const max_chunk: u32 = if (opts.ple_cont_golden != null) 216 else 128;
    const scratch_bytes = qwen4.routes.forward_dataflow.computeExecutorScratchBytesWithCaps(
        cfg,
        .hint8,
        ctx_win,
        max_chunk,
        8,
        32,
        16,
        128,
        512,
        @intCast(ple_emb_dim),
        4,
        has_ple,
        ple_nh.n_heads,
        fast_caps,
    );
    var state_arena = try ctx.createArena(128 * 1024 * 1024);
    defer state_arena.deinit();
    var sc_arena = try ctx.createArena(@intCast(scratch_bytes));
    defer sc_arena.deinit();

    var slot_b = try SlotN.init(&state_arena, n_gdn, n_full, has_ple, ctx_win, vocab);
    const ple_nh_opt: ?*const qwen4.ple_hash.NgramHash = if (has_ple) &ple_nh else null;

    if (opts.ple_cont_golden) |golden| {
        return runPleContinuationChecks(
            label_prefix,
            alloc,
            &ctx,
            &sc_arena,
            &weights,
            cfg,
            ple_nh_opt,
            &slot_b,
            vocab,
            golden,
        );
    }

    var prompt160: [160]u32 = undefined;
    for (&prompt160, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % vocab);
    const prompt128 = prompt160[0..128];
    const prompt82 = prompt160[0..82];

    const ref_logits = try alloc.alloc(f32, vocab);
    defer alloc.free(ref_logits);
    const cur_logits = try alloc.alloc(f32, vocab);
    defer alloc.free(cur_logits);

    var first_err: ?anyerror = null;

    // 1) P=82 direct chunked prefill vs ref_chunk=32 (including ref_chunk==ref_chunk 0-ULP repeatability!)
    try runPromptChunked(&ctx, &sc_arena, &weights, cfg, ple_nh_opt, &slot_b, prompt82, opts.ref_chunk, false, ref_logits);
    const ref82_top = argmaxSlice(ref_logits);
    const ref82_mag = maxAbsSlice(ref_logits);
    for (opts.chunks_82) |csz| {
        try runPromptChunked(&ctx, &sc_arena, &weights, cfg, ple_nh_opt, &slot_b, prompt82, csz, false, cur_logits);
        const cur_top = argmaxSlice(cur_logits);
        const diff = maxAbsF32(ref_logits, cur_logits);
        if (csz == opts.ref_chunk) {
            std.debug.print("model[{s} P=82 dir c={d} vs {d}]: max_abs={d:.6} ref_mag={d:.4} bound=0.000000(bit-exact) top_match={}\n", .{ label_prefix, csz, opts.ref_chunk, diff, ref82_mag, ref82_top.idx == cur_top.idx });
            expectBitExactF32(label_prefix ++ "_P82_dir_repeat", cur_logits, ref_logits) catch |e| {
                if (first_err == null) first_err = e;
            };
        } else {
            const tol = derivedModelBound(n_layers, ref82_mag, csz == 16 or csz == 64);
            std.debug.print("model[{s} P=82 dir c={d} vs {d}]: max_abs={d:.6} ref_mag={d:.4} bound={d:.6} top_match={}\n", .{ label_prefix, csz, opts.ref_chunk, diff, ref82_mag, tol, ref82_top.idx == cur_top.idx });
            var lbl: [112]u8 = undefined;
            const s = std.fmt.bufPrint(&lbl, "{s} P=82 dir c={d} vs {d} (mag={d:.2})", .{ label_prefix, csz, opts.ref_chunk, ref82_mag }) catch label_prefix;
            expectClose(s, diff, tol, ref82_top.idx == cur_top.idx) catch |e| {
                if (first_err == null) first_err = e;
            };
        }
    }

    // 2) P=82 tail_decode_one (Phase 1A 81 tokens + Phase 1B m=1 decode, exact MetalExecutor path!)
    try runPromptChunked(&ctx, &sc_arena, &weights, cfg, ple_nh_opt, &slot_b, prompt82, opts.ref_chunk, true, ref_logits);
    const ref82t_top = argmaxSlice(ref_logits);
    const ref82t_mag = maxAbsSlice(ref_logits);
    for (opts.chunks_82) |csz| {
        try runPromptChunked(&ctx, &sc_arena, &weights, cfg, ple_nh_opt, &slot_b, prompt82, csz, true, cur_logits);
        const cur_top = argmaxSlice(cur_logits);
        const diff = maxAbsF32(ref_logits, cur_logits);
        if (csz == opts.ref_chunk) {
            std.debug.print("model[{s} P=82 t1  c={d} vs {d}]: max_abs={d:.6} ref_mag={d:.4} bound=0.000000(bit-exact) top_match={}\n", .{ label_prefix, csz, opts.ref_chunk, diff, ref82t_mag, ref82t_top.idx == cur_top.idx });
            expectBitExactF32(label_prefix ++ "_P82_t1_repeat", cur_logits, ref_logits) catch |e| {
                if (first_err == null) first_err = e;
            };
        } else {
            const tol = derivedModelBound(n_layers, ref82t_mag, csz == 16 or csz == 64);
            std.debug.print("model[{s} P=82 t1  c={d} vs {d}]: max_abs={d:.6} ref_mag={d:.4} bound={d:.6} top_match={}\n", .{ label_prefix, csz, opts.ref_chunk, diff, ref82t_mag, tol, ref82t_top.idx == cur_top.idx });
            var lbl: [112]u8 = undefined;
            const s = std.fmt.bufPrint(&lbl, "{s} P=82 t1  c={d} vs {d} (mag={d:.2})", .{ label_prefix, csz, opts.ref_chunk, ref82t_mag }) catch label_prefix;
            expectClose(s, diff, tol, ref82t_top.idx == cur_top.idx) catch |e| {
                if (first_err == null) first_err = e;
            };
        }
    }

    // 3) P=128 tail_decode_one vs ref_chunk=32
    try runPromptChunked(&ctx, &sc_arena, &weights, cfg, ple_nh_opt, &slot_b, prompt128, opts.ref_chunk, true, ref_logits);
    const ref128t_top = argmaxSlice(ref_logits);
    const ref128t_mag = maxAbsSlice(ref_logits);
    for (opts.chunks_128) |csz| {
        try runPromptChunked(&ctx, &sc_arena, &weights, cfg, ple_nh_opt, &slot_b, prompt128, csz, true, cur_logits);
        const cur_top = argmaxSlice(cur_logits);
        const diff = maxAbsF32(ref_logits, cur_logits);
        if (csz == opts.ref_chunk) {
            std.debug.print("model[{s} P=128 t1 c={d} vs {d}]: max_abs={d:.6} ref_mag={d:.4} bound=0.000000(bit-exact) top_match={}\n", .{ label_prefix, csz, opts.ref_chunk, diff, ref128t_mag, ref128t_top.idx == cur_top.idx });
            expectBitExactF32(label_prefix ++ "_P128_t1_repeat", cur_logits, ref_logits) catch |e| {
                if (first_err == null) first_err = e;
            };
        } else {
            const tol = derivedModelBound(n_layers, ref128t_mag, csz == 64);
            std.debug.print("model[{s} P=128 t1 c={d} vs {d}]: max_abs={d:.6} ref_mag={d:.4} bound={d:.6} top_match={}\n", .{ label_prefix, csz, opts.ref_chunk, diff, ref128t_mag, tol, ref128t_top.idx == cur_top.idx });
            var lbl: [112]u8 = undefined;
            const s = std.fmt.bufPrint(&lbl, "{s} P=128 t1 c={d} vs {d} (mag={d:.2})", .{ label_prefix, csz, opts.ref_chunk, ref128t_mag }) catch label_prefix;
            expectClose(s, diff, tol, ref128t_top.idx == cur_top.idx) catch |e| {
                if (first_err == null) first_err = e;
            };
        }
    }

    // 4) Optional P=160 c=80 vs ref_chunk=32 (exercises chunk 2 with `has_prev == true` AND `M = 80 > 64`:
    //    GDN WY with non-null `state_in` & partial tail + generic PLE fallback for `has_prev && M > 64`!)
    if (opts.test_p160_c80) {
        try runPromptChunked(&ctx, &sc_arena, &weights, cfg, ple_nh_opt, &slot_b, &prompt160, opts.ref_chunk, true, ref_logits);
        const ref160_top = argmaxSlice(ref_logits);
        const ref160_mag = maxAbsSlice(ref_logits);
        try runPromptChunked(&ctx, &sc_arena, &weights, cfg, ple_nh_opt, &slot_b, &prompt160, 80, true, cur_logits);
        const cur160_top = argmaxSlice(cur_logits);
        const diff160 = maxAbsF32(ref_logits, cur_logits);
        const tol160 = derivedModelBound(n_layers, ref160_mag, false);
        std.debug.print("model[{s} P=160 t1 c=80 vs {d}]: max_abs={d:.6} ref_mag={d:.4} bound={d:.6} top_match={}\n", .{ label_prefix, opts.ref_chunk, diff160, ref160_mag, tol160, ref160_top.idx == cur160_top.idx });
        var lbl: [112]u8 = undefined;
        const s = std.fmt.bufPrint(&lbl, "{s} P=160 t1 c=80 vs {d} (mag={d:.2})", .{ label_prefix, opts.ref_chunk, ref160_mag }) catch label_prefix;
        expectClose(s, diff160, tol160, ref160_top.idx == cur160_top.idx) catch |e| {
            if (first_err == null) first_err = e;
        };
    }

    // 5) Optional model-level chunk-boundary defect-rejection proof:
    //    Resetting slot state between chunk 0 (`tokens[0..64]`) and chunk 1 (`tokens[64..82]`)
    //    simulates a chunk-64 state-drop bug and MUST exceed the model bound by >2x.
    if (opts.test_boundary_defect) {
        try runPromptChunked(&ctx, &sc_arena, &weights, cfg, ple_nh_opt, &slot_b, prompt82, opts.ref_chunk, false, ref_logits);
        const ref_mag_d = maxAbsSlice(ref_logits);
        const bound_same = derivedModelBound(n_layers, ref_mag_d, true);
        var slot_bug = slot_b.reset();
        var tel_b: qwen4.call_telemetry.CallTelemetry = .{};
        try sc_arena.reset();
        _ = try qwen4.routes.forward_dataflow.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx), &sc_arena, &weights, cfg, .hint8, .prefill, prompt82[0..64], &slot_bug, false, null, ple_nh_opt, &tel_b);
        // Intentional defect: drop recurrent/KV/PLE state at the chunk-64 boundary!
        slot_bug = slot_b.reset();
        try sc_arena.reset();
        _ = try qwen4.routes.forward_dataflow.executeForwardStep(qwen4.fc_dispatch.FcContext.runtimeOnly(&ctx), &sc_arena, &weights, cfg, .hint8, .prefill, prompt82[64..82], &slot_bug, true, null, ple_nh_opt, &tel_b);
        @memcpy(cur_logits, slot_bug.logits_f32.hostSlice(f32).?[0..vocab]);
        try expectDefectRejected(label_prefix ++ "_drop_state_at_c64", maxAbsF32(ref_logits, cur_logits), bound_same, 2.0);
    }

    if (first_err) |e| return e;
}

test "issue1 regression (#32): QuantB256 .auto K=512 stays .generic and bit-exact across M=64,81,82,128" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    try runQuantB256AutoK512Check(&ctx);
}

test "issue1 regression (#28): Router tie-break gives equal scores to highest expert index (stock MLX 0.33.0)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    try runRouterTieBreakCheck(&ctx);
}

test "issue1 kernels: GDN WY/NGQ, PLE V2, Router I8, DenseFold, HC, FullAttn (0-ULP + derived bounds + defect proofs)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    try runGdnWyCheck(&ctx, 64, 64, -0.25);
    try runGdnWyCheck(&ctx, 81, 64, -0.25);
    try runGdnWyCheck(&ctx, 81, 81, -0.25);
    try runGdnWyCheck(&ctx, 82, 64, -0.25);
    try runGdnWyCheck(&ctx, 82, 82, -0.25);
    try runGdnWyCheck(&ctx, 128, 64, -0.25);
    try runGdnWyCheck(&ctx, 128, 128, -0.25);
    try runGdnWyCheck(&ctx, 160, 80, -0.25);
    // High-decay check (`g_cum < -75.0` -> `ok_flag == 0` non-factored path in GdnWyPrepV6Core!)
    try runGdnWyCheck(&ctx, 64, 64, 1.5);
    try runGdnWyCheck(&ctx, 82, 82, 1.5);
    try runGdnWyCheck(&ctx, 128, 128, 1.5);
    try runGdnWyCheck(&ctx, 160, 80, 1.5);

    try runGdnNgqCheck(&ctx, 64);
    try runGdnNgqCheck(&ctx, 81);
    try runGdnNgqCheck(&ctx, 82);
    try runGdnNgqCheck(&ctx, 128);

    try runPleV2Check(&ctx, 64, false);
    try runPleV2Check(&ctx, 64, true);
    try runPleV2Check(&ctx, 81, true);
    try runPleV2Check(&ctx, 82, true);
    try runPleV2Check(&ctx, 128, true);

    try runRouterI8Check(&ctx, 64);
    try runRouterI8Check(&ctx, 81);
    try runRouterI8Check(&ctx, 82);
    try runRouterI8Check(&ctx, 128);

    try runDenseFoldCheck(&ctx, 12288, 2048, 64);
    try runDenseFoldCheck(&ctx, 12288, 2048, 82);
    try runDenseFoldCheck(&ctx, 9856, 2048, 64);
    try runDenseFoldCheck(&ctx, 9856, 2048, 82);
    try runDenseFoldCheck(&ctx, 10240, 1024, 64);
    try runDenseFoldCheck(&ctx, 10240, 1024, 82);
    try runDenseFoldCheck(&ctx, 2048, 4096, 64);
    try runDenseFoldCheck(&ctx, 2048, 4096, 82);
    try runDenseFoldCheck(&ctx, 2048, 512, 64);
    try runDenseFoldCheck(&ctx, 2048, 512, 82);

    try runHcPrefillCheck(&ctx, 81, false);
    try runHcPrefillCheck(&ctx, 81, true);
    try runHcPrefillCheck(&ctx, 82, false);
    try runHcPrefillCheck(&ctx, 82, true);
    try runHcPrefillCheck(&ctx, 128, true);

    try runFullAttnPrepSdpaCheck(&ctx, 64);
    try runFullAttnPrepSdpaCheck(&ctx, 81);
    try runFullAttnPrepSdpaCheck(&ctx, 82);
    try runFullAttnPrepSdpaCheck(&ctx, 128);
}

test "issue1 kernels: Shared S1, HINT8 Coop MoE, HINT4L Hybrid MoE (256 distinct experts)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    try runSharedStage1Check(&ctx, 64);
    try runSharedStage1Check(&ctx, 81);
    try runSharedStage1Check(&ctx, 82);
    try runSharedStage1Check(&ctx, 128);
    try runMoeCoopH8Checks(&ctx);
    try runMoeHybridH4lChecks(&ctx);
}

test "issue1 model: 4L HINT8 35B-geom P=82 (1,12,16,32,64,82 vs 32), P=128 (32,64,128 vs 32), P=160 (80 vs 32)" {
    try runModelSuite("4L_HINT8", .{
        .n_layers = 4,
        .full_interval = 4,
        .has_ple = true,
        .ple_idx = 2,
        .is_hint4l = false,
        .ref_chunk = 32,
        .chunks_82 = &.{ 1, 12, 16, 32, 64, 82 },
        .chunks_128 = &.{ 32, 64, 128 },
        .test_p160_c80 = true,
        .test_boundary_defect = true,
    });
}

test "issue1 model: 4L HINT4L 35B-geom P=82 (1,12,16,32,64,82 vs 32), P=128 (32,64,128 vs 32), P=160 (80 vs 32)" {
    try runModelSuite("4L_HINT4L", .{
        .n_layers = 4,
        .full_interval = 4,
        .has_ple = true,
        .ple_idx = 2,
        .is_hint4l = true,
        .ref_chunk = 32,
        .chunks_82 = &.{ 1, 12, 16, 32, 64, 82 },
        .chunks_128 = &.{ 32, 64, 128 },
        .test_p160_c80 = true,
        .test_boundary_defect = false,
    });
}

test "issue1 model: 8L HINT8 2-CB flush P=82 (16,32,64,82 vs 32) & P=128 (32,64,128 vs 32)" {
    try runModelSuite("8L_HINT8_2CB", .{
        .n_layers = 8,
        .full_interval = 4,
        .has_ple = true,
        .ple_idx = 2,
        .is_hint4l = false,
        .ref_chunk = 32,
        .chunks_82 = &.{ 16, 32, 64, 82 },
        .chunks_128 = &.{ 32, 64, 128 },
        .test_p160_c80 = false,
        .test_boundary_defect = false,
    });
}

// ============================================================================
// 3. PLE Multi-Chunk Continuation (M > 64, 2 chunks & 3 chunks, HINT8 & HINT4L)
// ============================================================================

const PleCaseHash = struct {
    logits_sha256: *const [64]u8,
    ple_state_sha256: *const [64]u8,
};

/// 0-ULP bit-exact SHA-256 hashes for `P = 216` across 1-chunk (`1x216`), 2-chunk (`2x108`),
/// and 3-chunk (`3x72`) prefill (`M > 64` per chunk, direct & `tail_decode_one`).
/// `c1_*` (`1x216`, cold chunk 0) retains trunk (`77a2dba9`) bits unchanged; `c2_*` and `c3_*`
/// run fused `PleGateNormConvAddV2` (`has_prev = 1`, #423) on continuation chunks.
/// Pinning both `logits_f32` and final `ple_conv_state` catches any 1-ULP continuation drift
/// (such as non-exact head repair on rows `0..8`) or chunk-boundary state loss immediately.
const PleContGolden = struct {
    c1_dir: PleCaseHash,
    c1_t1: PleCaseHash,
    c2_dir: PleCaseHash,
    c2_t1: PleCaseHash,
    c3_dir: PleCaseHash,
    c3_t1: PleCaseHash,
};

const TRUNK_GOLDEN_4L_HINT8: PleContGolden = .{
    .c1_dir = .{
        .logits_sha256 = "86987255b29ef0ecfd09262354c61ba1e81f3e4102a4b67c2cca03389ac25ade",
        .ple_state_sha256 = "425441cdf0367769d5bf8f520679aeda40da24caddc4263ac0d98085f4791a30",
    },
    .c1_t1 = .{
        .logits_sha256 = "ccefc8858fd6725d022c3b6ce1b774b5fa17d611807531569ab7bbe34f43005a",
        .ple_state_sha256 = "03fa3dacb3d6bd003ec1cd077329a8161e00b6b57d2be3e84d639ef157f9ae5c",
    },
    .c2_dir = .{
        .logits_sha256 = "61b48ac60cb98aeca5261c1861df7f55504f1cc1856adc0061b5fab417a99f06",
        .ple_state_sha256 = "965d87c674619c50be86d1f4373411aa757b47e47b7516c689a7a7c40dbfb352",
    },
    .c2_t1 = .{
        .logits_sha256 = "613e2e3031d9791a770e553d5c7f973eaec4471ec8a4557c9ab76ec429539375",
        .ple_state_sha256 = "ae1304d04f95e6beef20a6e7b5afa68a4cfbdfa14f55cb256f92e676306c275e",
    },
    .c3_dir = .{
        .logits_sha256 = "a2b01040f9209568c44d59e7cba0af514d4c4eedc17c3fe8baf4d8ff3be55da7",
        .ple_state_sha256 = "35f569af54f11f76664fcce5141865a9ac5ee54f9a8e47b981bb01f6935f6cf0",
    },
    .c3_t1 = .{
        .logits_sha256 = "69afee66be814e40182147284b8ac44a3f55f9dab6da6dc1b938bb95ca7b5eb2",
        .ple_state_sha256 = "decece8a82316e5422fe6e9731c35dc764ddd0b8249bebd8387177e97e2fcd77",
    },
};

const TRUNK_GOLDEN_4L_HINT4L: PleContGolden = .{
    .c1_dir = .{
        .logits_sha256 = "e38d1bec90a8a7967efc71c8e29c4eb318528ba3904955a285cbdc4c39e9a244",
        .ple_state_sha256 = "11a16d2eee091125ad0c54b0589785a599fd732062fdfb4603c3adfc3e98a5af",
    },
    .c1_t1 = .{
        .logits_sha256 = "1aabee9fed04b635b611c4f1fc681eb0e5a8d2e55504183c3ef95f635e24ee66",
        .ple_state_sha256 = "1d97697568b08a8f5c28bfaf025f2297bd574eb1a0790bab29117e577623c11f",
    },
    .c2_dir = .{
        .logits_sha256 = "b30d1b58a9a9b25d133eb18623d22335d3f61135ba3c0bbc4934c220d542ca16",
        .ple_state_sha256 = "3dd37c40bedb17bb977a1e18c8a7b3054c74296b1b6aa6593b65444e406d20f2",
    },
    .c2_t1 = .{
        .logits_sha256 = "68749702010fbd0f946d1ed51b0c5438d8b2e8de89ecfb83bff975ae774386c0",
        .ple_state_sha256 = "ff5bfbb84c7a5bbaa4e0938de3aed2dbb882d0ba98838452ae9bb4756984718c",
    },
    .c3_dir = .{
        .logits_sha256 = "382c76aaf5c9f4bf746fa5e5ac646dd0bd277740031c6d840152fcf4d85bd20d",
        .ple_state_sha256 = "238ff773575538e9b37b8a9ffe5a7d2e8cb671bc732308dca192cd08e5d13423",
    },
    .c3_t1 = .{
        .logits_sha256 = "3dbc3b99f60624413a35d190971a28008f7d52c571070274ceb75c8757e3c3aa",
        .ple_state_sha256 = "f82d85a65dd401360598a6bad92d1cd6bda8f488b63b14ee79371a677403802a",
    },
};

fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const hex = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[i * 2] = hex[b >> 4];
        out[i * 2 + 1] = hex[b & 0x0F];
    }
    return out;
}

fn expectBitExactU16Slice(label: []const u8, a: []const u16, b: []const u16) !void {
    if (a.len != b.len) return error.LengthMismatch;
    var mismatches: usize = 0;
    var max_abs: f32 = 0.0;
    for (a, b) |av, bv| {
        if (av != bv) {
            mismatches += 1;
            const d = @abs(qs.bf16ToF32(av) - qs.bf16ToF32(bv));
            if (d > max_abs) max_abs = d;
        }
    }
    if (mismatches != 0) {
        std.debug.print("FAIL bit-exact BF16 slice [{s}]: mismatches={d}/{d} max_abs={d:.6}\n", .{ label, mismatches, a.len, max_abs });
        return error.NotBitExact;
    }
}

fn maxAbsU16Slice(a: []const u16, b: []const u16) struct { max_abs: f32, mismatches: usize } {
    var m: f32 = 0.0;
    var mm: usize = 0;
    for (a, b) |av, bv| {
        if (av != bv) {
            mm += 1;
            const d = @abs(qs.bf16ToF32(av) - qs.bf16ToF32(bv));
            if (std.math.isNan(d) or std.math.isInf(d)) return .{ .max_abs = d, .mismatches = mm };
            if (d > m) m = d;
        }
    }
    return .{ .max_abs = m, .mismatches = mm };
}

fn maxMagU16Slice(vals: []const u16) f32 {
    var m: f32 = 0.0;
    for (vals) |v| {
        const a = @abs(qs.bf16ToF32(v));
        if (a > m) m = a;
    }
    return m;
}

fn runPromptChunkedWithPle(
    ctx: *qs.Context,
    sc_arena: *qs.Arena,
    weights: *const qwen4.model_weights.LoadedQwen4Weights,
    cfg: qwen4.config.Config,
    ple_nh: ?*const qwen4.ple_hash.NgramHash,
    slot_b: *SlotN,
    prompt: []const u32,
    chunk_sz: usize,
    tail_decode_one: bool,
    drop_ple_before_chunk: ?usize,
    use_ple_alt: bool,
    out_logits: []f32,
    out_ple_state: []u16,
) !void {
    var slot = slot_b.reset();
    if (!use_ple_alt) slot.ple_conv_state_alt = null;
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    const prefix_len: usize = if (tail_decode_one and prompt.len > 1) prompt.len - 1 else prompt.len;
    var pos: usize = 0;
    var chunk_idx: usize = 0;
    while (pos < prefix_len) {
        if (drop_ple_before_chunk) |drop_idx| {
            if (chunk_idx == drop_idx) {
                if (slot.activePleConvState()) |pcs| @memset(pcs.hostSlice(u16).?, 0);
                slot.ple_conv_valid = false;
            }
        }
        const end = @min(pos + chunk_sz, prefix_len);
        const is_last = (!tail_decode_one) and (end == prefix_len);
        try sc_arena.reset();
        _ = try qwen4.routes.forward_dataflow.executeForwardStep(
            qwen4.fc_dispatch.FcContext.runtimeOnly(ctx),
            sc_arena,
            weights,
            cfg,
            .hint8,
            .prefill,
            prompt[pos..end],
            &slot,
            is_last,
            null,
            ple_nh,
            &tel,
        );
        pos = end;
        chunk_idx += 1;
    }
    if (tail_decode_one and prompt.len > 1) {
        try sc_arena.reset();
        _ = try qwen4.routes.forward_dataflow.executeForwardStep(
            qwen4.fc_dispatch.FcContext.runtimeOnly(ctx),
            sc_arena,
            weights,
            cfg,
            .hint8,
            .decode_batch,
            prompt[prompt.len - 1 .. prompt.len],
            &slot,
            true,
            null,
            ple_nh,
            &tel,
        );
    }
    @memcpy(out_logits, slot.logits_f32.hostSlice(f32).?[0..out_logits.len]);
    @memcpy(out_ple_state, slot.activePleConvState().?.hostSlice(u16).?[0..out_ple_state.len]);
}

/// Direct PLE continuation kernel 0-ULP proof (`encodePleConv` with `has_prev = true`, `M > 64`):
/// Verifies 1x216 vs 2x108 and 3x72 warm continuation produce bit-exact (0-ULP) output rows
/// and final `ple_conv_state`, and rejects planted `has_prev = false` drops at both chunk boundaries.
fn runPleConvContinuationKernelCheck(ctx: *qs.Context) !void {
    const m_tot: i32 = 216;
    const kh: i32 = 8192;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const prev_init = try arena.allocTensor(&.{ 1, 9, kh }, .bfloat16);
    const gvn = try arena.allocTensor(&.{ 1, m_tot, kh }, .bfloat16);
    const gv = try arena.allocTensor(&.{ 1, m_tot, kh }, .bfloat16);
    const stream_in = try arena.allocTensor(&.{ 1, m_tot, kh }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ kh, 4 }, .bfloat16);
    fillBf16(prev_init.hostSlice(u16).?, 0xE101, 0.45);
    fillBf16(gvn.hostSlice(u16).?, 0xE102, 0.45);
    fillBf16(gv.hostSlice(u16).?, 0xE103, 0.35);
    fillBf16(stream_in.hostSlice(u16).?, 0xE104, 0.40);
    fillBf16(conv_w.hostSlice(u16).?, 0xE105, 0.25);

    const out_1 = try arena.allocTensor(&.{ 1, m_tot, kh }, .bfloat16);
    const st_1 = try arena.allocTensor(&.{ 1, 9, kh }, .bfloat16);
    const out_2 = try arena.allocTensor(&.{ 1, m_tot, kh }, .bfloat16);
    const st_2a = try arena.allocTensor(&.{ 1, 9, kh }, .bfloat16);
    const st_2b = try arena.allocTensor(&.{ 1, 9, kh }, .bfloat16);
    const out_3 = try arena.allocTensor(&.{ 1, m_tot, kh }, .bfloat16);
    const st_3a = try arena.allocTensor(&.{ 1, 9, kh }, .bfloat16);
    const st_3b = try arena.allocTensor(&.{ 1, 9, kh }, .bfloat16);
    const out_bug2 = try arena.allocTensor(&.{ 1, m_tot, kh }, .bfloat16);
    const out_bug3 = try arena.allocTensor(&.{ 1, m_tot, kh }, .bfloat16);
    const st_tmp = try arena.allocTensor(&.{ 1, 9, kh }, .bfloat16);

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginComputeConcurrent();

    // 1 chunk: 1 x 216 (warm)
    _ = try turbonax_hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{
        .gvn_in = gvn,
        .prev_state = prev_init,
        .conv_w = conv_w,
        .gv_in = gv,
        .stream_in = stream_in,
        .out = out_1,
        .next_state = st_1,
        .dilation = 3,
        .has_prev = true,
    });
    enc.memoryBarrierBuffers();

    // 2 chunks > 64: 108 + 108 (warm -> warm)
    {
        var row: i32 = 0;
        var st_in = prev_init;
        var st_out = st_2a;
        var st_alt = st_2b;
        while (row < m_tot) : (row += 108) {
            const ru: usize = @intCast(row);
            _ = try turbonax_hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{
                .gvn_in = try viewAt(gvn, ru * @as(usize, @intCast(kh)) * 2, &.{ 1, 108, kh }, .bfloat16),
                .prev_state = st_in,
                .conv_w = conv_w,
                .gv_in = try viewAt(gv, ru * @as(usize, @intCast(kh)) * 2, &.{ 1, 108, kh }, .bfloat16),
                .stream_in = try viewAt(stream_in, ru * @as(usize, @intCast(kh)) * 2, &.{ 1, 108, kh }, .bfloat16),
                .out = try viewAt(out_2, ru * @as(usize, @intCast(kh)) * 2, &.{ 1, 108, kh }, .bfloat16),
                .next_state = st_out,
                .dilation = 3,
                .has_prev = true,
            });
            enc.memoryBarrierBuffers();
            st_in = st_out;
            std.mem.swap(qs.Tensor, &st_out, &st_alt);
        }
    }

    // 3 chunks > 64: 72 + 72 + 72 (warm -> warm -> warm)
    {
        var row: i32 = 0;
        var st_in = prev_init;
        var st_out = st_3a;
        var st_alt = st_3b;
        while (row < m_tot) : (row += 72) {
            const ru: usize = @intCast(row);
            _ = try turbonax_hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{
                .gvn_in = try viewAt(gvn, ru * @as(usize, @intCast(kh)) * 2, &.{ 1, 72, kh }, .bfloat16),
                .prev_state = st_in,
                .conv_w = conv_w,
                .gv_in = try viewAt(gv, ru * @as(usize, @intCast(kh)) * 2, &.{ 1, 72, kh }, .bfloat16),
                .stream_in = try viewAt(stream_in, ru * @as(usize, @intCast(kh)) * 2, &.{ 1, 72, kh }, .bfloat16),
                .out = try viewAt(out_3, ru * @as(usize, @intCast(kh)) * 2, &.{ 1, 72, kh }, .bfloat16),
                .next_state = st_out,
                .dilation = 3,
                .has_prev = true,
            });
            enc.memoryBarrierBuffers();
            st_in = st_out;
            std.mem.swap(qs.Tensor, &st_out, &st_alt);
        }
    }

    // Defect A: 2x108 with has_prev=false on chunk 1
    _ = try turbonax_hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{
        .gvn_in = try viewAt(gvn, 0, &.{ 1, 108, kh }, .bfloat16),
        .prev_state = prev_init,
        .conv_w = conv_w,
        .gv_in = try viewAt(gv, 0, &.{ 1, 108, kh }, .bfloat16),
        .stream_in = try viewAt(stream_in, 0, &.{ 1, 108, kh }, .bfloat16),
        .out = try viewAt(out_bug2, 0, &.{ 1, 108, kh }, .bfloat16),
        .next_state = st_tmp,
        .dilation = 3,
        .has_prev = true,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{
        .gvn_in = try viewAt(gvn, 108 * @as(usize, @intCast(kh)) * 2, &.{ 1, 108, kh }, .bfloat16),
        .prev_state = st_tmp,
        .conv_w = conv_w,
        .gv_in = try viewAt(gv, 108 * @as(usize, @intCast(kh)) * 2, &.{ 1, 108, kh }, .bfloat16),
        .stream_in = try viewAt(stream_in, 108 * @as(usize, @intCast(kh)) * 2, &.{ 1, 108, kh }, .bfloat16),
        .out = try viewAt(out_bug2, 108 * @as(usize, @intCast(kh)) * 2, &.{ 1, 108, kh }, .bfloat16),
        .next_state = st_2a,
        .dilation = 3,
        .has_prev = false,
    });
    enc.memoryBarrierBuffers();

    // Defect B: 3x72 with has_prev=false on chunk 2
    {
        var row: i32 = 0;
        var st_in = prev_init;
        var st_out = st_tmp;
        var st_alt = st_2a;
        var ci: usize = 0;
        while (row < m_tot) : ({
            row += 72;
            ci += 1;
        }) {
            const ru: usize = @intCast(row);
            _ = try turbonax_hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{
                .gvn_in = try viewAt(gvn, ru * @as(usize, @intCast(kh)) * 2, &.{ 1, 72, kh }, .bfloat16),
                .prev_state = st_in,
                .conv_w = conv_w,
                .gv_in = try viewAt(gv, ru * @as(usize, @intCast(kh)) * 2, &.{ 1, 72, kh }, .bfloat16),
                .stream_in = try viewAt(stream_in, ru * @as(usize, @intCast(kh)) * 2, &.{ 1, 72, kh }, .bfloat16),
                .out = try viewAt(out_bug3, ru * @as(usize, @intCast(kh)) * 2, &.{ 1, 72, kh }, .bfloat16),
                .next_state = st_out,
                .dilation = 3,
                .has_prev = ci != 2,
            });
            enc.memoryBarrierBuffers();
            st_in = st_out;
            std.mem.swap(qs.Tensor, &st_out, &st_alt);
        }
    }

    enc.end();
    _ = try cb.commitAndWait();

    // 2x108 writes final state to st_2b (chunk 0 -> st_2a, chunk 1 -> st_2b);
    // 3x72 writes final state to st_3a (chunk 0 -> st_3a, chunk 1 -> st_3b, chunk 2 -> st_3a).
    try expectBitExactBf16("PLE_CONV_CONT_2x108_vs_1x216_OUT", out_2, out_1);
    try expectBitExactBf16("PLE_CONV_CONT_2x108_vs_1x216_ST", st_2b, st_1);
    try expectBitExactBf16("PLE_CONV_CONT_3x72_vs_1x216_OUT", out_3, out_1);
    try expectBitExactBf16("PLE_CONV_CONT_3x72_vs_1x216_ST", st_3a, st_1);

    try expectDefectRejected("PLE_CONV_CONT_DROP_C01", maxAbsBf16(out_bug2, out_1), BF16_ULP, 5.0);
    try expectDefectRejected("PLE_CONV_CONT_DROP_C12", maxAbsBf16(out_bug3, out_1), BF16_ULP, 5.0);
}

fn runPleContinuationChecks(
    comptime label_prefix: []const u8,
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    sc_arena: *qs.Arena,
    weights: *const qwen4.model_weights.LoadedQwen4Weights,
    cfg: qwen4.config.Config,
    ple_nh_opt: ?*const qwen4.ple_hash.NgramHash,
    slot_b: *SlotN,
    vocab: usize,
    golden: *const PleContGolden,
) !void {
    const prompt_len: usize = 216;
    var prompt216: [prompt_len]u32 = undefined;
    for (&prompt216, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % vocab);

    const ple_st_elems: usize = 9 * 8192;
    const ref_dir_logits = try alloc.alloc(f32, vocab);
    defer alloc.free(ref_dir_logits);
    const ref_dir_ple = try alloc.alloc(u16, ple_st_elems);
    defer alloc.free(ref_dir_ple);
    const ref_t1_logits = try alloc.alloc(f32, vocab);
    defer alloc.free(ref_t1_logits);
    const ref_t1_ple = try alloc.alloc(u16, ple_st_elems);
    defer alloc.free(ref_t1_ple);

    const c2_dir_logits = try alloc.alloc(f32, vocab);
    defer alloc.free(c2_dir_logits);
    const c2_dir_ple = try alloc.alloc(u16, ple_st_elems);
    defer alloc.free(c2_dir_ple);
    const c2_t1_logits = try alloc.alloc(f32, vocab);
    defer alloc.free(c2_t1_logits);
    const c2_t1_ple = try alloc.alloc(u16, ple_st_elems);
    defer alloc.free(c2_t1_ple);

    const c3_dir_logits = try alloc.alloc(f32, vocab);
    defer alloc.free(c3_dir_logits);
    const c3_dir_ple = try alloc.alloc(u16, ple_st_elems);
    defer alloc.free(c3_dir_ple);
    const c3_t1_logits = try alloc.alloc(f32, vocab);
    defer alloc.free(c3_t1_logits);
    const c3_t1_ple = try alloc.alloc(u16, ple_st_elems);
    defer alloc.free(c3_t1_ple);

    const tmp_logits = try alloc.alloc(f32, vocab);
    defer alloc.free(tmp_logits);
    const tmp_ple = try alloc.alloc(u16, ple_st_elems);
    defer alloc.free(tmp_ple);

    // 1) 1-chunk reference: 1 x 216 (direct) and 215 + 1 (tail_decode_one)
    try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, &prompt216, 216, false, null, true, ref_dir_logits, ref_dir_ple);
    try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, &prompt216, 216, true, null, true, ref_t1_logits, ref_t1_ple);

    // 2) 2 chunks > 64: 2 x 108 (direct) and 108 + 107 + 1 (tail_decode_one)
    try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, &prompt216, 108, false, null, true, c2_dir_logits, c2_dir_ple);
    try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, &prompt216, 108, true, null, true, c2_t1_logits, c2_t1_ple);

    // 3) 3 chunks > 64: 3 x 72 (direct) and 72 + 72 + 71 + 1 (tail_decode_one)
    try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, &prompt216, 72, false, null, true, c3_dir_logits, c3_dir_ple);
    try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, &prompt216, 72, true, null, true, c3_t1_logits, c3_t1_ple);

    const cases = .{
        .{ "1x216_dir", ref_dir_logits, ref_dir_ple, ref_dir_logits, ref_dir_ple, golden.c1_dir },
        .{ "1x216_t1 ", ref_t1_logits, ref_t1_ple, ref_t1_logits, ref_t1_ple, golden.c1_t1 },
        .{ "2x108_dir", c2_dir_logits, c2_dir_ple, ref_dir_logits, ref_dir_ple, golden.c2_dir },
        .{ "2x108_t1 ", c2_t1_logits, c2_t1_ple, ref_t1_logits, ref_t1_ple, golden.c2_t1 },
        .{ "3x72_dir ", c3_dir_logits, c3_dir_ple, ref_dir_logits, ref_dir_ple, golden.c3_dir },
        .{ "3x72_t1  ", c3_t1_logits, c3_t1_ple, ref_t1_logits, ref_t1_ple, golden.c3_t1 },
    };

    var first_err: ?anyerror = null;
    inline for (cases) |cs| {
        const tag = cs[0];
        const lgt = cs[1];
        const pst = cs[2];
        const rlgt = cs[3];
        const rpst = cs[4];
        const exp = cs[5];
        const l_sha = sha256Hex(std.mem.sliceAsBytes(lgt));
        const p_sha = sha256Hex(std.mem.sliceAsBytes(pst));
        const l_diff = maxAbsF32(lgt, rlgt);
        const l_mag = maxAbsSlice(rlgt);
        const p_stat = maxAbsU16Slice(pst, rpst);
        const p_mag = @max(maxMagU16Slice(rpst), 1e-3);
        const top_eq = argmaxSlice(lgt).idx == argmaxSlice(rlgt).idx;
        const l_tol = derivedModelBound(cfg.num_hidden_layers, l_mag, true);
        const p_tol = 6.0 * BF16_ULP * p_mag;
        std.debug.print(
            "ple-cont[{s} {s}]: l_diff={d:.6} (bound={d:.6}) top_eq={} p_diff={d:.6} (mm={d}/{d} bound={d:.6}) l_sha={s} p_sha={s}\n",
            .{ label_prefix, tag, l_diff, l_tol, top_eq, p_stat.max_abs, p_stat.mismatches, ple_st_elems, p_tol, l_sha[0..], p_sha[0..] },
        );
        expectClose(label_prefix ++ "_" ++ tag ++ "_logits", l_diff, l_tol, top_eq) catch |e| {
            if (first_err == null) first_err = e;
        };
        expectClose(label_prefix ++ "_" ++ tag ++ "_ple_state", p_stat.max_abs, p_tol, true) catch |e| {
            if (first_err == null) first_err = e;
        };
        std.testing.expectEqualStrings(exp.logits_sha256, &l_sha) catch |e| {
            std.debug.print("FAIL trunk 0-ULP logits SHA-256 [{s} {s}]: got={s} exp={s}\n", .{ label_prefix, tag, l_sha[0..], exp.logits_sha256[0..] });
            if (first_err == null) first_err = e;
        };
        std.testing.expectEqualStrings(exp.ple_state_sha256, &p_sha) catch |e| {
            std.debug.print("FAIL trunk 0-ULP ple_state SHA-256 [{s} {s}]: got={s} exp={s}\n", .{ label_prefix, tag, p_sha[0..], exp.ple_state_sha256[0..] });
            if (first_err == null) first_err = e;
        };
    }

    // 4) Strict 0-ULP repeatability on 2x108 (with and without ple_conv_state_alt) and 3x72
    try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, &prompt216, 108, false, null, true, tmp_logits, tmp_ple);
    try expectBitExactF32(label_prefix ++ "_2x108_dir_repeat_logits", tmp_logits, c2_dir_logits);
    try expectBitExactU16Slice(label_prefix ++ "_2x108_dir_repeat_ple_state", tmp_ple, c2_dir_ple);

    try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, &prompt216, 108, false, null, false, tmp_logits, tmp_ple);
    try expectBitExactF32(label_prefix ++ "_2x108_no_alt_vs_pingpong_logits", tmp_logits, c2_dir_logits);
    try expectBitExactU16Slice(label_prefix ++ "_2x108_no_alt_vs_pingpong_ple_state", tmp_ple, c2_dir_ple);

    try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, &prompt216, 72, false, null, true, tmp_logits, tmp_ple);
    try expectBitExactF32(label_prefix ++ "_3x72_dir_repeat_logits", tmp_logits, c3_dir_logits);
    try expectBitExactU16Slice(label_prefix ++ "_3x72_dir_repeat_ple_state", tmp_ple, c3_dir_ple);

    // 5) Planted PLE-state-only drop defect rejections (GDN & KV caches untouched!):
    //    - Defect A: drop ple_conv_state between chunk 0 and chunk 1 in 2x108
    //    - Defect B: drop ple_conv_state between chunk 1 and chunk 2 in 3x72
    try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, &prompt216, 108, false, 1, true, tmp_logits, tmp_ple);
    const def_c01 = maxAbsF32(tmp_logits, c2_dir_logits);
    const def_c01_sha = sha256Hex(std.mem.sliceAsBytes(tmp_logits));
    std.debug.print("ple-cont[{s} defect_drop_ple_c01]: l_diff={d:.6} sha_changed={}\n", .{ label_prefix, def_c01, !std.mem.eql(u8, &def_c01_sha, golden.c2_dir.logits_sha256) });
    if (!(def_c01 >= 0.005) or std.mem.eql(u8, &def_c01_sha, golden.c2_dir.logits_sha256)) return error.PleDropC01Undetected;

    try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, &prompt216, 72, false, 2, true, tmp_logits, tmp_ple);
    const def_c12 = maxAbsF32(tmp_logits, c3_dir_logits);
    const def_c12_sha = sha256Hex(std.mem.sliceAsBytes(tmp_logits));
    std.debug.print("ple-cont[{s} defect_drop_ple_c12]: l_diff={d:.6} sha_changed={}\n", .{ label_prefix, def_c12, !std.mem.eql(u8, &def_c12_sha, golden.c3_dir.logits_sha256) });
    if (!(def_c12 >= 0.005) or std.mem.eql(u8, &def_c12_sha, golden.c3_dir.logits_sha256)) return error.PleDropC12Undetected;

    // 6) 2-piece prompt with trailing piece < 9 rows (`128 + 5` vs monolithic `133`):
    //    chunk 0 (M=128) runs V2 -> chunk 1 (M=5 < 9) runs `can_ple_joined` + `encodePleDilatedConvAdd`
    //    with ping-pong `prev_state` handoff, plus planted drop-between-pieces rejection.
    {
        const p133 = prompt216[0..133];
        try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, p133, 133, false, null, true, ref_dir_logits, ref_dir_ple);
        try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, p133, 128, false, null, true, c2_dir_logits, c2_dir_ple);
        const l_diff = maxAbsF32(c2_dir_logits, ref_dir_logits);
        const l_mag = maxAbsSlice(ref_dir_logits);
        const p_stat = maxAbsU16Slice(c2_dir_ple, ref_dir_ple);
        const p_mag = @max(maxMagU16Slice(ref_dir_ple), 1e-3);
        const top_eq = argmaxSlice(c2_dir_logits).idx == argmaxSlice(ref_dir_logits).idx;
        // Cross-regime bound: chunk 0 (`M=128`) & monolithic (`M=133`) use W8A8/INT8-HC prefill,
        // while trailing chunk 1 (`M=5`) uses W8A16/FP32-HC small-M decode + `can_ple_joined`.
        const l_tol = derivedModelBound(cfg.num_hidden_layers, l_mag, false);
        const p_tol = 6.0 * BF16_ULP * p_mag;
        std.debug.print(
            "ple-cont[{s} 128+5_dir]: l_diff={d:.6} (bound={d:.6}) top_eq={} p_diff={d:.6} (mm={d}/{d} bound={d:.6})\n",
            .{ label_prefix, l_diff, l_tol, top_eq, p_stat.max_abs, p_stat.mismatches, ple_st_elems, p_tol },
        );
        expectClose(label_prefix ++ "_128+5_dir_logits", l_diff, l_tol, top_eq) catch |e| {
            if (first_err == null) first_err = e;
        };
        expectClose(label_prefix ++ "_128+5_dir_ple_state", p_stat.max_abs, p_tol, true) catch |e| {
            if (first_err == null) first_err = e;
        };
        try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, p133, 128, false, null, true, tmp_logits, tmp_ple);
        try expectBitExactF32(label_prefix ++ "_128+5_dir_repeat_logits", tmp_logits, c2_dir_logits);
        try expectBitExactU16Slice(label_prefix ++ "_128+5_dir_repeat_ple_state", tmp_ple, c2_dir_ple);

        try runPromptChunkedWithPle(ctx, sc_arena, weights, cfg, ple_nh_opt, slot_b, p133, 128, false, 1, true, tmp_logits, tmp_ple);
        const def_short = maxAbsF32(tmp_logits, c2_dir_logits);
        std.debug.print("ple-cont[{s} defect_drop_ple_128+5]: l_diff={d:.6}\n", .{ label_prefix, def_short });
        if (!(def_short >= 0.005)) return error.PleDropShortTailUndetected;
    }

    if (first_err) |e| return e;
}

/// The GDN block scan of one prompt step, whole or in two scans that meet at row `s`, a multiple of 64 (#80).
const ScanSplit = struct {
    ctx: *qs.Context,
    m: i32,
    /// oQ4e: F32 state and the exact gate. HINT8 and HINT4L: BF16 state.
    oq4e: bool,
    /// The step continues an earlier one.
    warm: bool,
    qkvz: qs.Tensor,
    ab: qs.Tensor,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,
    conv_in: qs.Tensor,
    state_in: qs.Tensor,
    w: qs.Tensor,
    u: qs.Tensor,
    a: qs.Tensor,
    g_cum: qs.Tensor,
    q: qs.Tensor,
    k: qs.Tensor,

    /// `mid` and `mid_conv` are the copy at `s`; `mid_bf16` is the copy of a BF16 state.
    const Out = struct { y: qs.Tensor, state: qs.Tensor, conv: qs.Tensor, mid: qs.Tensor, mid_conv: qs.Tensor, ends_f32: qs.Tensor, mid_bf16: qs.Tensor };
    const Middle = enum { f32, bf16 };

    fn init(ctx: *qs.Context, arena: *qs.Arena, m: i32, oq4e: bool, warm: bool, alog: f32, seed: u64) !ScanSplit {
        const nc = @divTrunc(m + 63, 64);
        const self: ScanSplit = .{
            .ctx = ctx,
            .m = m,
            .oq4e = oq4e,
            .warm = warm,
            .qkvz = try arena.allocTensor(&.{ 1, m, 12288 }, .bfloat16),
            .ab = try arena.allocTensor(&.{ 1, m, 64 }, .bfloat16),
            .conv_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16),
            .a_log = try arena.allocTensor(&.{32}, .float32),
            .dt_bias = try arena.allocTensor(&.{32}, .bfloat16),
            .q_scale = try arena.allocTensor(&.{1}, .bfloat16),
            .k_scale = try arena.allocTensor(&.{1}, .bfloat16),
            .conv_in = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16),
            .state_in = try arena.allocTensor(&.{ 1, 32, 128, 128 }, if (oq4e) .float32 else .bfloat16),
            .w = try arena.allocTensor(&.{ 1, 32, nc, 64, 128 }, .bfloat16),
            .u = try arena.allocTensor(&.{ 1, 32, nc, 64, 128 }, .bfloat16),
            .a = try arena.allocTensor(&.{ 1, 32, nc, 64, 64 }, .bfloat16),
            .g_cum = try arena.allocTensor(&.{ 1, 32, nc, 64 }, .float32),
            .q = try arena.allocTensor(&.{ 1, nc * 64, 16, 128 }, .bfloat16),
            .k = try arena.allocTensor(&.{ 1, nc * 64, 16, 128 }, .bfloat16),
        };
        fillBf16(self.qkvz.hostSlice(u16).?, seed + 1, 0.4);
        fillBf16(self.ab.hostSlice(u16).?, seed + 2, 0.6);
        fillBf16(self.conv_w.hostSlice(u16).?, seed + 3, 0.25);
        fillF32Varied(self.a_log, seed + 4, alog, 0.35);
        fillBf16Varied(self.dt_bias, seed + 5, 0.1, 0.4);
        fillBf16Const(self.q_scale, 1.0 / 128.0);
        fillBf16Const(self.k_scale, 1.0 / @sqrt(128.0));
        fillBf16(self.conv_in.hostSlice(u16).?, seed + 6, 0.4);
        if (oq4e) fillF32Varied(self.state_in, seed + 7, 0.0, 0.3) else fillBf16(self.state_in.hostSlice(u16).?, seed + 7, 0.3);
        return self;
    }

    fn output(self: *const ScanSplit, arena: *qs.Arena) !Out {
        const state = [_]i32{ 1, 32, 128, 128 };
        const out: Out = .{
            .y = try arena.allocTensor(&.{ 1, self.m, 32, 128 }, .bfloat16),
            .state = try arena.allocTensor(&state, self.state_in.dtype),
            .conv = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16),
            .mid = try arena.allocTensor(&state, .float32),
            .mid_conv = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16),
            .ends_f32 = try arena.allocTensor(&state, .float32),
            .mid_bf16 = try arena.allocTensor(&state, .bfloat16),
        };
        clear(&out);
        return out;
    }

    fn clear(out: *const Out) void {
        inline for (@typeInfo(Out).@"struct".field_names) |name| @memset(@field(out, name).hostSlice(u8).?, 0xA5);
    }

    fn rowsOf(t: qs.Tensor, row_dim: usize) i32 {
        return if (row_dim == 2) t.shape[2] * 64 else t.shape[1];
    }

    /// The blocks of the rows `from..to` in a tensor of the preparation. `from` starts a block.
    fn part(t: qs.Tensor, from: i32, to: i32, row_dim: usize) !qs.Tensor {
        const from_block = @divExact(from, 64);
        const blocks = @divTrunc(to + 63, 64) - from_block;
        var dims: [5]i32 = undefined;
        const nd: usize = @intCast(t.ndim);
        for (0..nd) |i| dims[i] = t.shape[i];
        const per_block = t.hostSlice(u8).?.len / @as(usize, @intCast(@divExact(rowsOf(t, row_dim), 64)));
        dims[row_dim] = if (row_dim == 2) blocks else blocks * 64;
        return viewAt(t, @as(usize, @intCast(from_block)) * per_block, dims[0..nd], t.dtype);
    }

    fn prep(self: *const ScanSplit, enc: *qs.Encoder, from: i32, to: i32, conv_in: ?qs.Tensor, conv_out: qs.Tensor) !void {
        const f: usize = @intCast(from);
        const ab = try viewAt(self.ab, f * 64 * 2, &.{ 1, to - from, 64 }, .bfloat16);
        _ = try turbonax_gdn.encodeWyPrepV6(self.ctx.dev, &self.ctx.pipelines, enc, .{
            .qkv = try viewAt(self.qkvz, f * 12288 * 2, &.{ 1, to - from, 12288 }, .bfloat16),
            .conv_state = conv_in,
            .conv_w = self.conv_w,
            .a_in = ab,
            .b_in = ab,
            .a_log = self.a_log,
            .dt_bias = self.dt_bias,
            .q_scale = self.q_scale,
            .k_scale = self.k_scale,
            .w = try part(self.w, from, to, 2),
            .u = try part(self.u, from, to, 2),
            .a = try part(self.a, from, to, 2),
            .g_cum = try part(self.g_cum, from, to, 2),
            .q_out = try part(self.q, from, to, 1),
            .k_out = try part(self.k, from, to, 1),
            .conv_out = conv_out,
            .gate_f32 = self.oq4e,
        });
    }

    fn scan(self: *const ScanSplit, enc: *qs.Encoder, from: i32, to: i32, state_in: ?qs.Tensor, y: qs.Tensor, state_out: qs.Tensor) !void {
        _ = try turbonax_gdn.encodeWyStateOutV6Dv8(self.ctx.dev, &self.ctx.pipelines, enc, .{
            .q = try part(self.q, from, to, 1),
            .k = try part(self.k, from, to, 1),
            .w = try part(self.w, from, to, 2),
            .u = try part(self.u, from, to, 2),
            .a = try part(self.a, from, to, 2),
            .g_cum = try part(self.g_cum, from, to, 2),
            .state_in = state_in,
            .y = try viewAt(y, @as(usize, @intCast(from)) * 4096 * 2, &.{ 1, to - from, 32, 128 }, .bfloat16),
            .state_out = state_out,
        });
    }

    /// Computes the rows `0..to` in one scan, as a step without a copy does.
    fn whole(self: *const ScanSplit, to: i32, out: *const Out) !void {
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try self.prep(&enc, 0, to, if (self.warm) self.conv_in else null, out.conv);
        enc.memoryBarrierBuffers();
        try self.scan(&enc, 0, to, if (self.warm) self.state_in else null, out.y, out.state);
        enc.end();
        _ = try cb.commitAndWait();
    }

    /// Computes all rows in two scans that meet at `s`, with the kernels and the order of `encodeGdnBlocksWithTap`.
    /// `middle` = bf16 is the defect that the check must see: the state between the scans loses bits.
    fn split(self: *const ScanSplit, s: i32, out: *const Out, middle: Middle) !void {
        const dev = self.ctx.dev;
        const cache = &self.ctx.pipelines;
        var before = try viewAt(self.qkvz, @as(usize, @intCast(s - 3)) * 12288 * 2, &.{ 3, 12288 }, .bfloat16);
        before.shape[1] = 8192;
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try qs_ops.ops.copyStrided(dev, cache, &enc, before, try viewAt(out.mid_conv, 0, &.{ 3, 8192 }, .bfloat16));
        if (self.warm and !self.oq4e) try qs_ops.ops.cast(dev, cache, &enc, self.state_in, out.ends_f32);
        enc.memoryBarrierBuffers();
        try self.prep(&enc, 0, s, if (self.warm) self.conv_in else null, try viewAt(out.mid_bf16, 0, &.{ 1, 3, 8192 }, .bfloat16));
        try self.prep(&enc, s, self.m, out.mid_conv, out.conv);
        enc.memoryBarrierBuffers();
        const first: ?qs.Tensor = if (!self.warm) null else if (self.oq4e) self.state_in else out.ends_f32;
        try self.scan(&enc, 0, s, first, out.y, out.mid);
        enc.memoryBarrierBuffers();
        if (middle == .bf16) {
            try qs_ops.ops.cast(dev, cache, &enc, out.mid, out.mid_bf16);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.cast(dev, cache, &enc, out.mid_bf16, out.mid);
            enc.memoryBarrierBuffers();
        }
        try self.scan(&enc, s, self.m, out.mid, out.y, if (self.oq4e) out.state else out.ends_f32);
        if (!self.oq4e) {
            try qs_ops.ops.cast(dev, cache, &enc, out.mid, out.mid_bf16);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.cast(dev, cache, &enc, out.ends_f32, out.state);
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn sameBits(x: qs.Tensor, y: qs.Tensor) bool {
        return std.mem.eql(u8, x.hostSlice(u8).?, y.hostSlice(u8).?);
    }

    /// `a_log` for a state that loses about a tenth in 64 rows. With the larger values nothing of it is left.
    const SLOW_DECAY: f32 = -6.0;

    /// Returns how many of `splits` differ from the whole scan, or from a step that ends at the split.
    fn check(ctx: *qs.Context, m: i32, oq4e: bool, warm: bool, alog: f32, splits: []const i32) !usize {
        const rows: usize = @intCast(m + 64);
        var arena = try ctx.createArena(rows * (2 * 12288 + 4 * 32 * 128 + 2 * 32 * 64 + 4 * 32 + 4 * 16 * 128 + 3 * 2 * 4096 + 256) + 64 * 1024 * 1024);
        defer arena.deinit();
        const in = try init(ctx, &arena, m, oq4e, warm, alog, 0x8000 + @as(u64, @intCast(m)));
        const want = try in.output(&arena);
        const got = try in.output(&arena);
        const head = try in.output(&arena);
        try in.whole(m, &want);
        var wrong: usize = 0;
        for (splits) |s| {
            clear(&got);
            try in.split(s, &got, .f32);
            try in.whole(s, &head);
            const y = sameBits(want.y, got.y);
            const state = sameBits(want.state, got.state);
            const conv = sameBits(want.conv, got.conv);
            const copy = sameBits(head.state, if (oq4e) got.mid else got.mid_bf16) and sameBits(head.conv, got.mid_conv);
            if (y and state and conv and copy) continue;
            wrong += 1;
            std.debug.print("[#80 scan] WRONG rows {d} split {d} {s} warm {} decay {d}: same y {}, state {}, conv {}, copy {}\n", .{ m, s, if (oq4e) "oQ4e" else "HINT", warm, alog, y, state, conv, copy });
        }
        if (alog == SLOW_DECAY) {
            try in.split(splits[0], &got, .bf16);
            try std.testing.expect(!sameBits(want.y, got.y) or !sameBits(want.state, got.state));
        }
        return wrong;
    }
};

test "#80: the GDN scan in two parts has the bits of the whole scan, and the copy those of a step that ends there" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(0x80);
    const r = prng.random();
    var wrong: usize = 0;
    var cases: usize = 0;
    for ([_]bool{ false, true }) |oq4e| for ([_]bool{ false, true }) |warm| for ([_]f32{ ScanSplit.SLOW_DECAY, -0.25, 1.5 }) |alog| {
        for ([_]i32{ 129, 192, 512, 1000, 2047 }) |m| {
            const last = @divFloor(m - 64, 64) * 64;
            const splits = [_]i32{ 64, @min(128, last), last, 64 * r.intRangeAtMost(i32, 1, @divExact(last, 64)), 64 * r.intRangeAtMost(i32, 1, @divExact(last, 64)) };
            wrong += try ScanSplit.check(&ctx, m, oq4e, warm, alog, &splits);
            cases += splits.len;
        }
    };
    // A first turn at 16K: 17,721 tokens of history and an opener of 4, less the last token.
    for ([_]bool{ false, true }) |oq4e| {
        const splits = [_]i32{ 64, 9024, 17600 };
        wrong += try ScanSplit.check(&ctx, 17724, oq4e, false, ScanSplit.SLOW_DECAY, &splits);
        cases += splits.len;
    }
    std.debug.print("[#80 scan] {d} of {d} cases wrong\n", .{ wrong, cases });
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "ple-continuation: kernel 0-ULP (1x216 vs 2x108 & 3x72, M>64 warm) + defect proofs" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    try runPleConvContinuationKernelCheck(&ctx);
}

test "ple-continuation: 4L HINT8 P=216 (1x216 vs 2x108 & 3x72, M>64 dir+t1, 0-ULP trunk)" {
    try runModelSuite("4L_HINT8", .{
        .n_layers = 4,
        .full_interval = 4,
        .has_ple = true,
        .ple_idx = 2,
        .is_hint4l = false,
        .ple_cont_golden = &TRUNK_GOLDEN_4L_HINT8,
    });
}

test "ple-continuation: 4L HINT4L P=216 (1x216 vs 2x108 & 3x72, M>64 dir+t1, 0-ULP trunk)" {
    try runModelSuite("4L_HINT4L", .{
        .n_layers = 4,
        .full_interval = 4,
        .has_ple = true,
        .ple_idx = 2,
        .is_hint4l = true,
        .ple_cont_golden = &TRUNK_GOLDEN_4L_HINT4L,
    });
}
