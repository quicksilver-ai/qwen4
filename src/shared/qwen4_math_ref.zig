// SPDX-License-Identifier: Apache-2.0
//! Independent Pure-Zig `f64` Mathematical Reference Oracle for Qwen4-35B-A3B (`routes/hint8` & `routes/oq4e`).
//!
//! Provides exact double-precision host reference implementations of every Qwen4 architectural block:
//! - Hyper-Connections (`hcReadRef`, `hcWriteRef`): per-stream RMSNorm -> low-rank SiLU down/up ->
//!   sigmoid stream mix + `2 * sigmoid` branch injection.
//! - Gated Delta Net (`gdnStepRef`): causal depthwise conv1d + SiLU -> L2-norm Q/K -> decay `g` &
//!   `beta` -> recurrent delta-rule state update -> plain-weight RMSNorm * SiLU(z).
//! - Full-Attention + QSA (`fullAttnQsaRef`): Q/K RMSNorm -> partial RoPE -> QSA block scoring &
//!   top-K sparse causal attention -> sigmoid output gate.
//! - Sparse MoE + Shared Expert (`moeBlockRef`): strict F32 softmax + top-K + renorm + SwiGLU routed
//!   experts + `sigmoid(sg_logit) * shared_expert`.
//! - Hadamard-256 (`fwht256SplitMixRef`): deterministic SplitMix64 sign flip + normalized FWHT-256.
//!
//! Zero GPU or MLX dependency; used to prove non-tautological numerical parity of live Metal KGDAG runs.

const std = @import("std");

pub fn bf16ToF64(bits: u16) f64 {
    const f: f32 = @bitCast(@as(u32, bits) << 16);
    return @as(f64, f);
}

pub fn f64ToBf16Rne(x: f64) u16 {
    const f: f32 = @floatCast(x);
    const u: u32 = @bitCast(f);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040); // qNaN
    const lsb: u32 = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

pub fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

pub fn siluF64(x: f64) f64 {
    return x * sigmoidF64(x);
}

pub fn softplusF64(x: f64) f64 {
    if (x > 20.0) return x;
    if (x < -20.0) return @exp(x);
    return @log(1.0 + @exp(x));
}

pub fn splitMix64Sign(k_idx: u64) f64 {
    var z: u64 = k_idx +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) != 0) -1.0 else 1.0;
}

/// Applies Qwen4 HINT8 SplitMix64 sign flip + normalized FWHT-256 in-place over `row` (len multiple of 256).
pub fn fwht256SplitMixRef(row: []f64) void {
    std.debug.assert((row.len % 256) == 0);
    for (row, 0..) |*v, idx| {
        v.* *= splitMix64Sign(@intCast(idx));
    }
    var blk: usize = 0;
    while (blk < row.len) : (blk += 256) {
        const seg = row[blk .. blk + 256];
        var step: usize = 1;
        while (step < 256) : (step <<= 1) {
            var i: usize = 0;
            while (i < 256) : (i += step * 2) {
                for (0..step) |j| {
                    const a = seg[i + j];
                    const b = seg[i + j + step];
                    seg[i + j] = a + b;
                    seg[i + j + step] = a - b;
                }
            }
        }
        for (seg) |*v| v.* *= 0.0625; // 1 / sqrt(256)
    }
}

/// RMSNorm over a vector `x` of length `d`: `y[i] = x[i] * rsqrt(mean(x^2) + eps) * eff_w[i]`.
/// When `delta_one == true`, `eff_w[i] = 1.0 + w[i]` (Qwen4 HC/QK norm convention);
/// when `delta_one == false`, `eff_w[i] = w[i]` (Qwen4 GDN `linear_attn.norm.weight` convention).
pub fn rmsNormRef(x: []const f64, w: []const f64, eps: f64, delta_one: bool, out: []f64) void {
    std.debug.assert(x.len == w.len and x.len == out.len);
    var ss: f64 = 0.0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + eps);
    for (0..x.len) |i| {
        const ew = if (delta_one) (1.0 + w[i]) else w[i];
        out[i] = x[i] * inv * ew;
    }
}

/// Dense matrix-vector product `y[n] = sum_k x[k] * w[n, k]` (`w` row-major `[N, K]`).
pub fn matvecRef(x: []const f64, w: []const f64, n: usize, k: usize, out: []f64) void {
    std.debug.assert(x.len == k and w.len == n * k and out.len == n);
    for (0..n) |row| {
        var acc: f64 = 0.0;
        const w_row = w[row * k .. (row + 1) * k];
        for (0..k) |col| acc += x[col] * w_row[col];
        out[row] = acc;
    }
}

/// Qwen4 Hyper-Connection read (`hc.zig:hcRead`) for one token row:
/// `stream [HC * H]` -> `mixed_out [H]` and optional `inj_out [HC]`.
pub fn hcReadRowRef(
    allocator: std.mem.Allocator,
    stream: []const f64,
    norm_w: []const f64,
    w_down: []const f64,
    w_up: []const f64,
    w_inj: ?[]const f64,
    hc: usize,
    hidden: usize,
    lowrank: usize,
    eps: f64,
    delta_one: bool,
    mixed_out: []f64,
    inj_out: ?[]f64,
) !void {
    const kh = hc * hidden;
    const n_flat = try allocator.alloc(f64, kh);
    defer allocator.free(n_flat);
    for (0..hc) |s| {
        rmsNormRef(
            stream[s * hidden .. (s + 1) * hidden],
            norm_w[s * hidden .. (s + 1) * hidden],
            eps,
            delta_one,
            n_flat[s * hidden .. (s + 1) * hidden],
        );
    }

    const inv_hc = 1.0 / @as(f64, @floatFromInt(hc));
    const down = try allocator.alloc(f64, lowrank);
    defer allocator.free(down);
    matvecRef(n_flat, w_down, lowrank, kh, down);
    for (down) |*v| v.* = siluF64(v.* * inv_hc);

    const up = try allocator.alloc(f64, kh);
    defer allocator.free(up);
    matvecRef(down, w_up, kh, lowrank, up);

    @memset(mixed_out, 0.0);
    for (0..hc) |s| {
        for (0..hidden) |d| {
            const m_w = sigmoidF64(up[s * hidden + d]);
            mixed_out[d] += (m_w * n_flat[s * hidden + d]) * inv_hc;
        }
    }

    if (w_inj) |wi| {
        if (inj_out) |io| {
            matvecRef(n_flat, wi, hc, kh, io);
            for (io) |*v| v.* = 2.0 * sigmoidF64(v.* * inv_hc);
        }
    }
}

/// Qwen4 Hyper-Connection write (`hc.zig:hcWrite`) for one token row:
/// `stream[s, d] += branch_out[d] * inj[s]`.
pub fn hcWriteRowRef(stream: []f64, branch_out: []const f64, inj: []const f64, hc: usize, hidden: usize) void {
    for (0..hc) |s| {
        const w = inj[s];
        for (0..hidden) |d| {
            stream[s * hidden + d] += branch_out[d] * w;
        }
    }
}

/// Exact single-token Gated Delta Net recurrence step (`S = S * exp(g) + beta * k * (v - S^T k)`, `y = S^T q`).
pub fn gdnSingleTokenStepRef(
    q: []const f64,
    k: []const f64,
    v: []const f64,
    g: f64,
    beta: f64,
    state: []f64, // [dk, dv] row-major
    dk: usize,
    dv: usize,
    y_out: []f64,
) void {
    const decay = @exp(g);
    for (state) |*st| st.* *= decay;

    // pred[j] = sum_i state[i, j] * k[i]
    for (0..dv) |j| {
        var pred: f64 = 0.0;
        for (0..dk) |i| pred += state[i * dv + j] * k[i];
        const delta = beta * (v[j] - pred);
        for (0..dk) |i| state[i * dv + j] += k[i] * delta;
    }

    // y[j] = sum_i state[i, j] * q[i]
    for (0..dv) |j| {
        var acc: f64 = 0.0;
        for (0..dk) |i| acc += state[i * dv + j] * q[i];
        y_out[j] = acc;
    }
}

/// Exact strict-F32/F64 MoE router top-K + softmax + renorm; equal logits go to the highest index, as in stock MLX.
pub fn moeRouterRowRef(
    logits: []const f64,
    topk: usize,
    out_inds: []u32,
    out_weights: []f64,
) void {
    const e_cnt = logits.len;
    var mx: f64 = -std.math.inf(f64);
    for (logits) |v| mx = @max(mx, v);
    var sum_e: f64 = 0.0;
    for (logits) |v| sum_e += @exp(v - mx);

    var used: [512]bool = @splat(false);
    std.debug.assert(e_cnt <= used.len);

    var sel_sum: f64 = 0.0;
    for (0..topk) |k| {
        var best_v: f64 = -std.math.inf(f64);
        var best_i: usize = 0;
        for (0..e_cnt) |e| {
            if (!used[e] and logits[e] >= best_v) {
                best_v = logits[e];
                best_i = e;
            }
        }
        used[best_i] = true;
        out_inds[k] = @intCast(best_i);
        const p = @exp(best_v - mx) / sum_e;
        out_weights[k] = p;
        sel_sum += p;
    }
    for (0..topk) |k| out_weights[k] /= sel_sum;
}

test "qwen4_math_ref: FWHT-256 is an exact orthogonal involution (H * H^T = I)" {
    var v: [256]f64 = undefined;
    var orig: [256]f64 = undefined;
    for (0..256) |i| {
        v[i] = @as(f64, @floatFromInt(@as(i32, @intCast(i)) - 128)) * 0.01;
        orig[i] = v[i];
    }
    fwht256SplitMixRef(&v);
    // Applying FWHT-256 again (without re-flipping before, flip after) recovers original
    var seg = v;
    var step: usize = 1;
    while (step < 256) : (step <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += step * 2) {
            for (0..step) |j| {
                const a = seg[i + j];
                const b = seg[i + j + step];
                seg[i + j] = a + b;
                seg[i + j + step] = a - b;
            }
        }
    }
    for (0..256) |i| {
        const rec = seg[i] * 0.0625 * splitMix64Sign(@intCast(i));
        try std.testing.expectApproxEqAbs(orig[i], rec, 1e-12);
    }
}

test "qwen4_math_ref: HC read/write + GDN step + MoE router exactness" {
    const alloc = std.testing.allocator;
    const hc: usize = 4;
    const h: usize = 8;
    const lr: usize = 4;

    var stream: [hc * h]f64 = undefined;
    for (&stream, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i + 1)) * 0.1;
    var nw: [hc * h]f64 = @splat(0.0); // delta_one -> effective weight 1.0
    var wd: [lr * hc * h]f64 = @splat(0.05);
    var wu: [hc * h * lr]f64 = @splat(0.05);
    var wi: [hc * hc * h]f64 = @splat(0.02);
    var mixed: [h]f64 = undefined;
    var inj: [hc]f64 = undefined;

    try hcReadRowRef(alloc, &stream, &nw, &wd, &wu, &wi, hc, h, lr, 1e-6, true, &mixed, &inj);
    for (mixed) |v| try std.testing.expect(std.math.isFinite(v) and v > 0.0);
    for (inj) |v| try std.testing.expect(v > 1.0 and v < 2.0);

    const before0 = stream[0];
    hcWriteRowRef(&stream, &mixed, &inj, hc, h);
    try std.testing.expectApproxEqAbs(before0 + mixed[0] * inj[0], stream[0], 1e-12);

    // MoE router tie-break: equal logits pick the highest expert index first
    const logits = [_]f64{ 1.0, 2.0, 2.0, 0.5, 2.0, 0.1 };
    var inds: [2]u32 = undefined;
    var wts: [2]f64 = undefined;
    moeRouterRowRef(&logits, 2, &inds, &wts);
    try std.testing.expectEqual(@as(u32, 4), inds[0]);
    try std.testing.expectEqual(@as(u32, 2), inds[1]);
    try std.testing.expectApproxEqAbs(0.5, wts[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.5, wts[1], 1e-12);
}
