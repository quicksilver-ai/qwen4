// SPDX-License-Identifier: Apache-2.0
//! Inputs and stock reference values for the oQ4e decode kernels: the hyper-connection step and the
//! routed plus shared expert step, 1 to 16 rows, at the real pack's shapes and formats (16 experts
//! instead of 256). Weights and inputs are invented. tools/gen_oq4e_decode_reference.py builds the
//! same ones and writes the references.
//!
//! Uses only std, so that a kernel repository can copy this file and the two .safetensors files.
//! The result of a row must not depend on the number of rows in the step.

const std = @import("std");

pub const ROWS = 16;
pub const H = 2048;
pub const HC = 4;
pub const LR = 256;
pub const EXPERTS = 16;
pub const I = 512;
pub const TOPK = 8;
pub const EPS: f32 = 1e-6;

/// Affine weights as MLX stores them, rows first.
pub const Affine = struct {
    seed: u64,
    bits: u32,
    group: u32,
    /// Scales are in [1, 2) * unit.
    unit: f32,
    n: usize,
    k: usize,

    pub fn words(a: Affine) usize {
        return a.n * a.k * a.bits / 32;
    }
    pub fn groups(a: Affine) usize {
        return a.n * a.k / a.group;
    }
    pub fn fill(a: Affine, w: []u32, scales: []u16, biases: []u16) void {
        std.debug.assert(w.len == a.words() and scales.len == a.groups() and biases.len == a.groups());
        for (w, 0..) |*v, i| v.* = @truncate(rand(a.seed, i));
        for (scales, 0..) |*v, i| v.* = bf16(@as(f32, @floatFromInt(1024 + rand(a.seed + 1, i) % 1024)) * (a.unit / 1024));
        for (biases, 0..) |*v, i| {
            const r: f32 = @floatFromInt(rand(a.seed + 2, i) % 64);
            v.* = bf16(if (a.bits == 8) -(160 + r) * a.unit else -(148 + r) * (a.unit / 16));
        }
    }
};

/// Hyper-connection step on `stream`, for one-token and short multi-row steps:
///   written = stream + branch * gate                     (only with a pending write)
///   normed  = rms_norm(written, per stream, F32) * (1 + norm_delta)
///   mixed   = mean over streams of sigmoid(up(silu(down(normed) / HC))) * normed
///   inject  = 2 * sigmoid(inject(normed) / HC)
/// `1 + norm_delta` stays in F32. Rounding that sum to bf16 at load changes the result.
pub const hyper = struct {
    pub const down: Affine = .{ .seed = 10, .bits = 8, .group = 64, .unit = 0x1p-10, .n = LR, .k = HC * H };
    pub const up: Affine = .{ .seed = 20, .bits = 8, .group = 64, .unit = 0x1p-10, .n = HC * H, .k = LR };
    pub const inject: Affine = .{ .seed = 30, .bits = 8, .group = 64, .unit = 0x1p-10, .n = HC, .k = HC * H };

    /// Checkpoint weight of the stream norm, [HC * H]; the norm multiplies by 1 + this.
    pub fn normDelta(out: *[HC * H]u16) void {
        signed(1, 1024, 0x1p-12, 0, out);
    }
    /// [ROWS, HC, H]
    pub fn stream(out: *[ROWS * HC * H]u16) void {
        signed(2, 4096, 0x1p-10, 0, out);
    }
    /// Pending write: the last block's output [ROWS, H] and its gate [ROWS, HC].
    pub fn write(branch: *[ROWS * H]u16, gate: *[ROWS * HC]u16) void {
        signed(3, 4096, 0x1p-10, 0, branch);
        signed(4, 1024, 0x1p-10, 1, gate);
    }

    const raw align(4) = @embedFile("data/oq4e_decode_hc.safetensors").*;
    const data: []align(4) const u8 = safetensorsPayload(&raw);
    const MIXED = ROWS * H;
    const INJECT = ROWS * HC;
    const STREAM = ROWS * HC * H;
    /// Without a pending write.
    pub const plain = .{ .mixed = part(data, 0, MIXED), .inject = part(data, MIXED, INJECT) };
    /// With the pending write. `stream` is the written stream.
    pub const written = .{
        .stream = part(data, MIXED + INJECT, STREAM),
        .mixed = part(data, MIXED + INJECT + STREAM, MIXED),
        .inject = part(data, 2 * MIXED + INJECT + STREAM, INJECT),
    };
    comptime {
        std.debug.assert(data.len == 2 * (2 * MIXED + 2 * INJECT + STREAM) + 8);
    }
    /// Sum over all inputs of value times position; the generator writes its own at the end.
    pub const inputs_sum = std.mem.readInt(u64, data[data.len - 8 ..], .little);
};

/// Mixture-of-experts step on `input`: router, routed experts, shared expert and its gate.
pub const moe = struct {
    /// [EXPERTS, 2 * I, H]: the I gate rows of an expert, then its I up rows.
    pub const gate_up: Affine = .{ .seed = 40, .bits = 4, .group = 64, .unit = 0x1p-8, .n = EXPERTS * 2 * I, .k = H };
    /// [EXPERTS, H, I]
    pub const down: Affine = .{ .seed = 50, .bits = 4, .group = 64, .unit = 0x1p-7, .n = EXPERTS * H, .k = I };
    pub const shared_gate: Affine = .{ .seed = 70, .bits = 8, .group = 128, .unit = 0x1p-12, .n = I, .k = H };
    pub const shared_up: Affine = .{ .seed = 80, .bits = 8, .group = 128, .unit = 0x1p-12, .n = I, .k = H };
    pub const shared_down: Affine = .{ .seed = 90, .bits = 8, .group = 128, .unit = 0x1p-11, .n = H, .k = I };
    pub const shared_expert_gate: Affine = .{ .seed = 100, .bits = 8, .group = 64, .unit = 0x1p-12, .n = 1, .k = H };

    /// Router weight, bf16 [EXPERTS, H].
    pub fn router(out: *[EXPERTS * H]u16) void {
        signed(60, 4096, 0x1p-16, 0, out);
    }
    /// [ROWS, H]
    pub fn input(out: *[ROWS * H]u16) void {
        signed(5, 4096, 0x1p-10, 0, out);
    }

    const raw align(4) = @embedFile("data/oq4e_decode_moe.safetensors").*;
    const data: []align(4) const u8 = safetensorsPayload(&raw);
    const PAIRS = ROWS * TOPK;
    /// Chosen experts [ROWS, TOPK], in stock's order.
    pub const experts = part(data, 0, PAIRS);
    pub const scores = part(data, PAIRS, PAIRS);
    /// silu(gate) * up of the routed experts, [ROWS, TOPK, I].
    pub const routed_act = part(data, 2 * PAIRS, PAIRS * I);
    /// silu(gate) * up of the shared expert, [ROWS, I].
    pub const shared_act = part(data, 2 * PAIRS + PAIRS * I, ROWS * I);
    /// Shared-expert gate before the sigmoid, [ROWS].
    pub const gate_logit = part(data, 2 * PAIRS + PAIRS * I + ROWS * I, ROWS);
    /// Output of the whole step, [ROWS, H].
    pub const output = part(data, 2 * PAIRS + PAIRS * I + ROWS * I + ROWS, ROWS * H);
    comptime {
        std.debug.assert(data.len == 2 * (2 * PAIRS + PAIRS * I + ROWS * I + ROWS + ROWS * H) + 8);
    }
    pub const inputs_sum = std.mem.readInt(u64, data[data.len - 8 ..], .little);
};

/// Values that differ in bits.
pub fn differing(got: []const u16, want: []const u16) usize {
    std.debug.assert(got.len == want.len);
    var n: usize = 0;
    for (got, want) |a, b| n += @intFromBool(a != b);
    return n;
}

/// Extract the 4-byte-aligned raw payload from a single-tensor `.safetensors` fixture.
pub fn safetensorsPayload(comptime raw: []align(4) const u8) []align(4) const u8 {
    const start: usize = comptime blk: {
        std.debug.assert(raw.len >= 16);
        const hdr_len = std.mem.readInt(u64, raw[0..8], .little);
        std.debug.assert(hdr_len >= 2 and hdr_len % 8 == 0);
        const s: usize = 8 + @as(usize, @intCast(hdr_len));
        std.debug.assert(s <= raw.len);
        std.debug.assert(raw[8] == '{' and (raw[s - 1] == '}' or raw[s - 1] == ' '));
        break :blk s;
    };
    return @alignCast(raw[start..]);
}

fn part(comptime data: []align(4) const u8, comptime at: usize, comptime n: usize) *const [n]u16 {
    return @ptrCast(@alignCast(data[at * 2 ..][0 .. n * 2]));
}

fn rand(seed: u64, i: usize) u64 {
    var z = ((seed << 32) + i) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// Multiples of `unit` in [-span / 2, span / 2) * unit, rounded to bf16, plus `offset` in bf16.
fn signed(seed: u64, comptime span: i64, unit: f32, offset: f32, out: []u16) void {
    for (out, 0..) |*v, i| {
        const r: i64 = @intCast(rand(seed, i) % @as(u64, span));
        const x = bf16(@as(f32, @floatFromInt(r - span / 2)) * unit);
        v.* = if (offset == 0) x else bf16(toF32(x) + offset);
    }
}

fn toF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// Round to nearest, ties to even.
fn bf16(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @truncate((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
}
