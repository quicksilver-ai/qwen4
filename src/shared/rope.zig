// SPDX-License-Identifier: Apache-2.0
//! Route-agnostic Qwen4 RoPE & YaRN inverse-frequency table helpers.

const std = @import("std");

pub const RopeConfig = struct {
    rotary_dim: u32 = 64,
    theta: f64 = 10_000_000.0,
    yarn_factor: f64 = 1.0,
    yarn_mscale: f64 = 1.0,
};

/// Computes inverse frequency `1 / theta^(2*i / rotary_dim)` in fp64 for exactness.
pub fn invFreq(cfg: RopeConfig, pair_idx: u32) f64 {
    const dim_f: f64 = @floatFromInt(@max(cfg.rotary_dim, 2));
    const exp: f64 = (@as(f64, @floatFromInt(2 * pair_idx))) / dim_f;
    return 1.0 / std.math.pow(f64, cfg.theta, exp);
}

test "rope: invFreq monotonic decay with exact endpoints" {
    const testing = std.testing;
    const cfg: RopeConfig = .{ .rotary_dim = 64, .theta = 10_000_000.0 };
    try testing.expectApproxEqAbs(@as(f64, 1.0), invFreq(cfg, 0), 1e-12);
    const f1 = invFreq(cfg, 1);
    const f31 = invFreq(cfg, 31);
    try testing.expect(f1 < 1.0 and f1 > f31 and f31 > 0.0);
}
