// SPDX-License-Identifier: Apache-2.0
//! Route-agnostic Qwen4 QSA (Query-Sparse Attention) geometry and top-K budget math.
//!
//! Shared by both `routes/hint8` (INT8 QSA) and `routes/oq4e` (BF16 QSA).

const std = @import("std");

pub const QsaGeometry = struct {
    n_heads: u32 = 4,
    head_dim: u32 = 128,
    budget: u32 = 2048,
    compress_ratio: u32 = 4,
    local_window_blocks: u32 = 1,

    /// Number of complete compressed blocks visible before the current causal tail.
    pub fn completeBlocks(self: QsaGeometry, kv_len: u32) u32 {
        const r = @max(self.compress_ratio, 1);
        return kv_len / r;
    }

    /// Number of sparse blocks to select given `kv_len` (0 when dense fits within budget).
    pub fn topKBlocks(self: QsaGeometry, kv_len: u32) u32 {
        if (kv_len <= self.budget) return 0;
        const r = @max(self.compress_ratio, 1);
        const max_blocks = self.budget / r;
        const avail = self.completeBlocks(kv_len);
        return @min(max_blocks, avail);
    }

    /// Whether sparse selection should activate at `kv_len`.
    pub fn isSparseActive(self: QsaGeometry, kv_len: u32) bool {
        return self.topKBlocks(kv_len) > 0;
    }
};

test "qsa_geom: dense below budget, sparse above budget with exact block counts" {
    const testing = std.testing;
    const g: QsaGeometry = .{ .n_heads = 4, .head_dim = 128, .budget = 2048, .compress_ratio = 4 };
    try testing.expect(!g.isSparseActive(512));
    try testing.expect(!g.isSparseActive(2048));
    try testing.expectEqual(@as(u32, 0), g.topKBlocks(2048));
    try testing.expect(g.isSparseActive(2049));
    try testing.expectEqual(@as(u32, 512), g.topKBlocks(2049));
    try testing.expectEqual(@as(u32, 512), g.completeBlocks(2049));
    try testing.expectEqual(@as(u32, 512), g.topKBlocks(16384));
}
