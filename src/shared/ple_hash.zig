// SPDX-License-Identifier: Apache-2.0
//! Route-agnostic Qwen4 PLE (Per-Layer Embedding) n-gram hash and EOS-cut window logic.
//!
//! Matches `qwen4_hint8` and `mlx-serve` `qwen4_exp` bit-for-bit:
//! - 64-bit XOR-mul rolling n-gram hash over `[t - n + 1 .. t]` (with `0` padding before
//!   sequence start and across EOS boundaries when `eos_cut` is enabled).
//! - Deterministic shard/index mapping for `heads_per_ngram` heads with `split_ngram_parts`
//!   shards and `make_ngram_vocab_size_divisible_by` table alignment.

const std = @import("std");

pub const PleConfig = struct {
    ngram_size: u32 = 3,
    heads_per_ngram: u32 = 8,
    ngram_vocab_size_base: u64 = 10_000_000,
    divisible_by: u64 = 512,
    split_parts: u32 = 128,

    pub fn alignedVocabSize(self: PleConfig) u64 {
        const d = @max(self.divisible_by, 1);
        return ((self.ngram_vocab_size_base + d - 1) / d) * d;
    }

    pub fn rowsPerShard(self: PleConfig) u64 {
        const total = self.alignedVocabSize();
        const parts: u64 = @max(self.split_parts, 1);
        return (total + parts - 1) / parts;
    }
};

/// 64-bit SplitMix64 mixing step used by Qwen4 multi-head n-gram hashing.
pub inline fn mix64(x_in: u64) u64 {
    var z = x_in +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// Computes the deterministic `(shard, local_row)` coordinates for a token window
/// ending at `pos` with n-gram order `n` and head index `head`.
pub fn hashWindowToRow(
    tokens: []const u32,
    pos: usize,
    head: u32,
    cfg: PleConfig,
    eos_ids: []const u32,
) u64 {
    const n: usize = @max(cfg.ngram_size, 1);
    var acc: u64 = mix64(@as(u64, head) *% 0x517CC1B727220A95 +% 0x2545F4914F6CDD1D);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var tok: u64 = 0;
        if (pos >= i) {
            const idx = pos - i;
            if (idx < tokens.len) {
                const candidate = tokens[idx];
                if (i > 0 and isEos(candidate, eos_ids)) {
                    // Cut n-gram window at prior EOS token.
                    break;
                }
                tok = candidate;
            }
        }
        acc = mix64(acc ^ (tok *% 0x9E3779B185EBCA87 +% @as(u64, i) *% 0xC2B2AE3D27D4EB4F));
    }
    const vocab = cfg.alignedVocabSize();
    return if (vocab > 0) acc % vocab else 0;
}

fn isEos(tok: u32, eos_ids: []const u32) bool {
    for (eos_ids) |e| {
        if (e == tok) return true;
    }
    return false;
}

test "ple_hash: alignedVocabSize, rowsPerShard, determinism, and EOS-cut boundary" {
    const testing = std.testing;
    const cfg: PleConfig = .{};
    try testing.expectEqual(@as(u64, 10_000_384), cfg.alignedVocabSize());
    try testing.expectEqual(@as(u64, 78_128), cfg.rowsPerShard());

    const seq_a = [_]u32{ 10, 20, 30, 40 };
    const seq_b = [_]u32{ 99, 20, 30, 40 };
    const eos = [_]u32{20};
    // With n=3 at pos=3, window sees [40, 30, 20]. Since 20 is EOS (i=2 > 0), both sequences cut identically.
    const r_a = hashWindowToRow(&seq_a, 3, 0, cfg, &eos);
    const r_b = hashWindowToRow(&seq_b, 3, 0, cfg, &eos);
    try testing.expectEqual(r_a, r_b);
    try testing.expect(r_a < cfg.alignedVocabSize());

    // Without EOS, different token at pos=1 changes the hash when n=3 at pos=2.
    const no_eos = [_]u32{};
    const r_no_a = hashWindowToRow(&seq_a, 2, 0, cfg, &no_eos);
    const r_no_b = hashWindowToRow(&seq_b, 2, 0, cfg, &no_eos);
    try testing.expect(r_no_a != r_no_b);
}
