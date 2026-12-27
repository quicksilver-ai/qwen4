// SPDX-License-Identifier: Apache-2.0
//! Exact Qwen4 PLE (Per-Layer Embedding) n-gram hashing, EOS-cut tree/linear traversal,
//! and stored row format descriptors (`bf16`, `hint4l_g16_b128f`, `hint4xl_g16m8_b128f`).
//!
//! Bit-for-bit identical (0-ULP) to Qwen4 `0.2.1` (`ple_table.zig` / `ple_gpu_gather.zig`)
//! and `mlx-serve` `qwen4_exp`. Serves as the exact host oracle for the GPU `PleGatherCore`.

const std = @import("std");
const wval = @import("../routes/weights.zig");

pub const MAX_HEADS: usize = 32;
pub const MAX_NGRAM_SIZE: usize = 8;

const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;
const SPLITMIX_M1: u64 = 0xBF58476D1CE4E5B9;
const SPLITMIX_M2: u64 = 0x94D049BB133111EB;
const PRIME_1: u64 = 10007;

/// Zero-copy Metal `uint64 [pages, 512]` wrap geometry (`4096 B/row = 512 u64s/row`),
/// owned by `routes/weights.zig` (`MAX_PLE_WRAP_PAGES`, protecting `qs.Tensor.shape[0]: i32`).
pub const WRAP_ROW_BYTES: usize = @intCast(wval.PLE_WRAP_PAGE_BYTES);
pub const WRAP_ELEM_BYTES: usize = @sizeOf(u64);
pub const WRAP_ROW_ELEMS: usize = @intCast(wval.PLE_WRAP_ROW_ELEMS);

pub const PleConfig = struct {
    ngram_size: u32 = 3,
    heads_per_ngram: u32 = 8,
    ngram_vocab_size_base: u64 = 10_000_000,
    divisible_by: u64 = 512,
    split_parts: u32 = 128,
    seed: u64 = 1234,

    pub fn numHeads(self: PleConfig) u32 {
        if (self.ngram_size < 2) return 0;
        return (self.ngram_size - 1) * self.heads_per_ngram;
    }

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

pub const RowFormat = enum(u8) {
    bf16 = 0,
    hint4l_g16_b128f = 1,
    hint4xl_g16m8_b128f = 2,

    pub const hint4l_row_width: u32 = 128;
    pub const hint4l_row_bytes: usize = 72;
    pub const hint4xl_row_bytes: usize = 76;

    pub fn formatCode(self: RowFormat) i64 {
        return @intFromEnum(self);
    }

    pub fn rowBytes(self: RowFormat, dim: u32) usize {
        return switch (self) {
            .bf16 => @as(usize, dim) * 2,
            .hint4l_g16_b128f => hint4l_row_bytes,
            .hint4xl_g16m8_b128f => hint4xl_row_bytes,
        };
    }

    pub fn dtype(self: RowFormat) []const u8 {
        return switch (self) {
            .bf16 => "BF16",
            .hint4l_g16_b128f, .hint4xl_g16m8_b128f => "U8",
        };
    }
};

/// IEEE f32 -> bf16 round-to-nearest-even matching TurboNAX & `ple_gpu_gather.zig`.
pub inline fn bf16Rne(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @intCast((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

/// Validates whether a resident host table `(ptr, len)` can be zero-copy wrapped as
/// `uint64 [pages, 512]` under the single-owner `routes/weights.zig` `MAX_PLE_WRAP_PAGES` limit.
pub fn validateZeroCopyWrap(ptr_addr: usize, len_bytes: usize, page_size: usize) ?struct { pages: u32, row_elems: u32 } {
    if (page_size == 0 or (ptr_addr % page_size) != 0) return null;
    const pages = wval.validatePleTableWrap(len_bytes) catch return null;
    return .{ .pages = @intCast(pages), .row_elems = WRAP_ROW_ELEMS };
}

pub inline fn splitmix64(v0: u64) u64 {
    var v = v0 +% SPLITMIX_GAMMA;
    v = (v ^ (v >> 30)) *% SPLITMIX_M1;
    v = (v ^ (v >> 27)) *% SPLITMIX_M2;
    return v ^ (v >> 31);
}

fn isPrime(v: u64) bool {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    var d: u64 = 3;
    while (d * d <= v) : (d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

fn nthPrimeAfter(start: u64, count: u32) u64 {
    var p = start;
    for (0..count) |_| {
        p += 1;
        while (!isPrime(p)) p += 1;
    }
    return p;
}

pub const NgramHash = struct {
    ngram_size: u32,
    heads_per_ngram: u32,
    n_heads: u32,
    eos: u32,
    multipliers: [MAX_NGRAM_SIZE]i64 = @splat(0),
    vocab: [MAX_HEADS]i64 = @splat(0),
    offsets: [MAX_HEADS]i64 = @splat(0),
    total_rows: u64 = 0,

    pub fn init(
        unigram_vocab: u32,
        ngram_size: u32,
        heads_per_ngram: u32,
        vocab_base: u64,
        divisor: u64,
        seed: u64,
        ple_layer_index: u32,
        eos: u32,
    ) !NgramHash {
        if (ngram_size < 2 or ngram_size > MAX_NGRAM_SIZE) return error.InvalidQwen4NgramSize;
        if (heads_per_ngram == 0 or (ngram_size - 1) * heads_per_ngram > MAX_HEADS) return error.InvalidQwen4NgramHeads;
        if (divisor == 0 or vocab_base < 2) return error.InvalidQwen4NgramVocab;

        var h: NgramHash = .{
            .ngram_size = ngram_size,
            .heads_per_ngram = heads_per_ngram,
            .n_heads = (ngram_size - 1) * heads_per_ngram,
            .eos = eos,
        };
        const max_long: u64 = (1 << 63) - 1;
        const half_bound: u64 = @max(1, (max_long / @max(unigram_vocab, 1)) / 2);
        const base_seed: u64 = seed +% PRIME_1 *% ple_layer_index;
        for (0..ngram_size) |i| {
            const v = base_seed +% SPLITMIX_GAMMA *% (@as(u64, i) + 1);
            h.multipliers[i] = @intCast(2 * (splitmix64(v) % half_bound) + 1);
        }
        var total: u64 = 0;
        for (0..h.n_heads) |i| {
            const global = ple_layer_index * h.n_heads + @as(u32, @intCast(i));
            const size = nthPrimeAfter(vocab_base - 1, global + 1);
            h.vocab[i] = @intCast(size);
            h.offsets[i] = @intCast(total);
            total += size;
        }
        h.total_rows = (total + divisor - 1) / divisor * divisor;
        return h;
    }

    /// Computes exact per-head row IDs for a linear token sequence `ids` following context `prev`
    /// (`prev.len == ngram_size - 1`; fill with `eos` at BOS).
    pub fn rowIds(self: *const NgramHash, prev: []const u32, ids: []const u32, out: []i64) void {
        const ctx: usize = self.ngram_size - 1;
        std.debug.assert(prev.len == ctx and out.len == ids.len * self.n_heads);
        var last_eos: i64 = -1;
        var t: usize = 0;
        while (t < ctx + ids.len) : (t += 1) {
            const tok = if (t < prev.len) prev[t] else ids[t - prev.len];
            if (t >= ctx) {
                const seg_pos: i64 = @as(i64, @intCast(t)) - (last_eos + 1);
                var mixed: i64 = @as(i64, tok) *% self.multipliers[0];
                const row = out[(t - ctx) * self.n_heads ..][0..self.n_heads];
                var n: usize = 2;
                var pos: usize = 1;
                while (n <= self.ngram_size) : (n += 1) {
                    while (pos < n) : (pos += 1) {
                        const shifted: u32 = if (seg_pos >= @as(i64, @intCast(pos)) and t >= pos)
                            (if (t - pos < prev.len) prev[t - pos] else ids[(t - pos) - prev.len])
                        else
                            self.eos;
                        mixed ^= @as(i64, shifted) *% self.multipliers[pos];
                    }
                    const h0 = (n - 2) * self.heads_per_ngram;
                    for (h0..h0 + self.heads_per_ngram) |hh| {
                        row[hh] = @mod(mixed, self.vocab[hh]) + self.offsets[hh];
                    }
                }
            }
            if (tok == self.eos) last_eos = @intCast(t);
        }
    }

    /// Computes the exact PLE table row ID for a single head `h` given an unpacked
    /// `[ngram_size]` token window (`window[0]` = current token, `window[1]` = parent, ...).
    /// Single owner shared by `rowIdsFromWindow` and `PleDiskTable` (0-ULP vs Metal kernel).
    pub fn rowIdForHead(self: *const NgramHash, window: []const u32, h: usize) i64 {
        std.debug.assert(window.len == self.ngram_size and h < self.n_heads);
        const order: usize = 2 + h / self.heads_per_ngram;
        var mixed: u64 = @as(u64, window[0]) *% @as(u64, @bitCast(self.multipliers[0]));
        var cut = false;
        for (1..order) |pos| {
            const ptok = window[pos];
            cut = cut or (ptok == self.eos);
            const eff: u64 = if (cut) self.eos else ptok;
            mixed ^= eff *% @as(u64, @bitCast(self.multipliers[pos]));
        }
        const signed_mixed: i64 = @bitCast(mixed);
        var r: i64 = @rem(signed_mixed, self.vocab[h]);
        if (r < 0) r += self.vocab[h];
        return r + self.offsets[h];
    }

    /// Computes exact per-head row IDs matching the Metal `PLE_GPU_GATHER` kernel directly from
    /// an unpacked `[total_tokens, ngram_size]` token window (where `win[0]` is current token,
    /// `win[1]` is parent, `win[2]` is grandparent, etc.).
    pub fn rowIdsFromWindow(self: *const NgramHash, window: []const u32, out_heads: []i64) void {
        std.debug.assert(window.len == self.ngram_size and out_heads.len == self.n_heads);
        for (0..self.n_heads) |h| {
            out_heads[h] = self.rowIdForHead(window, h);
        }
    }
};

/// Builds the exact `[ngram_size]` linear n-gram window for token `ti` in `tokens` given the
/// preceding `ctx_len = ngram_size - 1` tokens `prev_ctx` (oldest -> newest).
/// Single owner shared by `forward_dataflow` GPU prep and `PleDiskTable` CPU gather.
pub fn buildLinearWindow(prev_ctx: []const u32, tokens: []const u32, ti: usize, out_window: []u32) void {
    const nsz = out_window.len;
    const ctx_len = prev_ctx.len;
    std.debug.assert(nsz >= 2 and ctx_len == nsz - 1 and ti < tokens.len);
    out_window[0] = tokens[ti];
    for (1..nsz) |pos| {
        out_window[pos] = if (ti >= pos)
            tokens[ti - pos]
        else
            prev_ctx[ctx_len + ti - pos];
    }
}

/// Advances the `ctx_len = ngram_size - 1` sliding token history `prev_ctx` across `tokens`.
/// Single owner shared by `forward_dataflow` step preparation and `MetalExecutor` prefill lookahead.
pub fn advancePrevCtx(prev_ctx: []const u32, tokens: []const u32, out_next: []u32) void {
    const ctx_len = prev_ctx.len;
    std.debug.assert(out_next.len == ctx_len);
    for (0..ctx_len) |k| {
        const idx_seq = tokens.len + k;
        out_next[k] = if (idx_seq < ctx_len) prev_ctx[idx_seq] else tokens[idx_seq - ctx_len];
    }
}

test "ple_hash: exact 0.2.1 NgramHash linear rowIds == GPU-form rowIdsFromWindow + EOS cut" {
    const testing = std.testing;
    const eos: u32 = 151645;
    const h = try NgramHash.init(248320, 3, 4, 1000, 512, 10007, 0, eos);
    try testing.expectEqual(@as(u32, 8), h.n_heads);
    try testing.expectEqual(@as(i64, 1009), h.vocab[0]); // first prime >= 1000
    try testing.expectEqual(@as(i64, 1013), h.vocab[1]); // second prime >= 1000
    try testing.expect((h.total_rows % 512) == 0);

    // Linear sequence containing an EOS boundary in the middle.
    const prev = [_]u32{ 42, 99 };
    const ids = [_]u32{ 100, eos, 200, 300, 400 };
    var lin_out: [ids.len * 8]i64 = undefined;
    h.rowIds(&prev, &ids, &lin_out);

    // Verify every position matches the GPU-window form identically (0 mismatch).
    for (0..ids.len) |ti| {
        const w0 = ids[ti];
        const w1 = if (ti >= 1) ids[ti - 1] else prev[1];
        const w2 = if (ti >= 2) ids[ti - 2] else if (ti == 1) prev[1] else prev[0];
        const win = [_]u32{ w0, w1, w2 };
        var gpu_out: [8]i64 = undefined;
        h.rowIdsFromWindow(&win, &gpu_out);
        try testing.expectEqualSlices(i64, lin_out[ti * 8 ..][0..8], &gpu_out);
    }

    // Verify EOS cut: token 200 right after EOS ignores everything before EOS.
    const prev_alt = [_]u32{ 7777, 8888 };
    var alt_out: [ids.len * 8]i64 = undefined;
    h.rowIds(&prev_alt, &ids, &alt_out);
    try testing.expectEqualSlices(i64, lin_out[2 * 8 ..][0..8], alt_out[2 * 8 ..][0..8]);
    try testing.expectEqualSlices(i64, lin_out[3 * 8 ..][0..8], alt_out[3 * 8 ..][0..8]);

    // Verify zero-copy uint64 [pages, 512] wrapper validation using single-owner MAX_PLE_WRAP_PAGES (#127).
    const wrap_12g = validateZeroCopyWrap(16384 * 10, 12 * 1024 * 1024 * 1024, 16384);
    try testing.expect(wrap_12g != null);
    try testing.expectEqual(@as(u32, 512), wrap_12g.?.row_elems);
    const wrap_hint8 = validateZeroCopyWrap(16384, 160_003_584 * 256, 16384);
    try testing.expect(wrap_hint8 != null);
    try testing.expectEqual(@as(u32, 10_000_224), wrap_hint8.?.pages);
    try testing.expect(validateZeroCopyWrap(16384 + 8, 4096, 16384) == null); // unaligned ptr refused
    try testing.expect(validateZeroCopyWrap(16384, @intCast(wval.MAX_PLE_WRAP_BYTES + wval.PLE_WRAP_PAGE_BYTES), 16384) == null); // > i32 pages refused
}
