// SPDX-License-Identifier: Apache-2.0
//! PLE storage mode policy (`auto`/`resident`/`mmap`) and speculative partial-accept
//! rewind state (`PleHistoryRing`) for both `routes/hint8` and `routes/oq4e`.
//!
//! Matches `qwen4_exp` (`resolve_ple_runtime_mode`: `mmap` when checkpoint exceeds 70% of
//! physical memory, else `resident` zero-copy `uint64 [pages, 512]`) and `qwen4_hint8`
//! exact EOS-cut n-gram window tracking across partial-accept verify rewinds.

const std = @import("std");
const ple_hash = @import("ple_hash.zig");

pub const PleRuntimeMode = enum(u8) {
    auto,
    resident,
    mmap,
};

pub const ResolvedPleMode = enum(u8) {
    resident,
    mmap,
};

pub const ModeError = error{
    InvalidPleMode,
};

pub fn parsePleMode(raw: []const u8) ModeError!PleRuntimeMode {
    if (std.ascii.eqlIgnoreCase(raw, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(raw, "resident")) return .resident;
    if (std.ascii.eqlIgnoreCase(raw, "mmap") or std.ascii.eqlIgnoreCase(raw, "ssd_mmap")) return .mmap;
    return error.InvalidPleMode;
}

/// Resolves `auto` -> `mmap` when `checkpoint_bytes > 0.70 * physical_memory_bytes`,
/// matching `qwen4_exp` `resolve_ple_runtime_mode`.
pub fn resolvePleMode(
    requested: PleRuntimeMode,
    checkpoint_bytes: u64,
    physical_memory_bytes: u64,
) ResolvedPleMode {
    return switch (requested) {
        .resident => .resident,
        .mmap => .mmap,
        .auto => {
            if (physical_memory_bytes == 0) return .resident;
            // Compare `checkpoint_bytes * 10 > physical_memory_bytes * 7` without float rounding
            const lhs: u128 = @as(u128, checkpoint_bytes) * 10;
            const rhs: u128 = @as(u128, physical_memory_bytes) * 7;
            return if (lhs > rhs) .mmap else .resident;
        },
    };
}

/// Snapshot of the last `ngram_size - 1` tokens before a speculative verify step,
/// allowing zero-replay exact restoration after partial acceptance.
pub const PleSpecSnapshot = struct {
    hist_len: u8,
    prev_tokens: [ple_hash.MAX_NGRAM_SIZE]u32,
    seq_len: u32,
};

pub const PleHistoryTracker = struct {
    ngram_size: u8,
    eos_token_id: u32,
    seq_len: u32 = 0,
    /// Sliding history of up to `ngram_size - 1` most recent tokens (oldest -> newest).
    hist: [ple_hash.MAX_NGRAM_SIZE]u32 = @splat(0),
    hist_len: u8 = 0,

    pub fn init(ngram_size: u8, eos_token_id: u32) PleHistoryTracker {
        return .{
            .ngram_size = ngram_size,
            .eos_token_id = eos_token_id,
        };
    }

    pub fn snapshot(self: *const PleHistoryTracker) PleSpecSnapshot {
        return .{
            .hist_len = self.hist_len,
            .prev_tokens = self.hist,
            .seq_len = self.seq_len,
        };
    }

    pub fn restore(self: *PleHistoryTracker, snap: PleSpecSnapshot) void {
        self.hist_len = snap.hist_len;
        self.hist = snap.prev_tokens;
        self.seq_len = snap.seq_len;
    }

    /// Builds the exact `[ngram_size]` window `[cur_tok, prev_1, prev_2, ...]`
    /// (padded with `eos_token_id` before sequence start) and appends `cur_tok`.
    pub fn pushAndWindow(self: *PleHistoryTracker, cur_tok: u32, out_window: []u32) void {
        const n: usize = self.ngram_size;
        out_window[0] = cur_tok;
        for (1..n) |pos| {
            if (pos <= self.hist_len) {
                out_window[pos] = self.hist[@as(usize, self.hist_len) - pos];
            } else {
                out_window[pos] = self.eos_token_id;
            }
        }
        const cap: usize = if (n > 1) n - 1 else 0;
        if (cap > 0) {
            if (self.hist_len < cap) {
                self.hist[self.hist_len] = cur_tok;
                self.hist_len += 1;
            } else {
                for (0..cap - 1) |i| self.hist[i] = self.hist[i + 1];
                self.hist[cap - 1] = cur_tok;
            }
        }
        self.seq_len += 1;
    }
};
