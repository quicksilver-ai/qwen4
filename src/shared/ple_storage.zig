// SPDX-License-Identifier: Apache-2.0
//! The two PLE storage modes (`cached` and `resident`; `load_policy.zig` picks one), OS file-cache shard store
//! (`PleFileStore`), bounded fixed-at-load sharded CLOCK hot-row cache
//! (`PleRowCache`), parallel on-demand row gather/decoder (`PleDiskTable`), and speculative
//! partial-accept rewind state (`PleHistoryTracker`).
//!
//! Design (`quicksilver-ai/qwen4#53`):
//! - Default `ple_mode` is `auto`: `load_policy.choose` decides it together with the prefill chunk.
//! - `.cached` leaves the PLE table out of wired GPU memory (0 bytes in `weights_arena` / `ple_arena`),
//!   fronts `PleFileStore` reads with a fixed-at-load sharded CLOCK cache of decoded BF16 rows
//!   (default `ple_cache_mb = 256`, capped to table size, `0` = no in-process cache), and falls back
//!   to parallel `pread` + 0-ULP decode on cache miss (zero locks on the GPU path).
//! - Decodes all 4 table formats (`.bf16`, `.hint4l_g16`, `.hint4xl_g16_m8`, `.q4_g32`) bit-exact
//!   (0-ULP) against `groups/qwen4_model/kernels/ple_gather.qkh.hpp`, consuming the single-owner
//!   HINT4 LUTs emitted from `davidtai/turbonax` via `qwen4_model.fusion_generated`.
//! - Fails closed (`error.PleDiskReadFailed` / `error.PleRowOutOfBounds`) on any short read, EOF,
//!   bad file descriptor, or out-of-range row — failed reads never enter `PleRowCache`.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4_model = @import("qwen4_model");
const route = @import("../route.zig");
const config = @import("../config.zig");
const ple_hash = @import("ple_hash.zig");
const ckpt = @import("checkpoint_loader.zig");
const mw = @import("metal_weights.zig");
const pack_fs = @import("pack_fs.zig");
const monotonicNowNs = @import("clock.zig").monotonicNowNs;

const qs_hint4_lut_g16 = qwen4_model.fusion_generated.qs_hint4_lut_g16;
const qs_hint4_lut_g16_m8 = qwen4_model.fusion_generated.qs_hint4_lut_g16_m8;

pub const DEFAULT_PLE_CACHE_MB: u32 = 256;

/// The memory that a host allocation of `bytes` takes: the page allocator gives whole pages.
pub fn hostAllocBytes(bytes: u64) u64 {
    return std.mem.alignForward(u64, bytes, qs.types.APPLE_PAGE_SIZE);
}

pub const PleCacheStats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    allocated_bytes: u64 = 0,
    capacity: usize = 0,
    /// How long the steps waited for rows, since open.
    wait_ns: u64 = 0,
};

/// Where the PLE table of an opened model lives.
pub const PleMode = enum(u8) {
    cached,
    resident,

    pub fn name(self: PleMode) []const u8 {
        return @tagName(self);
    }
};

/// The `ple_mode` engine option. `load_policy.choose` turns `auto` into a `PleMode`.
pub const PleModeOption = enum(u8) {
    auto,
    resident,
    cached,

    pub fn parse(raw: []const u8) ?PleModeOption {
        return std.meta.stringToEnum(PleModeOption, raw);
    }

    pub fn name(self: PleModeOption) []const u8 {
        return @tagName(self);
    }
};

pub const ResolveModeError = error{
    UnsupportedPleModeForRoute,
};

/// `rdna_gguf` reads its GGUF PLE tensor directly, so there `auto` means `resident`, and `cached` is refused.
/// Metal (`hint8`/`oq4e`), RDNA (`rdna_hint`), and CUDA (`cuda`) share the unified `ple_mode` (`auto` | `resident` | `cached`)
/// and `ple_cache_mb` policy lever.
pub fn pleModeForRoute(requested: PleModeOption, active_route: route.ActiveRoute) ResolveModeError!PleModeOption {
    if (active_route != .rdna_gguf) return requested;
    return if (requested == .cached) error.UnsupportedPleModeForRoute else .resident;
}

/// Best-effort physical host RAM size in bytes (used by `autoPleMode` for host-resident PLE tables
/// on discrete GPUs). Returns 0 when unavailable (which `autoPleMode` treats as "no known limit").
pub fn hostRamBytes() u64 {
    const builtin = @import("builtin");
    if (builtin.os.tag == .linux) {
        const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY });
        if (fd < 0) return 0;
        defer _ = std.c.close(fd);
        var buf: [2048]u8 = undefined;
        const n_raw = std.c.read(fd, &buf, buf.len);
        if (n_raw <= 0) return 0;
        const n: usize = @intCast(n_raw);
        var it = std.mem.splitScalar(u8, buf[0..n], '\n');
        while (it.next()) |line| {
            if (std.mem.startsWith(u8, line, "MemTotal:")) {
                const rest = std.mem.trim(u8, line["MemTotal:".len..], " \t");
                var toks = std.mem.tokenizeAny(u8, rest, " \t");
                const kb_str = toks.next() orelse return 0;
                const kb = std.fmt.parseInt(u64, kb_str, 10) catch return 0;
                return kb *| 1024;
            }
        }
        return 0;
    }
    return 0;
}

/// The memory that `auto` may fill: the server's budget, or else the limit of the device.
pub const MemoryLimit = struct {
    /// 0 if no limit is known.
    bytes: u64,
    source: enum { memory_budget, device },

    pub fn of(memory_budget_bytes: u64, device_limit_bytes: u64) MemoryLimit {
        if (memory_budget_bytes > 0) return .{ .bytes = memory_budget_bytes, .source = .memory_budget };
        return .{ .bytes = device_limit_bytes, .source = .device };
    }
};

/// The `auto` rule: `resident` if the whole load plan with the table fits the limit.
pub fn autoPleMode(resident_plan_bytes: u64, limit: MemoryLimit) PleMode {
    return if (qs.quickplan.fits(resident_plan_bytes, qs.quickplan.budgetFromOpen(limit.bytes))) .resident else .cached;
}

/// How `planOpen` came to the PLE mode, for the log at open.
pub const PleChoice = struct {
    mode: PleMode,
    table_bytes: u64,
    /// Bytes of the chosen load plan.
    plan_bytes: u64,
    /// Null if the option or the route set the mode.
    auto: ?struct { resident_plan_bytes: u64, limit: MemoryLimit } = null,

    pub fn format(self: PleChoice, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("ple_mode={s} table={d:.2} GiB plan={d:.2} GiB", .{ self.mode.name(), gib(self.table_bytes), gib(self.plan_bytes) });
        const auto = self.auto orelse return w.writeAll(" (not auto)");
        if (auto.limit.bytes == 0) return w.writeAll(" (auto: no memory limit is known)");
        try w.print(" (auto: the plan with the table in memory needs {d:.2} GiB, {s} the {s} of {d:.2} GiB)", .{
            gib(auto.resident_plan_bytes),
            if (self.mode == .resident) "within" else "more than",
            switch (auto.limit.source) {
                .memory_budget => "memory budget",
                .device => "device memory limit",
            },
            gib(auto.limit.bytes),
        });
    }

    fn gib(bytes: u64) f64 {
        return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
    }
};
pub const PleReadError = error{
    PleDiskReadFailed,
    PleRowOutOfBounds,
    PleRowWidthMismatch,
};

pub const PleDiskOpenError = mw.LoadTensorError || error{
    MissingPleTable,
    OutOfMemory,
    PleWorkerSpawnFailed,
    PleCachePlanMismatch,
    PleRowWidthMismatch,
};

/// Single-owner decoded BF16 row width (elements per row) for every supported PLE table format.
/// Shared by `decodePleRowBf16`, `PleRowCache.planForTable`, `PleDiskTable.createWithPlan`, and `planOpen`.
pub fn rowWidthForFormat(format: mw.WrappedPleFormat, row_bytes: u64) error{PleRowWidthMismatch}!usize {
    return switch (format) {
        .bf16 => blk: {
            if (row_bytes == 0 or (row_bytes & 1) != 0) return error.PleRowWidthMismatch;
            break :blk @intCast(row_bytes / 2);
        },
        .hint4l_g16 => if (row_bytes == 72) 128 else error.PleRowWidthMismatch,
        .hint4xl_g16_m8, .hint4v2_s16d16 => if (row_bytes == 76) 128 else error.PleRowWidthMismatch,
        .q4_g32 => if (row_bytes == 80) 128 else error.PleRowWidthMismatch,
    };
}

/// Number of PLE n-gram heads derived from model config.
pub fn expectedPleHeadCount(cfg: config.Config) u32 {
    return @max(cfg.ple.heads_per_ngram * @max(cfg.ple.ngram_size -| 1, 1), 1);
}

/// Single-owner PLE row-width check shared by Metal and RDNA at open: the row width must fit
/// `hidden_size` across `n_heads` (`hidden_size / n_heads == rowWidthForFormat`).
pub fn validatePleRowWidth(
    format: mw.WrappedPleFormat,
    row_bytes: u64,
    hidden_size: u32,
    n_heads: u32,
    refusal_out: ?*mw.Refusal,
) error{PleRowWidthMismatch}!usize {
    const table_head_dim = rowWidthForFormat(format, row_bytes) catch {
        mw.Refusal.setOpt(refusal_out, "PLE table format '{s}' has unsupported row_bytes={d}", .{ @tagName(format), row_bytes });
        return error.PleRowWidthMismatch;
    };
    if (n_heads == 0 or (hidden_size % n_heads) != 0 or (hidden_size / n_heads) != table_head_dim) {
        mw.Refusal.setOpt(
            refusal_out,
            "PLE gather width ({d}/{d}) does not match PLE table row width ({d})",
            .{ hidden_size, n_heads, table_head_dim },
        );
        return error.PleRowWidthMismatch;
    }
    return table_head_dim;
}

/// Exact IEEE-754 round-to-nearest-even (`rint`) for finite f32 values.
inline fn rintF32(x: f32) f32 {
    if (@abs(x) >= 8388608.0) return x;
    const fl = @floor(x);
    const frac = x - fl;
    if (frac > 0.5) return fl + 1.0;
    if (frac < 0.5) return fl;
    return if (@mod(fl, 2.0) == 0.0) fl else fl + 1.0;
}

inline fn halfBitsToF32(code: u8) f32 {
    const c: u16 = code & 0xF;
    const h_bits: u16 = ((c & 7) * 384 + 192) | ((c & 8) << 12);
    const h: f16 = @bitCast(h_bits);
    return @floatCast(h);
}

/// Exact 0-ULP HINT4v2 `s16d16` (`halfbits-s384-o192-ns16-nd16-b13-d18-abs`) int8 level decoder.
/// Uses the literal f64-rounded-once hex-float constants from `HalfBitsShiftLut.table()`
/// (no runtime/compile-time constant arithmetic; bit-identical to `ple_gather.qkh.hpp`).
pub fn decodeHint4v2S16D16Level(sel: u8, code: u8) i8 {
    const kScale: f32 = 0x1.0f06b0p+14;
    const kShift: f32 = 0x1.4a1c1ep+0;
    const s: f32 = @as(f32, @floatFromInt((sel & 0xF) + 13)) * kScale;
    const d: f32 = @mulAdd(f32, @floatFromInt(sel >> 4), 2.0 * kShift, -15.0 * kShift);
    const lv: f32 = rintF32(@mulAdd(f32, halfBitsToF32(code), s, d));
    return @intFromFloat(lv);
}

/// The PLE shard files, held open for on-demand row reads. They are opened through the checkpoint
/// index (`pack_fs`), with readahead off, so a row lookup brings only its own pages into the OS file
/// cache. The store outlives the index, so it owns the names that a shard keeps for messages.
///
/// The files must not change while the store is open. After a rewrite in place, one request can mix
/// rows of the old and the new table. A file replaced by rename is not seen until the next open.
pub const PleFileStore = struct {
    allocator: std.mem.Allocator,
    shards: []pack_fs.Shard,

    pub fn open(allocator: std.mem.Allocator, idx: *const ckpt.CheckpointIndex, shard_indices: []const u32) ckpt.OpenShardError!PleFileStore {
        const shards = try allocator.alloc(pack_fs.Shard, shard_indices.len);
        var opened: usize = 0;
        errdefer {
            for (shards[0..opened]) |*s| closeShard(allocator, s);
            allocator.free(shards);
        }
        for (shard_indices) |shard_index| {
            var shard = try idx.openShard(shard_index);
            errdefer shard.close();
            const dir_path = try allocator.dupe(u8, shard.dir_path);
            errdefer allocator.free(dir_path);
            shard.name = try allocator.dupe(u8, shard.name);
            shard.dir_path = dir_path;
            shard.disableReadahead();
            shards[opened] = shard;
            opened += 1;
        }
        return .{ .allocator = allocator, .shards = shards };
    }

    fn closeShard(allocator: std.mem.Allocator, shard: *pack_fs.Shard) void {
        shard.close();
        allocator.free(shard.dir_path);
        allocator.free(shard.name);
    }

    pub fn close(self: *PleFileStore) void {
        for (self.shards) |*s| closeShard(self.allocator, s);
        self.allocator.free(self.shards);
        self.shards = &.{};
    }

    /// Fills `dst` from `offset` of shard `file_idx`. A short or failed read is an error.
    pub fn preadExact(self: *const PleFileStore, file_idx: u32, offset: u64, dst: []u8) PleReadError!void {
        if (file_idx >= self.shards.len) return error.PleDiskReadFailed;
        self.shards[file_idx].readAt(offset, dst) catch return error.PleDiskReadFailed;
    }
};

/// Decodes one PLE row directly into `out_bf16[0..head_dim]` bit-for-bit identical (0-ULP)
/// to `groups/qwen4_model/kernels/ple_gather.qkh.hpp`.
pub fn decodePleRowBf16(
    format: mw.WrappedPleFormat,
    raw_w: []const u8,
    raw_s: []const u8,
    raw_b: []const u8,
    q4_g_cols: u8,
    out_bf16: []u16,
) PleReadError!void {
    const dim = out_bf16.len;
    switch (format) {
        .bf16 => {
            const expected_dim = try rowWidthForFormat(.bf16, raw_w.len);
            if (dim != expected_dim) return error.PleRowWidthMismatch;
            for (0..dim) |i| {
                out_bf16[i] = std.mem.readInt(u16, raw_w[i * 2 ..][0..2], .little);
            }
        },
        .hint4l_g16 => {
            const expected_dim = try rowWidthForFormat(.hint4l_g16, raw_w.len);
            if (dim != expected_dim) return error.PleRowWidthMismatch;
            const sel_word = std.mem.readInt(u32, raw_w[64..68], .little);
            const sc: f32 = @bitCast(std.mem.readInt(u32, raw_w[68..72], .little));
            for (0..dim) |i| {
                const g: u5 = @intCast(i >> 4);
                const cb: u8 = raw_w[i >> 1];
                const code: usize = if ((i & 1) == 0) (cb & 0xF) else (cb >> 4);
                const lr: usize = @intCast((sel_word >> (@as(u5, g) * 4)) & 0xF);
                const lv_i8: i8 = qs_hint4_lut_g16[(lr << 4) + code];
                out_bf16[i] = ple_hash.bf16Rne(sc * @as(f32, @floatFromInt(lv_i8)));
            }
        },
        .hint4xl_g16_m8 => {
            const expected_dim = try rowWidthForFormat(.hint4xl_g16_m8, raw_w.len);
            if (dim != expected_dim) return error.PleRowWidthMismatch;
            const sc: f32 = @bitCast(std.mem.readInt(u32, raw_w[72..76], .little));
            for (0..dim) |i| {
                const g: usize = i >> 4;
                const cb: u8 = raw_w[i >> 1];
                const code: usize = if ((i & 1) == 0) (cb & 0xF) else (cb >> 4);
                const lr: usize = raw_w[64 + g];
                const lv_i8: i8 = qs_hint4_lut_g16_m8[(lr << 4) + code];
                out_bf16[i] = ple_hash.bf16Rne(sc * @as(f32, @floatFromInt(lv_i8)));
            }
        },
        .hint4v2_s16d16 => {
            const expected_dim = try rowWidthForFormat(.hint4v2_s16d16, raw_w.len);
            if (dim != expected_dim) return error.PleRowWidthMismatch;
            const sc: f32 = @bitCast(std.mem.readInt(u32, raw_w[72..76], .little));
            for (0..dim) |i| {
                const g: usize = i >> 4;
                const cb: u8 = raw_w[i >> 1];
                const code: u8 = if ((i & 1) == 0) (cb & 0xF) else (cb >> 4);
                const sel: u8 = raw_w[64 + g];
                const lv_i8: i8 = decodeHint4v2S16D16Level(sel, code);
                out_bf16[i] = ple_hash.bf16Rne(sc * @as(f32, @floatFromInt(lv_i8)));
            }
        },
        .q4_g32 => {
            const expected_dim = try rowWidthForFormat(.q4_g32, 80);
            if (raw_w.len < 64) return error.PleDiskReadFailed;
            if (dim != expected_dim) return error.PleRowWidthMismatch;
            const sb_need: usize = @as(usize, q4_g_cols) * 2;
            if ((q4_g_cols != 4 and q4_g_cols != 2) or raw_s.len < sb_need or raw_b.len < sb_need) {
                return error.PleDiskReadFailed;
            }
            var sc_f32: [4]f32 = undefined;
            var bi_f32: [4]f32 = undefined;
            if (q4_g_cols == 4) {
                for (0..4) |g| {
                    const s_bf = std.mem.readInt(u16, raw_s[g * 2 ..][0..2], .little);
                    const b_bf = std.mem.readInt(u16, raw_b[g * 2 ..][0..2], .little);
                    sc_f32[g] = @bitCast(@as(u32, s_bf) << 16);
                    bi_f32[g] = @bitCast(@as(u32, b_bf) << 16);
                }
            } else {
                for (0..2) |g2| {
                    const s_bf = std.mem.readInt(u16, raw_s[g2 * 2 ..][0..2], .little);
                    const b_bf = std.mem.readInt(u16, raw_b[g2 * 2 ..][0..2], .little);
                    const sf: f32 = @bitCast(@as(u32, s_bf) << 16);
                    const bf: f32 = @bitCast(@as(u32, b_bf) << 16);
                    sc_f32[g2 * 2 + 0] = sf;
                    sc_f32[g2 * 2 + 1] = sf;
                    bi_f32[g2 * 2 + 0] = bf;
                    bi_f32[g2 * 2 + 1] = bf;
                }
            }
            for (0..dim) |i| {
                const g: usize = i >> 5;
                const cb: u8 = raw_w[i >> 1];
                const code: u32 = if ((i & 1) == 0) (cb & 0xF) else (cb >> 4);
                out_bf16[i] = ple_hash.bf16Rne(@as(f32, @floatFromInt(code)) * sc_f32[g] + bi_f32[g]);
            }
        },
    }
}

/// Bounded, fixed-at-load, sharded CLOCK cache of decoded BF16 PLE rows.
///
/// Guarantees:
/// - One block holds everything (shard metadata, keys, open-addressing hash table, CLOCK ref bits
///   and decoded BF16 rows). Its size in whole pages is `<= budget_bytes`.
/// - Zero heap allocations after `init` (`put` and `get` never allocate).
/// - Sharded per-partition mutexes are held only for O(1) lookup/copy (~15 ns), never across
///   file I/O or decode; zero locks on the GPU path.
/// - Open-addressing hash index uses Knuth Algorithm R backward-shift deletion on eviction so
///   probe lengths stay O(1) with zero tombstones across unlimited evictions.
pub const PleRowCache = struct {
    pub const MAX_SHARDS: usize = 32;
    const EMPTY_SLOT: u32 = std.math.maxInt(u32);

    pub const Plan = struct {
        head_dim: usize = 0,
        num_shards: usize = 0,
        cap_per_shard: usize = 0,
        ht_len_per_shard: usize = 0,
        total_capacity: usize = 0,
        allocated_bytes: u64 = 0,
    };

    const Shard = struct {
        mu: std.Io.Mutex = .init,
        data: []u16,
        keys: []u64,
        ref_bits: []u8,
        ht: []u32,
        count: usize = 0,
        hand: usize = 0,
        cap: usize = 0,
        head_dim: usize = 0,
    };

    block: []align(@alignOf(Shard)) u8,
    shards: []Shard,
    head_dim: usize,
    total_capacity: usize,
    hits: std.atomic.Value(u64) = .init(0),
    misses: std.atomic.Value(u64) = .init(0),
    evictions: std.atomic.Value(u64) = .init(0),

    inline fn mix64(x_in: u64) u64 {
        var x = x_in +% 0x9e3779b97f4a7c15;
        x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
        x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
        return x ^ (x >> 31);
    }

    fn nextPow2AtLeast(n: usize) ?usize {
        if (n <= 2) return 2;
        return std.math.ceilPowerOfTwo(usize, n) catch null;
    }

    fn totalBytesFor(num_shards: usize, cap: usize, ht_len: usize, head_dim: usize) u64 {
        if (num_shards == 0 or cap == 0 or ht_len == 0 or head_dim == 0) return 0;
        const per_slot: u64 = @as(u64, head_dim) * @sizeOf(u16) + @sizeOf(u64) + @sizeOf(u8);
        const per_shard: u64 = @as(u64, @sizeOf(Shard)) + @as(u64, cap) * per_slot + @as(u64, ht_len) * @sizeOf(u32);
        return hostAllocBytes(@as(u64, num_shards) * per_shard);
    }

    /// Computes the effective byte ceiling from `requested_mb`, capped to `table_raw_bytes`.
    pub fn effectiveBudgetBytes(requested_mb: u32, table_raw_bytes: u64) u64 {
        if (requested_mb == 0 or table_raw_bytes == 0) return 0;
        const req_bytes: u64 = @as(u64, requested_mb) * 1024 * 1024;
        return @min(req_bytes, table_raw_bytes);
    }

    /// Single-owner sizing planner used by both `planOpen` and `PleRowCache.init`.
    /// Guarantees `plan.allocated_bytes <= budget_bytes` and `plan.total_capacity <= total_rows`.
    pub fn planForBytes(budget_bytes: u64, total_rows: u64, head_dim: usize) Plan {
        if (budget_bytes == 0 or total_rows == 0 or head_dim == 0) return .{};

        var chosen_shards: usize = 0;
        var s: usize = MAX_SHARDS;
        while (s >= 1) : (s >>= 1) {
            const min_cap: usize = if (s > 1) 2 else 1;
            const min_ht: usize = if (s > 1) 4 else 2;
            if (total_rows >= @as(u64, s) * @as(u64, min_cap) and
                totalBytesFor(s, min_cap, min_ht, head_dim) <= budget_bytes)
            {
                chosen_shards = s;
                break;
            }
            if (s == 1) break;
        }
        if (chosen_shards == 0) return .{};

        const per_slot_min: u64 = @as(u64, head_dim) * @sizeOf(u16) + @sizeOf(u64) + @sizeOf(u8);
        const max_u32_slots: u64 = std.math.maxInt(u32) - 1;
        const max_by_rows: u64 = @min(total_rows / @as(u64, chosen_shards), max_u32_slots);
        const max_by_mem: u64 = @min(budget_bytes / (@as(u64, chosen_shards) * per_slot_min), max_u32_slots);
        var lo: usize = 1;
        var hi: usize = @intCast(@min(max_by_rows, max_by_mem));
        var best_cap: usize = 0;
        var best_ht: usize = 0;
        var best_bytes: u64 = 0;

        while (lo <= hi) {
            const mid = lo + (hi - lo) / 2;
            const ht_need = std.math.mul(usize, mid, 2) catch {
                if (mid == 0) break;
                hi = mid - 1;
                continue;
            };
            const ht_len = nextPow2AtLeast(ht_need) orelse {
                if (mid == 0) break;
                hi = mid - 1;
                continue;
            };
            const bytes = totalBytesFor(chosen_shards, mid, ht_len, head_dim);
            if (bytes <= budget_bytes) {
                best_cap = mid;
                best_ht = ht_len;
                best_bytes = bytes;
                lo = mid + 1;
            } else {
                if (mid == 0) break;
                hi = mid - 1;
            }
        }
        if (best_cap == 0) return .{ .head_dim = head_dim };
        return .{
            .head_dim = head_dim,
            .num_shards = chosen_shards,
            .cap_per_shard = best_cap,
            .ht_len_per_shard = best_ht,
            .total_capacity = chosen_shards * best_cap,
            .allocated_bytes = best_bytes,
        };
    }

    pub fn planForMb(requested_mb: u32, table_raw_bytes: u64, total_rows: u64, head_dim: usize) Plan {
        return planForBytes(effectiveBudgetBytes(requested_mb, table_raw_bytes), total_rows, head_dim);
    }

    /// Single-owner cache planner for a checkpoint PLE table: derives row width from
    /// `rowWidthForFormat(format, row_bytes)`, caps `requested_mb` to `raw_bytes`, and returns
    /// the exact `Plan` carried by `OpenPlan` and consumed by `PleDiskTable.createWithPlan`.
    pub fn planForTable(
        format: mw.WrappedPleFormat,
        row_bytes: u64,
        total_rows: u64,
        raw_bytes: u64,
        requested_mb: u32,
    ) error{PleRowWidthMismatch}!Plan {
        const width = try rowWidthForFormat(format, row_bytes);
        var p = planForBytes(effectiveBudgetBytes(requested_mb, raw_bytes), total_rows, width);
        p.head_dim = width;
        return p;
    }

    pub fn init(allocator: std.mem.Allocator, plan: Plan, head_dim: usize) error{OutOfMemory}!?PleRowCache {
        if (plan.total_capacity == 0 or plan.num_shards == 0 or plan.cap_per_shard == 0) return null;
        std.debug.assert(std.math.isPowerOfTwo(plan.num_shards));
        std.debug.assert(std.math.isPowerOfTwo(plan.ht_len_per_shard));
        std.debug.assert(plan.ht_len_per_shard >= plan.cap_per_shard * 2);

        const block = try allocator.alignedAlloc(u8, .of(Shard), @intCast(plan.allocated_bytes));
        errdefer allocator.free(block);

        // Largest alignment first, so the parts need no padding between them.
        var parts: std.heap.FixedBufferAllocator = .init(block);
        const cap = plan.cap_per_shard;
        const row_elems = cap * head_dim;
        const shards = try parts.allocator().alloc(Shard, plan.num_shards);
        const keys = try parts.allocator().alloc(u64, plan.num_shards * cap);
        const ht = try parts.allocator().alloc(u32, plan.num_shards * plan.ht_len_per_shard);
        const data = try parts.allocator().alloc(u16, plan.num_shards * row_elems);
        const ref_bits = try parts.allocator().alloc(u8, plan.num_shards * cap);
        @memset(ref_bits, 0);
        @memset(ht, EMPTY_SLOT);
        for (shards, 0..) |*sh, i| {
            sh.* = .{
                .data = data[i * row_elems ..][0..row_elems],
                .keys = keys[i * cap ..][0..cap],
                .ref_bits = ref_bits[i * cap ..][0..cap],
                .ht = ht[i * plan.ht_len_per_shard ..][0..plan.ht_len_per_shard],
                .cap = cap,
                .head_dim = head_dim,
            };
        }

        return .{
            .block = block,
            .shards = shards,
            .head_dim = head_dim,
            .total_capacity = plan.total_capacity,
        };
    }

    pub fn deinit(self: *PleRowCache, allocator: std.mem.Allocator) void {
        allocator.free(self.block);
        self.block = &.{};
        self.shards = &.{};
        self.total_capacity = 0;
    }

    inline fn htFind(sh: *const Shard, h: u64, row_id: u64) ?u32 {
        const mask = sh.ht.len - 1;
        var pos: usize = @intCast((h >> 8) & mask);
        while (true) {
            const slot = sh.ht[pos];
            if (slot == EMPTY_SLOT) return null;
            if (sh.keys[slot] == row_id) return slot;
            pos = (pos + 1) & mask;
        }
    }

    inline fn htInsert(sh: *Shard, h: u64, slot: u32) void {
        const mask = sh.ht.len - 1;
        var pos: usize = @intCast((h >> 8) & mask);
        while (sh.ht[pos] != EMPTY_SLOT) {
            pos = (pos + 1) & mask;
        }
        sh.ht[pos] = slot;
    }

    /// Knuth Algorithm R backward-shift deletion: zero tombstones, O(1) probes forever.
    fn htDelete(sh: *Shard, row_id: u64) void {
        const mask = sh.ht.len - 1;
        var pos: usize = @intCast((mix64(row_id) >> 8) & mask);
        while (true) {
            const slot = sh.ht[pos];
            std.debug.assert(slot != EMPTY_SLOT);
            if (sh.keys[slot] == row_id) break;
            pos = (pos + 1) & mask;
        }
        var hole = pos;
        var cur = (hole + 1) & mask;
        while (sh.ht[cur] != EMPTY_SLOT) {
            const cur_slot = sh.ht[cur];
            const cur_home: usize = @intCast((mix64(sh.keys[cur_slot]) >> 8) & mask);
            const dist_hole = (hole -% cur_home) & mask;
            const dist_cur = (cur -% cur_home) & mask;
            if (dist_hole < dist_cur) {
                sh.ht[hole] = cur_slot;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        sh.ht[hole] = EMPTY_SLOT;
    }

    pub fn get(self: *PleRowCache, row_id: u64, out_bf16: []u16) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        const h = mix64(row_id);
        const sh = &self.shards[@intCast(h & (self.shards.len - 1))];
        sh.mu.lockUncancelable(io);
        if (htFind(sh, h, row_id)) |slot| {
            sh.ref_bits[slot] = 1;
            const off = @as(usize, slot) * sh.head_dim;
            @memcpy(out_bf16, sh.data[off .. off + sh.head_dim]);
            sh.mu.unlock(io);
            _ = self.hits.fetchAdd(1, .monotonic);
            return true;
        }
        sh.mu.unlock(io);
        _ = self.misses.fetchAdd(1, .monotonic);
        return false;
    }

    pub fn put(self: *PleRowCache, row_id: u64, row_bf16: []const u16) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const h = mix64(row_id);
        const sh = &self.shards[@intCast(h & (self.shards.len - 1))];
        sh.mu.lockUncancelable(io);
        defer sh.mu.unlock(io);

        // Deduplicate races (same row twice in one batch or two threads on the same cold row).
        if (htFind(sh, h, row_id)) |existing| {
            sh.ref_bits[existing] = 1;
            return;
        }

        if (sh.count < sh.cap) {
            const slot: u32 = @intCast(sh.count);
            sh.count += 1;
            sh.keys[slot] = row_id;
            sh.ref_bits[slot] = 1;
            const off = @as(usize, slot) * sh.head_dim;
            @memcpy(sh.data[off .. off + sh.head_dim], row_bf16);
            htInsert(sh, h, slot);
            return;
        }

        // CLOCK eviction sweep.
        while (true) {
            const slot = sh.hand;
            sh.hand += 1;
            if (sh.hand == sh.cap) sh.hand = 0;
            if (sh.ref_bits[slot] != 0) {
                sh.ref_bits[slot] = 0;
                continue;
            }
            htDelete(sh, sh.keys[slot]);
            sh.keys[slot] = row_id;
            sh.ref_bits[slot] = 1;
            const off = slot * sh.head_dim;
            @memcpy(sh.data[off .. off + sh.head_dim], row_bf16);
            htInsert(sh, h, @intCast(slot));
            _ = self.evictions.fetchAdd(1, .monotonic);
            return;
        }
    }

    pub fn stats(self: *const PleRowCache) PleCacheStats {
        return .{
            .hits = self.hits.load(.monotonic),
            .misses = self.misses.load(.monotonic),
            .evictions = self.evictions.load(.monotonic),
            .allocated_bytes = self.block.len,
            .capacity = self.total_capacity,
        };
    }
};

/// Parallel PLE table reader (`PleMode.cached`) with an optional bounded fixed-at-load
/// `PleRowCache` in front of `PleFileStore`.
/// Zero wired GPU bytes; owns a persistent worker thread pool for parallel `pread` + 0-ULP decode,
/// supports asynchronous lookahead overlap across prefill chunks, and safely serves concurrent
/// callers on the same table instance.
///
/// NOTE: Must live at a stable heap address (allocate with `allocator.create(PleDiskTable)`)
/// because worker threads retain a pointer to `self`.
pub const PleDiskTable = struct {
    pub const MAX_WORKERS: usize = 16;
    /// Minimum total `(token * head)` rows before dispatching across worker threads.
    /// Single-token decode (`16` rows) stays parallel-capable when `>= 16` so cold NVMe reads
    /// overlap across queue depth; warm page-cache overhead is benchmarked directly on hardware.
    pub const PARALLEL_MIN_ROWS: usize = 16;

    const ShardEntry = struct {
        row_start: u64,
        row_end: u64,
        w_file_idx: u32,
        w_file_offset: u64,
        s_file_idx: u32 = 0,
        s_file_offset: u64 = 0,
        b_file_idx: u32 = 0,
        b_file_offset: u64 = 0,
        q4_g_cols: u8 = 0,
    };

    const JobKind = enum(u8) {
        none,
        windows,
        linear,
    };

    const ActiveJob = struct {
        kind: JobKind = .none,
        nh: ple_hash.NgramHash = undefined,
        /// For `.windows`: `[m * nh.ngram_size] u32` token windows.
        windows: []const u32 = &.{},
        /// For `.linear`: `prev_ctx[0 .. nh.ngram_size - 1]` + `tokens[0 .. m]`.
        prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32 = @splat(0),
        tokens: []const u32 = &.{},
        m: usize = 0,
        head_dim: usize = 0,
        out_bf16: []u16 = &.{},
    };

    allocator: std.mem.Allocator,
    store: PleFileStore,
    cache: ?PleRowCache = null,
    format: mw.WrappedPleFormat,
    row_bytes: u64,
    total_rows: u64,
    head_dim: usize,
    shards: []ShardEntry,

    // Persistent worker pool state (protected by `mu` + `work_cond`/`done_cond`).
    mu: std.Io.Mutex = .init,
    work_cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    workers: [MAX_WORKERS]?std.Thread = @splat(null),
    num_workers: usize = 0,
    shutdown: bool = false,
    job_gen: u64 = 0,
    active_workers: usize = 0,
    pool_busy: bool = false,
    async_pending: bool = false,
    job: ActiveJob = .{},
    next_item: std.atomic.Value(usize) = .init(0),
    err_code: std.atomic.Value(u8) = .init(0),

    timing: struct {
        wait_ns: std.atomic.Value(u64) = .init(0),
        copy_ns: std.atomic.Value(u64) = .init(0),
        busy_ns: std.atomic.Value(u64) = .init(0),
        read_ns: std.atomic.Value(u64) = .init(0),
        rows: std.atomic.Value(u64) = .init(0),
        reads: std.atomic.Value(u64) = .init(0),
    } = .{},
    total_wait_ns: std.atomic.Value(u64) = .init(0),

    /// Where the time of the row gather goes, for `qwen4[step_timing]`.
    pub const Timing = struct {
        /// The step waited for rows.
        wait_ns: u64 = 0,
        /// The step copied rows that were read ahead.
        copy_ns: u64 = 0,
        /// Sum over all threads: hash, cache, read and decode.
        busy_ns: u64 = 0,
        /// The part of `busy_ns` inside file reads.
        read_ns: u64 = 0,
        rows: u64 = 0,
        /// Rows that were not in the row cache.
        reads: u64 = 0,
    };

    /// One thread's share of a job. It is added to `timing` once, at the end of the job.
    const Tally = struct {
        read_ns: u64 = 0,
        rows: u64 = 0,
        reads: u64 = 0,
    };

    /// Returns the times since the last call and starts again at zero.
    pub fn takeTiming(self: *PleDiskTable) Timing {
        return .{
            .wait_ns = self.timing.wait_ns.swap(0, .monotonic),
            .copy_ns = self.timing.copy_ns.swap(0, .monotonic),
            .busy_ns = self.timing.busy_ns.swap(0, .monotonic),
            .read_ns = self.timing.read_ns.swap(0, .monotonic),
            .rows = self.timing.rows.swap(0, .monotonic),
            .reads = self.timing.reads.swap(0, .monotonic),
        };
    }

    fn addTally(self: *PleDiskTable, start_ns: u64, tally: Tally) void {
        _ = self.timing.busy_ns.fetchAdd(monotonicNowNs() -| start_ns, .monotonic);
        _ = self.timing.read_ns.fetchAdd(tally.read_ns, .monotonic);
        _ = self.timing.rows.fetchAdd(tally.rows, .monotonic);
        _ = self.timing.reads.fetchAdd(tally.reads, .monotonic);
    }

    fn addWait(self: *PleDiskTable, start_ns: u64) void {
        const ns = monotonicNowNs() -| start_ns;
        _ = self.timing.wait_ns.fetchAdd(ns, .monotonic);
        _ = self.total_wait_ns.fetchAdd(ns, .monotonic);
    }

    /// Copies rows that were read ahead into the step's buffer.
    pub fn copyReadAhead(self: *PleDiskTable, dst: []u16, src: []const u16) void {
        const start_ns = monotonicNowNs();
        @memcpy(dst, src);
        _ = self.timing.copy_ns.fetchAdd(monotonicNowNs() -| start_ns, .monotonic);
    }

    /// Heap-allocates and initializes a `PleDiskTable` at a stable address with no in-process
    /// row cache (`Plan{}`).
    pub fn create(
        allocator: std.mem.Allocator,
        idx: *const ckpt.CheckpointIndex,
        layer_base: []const u8,
        max_workers_opt: ?usize,
    ) PleDiskOpenError!*PleDiskTable {
        return createWithPlanForFormat(allocator, idx, layer_base, max_workers_opt, .{}, .unspecified);
    }

    pub fn createForFormat(
        allocator: std.mem.Allocator,
        idx: *const ckpt.CheckpointIndex,
        layer_base: []const u8,
        max_workers_opt: ?usize,
        declared: config.PleNgramQuantFormat,
    ) PleDiskOpenError!*PleDiskTable {
        return createWithPlanForFormat(allocator, idx, layer_base, max_workers_opt, .{}, declared);
    }

    /// Convenience constructor for tests specifying an exact byte ceiling (`0` disables cache).
    /// Computes the plan once via `rowWidthForFormat` + `PleRowCache.planForBytes` and delegates
    /// to `createWithPlan`.
    pub fn createWithCacheBytes(
        allocator: std.mem.Allocator,
        idx: *const ckpt.CheckpointIndex,
        layer_base: []const u8,
        max_workers_opt: ?usize,
        cache_budget_bytes: u64,
    ) PleDiskOpenError!*PleDiskTable {
        return createWithCacheBytesForFormat(allocator, idx, layer_base, max_workers_opt, cache_budget_bytes, .unspecified);
    }

    pub fn createWithCacheBytesForFormat(
        allocator: std.mem.Allocator,
        idx: *const ckpt.CheckpointIndex,
        layer_base: []const u8,
        max_workers_opt: ?usize,
        cache_budget_bytes: u64,
        declared: config.PleNgramQuantFormat,
    ) PleDiskOpenError!*PleDiskTable {
        var layout = (try mw.collectPleDiskLayoutForFormat(allocator, idx, layer_base, declared)) orelse return error.MissingPleTable;
        defer layout.deinit();
        const width = try rowWidthForFormat(layout.format, layout.row_bytes);
        const table_raw_bytes: u64 = layout.total_rows * layout.row_bytes;
        const capped_budget: u64 = @min(cache_budget_bytes, table_raw_bytes);
        var plan = PleRowCache.planForBytes(capped_budget, layout.total_rows, width);
        plan.head_dim = width;
        return createWithPlanForFormat(allocator, idx, layer_base, max_workers_opt, plan, declared);
    }

    /// Single-owner constructor consuming the `PleRowCache.Plan` computed by `planOpen`
    /// (`PleRowCache.planForTable`). Validates `plan` against the on-disk layout at runtime
    /// and fails closed with `error.PleCachePlanMismatch` on any discrepancy.
    pub fn createWithPlan(
        allocator: std.mem.Allocator,
        idx: *const ckpt.CheckpointIndex,
        layer_base: []const u8,
        max_workers_opt: ?usize,
        plan: PleRowCache.Plan,
    ) PleDiskOpenError!*PleDiskTable {
        return createWithPlanForFormat(allocator, idx, layer_base, max_workers_opt, plan, .unspecified);
    }

    pub fn createWithPlanForConfig(
        allocator: std.mem.Allocator,
        idx: *const ckpt.CheckpointIndex,
        layer_base: []const u8,
        max_workers_opt: ?usize,
        plan: PleRowCache.Plan,
        cfg: config.Config,
    ) PleDiskOpenError!*PleDiskTable {
        const layout = (try mw.collectPleDiskLayoutForConfig(allocator, idx, layer_base, cfg)) orelse return error.MissingPleTable;
        return createFromLayoutWithPlan(allocator, idx, max_workers_opt, plan, layout);
    }

    pub fn createWithPlanForFormat(
        allocator: std.mem.Allocator,
        idx: *const ckpt.CheckpointIndex,
        layer_base: []const u8,
        max_workers_opt: ?usize,
        plan: PleRowCache.Plan,
        declared: config.PleNgramQuantFormat,
    ) PleDiskOpenError!*PleDiskTable {
        const layout = (try mw.collectPleDiskLayoutForFormat(allocator, idx, layer_base, declared)) orelse return error.MissingPleTable;
        return createFromLayoutWithPlan(allocator, idx, max_workers_opt, plan, layout);
    }

    fn createFromLayoutWithPlan(
        allocator: std.mem.Allocator,
        idx: *const ckpt.CheckpointIndex,
        max_workers_opt: ?usize,
        plan: PleRowCache.Plan,
        layout_in: mw.PleDiskLayout,
    ) PleDiskOpenError!*PleDiskTable {
        var layout = layout_in;
        defer layout.deinit();

        const layout_head_dim = try rowWidthForFormat(layout.format, layout.row_bytes);
        const layout_raw_bytes: u64 = layout.total_rows * layout.row_bytes;
        if (plan.head_dim != 0 and plan.head_dim != layout_head_dim) return error.PleCachePlanMismatch;
        if (plan.total_capacity > 0) {
            if (plan.head_dim != layout_head_dim) return error.PleCachePlanMismatch;
            if (plan.num_shards == 0 or !std.math.isPowerOfTwo(plan.num_shards) or plan.cap_per_shard == 0) {
                return error.PleCachePlanMismatch;
            }
            const prod = std.math.mul(usize, plan.num_shards, plan.cap_per_shard) catch return error.PleCachePlanMismatch;
            if (prod != plan.total_capacity or plan.total_capacity > layout.total_rows) {
                return error.PleCachePlanMismatch;
            }
            if (plan.ht_len_per_shard < plan.cap_per_shard * 2 or !std.math.isPowerOfTwo(plan.ht_len_per_shard)) {
                return error.PleCachePlanMismatch;
            }
            const expected_bytes = PleRowCache.totalBytesFor(plan.num_shards, plan.cap_per_shard, plan.ht_len_per_shard, layout_head_dim);
            if (plan.allocated_bytes != expected_bytes or plan.allocated_bytes > layout_raw_bytes) {
                return error.PleCachePlanMismatch;
            }
        } else if (plan.allocated_bytes != 0 or plan.num_shards != 0 or plan.cap_per_shard != 0) {
            return error.PleCachePlanMismatch;
        }

        // Deduplicate ONLY the shard files referenced by PLE tensors so we don't open unrelated shards.
        var shard_list: std.ArrayList(u32) = .empty;
        defer shard_list.deinit(allocator);

        const internShard = struct {
            fn call(alloc: std.mem.Allocator, list: *std.ArrayList(u32), shard_idx: u32) !u32 {
                if (std.mem.indexOfScalar(u32, list.items, shard_idx)) |fid| return @intCast(fid);
                try list.append(alloc, shard_idx);
                return @intCast(list.items.len - 1);
            }
        }.call;

        const entries = try allocator.alloc(ShardEntry, layout.shards.len);
        errdefer allocator.free(entries);

        for (layout.shards, 0..) |sh, si| {
            const w_fid = try internShard(allocator, &shard_list, @intCast(sh.w_shard_index));
            var s_fid: u32 = 0;
            var b_fid: u32 = 0;
            if (layout.format == .q4_g32) {
                s_fid = try internShard(allocator, &shard_list, @intCast(sh.s_shard_index));
                b_fid = try internShard(allocator, &shard_list, @intCast(sh.b_shard_index));
            }
            entries[si] = .{
                .row_start = sh.row_start,
                .row_end = sh.row_end,
                .w_file_idx = w_fid,
                .w_file_offset = sh.w_file_offset,
                .s_file_idx = s_fid,
                .s_file_offset = sh.s_file_offset,
                .b_file_idx = b_fid,
                .b_file_offset = sh.b_file_offset,
                .q4_g_cols = sh.q4_g_cols,
            };
        }

        var store = try PleFileStore.open(allocator, idx, shard_list.items);
        errdefer store.close();

        var row_cache = try PleRowCache.init(allocator, plan, layout_head_dim);
        errdefer if (row_cache) |*rc| rc.deinit(allocator);

        const self = try allocator.create(PleDiskTable);
        errdefer allocator.destroy(self);

        const cpu_cnt = std.Thread.getCpuCount() catch 4;
        const desired_workers: usize = @min(max_workers_opt orelse MAX_WORKERS, @min(MAX_WORKERS, @max(cpu_cnt, 1)));

        self.* = .{
            .allocator = allocator,
            .store = store,
            .cache = row_cache,
            .format = layout.format,
            .row_bytes = layout.row_bytes,
            .total_rows = layout.total_rows,
            .head_dim = layout_head_dim,
            .shards = entries,
            .num_workers = 0,
        };

        errdefer self.stopWorkers();
        for (0..desired_workers) |wi| {
            self.workers[wi] = std.Thread.spawn(.{}, workerMain, .{self}) catch return error.PleWorkerSpawnFailed;
            self.num_workers += 1;
        }
        return self;
    }

    pub fn cacheStats(self: *const PleDiskTable) PleCacheStats {
        var s: PleCacheStats = if (self.cache) |*c| c.stats() else .{};
        s.wait_ns = self.total_wait_ns.load(.monotonic);
        return s;
    }

    pub fn cacheBytes(self: *const PleDiskTable) u64 {
        if (self.cache) |*c| return c.block.len;
        return 0;
    }

    fn stopWorkers(self: *PleDiskTable) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        while (self.pool_busy or self.active_workers > 0) {
            self.done_cond.waitUncancelable(io, &self.mu);
        }
        self.shutdown = true;
        self.work_cond.broadcast(io);
        self.mu.unlock(io);

        for (0..self.num_workers) |wi| {
            if (self.workers[wi]) |t| {
                t.join();
                self.workers[wi] = null;
            }
        }
        self.num_workers = 0;
    }

    pub fn destroy(self: *PleDiskTable) void {
        const alloc = self.allocator;
        self.stopWorkers();
        if (self.cache) |*rc| {
            rc.deinit(alloc);
            self.cache = null;
        }
        self.store.close();
        alloc.free(self.shards);
        self.shards = &.{};
        alloc.destroy(self);
    }

    fn findShard(self: *const PleDiskTable, row_id: u64) PleReadError!*const ShardEntry {
        if (row_id >= self.total_rows or self.shards.len == 0) return error.PleRowOutOfBounds;
        var lo: usize = 0;
        var hi: usize = self.shards.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const sh = &self.shards[mid];
            if (row_id < sh.row_start) {
                hi = mid;
            } else if (row_id >= sh.row_end) {
                lo = mid + 1;
            } else {
                return sh;
            }
        }
        return error.PleRowOutOfBounds;
    }

    fn readAndDecodeRowUncached(self: *const PleDiskTable, row_id: u64, out_bf16: []u16, tally: *Tally) PleReadError!void {
        const sh = try self.findShard(row_id);
        const local_row: u64 = row_id - sh.row_start;

        // Stack scratch handles up to 4096-byte raw rows (`head_dim <= 2048` BF16; Qwen4 uses 128 -> 256 B).
        var raw_w_buf: [4096]u8 = undefined;
        switch (self.format) {
            .bf16, .hint4l_g16, .hint4xl_g16_m8, .hint4v2_s16d16 => {
                const rb: usize = @intCast(self.row_bytes);
                if (rb > raw_w_buf.len) return error.PleDiskReadFailed;
                const off = sh.w_file_offset + local_row * self.row_bytes;
                const t0 = monotonicNowNs();
                try self.store.preadExact(sh.w_file_idx, off, raw_w_buf[0..rb]);
                tally.read_ns += monotonicNowNs() -| t0;
                try decodePleRowBf16(self.format, raw_w_buf[0..rb], &.{}, &.{}, 0, out_bf16);
            },
            .q4_g32 => {
                var raw_s_buf: [8]u8 = undefined;
                var raw_b_buf: [8]u8 = undefined;
                const sb_bytes: usize = @as(usize, sh.q4_g_cols) * 2;
                if (sb_bytes == 0 or sb_bytes > 8) return error.PleDiskReadFailed;
                const t0 = monotonicNowNs();
                try self.store.preadExact(sh.w_file_idx, sh.w_file_offset + local_row * 64, raw_w_buf[0..64]);
                try self.store.preadExact(sh.s_file_idx, sh.s_file_offset + local_row * sb_bytes, raw_s_buf[0..sb_bytes]);
                try self.store.preadExact(sh.b_file_idx, sh.b_file_offset + local_row * sb_bytes, raw_b_buf[0..sb_bytes]);
                tally.read_ns += monotonicNowNs() -| t0;
                try decodePleRowBf16(.q4_g32, raw_w_buf[0..64], raw_s_buf[0..sb_bytes], raw_b_buf[0..sb_bytes], sh.q4_g_cols, out_bf16);
            },
        }
    }

    fn readAndDecodeRow(self: *PleDiskTable, row_id_i64: i64, out_bf16: []u16, tally: *Tally) PleReadError!void {
        tally.rows += 1;
        if (out_bf16.len != self.head_dim) return error.PleRowWidthMismatch;
        if (row_id_i64 < 0) return error.PleRowOutOfBounds;
        const row_id: u64 = @intCast(row_id_i64);
        if (row_id >= self.total_rows) return error.PleRowOutOfBounds;

        if (self.cache) |*c| {
            if (c.get(row_id, out_bf16)) return;
        }
        // Failed reads exit via `try` before `put`, so broken I/O never enters the cache.
        tally.reads += 1;
        try self.readAndDecodeRowUncached(row_id, out_bf16, tally);
        if (self.cache) |*c| {
            c.put(row_id, out_bf16);
        }
    }

    fn recordErr(self: *PleDiskTable, err: PleReadError) void {
        const code: u8 = switch (err) {
            error.PleDiskReadFailed => 1,
            error.PleRowOutOfBounds => 2,
            error.PleRowWidthMismatch => 3,
        };
        _ = self.err_code.cmpxchgStrong(0, code, .acq_rel, .acquire);
    }

    fn loadErr(self: *const PleDiskTable) PleReadError!void {
        return errFromCode(self.err_code.load(.acquire));
    }

    fn takeErr(self: *PleDiskTable) PleReadError!void {
        return errFromCode(self.err_code.swap(0, .acq_rel));
    }

    fn errFromCode(code: u8) PleReadError!void {
        return switch (code) {
            0 => {},
            1 => error.PleDiskReadFailed,
            2 => error.PleRowOutOfBounds,
            3 => error.PleRowWidthMismatch,
            else => error.PleDiskReadFailed,
        };
    }

    fn executeOneItemForJob(self: *PleDiskTable, j: *const ActiveJob, item_idx: usize, tally: *Tally) PleReadError!void {
        const n_heads: usize = j.nh.n_heads;
        const nsz: usize = j.nh.ngram_size;
        const ti: usize = item_idx / n_heads;
        const h: usize = item_idx % n_heads;

        var win_buf: [ple_hash.MAX_NGRAM_SIZE]u32 = undefined;
        const win: []const u32 = switch (j.kind) {
            .windows => j.windows[ti * nsz ..][0..nsz],
            .linear => blk: {
                ple_hash.buildLinearWindow(j.prev_ctx[0 .. nsz - 1], j.tokens, ti, win_buf[0..nsz]);
                break :blk win_buf[0..nsz];
            },
            .none => return,
        };

        const row_id: i64 = j.nh.rowIdForHead(win, h);

        const out_off = item_idx * j.head_dim;
        return self.readAndDecodeRow(row_id, j.out_bf16[out_off .. out_off + j.head_dim], tally);
    }

    fn executeOneItem(self: *PleDiskTable, item_idx: usize, tally: *Tally) void {
        self.executeOneItemForJob(&self.job, item_idx, tally) catch |err| {
            self.recordErr(err);
        };
    }

    fn drainJobDirect(self: *PleDiskTable, j: *const ActiveJob, total_items: usize) PleReadError!void {
        const start_ns = monotonicNowNs();
        var tally: Tally = .{};
        defer self.addTally(start_ns, tally);
        for (0..total_items) |item_idx| {
            try self.executeOneItemForJob(j, item_idx, &tally);
        }
    }

    fn drainWorkItems(self: *PleDiskTable, total_items: usize) void {
        const start_ns = monotonicNowNs();
        var tally: Tally = .{};
        defer self.addTally(start_ns, tally);
        // Grab small batches (`4` rows when `total_items >= 64`, else `1`) to keep atomic contention
        // negligible on 18K-token prefill while staying perfectly balanced on 16-row decode.
        const step: usize = if (total_items >= 64) 4 else 1;
        while (true) {
            if (self.err_code.load(.acquire) != 0) return;
            const start = self.next_item.fetchAdd(step, .monotonic);
            if (start >= total_items) return;
            const end = @min(start + step, total_items);
            for (start..end) |item_idx| {
                if (self.err_code.load(.acquire) != 0) return;
                self.executeOneItem(item_idx, &tally);
            }
        }
    }

    fn workerMain(self: *PleDiskTable) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var seen_gen: u64 = 0;
        while (true) {
            self.mu.lockUncancelable(io);
            while (!self.shutdown and self.job_gen == seen_gen) {
                self.work_cond.waitUncancelable(io, &self.mu);
            }
            if (self.shutdown) {
                self.mu.unlock(io);
                return;
            }
            seen_gen = self.job_gen;
            const total_items = self.job.m * @as(usize, self.job.nh.n_heads);
            self.mu.unlock(io);

            self.drainWorkItems(total_items);

            self.mu.lockUncancelable(io);
            self.active_workers -= 1;
            if (self.active_workers == 0) {
                self.done_cond.broadcast(io);
            }
            self.mu.unlock(io);
        }
    }

    fn runJobSync(self: *PleDiskTable, job: ActiveJob) PleReadError!void {
        if (job.head_dim != self.head_dim) return error.PleRowWidthMismatch;
        const total_items = job.m * @as(usize, job.nh.n_heads);
        if (total_items == 0) return;
        const need_u16 = total_items * job.head_dim;
        if (job.out_bf16.len < need_u16) return error.PleDiskReadFailed;
        const start_ns = monotonicNowNs();
        defer self.addWait(start_ns);

        if (self.num_workers == 0 or total_items < PARALLEL_MIN_ROWS) {
            return self.drainJobDirect(&job, total_items);
        }

        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        if (self.pool_busy) {
            // Another request or async lookahead owns the worker pool: execute directly on the
            // calling thread without touching `self.job` or `self.err_code` (safe concurrent calls).
            self.mu.unlock(io);
            return self.drainJobDirect(&job, total_items);
        }
        self.pool_busy = true;
        self.job = job;
        self.next_item.store(0, .monotonic);
        self.err_code.store(0, .release);
        self.active_workers = self.num_workers;
        self.job_gen += 1;
        self.work_cond.broadcast(io);
        self.mu.unlock(io);

        // Calling thread participates in draining items too, then waits for workers and releases pool.
        self.drainWorkItems(total_items);

        self.mu.lockUncancelable(io);
        while (self.active_workers > 0) {
            self.done_cond.waitUncancelable(io, &self.mu);
        }
        const res = self.takeErr();
        self.pool_busy = false;
        self.done_cond.broadcast(io);
        self.mu.unlock(io);
        return res;
    }

    /// Synchronous gather from unpacked `[m, nh.ngram_size]` token windows (linear or branching tree).
    pub fn gatherWindows(
        self: *PleDiskTable,
        nh: *const ple_hash.NgramHash,
        windows: []const u32,
        m: usize,
        head_dim: usize,
        out_bf16: []u16,
    ) PleReadError!void {
        if (windows.len < m * @as(usize, nh.ngram_size)) return error.PleDiskReadFailed;
        return self.runJobSync(.{
            .kind = .windows,
            .nh = nh.*,
            .windows = windows,
            .m = m,
            .head_dim = head_dim,
            .out_bf16 = out_bf16,
        });
    }

    /// Synchronous gather from a linear token slice `tokens` preceded by `prev_ctx[0 .. nh.ngram_size - 1]`.
    pub fn gatherLinear(
        self: *PleDiskTable,
        nh: *const ple_hash.NgramHash,
        prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32,
        tokens: []const u32,
        head_dim: usize,
        out_bf16: []u16,
    ) PleReadError!void {
        return self.runJobSync(.{
            .kind = .linear,
            .nh = nh.*,
            .prev_ctx = prev_ctx,
            .tokens = tokens,
            .m = tokens.len,
            .head_dim = head_dim,
            .out_bf16 = out_bf16,
        });
    }

    /// Submits an asynchronous linear gather to the persistent worker pool so chunk `i + 1`
    /// PLE rows are read & decoded while chunk `i` runs on the GPU.
    /// Caller MUST guarantee `tokens` and `out_bf16` stay valid until `waitGatherAsync()` returns.
    pub fn submitGatherLinearAsync(
        self: *PleDiskTable,
        nh: *const ple_hash.NgramHash,
        prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32,
        tokens: []const u32,
        head_dim: usize,
        out_bf16: []u16,
    ) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        while (self.pool_busy or self.active_workers > 0) {
            self.done_cond.waitUncancelable(io, &self.mu);
        }
        const total_items = tokens.len * @as(usize, nh.n_heads);
        self.pool_busy = true;
        self.async_pending = true;
        self.job = .{
            .kind = .linear,
            .nh = nh.*,
            .prev_ctx = prev_ctx,
            .tokens = tokens,
            .m = tokens.len,
            .head_dim = head_dim,
            .out_bf16 = out_bf16,
        };
        self.next_item.store(0, .monotonic);
        self.err_code.store(0, .release);

        if (head_dim != self.head_dim) {
            self.recordErr(error.PleRowWidthMismatch);
            self.active_workers = 0;
            self.mu.unlock(io);
            return;
        }
        if (total_items == 0) {
            self.active_workers = 0;
            self.mu.unlock(io);
            return;
        }
        if (out_bf16.len < total_items * head_dim) {
            self.recordErr(error.PleDiskReadFailed);
            self.active_workers = 0;
            self.mu.unlock(io);
            return;
        }
        if (self.num_workers == 0) {
            self.active_workers = 0;
            self.mu.unlock(io);
            self.drainWorkItems(total_items);
            return;
        }
        self.active_workers = self.num_workers;
        self.job_gen += 1;
        self.work_cond.broadcast(io);
        self.mu.unlock(io);
    }

    /// Waits for any in-flight `submitGatherLinearAsync` job to finish and propagates any
    /// `PleReadError` (`error.PleDiskReadFailed` / `error.PleRowOutOfBounds` / `error.PleRowWidthMismatch`)
    /// fail-closed, clearing the consumed error state so subsequent requests recover cleanly.
    /// Invariant (R2): only the owner of an in-flight async job (`async_pending == true`) waits
    /// and consumes `err_code`; calls with no async job pending return ok without touching `err_code`.
    pub fn waitGatherAsync(self: *PleDiskTable) PleReadError!void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        if (!self.async_pending) {
            self.mu.unlock(io);
            return;
        }
        const start_ns = monotonicNowNs();
        defer self.addWait(start_ns);
        while (self.active_workers > 0) {
            self.done_cond.waitUncancelable(io, &self.mu);
        }
        const res = self.takeErr();
        self.async_pending = false;
        self.pool_busy = false;
        self.done_cond.broadcast(io);
        self.mu.unlock(io);
        return res;
    }
};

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

test "ple_storage: R2 waitGatherAsync with no async job pending leaves err_code intact" {
    var pd: PleDiskTable = .{
        .allocator = std.testing.allocator,
        .store = .{ .allocator = std.testing.allocator, .shards = &.{} },
        .format = .bf16,
        .row_bytes = 256,
        .total_rows = 16,
        .head_dim = 128,
        .shards = &.{},
    };
    pd.recordErr(error.PleDiskReadFailed);
    // No async job was submitted (`async_pending == false`): waitGatherAsync must return ok
    // and must NOT clear `err_code` belonging to a concurrent owner.
    try pd.waitGatherAsync();
    try std.testing.expectError(error.PleDiskReadFailed, pd.loadErr());
}
