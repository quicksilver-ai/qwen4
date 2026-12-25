// SPDX-License-Identifier: Apache-2.0
//! Single-owner PLE storage policy (`cached` vs `resident`), isolated OS file-cache shard store
//! (`PleFileStore` — single seam for `#44`), parallel on-demand row gather/decoder (`PleDiskTable`),
//! and speculative partial-accept rewind state (`PleHistoryTracker`).
//!
//! Design (`quicksilver-ai/qwen4#53`):
//! - Default when `ple_mode` is omitted: `.cached` on `.hint8` / `.rdna_gguf`, `.resident` on `.oq4e`.
//! - `.cached` leaves the PLE table out of wired GPU memory (0 bytes in `weights_arena` / `ple_arena`)
//!   and reads touched rows directly through the OS page cache via parallel `pread` (no custom LRU).
//! - Decodes all 4 table formats (`.bf16`, `.hint4l_g16`, `.hint4xl_g16_m8`, `.q4_g32`) bit-exact
//!   (0-ULP) against `groups/qwen4_model/kernels/ple_gather.qkh.hpp`, consuming the single-owner
//!   HINT4 LUTs emitted from `davidtai/turbonax` via `qwen4_model.fusion_generated`.
//! - Fails closed (`error.PleDiskReadFailed` / `error.PleRowOutOfBounds`) on any short read, EOF,
//!   bad file descriptor, or out-of-range row — never silently returns zeros.

const std = @import("std");
const builtin = @import("builtin");
const qwen4_model = @import("qwen4_model");
const route = @import("../route.zig");
const ple_hash = @import("ple_hash.zig");
const ckpt = @import("checkpoint_loader.zig");
const mw = @import("metal_weights.zig");

const qs_hint4_lut_g16 = qwen4_model.fusion_generated.qs_hint4_lut_g16;
const qs_hint4_lut_g16_m8 = qwen4_model.fusion_generated.qs_hint4_lut_g16_m8;

pub const PleMode = enum(u8) {
    cached,
    resident,

    pub fn parse(raw: []const u8) ?PleMode {
        if (std.mem.eql(u8, raw, "cached")) return .cached;
        if (std.mem.eql(u8, raw, "resident")) return .resident;
        return null;
    }

    pub fn name(self: PleMode) []const u8 {
        return switch (self) {
            .cached => "cached",
            .resident => "resident",
        };
    }
};

/// Single owner for PLE mode resolution across `planOpen`, `open`, and `Engine`:
/// - Explicit `"cached"` / `"resident"` is always honored on every route.
/// - Default (`requested == null`): `.cached` on `.hint8` and `.rdna_gguf`, `.resident` on `.oq4e`.
pub fn resolvePleMode(requested: ?PleMode, active_route: route.ActiveRoute) PleMode {
    if (requested) |m| return m;
    return switch (active_route) {
        .hint8, .rdna_gguf => .cached,
        .oq4e => .resident,
    };
}

pub const PleReadError = error{
    PleDiskReadFailed,
    PleRowOutOfBounds,
};

pub const PleDiskOpenError = mw.LoadTensorError || error{
    MissingPleTable,
    OutOfMemory,
    PleWorkerSpawnFailed,
};

/// Single file-access seam for on-demand PLE shard reads (isolated here so `#44` can swap
/// file opening in one place). Opens each referenced shard read-only (`O_RDONLY | O_CLOEXEC`)
/// and disables kernel sequential readahead (`F_RDAHEAD=0` on macOS) so random row lookups
/// pull only the exact touched pages into the OS file cache.
pub const PleFileStore = struct {
    allocator: std.mem.Allocator,
    fds: []std.posix.fd_t,

    const F_RDAHEAD: c_int = 45; // macOS <sys/fcntl.h>

    pub fn open(allocator: std.mem.Allocator, paths: []const []const u8) (error{ ShardOpenFailed, OutOfMemory })!PleFileStore {
        const fds = try allocator.alloc(std.posix.fd_t, paths.len);
        @memset(fds, -1);
        errdefer {
            for (fds) |fd| {
                if (fd >= 0) _ = std.c.close(fd);
            }
            allocator.free(fds);
        }

        for (paths, 0..) |path, i| {
            const path_z = try allocator.dupeSentinel(u8, path, 0);
            defer allocator.free(path_z);
            const raw_fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
            if (raw_fd < 0) return error.ShardOpenFailed;
            if (comptime builtin.os.tag == .macos) {
                _ = std.c.fcntl(raw_fd, F_RDAHEAD, @as(c_int, 0));
            }
            fds[i] = raw_fd;
        }
        return .{ .allocator = allocator, .fds = fds };
    }

    pub fn close(self: *PleFileStore) void {
        for (self.fds) |fd| {
            if (fd >= 0) _ = std.c.close(fd);
        }
        self.allocator.free(self.fds);
        self.fds = &.{};
    }

    /// Reads exactly `dst.len` bytes at `offset` from `fds[file_idx]` via `pread`.
    /// Fails closed with `error.PleDiskReadFailed` on EOF, short read, invalid fd, or I/O error.
    pub fn preadExact(self: *const PleFileStore, file_idx: u32, offset: u64, dst: []u8) PleReadError!void {
        if (file_idx >= self.fds.len) return error.PleDiskReadFailed;
        const fd = self.fds[file_idx];
        if (fd < 0) return error.PleDiskReadFailed;
        const off_i64 = std.math.cast(i64, offset) orelse return error.PleDiskReadFailed;

        var done: usize = 0;
        while (done < dst.len) {
            const cur_off = std.math.add(i64, off_i64, std.math.cast(i64, done) orelse return error.PleDiskReadFailed) catch return error.PleDiskReadFailed;
            const rc = std.c.pread(fd, dst.ptr + done, dst.len - done, cur_off);
            if (rc > 0) {
                done += @intCast(rc);
            } else if (rc == 0) {
                return error.PleDiskReadFailed; // unexpected EOF / truncated shard
            } else {
                const err = std.posix.errno(rc);
                if (err == .INTR) continue;
                return error.PleDiskReadFailed;
            }
        }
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
    q4_is_f16: bool,
    out_bf16: []u16,
) PleReadError!void {
    const dim = out_bf16.len;
    switch (format) {
        .bf16 => {
            if (raw_w.len < dim * 2) return error.PleDiskReadFailed;
            for (0..dim) |i| {
                out_bf16[i] = std.mem.readInt(u16, raw_w[i * 2 ..][0..2], .little);
            }
        },
        .hint4l_g16 => {
            if (raw_w.len < 72 or dim > 128) return error.PleDiskReadFailed;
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
            if (raw_w.len < 76 or dim > 128) return error.PleDiskReadFailed;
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
        .q4_g32 => {
            if (raw_w.len < 64 or dim > 128) return error.PleDiskReadFailed;
            const sb_need: usize = @as(usize, q4_g_cols) * 2;
            if ((q4_g_cols != 4 and q4_g_cols != 2) or raw_s.len < sb_need or raw_b.len < sb_need) {
                return error.PleDiskReadFailed;
            }
            var sc_f32: [4]f32 = undefined;
            var bi_f32: [4]f32 = undefined;
            if (q4_g_cols == 4) {
                for (0..4) |g| {
                    const s_bf = mw.q4PleSbToBf16(std.mem.readInt(u16, raw_s[g * 2 ..][0..2], .little), q4_is_f16);
                    const b_bf = mw.q4PleSbToBf16(std.mem.readInt(u16, raw_b[g * 2 ..][0..2], .little), q4_is_f16);
                    sc_f32[g] = @bitCast(@as(u32, s_bf) << 16);
                    bi_f32[g] = @bitCast(@as(u32, b_bf) << 16);
                }
            } else {
                for (0..2) |g2| {
                    const s_bf = mw.q4PleSbToBf16(std.mem.readInt(u16, raw_s[g2 * 2 ..][0..2], .little), q4_is_f16);
                    const b_bf = mw.q4PleSbToBf16(std.mem.readInt(u16, raw_b[g2 * 2 ..][0..2], .little), q4_is_f16);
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

/// Parallel OS-page-cache PLE table reader (`PleMode.cached`).
/// Zero custom row cache, zero wired GPU bytes; owns a persistent worker thread pool for
/// parallel `pread` + 0-ULP decode and supports asynchronous lookahead overlap across prefill chunks.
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
        q4_is_f16: bool = false,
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
    format: mw.WrappedPleFormat,
    row_bytes: u64,
    total_rows: u64,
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
    in_flight: bool = false,
    job: ActiveJob = .{},
    next_item: std.atomic.Value(usize) = .init(0),
    err_code: std.atomic.Value(u8) = .init(0),

    /// Heap-allocates and initializes a `PleDiskTable` at a stable address.
    pub fn create(
        allocator: std.mem.Allocator,
        idx: *const ckpt.CheckpointIndex,
        layer_base: []const u8,
        max_workers_opt: ?usize,
    ) PleDiskOpenError!*PleDiskTable {
        var layout = (try mw.collectPleDiskLayout(allocator, idx, layer_base)) orelse return error.MissingPleTable;
        defer layout.deinit();

        // Deduplicate ONLY the shard files referenced by PLE tensors so we don't open unrelated shards.
        var path_list: std.ArrayList([]const u8) = .empty;
        defer path_list.deinit(allocator);
        var shard_to_file: std.AutoHashMapUnmanaged(usize, u32) = .empty;
        defer shard_to_file.deinit(allocator);

        const internShard = struct {
            fn call(
                alloc: std.mem.Allocator,
                ckpt_idx: *const ckpt.CheckpointIndex,
                map: *std.AutoHashMapUnmanaged(usize, u32),
                paths: *std.ArrayList([]const u8),
                shard_idx: usize,
            ) !u32 {
                if (map.get(shard_idx)) |fid| return fid;
                const fid: u32 = @intCast(paths.items.len);
                try paths.append(alloc, ckpt_idx.shard_paths[shard_idx]);
                try map.put(alloc, shard_idx, fid);
                return fid;
            }
        }.call;

        const entries = try allocator.alloc(ShardEntry, layout.shards.len);
        errdefer allocator.free(entries);

        for (layout.shards, 0..) |sh, si| {
            const w_fid = try internShard(allocator, idx, &shard_to_file, &path_list, sh.w_shard_index);
            var s_fid: u32 = 0;
            var b_fid: u32 = 0;
            if (layout.format == .q4_g32) {
                s_fid = try internShard(allocator, idx, &shard_to_file, &path_list, sh.s_shard_index);
                b_fid = try internShard(allocator, idx, &shard_to_file, &path_list, sh.b_shard_index);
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
                .q4_is_f16 = sh.q4_is_f16,
            };
        }

        var store = try PleFileStore.open(allocator, path_list.items);
        errdefer store.close();

        const self = try allocator.create(PleDiskTable);
        errdefer allocator.destroy(self);

        const cpu_cnt = std.Thread.getCpuCount() catch 4;
        const desired_workers: usize = @min(max_workers_opt orelse MAX_WORKERS, @min(MAX_WORKERS, @max(cpu_cnt, 1)));

        self.* = .{
            .allocator = allocator,
            .store = store,
            .format = layout.format,
            .row_bytes = layout.row_bytes,
            .total_rows = layout.total_rows,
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

    fn stopWorkers(self: *PleDiskTable) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        while (self.in_flight) {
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

    fn readAndDecodeRow(self: *const PleDiskTable, row_id_i64: i64, out_bf16: []u16) PleReadError!void {
        if (row_id_i64 < 0) return error.PleRowOutOfBounds;
        const row_id: u64 = @intCast(row_id_i64);
        const sh = try self.findShard(row_id);
        const local_row: u64 = row_id - sh.row_start;

        // Stack scratch handles up to 4096-byte raw rows (`head_dim <= 2048` BF16; Qwen4 uses 128 -> 256 B).
        var raw_w_buf: [4096]u8 = undefined;
        switch (self.format) {
            .bf16, .hint4l_g16, .hint4xl_g16_m8 => {
                const rb: usize = @intCast(self.row_bytes);
                if (rb > raw_w_buf.len) return error.PleDiskReadFailed;
                const off = sh.w_file_offset + local_row * self.row_bytes;
                try self.store.preadExact(sh.w_file_idx, off, raw_w_buf[0..rb]);
                try decodePleRowBf16(self.format, raw_w_buf[0..rb], &.{}, &.{}, 0, false, out_bf16);
            },
            .q4_g32 => {
                var raw_s_buf: [8]u8 = undefined;
                var raw_b_buf: [8]u8 = undefined;
                const sb_bytes: usize = @as(usize, sh.q4_g_cols) * 2;
                if (sb_bytes == 0 or sb_bytes > 8) return error.PleDiskReadFailed;
                try self.store.preadExact(sh.w_file_idx, sh.w_file_offset + local_row * 64, raw_w_buf[0..64]);
                try self.store.preadExact(sh.s_file_idx, sh.s_file_offset + local_row * sb_bytes, raw_s_buf[0..sb_bytes]);
                try self.store.preadExact(sh.b_file_idx, sh.b_file_offset + local_row * sb_bytes, raw_b_buf[0..sb_bytes]);
                try decodePleRowBf16(.q4_g32, raw_w_buf[0..64], raw_s_buf[0..sb_bytes], raw_b_buf[0..sb_bytes], sh.q4_g_cols, sh.q4_is_f16, out_bf16);
            },
        }
    }

    fn recordErr(self: *PleDiskTable, err: PleReadError) void {
        const code: u8 = switch (err) {
            error.PleDiskReadFailed => 1,
            error.PleRowOutOfBounds => 2,
        };
        _ = self.err_code.cmpxchgStrong(0, code, .acq_rel, .acquire);
    }

    fn loadErr(self: *const PleDiskTable) PleReadError!void {
        return switch (self.err_code.load(.acquire)) {
            0 => {},
            1 => error.PleDiskReadFailed,
            2 => error.PleRowOutOfBounds,
            else => error.PleDiskReadFailed,
        };
    }

    fn executeOneItem(self: *PleDiskTable, item_idx: usize) void {
        const j = &self.job;
        const n_heads: usize = j.nh.n_heads;
        const nsz: usize = j.nh.ngram_size;
        const ti: usize = item_idx / n_heads;
        const h: usize = item_idx % n_heads;

        var win_buf: [ple_hash.MAX_NGRAM_SIZE]u32 = undefined;
        const win: []const u32 = switch (j.kind) {
            .windows => j.windows[ti * nsz ..][0..nsz],
            .linear => blk: {
                const ctx_len: usize = nsz - 1;
                win_buf[0] = j.tokens[ti];
                for (1..nsz) |pos| {
                    win_buf[pos] = if (ti >= pos)
                        j.tokens[ti - pos]
                    else
                        j.prev_ctx[ctx_len + ti - pos];
                }
                break :blk win_buf[0..nsz];
            },
            .none => return,
        };

        const order: usize = 2 + h / j.nh.heads_per_ngram;
        var mixed: u64 = @as(u64, win[0]) *% @as(u64, @bitCast(j.nh.multipliers[0]));
        var cut = false;
        for (1..order) |pos| {
            const ptok = win[pos];
            cut = cut or (ptok == j.nh.eos);
            const eff: u64 = if (cut) j.nh.eos else ptok;
            mixed ^= eff *% @as(u64, @bitCast(j.nh.multipliers[pos]));
        }
        const signed_mixed: i64 = @bitCast(mixed);
        var r: i64 = @rem(signed_mixed, j.nh.vocab[h]);
        if (r < 0) r += j.nh.vocab[h];
        const row_id: i64 = r + j.nh.offsets[h];

        const out_off = item_idx * j.head_dim;
        self.readAndDecodeRow(row_id, j.out_bf16[out_off .. out_off + j.head_dim]) catch |err| {
            self.recordErr(err);
        };
    }

    fn drainWorkItems(self: *PleDiskTable, total_items: usize) void {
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
                self.executeOneItem(item_idx);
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
                self.in_flight = false;
                self.done_cond.broadcast(io);
            }
            self.mu.unlock(io);
        }
    }

    fn runJobSync(self: *PleDiskTable, job: ActiveJob) PleReadError!void {
        const total_items = job.m * @as(usize, job.nh.n_heads);
        if (total_items == 0) return;
        const need_u16 = total_items * job.head_dim;
        if (job.out_bf16.len < need_u16) return error.PleDiskReadFailed;

        // If an async job were somehow still active, wait for it before reusing `self.job`.
        try self.waitGatherAsync();

        self.job = job;
        self.next_item.store(0, .monotonic);
        self.err_code.store(0, .release);

        if (self.num_workers == 0 or total_items < PARALLEL_MIN_ROWS) {
            self.drainWorkItems(total_items);
            return self.loadErr();
        }

        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.active_workers = self.num_workers;
        self.in_flight = true;
        self.job_gen += 1;
        self.work_cond.broadcast(io);
        self.mu.unlock(io);

        // Calling thread participates in draining items too, then waits for all workers to finish.
        self.drainWorkItems(total_items);

        self.mu.lockUncancelable(io);
        while (self.in_flight) {
            self.done_cond.waitUncancelable(io, &self.mu);
        }
        self.mu.unlock(io);

        return self.loadErr();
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
    /// PLE rows are read & decoded from the OS file cache while chunk `i` runs on the GPU.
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
        while (self.in_flight) {
            self.done_cond.waitUncancelable(io, &self.mu);
        }
        const total_items = tokens.len * @as(usize, nh.n_heads);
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

        if (total_items == 0) {
            self.mu.unlock(io);
            return;
        }
        if (out_bf16.len < total_items * head_dim) {
            self.recordErr(error.PleDiskReadFailed);
            self.mu.unlock(io);
            return;
        }
        if (self.num_workers == 0) {
            self.mu.unlock(io);
            self.drainWorkItems(total_items);
            return;
        }
        self.active_workers = self.num_workers;
        self.in_flight = true;
        self.job_gen += 1;
        self.work_cond.broadcast(io);
        self.mu.unlock(io);
    }

    /// Waits for any in-flight `submitGatherLinearAsync` job to finish and propagates any
    /// `PleReadError` (`error.PleDiskReadFailed` / `error.PleRowOutOfBounds`) fail-closed.
    pub fn waitGatherAsync(self: *PleDiskTable) PleReadError!void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        while (self.in_flight) {
            self.done_cond.waitUncancelable(io, &self.mu);
        }
        self.mu.unlock(io);
        return self.loadErr();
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
