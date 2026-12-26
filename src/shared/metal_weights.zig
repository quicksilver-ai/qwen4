// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX SafeTensors -> Quicksilver Metal `qs.Tensor` weight loader for `quicksilver-ai/qwen4`.
//!
//! Streams raw tensor bytes directly from indexed SafeTensors shards into `qs.Arena`-backed
//! unified-memory `qs.Tensor` buffers with:
//!   - Strict fail-closed dtype & byte-length checks before any write
//!   - Automatic `uint64 [pages, 512]` wrapping for >4 GiB resident PLE tables
//!     (keeps 11–32 GiB tables below Quicksilver's `u32` element index cap)
//!   - Zero MLX dependency, zero intermediate heap copies of full shards.

const std = @import("std");
const qs = @import("quicksilver");
const ckpt = @import("checkpoint_loader.zig");
const pack_fs = @import("pack_fs.zig");

pub const LoadTensorError = qs.Error || ckpt.ReadShardError || error{
    TensorNotFound,
    UnsupportedSafetensorsDType,
    RankTooHigh,
    DimOutOfRange,
    ByteLengthMismatch,
    HostSliceUnavailable,
    OutOfMemory,
};

/// Open-once shard file handle table for checkpoint weight loading (`qwen4#72`),
/// backed by `pack_fs.Shard` (`#44`). Lazily opens each referenced SafeTensors shard
/// at most once via `CheckpointIndex.openShard` and serves all subsequent reads via
/// positional `pread` (zero per-chunk `open`/`close` syscalls).
pub const ShardFileCache = struct {
    allocator: std.mem.Allocator,
    idx: *const ckpt.CheckpointIndex,
    shards: []?pack_fs.Shard,
    open_calls: usize = 0,

    pub fn init(allocator: std.mem.Allocator, idx: *const ckpt.CheckpointIndex) error{OutOfMemory}!ShardFileCache {
        const shards = try allocator.alloc(?pack_fs.Shard, idx.shard_names.len);
        @memset(shards, null);
        return .{
            .allocator = allocator,
            .idx = idx,
            .shards = shards,
        };
    }

    pub fn deinit(self: *ShardFileCache) void {
        for (self.shards) |*sh_opt| {
            if (sh_opt.*) |*sh| {
                sh.close();
                sh_opt.* = null;
            }
        }
        self.allocator.free(self.shards);
        self.shards = &.{};
    }

    pub fn readExactAt(self: *ShardFileCache, shard_index: u32, file_offset: u64, dst: []u8) LoadTensorError!void {
        if (dst.len == 0) return;
        if (shard_index >= self.shards.len) return error.ShardOpenFailed;
        if (self.shards[shard_index] == null) {
            self.shards[shard_index] = try self.idx.openShard(shard_index);
            self.open_calls += 1;
        }
        self.shards[shard_index].?.readAt(file_offset, dst) catch return error.ShardReadFailed;
    }
};

pub fn safetensorsDTypeToQs(tag: []const u8) LoadTensorError!qs.DType {
    if (std.mem.eql(u8, tag, "F32")) return .float32;
    if (std.mem.eql(u8, tag, "BF16")) return .bfloat16;
    if (std.mem.eql(u8, tag, "F16")) return .float16;
    if (std.mem.eql(u8, tag, "I8")) return .int8;
    if (std.mem.eql(u8, tag, "U8")) return .uint8;
    if (std.mem.eql(u8, tag, "I32")) return .int32;
    if (std.mem.eql(u8, tag, "U32")) return .uint32;
    if (std.mem.eql(u8, tag, "I64")) return .int64;
    if (std.mem.eql(u8, tag, "U64")) return .uint64;
    return error.UnsupportedSafetensorsDType;
}

fn readShardExact(
    shards_opt: ?*ShardFileCache,
    idx: *const ckpt.CheckpointIndex,
    shard_index: u32,
    file_offset: u64,
    dst: []u8,
) LoadTensorError!void {
    if (shards_opt) |sc| return sc.readExactAt(shard_index, file_offset, dst);
    return idx.readShard(shard_index, file_offset, dst);
}
/// Loads one named tensor from `idx` directly into a `qs.Arena`-backed Metal `qs.Tensor`.
pub fn loadTensor(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
) LoadTensorError!qs.Tensor {
    return loadTensorCached(arena, idx, null, name);
}

pub fn loadTensorCached(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    name: []const u8,
) LoadTensorError!qs.Tensor {
    const rec = idx.get(name) orelse return error.TensorNotFound;
    const dtype = try safetensorsDTypeToQs(rec.entry.dtype);
    if (rec.entry.ndim == 0 or rec.entry.ndim > 8) return error.RankTooHigh;

    var dims: [8]i32 = undefined;
    for (0..rec.entry.ndim) |i| {
        const d = rec.entry.shape[i];
        if (d == 0 or d > std.math.maxInt(i32)) return error.DimOutOfRange;
        dims[i] = @intCast(d);
    }

    const t = try arena.allocTensor(dims[0..rec.entry.ndim], dtype);
    const dst_bytes: []u8 = switch (dtype) {
        .float32 => std.mem.sliceAsBytes(t.hostSlice(f32) orelse return error.HostSliceUnavailable),
        .bfloat16, .float16 => std.mem.sliceAsBytes(t.hostSlice(u16) orelse return error.HostSliceUnavailable),
        .int8 => std.mem.sliceAsBytes(t.hostSlice(i8) orelse return error.HostSliceUnavailable),
        .uint8 => t.hostSlice(u8) orelse return error.HostSliceUnavailable,
        .int32 => std.mem.sliceAsBytes(t.hostSlice(i32) orelse return error.HostSliceUnavailable),
        .uint32 => std.mem.sliceAsBytes(t.hostSlice(u32) orelse return error.HostSliceUnavailable),
        .int64 => std.mem.sliceAsBytes(t.hostSlice(i64) orelse return error.HostSliceUnavailable),
        .uint64 => std.mem.sliceAsBytes(t.hostSlice(u64) orelse return error.HostSliceUnavailable),
        else => return error.UnsupportedSafetensorsDType,
    };

    const want_bytes = rec.entry.byteLen();
    if (dst_bytes.len != want_bytes) return error.ByteLengthMismatch;

    try readShardExact(shards_opt, idx, rec.shard_index, rec.file_offset, dst_bytes);
    return t;
}

/// Streams one named tensor from `idx` directly into a caller-provided contiguous `dst` tensor
/// (e.g. a zero-copy row slice of a joined HINT8 `w_q` buffer). Fail-closed on dtype, rank,
/// shape, contiguity, or byte-length mismatch.
pub fn loadTensorInto(
    dst: qs.Tensor,
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
) LoadTensorError!void {
    return loadTensorIntoCached(dst, idx, null, name);
}

pub fn loadTensorIntoCached(
    dst: qs.Tensor,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    name: []const u8,
) LoadTensorError!void {
    const rec = idx.get(name) orelse return error.TensorNotFound;
    const dtype = try safetensorsDTypeToQs(rec.entry.dtype);
    if (dtype != dst.dtype) return error.UnsupportedSafetensorsDType;
    if (rec.entry.ndim != dst.ndim) return error.DimOutOfRange;
    var expected_stride: i64 = 1;
    var di: usize = dst.ndim;
    while (di > 0) {
        di -= 1;
        if (rec.entry.shape[di] != @as(u64, @intCast(dst.shape[di]))) return error.DimOutOfRange;
        if (dst.strides[di] != expected_stride) return error.DimOutOfRange;
        expected_stride *= dst.shape[di];
    }

    const dst_bytes: []u8 = switch (dtype) {
        .float32 => std.mem.sliceAsBytes(dst.hostSlice(f32) orelse return error.HostSliceUnavailable),
        .bfloat16, .float16 => std.mem.sliceAsBytes(dst.hostSlice(u16) orelse return error.HostSliceUnavailable),
        .int8 => std.mem.sliceAsBytes(dst.hostSlice(i8) orelse return error.HostSliceUnavailable),
        .uint8 => dst.hostSlice(u8) orelse return error.HostSliceUnavailable,
        .int32 => std.mem.sliceAsBytes(dst.hostSlice(i32) orelse return error.HostSliceUnavailable),
        .uint32 => std.mem.sliceAsBytes(dst.hostSlice(u32) orelse return error.HostSliceUnavailable),
        .int64 => std.mem.sliceAsBytes(dst.hostSlice(i64) orelse return error.HostSliceUnavailable),
        .uint64 => std.mem.sliceAsBytes(dst.hostSlice(u64) orelse return error.HostSliceUnavailable),
        else => return error.UnsupportedSafetensorsDType,
    };
    const want_bytes = rec.entry.byteLen();
    if (dst_bytes.len != want_bytes) return error.ByteLengthMismatch;

    try readShardExact(shards_opt, idx, rec.shard_index, rec.file_offset, dst_bytes);
}

/// Maximum wrapped PLE page count (`pages * 512 <= maxInt(u32)` -> `<= 32 GiB`, matching
/// `routes/weights.zig:validatePleTableWrap`).
pub const MAX_PLE_WRAP_PAGES: u64 = std.math.maxInt(u32) / 512;

/// Validates byte length and returns the `uint64 [pages, 512]` page count (`4096 B/page`),
/// failing closed with `error.DimOutOfRange` whenever `pages * 512 > maxInt(u32)` (>32 GiB).
pub fn pleWrapPagesForBytes(raw_len: u64) LoadTensorError!i32 {
    if (raw_len == 0) return error.ByteLengthMismatch;
    const pages_u64 = (raw_len - 1) / 4096 + 1;
    if (pages_u64 > MAX_PLE_WRAP_PAGES) return error.DimOutOfRange;
    return @intCast(pages_u64);
}

/// Loads a large PLE table tensor (up to 32 GiB) wrapped as `uint64 [pages, 512]` (4096 B/page)
/// so it stays strictly below Quicksilver's `maxInt(u32)` element index cap.
pub fn loadWrappedPleTable(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
) LoadTensorError!qs.Tensor {
    return loadWrappedPleTableCached(arena, idx, null, name);
}

pub fn loadWrappedPleTableCached(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    name: []const u8,
) LoadTensorError!qs.Tensor {
    const rec = idx.get(name) orelse return error.TensorNotFound;
    const raw_len = rec.entry.byteLen();
    const pages_i32 = try pleWrapPagesForBytes(raw_len);

    const t = try arena.allocTensor(&.{ pages_i32, 512 }, .uint64);
    const dst_all = std.mem.sliceAsBytes(t.hostSlice(u64) orelse return error.HostSliceUnavailable);
    @memset(dst_all[@intCast(raw_len)..], 0);

    try readShardExact(shards_opt, idx, rec.shard_index, rec.file_offset, dst_all[0..@intCast(raw_len)]);
    return t;
}

pub const WrappedPleFormat = enum(u8) {
    bf16 = 0,
    hint4l_g16 = 1,
    hint4xl_g16_m8 = 2,
    q4_g32 = 3,
};

pub const WrappedPleResult = struct {
    table: qs.Tensor,
    format: WrappedPleFormat,
    row_bytes: u64,
    shard_count: u32,
    total_rows: u64 = 0,
    raw_bytes: u64 = 0,
};

fn detectPleFormat(dtype: []const u8, shape1: u64) LoadTensorError!struct { fmt: WrappedPleFormat, row_bytes: u64 } {
    if (std.mem.eql(u8, dtype, "BF16")) {
        if (shape1 == 0) return error.ByteLengthMismatch;
        return .{ .fmt = .bf16, .row_bytes = shape1 * 2 };
    }
    if (std.mem.eql(u8, dtype, "U8")) {
        if (shape1 == 72) return .{ .fmt = .hint4l_g16, .row_bytes = 72 };
        if (shape1 == 76) return .{ .fmt = .hint4xl_g16_m8, .row_bytes = 76 };
        return error.ByteLengthMismatch;
    }
    return error.UnsupportedSafetensorsDType;
}

const PleQ4Kind = enum { shards_dot, shard_under, single };

fn formatPleQ4Key(buf: *[384]u8, layer_base: []const u8, kind: PleQ4Kind, shard_idx: u32, field: []const u8) ?[]const u8 {
    return switch (kind) {
        .shards_dot => std.fmt.bufPrint(buf, "{s}.ple.ple_embedding.ngram_embedding.shards.{d}.{s}", .{ layer_base, shard_idx, field }) catch null,
        .shard_under => std.fmt.bufPrint(buf, "{s}.ple.ple_embedding.ngram_embedding.shard_{d}.{s}", .{ layer_base, shard_idx, field }) catch null,
        .single => std.fmt.bufPrint(buf, "{s}.ple.ple_embedding.{s}", .{ layer_base, field }) catch null,
    };
}

fn validatePleQ4Shard(
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    kind: PleQ4Kind,
    shard_idx: u32,
) LoadTensorError!?struct {
    w: ckpt.IndexedTensor,
    s: ckpt.IndexedTensor,
    b: ckpt.IndexedTensor,
    rows: u64,
    g_cols: u64,
    is_f16: bool,
} {
    var wb: [384]u8 = undefined;
    var sb: [384]u8 = undefined;
    var bb: [384]u8 = undefined;
    const wk = formatPleQ4Key(&wb, layer_base, kind, shard_idx, "weight") orelse return null;
    const w_rec = idx.get(wk) orelse return null;
    if (!std.mem.eql(u8, w_rec.entry.dtype, "U32")) return null;
    const sk = formatPleQ4Key(&sb, layer_base, kind, shard_idx, "scales") orelse return error.TensorNotFound;
    const bk = formatPleQ4Key(&bb, layer_base, kind, shard_idx, "biases") orelse return error.TensorNotFound;
    const s_rec = idx.get(sk) orelse return error.TensorNotFound;
    const b_rec = idx.get(bk) orelse return error.TensorNotFound;
    if (w_rec.entry.ndim != 2 or s_rec.entry.ndim != 2 or b_rec.entry.ndim != 2) return error.RankTooHigh;
    if (w_rec.entry.shape[1] != 16) return error.ByteLengthMismatch; // dim=128 -> 16 u32/row (64 B)
    const rows = w_rec.entry.shape[0];
    if (rows == 0 or s_rec.entry.shape[0] != rows or b_rec.entry.shape[0] != rows) return error.ByteLengthMismatch;
    const g_cols = s_rec.entry.shape[1];
    if ((g_cols != 4 and g_cols != 2) or b_rec.entry.shape[1] != g_cols) return error.ByteLengthMismatch;
    const s_bf16 = std.mem.eql(u8, s_rec.entry.dtype, "BF16");
    const s_f16 = std.mem.eql(u8, s_rec.entry.dtype, "F16");
    if (!s_bf16 and !s_f16) return error.UnsupportedSafetensorsDType;
    if (!std.mem.eql(u8, b_rec.entry.dtype, s_rec.entry.dtype)) return error.UnsupportedSafetensorsDType;
    return .{ .w = w_rec, .s = s_rec, .b = b_rec, .rows = rows, .g_cols = g_cols, .is_f16 = s_f16 };
}

pub inline fn q4PleSbToBf16(bits: u16, is_f16: bool) u16 {
    if (!is_f16) return bits;
    const f: f32 = @floatCast(@as(f16, @bitCast(bits)));
    return qs.f32ToBf16(f);
}

/// On-disk location of one contiguous PLE shard (in shard order, `[row_start, row_end)`).
/// Shared single-source discovery between resident `loadWrappedPleTableAny` and cached `PleDiskTable`.
pub const PleShardLocation = struct {
    row_start: u64,
    row_end: u64,
    /// Raw weight tensor file index (`idx.shard_names[w_shard_index]`) and byte offset.
    w_shard_index: usize,
    w_file_offset: u64,
    /// Only used when `format == .q4_g32`: separate scales & biases tensor locations.
    s_shard_index: usize = 0,
    s_file_offset: u64 = 0,
    b_shard_index: usize = 0,
    b_file_offset: u64 = 0,
    q4_g_cols: u8 = 0,
    q4_is_f16: bool = false,
};

pub const PleDiskLayout = struct {
    allocator: std.mem.Allocator,
    format: WrappedPleFormat,
    row_bytes: u64,
    total_rows: u64,
    shards: []PleShardLocation,

    pub fn deinit(self: *PleDiskLayout) void {
        self.allocator.free(self.shards);
        self.shards = &.{};
    }
};

/// Discovers the exact on-disk shard layout of a PLE table using the same key-order and validation
/// rules as `planWrappedPleTableAny` / `loadWrappedPleTableAny`, with zero disk weight I/O.
pub fn collectPleDiskLayout(
    allocator: std.mem.Allocator,
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
) (LoadTensorError || error{OutOfMemory})!?PleDiskLayout {
    // 0. MLX affine Q4-G32/G64 (`shards.{d}`, `shard_{d}`, or single)
    const kinds = [_]PleQ4Kind{ .shards_dot, .shard_under, .single };
    for (kinds) |kind| {
        const sh0 = (try validatePleQ4Shard(idx, layer_base, kind, 0)) orelse continue;
        var list: std.ArrayList(PleShardLocation) = .empty;
        errdefer list.deinit(allocator);
        var cur_row: u64 = 0;
        try list.append(allocator, .{
            .row_start = cur_row,
            .row_end = cur_row + sh0.rows,
            .w_shard_index = sh0.w.shard_index,
            .w_file_offset = sh0.w.file_offset,
            .s_shard_index = sh0.s.shard_index,
            .s_file_offset = sh0.s.file_offset,
            .b_shard_index = sh0.b.shard_index,
            .b_file_offset = sh0.b.file_offset,
            .q4_g_cols = @intCast(sh0.g_cols),
            .q4_is_f16 = sh0.is_f16,
        });
        cur_row += sh0.rows;
        if (kind != .single) {
            var si: u32 = 1;
            while (si < 4096) : (si += 1) {
                const sh = (try validatePleQ4Shard(idx, layer_base, kind, si)) orelse break;
                try list.append(allocator, .{
                    .row_start = cur_row,
                    .row_end = cur_row + sh.rows,
                    .w_shard_index = sh.w.shard_index,
                    .w_file_offset = sh.w.file_offset,
                    .s_shard_index = sh.s.shard_index,
                    .s_file_offset = sh.s.file_offset,
                    .b_shard_index = sh.b.shard_index,
                    .b_file_offset = sh.b.file_offset,
                    .q4_g_cols = @intCast(sh.g_cols),
                    .q4_is_f16 = sh.is_f16,
                });
                cur_row += sh.rows;
            }
        }
        return .{
            .allocator = allocator,
            .format = .q4_g32,
            .row_bytes = 80,
            .total_rows = cur_row,
            .shards = try list.toOwnedSlice(allocator),
        };
    }

    var kb: [384]u8 = undefined;
    // 1. Sharded `ngram_embedding.shard_0.weight .. shard_K.weight` (BF16/HINT4L/HINT4XL)
    const s0_key = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_0.weight", .{layer_base}) catch return null;
    if (idx.get(s0_key)) |rec0| {
        if (rec0.entry.ndim != 2) return error.RankTooHigh;
        const det = try detectPleFormat(rec0.entry.dtype, rec0.entry.shape[1]);
        var list: std.ArrayList(PleShardLocation) = .empty;
        errdefer list.deinit(allocator);
        var cur_row: u64 = 0;
        var si: u32 = 0;
        while (si < 4096) : (si += 1) {
            const sk = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer_base, si }) catch break;
            const rec = idx.get(sk) orelse break;
            if (rec.entry.ndim != 2 or !std.mem.eql(u8, rec.entry.dtype, rec0.entry.dtype) or rec.entry.shape[1] != rec0.entry.shape[1]) {
                return error.ByteLengthMismatch;
            }
            const rows = rec.entry.shape[0];
            if (rows == 0 or rec.entry.byteLen() != rows * det.row_bytes) return error.ByteLengthMismatch;
            try list.append(allocator, .{
                .row_start = cur_row,
                .row_end = cur_row + rows,
                .w_shard_index = rec.shard_index,
                .w_file_offset = rec.file_offset,
            });
            cur_row += rows;
        }
        if (cur_row == 0) return error.ByteLengthMismatch;
        return .{
            .allocator = allocator,
            .format = det.fmt,
            .row_bytes = det.row_bytes,
            .total_rows = cur_row,
            .shards = try list.toOwnedSlice(allocator),
        };
    }

    // 2. Single `ple_embedding.weight` or `ple_embedding.weight_q`
    for ([_][]const u8{ "weight", "weight_q" }) |sfx| {
        const k = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.{s}", .{ layer_base, sfx }) catch continue;
        if (idx.get(k)) |rec| {
            if (rec.entry.ndim != 2) return error.RankTooHigh;
            const det = try detectPleFormat(rec.entry.dtype, rec.entry.shape[1]);
            const rows = rec.entry.shape[0];
            if (rows == 0 or rec.entry.byteLen() != rows * det.row_bytes) return error.ByteLengthMismatch;
            const shards = try allocator.alloc(PleShardLocation, 1);
            shards[0] = .{
                .row_start = 0,
                .row_end = rows,
                .w_shard_index = rec.shard_index,
                .w_file_offset = rec.file_offset,
            };
            return .{
                .allocator = allocator,
                .format = det.fmt,
                .row_bytes = det.row_bytes,
                .total_rows = rows,
                .shards = shards,
            };
        }
    }
    return null;
}

fn loadOrPlanQuantizedPle(
    arena_opt: ?*qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    layer_base: []const u8,
) LoadTensorError!?WrappedPleResult {
    const kinds = [_]PleQ4Kind{ .shards_dot, .shard_under, .single };
    for (kinds) |kind| {
        const sh0 = (try validatePleQ4Shard(idx, layer_base, kind, 0)) orelse continue;
        var total_rows: u64 = sh0.rows;
        var n_shards: u32 = 1;
        if (kind != .single) {
            while (n_shards < 4096) : (n_shards += 1) {
                const sh = (try validatePleQ4Shard(idx, layer_base, kind, n_shards)) orelse break;
                total_rows += sh.rows;
            }
        }
        const total_bytes: u64 = std.math.mul(u64, total_rows, 80) catch return error.DimOutOfRange;
        const pages_i32 = try pleWrapPagesForBytes(total_bytes);

        if (arena_opt == null) {
            const t = try qs.Tensor.initContiguous(null, 0, null, &.{ pages_i32, 512 }, .uint64);
            return .{ .table = t, .format = .q4_g32, .row_bytes = 80, .shard_count = n_shards, .total_rows = total_rows, .raw_bytes = total_bytes };
        }

        const t = try arena_opt.?.allocTensor(&.{ pages_i32, 512 }, .uint64);
        const dst_all = std.mem.sliceAsBytes(t.hostSlice(u64) orelse return error.HostSliceUnavailable);
        @memset(dst_all[@intCast(total_bytes)..], 0);

        var local_cache: ?ShardFileCache = if (shards_opt == null)
            try ShardFileCache.init(idx.allocator, idx)
        else
            null;
        defer if (local_cache) |*lc| lc.deinit();
        const active_cache: *ShardFileCache = shards_opt orelse &local_cache.?;
        const CHUNK_ROWS: usize = 512;
        var w_buf: [CHUNK_ROWS * 64]u8 = undefined;
        var s_buf: [CHUNK_ROWS * 8]u8 = undefined;
        var b_buf: [CHUNK_ROWS * 8]u8 = undefined;

        var dst_row: usize = 0;
        for (0..n_shards) |si| {
            const sh = (try validatePleQ4Shard(idx, layer_base, kind, @intCast(si))).?;
            const rows_u: usize = @intCast(sh.rows);
            const sb_row_bytes: usize = @intCast(sh.g_cols * 2);
            var r0: usize = 0;
            while (r0 < rows_u) {
                const take: usize = @min(CHUNK_ROWS, rows_u - r0);
                const w_len: usize = take * 64;
                const sb_len: usize = take * sb_row_bytes;
                try active_cache.readExactAt(sh.w.shard_index, sh.w.file_offset + @as(u64, r0) * 64, w_buf[0..w_len]);
                try active_cache.readExactAt(sh.s.shard_index, sh.s.file_offset + @as(u64, r0) * sb_row_bytes, s_buf[0..sb_len]);
                try active_cache.readExactAt(sh.b.shard_index, sh.b.file_offset + @as(u64, r0) * sb_row_bytes, b_buf[0..sb_len]);

                for (0..take) |ri| {
                    const out_row = dst_all[(dst_row + ri) * 80 ..][0..80];
                    @memcpy(out_row[0..64], w_buf[ri * 64 ..][0..64]);
                    if (sh.g_cols == 4) {
                        for (0..4) |g| {
                            const s_raw = std.mem.readInt(u16, s_buf[ri * 8 + g * 2 ..][0..2], .little);
                            const b_raw = std.mem.readInt(u16, b_buf[ri * 8 + g * 2 ..][0..2], .little);
                            std.mem.writeInt(u16, out_row[64 + g * 2 ..][0..2], q4PleSbToBf16(s_raw, sh.is_f16), .little);
                            std.mem.writeInt(u16, out_row[72 + g * 2 ..][0..2], q4PleSbToBf16(b_raw, sh.is_f16), .little);
                        }
                    } else {
                        // G64 (`g_cols == 2`): duplicate each 64-elem group scale/bias into two 32-elem slots.
                        for (0..2) |g2| {
                            const s_bf = q4PleSbToBf16(std.mem.readInt(u16, s_buf[ri * 4 + g2 * 2 ..][0..2], .little), sh.is_f16);
                            const b_bf = q4PleSbToBf16(std.mem.readInt(u16, b_buf[ri * 4 + g2 * 2 ..][0..2], .little), sh.is_f16);
                            std.mem.writeInt(u16, out_row[64 + (g2 * 2 + 0) * 2 ..][0..2], s_bf, .little);
                            std.mem.writeInt(u16, out_row[64 + (g2 * 2 + 1) * 2 ..][0..2], s_bf, .little);
                            std.mem.writeInt(u16, out_row[72 + (g2 * 2 + 0) * 2 ..][0..2], b_bf, .little);
                            std.mem.writeInt(u16, out_row[72 + (g2 * 2 + 1) * 2 ..][0..2], b_bf, .little);
                        }
                    }
                }
                dst_row += take;
                r0 += take;
            }
        }
        return .{ .table = t, .format = .q4_g32, .row_bytes = 80, .shard_count = n_shards, .total_rows = total_rows, .raw_bytes = total_bytes };
    }
    return null;
}

/// Loads either sharded MLX affine Q4-G32/G64 `...ngram_embedding.shards.0..K.{weight,scales,biases}`,
/// sharded `...ngram_embedding.shard_0..K.weight` (BF16/HINT4L/HINT4XL, concatenated contiguously in
/// shard order), or a single `...ple_embedding.weight`/`.weight_q` tensor wrapped as
/// `uint64 [pages, 512]` (4096 B/page). Returns `null` if no PLE table keys exist.
pub fn loadWrappedPleTableAny(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
) LoadTensorError!?WrappedPleResult {
    return loadWrappedPleTableAnyCached(arena, idx, null, layer_base);
}

pub fn loadWrappedPleTableAnyCached(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    layer_base: []const u8,
) LoadTensorError!?WrappedPleResult {
    // 0. Check MLX affine Q4-G32/G64 sharded or single PLE (`shards.{d}.{weight,scales,biases}` etc.)
    if (try loadOrPlanQuantizedPle(arena, idx, shards_opt, layer_base)) |q4_res| return q4_res;

    var kb: [384]u8 = undefined;

    // 1. Check sharded `ngram_embedding.shard_0.weight .. shard_K.weight`
    const s0_key = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_0.weight", .{layer_base}) catch return null;
    if (idx.get(s0_key)) |rec0| {
        if (rec0.entry.ndim != 2) return error.RankTooHigh;
        const det = try detectPleFormat(rec0.entry.dtype, rec0.entry.shape[1]);
        var total_bytes: u64 = 0;
        var total_rows: u64 = 0;
        var n_shards: u32 = 0;
        while (n_shards < 4096) : (n_shards += 1) {
            const sk = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer_base, n_shards }) catch break;
            const rec = idx.get(sk) orelse break;
            if (rec.entry.ndim != 2 or !std.mem.eql(u8, rec.entry.dtype, rec0.entry.dtype) or rec.entry.shape[1] != rec0.entry.shape[1]) {
                return error.ByteLengthMismatch;
            }
            total_bytes += rec.entry.byteLen();
            total_rows += rec.entry.shape[0];
        }
        const pages_i32 = try pleWrapPagesForBytes(total_bytes);
        const t = try arena.allocTensor(&.{ pages_i32, 512 }, .uint64);
        const dst_all = std.mem.sliceAsBytes(t.hostSlice(u64) orelse return error.HostSliceUnavailable);
        @memset(dst_all[@intCast(total_bytes)..], 0);
        var off: usize = 0;
        for (0..n_shards) |si| {
            const sk = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer_base, si }) catch unreachable;
            const rec = idx.get(sk).?;
            const len: usize = @intCast(rec.entry.byteLen());
            try readShardExact(shards_opt, idx, rec.shard_index, rec.file_offset, dst_all[off .. off + len]);
            off += len;
        }
        return .{ .table = t, .format = det.fmt, .row_bytes = det.row_bytes, .shard_count = n_shards, .total_rows = total_rows, .raw_bytes = total_bytes };
    }

    // 2. Fallback: single `ple_embedding.weight` or `ple_embedding.weight_q`
    for ([_][]const u8{ "weight", "weight_q" }) |sfx| {
        const k = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.{s}", .{ layer_base, sfx }) catch continue;
        if (idx.get(k)) |rec| {
            if (rec.entry.ndim != 2) return error.RankTooHigh;
            const det = try detectPleFormat(rec.entry.dtype, rec.entry.shape[1]);
            const t = try loadWrappedPleTableCached(arena, idx, shards_opt, k);
            return .{ .table = t, .format = det.fmt, .row_bytes = det.row_bytes, .shard_count = 1, .total_rows = rec.entry.shape[0], .raw_bytes = rec.entry.byteLen() };
        }
    }
    return null;
}

/// Metadata-only planner matching `loadWrappedPleTableAny` 1:1 with zero disk I/O and zero GPU allocation.
pub fn planWrappedPleTableAny(
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
) LoadTensorError!?WrappedPleResult {
    if (try loadOrPlanQuantizedPle(null, idx, null, layer_base)) |q4_res| return q4_res;

    var kb: [384]u8 = undefined;

    const s0_key = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_0.weight", .{layer_base}) catch return null;
    if (idx.get(s0_key)) |rec0| {
        if (rec0.entry.ndim != 2) return error.RankTooHigh;
        const det = try detectPleFormat(rec0.entry.dtype, rec0.entry.shape[1]);
        var total_bytes: u64 = 0;
        var total_rows: u64 = 0;
        var n_shards: u32 = 0;
        while (n_shards < 4096) : (n_shards += 1) {
            const sk = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer_base, n_shards }) catch break;
            const rec = idx.get(sk) orelse break;
            if (rec.entry.ndim != 2 or !std.mem.eql(u8, rec.entry.dtype, rec0.entry.dtype) or rec.entry.shape[1] != rec0.entry.shape[1]) {
                return error.ByteLengthMismatch;
            }
            total_bytes += rec.entry.byteLen();
            total_rows += rec.entry.shape[0];
        }
        const pages_i32 = try pleWrapPagesForBytes(total_bytes);
        const t = try qs.Tensor.initContiguous(null, 0, null, &.{ pages_i32, 512 }, .uint64);
        return .{ .table = t, .format = det.fmt, .row_bytes = det.row_bytes, .shard_count = n_shards, .total_rows = total_rows, .raw_bytes = total_bytes };
    }

    for ([_][]const u8{ "weight", "weight_q" }) |sfx| {
        const k = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.{s}", .{ layer_base, sfx }) catch continue;
        if (idx.get(k)) |rec| {
            if (rec.entry.ndim != 2) return error.RankTooHigh;
            const det = try detectPleFormat(rec.entry.dtype, rec.entry.shape[1]);
            const raw_len = rec.entry.byteLen();
            const pages_i32 = try pleWrapPagesForBytes(raw_len);
            const t = try qs.Tensor.initContiguous(null, 0, null, &.{ pages_i32, 512 }, .uint64);
            return .{ .table = t, .format = det.fmt, .row_bytes = det.row_bytes, .shard_count = 1, .total_rows = rec.entry.shape[0], .raw_bytes = raw_len };
        }
    }
    return null;
}

test "metal_weights: pleWrapPagesForBytes enforces 32 GiB u32 element cap (#68 item 6)" {
    const testing = std.testing;
    try testing.expectError(error.ByteLengthMismatch, pleWrapPagesForBytes(0));
    try testing.expectEqual(@as(i32, 1), try pleWrapPagesForBytes(1));
    try testing.expectEqual(@as(i32, 1), try pleWrapPagesForBytes(4096));
    try testing.expectEqual(@as(i32, 2), try pleWrapPagesForBytes(4097));

    // Exact 32 GiB u32 element cap: pages = maxInt(u32) / 512 = 8,388,607 -> 4,294,966,784 u64 elems <= maxInt(u32).
    const max_bytes: u64 = MAX_PLE_WRAP_PAGES * 4096;
    try testing.expectEqual(@as(i32, @intCast(MAX_PLE_WRAP_PAGES)), try pleWrapPagesForBytes(max_bytes));

    // One byte over requires 8,388,608 pages -> 4,294,967,296 u64 elems > maxInt(u32) -> DimOutOfRange.
    try testing.expectError(error.DimOutOfRange, pleWrapPagesForBytes(max_bytes + 1));
    try testing.expectError(error.DimOutOfRange, pleWrapPagesForBytes((@as(u64, std.math.maxInt(i32))) * 4096));
}

test "metal_weights: safetensors dtype mapping covers all Qwen4 dtypes fail-closed" {
    try std.testing.expectEqual(qs.DType.bfloat16, try safetensorsDTypeToQs("BF16"));
    try std.testing.expectEqual(qs.DType.float16, try safetensorsDTypeToQs("F16"));
    try std.testing.expectEqual(qs.DType.float32, try safetensorsDTypeToQs("F32"));
    try std.testing.expectEqual(qs.DType.int8, try safetensorsDTypeToQs("I8"));
    try std.testing.expectEqual(qs.DType.uint8, try safetensorsDTypeToQs("U8"));
    try std.testing.expectEqual(qs.DType.uint32, try safetensorsDTypeToQs("U32"));
    try std.testing.expectEqual(qs.DType.uint64, try safetensorsDTypeToQs("U64"));
    try std.testing.expectError(error.UnsupportedSafetensorsDType, safetensorsDTypeToQs("FP8_BOGUS"));
}

test "metal_weights: ShardFileCache opens each shard once across many positional reads (#72)" {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const hdr = "{\"x\":{\"dtype\":\"U8\",\"shape\":[4096],\"data_offsets\":[0,4096]}}";
    var file_bytes: [8 + hdr.len + 4096]u8 = undefined;
    std.mem.writeInt(u64, file_bytes[0..8], hdr.len, .little);
    @memcpy(file_bytes[8 .. 8 + hdr.len], hdr);
    const data_start: usize = 8 + hdr.len;
    for (0..4096) |i| file_bytes[data_start + i] = @truncate(i * 37 +% 13);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &file_bytes });

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir_path);
    var idx = try ckpt.indexCheckpointDir(testing.allocator, dir_path);
    defer idx.deinit();

    var cache = try ShardFileCache.init(testing.allocator, &idx);
    defer cache.deinit();

    var buf: [32]u8 = undefined;
    for (0..200) |iter| {
        const off: u64 = @intCast((iter * 19) % (file_bytes.len - buf.len));
        try cache.readExactAt(0, off, &buf);
        try testing.expectEqualSlices(u8, file_bytes[@intCast(off) ..][0..buf.len], &buf);
    }
    try testing.expectEqual(@as(usize, 1), cache.open_calls);
    // Out-of-bounds read fails closed with ShardReadFailed.
    try testing.expectError(error.ShardReadFailed, cache.readExactAt(0, file_bytes.len - 16, &buf));
    try testing.expectError(error.ShardOpenFailed, cache.readExactAt(1, 0, &buf));
}
