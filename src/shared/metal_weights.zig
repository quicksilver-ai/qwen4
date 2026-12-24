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

pub const LoadTensorError = qs.Error || error{
    TensorNotFound,
    UnsupportedSafetensorsDType,
    RankTooHigh,
    DimOutOfRange,
    ByteLengthMismatch,
    ShardOpenFailed,
    ShardReadFailed,
    HostSliceUnavailable,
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

fn readExactAt(io: std.Io, path: []const u8, file_offset: u64, dst: []u8) LoadTensorError!void {
    const cwd = std.Io.Dir.cwd();
    const f = cwd.openFile(io, path, .{}) catch return error.ShardOpenFailed;
    defer f.close(io);
    var rdr = f.reader(io, &.{});
    rdr.seekTo(file_offset) catch return error.ShardReadFailed;
    rdr.interface.readSliceAll(dst) catch return error.ShardReadFailed;
}

/// Loads one named tensor from `idx` directly into a `qs.Arena`-backed Metal `qs.Tensor`.
pub fn loadTensor(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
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

    const io = std.Io.Threaded.global_single_threaded.io();
    try readExactAt(io, idx.shard_paths[rec.shard_index], rec.file_offset, dst_bytes);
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

    const io = std.Io.Threaded.global_single_threaded.io();
    try readExactAt(io, idx.shard_paths[rec.shard_index], rec.file_offset, dst_bytes);
}

/// Loads a large PLE table tensor (up to 32 GiB) wrapped as `uint64 [pages, 512]` (4096 B/page)
/// so it stays strictly below Quicksilver's `maxInt(u32)` element index cap.
pub fn loadWrappedPleTable(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
) LoadTensorError!qs.Tensor {
    const rec = idx.get(name) orelse return error.TensorNotFound;
    const raw_len = rec.entry.byteLen();
    if (raw_len == 0) return error.ByteLengthMismatch;
    const pages_u64 = (raw_len + 4095) / 4096;
    if (pages_u64 > std.math.maxInt(i32)) return error.DimOutOfRange;

    const t = try arena.allocTensor(&.{ @as(i32, @intCast(pages_u64)), 512 }, .uint64);
    const dst_all = std.mem.sliceAsBytes(t.hostSlice(u64) orelse return error.HostSliceUnavailable);
    @memset(dst_all[@intCast(raw_len)..], 0);

    const io = std.Io.Threaded.global_single_threaded.io();
    try readExactAt(io, idx.shard_paths[rec.shard_index], rec.file_offset, dst_all[0..@intCast(raw_len)]);
    return t;
}

pub const WrappedPleFormat = enum(u8) {
    bf16 = 0,
    hint4l_g16 = 1,
    hint4xl_g16_m8 = 2,
};

pub const WrappedPleResult = struct {
    table: qs.Tensor,
    format: WrappedPleFormat,
    row_bytes: u64,
    shard_count: u32,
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

/// Loads either sharded `...ple_embedding.ngram_embedding.shard_0..K.weight` (concatenated
/// contiguously in shard order) or a single `...ple_embedding.weight`/`.weight_q` tensor
/// wrapped as `uint64 [pages, 512]` (4096 B/page). Returns `null` if no PLE table keys exist.
pub fn loadWrappedPleTableAny(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
) LoadTensorError!?WrappedPleResult {
    var kb: [384]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();

    // 1. Check sharded `ngram_embedding.shard_0.weight .. shard_K.weight`
    const s0_key = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_0.weight", .{layer_base}) catch return null;
    if (idx.get(s0_key)) |rec0| {
        if (rec0.entry.ndim != 2) return error.RankTooHigh;
        const det = try detectPleFormat(rec0.entry.dtype, rec0.entry.shape[1]);
        var total_bytes: u64 = 0;
        var n_shards: u32 = 0;
        while (n_shards < 4096) : (n_shards += 1) {
            const sk = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer_base, n_shards }) catch break;
            const rec = idx.get(sk) orelse break;
            if (rec.entry.ndim != 2 or !std.mem.eql(u8, rec.entry.dtype, rec0.entry.dtype) or rec.entry.shape[1] != rec0.entry.shape[1]) {
                return error.ByteLengthMismatch;
            }
            total_bytes += rec.entry.byteLen();
        }
        if (total_bytes == 0) return error.ByteLengthMismatch;
        const pages_u64 = (total_bytes + 4095) / 4096;
        if (pages_u64 > std.math.maxInt(i32)) return error.DimOutOfRange;
        const t = try arena.allocTensor(&.{ @as(i32, @intCast(pages_u64)), 512 }, .uint64);
        const dst_all = std.mem.sliceAsBytes(t.hostSlice(u64) orelse return error.HostSliceUnavailable);
        @memset(dst_all[@intCast(total_bytes)..], 0);
        var off: usize = 0;
        for (0..n_shards) |si| {
            const sk = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer_base, si }) catch unreachable;
            const rec = idx.get(sk).?;
            const len: usize = @intCast(rec.entry.byteLen());
            try readExactAt(io, idx.shard_paths[rec.shard_index], rec.file_offset, dst_all[off .. off + len]);
            off += len;
        }
        return .{ .table = t, .format = det.fmt, .row_bytes = det.row_bytes, .shard_count = n_shards };
    }

    // 2. Fallback: single `ple_embedding.weight` or `ple_embedding.weight_q`
    for ([_][]const u8{ "weight", "weight_q" }) |sfx| {
        const k = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.{s}", .{ layer_base, sfx }) catch continue;
        if (idx.get(k)) |rec| {
            if (rec.entry.ndim != 2) return error.RankTooHigh;
            const det = try detectPleFormat(rec.entry.dtype, rec.entry.shape[1]);
            const t = try loadWrappedPleTable(arena, idx, k);
            return .{ .table = t, .format = det.fmt, .row_bytes = det.row_bytes, .shard_count = 1 };
        }
    }
    return null;
}

/// Metadata-only planner matching `loadWrappedPleTableAny` 1:1 with zero disk I/O and zero GPU allocation.
pub fn planWrappedPleTableAny(
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
) LoadTensorError!?WrappedPleResult {
    var kb: [384]u8 = undefined;

    const s0_key = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_0.weight", .{layer_base}) catch return null;
    if (idx.get(s0_key)) |rec0| {
        if (rec0.entry.ndim != 2) return error.RankTooHigh;
        const det = try detectPleFormat(rec0.entry.dtype, rec0.entry.shape[1]);
        var total_bytes: u64 = 0;
        var n_shards: u32 = 0;
        while (n_shards < 4096) : (n_shards += 1) {
            const sk = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer_base, n_shards }) catch break;
            const rec = idx.get(sk) orelse break;
            if (rec.entry.ndim != 2 or !std.mem.eql(u8, rec.entry.dtype, rec0.entry.dtype) or rec.entry.shape[1] != rec0.entry.shape[1]) {
                return error.ByteLengthMismatch;
            }
            total_bytes += rec.entry.byteLen();
        }
        if (total_bytes == 0) return error.ByteLengthMismatch;
        const pages_u64 = (total_bytes + 4095) / 4096;
        if (pages_u64 > std.math.maxInt(i32)) return error.DimOutOfRange;
        const t = try qs.Tensor.initContiguous(null, 0, null, &.{ @as(i32, @intCast(pages_u64)), 512 }, .uint64);
        return .{ .table = t, .format = det.fmt, .row_bytes = det.row_bytes, .shard_count = n_shards };
    }

    for ([_][]const u8{ "weight", "weight_q" }) |sfx| {
        const k = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.{s}", .{ layer_base, sfx }) catch continue;
        if (idx.get(k)) |rec| {
            if (rec.entry.ndim != 2) return error.RankTooHigh;
            const det = try detectPleFormat(rec.entry.dtype, rec.entry.shape[1]);
            const raw_len = rec.entry.byteLen();
            if (raw_len == 0) return error.ByteLengthMismatch;
            const pages_u64 = (raw_len + 4095) / 4096;
            if (pages_u64 > std.math.maxInt(i32)) return error.DimOutOfRange;
            const t = try qs.Tensor.initContiguous(null, 0, null, &.{ @as(i32, @intCast(pages_u64)), 512 }, .uint64);
            return .{ .table = t, .format = det.fmt, .row_bytes = det.row_bytes, .shard_count = 1 };
        }
    }
    return null;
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
