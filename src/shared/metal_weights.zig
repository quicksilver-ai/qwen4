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
