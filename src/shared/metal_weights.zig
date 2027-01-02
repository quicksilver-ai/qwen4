// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX SafeTensors -> Quicksilver Metal `qs.Tensor` weight loader for `quicksilver-ai/qwen4`.
//!
//! Streams raw tensor bytes directly from indexed SafeTensors shards into `qs.Arena`-backed
//! unified-memory `qs.Tensor` buffers with:
//!   - Strict fail-closed dtype & byte-length checks before any write
//!   - Automatic `uint64 [pages, 512]` wrapping for large resident PLE tables
//!     (single-owner limit in `routes/weights.zig`: `qs.Tensor.shape[0]: i32` pages of 4096 B)
//!   - Zero MLX dependency, zero intermediate heap copies of full shards.

const std = @import("std");
const qs = @import("quicksilver");
const ckpt = @import("checkpoint_loader.zig");
const pack_fs = @import("pack_fs.zig");
const wval = @import("../routes/weights.zig");
const config = @import("../config.zig");

/// Caller-owned stack buffer for load/plan refusal diagnostics (`#40`, `#127`).
/// Each load or plan call owns its own `Refusal` on the stack — zero thread-local or shared state.
pub const Refusal = struct {
    buf: [1024]u8 = @splat(0),
    len: usize = 0,

    pub fn slice(self: *const Refusal) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn setFmt(self: *Refusal, comptime fmt: []const u8, args: anytype) void {
        if (std.fmt.bufPrint(&self.buf, fmt, args)) |text| {
            self.len = text.len;
        } else |_| {
            @memcpy(self.buf[self.buf.len - 3 ..], "...");
            self.len = self.buf.len;
        }
    }

    pub fn setOpt(opt: ?*Refusal, comptime fmt: []const u8, args: anytype) void {
        if (opt) |r| r.setFmt(fmt, args);
    }

    /// Returns `err` of a loader. If the loader gave no reason, the text lists what the pack stores for `bases`.
    /// A base is the name of a matrix without `.weight`, or the full name of one tensor.
    pub fn refuseStored(opt: ?*Refusal, idx: *const ckpt.CheckpointIndex, bases: []const []const u8, err: anytype) @TypeOf(err) {
        if (opt) |r| if (r.len == 0) r.setFmt("{s}: {f}", .{ @errorName(err), StoredTensors{ .idx = idx, .bases = bases } });
        return err;
    }
};

/// Prints `a.q_proj (.weight U32 { 8, 4 }, .scales BF16 { 8, 1 }); a.k_proj (not in the pack)`.
const StoredTensors = struct {
    idx: *const ckpt.CheckpointIndex,
    bases: []const []const u8,

    pub fn format(self: StoredTensors, w: *std.Io.Writer) std.Io.Writer.Error!void {
        for (self.bases, 0..) |base, i| {
            try w.print("{s}{s} (", .{ if (i > 0) "; " else "", base });
            var found = false;
            for ([_][]const u8{ "", ".weight", ".weight_q", ".mscales", ".scales", ".biases" }) |suffix| {
                var buf: [384]u8 = undefined;
                const name = std.fmt.bufPrint(&buf, "{s}{s}", .{ base, suffix }) catch continue;
                const e = (self.idx.get(name) orelse continue).entry;
                try w.print("{s}{s}{s}{s} {any}", .{ if (found) ", " else "", suffix, if (suffix.len > 0) " " else "", e.dtype, e.shape[0..e.ndim] });
                found = true;
            }
            try w.writeAll(if (found) ")" else "not in the pack)");
        }
    }
};

pub const LoadTensorError = qs.Error || ckpt.ReadShardError || error{
    TensorNotFound,
    UnsupportedSafetensorsDType,
    InvalidPleNgramQuant,
    RankTooHigh,
    DimOutOfRange,
    ByteLengthMismatch,
    HostSliceUnavailable,
    OutOfMemory,
};

/// Refuses F16 affine scales or biases. The kernels read BF16, which would lose 3 bits.
pub fn refuseF16Scales(rec: ckpt.IndexedTensor, refusal_out: ?*Refusal) error{UnsupportedSafetensorsDType}!void {
    if (!std.mem.eql(u8, rec.entry.dtype, "F16")) return;
    Refusal.setOpt(refusal_out, "{s}: F16 scales and biases are not supported (BF16 would lose 3 bits); convert the pack to BF16", .{rec.entry.name});
    return error.UnsupportedSafetensorsDType;
}

/// Open-once shard file handle table for checkpoint weight loading (`qwen4#72`),
/// backed by `pack_fs.Shard` (`#44`). Lazily opens each referenced SafeTensors shard
/// at most once via `CheckpointIndex.openShard` and serves all subsequent reads via
/// positional `pread` (zero per-chunk `open`/`close` syscalls).
/// The owner calls `finish` after the last read, before it accepts the weights (#344).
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
        const shard = &self.shards[shard_index].?;
        shard.readAt(file_offset, dst) catch {
            try self.idx.requireUnchanged(shard_index, shard);
            return error.ShardReadFailed;
        };
    }

    /// Refuses the reads if a shard was rewritten in place since it was indexed. Once per shard and not
    /// per read, because a PLE table takes about a million reads.
    pub fn finish(self: *const ShardFileCache) ckpt.OpenShardError!void {
        for (self.shards, 0..) |*sh_opt, i| {
            if (sh_opt.*) |*sh| try self.idx.requireUnchanged(@intCast(i), sh);
        }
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
    return loadIndexedCached(arena, idx, shards_opt, idx.get(name) orelse return error.TensorNotFound);
}

/// `loadTensorCached` for a tensor that is already looked up, as those of the vision encoder are.
pub fn loadIndexedCached(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    rec: ckpt.IndexedTensor,
) LoadTensorError!qs.Tensor {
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

/// Single-owner maximum wrapped PLE page count and byte limit, delegated to `routes/weights.zig`
/// (protects `qs.Tensor.shape[0]: i32` = `2,147,483,647` pages of 4096 B = `8 TiB - 4 KiB`, `#127`).
pub const MAX_PLE_WRAP_PAGES: u64 = wval.MAX_PLE_WRAP_PAGES;
pub const MAX_PLE_WRAP_BYTES: u64 = wval.MAX_PLE_WRAP_BYTES;

/// Validates byte length and returns the `uint64 [pages, 512]` page count (`4096 B/page`),
/// failing closed with `error.DimOutOfRange` whenever `pages > MAX_PLE_WRAP_PAGES` (`qs.Tensor.shape[0]: i32`).
pub fn pleWrapPagesForBytes(raw_len: u64) LoadTensorError!i32 {
    return pleWrapPagesForBytesWithRefusal("ple_table", raw_len, null);
}

/// Like `pleWrapPagesForBytes`, recording a refusal naming `tensor_name`, its byte size, and the
/// single-owner `MAX_PLE_WRAP_BYTES` (`qs.Tensor.shape[0]: i32`) limit on failure (`#127`).
pub fn pleWrapPagesForBytesWithRefusal(
    tensor_name: []const u8,
    raw_len: u64,
    refusal_out: ?*Refusal,
) LoadTensorError!i32 {
    return wval.pleWrapPagesCeil(raw_len) catch |err| switch (err) {
        error.InvalidDimensions => {
            Refusal.setOpt(refusal_out, "PLE table '{s}' has invalid size 0 bytes", .{tensor_name});
            return error.ByteLengthMismatch;
        },
        error.PleTableExceedsPageIndexLimit => {
            Refusal.setOpt(
                refusal_out,
                "PLE table '{s}' ({d} bytes) exceeds maximum wrapped size of {d} bytes ({d} pages of {d} B, qs.Tensor.shape[0] i32 limit)",
                .{ tensor_name, raw_len, MAX_PLE_WRAP_BYTES, MAX_PLE_WRAP_PAGES, wval.PLE_WRAP_PAGE_BYTES },
            );
            return error.DimOutOfRange;
        },
        else => return error.DimOutOfRange,
    };
}

fn refusePleSizeOverflow(tensor_name: []const u8, refusal_out: ?*Refusal) LoadTensorError {
    Refusal.setOpt(
        refusal_out,
        "PLE table '{s}' byte size overflows u64 (limit: {d} bytes, {d} pages of {d} B, qs.Tensor.shape[0] i32 limit)",
        .{ tensor_name, MAX_PLE_WRAP_BYTES, MAX_PLE_WRAP_PAGES, wval.PLE_WRAP_PAGE_BYTES },
    );
    return error.DimOutOfRange;
}

/// Loads a resident PLE table tensor wrapped as `uint64 [pages, 512]` (`4096 B/page`).
pub fn loadWrappedPleTable(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
) LoadTensorError!qs.Tensor {
    return loadWrappedPleTableCachedWithRefusal(arena, idx, null, name, null);
}

pub fn loadWrappedPleTableCached(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    name: []const u8,
) LoadTensorError!qs.Tensor {
    return loadWrappedPleTableCachedWithRefusal(arena, idx, shards_opt, name, null);
}

pub fn loadWrappedPleTableCachedWithRefusal(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    name: []const u8,
    refusal_out: ?*Refusal,
) LoadTensorError!qs.Tensor {
    const rec = idx.get(name) orelse return error.TensorNotFound;
    const raw_len = rec.entry.byteLen();
    const pages_i32 = try pleWrapPagesForBytesWithRefusal(name, raw_len, refusal_out);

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
    hint4v2_s16d16 = 4,
};

pub const WrappedPleResult = struct {
    table: qs.Tensor,
    format: WrappedPleFormat,
    row_bytes: u64,
    shard_count: u32,
    total_rows: u64 = 0,
    raw_bytes: u64 = 0,
};

fn detectPleFormat(
    dtype: []const u8,
    shape1: u64,
    declared: config.PleNgramQuantFormat,
    allow_undeclared_u8: bool,
    refusal_out: ?*Refusal,
) LoadTensorError!struct { fmt: WrappedPleFormat, row_bytes: u64 } {
    if (std.mem.eql(u8, dtype, "BF16")) {
        if (declared != .unspecified) {
            Refusal.setOpt(refusal_out, "config.json ple_ngram_quant=\"{s}\" contradicts BF16 PLE table", .{declared.jsonName()});
            return error.InvalidPleNgramQuant;
        }
        if (shape1 == 0) return error.ByteLengthMismatch;
        return .{ .fmt = .bf16, .row_bytes = shape1 * 2 };
    }
    if (std.mem.eql(u8, dtype, "U8")) {
        switch (declared) {
            .unspecified => {
                if (!allow_undeclared_u8) {
                    Refusal.setOpt(
                        refusal_out,
                        "config.json: HINT4v2 pack requires explicit ple_ngram_quant for U8 PLE table ({d} B/row)",
                        .{shape1},
                    );
                    return error.InvalidPleNgramQuant;
                }
                if (shape1 == 72) return .{ .fmt = .hint4l_g16, .row_bytes = 72 };
                if (shape1 == 76) return .{ .fmt = .hint4xl_g16_m8, .row_bytes = 76 };
                return error.ByteLengthMismatch;
            },
            .hint4l_g16 => {
                if (shape1 != 72) {
                    Refusal.setOpt(refusal_out, "config.json ple_ngram_quant=\"{s}\" expects 72 B/row, found {d}", .{ declared.jsonName(), shape1 });
                    return error.InvalidPleNgramQuant;
                }
                return .{ .fmt = .hint4l_g16, .row_bytes = 72 };
            },
            .hint4xl_g16_m8 => {
                if (shape1 != 76) {
                    Refusal.setOpt(refusal_out, "config.json ple_ngram_quant=\"{s}\" expects 76 B/row, found {d}", .{ declared.jsonName(), shape1 });
                    return error.InvalidPleNgramQuant;
                }
                return .{ .fmt = .hint4xl_g16_m8, .row_bytes = 76 };
            },
            .hint4v2_s16d16 => {
                if (shape1 != 76) {
                    Refusal.setOpt(refusal_out, "config.json ple_ngram_quant=\"{s}\" expects 76 B/row, found {d}", .{ declared.jsonName(), shape1 });
                    return error.InvalidPleNgramQuant;
                }
                return .{ .fmt = .hint4v2_s16d16, .row_bytes = 76 };
            },
        }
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

const MAX_PLE_PARTS: u32 = 4096;

/// Refuses a PLE table that does not end after its first `n_parts` parts: the next part has another
/// type, or it is missing and a later one exists. The table would otherwise load with too few rows.
fn requireLastPlePart(
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    kind: PleQ4Kind,
    n_parts: u32,
    refusal_out: ?*Refusal,
) LoadTensorError!void {
    if (kind == .single) return;
    var next_buf: [384]u8 = undefined;
    const next = formatPleQ4Key(&next_buf, layer_base, kind, n_parts, "weight") orelse return;
    if (idx.get(next)) |rec| {
        Refusal.setOpt(refusal_out, "{s}: type {s} does not fit this PLE table", .{ next, rec.entry.dtype });
        return error.UnsupportedSafetensorsDType;
    }
    var later_buf: [384]u8 = undefined;
    for (n_parts + 1..MAX_PLE_PARTS) |i| {
        const later = formatPleQ4Key(&later_buf, layer_base, kind, @intCast(i), "weight") orelse return;
        if (idx.get(later) == null) continue;
        Refusal.setOpt(refusal_out, "{s}: missing, but part {d} of the PLE table exists", .{ next, i });
        return error.TensorNotFound;
    }
}

/// Refuses a table of `kind` whose part 0 is missing or, for the names only MLX affine packs use, of
/// another type. Call it when part 0 is not MLX affine.
fn requireNoPlePart(idx: *const ckpt.CheckpointIndex, layer_base: []const u8, kind: PleQ4Kind, refusal_out: ?*Refusal) LoadTensorError!void {
    var buf: [384]u8 = undefined;
    const first = formatPleQ4Key(&buf, layer_base, kind, 0, "weight") orelse return;
    if (kind == .shard_under and idx.get(first) != null) return;
    try requireLastPlePart(idx, layer_base, kind, 0, refusal_out);
}

const PlePartsTotal = struct { parts: u32, rows: u64, bytes: u64 };

/// Counts the parts `ngram_embedding.shard_0.weight ..` of a table that is not MLX affine.
fn countPleParts(
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    first: ckpt.IndexedTensor,
    refusal_out: ?*Refusal,
) LoadTensorError!PlePartsTotal {
    var buf: [384]u8 = undefined;
    var total: PlePartsTotal = .{ .parts = 0, .rows = 0, .bytes = 0 };
    while (total.parts < MAX_PLE_PARTS) : (total.parts += 1) {
        const name = formatPleQ4Key(&buf, layer_base, .shard_under, total.parts, "weight") orelse break;
        const rec = idx.get(name) orelse break;
        if (rec.entry.ndim != 2 or !std.mem.eql(u8, rec.entry.dtype, first.entry.dtype) or rec.entry.shape[1] != first.entry.shape[1]) {
            Refusal.setOpt(refusal_out, "{s}: type or row width differs from part 0", .{name});
            return error.ByteLengthMismatch;
        }
        if (rec.entry.shape[0] == 0) {
            Refusal.setOpt(refusal_out, "{s}: this part of the PLE table has 0 rows", .{name});
            return error.ByteLengthMismatch;
        }
        total.bytes = std.math.add(u64, total.bytes, rec.entry.byteLen()) catch return refusePleSizeOverflow(name, refusal_out);
        total.rows += rec.entry.shape[0];
    }
    try requireLastPlePart(idx, layer_base, .shard_under, total.parts, refusal_out);
    return total;
}

fn validatePleQ4Shard(
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    kind: PleQ4Kind,
    shard_idx: u32,
    refusal_out: ?*Refusal,
) LoadTensorError!?struct {
    w: ckpt.IndexedTensor,
    s: ckpt.IndexedTensor,
    b: ckpt.IndexedTensor,
    rows: u64,
    g_cols: u64,
} {
    var wb: [384]u8 = undefined;
    var sb: [384]u8 = undefined;
    var bb: [384]u8 = undefined;
    const wk = formatPleQ4Key(&wb, layer_base, kind, shard_idx, "weight") orelse return null;
    const w_rec = idx.get(wk) orelse return null;
    if (!std.mem.eql(u8, w_rec.entry.dtype, "U32")) return null;
    const part: []const []const u8 = &.{wk[0 .. wk.len - ".weight".len]};
    const sk = formatPleQ4Key(&sb, layer_base, kind, shard_idx, "scales") orelse return error.TensorNotFound;
    const bk = formatPleQ4Key(&bb, layer_base, kind, shard_idx, "biases") orelse return error.TensorNotFound;
    const s_rec = idx.get(sk) orelse return Refusal.refuseStored(refusal_out, idx, part, error.TensorNotFound);
    const b_rec = idx.get(bk) orelse return Refusal.refuseStored(refusal_out, idx, part, error.TensorNotFound);
    if (w_rec.entry.ndim != 2 or s_rec.entry.ndim != 2 or b_rec.entry.ndim != 2) return Refusal.refuseStored(refusal_out, idx, part, error.RankTooHigh);
    const rows = w_rec.entry.shape[0];
    const g_cols = s_rec.entry.shape[1];
    if (w_rec.entry.shape[1] != 16 or // dim=128 -> 16 u32/row (64 B)
        rows == 0 or s_rec.entry.shape[0] != rows or b_rec.entry.shape[0] != rows or
        (g_cols != 4 and g_cols != 2) or b_rec.entry.shape[1] != g_cols)
    {
        return Refusal.refuseStored(refusal_out, idx, part, error.ByteLengthMismatch);
    }
    for ([_]ckpt.IndexedTensor{ s_rec, b_rec }) |rec| {
        try refuseF16Scales(rec, refusal_out);
        if (!std.mem.eql(u8, rec.entry.dtype, "BF16")) return Refusal.refuseStored(refusal_out, idx, part, error.UnsupportedSafetensorsDType);
    }
    return .{ .w = w_rec, .s = s_rec, .b = b_rec, .rows = rows, .g_cols = g_cols };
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
    return collectPleDiskLayoutForFormat(allocator, idx, layer_base, .unspecified);
}

pub fn collectPleDiskLayoutForFormat(
    allocator: std.mem.Allocator,
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    declared: config.PleNgramQuantFormat,
) (LoadTensorError || error{OutOfMemory})!?PleDiskLayout {
    return collectPleDiskLayoutWithPolicy(allocator, idx, layer_base, declared, true);
}

pub fn collectPleDiskLayoutForConfig(
    allocator: std.mem.Allocator,
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    cfg: config.Config,
) (LoadTensorError || error{OutOfMemory})!?PleDiskLayout {
    return collectPleDiskLayoutWithPolicy(allocator, idx, layer_base, cfg.ple_ngram_quant, !cfg.hint8.expert_format.isHintV2());
}

fn collectPleDiskLayoutWithPolicy(
    allocator: std.mem.Allocator,
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    declared: config.PleNgramQuantFormat,
    allow_undeclared_u8: bool,
) (LoadTensorError || error{OutOfMemory})!?PleDiskLayout {
    // 0. MLX affine Q4-G32/G64 (`shards.{d}`, `shard_{d}`, or single)
    const kinds = [_]PleQ4Kind{ .shards_dot, .shard_under, .single };
    for (kinds) |kind| {
        const sh0 = (try validatePleQ4Shard(idx, layer_base, kind, 0, null)) orelse {
            try requireNoPlePart(idx, layer_base, kind, null);
            continue;
        };
        if (declared != .unspecified) return error.InvalidPleNgramQuant;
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
        });
        cur_row += sh0.rows;
        if (kind != .single) {
            var si: u32 = 1;
            while (si < 4096) : (si += 1) {
                const sh = (try validatePleQ4Shard(idx, layer_base, kind, si, null)) orelse break;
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
                });
                cur_row += sh.rows;
            }
            try requireLastPlePart(idx, layer_base, kind, si, null);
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
        const det = try detectPleFormat(rec0.entry.dtype, rec0.entry.shape[1], declared, allow_undeclared_u8, null);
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
        try requireLastPlePart(idx, layer_base, .shard_under, si, null);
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
            const det = try detectPleFormat(rec.entry.dtype, rec.entry.shape[1], declared, allow_undeclared_u8, null);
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
    refusal_out: ?*Refusal,
) LoadTensorError!?WrappedPleResult {
    const kinds = [_]PleQ4Kind{ .shards_dot, .shard_under, .single };
    for (kinds) |kind| {
        const sh0 = (try validatePleQ4Shard(idx, layer_base, kind, 0, refusal_out)) orelse {
            try requireNoPlePart(idx, layer_base, kind, refusal_out);
            continue;
        };
        var name_buf: [384]u8 = undefined;
        const tensor_label = formatPleQ4Key(&name_buf, layer_base, kind, 0, "weight") orelse layer_base;
        var total_rows: u64 = sh0.rows;
        var n_shards: u32 = 1;
        if (kind != .single) {
            while (n_shards < 4096) : (n_shards += 1) {
                const sh = (try validatePleQ4Shard(idx, layer_base, kind, n_shards, refusal_out)) orelse break;
                total_rows = std.math.add(u64, total_rows, sh.rows) catch return refusePleSizeOverflow(tensor_label, refusal_out);
            }
            try requireLastPlePart(idx, layer_base, kind, n_shards, refusal_out);
        }
        const total_bytes: u64 = std.math.mul(u64, total_rows, 80) catch return refusePleSizeOverflow(tensor_label, refusal_out);
        const pages_i32 = try pleWrapPagesForBytesWithRefusal(tensor_label, total_bytes, refusal_out);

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
            const sh = (try validatePleQ4Shard(idx, layer_base, kind, @intCast(si), refusal_out)).?;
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
                        @memcpy(out_row[64..72], s_buf[ri * 8 ..][0..8]);
                        @memcpy(out_row[72..80], b_buf[ri * 8 ..][0..8]);
                    } else {
                        // G64 (`g_cols == 2`): duplicate each 64-elem group scale/bias into two 32-elem slots.
                        for (0..2) |g2| {
                            const s_bf = std.mem.readInt(u16, s_buf[ri * 4 + g2 * 2 ..][0..2], .little);
                            const b_bf = std.mem.readInt(u16, b_buf[ri * 4 + g2 * 2 ..][0..2], .little);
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
        if (local_cache) |*cache| try cache.finish();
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
    return loadWrappedPleTableAnyCachedWithRefusal(arena, idx, null, layer_base, null);
}

pub fn loadWrappedPleTableAnyWithRefusal(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    refusal_out: ?*Refusal,
) LoadTensorError!?WrappedPleResult {
    return loadWrappedPleTableAnyCachedWithRefusal(arena, idx, null, layer_base, refusal_out);
}

pub fn loadWrappedPleTableAnyCached(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    layer_base: []const u8,
) LoadTensorError!?WrappedPleResult {
    return loadWrappedPleTableAnyCachedWithRefusal(arena, idx, shards_opt, layer_base, null);
}

pub fn loadWrappedPleTableAnyCachedWithRefusal(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    layer_base: []const u8,
    refusal_out: ?*Refusal,
) LoadTensorError!?WrappedPleResult {
    return loadWrappedPleTableAnyCachedWithFormat(arena, idx, shards_opt, layer_base, .unspecified, refusal_out);
}

pub fn loadWrappedPleTableAnyWithFormat(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    declared: config.PleNgramQuantFormat,
    refusal_out: ?*Refusal,
) LoadTensorError!?WrappedPleResult {
    return loadWrappedPleTableAnyCachedWithPolicy(arena, idx, null, layer_base, declared, true, refusal_out);
}

pub fn loadWrappedPleTableAnyForConfig(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    cfg: config.Config,
    refusal_out: ?*Refusal,
) LoadTensorError!?WrappedPleResult {
    return loadWrappedPleTableAnyCachedWithPolicy(arena, idx, null, layer_base, cfg.ple_ngram_quant, !cfg.hint8.expert_format.isHintV2(), refusal_out);
}

pub fn loadWrappedPleTableAnyCachedWithFormat(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    layer_base: []const u8,
    declared: config.PleNgramQuantFormat,
    refusal_out: ?*Refusal,
) LoadTensorError!?WrappedPleResult {
    return loadWrappedPleTableAnyCachedWithPolicy(arena, idx, shards_opt, layer_base, declared, true, refusal_out);
}

pub fn loadWrappedPleTableAnyCachedForConfig(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    layer_base: []const u8,
    cfg: config.Config,
    refusal_out: ?*Refusal,
) LoadTensorError!?WrappedPleResult {
    return loadWrappedPleTableAnyCachedWithPolicy(arena, idx, shards_opt, layer_base, cfg.ple_ngram_quant, !cfg.hint8.expert_format.isHintV2(), refusal_out);
}

fn loadWrappedPleTableAnyCachedWithPolicy(
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    shards_opt: ?*ShardFileCache,
    layer_base: []const u8,
    declared: config.PleNgramQuantFormat,
    allow_undeclared_u8: bool,
    refusal_out: ?*Refusal,
) LoadTensorError!?WrappedPleResult {
    // 0. Check MLX affine Q4-G32/G64 sharded or single PLE (`shards.{d}.{weight,scales,biases}` etc.)
    if (try loadOrPlanQuantizedPle(arena, idx, shards_opt, layer_base, refusal_out)) |q4_res| {
        if (declared != .unspecified) {
            Refusal.setOpt(refusal_out, "config.json ple_ngram_quant=\"{s}\" contradicts Q4-G32 PLE table", .{declared.jsonName()});
            return error.InvalidPleNgramQuant;
        }
        return q4_res;
    }

    var kb: [384]u8 = undefined;
    var s0_buf: [384]u8 = undefined;

    // 1. Check sharded `ngram_embedding.shard_0.weight .. shard_K.weight`
    const s0_key = std.fmt.bufPrint(&s0_buf, "{s}.ple.ple_embedding.ngram_embedding.shard_0.weight", .{layer_base}) catch return null;
    if (idx.get(s0_key)) |rec0| {
        if (rec0.entry.ndim != 2) return error.RankTooHigh;
        const det = try detectPleFormat(rec0.entry.dtype, rec0.entry.shape[1], declared, allow_undeclared_u8, refusal_out);
        const total = try countPleParts(idx, layer_base, rec0, refusal_out);
        const pages_i32 = try pleWrapPagesForBytesWithRefusal(s0_key, total.bytes, refusal_out);
        const t = try arena.allocTensor(&.{ pages_i32, 512 }, .uint64);
        const dst_all = std.mem.sliceAsBytes(t.hostSlice(u64) orelse return error.HostSliceUnavailable);
        @memset(dst_all[@intCast(total.bytes)..], 0);
        var off: usize = 0;
        for (0..total.parts) |si| {
            const sk = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer_base, si }) catch unreachable;
            const rec = idx.get(sk).?;
            const len: usize = @intCast(rec.entry.byteLen());
            try readShardExact(shards_opt, idx, rec.shard_index, rec.file_offset, dst_all[off .. off + len]);
            off += len;
        }
        return .{ .table = t, .format = det.fmt, .row_bytes = det.row_bytes, .shard_count = total.parts, .total_rows = total.rows, .raw_bytes = total.bytes };
    }

    // 2. Fallback: single `ple_embedding.weight` or `ple_embedding.weight_q`
    for ([_][]const u8{ "weight", "weight_q" }) |sfx| {
        const k = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.{s}", .{ layer_base, sfx }) catch continue;
        if (idx.get(k)) |rec| {
            if (rec.entry.ndim != 2) return error.RankTooHigh;
            const det = try detectPleFormat(rec.entry.dtype, rec.entry.shape[1], declared, allow_undeclared_u8, refusal_out);
            const t = try loadWrappedPleTableCachedWithRefusal(arena, idx, shards_opt, k, refusal_out);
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
    return planWrappedPleTableAnyWithPolicy(idx, layer_base, .unspecified, true, null);
}

pub fn planWrappedPleTableAnyWithRefusal(
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    refusal_out: ?*Refusal,
) LoadTensorError!?WrappedPleResult {
    return planWrappedPleTableAnyWithPolicy(idx, layer_base, .unspecified, true, refusal_out);
}

pub fn planWrappedPleTableAnyWithFormat(
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    declared: config.PleNgramQuantFormat,
    refusal_out: ?*Refusal,
) LoadTensorError!?WrappedPleResult {
    return planWrappedPleTableAnyWithPolicy(idx, layer_base, declared, true, refusal_out);
}

pub fn planWrappedPleTableAnyForConfig(
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    cfg: config.Config,
    refusal_out: ?*Refusal,
) LoadTensorError!?WrappedPleResult {
    return planWrappedPleTableAnyWithPolicy(idx, layer_base, cfg.ple_ngram_quant, !cfg.hint8.expert_format.isHintV2(), refusal_out);
}

fn planWrappedPleTableAnyWithPolicy(
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    declared: config.PleNgramQuantFormat,
    allow_undeclared_u8: bool,
    refusal_out: ?*Refusal,
) LoadTensorError!?WrappedPleResult {
    if (try loadOrPlanQuantizedPle(null, idx, null, layer_base, refusal_out)) |q4_res| {
        if (declared != .unspecified) {
            Refusal.setOpt(refusal_out, "config.json ple_ngram_quant=\"{s}\" contradicts Q4-G32 PLE table", .{declared.jsonName()});
            return error.InvalidPleNgramQuant;
        }
        return q4_res;
    }

    var kb: [384]u8 = undefined;
    var s0_buf: [384]u8 = undefined;

    const s0_key = std.fmt.bufPrint(&s0_buf, "{s}.ple.ple_embedding.ngram_embedding.shard_0.weight", .{layer_base}) catch return null;
    if (idx.get(s0_key)) |rec0| {
        if (rec0.entry.ndim != 2) return Refusal.refuseStored(refusal_out, idx, &.{s0_key}, error.RankTooHigh);
        const det = detectPleFormat(rec0.entry.dtype, rec0.entry.shape[1], declared, allow_undeclared_u8, refusal_out) catch |err|
            return Refusal.refuseStored(refusal_out, idx, &.{s0_key}, err);
        const total = try countPleParts(idx, layer_base, rec0, refusal_out);
        const pages_i32 = try pleWrapPagesForBytesWithRefusal(s0_key, total.bytes, refusal_out);
        const t = try qs.Tensor.initContiguous(null, 0, null, &.{ pages_i32, 512 }, .uint64);
        return .{ .table = t, .format = det.fmt, .row_bytes = det.row_bytes, .shard_count = total.parts, .total_rows = total.rows, .raw_bytes = total.bytes };
    }

    for ([_][]const u8{ "weight", "weight_q" }) |sfx| {
        const k = std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.{s}", .{ layer_base, sfx }) catch continue;
        if (idx.get(k)) |rec| {
            if (rec.entry.ndim != 2) return Refusal.refuseStored(refusal_out, idx, &.{k}, error.RankTooHigh);
            const det = detectPleFormat(rec.entry.dtype, rec.entry.shape[1], declared, allow_undeclared_u8, refusal_out) catch |err|
                return Refusal.refuseStored(refusal_out, idx, &.{k}, err);
            const raw_len = rec.entry.byteLen();
            const pages_i32 = try pleWrapPagesForBytesWithRefusal(k, raw_len, refusal_out);
            const t = try qs.Tensor.initContiguous(null, 0, null, &.{ pages_i32, 512 }, .uint64);
            return .{ .table = t, .format = det.fmt, .row_bytes = det.row_bytes, .shard_count = 1, .total_rows = rec.entry.shape[0], .raw_bytes = raw_len };
        }
    }
    return null;
}

test "metal_weights: pleWrapPagesForBytes uses single-owner i32 page limit and names tensor/size/limit on refusal (#127)" {
    const testing = std.testing;
    try testing.expectEqual(wval.MAX_PLE_WRAP_PAGES, MAX_PLE_WRAP_PAGES);
    try testing.expectEqual(@as(u64, std.math.maxInt(i32)), MAX_PLE_WRAP_PAGES);
    try testing.expectError(error.ByteLengthMismatch, pleWrapPagesForBytes(0));
    try testing.expectEqual(@as(i32, 1), try pleWrapPagesForBytes(1));
    try testing.expectEqual(@as(i32, 1), try pleWrapPagesForBytes(4096));
    try testing.expectEqual(@as(i32, 2), try pleWrapPagesForBytes(4097));

    // Real HINT8 BF16 PLE table: 160,003,584 rows x 256 B = 40,960,917,504 B (38.15 GiB) -> 10,000,224 pages.
    const hint8_bytes: u64 = 160_003_584 * 256;
    try testing.expectEqual(@as(i32, 10_000_224), try pleWrapPagesForBytes(hint8_bytes));

    // Exact qs.Tensor.shape[0]: i32 limit: maxInt(i32) pages = 8,796,093,018,112 B (8 TiB - 4 KiB).
    try testing.expectEqual(@as(i32, @intCast(MAX_PLE_WRAP_PAGES)), try pleWrapPagesForBytes(MAX_PLE_WRAP_BYTES));

    // One byte over requires maxInt(i32) + 1 pages -> DimOutOfRange with tensor, size, and limit named.
    var refusal: Refusal = .{};
    const over_bytes = MAX_PLE_WRAP_BYTES + 1;
    try testing.expectError(
        error.DimOutOfRange,
        pleWrapPagesForBytesWithRefusal("model.layers.1.ple.ple_embedding.weight", over_bytes, &refusal),
    );
    const msg = refusal.slice();
    try testing.expect(std.mem.indexOf(u8, msg, "model.layers.1.ple.ple_embedding.weight") != null);
    try testing.expect(std.mem.indexOf(u8, msg, "8796093018113") != null);
    try testing.expect(std.mem.indexOf(u8, msg, "8796093018112") != null);
    try testing.expect(std.mem.indexOf(u8, msg, "qs.Tensor.shape[0]") != null);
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
    try cache.finish();
}

test "metal_weights (#327-polish): Refusal.setFmt marks >1024-byte truncation with trailing ..." {
    const testing = std.testing;
    var long_path: [1024]u8 = undefined;
    @memset(&long_path, 'a');
    var r: Refusal = .{};
    r.setFmt("PLE table folder '{s}' cannot be opened: NotFound", .{long_path});
    try testing.expectEqual(@as(usize, r.buf.len), r.slice().len);
    try testing.expect(std.mem.endsWith(u8, r.slice(), "..."));
}
