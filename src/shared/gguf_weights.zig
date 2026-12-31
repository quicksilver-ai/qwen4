// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX Multi-Shard GGUF v2/v3 Parser & Lossless Qwen4 Tensor Indexer (`routes/rdna`).
//!
//! Reads one or more `.gguf` shards in a checkpoint directory (trunk + optional PLE shard +
//! optional DFlash-2 drafter shard), parses GGUF metadata & tensor descriptors without
//! loading tensor payloads, validates every required Qwen4 weight tensor shape & GGML type
//! fail-closed, and keeps all weights in their native lossless quant format (`Q4_0`, `Q8_0`,
//! `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL`, `BF16`, `F16`, `F32`) with zero lossy repacking.
//!
//! Tensor naming matches `ROCm/plasm` `gguf_qwen4.asm` / upstream llama.cpp Qwen4 GGUF layout.

const std = @import("std");
const Allocator = std.mem.Allocator;
const config = @import("../config.zig");
const rdna_plan = @import("../routes/rdna/plan.zig");
const pack_fs = @import("pack_fs.zig");
const ple_hash = @import("ple_hash.zig");

pub const GGUF_MAGIC: [4]u8 = .{ 'G', 'G', 'U', 'F' };
pub const DEFAULT_ALIGNMENT: u64 = 32;
pub const MAX_HEADER_BYTES: usize = 128 * 1024 * 1024;
pub const MAX_TENSORS_PER_SHARD: u64 = 65_536;
pub const MAX_KV_ENTRIES: u64 = 65_536;

/// GGML tensor quantization / scalar type IDs (upstream ggml.h / llama.cpp).
pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,

    pub fn fromU32(raw: u32) ?GgmlType {
        return std.enums.fromInt(GgmlType, raw);
    }

    pub fn blockSize(self: GgmlType) u64 {
        return switch (self) {
            .f32, .f16, .bf16, .i8, .i16, .i32, .i64, .f64 => 1,
            .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q8_1, .iq4_nl => 32,
            .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .q8_k, .iq2_xxs, .iq2_xs, .iq3_xxs, .iq1_s, .iq3_s, .iq2_s, .iq4_xs, .iq1_m => 256,
        };
    }

    pub fn blockBytes(self: GgmlType) u64 {
        return switch (self) {
            .i8 => 1,
            .f16, .bf16, .i16 => 2,
            .f32, .i32 => 4,
            .f64, .i64 => 8,
            .q4_0, .iq4_nl => 18,
            .q4_1 => 20,
            .q5_0 => 22,
            .q5_1 => 24,
            .q8_0 => 34,
            .q8_1 => 36,
            .q2_k => 84,
            .q3_k => 110,
            .q4_k => 144,
            .q5_k => 176,
            .q6_k => 210,
            .q8_k => 292,
            .iq2_xxs => 66,
            .iq2_xs => 74,
            .iq3_xxs => 98,
            .iq1_s => 50,
            .iq3_s => 110,
            .iq2_s => 82,
            .iq4_xs => 136,
            .iq1_m => 56,
        };
    }

    /// True if native AMD RDNA Qwen4 host/device decoders recognize this format.
    pub fn isRdnaNativeSupported(self: GgmlType) bool {
        return self.toRdnaWeightFormat() != null;
    }

    pub fn toRdnaWeightFormat(self: GgmlType) ?rdna_plan.WeightFormat {
        return switch (self) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            .q4_0 => .q4_0,
            .q8_0 => .q8_0,
            .q4_k => .q4_k,
            .q5_k => .q5_k,
            .q6_k => .q6_k,
            .iq4_xs => .iq4_xs,
            .iq4_nl => .iq4_nl,
            else => null,
        };
    }
};

pub const GgufTensorEntry = struct {
    name: []u8,
    n_dims: u8,
    dims: [4]u64, // GGML order: dims[0] = innermost (ne0), dims[1] = ne1, ...
    ggml_type: GgmlType,
    data_offset: u64, // absolute byte offset inside its shard file
    byte_len: u64,
    shard_index: u32,

    pub fn numElements(self: GgufTensorEntry) u64 {
        var total: u64 = 1;
        for (0..self.n_dims) |i| {
            total = std.math.mul(u64, total, self.dims[i]) catch return 0;
        }
        return total;
    }
};

/// Single-owner Engram PLE table dimension validator shared by `validateQwen4GgufIndex` and
/// `readPleEngramRowsF32` (#111). Rejects any non-Engram `[h, v]` table or table shorter than
/// `nh.total_rows` at open time.
pub fn validatePleEngramTableEntry(ent: GgufTensorEntry, nh: *const ple_hash.NgramHash, hidden: u64) ParseError!void {
    if (ent.n_dims != 2) return error.InvalidTensorDims;
    const n_heads: u64 = nh.n_heads;
    if (n_heads != 16 or ent.dims[0] == 0 or ent.dims[0] * n_heads != hidden) return error.InvalidTensorDims;
    if (nh.total_rows == 0 or ent.dims[1] < nh.total_rows) return error.InvalidTensorDims;
}

pub const GgufShardManifest = struct {
    allocator: Allocator,
    version: u32,
    alignment: u64,
    data_start: u64,
    tensors: []GgufTensorEntry,

    pub fn deinit(self: *GgufShardManifest) void {
        for (self.tensors) |t| self.allocator.free(t.name);
        self.allocator.free(self.tensors);
    }
};

/// Single-owner predicate for GGUF tensors kept host-resident (excluded from GPU weights_arena).
pub fn isHostResidentTensor(name: []const u8) bool {
    return std.mem.eql(u8, name, "per_layer_token_embd.weight") or
        std.mem.eql(u8, name, "token_embd.weight");
}

pub const GgufIndex = struct {
    allocator: Allocator,
    /// The open folder that holds the shards. Null only for an index built in memory by a test.
    pack: ?pack_fs.ModelPack = null,
    /// Bare file names inside `pack`.
    shard_names: [][]u8,
    /// Cached open shard handles (opened once in `indexGgufDir`, closed in `deinit`) so hot-path
    /// token/PLE row reads do zero open/close syscalls per step (#69 P1-10).
    open_shards: []pack_fs.Shard = &.{},
    manifests: []GgufShardManifest,
    tensors: std.StringHashMapUnmanaged(GgufTensorEntry),
    has_ple_table: bool,
    has_mtp_tensors: bool,
    has_dflash2_tensors: bool,

    pub fn deinit(self: *GgufIndex) void {
        self.tensors.deinit(self.allocator);
        for (self.open_shards) |*sh| sh.close();
        if (self.open_shards.len > 0) self.allocator.free(self.open_shards);
        for (self.manifests) |*m| m.deinit();
        self.allocator.free(self.manifests);
        pack_fs.freeNames(self.allocator, self.shard_names);
        if (self.pack) |*p| p.deinit();
    }

    pub fn openShard(self: *const GgufIndex, shard_index: usize) ParseError!pack_fs.Shard {
        if (shard_index >= self.shard_names.len) return error.ShardReadFailed;
        const pack = if (self.pack) |*p| p else return error.ShardReadFailed;
        return openGgufShard(pack, self.shard_names[shard_index]);
    }

    /// Reads `dst` at `offset` from `shard_index` using the cached open `pack_fs.Shard` handle
    /// when available (zero open/close syscalls per decode/draft step), falling back to a one-shot
    /// `openShard` only for test-constructed indices without cached handles.
    pub fn readShardAt(self: *const GgufIndex, shard_index: usize, offset: u64, dst: []u8) ParseError!void {
        if (shard_index < self.open_shards.len) {
            self.open_shards[shard_index].readAt(offset, dst) catch return error.ShardReadFailed;
            return;
        }
        var shard = try self.openShard(shard_index);
        defer shard.close();
        shard.readAt(offset, dst) catch return error.ShardReadFailed;
    }

    pub fn get(self: *const GgufIndex, name: []const u8) ?GgufTensorEntry {
        return self.tensors.get(name);
    }

    pub fn totalTensorBytes(self: *const GgufIndex) u64 {
        var sum: u64 = 0;
        var it = self.tensors.valueIterator();
        while (it.next()) |v| sum +|= v.byte_len;
        return sum;
    }

    /// Bytes of active resident GPU weights (excludes host-mmap PLE table and token_embd).
    pub fn activeDeviceWeightBytes(self: *const GgufIndex) u64 {
        var sum: u64 = 0;
        var it = self.tensors.valueIterator();
        while (it.next()) |v| {
            if (isHostResidentTensor(v.name)) continue;
            sum +|= v.byte_len;
        }
        return sum;
    }

    /// Exact aligned byte footprint for uploading all active device weight tensors in manifest
    /// order with `alignment`-byte alignment per tensor (zero arbitrary padding guesswork).
    pub fn alignedDeviceWeightBytes(self: *const GgufIndex, alignment: u64) ParseError!u64 {
        if (alignment == 0 or (alignment & (alignment - 1)) != 0) return error.InvalidAlignment;
        var cur: u64 = 0;
        for (self.manifests) |manifest| {
            for (manifest.tensors) |t| {
                if (isHostResidentTensor(t.name)) continue;
                const rem = cur & (alignment - 1);
                if (rem != 0) {
                    cur = std.math.add(u64, cur, alignment - rem) catch return error.IntegerOverflow;
                }
                cur = std.math.add(u64, cur, t.byte_len) catch return error.IntegerOverflow;
            }
        }
        return cur;
    }
};

pub const ParseError = error{
    BadMagic,
    UnsupportedVersion,
    TruncatedHeader,
    TooManyEntries,
    InvalidGgufValueType,
    UnsupportedGgmlType,
    InvalidTensorDims,
    UnalignedBlockShape,
    IntegerOverflow,
    InvalidAlignment,
    DuplicateTensorName,
    MissingRequiredTensor,
    TokenOutOfRange,
    NoGgufFound,
    ShardReadFailed,
    OutOfMemory,
};

const GgufValType = enum(u32) {
    u8_t = 0,
    i8_t = 1,
    u16_t = 2,
    i16_t = 3,
    u32_t = 4,
    i32_t = 5,
    f32_t = 6,
    bool_t = 7,
    string_t = 8,
    array_t = 9,
    u64_t = 10,
    i64_t = 11,
    f64_t = 12,
};

const Cursor = struct {
    buf: []const u8,
    pos: usize = 0,

    fn readBytes(self: *Cursor, n: usize) ParseError![]const u8 {
        if (self.pos > self.buf.len or n > self.buf.len - self.pos) return error.TruncatedHeader;
        const out = self.buf[self.pos .. self.pos + n];
        self.pos += n;
        return out;
    }

    fn readInt(self: *Cursor, comptime T: type) ParseError!T {
        const b = try self.readBytes(@sizeOf(T));
        return std.mem.readInt(T, b[0..@sizeOf(T)], .little);
    }

    fn readStringSlice(self: *Cursor) ParseError![]const u8 {
        const len_u64 = try self.readInt(u64);
        if (len_u64 > MAX_HEADER_BYTES) return error.TruncatedHeader;
        return self.readBytes(@intCast(len_u64));
    }

    fn skipValue(self: *Cursor, vtype: GgufValType, depth: u8) ParseError!void {
        if (depth > 8) return error.InvalidGgufValueType;
        switch (vtype) {
            .u8_t, .i8_t, .bool_t => _ = try self.readBytes(1),
            .u16_t, .i16_t => _ = try self.readBytes(2),
            .u32_t, .i32_t, .f32_t => _ = try self.readBytes(4),
            .u64_t, .i64_t, .f64_t => _ = try self.readBytes(8),
            .string_t => _ = try self.readStringSlice(),
            .array_t => {
                const elem_raw = try self.readInt(u32);
                const elem_t = std.enums.fromInt(GgufValType, elem_raw) orelse return error.InvalidGgufValueType;
                const count = try self.readInt(u64);
                if (count > 16_777_216) return error.TooManyEntries;
                // Fast-path fixed-size primitive arrays
                const fixed_elem_sz: ?usize = switch (elem_t) {
                    .u8_t, .i8_t, .bool_t => 1,
                    .u16_t, .i16_t => 2,
                    .u32_t, .i32_t, .f32_t => 4,
                    .u64_t, .i64_t, .f64_t => 8,
                    else => null,
                };
                if (fixed_elem_sz) |esz| {
                    const total = std.math.mul(u64, count, esz) catch return error.IntegerOverflow;
                    if (total > self.buf.len - self.pos) return error.TruncatedHeader;
                    self.pos += @intCast(total);
                } else {
                    for (0..@intCast(count)) |_| {
                        try self.skipValue(elem_t, depth + 1);
                    }
                }
            },
        }
    }
};

fn computeTensorByteLen(dims: [4]u64, n_dims: u8, gt: GgmlType) ParseError!u64 {
    if (n_dims == 0 or n_dims > 4) return error.InvalidTensorDims;
    const ne0 = dims[0];
    if (ne0 == 0) return error.InvalidTensorDims;
    const bs = gt.blockSize();
    if ((ne0 % bs) != 0) return error.UnalignedBlockShape;
    const blocks_per_row = ne0 / bs;
    const row_bytes = std.math.mul(u64, blocks_per_row, gt.blockBytes()) catch return error.IntegerOverflow;
    var rows: u64 = 1;
    for (1..n_dims) |i| {
        if (dims[i] == 0) return error.InvalidTensorDims;
        rows = std.math.mul(u64, rows, dims[i]) catch return error.IntegerOverflow;
    }
    return std.math.mul(u64, rows, row_bytes) catch return error.IntegerOverflow;
}

pub const IndexDiag = struct {
    buf: [512]u8 = @splat(0),
    len: usize = 0,

    pub fn message(self: *const IndexDiag) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn clear(self: *IndexDiag) void {
        self.len = 0;
    }

    pub fn setFmt(self: *IndexDiag, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch self.buf[0..0];
        self.len = s.len;
    }
};

fn setIndexDiag(diag: ?*IndexDiag, comptime fmt: []const u8, args: anytype) void {
    if (diag) |d| d.setFmt(fmt, args);
}

/// Parses a GGUF v2/v3 tensor directory header from `bytes` (KV metadata is owned solely
/// by `src/shared/pack_config.zig` via `quickformats.gguf.GgufFile`).
pub fn parseGgufHeader(allocator: Allocator, bytes: []const u8, shard_index: u32) ParseError!GgufShardManifest {
    return parseGgufHeaderWithDiag(allocator, bytes, shard_index, "", null);
}

/// Parses a GGUF v2/v3 tensor directory header from `bytes`, writing exact shard & tensor
/// diagnostics into `diag` on any error (#182).
pub fn parseGgufHeaderWithDiag(
    allocator: Allocator,
    bytes: []const u8,
    shard_index: u32,
    shard_name: []const u8,
    diag: ?*IndexDiag,
) ParseError!GgufShardManifest {
    const label = if (shard_name.len > 0) shard_name else "<gguf>";
    var cur: Cursor = .{ .buf = bytes };
    const magic = cur.readBytes(4) catch |err| {
        setIndexDiag(diag, "{s}: truncated GGUF magic header", .{label});
        return err;
    };
    if (!std.mem.eql(u8, magic, &GGUF_MAGIC)) {
        setIndexDiag(diag, "{s}: invalid GGUF magic", .{label});
        return error.BadMagic;
    }

    const version = cur.readInt(u32) catch |err| {
        setIndexDiag(diag, "{s}: truncated GGUF version field", .{label});
        return err;
    };
    if (version < 2 or version > 3) {
        setIndexDiag(diag, "{s}: unsupported GGUF version {d}", .{ label, version });
        return error.UnsupportedVersion;
    }

    const tensor_count = cur.readInt(u64) catch |err| {
        setIndexDiag(diag, "{s}: truncated GGUF tensor count", .{label});
        return err;
    };
    const kv_count = cur.readInt(u64) catch |err| {
        setIndexDiag(diag, "{s}: truncated GGUF KV count", .{label});
        return err;
    };
    if (tensor_count > MAX_TENSORS_PER_SHARD or kv_count > MAX_KV_ENTRIES) {
        setIndexDiag(diag, "{s}: GGUF header exceeds entry limits (tensors={d}, kvs={d})", .{ label, tensor_count, kv_count });
        return error.TooManyEntries;
    }

    var alignment: u64 = DEFAULT_ALIGNMENT;
    for (0..@intCast(kv_count)) |_| {
        const key = cur.readStringSlice() catch |err| {
            setIndexDiag(diag, "{s}: truncated GGUF KV key", .{label});
            return err;
        };
        const vtype_raw = cur.readInt(u32) catch |err| {
            setIndexDiag(diag, "{s}: truncated GGUF KV value type for key '{s}'", .{ label, key });
            return err;
        };
        const vtype = std.enums.fromInt(GgufValType, vtype_raw) orelse {
            setIndexDiag(diag, "{s}: invalid GGUF value type {d} for key '{s}'", .{ label, vtype_raw, key });
            return error.InvalidGgufValueType;
        };
        if (std.mem.eql(u8, key, "general.alignment") and vtype == .u32_t) {
            const a = cur.readInt(u32) catch |err| {
                setIndexDiag(diag, "{s}: truncated GGUF general.alignment", .{label});
                return err;
            };
            if (a == 0 or (a & (a - 1)) != 0) {
                setIndexDiag(diag, "{s}: invalid general.alignment={d} (must be power of two)", .{ label, a });
                return error.InvalidAlignment;
            }
            alignment = a;
        } else {
            cur.skipValue(vtype, 0) catch |err| {
                setIndexDiag(diag, "{s}: failed skipping GGUF KV '{s}' ({s})", .{ label, key, @errorName(err) });
                return err;
            };
        }
    }

    var tensors = try allocator.alloc(GgufTensorEntry, @intCast(tensor_count));
    var filled: usize = 0;
    errdefer {
        for (tensors[0..filled]) |t| allocator.free(t.name);
        allocator.free(tensors);
    }

    for (0..@intCast(tensor_count)) |ti| {
        const name_raw = cur.readStringSlice() catch |err| {
            setIndexDiag(diag, "{s}: truncated GGUF tensor[{d}] name", .{ label, ti });
            return err;
        };
        const n_dims_u32 = cur.readInt(u32) catch |err| {
            setIndexDiag(diag, "{s}: tensor '{s}' truncated n_dims", .{ label, name_raw });
            return err;
        };
        if (n_dims_u32 == 0 or n_dims_u32 > 4) {
            setIndexDiag(diag, "{s}: tensor '{s}' has invalid n_dims={d}", .{ label, name_raw, n_dims_u32 });
            return error.InvalidTensorDims;
        }
        var dims: [4]u64 = .{ 1, 1, 1, 1 };
        for (0..n_dims_u32) |di| {
            dims[di] = cur.readInt(u64) catch |err| {
                setIndexDiag(diag, "{s}: tensor '{s}' truncated dim[{d}]", .{ label, name_raw, di });
                return err;
            };
        }
        const type_raw = cur.readInt(u32) catch |err| {
            setIndexDiag(diag, "{s}: tensor '{s}' truncated ggml_type", .{ label, name_raw });
            return err;
        };
        const gt = GgmlType.fromU32(type_raw) orelse {
            setIndexDiag(diag, "{s}: tensor '{s}' has unsupported ggml_type={d}", .{ label, name_raw, type_raw });
            return error.UnsupportedGgmlType;
        };
        const rel_offset = cur.readInt(u64) catch |err| {
            setIndexDiag(diag, "{s}: tensor '{s}' truncated data_offset", .{ label, name_raw });
            return err;
        };
        const byte_len = computeTensorByteLen(dims, @intCast(n_dims_u32), gt) catch |err| {
            switch (err) {
                error.UnalignedBlockShape => setIndexDiag(diag, "{s}: tensor '{s}' inner dim {d} not divisible by {s} block size {d}", .{ label, name_raw, dims[0], @tagName(gt), gt.blockSize() }),
                error.IntegerOverflow => setIndexDiag(diag, "{s}: tensor '{s}' byte length overflows u64", .{ label, name_raw }),
                else => setIndexDiag(diag, "{s}: tensor '{s}' has invalid dimensions", .{ label, name_raw }),
            }
            return err;
        };

        const name_copy = try allocator.dupe(u8, name_raw);
        tensors[ti] = .{
            .name = name_copy,
            .n_dims = @intCast(n_dims_u32),
            .dims = dims,
            .ggml_type = gt,
            .data_offset = rel_offset, // converted to absolute below
            .byte_len = byte_len,
            .shard_index = shard_index,
        };
        filled = ti + 1;
    }

    const pos_u64: u64 = @intCast(cur.pos);
    const data_start = std.mem.alignForward(u64, pos_u64, alignment);
    for (tensors) |*t| {
        t.data_offset = std.math.add(u64, data_start, t.data_offset) catch {
            setIndexDiag(diag, "{s}: tensor '{s}' data offset overflows u64", .{ label, t.name });
            return error.IntegerOverflow;
        };
    }

    return .{
        .allocator = allocator,
        .version = version,
        .alignment = alignment,
        .data_start = data_start,
        .tensors = tensors,
    };
}

const TensorDimsSpec = union(enum) {
    d1: u64,
    d2: [2]u64,
    d3: [3]u64,

    fn slice(self: *const TensorDimsSpec) []const u64 {
        return switch (self.*) {
            .d1 => |*d| d[0..1],
            inline .d2, .d3 => |*d| d,
        };
    }
};

const TensorTypeSpec = union(enum) {
    exact: GgmlType,
    role: rdna_plan.TensorRole,
    rdna_native,

    fn takes(self: TensorTypeSpec, have: GgmlType) bool {
        const native = have.toRdnaWeightFormat();
        return switch (self) {
            .exact => |expected| have == expected,
            .role => |role| if (native) |wf| rdna_plan.resolveRoleKernel(role, wf) != null else false,
            .rdna_native => native != null,
        };
    }

    /// Prints every type that it takes: `q4_0 or q8_0`.
    pub fn format(self: TensorTypeSpec, w: *std.Io.Writer) std.Io.Writer.Error!void {
        var first = true;
        for (std.enums.values(GgmlType)) |t| if (self.takes(t)) {
            try w.print("{s}{s}", .{ if (first) "" else " or ", @tagName(t) });
            first = false;
        };
    }
};

/// Checks each tensor that `RdnaExecutor` reads. A refusal names the tensor, what the pack stores and what is expected (#411).
const TensorContract = struct {
    idx: *const GgufIndex,
    cfg: config.Config,
    why: *config.ParseRefusal,

    fn refuse(self: TensorContract, err: ParseError, name: []const u8, comptime fmt: []const u8, args: anytype) ParseError {
        self.why.setFmt("{s}: " ++ fmt, .{name} ++ args);
        return err;
    }

    /// For a tensor that is missing or has another shape. The cause can also be a wrong value in the metadata.
    fn refuseForSizes(self: TensorContract, err: ParseError, name: []const u8, comptime fmt: []const u8, args: anytype) ParseError {
        return self.refuse(
            err,
            name,
            fmt ++ "; the GGUF metadata gives {d} layers (qwen4exp.block_count without the MTP layers) and {d} tokens (tokenizer.ggml.tokens)",
            args ++ .{ self.cfg.num_hidden_layers, self.cfg.vocab_size },
        );
    }

    fn refuseType(self: TensorContract, ent: GgufTensorEntry, expected: TensorTypeSpec) ParseError {
        return self.refuse(error.UnsupportedGgmlType, ent.name, "type {s}, expected {f}", .{ @tagName(ent.ggml_type), expected });
    }

    fn present(self: TensorContract, name: []const u8) ParseError!GgufTensorEntry {
        return self.idx.get(name) orelse self.refuseForSizes(error.MissingRequiredTensor, name, "the tensor is missing", .{});
    }

    /// Dimensions and type are in one call, so that they cannot drift apart (#111 B2).
    fn require(self: TensorContract, name: []const u8, dims: TensorDimsSpec, types: TensorTypeSpec) ParseError!GgufTensorEntry {
        const ent = try self.present(name);
        const have = ent.dims[0..ent.n_dims];
        if (!std.mem.eql(u64, have, dims.slice()))
            return self.refuseForSizes(error.InvalidTensorDims, name, "shape {any}, expected {any}", .{ have, dims.slice() });
        if (!types.takes(ent.ggml_type)) return self.refuseType(ent, types);
        return ent;
    }

    fn requireIfPresent(self: TensorContract, name: []const u8, dims: TensorDimsSpec, types: TensorTypeSpec) ParseError!void {
        if (self.idx.get(name) != null) _ = try self.require(name, dims, types);
    }

    /// One kernel reads both tensors.
    fn requireSameType(self: TensorContract, a: GgufTensorEntry, b: GgufTensorEntry) ParseError!void {
        if (a.ggml_type == b.ggml_type) return;
        return self.refuse(error.UnsupportedGgmlType, b.name, "type {s}, expected {s} as in {s}", .{ @tagName(b.ggml_type), @tagName(a.ggml_type), a.name });
    }

    fn requirePleTable(self: TensorContract, ent: GgufTensorEntry, ple_ngram: ?ple_hash.NgramHash) ParseError!void {
        const nh = ple_ngram orelse return self.refuse(error.InvalidTensorDims, ent.name, "the GGUF metadata has no hash for this table (qwen4exp.ple.*)", .{});
        validatePleEngramTableEntry(ent, &nh, self.cfg.hidden_size) catch |err|
            return self.refuse(err, ent.name, "shape {any}, expected {{ {d}, {d} }} or more rows", .{ ent.dims[0..ent.n_dims], self.cfg.hidden_size / 16, nh.total_rows });
        if (!ent.ggml_type.isRdnaNativeSupported()) return self.refuseType(ent, .rdna_native);
    }
};

/// Validates that `idx` contains every required Qwen4 weight tensor, that every required and
/// optional tensor's exact GGML dimensions match what `RdnaExecutor` reads, and that EVERY
/// tensor's GGML type is listed in `routes/rdna/plan.zig::resolveRoleKernel` (fail-closed).
/// `why` gets the reason of a refusal.
pub fn validateQwen4GgufIndex(idx: *const GgufIndex, cfg: config.Config, ple_ngram: ?ple_hash.NgramHash, why: *config.ParseRefusal) ParseError!void {
    if (!rdna_plan.isSupportedGeometry(cfg)) {
        var buf: [160]u8 = undefined;
        why.setFmt("{s}", .{rdna_plan.unsupportedValue(cfg, &buf)});
        return error.InvalidTensorDims;
    }
    const c: TensorContract = .{ .idx = idx, .cfg = cfg, .why = why };

    const h: u64 = cfg.hidden_size;
    const h4: u64 = 4 * h;
    const v: u64 = cfg.vocab_size;
    const n_exp: u64 = cfg.num_experts;
    const moe_inter: u64 = cfg.moe_intermediate_size;

    _ = try c.require("token_embd.weight", .{ .d2 = .{ h, v } }, .rdna_native);

    if (cfg.has_ple) {
        try c.requirePleTable(try c.present("per_layer_token_embd.weight"), ple_ngram);
    } else if (idx.get("per_layer_token_embd.weight")) |ple_emb| try c.requirePleTable(ple_emb, ple_ngram);

    _ = try c.require("output_hc_norm.weight", .{ .d1 = h4 }, .{ .exact = .f32 });
    _ = try c.require("output_hc_down.weight", .{ .d2 = .{ h4, 256 } }, .{ .role = .hc_dn });
    _ = try c.require("output_hc_up.weight", .{ .d2 = .{ 256, h4 } }, .{ .role = .hc_up });
    _ = try c.require("output.weight", .{ .d2 = .{ h, v } }, .{ .role = .lm_head });

    var name_buf: [128]u8 = undefined;
    for (0..cfg.num_hidden_layers) |l| {
        const is_full = cfg.isFullAttnLayer(@intCast(l));

        for ([_][]const u8{ ".hc_attn_norm.weight", ".hc_ffn_norm.weight" }) |suf| {
            const full = std.fmt.bufPrint(&name_buf, "blk.{d}{s}", .{ l, suf }) catch return error.MissingRequiredTensor;
            _ = try c.require(full, .{ .d1 = h4 }, .{ .exact = .f32 });
        }
        for ([_][]const u8{ ".hc_attn_down_inject.weight", ".hc_ffn_down_inject.weight" }) |suf| {
            const full = std.fmt.bufPrint(&name_buf, "blk.{d}{s}", .{ l, suf }) catch return error.MissingRequiredTensor;
            _ = try c.require(full, .{ .d2 = .{ h4, 260 } }, .{ .role = .hc_dn });
        }
        for ([_][]const u8{ ".hc_attn_up.weight", ".hc_ffn_up.weight" }) |suf| {
            const full = std.fmt.bufPrint(&name_buf, "blk.{d}{s}", .{ l, suf }) catch return error.MissingRequiredTensor;
            _ = try c.require(full, .{ .d2 = .{ 256, h4 } }, .{ .role = .hc_up });
        }

        if (is_full) {
            const q_ent = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 8192 } }, .{ .role = .qsa_q });
            const k_ent = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 512 } }, .{ .role = .qsa_k });
            const v_ent = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 512 } }, .{ .role = .qsa_v });
            try c.requireSameType(q_ent, k_ent);
            try c.requireSameType(q_ent, v_ent);
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ 4096, h } }, .{ .role = .qsa_out });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q_norm.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 256 }, .{ .exact = .f32 });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_norm.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 256 }, .{ .exact = .f32 });

            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.indexer.q_proj.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 512 } }, .{ .role = .indexer_q });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.indexer.k_proj.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 128 } }, .{ .role = .indexer_k });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.indexer.q_norm.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 128 }, .{ .exact = .f32 });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.indexer.k_norm.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 128 }, .{ .exact = .f32 });
        } else {
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.attn_qkv_gate.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 12288 } }, .{ .role = .gdn_in });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_beta_alpha.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 64 } }, .{ .role = .gdn_ba });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_out.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ 4096, h } }, .{ .role = .gdn_out });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_conv1d.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ 4, 8192 } }, .{ .exact = .f32 });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_dt.bias", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 32 }, .{ .exact = .f32 });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_a", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 32 }, .{ .exact = .f32 });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_norm.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 128 }, .{ .exact = .f32 });
        }

        if (cfg.isPleLayer(@intCast(l))) {
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ple_key.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, h4 } }, .{ .role = .ple_key });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ple_value.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, h } }, .{ .role = .ple_val });
            _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ple_conv1d.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ rdna_plan.SUPPORTED_PLE_CONV_KERNEL, h4 } }, .{ .exact = .f16 });
            // `qs_fusion_hc_norm_q8_f32` (grid c*4) reads `w[c*dim + col]` for `c in 0..3` = `4*h` f32s (#111 B2c).
            for ([_][]const u8{ ".ple_norm_key.weight", ".ple_norm_query.weight", ".ple_norm_conv.weight" }) |nsuf| {
                const pn_name = std.fmt.bufPrint(&name_buf, "blk.{d}{s}", .{ l, nsuf }) catch return error.MissingRequiredTensor;
                try c.requireIfPresent(pn_name, .{ .d1 = h4 }, .{ .exact = .f32 });
            }
        }

        _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_inp.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, n_exp } }, .{ .role = .router });
        const g_ent = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_exps.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d3 = .{ h, moe_inter, n_exp } }, .{ .role = .moe_gu });
        const u_ent = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up_exps.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d3 = .{ h, moe_inter, n_exp } }, .{ .role = .moe_gu });
        try c.requireSameType(g_ent, u_ent);
        _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down_exps.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d3 = .{ moe_inter, h, n_exp } }, .{ .role = .moe_dn });
        _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = h }, .{ .exact = .f32 });
        const sg_ent = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_shexp.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, moe_inter } }, .{ .role = .shexp_gu });
        const su_ent = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up_shexp.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, moe_inter } }, .{ .role = .shexp_gu });
        try c.requireSameType(sg_ent, su_ent);
        _ = try c.require(std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down_shexp.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ moe_inter, h } }, .{ .role = .shexp_dn });
    }
}

fn openGgufShard(pack: *const pack_fs.ModelPack, name: []const u8) ParseError!pack_fs.Shard {
    return pack.openShard(name) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.ShardReadFailed,
    };
}

/// True if `model_dir` holds a `.gguf` file. False only if it holds none or does not exist.
pub fn probeGgufWeights(allocator: Allocator, model_dir: []const u8) error{ WeightsUnreadable, OutOfMemory }!bool {
    var pack = pack_fs.ModelPack.open(allocator, model_dir) catch |err| return switch (err) {
        error.NotFound => false,
        error.OutOfMemory => error.OutOfMemory,
        else => error.WeightsUnreadable,
    };
    defer pack.deinit();
    const names = pack.listBySuffix(allocator, ".gguf") catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.WeightsUnreadable,
    };
    defer pack_fs.freeNames(allocator, names);
    return names.len > 0;
}

/// Discovers and indexes all `.gguf` shards in `model_dir` (sorted deterministically by filename).
pub fn indexGgufDir(allocator: Allocator, model_dir: []const u8) ParseError!GgufIndex {
    return indexGgufDirWithDiag(allocator, model_dir, null);
}

/// Discovers and indexes all `.gguf` shards in `model_dir`, recording exact shard and tensor names
/// into `diag` on any failure (#182).
pub fn indexGgufDirWithDiag(allocator: Allocator, model_dir: []const u8, diag: ?*IndexDiag) ParseError!GgufIndex {
    var pack = pack_fs.ModelPack.open(allocator, model_dir) catch |err| {
        setIndexDiag(diag, "failed to open GGUF model_dir '{s}' ({s})", .{ model_dir, @errorName(err) });
        return switch (err) {
            error.NotFound => error.NoGgufFound,
            error.OutOfMemory => error.OutOfMemory,
            else => error.ShardReadFailed,
        };
    };
    errdefer pack.deinit();
    const shard_names = pack.listBySuffix(allocator, ".gguf") catch |err| {
        setIndexDiag(diag, "failed to list GGUF shards in '{s}' ({s})", .{ model_dir, @errorName(err) });
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.ShardReadFailed,
        };
    };
    errdefer pack_fs.freeNames(allocator, shard_names);
    if (shard_names.len == 0) {
        setIndexDiag(diag, "no .gguf shards found in '{s}'", .{model_dir});
        return error.NoGgufFound;
    }

    var open_shards = try allocator.alloc(pack_fs.Shard, shard_names.len);
    var s_opened: usize = 0;
    errdefer {
        for (open_shards[0..s_opened]) |*sh| sh.close();
        allocator.free(open_shards);
    }

    var manifests = try allocator.alloc(GgufShardManifest, shard_names.len);
    var m_filled: usize = 0;
    errdefer {
        for (manifests[0..m_filled]) |*m| m.deinit();
        allocator.free(manifests);
    }

    var map: std.StringHashMapUnmanaged(GgufTensorEntry) = .empty;
    errdefer map.deinit(allocator);

    var has_ple_table = false;
    var has_mtp_tensors = false;
    var has_dflash2_tensors = false;

    for (shard_names, 0..) |name, si| {
        open_shards[si] = openGgufShard(&pack, name) catch |err| {
            setIndexDiag(diag, "{s}: failed to open GGUF shard", .{name});
            return err;
        };
        s_opened = si + 1;
        const shard = &open_shards[si];
        const file_size = shard.size();
        const max_cap: u64 = @min(file_size, @as(u64, MAX_HEADER_BYTES));
        var read_cap: u64 = @min(max_cap, @as(u64, 16 * 1024 * 1024));
        const manifest = while (true) {
            if (diag) |d| d.clear();
            const hdr_buf = try allocator.alloc(u8, @intCast(read_cap));
            defer allocator.free(hdr_buf);
            shard.readAt(0, hdr_buf) catch {
                setIndexDiag(diag, "{s}: failed reading GGUF header", .{name});
                return error.ShardReadFailed;
            };

            if (parseGgufHeaderWithDiag(allocator, hdr_buf, @intCast(si), name, diag)) |m| {
                break m;
            } else |err| {
                if (err == error.TruncatedHeader and read_cap < max_cap) {
                    read_cap = @min(max_cap, read_cap * 2);
                    continue;
                }
                return err;
            }
        };
        manifests[si] = manifest;
        m_filled = si + 1;

        // Fail-closed payload bounds check: every tensor payload must lie inside the shard file.
        if (manifests[si].data_start > file_size) {
            setIndexDiag(diag, "{s}: GGUF data_start ({d}) exceeds file size ({d})", .{ name, manifests[si].data_start, file_size });
            return error.TruncatedHeader;
        }
        for (manifests[si].tensors) |t| {
            const end_off = std.math.add(u64, t.data_offset, t.byte_len) catch {
                setIndexDiag(diag, "{s}: tensor '{s}' payload end overflows u64", .{ name, t.name });
                return error.IntegerOverflow;
            };
            if (end_off > file_size) {
                setIndexDiag(diag, "{s}: tensor '{s}' payload end ({d}) exceeds file size ({d})", .{ name, t.name, end_off, file_size });
                return error.TruncatedHeader;
            }
            if (map.get(t.name)) |prev| {
                const prev_shard = shard_names[prev.shard_index];
                setIndexDiag(diag, "{s}: duplicate tensor '{s}' (already defined in '{s}')", .{ name, t.name, prev_shard });
                return error.DuplicateTensorName;
            }
            try map.put(allocator, t.name, t);
            if (std.mem.eql(u8, t.name, "per_layer_token_embd.weight")) has_ple_table = true;
            if (std.mem.indexOf(u8, t.name, ".nextn.") != null) has_mtp_tensors = true;
            if (std.mem.startsWith(u8, t.name, "dflash.") or std.mem.indexOf(u8, t.name, "dyn_conv") != null) has_dflash2_tensors = true;
        }
    }

    return .{
        .allocator = allocator,
        .pack = pack,
        .shard_names = shard_names,
        .open_shards = open_shards,
        .manifests = manifests,
        .tensors = map,
        .has_ple_table = has_ple_table,
        .has_mtp_tensors = has_mtp_tensors,
        .has_dflash2_tensors = has_dflash2_tensors,
    };
}

/// Decodes a single raw GGUF weight row (`ne0` elements) into `dst[0..ne0]` F32 losslessly.
/// Supports every GGUF embedding, PLE, and weight format (`f32`, `f16`, `bf16`, `q4_0`, `q8_0`,
/// `q4_k`, `q5_k`, `q6_k`, `iq4_nl`, `iq4_xs`).
pub fn dequantRowF32(raw: []const u8, ggml_type: GgmlType, dst: []f32) ParseError!void {
    const kvalues_iq4nl = [16]i8{
        -127, -104, -83, -65, -49, -35, -22, -10,
        1,    13,   25,  38,  53,  69,  89,  113,
    };
    const n = dst.len;
    const bs = ggml_type.blockSize();
    if ((n % bs) != 0) return error.UnalignedBlockShape;
    const n_blocks = n / bs;
    const bb: usize = @intCast(ggml_type.blockBytes());
    if (raw.len < n_blocks * bb) return error.TruncatedHeader;

    switch (ggml_type) {
        .f32 => {
            for (0..n) |i| {
                const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                dst[i] = @bitCast(bits);
            }
        },
        .f16 => {
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                const h: f16 = @bitCast(bits);
                dst[i] = @floatCast(h);
            }
        },
        .bf16 => {
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                dst[i] = @bitCast(@as(u32, bits) << 16);
            }
        },
        .q4_0 => {
            for (0..n_blocks) |bi| {
                const b = raw[bi * 18 ..][0..18];
                const d_h: f16 = @bitCast(std.mem.readInt(u16, b[0..2], .little));
                const d: f32 = @floatCast(d_h);
                for (0..16) |j| {
                    const byte = b[2 + j];
                    const lo: i32 = @as(i32, byte & 0x0F) - 8;
                    const hi: i32 = @as(i32, byte >> 4) - 8;
                    dst[bi * 32 + j] = @as(f32, @floatFromInt(lo)) * d;
                    dst[bi * 32 + 16 + j] = @as(f32, @floatFromInt(hi)) * d;
                }
            }
        },
        .q8_0 => {
            for (0..n_blocks) |bi| {
                const b = raw[bi * 34 ..][0..34];
                const d_h: f16 = @bitCast(std.mem.readInt(u16, b[0..2], .little));
                const d: f32 = @floatCast(d_h);
                for (0..32) |j| {
                    const q: i8 = @bitCast(b[2 + j]);
                    dst[bi * 32 + j] = @as(f32, @floatFromInt(q)) * d;
                }
            }
        },
        .q4_k => {
            for (0..n_blocks) |bi| {
                const b = raw[bi * 144 ..][0..144];
                const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[0..2], .little))));
                const dmin: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[2..4], .little))));
                const sc = b[4..16];
                const qs = b[16..144];
                var is: usize = 0;
                for (0..4) |j| {
                    const sc0: u8 = if (is < 4) (sc[is] & 63) else ((sc[is + 4] & 0x0F) | ((sc[is - 4] >> 6) << 4));
                    const mn0: u8 = if (is < 4) (sc[is + 4] & 63) else ((sc[is + 4] >> 4) | ((sc[is] >> 6) << 4));
                    const sc1: u8 = if (is + 1 < 4) (sc[is + 1] & 63) else ((sc[is + 5] & 0x0F) | ((sc[is - 3] >> 6) << 4));
                    const mn1: u8 = if (is + 1 < 4) (sc[is + 5] & 63) else ((sc[is + 5] >> 4) | ((sc[is + 1] >> 6) << 4));
                    const d1 = d * @as(f32, @floatFromInt(sc0));
                    const m1 = dmin * @as(f32, @floatFromInt(mn0));
                    const d2 = d * @as(f32, @floatFromInt(sc1));
                    const m2 = dmin * @as(f32, @floatFromInt(mn1));
                    const out_p = dst[bi * 256 + j * 64 ..][0..64];
                    const q_p = qs[j * 32 ..][0..32];
                    for (0..32) |l| {
                        out_p[l] = d1 * @as(f32, @floatFromInt(q_p[l] & 0x0F)) - m1;
                        out_p[l + 32] = d2 * @as(f32, @floatFromInt(q_p[l] >> 4)) - m2;
                    }
                    is += 2;
                }
            }
        },
        .q5_k => {
            for (0..n_blocks) |bi| {
                const b = raw[bi * 176 ..][0..176];
                const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[0..2], .little))));
                const dmin: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[2..4], .little))));
                const sc = b[4..16];
                const qh = b[16..48];
                const qs = b[48..176];
                var is: usize = 0;
                var hb1: u8 = 1;
                var hb2: u8 = 2;
                for (0..4) |j| {
                    const sc0: u8 = if (is < 4) (sc[is] & 63) else ((sc[is + 4] & 0x0F) | ((sc[is - 4] >> 6) << 4));
                    const mn0: u8 = if (is < 4) (sc[is + 4] & 63) else ((sc[is + 4] >> 4) | ((sc[is] >> 6) << 4));
                    const sc1: u8 = if (is + 1 < 4) (sc[is + 1] & 63) else ((sc[is + 5] & 0x0F) | ((sc[is - 3] >> 6) << 4));
                    const mn1: u8 = if (is + 1 < 4) (sc[is + 5] & 63) else ((sc[is + 5] >> 4) | ((sc[is + 1] >> 6) << 4));
                    const d1 = d * @as(f32, @floatFromInt(sc0));
                    const m1 = dmin * @as(f32, @floatFromInt(mn0));
                    const d2 = d * @as(f32, @floatFromInt(sc1));
                    const m2 = dmin * @as(f32, @floatFromInt(mn1));
                    const out_p = dst[bi * 256 + j * 64 ..][0..64];
                    const q_p = qs[j * 32 ..][0..32];
                    for (0..32) |l| {
                        const lo_q: u8 = (q_p[l] & 0x0F) + if ((qh[l] & hb1) != 0) @as(u8, 16) else @as(u8, 0);
                        const hi_q: u8 = (q_p[l] >> 4) + if ((qh[l] & hb2) != 0) @as(u8, 16) else @as(u8, 0);
                        out_p[l] = d1 * @as(f32, @floatFromInt(lo_q)) - m1;
                        out_p[l + 32] = d2 * @as(f32, @floatFromInt(hi_q)) - m2;
                    }
                    is += 2;
                    hb1 <<= 2;
                    hb2 <<= 2;
                }
            }
        },
        .q6_k => {
            for (0..n_blocks) |bi| {
                const b = raw[bi * 210 ..][0..210];
                const ql = b[0..128];
                const qh = b[128..192];
                const sc = b[192..208];
                const d_h: f16 = @bitCast(std.mem.readInt(u16, b[208..210], .little));
                const d: f32 = @floatCast(d_h);
                for (0..2) |n128| {
                    const ql_p = ql[n128 * 64 ..][0..64];
                    const qh_p = qh[n128 * 32 ..][0..32];
                    const sc_p = sc[n128 * 8 ..][0..8];
                    const out_p = dst[bi * 256 + n128 * 128 ..][0..128];
                    for (0..32) |l| {
                        const is = l / 16;
                        const q1: i32 = @as(i32, (ql_p[l] & 0x0F) | (((qh_p[l] >> 0) & 3) << 4)) - 32;
                        const q2: i32 = @as(i32, (ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 3) << 4)) - 32;
                        const q3: i32 = @as(i32, (ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4)) - 32;
                        const q4: i32 = @as(i32, (ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4)) - 32;
                        const s0: f32 = @floatFromInt(@as(i8, @bitCast(sc_p[is + 0])));
                        const s2: f32 = @floatFromInt(@as(i8, @bitCast(sc_p[is + 2])));
                        const s4: f32 = @floatFromInt(@as(i8, @bitCast(sc_p[is + 4])));
                        const s6: f32 = @floatFromInt(@as(i8, @bitCast(sc_p[is + 6])));
                        out_p[l + 0] = d * s0 * @as(f32, @floatFromInt(q1));
                        out_p[l + 32] = d * s2 * @as(f32, @floatFromInt(q2));
                        out_p[l + 64] = d * s4 * @as(f32, @floatFromInt(q3));
                        out_p[l + 96] = d * s6 * @as(f32, @floatFromInt(q4));
                    }
                }
            }
        },
        .iq4_nl => {
            for (0..n_blocks) |bi| {
                const b = raw[bi * 18 ..][0..18];
                const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[0..2], .little))));
                for (0..16) |j| {
                    const byte = b[2 + j];
                    dst[bi * 32 + j] = d * @as(f32, @floatFromInt(kvalues_iq4nl[byte & 0x0F]));
                    dst[bi * 32 + 16 + j] = d * @as(f32, @floatFromInt(kvalues_iq4nl[byte >> 4]));
                }
            }
        },
        .iq4_xs => {
            for (0..n_blocks) |bi| {
                const b = raw[bi * 136 ..][0..136];
                const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[0..2], .little))));
                const scales_h = std.mem.readInt(u16, b[2..4], .little);
                const scales_l = b[4..8];
                const qs = b[8..136];
                for (0..8) |ib| {
                    const ls_lo: u8 = if ((ib & 1) == 0) (scales_l[ib / 2] & 0x0F) else (scales_l[ib / 2] >> 4);
                    const ls_hi: u8 = @intCast((scales_h >> @intCast(2 * ib)) & 3);
                    const ls: i32 = @as(i32, ls_lo | (ls_hi << 4)) - 32;
                    const dl = d * @as(f32, @floatFromInt(ls));
                    const q_p = qs[ib * 16 ..][0..16];
                    const out_p = dst[bi * 256 + ib * 32 ..][0..32];
                    for (0..16) |j| {
                        out_p[j] = dl * @as(f32, @floatFromInt(kvalues_iq4nl[q_p[j] & 0x0F]));
                        out_p[j + 16] = dl * @as(f32, @floatFromInt(kvalues_iq4nl[q_p[j] >> 4]));
                    }
                }
            }
        },
        else => return error.UnsupportedGgmlType,
    }
}

/// Reads and losslessly decodes rows `token_ids` of tensor `tensor_name` directly from its
/// backing GGUF shard file into `out_f32` (`token_ids.len * row_elems`).
/// Parallelizes across worker threads when `token_ids.len >= 512` and shard handles are open.
pub fn readTokenRowsF32(
    allocator: Allocator,
    idx: *const GgufIndex,
    tensor_name: []const u8,
    token_ids: []const u32,
    row_elems: usize,
    out_f32: []f32,
) ParseError!void {
    const entry = idx.get(tensor_name) orelse return error.MissingRequiredTensor;
    if (entry.dims[0] != row_elems) return error.InvalidTensorDims;
    if (out_f32.len < token_ids.len * row_elems) return error.TruncatedHeader;

    const row_bytes: u64 = (entry.dims[0] / entry.ggml_type.blockSize()) * entry.ggml_type.blockBytes();
    const n_rows: u64 = if (entry.n_dims >= 2) entry.dims[1] else 1;

    const Worker = struct {
        fn run(
            ix: *const GgufIndex,
            ent: GgufTensorEntry,
            tids: []const u32,
            r_elems: usize,
            r_bytes: u64,
            max_rows: u64,
            dst_all: []f32,
            start: usize,
            end: usize,
            err_slot: *?ParseError,
        ) void {
            var stack_buf: [8192]u8 = undefined;
            const raw_row: []u8 = if (r_bytes <= stack_buf.len)
                stack_buf[0..@intCast(r_bytes)]
            else
                ix.allocator.alloc(u8, @intCast(r_bytes)) catch {
                    err_slot.* = error.OutOfMemory;
                    return;
                };
            defer if (r_bytes > stack_buf.len) ix.allocator.free(raw_row);

            for (start..end) |ti| {
                const tid = tids[ti];
                if (@as(u64, tid) >= max_rows) {
                    err_slot.* = error.TokenOutOfRange;
                    return;
                }
                const off = ent.data_offset + @as(u64, tid) * r_bytes;
                ix.readShardAt(ent.shard_index, off, raw_row) catch |e| {
                    err_slot.* = e;
                    return;
                };
                dequantRowF32(raw_row, ent.ggml_type, dst_all[ti * r_elems ..][0..r_elems]) catch |e| {
                    err_slot.* = e;
                    return;
                };
            }
        }
    };

    if (token_ids.len >= 512 and entry.shard_index < idx.open_shards.len) {
        const n_workers: usize = 8;
        var threads: [n_workers - 1]?std.Thread = @splat(null);
        var errs: [n_workers]?ParseError = @splat(null);
        const chunk = (token_ids.len + n_workers - 1) / n_workers;
        for (0..n_workers - 1) |wi| {
            const s = wi * chunk;
            const e = @min(s + chunk, token_ids.len);
            if (s < e) {
                threads[wi] = std.Thread.spawn(.{}, Worker.run, .{
                    idx, entry, token_ids, row_elems, row_bytes, n_rows, out_f32, s, e, &errs[wi],
                }) catch null;
                if (threads[wi] == null) {
                    Worker.run(idx, entry, token_ids, row_elems, row_bytes, n_rows, out_f32, s, e, &errs[wi]);
                }
            }
        }
        const s_last = (n_workers - 1) * chunk;
        if (s_last < token_ids.len) {
            Worker.run(idx, entry, token_ids, row_elems, row_bytes, n_rows, out_f32, s_last, token_ids.len, &errs[n_workers - 1]);
        }
        for (threads) |mt| {
            if (mt) |t| t.join();
        }
        for (errs) |me| {
            if (me) |e| return e;
        }
        return;
    }

    const raw_row = try allocator.alloc(u8, @intCast(row_bytes));
    defer allocator.free(raw_row);
    for (token_ids, 0..) |tid, ti| {
        if (@as(u64, tid) >= n_rows) return error.TokenOutOfRange;
        const off = entry.data_offset + @as(u64, tid) * row_bytes;
        try idx.readShardAt(entry.shard_index, off, raw_row);
        try dequantRowF32(raw_row, entry.ggml_type, out_f32[ti * row_elems ..][0..row_elems]);
    }
}

/// Exact Qwen4 Layer-1 PLE Engram lookup delegating directly to the single-owner
/// `ple_hash.NgramHash` built by `pack_config.loadPackConfig` (#111).
/// Computes per-head row IDs via `nh.rowIdsFromWindow`, reads 16 x `head_dim` rows per token
/// via the cached `pack_fs.Shard` handle, and concatenates into `out_f32`. Zero unhashed fallback.
/// Parallelizes across worker threads when `token_ids.len >= 512` and shard handles are open.
pub fn readPleEngramRowsF32(
    allocator: Allocator,
    idx: *const GgufIndex,
    nh: *const ple_hash.NgramHash,
    prev_tokens: [2]u32,
    token_ids: []const u32,
    hidden_size: usize,
    out_f32: []f32,
) ParseError!void {
    const entry = idx.get("per_layer_token_embd.weight") orelse return error.MissingRequiredTensor;
    try validatePleEngramTableEntry(entry, nh, hidden_size);
    const head_dim: usize = @intCast(entry.dims[0]);
    const n_heads: usize = nh.n_heads;
    if (out_f32.len < token_ids.len * hidden_size) return error.TruncatedHeader;

    const row_bytes: u64 = (entry.dims[0] / entry.ggml_type.blockSize()) * entry.ggml_type.blockBytes();
    const n_rows: u64 = entry.dims[1];

    const Worker = struct {
        fn run(
            ix: *const GgufIndex,
            ent: GgufTensorEntry,
            nh_p: *const ple_hash.NgramHash,
            prev: [2]u32,
            tids: []const u32,
            h_sz: usize,
            hd: usize,
            n_h: usize,
            r_bytes: u64,
            max_rows: u64,
            dst_all: []f32,
            start: usize,
            end: usize,
            err_slot: *?ParseError,
        ) void {
            var stack_buf: [2048]u8 = undefined;
            const raw_row: []u8 = if (r_bytes <= stack_buf.len)
                stack_buf[0..@intCast(r_bytes)]
            else
                ix.allocator.alloc(u8, @intCast(r_bytes)) catch {
                    err_slot.* = error.OutOfMemory;
                    return;
                };
            defer if (r_bytes > stack_buf.len) ix.allocator.free(raw_row);

            var row_ids: [16]i64 = undefined;
            for (start..end) |ti| {
                const tok = tids[ti];
                const p1 = if (ti >= 1) tids[ti - 1] else prev[1];
                const p2 = if (ti >= 2) tids[ti - 2] else if (ti == 1) prev[1] else prev[0];
                const win = [_]u32{ tok, p1, p2 };
                nh_p.rowIdsFromWindow(&win, &row_ids);

                for (0..n_h) |h_i| {
                    if (row_ids[h_i] < 0) {
                        err_slot.* = error.TokenOutOfRange;
                        return;
                    }
                    const row_idx: u64 = @intCast(row_ids[h_i]);
                    if (row_idx >= max_rows) {
                        err_slot.* = error.TokenOutOfRange;
                        return;
                    }
                    const off = ent.data_offset + row_idx * r_bytes;
                    ix.readShardAt(ent.shard_index, off, raw_row) catch |e| {
                        err_slot.* = e;
                        return;
                    };
                    const dst = dst_all[ti * h_sz + h_i * hd ..][0..hd];
                    dequantRowF32(raw_row, ent.ggml_type, dst) catch |e| {
                        err_slot.* = e;
                        return;
                    };
                }
            }
        }
    };

    if (token_ids.len >= 512 and entry.shard_index < idx.open_shards.len) {
        const n_workers: usize = 8;
        var threads: [n_workers - 1]?std.Thread = @splat(null);
        var errs: [n_workers]?ParseError = @splat(null);
        const chunk = (token_ids.len + n_workers - 1) / n_workers;
        for (0..n_workers - 1) |wi| {
            const s = wi * chunk;
            const e = @min(s + chunk, token_ids.len);
            if (s < e) {
                threads[wi] = std.Thread.spawn(.{}, Worker.run, .{
                    idx, entry, nh, prev_tokens, token_ids, hidden_size, head_dim, n_heads, row_bytes, n_rows, out_f32, s, e, &errs[wi],
                }) catch null;
                if (threads[wi] == null) {
                    Worker.run(idx, entry, nh, prev_tokens, token_ids, hidden_size, head_dim, n_heads, row_bytes, n_rows, out_f32, s, e, &errs[wi]);
                }
            }
        }
        const s_last = (n_workers - 1) * chunk;
        if (s_last < token_ids.len) {
            Worker.run(idx, entry, nh, prev_tokens, token_ids, hidden_size, head_dim, n_heads, row_bytes, n_rows, out_f32, s_last, token_ids.len, &errs[n_workers - 1]);
        }
        for (threads) |mt| {
            if (mt) |t| t.join();
        }
        for (errs) |me| {
            if (me) |e| return e;
        }
        return;
    }

    const raw_row = try allocator.alloc(u8, @intCast(row_bytes));
    defer allocator.free(raw_row);

    var p2: u32 = prev_tokens[0];
    var p1: u32 = prev_tokens[1];
    var row_ids: [16]i64 = undefined;

    for (token_ids, 0..) |tok, ti| {
        const win = [_]u32{ tok, p1, p2 };
        nh.rowIdsFromWindow(&win, &row_ids);

        for (0..n_heads) |h_i| {
            if (row_ids[h_i] < 0) return error.TokenOutOfRange;
            const row_idx: u64 = @intCast(row_ids[h_i]);
            if (row_idx >= n_rows) return error.TokenOutOfRange;
            const off = entry.data_offset + row_idx * row_bytes;
            try idx.readShardAt(entry.shard_index, off, raw_row);
            const dst = out_f32[ti * hidden_size + h_i * head_dim ..][0..head_dim];
            try dequantRowF32(raw_row, entry.ggml_type, dst);
        }
        p2 = p1;
        p1 = tok;
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

fn appendU32(list: *std.ArrayList(u8), alloc: Allocator, v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try list.appendSlice(alloc, &b);
}

fn appendU64(list: *std.ArrayList(u8), alloc: Allocator, v: u64) !void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    try list.appendSlice(alloc, &b);
}

fn appendStr(list: *std.ArrayList(u8), alloc: Allocator, s: []const u8) !void {
    try appendU64(list, alloc, s.len);
    try list.appendSlice(alloc, s);
}

test "gguf_weights: parses GGUF v3 header with IQ4_XS, Q4_K, Q5_K, Q6_K, Q4_0, BF16 and rejects malformed inputs" {
    const a = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);

    try buf.appendSlice(a, &GGUF_MAGIC);
    try appendU32(&buf, a, 3); // version 3
    try appendU64(&buf, a, 3); // 3 tensors
    try appendU64(&buf, a, 2); // 2 kv entries

    // KV 0: general.alignment = 64
    try appendStr(&buf, a, "general.alignment");
    try appendU32(&buf, a, @backingInt(GgufValType.u32_t));
    try appendU32(&buf, a, 64);

    // KV 1: general.architecture = "qwen4"
    try appendStr(&buf, a, "general.architecture");
    try appendU32(&buf, a, @backingInt(GgufValType.string_t));
    try appendStr(&buf, a, "qwen4");

    // Tensor 0: IQ4_XS [2048, 512] -> 2048/256 * 136 * 512 = 557,056 bytes
    try appendStr(&buf, a, "blk.0.ffn_gate_exps.weight");
    try appendU32(&buf, a, 2);
    try appendU64(&buf, a, 2048);
    try appendU64(&buf, a, 512);
    try appendU32(&buf, a, @backingInt(GgmlType.iq4_xs));
    try appendU64(&buf, a, 0);

    // Tensor 1: Q6_K [512, 2048] -> 512/256 * 210 * 2048 = 860,160 bytes
    try appendStr(&buf, a, "blk.0.ffn_down_exps.weight");
    try appendU32(&buf, a, 2);
    try appendU64(&buf, a, 512);
    try appendU64(&buf, a, 2048);
    try appendU32(&buf, a, @backingInt(GgmlType.q6_k));
    try appendU64(&buf, a, 557_056);

    // Tensor 2: Q4_0 [2048, 248320] -> 2048/32 * 18 * 248320 = 286,064,640 bytes
    try appendStr(&buf, a, "output.weight");
    try appendU32(&buf, a, 2);
    try appendU64(&buf, a, 2048);
    try appendU64(&buf, a, 248_320);
    try appendU32(&buf, a, @backingInt(GgmlType.q4_0));
    try appendU64(&buf, a, 557_056 + 860_160);

    var m = try parseGgufHeader(a, buf.items, 0);
    defer m.deinit();

    try std.testing.expectEqual(@as(u32, 3), m.version);
    try std.testing.expectEqual(@as(u64, 64), m.alignment);
    try std.testing.expectEqual(@as(usize, 3), m.tensors.len);
    try std.testing.expectEqual(@as(u64, 557_056), m.tensors[0].byte_len);
    try std.testing.expectEqual(GgmlType.iq4_xs, m.tensors[0].ggml_type);
    try std.testing.expectEqual(@as(u64, 860_160), m.tensors[1].byte_len);
    try std.testing.expectEqual(@as(u64, 286_064_640), m.tensors[2].byte_len);
    try std.testing.expectEqual(m.data_start, m.tensors[0].data_offset);

    // Fail-closed negative checks: bad magic & truncated header
    var bad = try a.dupe(u8, buf.items);
    defer a.free(bad);
    bad[0] = 'X';
    try std.testing.expectError(error.BadMagic, parseGgufHeader(a, bad, 0));
    try std.testing.expectError(error.TruncatedHeader, parseGgufHeader(a, buf.items[0..10], 0));

    // Exact dequantRowF32 checks for Q5_K (token_embd.weight) and IQ4_NL (per_layer_token_embd.weight).
    {
        var iq4_blk: [18]u8 = @splat(0);
        std.mem.writeInt(u16, iq4_blk[0..2], @bitCast(@as(f16, 1.0)), .little);
        iq4_blk[2] = 0xF0; // lo=0 -> -127, hi=15 -> +113
        var out32: [32]f32 = undefined;
        try dequantRowF32(&iq4_blk, .iq4_nl, &out32);
        try std.testing.expectEqual(@as(f32, -127.0), out32[0]);
        try std.testing.expectEqual(@as(f32, 113.0), out32[16]);

        var q5k_blk: [176]u8 = @splat(0);
        std.mem.writeInt(u16, q5k_blk[0..2], @bitCast(@as(f16, 1.0)), .little); // d=1
        std.mem.writeInt(u16, q5k_blk[2..4], @bitCast(@as(f16, 0.5)), .little); // dmin=0.5
        q5k_blk[4] = 2; // sc0 = 2
        q5k_blk[8] = 4; // mn0 = 4 => m1 = 2.0
        q5k_blk[16] = 1; // qh[0] bit 0 = 1 => +16 for elem 0
        q5k_blk[48] = 0x03; // lo=3 => q = 3 + 16 = 19 => 2*19 - 2 = 36
        var out256: [256]f32 = undefined;
        try dequantRowF32(&q5k_blk, .q5_k, &out256);
        try std.testing.expectEqual(@as(f32, 36.0), out256[0]);
    }
}

test "gguf_weights: E11 role-format gate accepts real Qwen4 layout and refuses unsupported per-tensor formats" {
    const a = std.testing.allocator;
    const cfg = @import("served_model.zig").withServedSizes(.{
        .pack_format = .rdna_gguf,
        .num_hidden_layers = 4, // 3 GDN + 1 QSA (layer 3)
        .vocab_size = 1024,
        .full_attention_interval = 4,
    });

    var idx: GgufIndex = .{
        .allocator = a,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .has_ple_table = false,
        .has_mtp_tensors = false,
        .has_dflash2_tensors = false,
    };
    defer {
        var it = idx.tensors.keyIterator();
        while (it.next()) |k| a.free(k.*);
        idx.tensors.deinit(a);
    }

    const put = struct {
        fn add1(alloc: Allocator, map: *std.StringHashMapUnmanaged(GgufTensorEntry), name: []const u8, gt: GgmlType, d0: u64) !void {
            const dup = try alloc.dupe(u8, name);
            try map.put(alloc, dup, .{
                .name = dup,
                .n_dims = 1,
                .dims = .{ d0, 1, 1, 1 },
                .ggml_type = gt,
                .data_offset = 0,
                .byte_len = 256,
                .shard_index = 0,
            });
        }
        fn add2(alloc: Allocator, map: *std.StringHashMapUnmanaged(GgufTensorEntry), name: []const u8, gt: GgmlType, d0: u64, d1: u64) !void {
            const dup = try alloc.dupe(u8, name);
            try map.put(alloc, dup, .{
                .name = dup,
                .n_dims = 2,
                .dims = .{ d0, d1, 1, 1 },
                .ggml_type = gt,
                .data_offset = 0,
                .byte_len = 256,
                .shard_index = 0,
            });
        }
        fn add3(alloc: Allocator, map: *std.StringHashMapUnmanaged(GgufTensorEntry), name: []const u8, gt: GgmlType, d0: u64, d1: u64, d2: u64) !void {
            const dup = try alloc.dupe(u8, name);
            try map.put(alloc, dup, .{
                .name = dup,
                .n_dims = 3,
                .dims = .{ d0, d1, d2, 1 },
                .ggml_type = gt,
                .data_offset = 0,
                .byte_len = 256,
                .shard_index = 0,
            });
        }
    };

    try put.add2(a, &idx.tensors, "token_embd.weight", .q5_k, 2048, 1024);
    try put.add2(a, &idx.tensors, "output.weight", .q4_0, 2048, 1024);
    try put.add1(a, &idx.tensors, "output_hc_norm.weight", .f32, 8192);
    try put.add2(a, &idx.tensors, "output_hc_down.weight", .q8_0, 8192, 256);
    try put.add2(a, &idx.tensors, "output_hc_up.weight", .q8_0, 256, 8192);

    var nbuf: [128]u8 = undefined;
    for (0..cfg.num_hidden_layers) |l| {
        try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_attn_norm.weight", .{l}), .f32, 8192);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_attn_down_inject.weight", .{l}), .q8_0, 8192, 260);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_attn_up.weight", .{l}), .q8_0, 256, 8192);
        try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_ffn_norm.weight", .{l}), .f32, 8192);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_ffn_down_inject.weight", .{l}), .q8_0, 8192, 260);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_ffn_up.weight", .{l}), .q8_0, 256, 8192);
        if (cfg.isFullAttnLayer(@intCast(l))) {
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_q.weight", .{l}), .q4_0, 2048, 8192);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k.weight", .{l}), .q4_0, 2048, 512);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_v.weight", .{l}), .q4_0, 2048, 512);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_output.weight", .{l}), .q4_0, 4096, 2048);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_q_norm.weight", .{l}), .f32, 256);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k_norm.weight", .{l}), .f32, 256);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.indexer.q_proj.weight", .{l}), .bf16, 2048, 512);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.indexer.k_proj.weight", .{l}), .bf16, 2048, 128);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.indexer.q_norm.weight", .{l}), .f32, 128);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.indexer.k_norm.weight", .{l}), .f32, 128);
        } else {
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_qkv_gate.weight", .{l}), .q4_0, 2048, 12288);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_beta_alpha.weight", .{l}), .q8_0, 2048, 64);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_conv1d.weight", .{l}), .f32, 4, 8192);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_out.weight", .{l}), .q4_0, 4096, 2048);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_dt.bias", .{l}), .f32, 32);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_a", .{l}), .f32, 32);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_norm.weight", .{l}), .f32, 128);
        }
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate_inp.weight", .{l}), .bf16, 2048, 256);
        try put.add3(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate_exps.weight", .{l}), if (l == 0) .iq4_xs else .q4_k, 2048, 512, 256);
        try put.add3(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_up_exps.weight", .{l}), if (l == 0) .iq4_xs else .q4_k, 2048, 512, 256);
        try put.add3(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_down_exps.weight", .{l}), .q5_k, 512, 2048, 256);
        try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}), .f32, 2048);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate_shexp.weight", .{l}), .q4_0, 2048, 512);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_up_shexp.weight", .{l}), .q4_0, 2048, 512);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_down_shexp.weight", .{l}), .q4_0, 512, 2048);
    }

    var why: config.ParseRefusal = .{};
    const sizes = "; the GGUF metadata gives 4 layers (qwen4exp.block_count without the MTP layers) and 1024 tokens (tokenizer.ggml.tokens)";

    // Real Qwen4 per-tensor format layout passes.
    try validateQwen4GgufIndex(&idx, cfg, null, &why);

    // E11 mutants: Q6_K output.weight, BF16 ssm_beta_alpha, Q5_K attn_q, mismatched gate/up exps MUST fail closed.
    idx.tensors.getPtr("output.weight").?.ggml_type = .q6_k;
    try std.testing.expectError(error.UnsupportedGgmlType, validateQwen4GgufIndex(&idx, cfg, null, &why));
    try std.testing.expectEqualStrings("output.weight: type q6_k, expected q4_0 or q8_0", why.slice());
    idx.tensors.getPtr("output.weight").?.ggml_type = .q4_0;

    idx.tensors.getPtr("blk.0.ssm_beta_alpha.weight").?.ggml_type = .bf16;
    try std.testing.expectError(error.UnsupportedGgmlType, validateQwen4GgufIndex(&idx, cfg, null, &why));
    idx.tensors.getPtr("blk.0.ssm_beta_alpha.weight").?.ggml_type = .q8_0;

    idx.tensors.getPtr("blk.3.attn_q.weight").?.ggml_type = .q5_k;
    try std.testing.expectError(error.UnsupportedGgmlType, validateQwen4GgufIndex(&idx, cfg, null, &why));
    idx.tensors.getPtr("blk.3.attn_q.weight").?.ggml_type = .q4_0;

    idx.tensors.getPtr("blk.0.ffn_up_exps.weight").?.ggml_type = .q4_k;
    try std.testing.expectError(error.UnsupportedGgmlType, validateQwen4GgufIndex(&idx, cfg, null, &why));
    try std.testing.expectEqualStrings("blk.0.ffn_up_exps.weight: type q4_k, expected iq4_xs as in blk.0.ffn_gate_exps.weight", why.slice());
    idx.tensors.getPtr("blk.0.ffn_up_exps.weight").?.ggml_type = .iq4_xs;

    // #69 P0-6 mutants: wrong tensor dimensions, missing QSA indexer when configured, and missing PLE when cfg.has_ple MUST fail closed.
    idx.tensors.getPtr("blk.3.attn_q.weight").?.dims[1] = 4096;
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg, null, &why));
    idx.tensors.getPtr("blk.3.attn_q.weight").?.dims[1] = 8192;

    idx.tensors.getPtr("output.weight").?.dims[1] = 512;
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg, null, &why));
    try std.testing.expectEqualStrings("output.weight: shape { 2048, 512 }, expected { 2048, 1024 }" ++ sizes, why.slice());
    idx.tensors.getPtr("output.weight").?.dims[1] = 1024;

    var more_layers = cfg;
    more_layers.num_hidden_layers = 5;
    try std.testing.expectError(error.MissingRequiredTensor, validateQwen4GgufIndex(&idx, more_layers, null, &why));
    try std.testing.expect(std.mem.startsWith(u8, why.slice(), "blk.4.hc_attn_norm.weight: the tensor is missing; the GGUF metadata gives 5 layers"));

    var cfg_ple = cfg;
    cfg_ple.has_ple = true;
    try std.testing.expectError(error.MissingRequiredTensor, validateQwen4GgufIndex(&idx, cfg_ple, null, &why));

    // B6 + #111: 128-wide Engram PLE table without NgramHash or shorter than total_rows MUST fail closed.
    try put.add2(a, &idx.tensors, "per_layer_token_embd.weight", .iq4_nl, 128, 160_003_584);
    try put.add2(a, &idx.tensors, "blk.1.ple_key.weight", .bf16, 2048, 8192);
    try put.add2(a, &idx.tensors, "blk.1.ple_value.weight", .bf16, 2048, 2048);
    try put.add2(a, &idx.tensors, "blk.1.ple_conv1d.weight", .f16, 4, 8192);
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg_ple, null, &why));
    try std.testing.expectEqualStrings("per_layer_token_embd.weight: the GGUF metadata has no hash for this table (qwen4exp.ple.*)", why.slice());

    // With single-owner NgramHash, a table 1 row short fails closed and exact required rows passes;
    // B2(c): optional ple_norm_{key,query,conv} of dims [2048] fails closed while [8192] passes.
    var test_nh: ple_hash.NgramHash = .{
        .ngram_size = 3,
        .heads_per_ngram = 8,
        .n_heads = 16,
        .eos = 248044,
        .total_rows = 160,
    };
    test_nh.multipliers = .{ 3, 5, 7, 0, 0, 0, 0, 0 };
    for (0..16) |i| {
        test_nh.offsets[i] = @intCast(i * 10);
        test_nh.vocab[i] = 10;
    }
    idx.tensors.getPtr("per_layer_token_embd.weight").?.dims = .{ 128, 159, 1, 1 };
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg_ple, test_nh, &why));
    try std.testing.expectEqualStrings("per_layer_token_embd.weight: shape { 128, 159 }, expected { 128, 160 } or more rows", why.slice());
    idx.tensors.getPtr("per_layer_token_embd.weight").?.dims = .{ 128, 160, 1, 1 };
    try validateQwen4GgufIndex(&idx, cfg_ple, test_nh, &why);

    try put.add1(a, &idx.tensors, "blk.1.ple_norm_key.weight", .f32, 2048);
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg_ple, test_nh, &why));
    idx.tensors.getPtr("blk.1.ple_norm_key.weight").?.dims[0] = 8192;
    try validateQwen4GgufIndex(&idx, cfg_ple, test_nh, &why);

    // Each tensor in turn missing, or with another shape or type: the text starts with its name (#411).
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(a);
    var keys = idx.tensors.keyIterator();
    while (keys.next()) |k| try names.append(a, k.*);
    for (names.items) |name| {
        const good = idx.get(name).?;
        for (std.enums.values(enum { missing, half_row, extra_dim, unknown_type })) |fault| {
            defer idx.tensors.putAssumeCapacity(name, good);
            var bad = good;
            switch (fault) {
                .missing => _ = idx.tensors.remove(name),
                .half_row => bad.dims[0] /= 2,
                .extra_dim => bad.n_dims += 1,
                .unknown_type => bad.ggml_type = .i8,
            }
            if (fault != .missing) idx.tensors.putAssumeCapacity(name, bad);
            errdefer std.debug.print("{s} {s}: '{s}'\n", .{ @tagName(fault), name, why.slice() });
            why.len = 0;
            const result = validateQwen4GgufIndex(&idx, cfg_ple, test_nh, &why);
            if (fault == .missing and std.mem.indexOf(u8, name, ".ple_norm_") != null) {
                try result; // optional
                continue;
            }
            try std.testing.expect(std.meta.isError(result));
            try std.testing.expect(std.mem.startsWith(u8, why.slice(), name) and why.slice()[name.len] == ':');
        }
    }

    // #111: Unhashed [h, vocab] PLE table MUST fail closed (no silent unhashed fallback).
    idx.tensors.getPtr("per_layer_token_embd.weight").?.dims = .{ 2048, 1024, 1, 1 };
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg_ple, test_nh, &why));
    idx.tensors.getPtr("per_layer_token_embd.weight").?.dims = .{ 128, 160, 1, 1 };

    var cfg_ple_k6 = cfg_ple;
    cfg_ple_k6.ple_conv_kernel = 6;
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg_ple_k6, test_nh, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.slice(), "conv_kernel") != null);

    idx.tensors.getPtr("blk.1.ple_conv1d.weight").?.dims[0] = 6;
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg_ple, test_nh, &why));
    idx.tensors.getPtr("blk.1.ple_conv1d.weight").?.dims[0] = 4;

    const removed_iq = idx.tensors.fetchRemove("blk.3.indexer.q_proj.weight").?;
    defer a.free(removed_iq.key);
    try std.testing.expectError(error.MissingRequiredTensor, validateQwen4GgufIndex(&idx, cfg_ple, test_nh, &why));
}

test "gguf_weights: #69 indexGgufDir rejects truncated shard payload and computes exact alignedDeviceWeightBytes" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();

    // Build a valid header claiming two small F32 tensors (12 bytes + 16 bytes), then test both
    // header-only truncation (data_start > stat.size) and per-tensor end_off truncation (B4).
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, &GGUF_MAGIC);
    try appendU32(&buf, a, 3);
    try appendU64(&buf, a, 2); // 2 tensors
    try appendU64(&buf, a, 0); // 0 kv

    try appendStr(&buf, a, "blk.0.ssm_a");
    try appendU32(&buf, a, 1);
    try appendU64(&buf, a, 3); // 12 bytes
    try appendU32(&buf, a, @backingInt(GgmlType.f32));
    try appendU64(&buf, a, 0);

    try appendStr(&buf, a, "blk.0.ssm_dt.bias");
    try appendU32(&buf, a, 1);
    try appendU64(&buf, a, 4); // 16 bytes
    try appendU32(&buf, a, @backingInt(GgmlType.f32));
    try appendU64(&buf, a, 32);

    const data_start = std.mem.alignForward(u64, buf.items.len, DEFAULT_ALIGNMENT);
    const partial_size = data_start + 32; // header + tensor 0 complete, tensor 1 [32..48) missing!
    const full_size = data_start + 32 + 16;

    const tmp_dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_dir_path);

    // 1) Header-only file (stat.size < data_start) MUST fail closed with TruncatedHeader.
    {
        var f = try tmp.dir.createFile(io, "shard.gguf", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, buf.items);
    }
    try std.testing.expectError(error.TruncatedHeader, indexGgufDir(a, tmp_dir_path));

    // 2) B4 red-first check: stat.size == data_start + 32 (passes data_start <= stat.size and tensor 0,
    //    but tensor 1's end_off = data_start + 48 > stat.size) MUST fail closed with TruncatedHeader.
    try buf.appendNTimes(a, 0, @intCast(partial_size - buf.items.len));
    {
        var f = try tmp.dir.createFile(io, "shard.gguf", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, buf.items);
    }
    try std.testing.expectError(error.TruncatedHeader, indexGgufDir(a, tmp_dir_path));

    // 3) Full shard passes and alignedDeviceWeightBytes(256) equals exact aligned upload size (256 + 16 = 272).
    try buf.appendNTimes(a, 0, @intCast(full_size - buf.items.len));
    {
        var f = try tmp.dir.createFile(io, "shard.gguf", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, buf.items);
    }
    var idx = try indexGgufDir(a, tmp_dir_path);
    defer idx.deinit();
    try std.testing.expectEqual(@as(u64, 28), idx.activeDeviceWeightBytes());
    try std.testing.expectEqual(@as(u64, 256 + 16), try idx.alignedDeviceWeightBytes(256));

    // 4) Symlinked .gguf shards (e.g. HF cache directories) are discovered and indexed identically.
    var link_tmp = std.testing.tmpDir(.{});
    defer link_tmp.cleanup();
    const shard_abs = try tmp.dir.realPathFileAlloc(io, "shard.gguf", a);
    defer a.free(shard_abs);
    try link_tmp.dir.symLink(io, shard_abs, "linked.gguf", .{});
    const link_dir_path = try link_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(link_dir_path);
    try std.testing.expect(try probeGgufWeights(a, link_dir_path));
    var link_idx = try indexGgufDir(a, link_dir_path);
    defer link_idx.deinit();
    try std.testing.expectEqual(@as(u64, 256 + 16), try link_idx.alignedDeviceWeightBytes(256));
}

test "gguf_weights: readTokenRowsF32 fails closed with TokenOutOfRange on tid >= n_rows (N4)" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Write a tiny 2-row x 4-elem F32 shard.
    const rows = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    {
        const io = std.Io.Threaded.global_single_threaded.io();
        var f = try tmp.dir.createFile(io, "tiny.gguf", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, std.mem.sliceAsBytes(&rows));
    }

    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);

    var pack = try pack_fs.ModelPack.open(a, dir_path);
    defer pack.deinit();
    const names = [_][]u8{@constCast("tiny.gguf")};
    var idx: GgufIndex = .{
        .allocator = a,
        .pack = pack,
        .shard_names = @constCast(&names),
        .manifests = &.{},
        .tensors = .empty,
        .has_ple_table = false,
        .has_mtp_tensors = false,
        .has_dflash2_tensors = false,
    };
    defer idx.tensors.deinit(a);

    try idx.tensors.put(a, "token_embd.weight", .{
        .name = @constCast("token_embd.weight"),
        .n_dims = 2,
        .dims = .{ 4, 2, 1, 1 },
        .ggml_type = .f32,
        .data_offset = 0,
        .byte_len = @sizeOf(@TypeOf(rows)),
        .shard_index = 0,
    });

    var out: [4]f32 = undefined;
    try readTokenRowsF32(a, &idx, "token_embd.weight", &.{1}, 4, &out);
    try std.testing.expectEqual(@as(f32, 5.0), out[0]);
    try std.testing.expectEqual(@as(f32, 8.0), out[3]);

    // N4: Out-of-range token ID MUST return error.TokenOutOfRange (never clamp to row 0).
    try std.testing.expectError(error.TokenOutOfRange, readTokenRowsF32(a, &idx, "token_embd.weight", &.{2}, 4, &out));
    try std.testing.expectError(error.TokenOutOfRange, readTokenRowsF32(a, &idx, "token_embd.weight", &.{999}, 4, &out));
}

test "gguf_weights (#111 B1/B2): quickformats metadata, loadConfigFromGgufDir, ple_hash parity, and Engram/ple_norm validator refusals" {
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // 1. Build a GGUF v3 shard with `qwen4exp` scalar + array metadata and verify
    //    `parseGgufHeader` / `loadConfigFromGgufDir` read every field via `quickformats.gguf.GgufFile`.
    const eos: u32 = 248044;
    const nh_ref = try ple_hash.NgramHash.init(248320, 3, 8, 17, 1, 1234, 0, eos);
    var req_rows: u64 = 0;
    for (0..16) |i| {
        const off_u: u64 = @intCast(nh_ref.offsets[i]);
        const voc_u: u64 = @intCast(nh_ref.vocab[i]);
        req_rows = @max(req_rows, off_u + voc_u);
    }

    // Populate each of `req_rows` x 128 F32 rows with its exact row index so `readPleEngramRowsF32`
    // proves bit-exact hash parity with `ple_hash.NgramHash.rowIdsFromWindow`.
    const ple_table = try a.alloc(f32, @intCast(req_rows * 128));
    defer a.free(ple_table);
    for (0..@as(usize, @intCast(req_rows))) |ri| {
        for (0..128) |ci| {
            ple_table[ri * 128 + ci] = @as(f32, @floatFromInt(ri)) + @as(f32, @floatFromInt(ci)) * 0.001;
        }
    }
    const dummy_out = try a.alloc(f32, 2048 * 32);
    defer a.free(dummy_out);
    @memset(dummy_out, 0.0);

    var gbuf: std.ArrayList(u8) = .empty;
    defer gbuf.deinit(a);
    const kv_add = struct {
        fn str(l: *std.ArrayList(u8), alloc: Allocator, k: []const u8, v: []const u8) !void {
            try appendStr(l, alloc, k);
            try appendU32(l, alloc, @backingInt(GgufValType.string_t));
            try appendStr(l, alloc, v);
        }
        fn u32v(l: *std.ArrayList(u8), alloc: Allocator, k: []const u8, v: u32) !void {
            try appendStr(l, alloc, k);
            try appendU32(l, alloc, @backingInt(GgufValType.u32_t));
            try appendU32(l, alloc, v);
        }
        fn f32v(l: *std.ArrayList(u8), alloc: Allocator, k: []const u8, v: f32) !void {
            try appendStr(l, alloc, k);
            try appendU32(l, alloc, @backingInt(GgufValType.f32_t));
            try appendU32(l, alloc, @bitCast(v));
        }
        fn arrI32(l: *std.ArrayList(u8), alloc: Allocator, k: []const u8, vals: []const i32) !void {
            try appendStr(l, alloc, k);
            try appendU32(l, alloc, @backingInt(GgufValType.array_t));
            try appendU32(l, alloc, @backingInt(GgufValType.i32_t));
            try appendU64(l, alloc, vals.len);
            for (vals) |v| try appendU32(l, alloc, @bitCast(v));
        }
        fn arrU64(l: *std.ArrayList(u8), alloc: Allocator, k: []const u8, vals: []const i64) !void {
            try appendStr(l, alloc, k);
            try appendU32(l, alloc, @backingInt(GgufValType.array_t));
            try appendU32(l, alloc, @backingInt(GgufValType.u64_t));
            try appendU64(l, alloc, vals.len);
            for (vals) |v| try appendU64(l, alloc, @bitCast(v));
        }
    };

    try gbuf.appendSlice(a, &GGUF_MAGIC);
    try appendU32(&gbuf, a, 3);
    try appendU64(&gbuf, a, 2); // 2 tensors
    try appendU64(&gbuf, a, 28); // 28 KV entries

    try kv_add.str(&gbuf, a, "general.architecture", "qwen4exp");
    try kv_add.u32v(&gbuf, a, "qwen4exp.block_count", 41);
    try kv_add.u32v(&gbuf, a, "qwen4exp.nextn_predict_layers", 1);
    try kv_add.u32v(&gbuf, a, "qwen4exp.embedding_length", 2048);
    try kv_add.u32v(&gbuf, a, "qwen4exp.attention.head_count", 16);
    try kv_add.u32v(&gbuf, a, "qwen4exp.attention.head_count_kv", 2);
    try kv_add.u32v(&gbuf, a, "qwen4exp.attention.key_length", 256);
    try kv_add.u32v(&gbuf, a, "qwen4exp.context_length", 65536);
    try kv_add.f32v(&gbuf, a, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    try kv_add.f32v(&gbuf, a, "qwen4exp.rope.freq_base", 10_000_000.0);
    try kv_add.u32v(&gbuf, a, "qwen4exp.rope.dimension_count", 64);
    try kv_add.u32v(&gbuf, a, "qwen4exp.full_attention_interval", 4);
    try kv_add.u32v(&gbuf, a, "qwen4exp.hyper_connection.count", 4);
    try kv_add.u32v(&gbuf, a, "qwen4exp.hyper_connection.low_rank", 256);
    try kv_add.u32v(&gbuf, a, "qwen4exp.expert_count", 256);
    try kv_add.u32v(&gbuf, a, "qwen4exp.expert_used_count", 8);
    try kv_add.u32v(&gbuf, a, "qwen4exp.expert_feed_forward_length", 512);
    try kv_add.u32v(&gbuf, a, "qwen4exp.expert_shared_feed_forward_length", 512);
    try kv_add.u32v(&gbuf, a, "qwen4exp.ple.conv_kernel", 4);
    try kv_add.arrI32(&gbuf, a, "qwen4exp.ple.layers", &.{1});
    try kv_add.u32v(&gbuf, a, "qwen4exp.ple.eos_token_id", eos);
    try kv_add.u32v(&gbuf, a, "qwen4exp.ple.ngram_size", 3);
    try kv_add.u32v(&gbuf, a, "qwen4exp.ple.heads_per_ngram", 8);
    try kv_add.u32v(&gbuf, a, "qwen4exp.embedding_length_per_layer_input", 128);
    try kv_add.arrU64(&gbuf, a, "qwen4exp.ple.layer_multipliers", nh_ref.multipliers[0..3]);
    try kv_add.arrU64(&gbuf, a, "qwen4exp.ple.head_offsets", nh_ref.offsets[0..16]);
    try kv_add.arrU64(&gbuf, a, "qwen4exp.ple.head_vocab_sizes", nh_ref.vocab[0..16]);
    try kv_add.u32v(&gbuf, a, "tokenizer.ggml.eos_token_id", 248046);

    const ple_bytes = std.mem.sliceAsBytes(ple_table);
    const out_bytes = std.mem.sliceAsBytes(dummy_out);
    const out_rel_off = std.mem.alignForward(u64, ple_bytes.len, DEFAULT_ALIGNMENT);

    try appendStr(&gbuf, a, "per_layer_token_embd.weight");
    try appendU32(&gbuf, a, 2);
    try appendU64(&gbuf, a, 128);
    try appendU64(&gbuf, a, req_rows);
    try appendU32(&gbuf, a, @backingInt(GgmlType.f32));
    try appendU64(&gbuf, a, 0);

    try appendStr(&gbuf, a, "output.weight");
    try appendU32(&gbuf, a, 2);
    try appendU64(&gbuf, a, 2048);
    try appendU64(&gbuf, a, 32);
    try appendU32(&gbuf, a, @backingInt(GgmlType.f32));
    try appendU64(&gbuf, a, out_rel_off);

    const data_start = std.mem.alignForward(usize, gbuf.items.len, DEFAULT_ALIGNMENT);
    try gbuf.appendNTimes(a, 0, data_start - gbuf.items.len);
    try gbuf.appendSlice(a, ple_bytes);
    try gbuf.appendNTimes(a, 0, @as(usize, @intCast(out_rel_off)) - ple_bytes.len);
    try gbuf.appendSlice(a, out_bytes);

    {
        var f = try tmp.dir.createFile(io, "model.gguf", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, gbuf.items);
    }
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);

    // 1. Verify readPleEngramRowsF32 matches ple_hash.NgramHash.rowIdsFromWindow across BOS & EOS cut.
    var idx = try indexGgufDir(a, dir_path);
    defer idx.deinit();
    const seq = [_]u32{ 11, eos, 29, 41 };
    const out_rows = try a.alloc(f32, seq.len * 2048);
    defer a.free(out_rows);
    try readPleEngramRowsF32(a, &idx, &nh_ref, .{ eos, 7 }, &seq, 2048, out_rows);

    var p2: u32 = eos;
    var p1: u32 = 7;
    var expected_ids: [16]i64 = undefined;
    for (seq, 0..) |tok, ti| {
        nh_ref.rowIdsFromWindow(&.{ tok, p1, p2 }, &expected_ids);
        for (0..16) |hi| {
            const got = out_rows[ti * 2048 + hi * 128];
            try std.testing.expectEqual(@as(f32, @floatFromInt(expected_ids[hi])), got);
        }
        p2 = p1;
        p1 = tok;
    }

    // 2. B2(b) red-first: Engram table shorter than `nh.total_rows` MUST be refused at validate time.
    var short_ent = idx.get("per_layer_token_embd.weight").?;
    short_ent.dims[1] = req_rows - 1;
    try std.testing.expectError(error.InvalidTensorDims, validatePleEngramTableEntry(short_ent, &nh_ref, 2048));
    short_ent.dims[1] = req_rows;
    try validatePleEngramTableEntry(short_ent, &nh_ref, 2048);

    // 4. B2(c) red-first: ple_norm_{key,query,conv} with dims [h] (2048) instead of [4*h] (8192)
    //    MUST fail closed at validate time (qs_fusion_hc_norm_q8_f32 reads 4*h floats).
    var norm_idx: GgufIndex = .{
        .allocator = a,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .has_ple_table = false,
        .has_mtp_tensors = false,
        .has_dflash2_tensors = false,
    };
    defer norm_idx.tensors.deinit(a);
    try norm_idx.tensors.put(a, "blk.1.ple_norm_key.weight", .{
        .name = @constCast("blk.1.ple_norm_key.weight"),
        .n_dims = 1,
        .dims = .{ 2048, 1, 1, 1 },
        .ggml_type = .f32,
        .data_offset = 0,
        .byte_len = 2048 * 4,
        .shard_index = 0,
    });
    var why: config.ParseRefusal = .{};
    const c: TensorContract = .{ .idx = &norm_idx, .cfg = .{}, .why = &why };
    try std.testing.expectError(error.InvalidTensorDims, c.requireIfPresent("blk.1.ple_norm_key.weight", .{ .d1 = 8192 }, .{ .exact = .f32 }));
    norm_idx.tensors.getPtr("blk.1.ple_norm_key.weight").?.dims[0] = 8192;
    try c.requireIfPresent("blk.1.ple_norm_key.weight", .{ .d1 = 8192 }, .{ .exact = .f32 });
}
