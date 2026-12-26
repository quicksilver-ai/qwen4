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
const qf = @import("quickformats");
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

pub const GgufPleMeta = struct {
    eos_token_id: u32 = 248044,
    ngram_size: u32 = 3,
    heads_per_ngram: u32 = 8,
    head_dim: u32 = 128,
    has_multipliers: bool = false,
    has_offsets: bool = false,
    has_vocab_sizes: bool = false,
    multipliers: [3]u64 = .{ 0, 0, 0 },
    head_offsets: [16]u64 = @splat(0),
    head_vocab_sizes: [16]u64 = @splat(0),

    pub fn isComplete(self: GgufPleMeta) bool {
        return self.has_multipliers and self.has_offsets and self.has_vocab_sizes and
            self.ngram_size == 3 and self.heads_per_ngram == 8 and self.head_dim > 0;
    }

    /// Exact minimum table row count required by every head (`max_i (head_offsets[i] + head_vocab_sizes[i])`).
    /// Single-owner check shared by `validateQwen4GgufIndex` and `readPleEngramRowsF32` (#111 B2).
    pub fn requiredTableRows(self: GgufPleMeta) ParseError!u64 {
        if (!self.isComplete()) return error.InvalidTensorDims;
        var max_end: u64 = 0;
        for (0..16) |i| {
            const voc = self.head_vocab_sizes[i];
            const off = self.head_offsets[i];
            if (voc == 0 or voc > std.math.maxInt(i64) or off > std.math.maxInt(i64)) {
                return error.InvalidTensorDims;
            }
            const end = std.math.add(u64, off, voc) catch return error.IntegerOverflow;
            if (end > std.math.maxInt(i64)) return error.InvalidTensorDims;
            if (end > max_end) max_end = end;
        }
        if (max_end == 0) return error.InvalidTensorDims;
        return max_end;
    }

    /// Builds a single-owner `ple_hash.NgramHash` from the GGUF Engram metadata (#111 B2a).
    pub fn toNgramHash(self: GgufPleMeta) ParseError!ple_hash.NgramHash {
        const total_rows = try self.requiredTableRows();
        var nh: ple_hash.NgramHash = .{
            .ngram_size = self.ngram_size,
            .heads_per_ngram = self.heads_per_ngram,
            .n_heads = 16,
            .eos = self.eos_token_id,
            .total_rows = total_rows,
        };
        for (0..3) |i| nh.multipliers[i] = @bitCast(self.multipliers[i]);
        for (0..16) |i| {
            nh.vocab[i] = @intCast(self.head_vocab_sizes[i]);
            nh.offsets[i] = @intCast(self.head_offsets[i]);
        }
        return nh;
    }

    /// Single-owner table dimension validator shared by `validateQwen4GgufIndex` and `readPleEngramRowsF32`.
    /// Rejects any Engram table whose row count is smaller than `requiredTableRows()` at open time (#111 B2b).
    pub fn validatePleTableEntry(self: GgufPleMeta, ent: GgufTensorEntry, hidden: u64, vocab: u64) ParseError!void {
        if (ent.n_dims != 2) return error.InvalidTensorDims;
        if (ent.dims[0] == hidden and ent.dims[1] == vocab) return;
        const head_dim: u64 = @max(self.head_dim, 128);
        if (ent.dims[0] != head_dim or head_dim * 16 != hidden) return error.InvalidTensorDims;
        const req_rows = try self.requiredTableRows();
        if (ent.dims[1] < req_rows) return error.InvalidTensorDims;
    }
};

pub const GgufModelMeta = struct {
    block_count: u32 = 0,
    nextn_predict_layers: u32 = 0,
    embedding_length: u32 = 0,
    head_count: u32 = 0,
    head_count_kv: u32 = 0,
    key_length: u32 = 256,
    context_length: u32 = 1048576,
    rms_eps: f32 = 1e-6,
    rope_freq_base: f32 = 10_000_000.0,
    rope_dim_count: u32 = 64,
    full_attention_interval: u32 = 4,
    hc_count: u32 = 4,
    hc_low_rank: u32 = 256,
    expert_count: u32 = 0,
    expert_used_count: u32 = 0,
    expert_ffn_len: u32 = 0,
    shared_ffn_len: u32 = 0,
    ple_conv_kernel: u32 = 4,
    ple_layer_idx: ?u32 = null,
    indexer_head_count: u32 = 4,
    indexer_key_len: u32 = 128,
    indexer_top_k: u32 = 2048,
    tok_eos_token_id: ?u32 = null,
    tok_eot_token_id: ?u32 = null,
};

pub const GgufShardManifest = struct {
    allocator: Allocator,
    version: u32,
    alignment: u64,
    data_start: u64,
    ple_meta: GgufPleMeta = .{},
    model_meta: GgufModelMeta = .{},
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
    ple_meta: GgufPleMeta = .{},
    model_meta: GgufModelMeta = .{},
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

fn readQfArrayU64(arr: qf.gguf.ArrayInfo, out: []u64) bool {
    if (arr.len != out.len) return false;
    switch (arr.elem_type) {
        .uint64 => {
            if (arr.raw_bytes.len < out.len * 8) return false;
            for (0..out.len) |i| out[i] = std.mem.readInt(u64, arr.raw_bytes[i * 8 ..][0..8], .little);
            return true;
        },
        .int64 => {
            if (arr.raw_bytes.len < out.len * 8) return false;
            for (0..out.len) |i| out[i] = @bitCast(std.mem.readInt(i64, arr.raw_bytes[i * 8 ..][0..8], .little));
            return true;
        },
        .uint32 => {
            if (arr.raw_bytes.len < out.len * 4) return false;
            for (0..out.len) |i| out[i] = std.mem.readInt(u32, arr.raw_bytes[i * 4 ..][0..4], .little);
            return true;
        },
        .int32 => {
            if (arr.raw_bytes.len < out.len * 4) return false;
            for (0..out.len) |i| {
                const v = std.mem.readInt(i32, arr.raw_bytes[i * 4 ..][0..4], .little);
                if (v < 0) return false;
                out[i] = @intCast(v);
            }
            return true;
        },
        else => return false,
    }
}

/// Reads all GGUF metadata strictly through Quicksilver's single-owner `quickformats.gguf.GgufFile`
/// parser (`packages/quickformats/src/containers/gguf.zig`), using a KV-only prefix (`tensor_count=0`)
/// so tensor indexing can still support GGML types not yet enumerated in `quickformats` (`iq4_nl`).
fn parseMetadataViaQuickformats(
    allocator: Allocator,
    kv_prefix: []const u8,
    ple_meta: *GgufPleMeta,
    model_meta: *GgufModelMeta,
) ParseError!void {
    if (kv_prefix.len < qf.gguf.HEADER_BYTES) return error.TruncatedHeader;
    const kv_buf = try allocator.dupe(u8, kv_prefix);
    defer allocator.free(kv_buf);
    // Zero tensor_count (bytes 8..16) so quickformats parses strictly the KV metadata section.
    @memset(kv_buf[8..16], 0);

    var gf = qf.gguf.GgufFile.parseBufferWithOptions(allocator, kv_buf, .{
        .duplicate_keys = .last_wins,
        .strict_bool = false,
    }) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidMagic => error.BadMagic,
        error.UnsupportedVersion => error.UnsupportedVersion,
        error.InvalidAlignment => error.InvalidAlignment,
        error.InvalidMetadataType => error.InvalidGgufValueType,
        else => error.TruncatedHeader,
    };
    defer gf.deinit();

    if (gf.getMetadataU32("tokenizer.ggml.eos_token_id")) |v| model_meta.tok_eos_token_id = v;
    if (gf.getMetadataU32("tokenizer.ggml.eot_token_id")) |v| model_meta.tok_eot_token_id = v;

    const arch = gf.getMetadataString("general.architecture") orelse return;
    var kbuf: [160]u8 = undefined;
    const archKey = struct {
        fn fmt(buf: *[160]u8, a: []const u8, suffix: []const u8) ?[]const u8 {
            return std.fmt.bufPrint(buf, "{s}.{s}", .{ a, suffix }) catch null;
        }
    }.fmt;

    if (archKey(&kbuf, arch, "block_count")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.block_count = v;
    };
    if (archKey(&kbuf, arch, "nextn_predict_layers")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.nextn_predict_layers = v;
    };
    if (archKey(&kbuf, arch, "embedding_length")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.embedding_length = v;
    };
    if (archKey(&kbuf, arch, "attention.head_count")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.head_count = v;
    };
    if (archKey(&kbuf, arch, "attention.head_count_kv")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.head_count_kv = v;
    };
    if (archKey(&kbuf, arch, "attention.key_length")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.key_length = v;
    };
    if (archKey(&kbuf, arch, "attention.indexer.head_count")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.indexer_head_count = v;
    };
    if (archKey(&kbuf, arch, "attention.indexer.key_length")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.indexer_key_len = v;
    };
    if (archKey(&kbuf, arch, "attention.indexer.top_k")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.indexer_top_k = v;
    };
    if (archKey(&kbuf, arch, "attention.layer_norm_rms_epsilon")) |k| if (gf.getMetadataF32(k)) |v| {
        model_meta.rms_eps = v;
    };
    if (archKey(&kbuf, arch, "context_length")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.context_length = v;
    };
    if (archKey(&kbuf, arch, "full_attention_interval")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.full_attention_interval = v;
    };
    if (archKey(&kbuf, arch, "hyper_connection.count")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.hc_count = v;
    };
    if (archKey(&kbuf, arch, "hyper_connection.low_rank")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.hc_low_rank = v;
    };
    if (archKey(&kbuf, arch, "expert_count")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.expert_count = v;
    };
    if (archKey(&kbuf, arch, "expert_used_count")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.expert_used_count = v;
    };
    if (archKey(&kbuf, arch, "expert_feed_forward_length")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.expert_ffn_len = v;
    };
    if (archKey(&kbuf, arch, "expert_shared_feed_forward_length")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.shared_ffn_len = v;
    };
    if (archKey(&kbuf, arch, "rope.freq_base")) |k| if (gf.getMetadataF32(k)) |v| {
        model_meta.rope_freq_base = v;
    };
    if (archKey(&kbuf, arch, "rope.dimension_count")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.rope_dim_count = v;
    };
    if (archKey(&kbuf, arch, "ple.conv_kernel")) |k| if (gf.getMetadataU32(k)) |v| {
        model_meta.ple_conv_kernel = v;
    };
    if (archKey(&kbuf, arch, "ple.layers")) |k| if (gf.getMetadata(k)) |mv| {
        if (mv == .array) {
            var tmp_layers: [1]u64 = .{0};
            if (readQfArrayU64(mv.array, &tmp_layers) and tmp_layers[0] <= std.math.maxInt(u32)) {
                model_meta.ple_layer_idx = @intCast(tmp_layers[0]);
            }
        }
    };
    if (archKey(&kbuf, arch, "ple.eos_token_id")) |k| if (gf.getMetadataU32(k)) |v| {
        ple_meta.eos_token_id = v;
    };
    if (archKey(&kbuf, arch, "ple.ngram_size")) |k| if (gf.getMetadataU32(k)) |v| {
        ple_meta.ngram_size = v;
    };
    if (archKey(&kbuf, arch, "ple.heads_per_ngram")) |k| if (gf.getMetadataU32(k)) |v| {
        ple_meta.heads_per_ngram = v;
    };
    if (archKey(&kbuf, arch, "embedding_length_per_layer_input")) |k| if (gf.getMetadataU32(k)) |v| {
        ple_meta.head_dim = v;
    };
    if (archKey(&kbuf, arch, "ple.layer_multipliers")) |k| if (gf.getMetadata(k)) |mv| {
        if (mv == .array) ple_meta.has_multipliers = readQfArrayU64(mv.array, &ple_meta.multipliers);
    };
    if (archKey(&kbuf, arch, "ple.head_offsets")) |k| if (gf.getMetadata(k)) |mv| {
        if (mv == .array) ple_meta.has_offsets = readQfArrayU64(mv.array, &ple_meta.head_offsets);
    };
    if (archKey(&kbuf, arch, "ple.head_vocab_sizes")) |k| if (gf.getMetadata(k)) |mv| {
        if (mv == .array) ple_meta.has_vocab_sizes = readQfArrayU64(mv.array, &ple_meta.head_vocab_sizes);
    };
}

/// Parses a GGUF v2/v3 header from `bytes` (which only needs to contain the header prefix).
/// Metadata is parsed strictly via `quickformats.gguf.GgufFile`; tensor indexing stays here
/// until `quickformats` adds `iq4_nl`.
pub fn parseGgufHeader(allocator: Allocator, bytes: []const u8, shard_index: u32) ParseError!GgufShardManifest {
    var cur: Cursor = .{ .buf = bytes };
    const magic = try cur.readBytes(4);
    if (!std.mem.eql(u8, magic, &GGUF_MAGIC)) return error.BadMagic;

    const version = try cur.readInt(u32);
    if (version < 2 or version > 3) return error.UnsupportedVersion;

    const tensor_count = try cur.readInt(u64);
    const kv_count = try cur.readInt(u64);
    if (tensor_count > MAX_TENSORS_PER_SHARD or kv_count > MAX_KV_ENTRIES) return error.TooManyEntries;

    var alignment: u64 = DEFAULT_ALIGNMENT;
    for (0..@intCast(kv_count)) |_| {
        const key = try cur.readStringSlice();
        const vtype_raw = try cur.readInt(u32);
        const vtype = std.enums.fromInt(GgufValType, vtype_raw) orelse return error.InvalidGgufValueType;
        if (std.mem.eql(u8, key, "general.alignment") and vtype == .u32_t) {
            const a = try cur.readInt(u32);
            if (a == 0 or (a & (a - 1)) != 0) return error.InvalidAlignment;
            alignment = a;
        } else {
            try cur.skipValue(vtype, 0);
        }
    }

    var ple_meta: GgufPleMeta = .{};
    var model_meta: GgufModelMeta = .{};
    if (kv_count > 0) {
        try parseMetadataViaQuickformats(allocator, bytes[0..cur.pos], &ple_meta, &model_meta);
    }

    var tensors = try allocator.alloc(GgufTensorEntry, @intCast(tensor_count));
    var filled: usize = 0;
    errdefer {
        for (tensors[0..filled]) |t| allocator.free(t.name);
        allocator.free(tensors);
    }

    for (0..@intCast(tensor_count)) |ti| {
        const name_raw = try cur.readStringSlice();
        const n_dims_u32 = try cur.readInt(u32);
        if (n_dims_u32 == 0 or n_dims_u32 > 4) return error.InvalidTensorDims;
        var dims: [4]u64 = .{ 1, 1, 1, 1 };
        for (0..n_dims_u32) |di| dims[di] = try cur.readInt(u64);
        const type_raw = try cur.readInt(u32);
        const gt = GgmlType.fromU32(type_raw) orelse return error.UnsupportedGgmlType;
        const rel_offset = try cur.readInt(u64);
        const byte_len = try computeTensorByteLen(dims, @intCast(n_dims_u32), gt);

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
        t.data_offset = std.math.add(u64, data_start, t.data_offset) catch return error.IntegerOverflow;
    }

    return .{
        .allocator = allocator,
        .version = version,
        .alignment = alignment,
        .data_start = data_start,
        .ple_meta = ple_meta,
        .model_meta = model_meta,
        .tensors = tensors,
    };
}

fn requireTensor(idx: *const GgufIndex, name: []const u8) ParseError!GgufTensorEntry {
    return idx.get(name) orelse error.MissingRequiredTensor;
}

fn requireRoleFormat(idx: *const GgufIndex, name: []const u8, role: rdna_plan.TensorRole) ParseError!GgufTensorEntry {
    const ent = try requireTensor(idx, name);
    const wf = ent.ggml_type.toRdnaWeightFormat() orelse return error.UnsupportedGgmlType;
    if (rdna_plan.resolveRoleKernel(role, wf) == null) return error.UnsupportedGgmlType;
    return ent;
}

fn requireExactType(idx: *const GgufIndex, name: []const u8, expected: GgmlType) ParseError!GgufTensorEntry {
    const ent = try requireTensor(idx, name);
    if (ent.ggml_type != expected) return error.UnsupportedGgmlType;
    return ent;
}

fn requireDims1D(ent: GgufTensorEntry, d0: u64) ParseError!void {
    if (ent.n_dims != 1 or ent.dims[0] != d0) return error.InvalidTensorDims;
}

fn requireDims2D(ent: GgufTensorEntry, d0: u64, d1: u64) ParseError!void {
    if (ent.n_dims != 2 or ent.dims[0] != d0 or ent.dims[1] != d1) return error.InvalidTensorDims;
}

fn requireDims3D(ent: GgufTensorEntry, d0: u64, d1: u64, d2: u64) ParseError!void {
    if (ent.n_dims != 3 or ent.dims[0] != d0 or ent.dims[1] != d1 or ent.dims[2] != d2) return error.InvalidTensorDims;
}

const TensorDimsSpec = union(enum) {
    d1: u64,
    d2: [2]u64,
    d3: [3]u64,
};

const TensorTypeSpec = union(enum) {
    exact: GgmlType,
    role: rdna_plan.TensorRole,
    rdna_native,
};

/// Single-owner executor-derived tensor validator (#111 B2): every required or optional tensor
/// read by `RdnaExecutor` declares both its exact dimensions AND its exact type/role in ONE
/// call, so validator dims and types can never drift apart.
fn validateTensorSpec(
    idx: *const GgufIndex,
    name: []const u8,
    dims: TensorDimsSpec,
    type_spec: TensorTypeSpec,
    check_types: bool,
) ParseError!GgufTensorEntry {
    const ent = try requireTensor(idx, name);
    switch (dims) {
        .d1 => |d0| try requireDims1D(ent, d0),
        .d2 => |d| try requireDims2D(ent, d[0], d[1]),
        .d3 => |d| try requireDims3D(ent, d[0], d[1], d[2]),
    }
    if (check_types) {
        switch (type_spec) {
            .exact => |expected| if (ent.ggml_type != expected) return error.UnsupportedGgmlType,
            .role => |role| {
                const wf = ent.ggml_type.toRdnaWeightFormat() orelse return error.UnsupportedGgmlType;
                if (rdna_plan.resolveRoleKernel(role, wf) == null) return error.UnsupportedGgmlType;
            },
            .rdna_native => if (!ent.ggml_type.isRdnaNativeSupported()) return error.UnsupportedGgmlType,
        }
    }
    return ent;
}

fn validateOptionalTensorSpec(
    idx: *const GgufIndex,
    name: []const u8,
    dims: TensorDimsSpec,
    type_spec: TensorTypeSpec,
    check_types: bool,
) ParseError!?GgufTensorEntry {
    if (idx.get(name) == null) return null;
    return try validateTensorSpec(idx, name, dims, type_spec, check_types);
}

/// Single-owner executor-derived contract validator checking every required and optional Qwen4
/// tensor read by `RdnaExecutor`. When `check_types == false`, validates presence & exact dims;
/// when `check_types == true`, also validates every tensor's exact GGML type / `resolveRoleKernel`.
fn validateQwen4GgufContract(idx: *const GgufIndex, cfg: config.Config, check_types: bool) ParseError!void {
    if (!rdna_plan.isSupportedGeometry(cfg)) return error.InvalidTensorDims;

    const h: u64 = cfg.hidden_size;
    const h4: u64 = 4 * h;
    const v: u64 = cfg.vocab_size;
    const n_exp: u64 = cfg.num_experts;
    const moe_inter: u64 = cfg.moe_intermediate_size;
    const require_qsa_indexer = cfg.qsa.n_heads > 0 and cfg.qsa.budget > 0;

    _ = try validateTensorSpec(idx, "token_embd.weight", .{ .d2 = .{ h, v } }, .rdna_native, check_types);

    if (cfg.has_ple) {
        const ple_emb = try requireTensor(idx, "per_layer_token_embd.weight");
        try idx.ple_meta.validatePleTableEntry(ple_emb, h, v);
        if (check_types and !ple_emb.ggml_type.isRdnaNativeSupported()) return error.UnsupportedGgmlType;
    } else if (idx.get("per_layer_token_embd.weight")) |ple_emb| {
        try idx.ple_meta.validatePleTableEntry(ple_emb, h, v);
        if (check_types and !ple_emb.ggml_type.isRdnaNativeSupported()) return error.UnsupportedGgmlType;
    }

    _ = try validateTensorSpec(idx, "output_hc_norm.weight", .{ .d1 = h4 }, .{ .exact = .f32 }, check_types);
    _ = try validateTensorSpec(idx, "output_hc_down.weight", .{ .d2 = .{ h4, 256 } }, .{ .role = .hc_dn }, check_types);
    _ = try validateTensorSpec(idx, "output_hc_up.weight", .{ .d2 = .{ 256, h4 } }, .{ .role = .hc_up }, check_types);
    _ = try validateTensorSpec(idx, "output.weight", .{ .d2 = .{ h, v } }, .{ .role = .lm_head }, check_types);

    var name_buf: [128]u8 = undefined;
    for (0..cfg.num_hidden_layers) |l| {
        const is_full = cfg.isFullAttnLayer(@intCast(l));

        for ([_][]const u8{ ".hc_attn_norm.weight", ".hc_ffn_norm.weight" }) |suf| {
            const full = std.fmt.bufPrint(&name_buf, "blk.{d}{s}", .{ l, suf }) catch return error.MissingRequiredTensor;
            _ = try validateTensorSpec(idx, full, .{ .d1 = h4 }, .{ .exact = .f32 }, check_types);
        }
        for ([_][]const u8{ ".hc_attn_down_inject.weight", ".hc_ffn_down_inject.weight" }) |suf| {
            const full = std.fmt.bufPrint(&name_buf, "blk.{d}{s}", .{ l, suf }) catch return error.MissingRequiredTensor;
            _ = try validateTensorSpec(idx, full, .{ .d2 = .{ h4, 260 } }, .{ .role = .hc_dn }, check_types);
        }
        for ([_][]const u8{ ".hc_attn_up.weight", ".hc_ffn_up.weight" }) |suf| {
            const full = std.fmt.bufPrint(&name_buf, "blk.{d}{s}", .{ l, suf }) catch return error.MissingRequiredTensor;
            _ = try validateTensorSpec(idx, full, .{ .d2 = .{ 256, h4 } }, .{ .role = .hc_up }, check_types);
        }

        if (is_full) {
            const q_ent = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 8192 } }, .{ .role = .qsa_q }, check_types);
            const k_ent = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 512 } }, .{ .role = .qsa_k }, check_types);
            const v_ent = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 512 } }, .{ .role = .qsa_v }, check_types);
            if (check_types and (q_ent.ggml_type != k_ent.ggml_type or q_ent.ggml_type != v_ent.ggml_type)) {
                return error.UnsupportedGgmlType;
            }
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ 4096, h } }, .{ .role = .qsa_out }, check_types);
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q_norm.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 256 }, .{ .exact = .f32 }, check_types);
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_norm.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 256 }, .{ .exact = .f32 }, check_types);

            const iq_name = std.fmt.bufPrint(&name_buf, "blk.{d}.indexer.q_proj.weight", .{l}) catch return error.MissingRequiredTensor;
            if (require_qsa_indexer or idx.get(iq_name) != null) {
                _ = try validateTensorSpec(idx, iq_name, .{ .d2 = .{ h, 512 } }, .{ .role = .indexer_q }, check_types);
                _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.indexer.k_proj.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 128 } }, .{ .role = .indexer_k }, check_types);
                _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.indexer.q_norm.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 128 }, .{ .exact = .f32 }, check_types);
                _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.indexer.k_norm.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 128 }, .{ .exact = .f32 }, check_types);
            }
        } else {
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.attn_qkv_gate.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 12288 } }, .{ .role = .gdn_in }, check_types);
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_beta_alpha.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, 64 } }, .{ .role = .gdn_ba }, check_types);
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_out.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ 4096, h } }, .{ .role = .gdn_out }, check_types);
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_conv1d.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ 4, 8192 } }, .{ .exact = .f32 }, check_types);
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_dt.bias", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 32 }, .{ .exact = .f32 }, check_types);
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_a", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 32 }, .{ .exact = .f32 }, check_types);
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_norm.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = 128 }, .{ .exact = .f32 }, check_types);
        }

        if (cfg.isPleLayer(@intCast(l))) {
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ple_key.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, h4 } }, .{ .role = .ple_key }, check_types);
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ple_value.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, h } }, .{ .role = .ple_val }, check_types);
            _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ple_conv1d.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ rdna_plan.SUPPORTED_PLE_CONV_KERNEL, h4 } }, .{ .exact = .f16 }, check_types);
            // `qs_fusion_hc_norm_q8_f32` (grid c*4) reads `w[c*dim + col]` for `c in 0..3` = `4*h` f32s (#111 B2c).
            for ([_][]const u8{ ".ple_norm_key.weight", ".ple_norm_query.weight", ".ple_norm_conv.weight" }) |nsuf| {
                const pn_name = std.fmt.bufPrint(&name_buf, "blk.{d}{s}", .{ l, nsuf }) catch return error.MissingRequiredTensor;
                _ = try validateOptionalTensorSpec(idx, pn_name, .{ .d1 = h4 }, .{ .exact = .f32 }, check_types);
            }
        }

        _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_inp.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, n_exp } }, .{ .role = .router }, check_types);
        const g_ent = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_exps.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d3 = .{ h, moe_inter, n_exp } }, .{ .role = .moe_gu }, check_types);
        const u_ent = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up_exps.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d3 = .{ h, moe_inter, n_exp } }, .{ .role = .moe_gu }, check_types);
        if (check_types and g_ent.ggml_type != u_ent.ggml_type) return error.UnsupportedGgmlType;
        _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down_exps.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d3 = .{ moe_inter, h, n_exp } }, .{ .role = .moe_dn }, check_types);
        _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d1 = h }, .{ .exact = .f32 }, check_types);
        const sg_ent = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_shexp.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, moe_inter } }, .{ .role = .shexp_gu }, check_types);
        const su_ent = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up_shexp.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ h, moe_inter } }, .{ .role = .shexp_gu }, check_types);
        if (check_types and sg_ent.ggml_type != su_ent.ggml_type) return error.UnsupportedGgmlType;
        _ = try validateTensorSpec(idx, std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down_shexp.weight", .{l}) catch return error.MissingRequiredTensor, .{ .d2 = .{ moe_inter, h } }, .{ .role = .shexp_dn }, check_types);
    }
}

/// Validates presence and exact GGML dimensions of every required and optional Qwen4 weight tensor
/// against the single-owner executor-derived contract.
pub fn validateQwen4GgufDims(idx: *const GgufIndex, cfg: config.Config) ParseError!void {
    return validateQwen4GgufContract(idx, cfg, false);
}

/// Validates that `idx` contains every required Qwen4 weight tensor, that every required and
/// optional tensor's exact GGML dimensions match what `RdnaExecutor` reads, and that EVERY
/// tensor's GGML type is listed in `routes/rdna/plan.zig::resolveRoleKernel` (fail-closed).
pub fn validateQwen4GgufIndex(idx: *const GgufIndex, cfg: config.Config) ParseError!void {
    return validateQwen4GgufContract(idx, cfg, true);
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
    var pack = pack_fs.ModelPack.open(allocator, model_dir) catch |err| return switch (err) {
        error.NotFound => error.NoGgufFound,
        error.OutOfMemory => error.OutOfMemory,
        else => error.ShardReadFailed,
    };
    errdefer pack.deinit();
    const shard_names = pack.listBySuffix(allocator, ".gguf") catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.ShardReadFailed,
    };
    errdefer pack_fs.freeNames(allocator, shard_names);
    if (shard_names.len == 0) return error.NoGgufFound;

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

    var ple_meta: GgufPleMeta = .{};
    var model_meta: GgufModelMeta = .{};
    var has_ple_table = false;
    var has_mtp_tensors = false;
    var has_dflash2_tensors = false;

    for (shard_names, 0..) |name, si| {
        open_shards[si] = try openGgufShard(&pack, name);
        s_opened = si + 1;
        const shard = &open_shards[si];
        const file_size = shard.size();
        const max_cap: u64 = @min(file_size, @as(u64, MAX_HEADER_BYTES));
        var read_cap: u64 = @min(max_cap, @as(u64, 16 * 1024 * 1024));
        const manifest = while (true) {
            const hdr_buf = try allocator.alloc(u8, @intCast(read_cap));
            defer allocator.free(hdr_buf);
            shard.readAt(0, hdr_buf) catch return error.ShardReadFailed;

            if (parseGgufHeader(allocator, hdr_buf, @intCast(si))) |m| {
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
        if (manifests[si].ple_meta.isComplete()) {
            ple_meta = manifests[si].ple_meta;
        }
        if (manifests[si].model_meta.block_count > 0) {
            const prev_eos = model_meta.tok_eos_token_id;
            const prev_eot = model_meta.tok_eot_token_id;
            model_meta = manifests[si].model_meta;
            if (model_meta.tok_eos_token_id == null) model_meta.tok_eos_token_id = prev_eos;
            if (model_meta.tok_eot_token_id == null) model_meta.tok_eot_token_id = prev_eot;
        } else {
            if (manifests[si].model_meta.tok_eos_token_id) |eid| model_meta.tok_eos_token_id = eid;
            if (manifests[si].model_meta.tok_eot_token_id) |eid| model_meta.tok_eot_token_id = eid;
        }

        // Fail-closed payload bounds check: every tensor payload must lie inside the shard file.
        if (manifests[si].data_start > file_size) return error.TruncatedHeader;
        for (manifests[si].tensors) |t| {
            const end_off = std.math.add(u64, t.data_offset, t.byte_len) catch return error.IntegerOverflow;
            if (end_off > file_size) return error.TruncatedHeader;
            if (map.contains(t.name)) return error.DuplicateTensorName;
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
        .ple_meta = ple_meta,
        .model_meta = model_meta,
        .has_ple_table = has_ple_table,
        .has_mtp_tensors = has_mtp_tensors,
        .has_dflash2_tensors = has_dflash2_tensors,
    };
}

/// Derives a complete `config.Config` (`pack_format = .rdna_gguf`) directly from GGUF headers
/// when a GGUF checkpoint directory contains no `config.json`.
pub fn loadConfigFromGgufDir(allocator: Allocator, model_dir: []const u8) ParseError!config.Config {
    var idx = try indexGgufDir(allocator, model_dir);
    defer idx.deinit();
    const mm = idx.model_meta;
    if (mm.block_count == 0 or mm.embedding_length == 0 or mm.head_count == 0 or mm.head_count_kv == 0) {
        return error.InvalidTensorDims;
    }
    const out_w = idx.get("output.weight") orelse return error.MissingRequiredTensor;
    const vocab: u32 = @intCast(if (out_w.n_dims >= 2) out_w.dims[1] else return error.InvalidTensorDims);
    const trunk_layers: u32 = if (mm.block_count > mm.nextn_predict_layers)
        mm.block_count - mm.nextn_predict_layers
    else
        mm.block_count;

    var cfg: config.Config = .{
        .model_type = "qwen4_moe",
        .pack_format = .rdna_gguf,
        .norm_convention = .folded,
        .vocab_size = vocab,
        .hidden_size = mm.embedding_length,
        .num_hidden_layers = trunk_layers,
        .num_attention_heads = mm.head_count,
        .num_key_value_heads = mm.head_count_kv,
        .head_dim = mm.key_length,
        .max_position_embeddings = mm.context_length,
        .rms_norm_eps = mm.rms_eps,
        .rope_theta = mm.rope_freq_base,
        .partial_rotary_factor = @as(f32, @floatFromInt(mm.rope_dim_count)) / @as(f32, @floatFromInt(@max(mm.key_length, 1))),
        .full_attention_interval = mm.full_attention_interval,
        .gdn_state_f32 = true,
        .ngram_eos = idx.ple_meta.eos_token_id,
        .hc_count = mm.hc_count,
        .hc_lowrank = mm.hc_low_rank,
        .has_ple = idx.has_ple_table or mm.ple_layer_idx != null,
        .ple_layer_idx = mm.ple_layer_idx orelse 1,
        .ple_conv_kernel = mm.ple_conv_kernel,
        .num_experts = mm.expert_count,
        .num_experts_per_tok = mm.expert_used_count,
        .moe_intermediate_size = mm.expert_ffn_len,
        .shared_expert_intermediate_size = mm.shared_ffn_len,
        .num_nextn_predict_layers = mm.nextn_predict_layers,
    };
    cfg.addEos(idx.ple_meta.eos_token_id);
    if (mm.tok_eos_token_id) |eid| cfg.addEos(eid);
    if (mm.tok_eot_token_id) |eid| cfg.addEos(eid);
    return cfg;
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
    const raw_row = try allocator.alloc(u8, @intCast(row_bytes));
    defer allocator.free(raw_row);

    const n_rows: u64 = if (entry.n_dims >= 2) entry.dims[1] else 1;
    for (token_ids, 0..) |tid, ti| {
        if (@as(u64, tid) >= n_rows) return error.TokenOutOfRange;
        const off = entry.data_offset + @as(u64, tid) * row_bytes;
        try idx.readShardAt(entry.shard_index, off, raw_row);
        try dequantRowF32(raw_row, entry.ggml_type, out_f32[ti * row_elems ..][0..row_elems]);
    }
}

/// Exact Qwen4 Layer-1 PLE Engram lookup delegating directly to single-owner `ple_hash.NgramHash.rowIdsFromWindow` (#111 B2a):
/// - If `per_layer_token_embd.weight` has `dims[0] == hidden_size`, falls back to direct row lookup.
/// - If `dims[0] == 128` (`IQ4_NL` 16-head x 128-dim Engram table), builds `ple_hash.NgramHash`
///   from GGUF metadata, computes per-head row IDs via `nh.rowIdsFromWindow`, reads 16 x 128-elem
///   rows per token via the cached `pack_fs.Shard` handle, and concatenates into `out_f32`.
pub fn readPleEngramRowsF32(
    allocator: Allocator,
    idx: *const GgufIndex,
    prev_tokens: [2]u32,
    token_ids: []const u32,
    hidden_size: usize,
    out_f32: []f32,
) ParseError!void {
    const entry = idx.get("per_layer_token_embd.weight") orelse return error.MissingRequiredTensor;
    if (entry.dims[0] == hidden_size) {
        return readTokenRowsF32(allocator, idx, "per_layer_token_embd.weight", token_ids, hidden_size, out_f32);
    }
    const meta = idx.ple_meta;
    const head_dim: usize = @intCast(entry.dims[0]);
    const n_heads: usize = 16;
    if (head_dim * n_heads != hidden_size) return error.InvalidTensorDims;
    if (out_f32.len < token_ids.len * hidden_size) return error.TruncatedHeader;
    const nh = try meta.toNgramHash();

    const row_bytes: u64 = (entry.dims[0] / entry.ggml_type.blockSize()) * entry.ggml_type.blockBytes();
    const raw_row = try allocator.alloc(u8, @intCast(row_bytes));
    defer allocator.free(raw_row);

    const n_rows: u64 = if (entry.n_dims >= 2) entry.dims[1] else 1;
    if (n_rows < nh.total_rows) return error.InvalidTensorDims;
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
    try appendU32(&buf, a, @intFromEnum(GgufValType.u32_t));
    try appendU32(&buf, a, 64);

    // KV 1: general.architecture = "qwen4"
    try appendStr(&buf, a, "general.architecture");
    try appendU32(&buf, a, @intFromEnum(GgufValType.string_t));
    try appendStr(&buf, a, "qwen4");

    // Tensor 0: IQ4_XS [2048, 512] -> 2048/256 * 136 * 512 = 557,056 bytes
    try appendStr(&buf, a, "blk.0.ffn_gate_exps.weight");
    try appendU32(&buf, a, 2);
    try appendU64(&buf, a, 2048);
    try appendU64(&buf, a, 512);
    try appendU32(&buf, a, @intFromEnum(GgmlType.iq4_xs));
    try appendU64(&buf, a, 0);

    // Tensor 1: Q6_K [512, 2048] -> 512/256 * 210 * 2048 = 860,160 bytes
    try appendStr(&buf, a, "blk.0.ffn_down_exps.weight");
    try appendU32(&buf, a, 2);
    try appendU64(&buf, a, 512);
    try appendU64(&buf, a, 2048);
    try appendU32(&buf, a, @intFromEnum(GgmlType.q6_k));
    try appendU64(&buf, a, 557_056);

    // Tensor 2: Q4_0 [2048, 248320] -> 2048/32 * 18 * 248320 = 286,064,640 bytes
    try appendStr(&buf, a, "output.weight");
    try appendU32(&buf, a, 2);
    try appendU64(&buf, a, 2048);
    try appendU64(&buf, a, 248_320);
    try appendU32(&buf, a, @intFromEnum(GgmlType.q4_0));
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
    const cfg: config.Config = .{
        .pack_format = .rdna_gguf,
        .hidden_size = 2048,
        .num_hidden_layers = 4, // 3 GDN + 1 QSA (layer 3)
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .vocab_size = 1024,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .full_attention_interval = 4,
    };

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

    // Real Qwen4 per-tensor format layout passes.
    try validateQwen4GgufIndex(&idx, cfg);

    // E11 mutants: Q6_K output.weight, BF16 ssm_beta_alpha, Q5_K attn_q, mismatched gate/up exps MUST fail closed.
    idx.tensors.getPtr("output.weight").?.ggml_type = .q6_k;
    try std.testing.expectError(error.UnsupportedGgmlType, validateQwen4GgufIndex(&idx, cfg));
    idx.tensors.getPtr("output.weight").?.ggml_type = .q4_0;

    idx.tensors.getPtr("blk.0.ssm_beta_alpha.weight").?.ggml_type = .bf16;
    try std.testing.expectError(error.UnsupportedGgmlType, validateQwen4GgufIndex(&idx, cfg));
    idx.tensors.getPtr("blk.0.ssm_beta_alpha.weight").?.ggml_type = .q8_0;

    idx.tensors.getPtr("blk.3.attn_q.weight").?.ggml_type = .q5_k;
    try std.testing.expectError(error.UnsupportedGgmlType, validateQwen4GgufIndex(&idx, cfg));
    idx.tensors.getPtr("blk.3.attn_q.weight").?.ggml_type = .q4_0;

    idx.tensors.getPtr("blk.0.ffn_up_exps.weight").?.ggml_type = .q4_k;
    try std.testing.expectError(error.UnsupportedGgmlType, validateQwen4GgufIndex(&idx, cfg));
    idx.tensors.getPtr("blk.0.ffn_up_exps.weight").?.ggml_type = .iq4_xs;

    // #69 P0-6 mutants: wrong tensor dimensions, missing QSA indexer when configured, and missing PLE when cfg.has_ple MUST fail closed.
    idx.tensors.getPtr("blk.3.attn_q.weight").?.dims[1] = 4096;
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg));
    idx.tensors.getPtr("blk.3.attn_q.weight").?.dims[1] = 8192;

    idx.tensors.getPtr("output.weight").?.dims[1] = 512;
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg));
    idx.tensors.getPtr("output.weight").?.dims[1] = 1024;

    var cfg_ple = cfg;
    cfg_ple.has_ple = true;
    try std.testing.expectError(error.MissingRequiredTensor, validateQwen4GgufIndex(&idx, cfg_ple));

    // B6 + #111 B2(b): 128-wide Engram PLE table without complete metadata or shorter than requiredTableRows() MUST fail closed.
    try put.add2(a, &idx.tensors, "per_layer_token_embd.weight", .iq4_nl, 128, 160_003_584);
    try put.add2(a, &idx.tensors, "blk.1.ple_key.weight", .bf16, 2048, 8192);
    try put.add2(a, &idx.tensors, "blk.1.ple_value.weight", .bf16, 2048, 2048);
    try put.add2(a, &idx.tensors, "blk.1.ple_conv1d.weight", .f16, 4, 8192);
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg_ple));

    // With complete PLE metadata, a table 1 row short fails closed and exact required rows passes;
    // B2(c): optional ple_norm_{key,query,conv} of dims [2048] fails closed while [8192] passes.
    idx.ple_meta = .{
        .has_multipliers = true,
        .has_offsets = true,
        .has_vocab_sizes = true,
        .multipliers = .{ 3, 5, 7 },
        .head_offsets = .{ 0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150 },
        .head_vocab_sizes = @splat(10),
    };
    idx.tensors.getPtr("per_layer_token_embd.weight").?.dims = .{ 128, 159, 1, 1 };
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg_ple));
    idx.tensors.getPtr("per_layer_token_embd.weight").?.dims = .{ 128, 160, 1, 1 };
    try validateQwen4GgufIndex(&idx, cfg_ple);

    try put.add1(a, &idx.tensors, "blk.1.ple_norm_key.weight", .f32, 2048);
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg_ple));
    idx.tensors.getPtr("blk.1.ple_norm_key.weight").?.dims[0] = 8192;
    try validateQwen4GgufIndex(&idx, cfg_ple);

    // Token-indexed [h, vocab] PLE table passes; B3 mutants (ple_conv_kernel != 4, dims (6, 8192)) fail closed.
    idx.tensors.getPtr("per_layer_token_embd.weight").?.dims = .{ 2048, 1024, 1, 1 };
    try validateQwen4GgufIndex(&idx, cfg_ple);

    var cfg_ple_k6 = cfg_ple;
    cfg_ple_k6.ple_conv_kernel = 6;
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg_ple_k6));

    idx.tensors.getPtr("blk.1.ple_conv1d.weight").?.dims[0] = 6;
    try std.testing.expectError(error.InvalidTensorDims, validateQwen4GgufIndex(&idx, cfg_ple));
    idx.tensors.getPtr("blk.1.ple_conv1d.weight").?.dims[0] = 4;

    const removed_iq = idx.tensors.fetchRemove("blk.3.indexer.q_proj.weight").?;
    defer a.free(removed_iq.key);
    try std.testing.expectError(error.MissingRequiredTensor, validateQwen4GgufIndex(&idx, cfg));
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
    try appendU32(&buf, a, @intFromEnum(GgmlType.f32));
    try appendU64(&buf, a, 0);

    try appendStr(&buf, a, "blk.0.ssm_dt.bias");
    try appendU32(&buf, a, 1);
    try appendU64(&buf, a, 4); // 16 bytes
    try appendU32(&buf, a, @intFromEnum(GgmlType.f32));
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
            try appendU32(l, alloc, @intFromEnum(GgufValType.string_t));
            try appendStr(l, alloc, v);
        }
        fn u32v(l: *std.ArrayList(u8), alloc: Allocator, k: []const u8, v: u32) !void {
            try appendStr(l, alloc, k);
            try appendU32(l, alloc, @intFromEnum(GgufValType.u32_t));
            try appendU32(l, alloc, v);
        }
        fn f32v(l: *std.ArrayList(u8), alloc: Allocator, k: []const u8, v: f32) !void {
            try appendStr(l, alloc, k);
            try appendU32(l, alloc, @intFromEnum(GgufValType.f32_t));
            try appendU32(l, alloc, @bitCast(v));
        }
        fn arrI32(l: *std.ArrayList(u8), alloc: Allocator, k: []const u8, vals: []const i32) !void {
            try appendStr(l, alloc, k);
            try appendU32(l, alloc, @intFromEnum(GgufValType.array_t));
            try appendU32(l, alloc, @intFromEnum(GgufValType.i32_t));
            try appendU64(l, alloc, vals.len);
            for (vals) |v| try appendU32(l, alloc, @bitCast(v));
        }
        fn arrU64(l: *std.ArrayList(u8), alloc: Allocator, k: []const u8, vals: []const i64) !void {
            try appendStr(l, alloc, k);
            try appendU32(l, alloc, @intFromEnum(GgufValType.array_t));
            try appendU32(l, alloc, @intFromEnum(GgufValType.u64_t));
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
    try appendU32(&gbuf, a, @intFromEnum(GgmlType.f32));
    try appendU64(&gbuf, a, 0);

    try appendStr(&gbuf, a, "output.weight");
    try appendU32(&gbuf, a, 2);
    try appendU64(&gbuf, a, 2048);
    try appendU64(&gbuf, a, 32);
    try appendU32(&gbuf, a, @intFromEnum(GgmlType.f32));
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

    // Verify loadConfigFromGgufDir extracts config via quickformats metadata.
    const cfg_loaded = try loadConfigFromGgufDir(a, dir_path);
    try std.testing.expectEqual(@as(u32, 40), cfg_loaded.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 1), cfg_loaded.num_nextn_predict_layers);
    try std.testing.expectEqual(@as(u32, 2048), cfg_loaded.hidden_size);
    try std.testing.expectEqual(@as(u32, 32), cfg_loaded.vocab_size);
    try std.testing.expectEqual(@as(u32, 256), cfg_loaded.num_experts);
    try std.testing.expect(cfg_loaded.has_ple);
    try std.testing.expectEqual(@as(u32, 1), cfg_loaded.ple_layer_idx.?);
    try std.testing.expectEqual(eos, cfg_loaded.ngram_eos);

    // 2. B2(a): Verify readPleEngramRowsF32 matches ple_hash.NgramHash.rowIdsFromWindow across BOS & EOS cut.
    var idx = try indexGgufDir(a, dir_path);
    defer idx.deinit();
    const seq = [_]u32{ 11, eos, 29, 41 };
    const out_rows = try a.alloc(f32, seq.len * 2048);
    defer a.free(out_rows);
    try readPleEngramRowsF32(a, &idx, .{ eos, 7 }, &seq, 2048, out_rows);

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

    // 3. B2(b) red-first: Engram table shorter than `max(head_offsets + head_vocab_sizes)` MUST be
    //    refused at validate time (before open succeeds and fails mid-request with TokenOutOfRange).
    var short_ent = idx.get("per_layer_token_embd.weight").?;
    short_ent.dims[1] = req_rows - 1;
    try std.testing.expectError(error.InvalidTensorDims, idx.ple_meta.validatePleTableEntry(short_ent, 2048, 32));
    short_ent.dims[1] = req_rows;
    try idx.ple_meta.validatePleTableEntry(short_ent, 2048, 32);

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
    try std.testing.expectError(
        error.InvalidTensorDims,
        validateOptionalTensorSpec(&norm_idx, "blk.1.ple_norm_key.weight", .{ .d1 = 8192 }, .{ .exact = .f32 }, true),
    );
    norm_idx.tensors.getPtr("blk.1.ple_norm_key.weight").?.dims[0] = 8192;
    _ = try validateOptionalTensorSpec(&norm_idx, "blk.1.ple_norm_key.weight", .{ .d1 = 8192 }, .{ .exact = .f32 }, true);
}
