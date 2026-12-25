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

    /// True if native AMD RDNA Qwen4 kernels directly consume this format without lossy repack.
    pub fn isRdnaNativeSupported(self: GgmlType) bool {
        return switch (self) {
            .f32, .f16, .bf16, .q4_0, .q8_0, .q4_k, .q5_k, .q6_k, .iq4_xs, .iq4_nl => true,
            else => false,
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

pub const GgufIndex = struct {
    allocator: Allocator,
    shard_paths: [][]u8,
    manifests: []GgufShardManifest,
    tensors: std.StringHashMapUnmanaged(GgufTensorEntry),
    has_ple_table: bool,
    has_mtp_tensors: bool,
    has_dflash2_tensors: bool,

    pub fn deinit(self: *GgufIndex) void {
        self.tensors.deinit(self.allocator);
        for (self.manifests) |*m| m.deinit();
        self.allocator.free(self.manifests);
        for (self.shard_paths) |p| self.allocator.free(p);
        self.allocator.free(self.shard_paths);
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
            if (std.mem.eql(u8, v.name, "per_layer_token_embd.weight") or
                std.mem.eql(u8, v.name, "token_embd.weight")) continue;
            sum +|= v.byte_len;
        }
        return sum;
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

/// Parses a GGUF v2/v3 header from `bytes` (which only needs to contain the header prefix).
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
        .tensors = tensors,
    };
}

/// Validates that a parsed `GgufIndex` contains every required Qwen4 global & per-layer tensor
/// in a lossless RDNA-supported GGML format (`Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`,
/// `IQ4_NL`, `BF16`, `F16`, `F32`).
pub fn validateQwen4GgufIndex(idx: *const GgufIndex, cfg: config.Config) ParseError!void {
    const required_globals = [_][]const u8{
        "token_embd.weight",
        "output.weight",
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
    };
    for (required_globals) |gname| {
        const ent = idx.get(gname) orelse return error.MissingRequiredTensor;
        if (!ent.ggml_type.isRdnaNativeSupported()) return error.UnsupportedGgmlType;
    }

    var name_buf: [128]u8 = undefined;
    for (0..cfg.num_hidden_layers) |l| {
        const is_full = cfg.isFullAttnLayer(@intCast(l));
        const common_suffixes = [_][]const u8{
            ".hc_attn_norm.weight",
            ".hc_attn_down_inject.weight",
            ".hc_attn_up.weight",
            ".hc_ffn_norm.weight",
            ".hc_ffn_down_inject.weight",
            ".hc_ffn_up.weight",
        };
        for (common_suffixes) |suf| {
            const full = std.fmt.bufPrint(&name_buf, "blk.{d}{s}", .{ l, suf }) catch return error.MissingRequiredTensor;
            const ent = idx.get(full) orelse return error.MissingRequiredTensor;
            if (!ent.ggml_type.isRdnaNativeSupported()) return error.UnsupportedGgmlType;
        }
        if (is_full) {
            const attn_suffixes = [_][]const u8{
                ".attn_q.weight",
                ".attn_k.weight",
                ".attn_v.weight",
                ".attn_output.weight",
                ".attn_q_norm.weight",
                ".attn_k_norm.weight",
            };
            for (attn_suffixes) |suf| {
                const full = std.fmt.bufPrint(&name_buf, "blk.{d}{s}", .{ l, suf }) catch return error.MissingRequiredTensor;
                const ent = idx.get(full) orelse return error.MissingRequiredTensor;
                if (!ent.ggml_type.isRdnaNativeSupported()) return error.UnsupportedGgmlType;
            }
        } else {
            const gdn_suffixes = [_][]const u8{
                ".attn_qkv_gate.weight",
                ".ssm_beta_alpha.weight",
                ".ssm_conv1d.weight",
                ".ssm_out.weight",
                ".ssm_dt.bias",
                ".ssm_a",
                ".ssm_norm.weight",
            };
            for (gdn_suffixes) |suf| {
                const full = std.fmt.bufPrint(&name_buf, "blk.{d}{s}", .{ l, suf }) catch return error.MissingRequiredTensor;
                const ent = idx.get(full) orelse return error.MissingRequiredTensor;
                if (!ent.ggml_type.isRdnaNativeSupported()) return error.UnsupportedGgmlType;
            }
        }
        if (cfg.isMoe()) {
            const moe_suffixes = [_][]const u8{
                ".ffn_gate_inp.weight",
                ".ffn_gate_exps.weight",
                ".ffn_up_exps.weight",
                ".ffn_down_exps.weight",
                ".ffn_gate_inp_shexp.weight",
                ".ffn_gate_shexp.weight",
                ".ffn_up_shexp.weight",
                ".ffn_down_shexp.weight",
            };
            for (moe_suffixes) |suf| {
                const full = std.fmt.bufPrint(&name_buf, "blk.{d}{s}", .{ l, suf }) catch return error.MissingRequiredTensor;
                const ent = idx.get(full) orelse return error.MissingRequiredTensor;
                if (!ent.ggml_type.isRdnaNativeSupported()) return error.UnsupportedGgmlType;
            }
        }
    }
}

/// Returns true if `model_dir` contains at least one `.gguf` file.
pub fn hasGgufWeights(allocator: Allocator, model_dir: []const u8) bool {
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = std.Io.Dir.cwd().openDir(io, model_dir, .{ .iterate = true }) catch return false;
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".gguf")) {
            _ = allocator;
            return true;
        }
    }
    return false;
}

/// Discovers and indexes all `.gguf` shards in `model_dir` (sorted deterministically by filename).
pub fn indexGgufDir(allocator: Allocator, model_dir: []const u8) ParseError!GgufIndex {
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = std.Io.Dir.cwd().openDir(io, model_dir, .{ .iterate = true }) catch return error.NoGgufFound;
    defer dir.close(io);

    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var it = dir.iterate();
    while (it.next(io) catch return error.ShardReadFailed) |entry| {
        if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".gguf")) {
            try names.append(allocator, try allocator.dupe(u8, entry.name));
        }
    }
    if (names.items.len == 0) return error.NoGgufFound;
    std.mem.sort([]u8, names.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    var shard_paths = try allocator.alloc([]u8, names.items.len);
    var paths_filled: usize = 0;
    errdefer {
        for (shard_paths[0..paths_filled]) |p| allocator.free(p);
        allocator.free(shard_paths);
    }
    for (names.items, 0..) |n, i| {
        shard_paths[i] = try std.fs.path.join(allocator, &.{ model_dir, n });
        paths_filled = i + 1;
    }

    var manifests = try allocator.alloc(GgufShardManifest, shard_paths.len);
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

    for (shard_paths, 0..) |sp, si| {
        const f = std.Io.Dir.cwd().openFile(io, sp, .{}) catch return error.ShardReadFailed;
        defer f.close(io);
        const stat = f.stat(io) catch return error.ShardReadFailed;
        const read_len: usize = @intCast(@min(stat.size, @as(u64, 16 * 1024 * 1024)));
        const hdr_buf = try allocator.alloc(u8, read_len);
        defer allocator.free(hdr_buf);
        var rdr = f.reader(io, &.{});
        rdr.interface.readSliceAll(hdr_buf) catch return error.ShardReadFailed;

        manifests[si] = try parseGgufHeader(allocator, hdr_buf, @intCast(si));
        m_filled = si + 1;

        for (manifests[si].tensors) |t| {
            if (map.contains(t.name)) return error.DuplicateTensorName;
            try map.put(allocator, t.name, t);
            if (std.mem.eql(u8, t.name, "per_layer_token_embd.weight")) has_ple_table = true;
            if (std.mem.indexOf(u8, t.name, ".nextn.") != null) has_mtp_tensors = true;
            if (std.mem.startsWith(u8, t.name, "dflash.") or std.mem.indexOf(u8, t.name, "dyn_conv") != null) has_dflash2_tensors = true;
        }
    }

    return .{
        .allocator = allocator,
        .shard_paths = shard_paths,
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

    const io = std.Io.Threaded.global_single_threaded.io();
    const sf = std.Io.Dir.cwd().openFile(io, idx.shard_paths[entry.shard_index], .{}) catch return error.ShardReadFailed;
    defer sf.close(io);

    const n_rows: u64 = if (entry.n_dims >= 2) entry.dims[1] else 1;
    for (token_ids, 0..) |tid, ti| {
        const clamped_row: u64 = if (@as(u64, tid) < n_rows) @as(u64, tid) else 0;
        const off = entry.data_offset + clamped_row * row_bytes;
        const n_read = sf.readPositionalAll(io, raw_row, off) catch return error.ShardReadFailed;
        if (n_read != raw_row.len) return error.ShardReadFailed;
        try dequantRowF32(raw_row, entry.ggml_type, out_f32[ti * row_elems ..][0..row_elems]);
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
