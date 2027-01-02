// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX Safetensors header parser and tensor-manifest validator for `quicksilver-ai/qwen4`.
//!
//! Reads standard `.safetensors` binary headers (little-endian `u64` JSON header length + JSON)
//! and classifies tensor naming conventions for both `routes/hint8` and `routes/oq4e`
//! (e.g., detecting PLE shard tensors, HINT8-RF scales, MLX affine `.scales`/`.biases`,
//! and ignoring visual encoder tensors when loading text-only inference).

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const MAX_DIMS: usize = 8;

pub const TensorEntry = struct {
    name: []const u8,
    dtype: []const u8,
    ndim: u8,
    shape: [MAX_DIMS]u64,
    data_start: u64,
    data_end: u64,

    pub fn byteLen(self: TensorEntry) u64 {
        return self.data_end - self.data_start;
    }
};

pub const HeaderManifest = struct {
    allocator: Allocator,
    data_base_offset: u64,
    entries: []TensorEntry,
    backing_strings: [][]u8,

    pub fn deinit(self: *HeaderManifest) void {
        for (self.backing_strings) |s| self.allocator.free(s);
        self.allocator.free(self.backing_strings);
        self.allocator.free(self.entries);
    }

    pub fn find(self: *const HeaderManifest, name: []const u8) ?TensorEntry {
        for (self.entries) |e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    /// True if every tensor ends inside a file of `file_size` bytes. After that,
    /// `data_base_offset + data_end` cannot overflow.
    pub fn fitsInFile(self: *const HeaderManifest, file_size: u64) bool {
        if (file_size < self.data_base_offset) return false;
        const data_bytes = file_size - self.data_base_offset;
        for (self.entries) |e| {
            if (e.data_end > data_bytes) return false;
        }
        return true;
    }
};

/// Element size of a SafeTensors dtype, or null if the dtype is unknown.
pub fn dtypeBytes(dtype: []const u8) ?u64 {
    const sizes = [_]struct { u64, []const []const u8 }{
        .{ 1, &.{ "BOOL", "U8", "I8" } },
        .{ 2, &.{ "BF16", "F16", "U16", "I16" } },
        .{ 4, &.{ "F32", "U32", "I32" } },
        .{ 8, &.{ "F64", "U64", "I64" } },
    };
    for (sizes) |s| {
        for (s[1]) |name| {
            if (std.mem.eql(u8, name, dtype)) return s[0];
        }
    }
    return null;
}

/// Byte size of a tensor, or null if it does not fit in 64 bits.
fn tensorBytes(elem_bytes: u64, shape: []const u64) ?u64 {
    var n = elem_bytes;
    for (shape) |d| n = std.math.mul(u64, n, d) catch return null;
    return n;
}

pub const ParseError = error{
    TruncatedHeader,
    HeaderTooLarge,
    InvalidHeaderJson,
    InvalidTensorEntry,
    InvalidOffsets,
    UnsupportedSafetensorsDType,
    OutOfMemory,
};

pub const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Parses a `.safetensors` binary header from an in-memory buffer slice.
/// Refuses a header longer than `MAX_HEADER_BYTES`, bad JSON, an unknown dtype, and a tensor whose byte
/// range does not have exactly the size of its shape. Whether the range is inside the file is checked
/// by `HeaderManifest.fitsInFile`.
pub fn parseSafetensorsHeader(allocator: Allocator, bytes: []const u8) ParseError!HeaderManifest {
    if (bytes.len < 8) return error.TruncatedHeader;
    const hdr_len = std.mem.readInt(u64, bytes[0..8], .little);
    if (hdr_len == 0 or hdr_len > MAX_HEADER_BYTES) return error.HeaderTooLarge;
    if (bytes.len < 8 + hdr_len) return error.TruncatedHeader;

    const json_slice = bytes[8 .. 8 + @as(usize, @intCast(hdr_len))];
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_slice, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidHeaderJson,
    };
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidHeaderJson;
    const root = parsed.value.object;

    var entries: std.ArrayList(TensorEntry) = .empty;
    errdefer entries.deinit(allocator);
    var strings: std.ArrayList([]u8) = .empty;
    errdefer {
        for (strings.items) |s| allocator.free(s);
        strings.deinit(allocator);
    }

    var it = root.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) continue;
        if (kv.value_ptr.* != .object) return error.InvalidTensorEntry;
        const obj = kv.value_ptr.object;

        const dt_val = obj.get("dtype") orelse return error.InvalidTensorEntry;
        const sh_val = obj.get("shape") orelse return error.InvalidTensorEntry;
        const off_val = obj.get("data_offsets") orelse return error.InvalidTensorEntry;
        if (dt_val != .string or sh_val != .array or off_val != .array) return error.InvalidTensorEntry;
        if (sh_val.array.items.len > MAX_DIMS or off_val.array.items.len != 2) return error.InvalidTensorEntry;

        var shape: [MAX_DIMS]u64 = @splat(0);
        for (sh_val.array.items, 0..) |dim_v, di| {
            if (dim_v != .integer or dim_v.integer < 0) return error.InvalidTensorEntry;
            shape[di] = @intCast(dim_v.integer);
        }
        const off0 = off_val.array.items[0];
        const off1 = off_val.array.items[1];
        if (off0 != .integer or off1 != .integer or off0.integer < 0 or off1.integer < off0.integer) {
            return error.InvalidOffsets;
        }
        const elem_bytes = dtypeBytes(dt_val.string) orelse return error.UnsupportedSafetensorsDType;
        const want_bytes = tensorBytes(elem_bytes, shape[0..sh_val.array.items.len]) orelse return error.InvalidOffsets;
        if (@as(u64, @intCast(off1.integer - off0.integer)) != want_bytes) return error.InvalidOffsets;

        try strings.ensureUnusedCapacity(allocator, 2);
        const name_copy = try allocator.dupe(u8, key);
        strings.appendAssumeCapacity(name_copy);
        const dt_copy = try allocator.dupe(u8, dt_val.string);
        strings.appendAssumeCapacity(dt_copy);

        try entries.append(allocator, .{
            .name = name_copy,
            .dtype = dt_copy,
            .ndim = @intCast(sh_val.array.items.len),
            .shape = shape,
            .data_start = @intCast(off0.integer),
            .data_end = @intCast(off1.integer),
        });
    }

    const owned_entries = try entries.toOwnedSlice(allocator);
    errdefer allocator.free(owned_entries);
    const owned_strings = try strings.toOwnedSlice(allocator);

    return .{
        .allocator = allocator,
        .data_base_offset = 8 + hdr_len,
        .entries = owned_entries,
        .backing_strings = owned_strings,
    };
}

/// Identifies a PLE n-gram embedding shard tensor name and extracts `(layer, shard)`.
/// Supports BOTH `.ngram_embedding.shard_{d}.{weight,scales,biases}` (HINT4L/HINT4XL/BF16 packs)
/// AND `.ngram_embedding.shards.{d}.{weight,scales,biases}` (MLX affine `oQ4e` packs).
pub fn parsePleShardName(name: []const u8) ?struct { layer: u32, shard: u32 } {
    const markers = [_][]const u8{
        ".ple.ple_embedding.ngram_embedding.shard_",
        ".ple.ple_embedding.ngram_embedding.shards.",
    };
    const suffixes = [_][]const u8{ ".weight", ".scales", ".biases" };
    for (markers) |marker| {
        const mpos = std.mem.indexOf(u8, name, marker) orelse continue;
        for (suffixes) |sfx| {
            if (!std.mem.endsWith(u8, name, sfx)) continue;
            const before = name[0..mpos];
            const dot = std.mem.lastIndexOfScalar(u8, before, '.') orelse return null;
            const layer = std.fmt.parseInt(u32, before[dot + 1 ..], 10) catch return null;
            const after = name[mpos + marker.len .. name.len - sfx.len];
            if (after.len == 0) return null;
            const shard = std.fmt.parseInt(u32, after, 10) catch return null;
            return .{ .layer = layer, .shard = shard };
        }
    }
    return null;
}

/// The name of a tensor of the vision encoder without the prefix of its pack, null for every other tensor.
pub fn visionTensorName(name: []const u8) ?[]const u8 {
    for ([_][]const u8{ "model.visual.", "visual.", "vision_tower." }) |prefix| {
        if (std.mem.startsWith(u8, name, prefix)) return name[prefix.len..];
    }
    return null;
}

/// True for tensors skipped by text-only inference (PLE shards loaded into host/GPU table
/// separately, and multimodal vision encoder weights).
pub fn isUnusedTextModelKey(name: []const u8) bool {
    return parsePleShardName(name) != null or visionTensorName(name) != null;
}

test "safetensors_manifest: parses binary header, validates offsets, and classifies PLE/visual keys" {
    const testing = std.testing;
    const json =
        \\{"__metadata__":{"format":"pt"},
        \\"model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"U8","shape":[1024,76],"data_offsets":[0,77824]},
        \\"model.layers.0.self_attn.q_proj.weight":{"dtype":"U32","shape":[4096,256],"data_offsets":[77824,4272128]}}
    ;
    var buf: [8 + json.len]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], json.len, .little);
    @memcpy(buf[8..], json);

    var mf = try parseSafetensorsHeader(testing.allocator, &buf);
    defer mf.deinit();
    try testing.expectEqual(@as(usize, 2), mf.entries.len);
    try testing.expectEqual(@as(u64, 8 + json.len), mf.data_base_offset);

    const ple_ent = mf.find("model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight").?;
    try testing.expectEqualStrings("U8", ple_ent.dtype);
    try testing.expectEqual(@as(u64, 77824), ple_ent.byteLen());

    const parsed_ple = parsePleShardName(ple_ent.name).?;
    try testing.expectEqual(@as(u32, 2), parsed_ple.layer);
    try testing.expectEqual(@as(u32, 0), parsed_ple.shard);
    try testing.expect(isUnusedTextModelKey(ple_ent.name));
    const parsed_oq4e = parsePleShardName("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.19.scales").?;
    try testing.expectEqual(@as(u32, 1), parsed_oq4e.layer);
    try testing.expectEqual(@as(u32, 19), parsed_oq4e.shard);
    try testing.expect(isUnusedTextModelKey("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight"));
    try testing.expect(isUnusedTextModelKey("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases"));
    try testing.expect(isUnusedTextModelKey("model.visual.patch_embed.weight"));
    try testing.expect(!isUnusedTextModelKey("model.layers.0.self_attn.q_proj.weight"));

    // Fail-closed on inverted offsets
    const bad_json = "{\"t\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[16,8]}}";
    var bad_buf: [8 + bad_json.len]u8 = undefined;
    std.mem.writeInt(u64, bad_buf[0..8], bad_json.len, .little);
    @memcpy(bad_buf[8..], bad_json);
    try testing.expectError(error.InvalidOffsets, parseSafetensorsHeader(testing.allocator, &bad_buf));
}

test "safetensors_manifest (#44): a tensor whose bytes do not match its shape and dtype is refused" {
    const testing = std.testing;
    const cases = [_]struct { json: []const u8, want: ?ParseError }{
        .{ .json = "{\"t\":{\"dtype\":\"BF16\",\"shape\":[2,3],\"data_offsets\":[8,20]}}", .want = null },
        .{ .json = "{\"t\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[0,4]}}", .want = null },
        .{ .json = "{\"t\":{\"dtype\":\"I64\",\"shape\":[0,7],\"data_offsets\":[4,4]}}", .want = null },
        .{ .json = "{\"t\":{\"dtype\":\"BF16\",\"shape\":[2,3],\"data_offsets\":[0,24]}}", .want = error.InvalidOffsets },
        .{ .json = "{\"t\":{\"dtype\":\"BF16\",\"shape\":[2,3],\"data_offsets\":[0,10]}}", .want = error.InvalidOffsets },
        // The product wraps to 0 in 64 bits.
        .{ .json = "{\"t\":{\"dtype\":\"F32\",\"shape\":[4611686018427387904],\"data_offsets\":[0,0]}}", .want = error.InvalidOffsets },
        .{ .json = "{\"t\":{\"dtype\":\"U8\",\"shape\":[4294967296,4294967296],\"data_offsets\":[0,0]}}", .want = error.InvalidOffsets },
        .{ .json = "{\"t\":{\"dtype\":\"Q3\",\"shape\":[4],\"data_offsets\":[0,4]}}", .want = error.UnsupportedSafetensorsDType },
    };
    for (cases) |c| {
        const buf = try testing.allocator.alloc(u8, 8 + c.json.len);
        defer testing.allocator.free(buf);
        std.mem.writeInt(u64, buf[0..8], c.json.len, .little);
        @memcpy(buf[8..], c.json);
        errdefer std.debug.print("{s}\n", .{c.json});
        if (c.want) |want| {
            try testing.expectError(want, parseSafetensorsHeader(testing.allocator, buf));
        } else {
            var mf = try parseSafetensorsHeader(testing.allocator, buf);
            mf.deinit();
        }
    }
}

test "safetensors_manifest (#35): parseSafetensorsHeader leaks zero bytes on any OOM" {
    const testing = std.testing;
    const json = "{\"w\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}}";
    var buf: [8 + json.len]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], json.len, .little);
    @memcpy(buf[8..], json);

    const Case = struct {
        fn run(alloc: std.mem.Allocator, data: []const u8) !void {
            var mf = try parseSafetensorsHeader(alloc, data);
            mf.deinit();
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Case.run, .{&buf});
}
