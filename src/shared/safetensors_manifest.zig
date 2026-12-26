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
};

pub const ParseError = error{
    TruncatedHeader,
    HeaderTooLarge,
    InvalidHeaderJson,
    InvalidTensorEntry,
    InvalidOffsets,
    OutOfMemory,
};

pub const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Parses a `.safetensors` binary header from an in-memory buffer slice.
/// Validates `header_len <= MAX_HEADER_BYTES`, valid JSON object, and monotonic `data_offsets[0] <= data_offsets[1]`.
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

/// True for tensors skipped by text-only inference (PLE shards loaded into host/GPU table
/// separately, and multimodal vision encoder weights).
pub fn isUnusedTextModelKey(name: []const u8) bool {
    if (parsePleShardName(name) != null) return true;
    if (std.mem.startsWith(u8, name, "model.visual.") or std.mem.startsWith(u8, name, "visual.")) return true;
    return false;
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
