// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX multi-shard SafeTensors directory indexer & route-aware tensor manifest
//! validator for `quicksilver-ai/qwen4` (`routes/hint8` and `routes/oq4e`).
//!
//! Reads either `model.safetensors` or `model.safetensors.index.json` + shard headers,
//! skips unused multimodal vision tensors, separates resident/mmap PLE shards, and
//! validates every required linear/MoE/router/norm tensor shape & dtype fail-closed
//! before any GPU allocation or dispatch.

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors_manifest.zig");
const config = @import("../config.zig");
const route = @import("../route.zig");
const weights = @import("../routes/weights.zig");

pub const IndexedTensor = struct {
    shard_index: u32,
    file_offset: u64,
    entry: st.TensorEntry,
};

pub const CheckpointIndex = struct {
    allocator: Allocator,
    shard_paths: [][]u8,
    manifests: []st.HeaderManifest,
    tensors: std.StringHashMapUnmanaged(IndexedTensor),
    ple_shard_count: u32,
    skipped_vision_count: u32,
    has_mtp_tensors: bool,
    has_dflash2_tensors: bool,

    pub fn deinit(self: *CheckpointIndex) void {
        self.tensors.deinit(self.allocator);
        for (self.manifests) |*m| m.deinit();
        self.allocator.free(self.manifests);
        for (self.shard_paths) |p| self.allocator.free(p);
        self.allocator.free(self.shard_paths);
    }

    pub fn get(self: *const CheckpointIndex, name: []const u8) ?IndexedTensor {
        return self.tensors.get(name);
    }

    pub fn totalTensorBytes(self: *const CheckpointIndex) u64 {
        var sum: u64 = 0;
        var it = self.tensors.valueIterator();
        while (it.next()) |v| sum +|= v.entry.byteLen();
        return sum;
    }
};

pub const LoadIndexError = st.ParseError || weights.ValidationError || error{
    NoSafetensorsFound,
    IndexFileReadFailed,
    ShardReadFailed,
    DuplicateTensorName,
    MissingRequiredTensor,
    InvalidIndexJson,
};

fn readSafetensorsHeaderFromFile(allocator: Allocator, io: std.Io, path: []const u8) LoadIndexError!st.HeaderManifest {
    const cwd = std.Io.Dir.cwd();
    const f = cwd.openFile(io, path, .{}) catch return error.ShardReadFailed;
    defer f.close(io);

    var len_buf: [8]u8 = undefined;
    var rdr = f.reader(io, &.{});
    rdr.interface.readSliceAll(&len_buf) catch return error.TruncatedHeader;
    const hdr_len = std.mem.readInt(u64, &len_buf, .little);
    if (hdr_len == 0 or hdr_len > st.MAX_HEADER_BYTES) return error.HeaderTooLarge;

    const full_buf = try allocator.alloc(u8, 8 + @as(usize, @intCast(hdr_len)));
    defer allocator.free(full_buf);
    @memcpy(full_buf[0..8], &len_buf);
    rdr.interface.readSliceAll(full_buf[8..]) catch return error.TruncatedHeader;

    return st.parseSafetensorsHeader(allocator, full_buf);
}

fn collectShardNames(allocator: Allocator, io: std.Io, model_dir: []const u8) LoadIndexError![][]u8 {
    const cwd = std.Io.Dir.cwd();

    const idx_path = try std.fs.path.join(allocator, &.{ model_dir, "model.safetensors.index.json" });
    defer allocator.free(idx_path);

    if (cwd.readFileAlloc(io, idx_path, allocator, .limited(32 * 1024 * 1024))) |idx_bytes| {
        defer allocator.free(idx_bytes);
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{}) catch return error.InvalidIndexJson;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidIndexJson;
        const wm = parsed.value.object.get("weight_map") orelse return error.InvalidIndexJson;
        if (wm != .object) return error.InvalidIndexJson;

        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(allocator);
        var out: std.ArrayList([]u8) = .empty;
        errdefer {
            for (out.items) |p| allocator.free(p);
            out.deinit(allocator);
        }

        var it = wm.object.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.* != .string) return error.InvalidIndexJson;
            const fname = kv.value_ptr.string;
            if (seen.contains(fname)) continue;
            const full = try std.fs.path.join(allocator, &.{ model_dir, fname });
            errdefer allocator.free(full);
            try seen.put(allocator, fname, {});
            try out.append(allocator, full);
        }
        if (out.items.len == 0) return error.NoSafetensorsFound;
        return out.toOwnedSlice(allocator);
    } else |_| {}

    const single_path = try std.fs.path.join(allocator, &.{ model_dir, "model.safetensors" });
    errdefer allocator.free(single_path);
    cwd.access(io, single_path, .{}) catch return error.NoSafetensorsFound;
    const out = try allocator.alloc([]u8, 1);
    out[0] = single_path;
    return out;
}

/// Indexes all SafeTensors shards in `model_dir` (header-only reads, zero tensor data I/O).
pub fn indexCheckpointDir(allocator: Allocator, model_dir: []const u8) LoadIndexError!CheckpointIndex {
    const io = std.Io.Threaded.global_single_threaded.io();
    const shard_paths = try collectShardNames(allocator, io, model_dir);
    errdefer {
        for (shard_paths) |p| allocator.free(p);
        allocator.free(shard_paths);
    }

    const manifests = try allocator.alloc(st.HeaderManifest, shard_paths.len);
    var loaded_cnt: usize = 0;
    errdefer {
        for (manifests[0..loaded_cnt]) |*m| m.deinit();
        allocator.free(manifests);
    }

    var tensors: std.StringHashMapUnmanaged(IndexedTensor) = .empty;
    errdefer tensors.deinit(allocator);

    var ple_shards: u32 = 0;
    var vision_skipped: u32 = 0;
    var has_mtp = false;
    var has_dflash2 = false;

    for (shard_paths, 0..) |sp, si| {
        manifests[si] = try readSafetensorsHeaderFromFile(allocator, io, sp);
        loaded_cnt = si + 1;
        for (manifests[si].entries) |ent| {
            if (st.parsePleShardName(ent.name) != null) {
                ple_shards += 1;
            } else if (std.mem.startsWith(u8, ent.name, "model.visual.") or std.mem.startsWith(u8, ent.name, "visual.")) {
                vision_skipped += 1;
                continue;
            }
            if (std.mem.startsWith(u8, ent.name, "mtp.")) has_mtp = true;
            if (std.mem.startsWith(u8, ent.name, "dflash2.")) has_dflash2 = true;

            const gop = try tensors.getOrPut(allocator, ent.name);
            if (gop.found_existing) return error.DuplicateTensorName;
            gop.value_ptr.* = .{
                .shard_index = @intCast(si),
                .file_offset = manifests[si].data_base_offset + ent.data_start,
                .entry = ent,
            };
        }
    }

    return .{
        .allocator = allocator,
        .shard_paths = shard_paths,
        .manifests = manifests,
        .tensors = tensors,
        .ple_shard_count = ple_shards,
        .skipped_vision_count = vision_skipped,
        .has_mtp_tensors = has_mtp,
        .has_dflash2_tensors = has_dflash2,
    };
}

fn parseDTypeTag(s: []const u8) ?weights.DTypeTag {
    if (std.mem.eql(u8, s, "F32")) return .f32;
    if (std.mem.eql(u8, s, "BF16")) return .bf16;
    if (std.mem.eql(u8, s, "F16")) return .f16;
    if (std.mem.eql(u8, s, "I8")) return .i8;
    if (std.mem.eql(u8, s, "U8")) return .u8;
    if (std.mem.eql(u8, s, "U32")) return .u32;
    if (std.mem.eql(u8, s, "U64")) return .u64;
    return null;
}

/// Validates a named linear projection inside `idx` against the active route (`hint8` vs `oq4e`).
pub fn validateLinearProjection(
    idx: *const CheckpointIndex,
    active_route: route.ActiveRoute,
    cfg: config.Config,
    prefix: []const u8,
    n_dim: u64,
    k_dim: u64,
) LoadIndexError!void {
    var w_name_buf: [256]u8 = undefined;
    var s_name_buf: [256]u8 = undefined;
    var b_name_buf: [256]u8 = undefined;

    const w_name = std.fmt.bufPrint(&w_name_buf, "{s}.weight", .{prefix}) catch return error.MissingRequiredTensor;
    const w_ent = (idx.get(w_name) orelse return error.MissingRequiredTensor).entry;
    if (w_ent.ndim != 2) return error.InvalidDimensions;
    const w_dt = parseDTypeTag(w_ent.dtype) orelse return error.WeightDtypeMismatch;

    switch (active_route) {
        .hint8 => {
            const s_name = std.fmt.bufPrint(&s_name_buf, "{s}.scales", .{prefix}) catch return error.MissingRequiredTensor;
            const s_ent = (idx.get(s_name) orelse return error.MissingRequiredTensor).entry;
            if (s_ent.ndim != 2) return error.ScaleShapeMismatch;
            const s_dt = parseDTypeTag(s_ent.dtype) orelse return error.ScaleDtypeMismatch;
            try weights.validateHint8B256f(
                n_dim,
                k_dim,
                .{ w_ent.shape[0], w_ent.shape[1] },
                w_dt,
                .{ s_ent.shape[0], s_ent.shape[1] },
                s_dt,
            );
        },
        .oq4e => {
            if (cfg.affine.enabled and cfg.affine.bits == 4) {
                const s_name = std.fmt.bufPrint(&s_name_buf, "{s}.scales", .{prefix}) catch return error.MissingRequiredTensor;
                const b_name = std.fmt.bufPrint(&b_name_buf, "{s}.biases", .{prefix}) catch return error.MissingRequiredTensor;
                const s_ent = (idx.get(s_name) orelse return error.MissingRequiredTensor).entry;
                const b_ent = (idx.get(b_name) orelse return error.MissingRequiredTensor).entry;
                if (s_ent.ndim != 2) return error.ScaleShapeMismatch;
                if (b_ent.ndim != 2) return error.BiasShapeMismatch;
                const s_dt = parseDTypeTag(s_ent.dtype) orelse return error.ScaleDtypeMismatch;
                const b_dt = parseDTypeTag(b_ent.dtype) orelse return error.BiasDtypeMismatch;
                try weights.validateAffineQ4G64(
                    n_dim,
                    k_dim,
                    .{ w_ent.shape[0], w_ent.shape[1] },
                    w_dt,
                    .{ s_ent.shape[0], s_ent.shape[1] },
                    s_dt,
                    .{ b_ent.shape[0], b_ent.shape[1] },
                    b_dt,
                );
            } else {
                if (w_dt != .bf16 and w_dt != .f16) return error.WeightDtypeMismatch;
                if (w_ent.shape[0] != n_dim or w_ent.shape[1] != k_dim) return error.InvalidDimensions;
            }
        },
        .rdna_gguf => {
            // RDNA GGUF checkpoints store quantized blocks in GGUF container tensors (Q4_0/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS),
            // validated through `quickformats.GgufFile` rather than Safetensors float/affine layouts.
            return error.WeightDtypeMismatch;
        },
    }
}
