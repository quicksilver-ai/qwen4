// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX multi-shard SafeTensors directory indexer & route-aware tensor manifest
//! validator for `quicksilver-ai/qwen4` (`routes/hint8` and `routes/oq4e`).
//!
//! Reads either `model.safetensors` or `model.safetensors.index.json` + shard headers,
//! keeps the tensors of the vision encoder apart, separates resident/mmap PLE shards, and
//! validates every required linear/MoE/router/norm tensor shape & dtype fail-closed
//! before any GPU allocation or dispatch.

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors_manifest.zig");
const config = @import("../config.zig");
const route = @import("../route.zig");
const weights = @import("../routes/weights.zig");
const pack_fs = @import("pack_fs.zig");
const Refusal = @import("metal_weights.zig").Refusal;

/// The refusal of a folder for which `probeSafetensorsWeights` is false. The argument is the folder.
pub const NO_WEIGHTS = "'{s}' has no weights: neither model.safetensors.index.json nor model.safetensors is there; run the download again";

pub const OpenShardError = error{
    ShardOpenFailed,
    /// The shard is not the file whose header was indexed, or was written since then.
    WeightFileChanged,
    OutOfMemory,
};
pub const ReadShardError = OpenShardError || error{ShardReadFailed};

pub const IndexedTensor = struct {
    shard_index: u32,
    file_offset: u64,
    entry: st.TensorEntry,
};

pub const CheckpointIndex = struct {
    allocator: Allocator,
    /// The open folder that holds the shards. Null only for an index built in memory by a test.
    pack: ?pack_fs.ModelPack = null,
    /// Bare file names inside `pack`.
    shard_names: [][]u8,
    /// What each shard was before its header was read (#344). Empty only without a `pack`.
    shard_ids: []pack_fs.FileId = &.{},
    manifests: []st.HeaderManifest,
    tensors: std.StringHashMapUnmanaged(IndexedTensor),
    /// The tensors of the vision encoder, by name without the prefix of the pack. They are not in `tensors`.
    vision: std.StringHashMapUnmanaged(IndexedTensor) = .empty,
    ple_shard_count: u32,
    has_mtp_tensors: bool,
    has_dflash2_tensors: bool,

    pub fn deinit(self: *CheckpointIndex) void {
        self.tensors.deinit(self.allocator);
        self.vision.deinit(self.allocator);
        for (self.manifests) |*m| m.deinit();
        self.allocator.free(self.manifests);
        self.allocator.free(self.shard_ids);
        pack_fs.freeNames(self.allocator, self.shard_names);
        if (self.pack) |*p| p.deinit();
    }

    /// Opens a shard. Refuses a file that is not the indexed one any more.
    pub fn openShard(self: *const CheckpointIndex, shard_index: u32) OpenShardError!pack_fs.Shard {
        if (shard_index >= self.shard_names.len) return error.ShardOpenFailed;
        const pack = if (self.pack) |*p| p else return error.ShardOpenFailed;
        var shard = pack.openShard(self.shard_names[shard_index]) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.ShardOpenFailed,
        };
        errdefer shard.close();
        try self.requireUnchanged(shard_index, &shard);
        return shard;
    }

    /// Refuses an open shard that was written since its header was indexed. A reader of an open shard
    /// calls this after its last read, before it uses the bytes.
    pub fn requireUnchanged(self: *const CheckpointIndex, shard_index: u32, shard: *const pack_fs.Shard) OpenShardError!void {
        const now = shard.id() catch return error.ShardOpenFailed;
        if (std.meta.eql(now, self.shard_ids[shard_index])) return;
        std.log.warn("qwen4: '{s}/{s}' changed while the model was loading", .{ shard.dir_path, shard.name });
        return error.WeightFileChanged;
    }

    /// Fills `dst` from byte `offset` of a shard.
    pub fn readShard(self: *const CheckpointIndex, shard_index: u32, offset: u64, dst: []u8) ReadShardError!void {
        var shard = try self.openShard(shard_index);
        defer shard.close();
        const read = shard.readAt(offset, dst);
        try self.requireUnchanged(shard_index, &shard);
        read catch return error.ShardReadFailed;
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
    /// `model.safetensors.index.json` lists a file that is not in the folder, for example after an
    /// interrupted download.
    WeightFileMissing,
    ShardReadFailed,
    DuplicateTensorName,
    MissingRequiredTensor,
    InvalidIndexJson,
    /// A shard name in `model.safetensors.index.json` is not a bare file name.
    UnsafeShardName,
    /// The model folder or a weight file exists but cannot be read.
    WeightsUnreadable,
    /// A header places a tensor past the end of its shard, for example after a broken download.
    TensorOutsideFile,
};

/// True if the folder holds `model.safetensors` or `model.safetensors.index.json`. False only if
/// they, or the folder, do not exist.
pub fn probeSafetensorsWeights(allocator: Allocator, model_dir: []const u8) error{ WeightsUnreadable, OutOfMemory }!bool {
    var pack = pack_fs.ModelPack.open(allocator, model_dir) catch |err| return switch (err) {
        error.NotFound => false,
        error.OutOfMemory => error.OutOfMemory,
        else => error.WeightsUnreadable,
    };
    defer pack.deinit();
    for ([_][]const u8{ "model.safetensors.index.json", "model.safetensors" }) |name| {
        const found = pack.exists(name) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.WeightsUnreadable,
        };
        if (found) return true;
    }
    return false;
}

fn readSafetensorsHeader(allocator: Allocator, pack: *const pack_fs.ModelPack, name: []const u8, id_out: *pack_fs.FileId, refusal_out: ?*Refusal) LoadIndexError!st.HeaderManifest {
    var shard = pack.openShard(name) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NotFound => return error.WeightFileMissing,
        else => {
            Refusal.setOpt(refusal_out, "'{s}/{s}' cannot be read: {s}", .{ pack.path, name, @errorName(err) });
            return error.ShardReadFailed;
        },
    };
    defer shard.close();
    // Before the header, so that a write during the read also counts as a change.
    id_out.* = shard.id() catch return error.ShardReadFailed;
    return parseShardHeader(allocator, &shard) catch |err| {
        if (err != error.OutOfMemory) {
            std.log.warn("qwen4: '{s}/{s}' is not a valid SafeTensors file: {s}", .{ pack.path, name, @errorName(err) });
            Refusal.setOpt(refusal_out, "'{s}/{s}' is not a valid SafeTensors file: {s}", .{ pack.path, name, @errorName(err) });
        }
        return err;
    };
}

fn refuseIncomplete(pack: *const pack_fs.ModelPack, shard_names: []const []u8, missing: []const u8, refusal_out: ?*Refusal) error{OutOfMemory}!void {
    var present: usize = 0;
    for (shard_names) |name| {
        // A file that cannot be read is there.
        const there = pack.exists(name) catch |err| if (err == error.OutOfMemory) return error.OutOfMemory else true;
        present += @intFromBool(there);
    }
    Refusal.setOpt(
        refusal_out,
        "'{s}' is incomplete: {s} is missing ({d} of {d} weight files are there); run the download again",
        .{ pack.path, missing, present, shard_names.len },
    );
}

fn parseShardHeader(allocator: Allocator, shard: *const pack_fs.Shard) LoadIndexError!st.HeaderManifest {
    if (shard.size() < 8) return error.TruncatedHeader;

    var len_buf: [8]u8 = undefined;
    shard.readAt(0, &len_buf) catch return error.ShardReadFailed;
    const hdr_len = std.mem.readInt(u64, &len_buf, .little);
    if (hdr_len == 0 or hdr_len > st.MAX_HEADER_BYTES) return error.HeaderTooLarge;
    if (hdr_len > shard.size() - 8) return error.TruncatedHeader;

    const full_buf = try allocator.alloc(u8, 8 + @as(usize, @intCast(hdr_len)));
    defer allocator.free(full_buf);
    shard.readAt(0, full_buf) catch return error.ShardReadFailed;

    var manifest = try st.parseSafetensorsHeader(allocator, full_buf);
    if (!manifest.fitsInFile(shard.size())) {
        manifest.deinit();
        return error.TensorOutsideFile;
    }
    return manifest;
}

fn collectShardNames(allocator: Allocator, pack: *const pack_fs.ModelPack, refusal_out: ?*Refusal) LoadIndexError![][]u8 {
    const idx_bytes_opt = pack.readOptional(allocator, "model.safetensors.index.json", 32 * 1024 * 1024) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.IndexFileReadFailed,
    };
    if (idx_bytes_opt) |idx_bytes| {
        defer allocator.free(idx_bytes);
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{}) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidIndexJson,
        };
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
            if (!pack_fs.isSafeName(fname)) {
                std.log.warn("qwen4: '{s}/model.safetensors.index.json' names a shard outside the folder", .{pack.path});
                return error.UnsafeShardName;
            }
            const name = try allocator.dupe(u8, fname);
            errdefer allocator.free(name);
            try seen.put(allocator, fname, {});
            try out.append(allocator, name);
        }
        if (out.items.len == 0) return error.NoSafetensorsFound;
        return out.toOwnedSlice(allocator);
    }

    const has_single = pack.exists("model.safetensors") catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.ShardReadFailed,
    };
    if (!has_single) {
        Refusal.setOpt(refusal_out, NO_WEIGHTS, .{pack.path});
        return error.NoSafetensorsFound;
    }
    const out = try allocator.alloc([]u8, 1);
    errdefer allocator.free(out);
    out[0] = try allocator.dupe(u8, "model.safetensors");
    return out;
}

/// Indexes all SafeTensors shards in `model_dir` (header-only reads, zero tensor data I/O).
pub fn indexCheckpointDir(allocator: Allocator, model_dir: []const u8) LoadIndexError!CheckpointIndex {
    return indexCheckpointDirWithRefusal(allocator, model_dir, null);
}

/// `refusal_out` gets a text if a weight file is missing or cannot be used, or the folder has none.
/// Every other error leaves it as it is.
pub fn indexCheckpointDirWithRefusal(allocator: Allocator, model_dir: []const u8, refusal_out: ?*Refusal) LoadIndexError!CheckpointIndex {
    const pack = pack_fs.ModelPack.open(allocator, model_dir) catch |err| return switch (err) {
        error.NotFound => error.NoSafetensorsFound,
        error.OutOfMemory => error.OutOfMemory,
        else => error.WeightsUnreadable,
    };
    return indexCheckpointPack(allocator, pack, refusal_out);
}

/// Like `indexCheckpointDirWithRefusal`, for an open folder. Takes `pack`, also if it fails.
pub fn indexCheckpointPack(allocator: Allocator, pack_in: pack_fs.ModelPack, refusal_out: ?*Refusal) LoadIndexError!CheckpointIndex {
    var pack = pack_in;
    errdefer pack.deinit();
    const shard_names = try collectShardNames(allocator, &pack, refusal_out);
    errdefer pack_fs.freeNames(allocator, shard_names);

    const shard_ids = try allocator.alloc(pack_fs.FileId, shard_names.len);
    errdefer allocator.free(shard_ids);
    const manifests = try allocator.alloc(st.HeaderManifest, shard_names.len);
    var loaded_cnt: usize = 0;
    errdefer {
        for (manifests[0..loaded_cnt]) |*m| m.deinit();
        allocator.free(manifests);
    }

    var tensors: std.StringHashMapUnmanaged(IndexedTensor) = .empty;
    errdefer tensors.deinit(allocator);
    var vision: std.StringHashMapUnmanaged(IndexedTensor) = .empty;
    errdefer vision.deinit(allocator);

    var ple_shards: u32 = 0;
    var has_mtp = false;
    var has_dflash2 = false;

    for (shard_names, 0..) |name, si| {
        manifests[si] = readSafetensorsHeader(allocator, &pack, name, &shard_ids[si], refusal_out) catch |err| {
            if (err == error.WeightFileMissing) try refuseIncomplete(&pack, shard_names, name, refusal_out);
            return err;
        };
        loaded_cnt = si + 1;
        for (manifests[si].entries) |ent| {
            if (st.parsePleShardName(ent.name) != null) ple_shards += 1;
            if (std.mem.startsWith(u8, ent.name, "mtp.")) has_mtp = true;
            if (std.mem.startsWith(u8, ent.name, "dflash2.")) has_dflash2 = true;

            const gop = if (st.visionTensorName(ent.name)) |name_in_encoder|
                try vision.getOrPut(allocator, name_in_encoder)
            else
                try tensors.getOrPut(allocator, ent.name);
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
        .pack = pack,
        .shard_names = shard_names,
        .shard_ids = shard_ids,
        .manifests = manifests,
        .tensors = tensors,
        .vision = vision,
        .ple_shard_count = ple_shards,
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
        .rdna_gguf, .rdna_hint => {
            // RDNA GGUF checkpoints store quantized blocks in GGUF container tensors (Q4_0/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS),
            // validated through `quickformats.GgufFile` rather than Safetensors float/affine layouts.
            return error.WeightDtypeMismatch;
        },
    }
}
