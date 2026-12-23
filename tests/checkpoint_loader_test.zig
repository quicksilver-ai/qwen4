// SPDX-License-Identifier: Apache-2.0
//! Tests for zero-MLX multi-shard SafeTensors indexer & dual-route (`hint8` / `oq4e`)
//! fail-closed projection manifest validator.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const loader = qwen4.checkpoint_loader;

fn writeSyntheticShard(dir: std.Io.Dir, io: std.Io, name: []const u8, json_hdr: []const u8, payload_bytes: usize) !void {
    const f = try dir.createFile(io, name, .{});
    defer f.close(io);
    var hdr_len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_bytes, json_hdr.len, .little);
    try f.writeStreamingAll(io, &hdr_len_bytes);
    try f.writeStreamingAll(io, json_hdr);
    if (payload_bytes > 0) {
        const zeros = try testing.allocator.alloc(u8, payload_bytes);
        defer testing.allocator.free(zeros);
        @memset(zeros, 0);
        try f.writeStreamingAll(io, zeros);
    }
}

test "checkpoint_loader: multi-shard index, vision skip, PLE/MTP detection, and hint8 vs oq4e validation" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const shard0_hdr =
        \\{"model.layers.0.self_attn.o_proj.weight":{"dtype":"I8","shape":[2048,4096],"data_offsets":[0,8388608]},
        \\"model.layers.0.self_attn.o_proj.scales":{"dtype":"F32","shape":[16,2048],"data_offsets":[8388608,8519680]},
        \\"model.visual.patch_embed.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[8519680,8520192]}}
    ;
    const shard1_hdr =
        \\{"model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"U8","shape":[64,76],"data_offsets":[0,4864]},
        \\"mtp.fc.weight":{"dtype":"BF16","shape":[2048,4096],"data_offsets":[4864,16782080]},
        \\"model.layers.0.oq4e_proj.weight":{"dtype":"U32","shape":[2048,256],"data_offsets":[16782080,18879232]},
        \\"model.layers.0.oq4e_proj.scales":{"dtype":"BF16","shape":[2048,32],"data_offsets":[18879232,19010304]},
        \\"model.layers.0.oq4e_proj.biases":{"dtype":"BF16","shape":[2048,32],"data_offsets":[19010304,19141376]}}
    ;
    const index_json =
        \\{"weight_map":{
        \\"model.layers.0.self_attn.o_proj.weight":"model-00001-of-00002.safetensors",
        \\"model.layers.0.self_attn.o_proj.scales":"model-00001-of-00002.safetensors",
        \\"model.visual.patch_embed.weight":"model-00001-of-00002.safetensors",
        \\"model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight":"model-00002-of-00002.safetensors",
        \\"mtp.fc.weight":"model-00002-of-00002.safetensors",
        \\"model.layers.0.oq4e_proj.weight":"model-00002-of-00002.safetensors",
        \\"model.layers.0.oq4e_proj.scales":"model-00002-of-00002.safetensors",
        \\"model.layers.0.oq4e_proj.biases":"model-00002-of-00002.safetensors"
        \\}}
    ;

    try writeSyntheticShard(tmp.dir, io, "model-00001-of-00002.safetensors", shard0_hdr, 0);
    try writeSyntheticShard(tmp.dir, io, "model-00002-of-00002.safetensors", shard1_hdr, 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index_json });

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir_path);

    var idx = try loader.indexCheckpointDir(testing.allocator, dir_path);
    defer idx.deinit();

    try testing.expectEqual(@as(usize, 2), idx.shard_paths.len);
    try testing.expectEqual(@as(u32, 1), idx.ple_shard_count);
    try testing.expectEqual(@as(u32, 1), idx.skipped_vision_count);
    try testing.expect(idx.has_mtp_tensors);
    try testing.expect(!idx.has_dflash2_tensors);
    try testing.expect(idx.get("model.visual.patch_embed.weight") == null);

    // Validate HINT8-B256F projection
    var hint8_cfg: qwen4.config.Config = undefined;
    hint8_cfg.affine = .{ .enabled = false, .bits = 0, .group_size = 0 };
    try loader.validateLinearProjection(&idx, .hint8, hint8_cfg, "model.layers.0.self_attn.o_proj", 2048, 4096);
    // Refuses wrong dimensions
    try testing.expectError(
        error.InvalidDimensions,
        loader.validateLinearProjection(&idx, .hint8, hint8_cfg, "model.layers.0.self_attn.o_proj", 2048, 2048),
    );
    // Refuses missing projection
    try testing.expectError(
        error.MissingRequiredTensor,
        loader.validateLinearProjection(&idx, .hint8, hint8_cfg, "model.layers.99.self_attn.o_proj", 2048, 4096),
    );

    // Validate oq4e Q4-G64 projection
    var oq4e_cfg: qwen4.config.Config = undefined;
    oq4e_cfg.affine = .{ .enabled = true, .bits = 4, .group_size = 64 };
    try loader.validateLinearProjection(&idx, .oq4e, oq4e_cfg, "model.layers.0.oq4e_proj", 2048, 2048);
    // Cross-route fail-closed: HINT8 tensor fails oq4e Q4-G64 validation
    try testing.expectError(
        error.MissingRequiredTensor,
        loader.validateLinearProjection(&idx, .oq4e, oq4e_cfg, "model.layers.0.self_attn.o_proj", 2048, 4096),
    );
}

test "model_weights: maybeOverridePleHash allows absent keys and fails closed on wrong dtype or truncated shard" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp_bad_dt = testing.tmpDir(.{});
    defer tmp_bad_dt.cleanup();

    // 1. Wrong dtype (BF16 instead of I64) must return InvalidPleHashOverride
    const bad_dt_hdr =
        \\{"model.layers.2.ple.ple_embedding.layer_multipliers":{"dtype":"BF16","shape":[3],"data_offsets":[0,6]}}
    ;
    try writeSyntheticShard(tmp_bad_dt.dir, io, "model.safetensors", bad_dt_hdr, 6);
    const bad_dt_dir = try tmp_bad_dt.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(bad_dt_dir);

    var idx_bad_dt = try loader.indexCheckpointDir(testing.allocator, bad_dt_dir);
    defer idx_bad_dt.deinit();

    var nh = try qwen4.ple_hash.NgramHash.init(248320, 3, 4, 1000, 512, 42, 0, 151645);
    // Absent layer prefix succeeds cleanly (no-op)
    try qwen4.model_weights.maybeOverridePleHash(&idx_bad_dt, "model.layers.9", &nh);
    // Present key with wrong dtype fails closed
    try testing.expectError(
        error.InvalidPleHashOverride,
        qwen4.model_weights.maybeOverridePleHash(&idx_bad_dt, "model.layers.2", &nh),
    );

    // 2. Truncated shard payload for I64 override must return PleHashReadFailed
    var tmp_trunc = testing.tmpDir(.{});
    defer tmp_trunc.cleanup();
    const trunc_hdr =
        \\{"model.layers.2.ple.ple_embedding.layer_multipliers":{"dtype":"I64","shape":[3],"data_offsets":[0,24]}}
    ;
    try writeSyntheticShard(tmp_trunc.dir, io, "model.safetensors", trunc_hdr, 4);
    const trunc_dir = try tmp_trunc.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(trunc_dir);

    var idx_trunc = try loader.indexCheckpointDir(testing.allocator, trunc_dir);
    defer idx_trunc.deinit();
    try testing.expectError(
        error.PleHashReadFailed,
        qwen4.model_weights.maybeOverridePleHash(&idx_trunc, "model.layers.2", &nh),
    );
}
