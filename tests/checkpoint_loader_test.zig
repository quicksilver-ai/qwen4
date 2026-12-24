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

test "model_weights: pack-driven quant reader validates Q4/Q6/Q8, returns UnsupportedAffineQuantFormat for Q6/Q8, and fails closed on shape mismatch" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg_json =
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "text_config": {
        \\    "vocab_size": 64,
        \\    "hidden_size": 2048,
        \\    "num_hidden_layers": 1,
        \\    "num_attention_heads": 16,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 128
        \\  },
        \\  "quantization": {
        \\    "group_size": 64,
        \\    "bits": 4,
        \\    "mode": "affine",
        \\    "language_model.lm_head": {"bits": 6, "group_size": 64, "mode": "affine"},
        \\    "language_model.model.layers.0.linear_attn.in_proj_qkv": {"bits": 8, "group_size": 64, "mode": "affine"},
        \\    "language_model.model.layers.0.mlp.shared_expert.down_proj": {"bits": 8, "group_size": 128, "mode": "affine"},
        \\    "language_model.model.layers.0.bad_spec_proj": {"bits": 6, "group_size": 64, "mode": "affine"}
        \\  }
        \\}
    ;

    // Header-only synthetic SafeTensors matching real oQ4e shapes (tested via `.plan` sink — zero payload I/O).
    const shard_hdr =
        \\{"language_model.model.layers.0.ok_q4.weight":{"dtype":"U32","shape":[64,256],"data_offsets":[0,65536]},
        \\"language_model.model.layers.0.ok_q4.scales":{"dtype":"BF16","shape":[64,32],"data_offsets":[65536,69632]},
        \\"language_model.model.layers.0.ok_q4.biases":{"dtype":"BF16","shape":[64,32],"data_offsets":[69632,73728]},
        \\"language_model.lm_head.weight":{"dtype":"U32","shape":[64,384],"data_offsets":[73728,172032]},
        \\"language_model.lm_head.scales":{"dtype":"BF16","shape":[64,32],"data_offsets":[172032,176128]},
        \\"language_model.lm_head.biases":{"dtype":"BF16","shape":[64,32],"data_offsets":[176128,180224]},
        \\"language_model.model.layers.0.linear_attn.in_proj_qkv.weight":{"dtype":"U32","shape":[64,512],"data_offsets":[180224,311296]},
        \\"language_model.model.layers.0.linear_attn.in_proj_qkv.scales":{"dtype":"BF16","shape":[64,32],"data_offsets":[311296,315392]},
        \\"language_model.model.layers.0.linear_attn.in_proj_qkv.biases":{"dtype":"BF16","shape":[64,32],"data_offsets":[315392,319488]},
        \\"language_model.model.layers.0.mlp.shared_expert.down_proj.weight":{"dtype":"U32","shape":[64,128],"data_offsets":[319488,352256]},
        \\"language_model.model.layers.0.mlp.shared_expert.down_proj.scales":{"dtype":"BF16","shape":[64,4],"data_offsets":[352256,352768]},
        \\"language_model.model.layers.0.mlp.shared_expert.down_proj.biases":{"dtype":"BF16","shape":[64,4],"data_offsets":[352768,353280]},
        \\"language_model.model.layers.0.bad_spec_proj.weight":{"dtype":"U32","shape":[64,256],"data_offsets":[353280,418816]},
        \\"language_model.model.layers.0.bad_spec_proj.scales":{"dtype":"BF16","shape":[64,32],"data_offsets":[418816,422912]},
        \\"language_model.model.layers.0.bad_spec_proj.biases":{"dtype":"BF16","shape":[64,32],"data_offsets":[422912,427008]},
        \\"language_model.model.layers.0.bad_bias.weight":{"dtype":"U32","shape":[64,256],"data_offsets":[427008,492544]},
        \\"language_model.model.layers.0.bad_bias.scales":{"dtype":"BF16","shape":[64,32],"data_offsets":[492544,496640]},
        \\"language_model.model.layers.0.bad_bias.biases":{"dtype":"BF16","shape":[64,16],"data_offsets":[496640,498688]}}
    ;

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    try writeSyntheticShard(tmp.dir, io, "model.safetensors", shard_hdr, 0);

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir_path);

    const cfg = try qwen4.config.parseConfigJson(testing.allocator, cfg_json);
    var qm = (try qwen4.config.loadQuantConfigFromDir(testing.allocator, dir_path)).?;
    defer qm.deinit();

    var idx = try loader.indexCheckpointDir(testing.allocator, dir_path);
    defer idx.deinit();

    var sink: qwen4.model_weights.WeightSink = .{ .plan = .{} };
    var count: u32 = 0;
    var bytes: u64 = 0;

    // 1. Default Q4-G64 tensor validates and loads cleanly.
    const ok_lin = try qwen4.model_weights.loadLinearTensorWithQuant(
        &sink,
        &idx,
        "language_model.model.layers.0.ok_q4",
        .oq4e,
        &qm,
        cfg.affine,
        &count,
        &bytes,
    );
    try testing.expect(ok_lin == .q4_g64);
    try testing.expectEqual(@as(u32, 3), count);

    // 2. Valid Q6-G64 (lm_head), Q8-G64 (in_proj_qkv), and Q8-G128 (shared_expert.down_proj)
    //    pass shape validation and return distinct UnsupportedAffineQuantFormat (not ScaleShapeMismatch).
    try testing.expectError(
        error.UnsupportedAffineQuantFormat,
        qwen4.model_weights.loadLinearTensorWithQuant(&sink, &idx, "language_model.lm_head", .oq4e, &qm, cfg.affine, &count, &bytes),
    );
    try testing.expectError(
        error.UnsupportedAffineQuantFormat,
        qwen4.model_weights.loadLinearTensorWithQuant(&sink, &idx, "language_model.model.layers.0.linear_attn.in_proj_qkv", .oq4e, &qm, cfg.affine, &count, &bytes),
    );
    try testing.expectError(
        error.UnsupportedAffineQuantFormat,
        qwen4.model_weights.loadLinearTensorWithQuant(&sink, &idx, "language_model.model.layers.0.mlp.shared_expert.down_proj", .oq4e, &qm, cfg.affine, &count, &bytes),
    );

    // 3. Config-vs-SafeTensors mismatch (config says Q6-G64, SafeTensors has Q4-G64 shapes)
    //    MUST still fail closed with ScaleShapeMismatch.
    try testing.expectError(
        error.ScaleShapeMismatch,
        qwen4.model_weights.loadLinearTensorWithQuant(&sink, &idx, "language_model.model.layers.0.bad_spec_proj", .oq4e, &qm, cfg.affine, &count, &bytes),
    );

    // 4. Mismatched biases shape fails closed with BiasShapeMismatch.
    try testing.expectError(
        error.BiasShapeMismatch,
        qwen4.model_weights.loadLinearTensorWithQuant(&sink, &idx, "language_model.model.layers.0.bad_bias", .oq4e, &qm, cfg.affine, &count, &bytes),
    );

    // 5. Directory without config.json returns null cleanly from loadQuantConfigFromDir.
    var empty_tmp = testing.tmpDir(.{});
    defer empty_tmp.cleanup();
    const empty_dir = try empty_tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(empty_dir);
    const empty_qm = try qwen4.config.loadQuantConfigFromDir(testing.allocator, empty_dir);
    try testing.expect(empty_qm == null);
}
