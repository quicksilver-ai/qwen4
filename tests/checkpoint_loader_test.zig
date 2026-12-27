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
    try f.setLength(io, 8 + json_hdr.len + payload_bytes);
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

    try writeSyntheticShard(tmp.dir, io, "model-00001-of-00002.safetensors", shard0_hdr, 8520192);
    try writeSyntheticShard(tmp.dir, io, "model-00002-of-00002.safetensors", shard1_hdr, 19141376);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index_json });

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir_path);

    var idx = try loader.indexCheckpointDir(testing.allocator, dir_path);
    defer idx.deinit();

    try testing.expectEqual(@as(usize, 2), idx.shard_names.len);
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
    try qwen4.model_weights.maybeOverridePleHash(&idx_bad_dt, "model.layers.9", &nh, null);
    // Present key with wrong dtype fails closed
    try testing.expectError(
        error.InvalidPleHashOverride,
        qwen4.model_weights.maybeOverridePleHash(&idx_bad_dt, "model.layers.2", &nh, null),
    );

    // 2. A shard that is cut after it was indexed must return PleHashReadFailed
    var tmp_trunc = testing.tmpDir(.{});
    defer tmp_trunc.cleanup();
    const trunc_hdr =
        \\{"model.layers.2.ple.ple_embedding.layer_multipliers":{"dtype":"I64","shape":[3],"data_offsets":[0,24]}}
    ;
    try writeSyntheticShard(tmp_trunc.dir, io, "model.safetensors", trunc_hdr, 24);
    const trunc_dir = try tmp_trunc.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(trunc_dir);

    var idx_trunc = try loader.indexCheckpointDir(testing.allocator, trunc_dir);
    defer idx_trunc.deinit();
    try writeSyntheticShard(tmp_trunc.dir, io, "model.safetensors", trunc_hdr, 4);
    try testing.expectError(
        error.PleHashReadFailed,
        qwen4.model_weights.maybeOverridePleHash(&idx_trunc, "model.layers.2", &nh, null),
    );
}

test "model_weights (#44): PLE hash values from the pack that divide by zero or point outside the table are refused" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const mw = qwen4.model_weights;
    const hdr =
        \\{"model.layers.2.ple.ple_embedding.ngram_heads_offsets":{"dtype":"I64","shape":[8],"data_offsets":[0,64]},
        \\"model.layers.2.ple.ple_embedding.ngram_heads_vocab_sizes":{"dtype":"I64","shape":[8],"data_offsets":[64,128]}}
    ;
    const max = std.math.maxInt(i64);
    const cases = [_]struct { offset: i64, size: i64, ok: bool }{
        .{ .offset = 0, .size = 1, .ok = true },
        .{ .offset = 5000, .size = 1009, .ok = true },
        .{ .offset = 0, .size = 0, .ok = false },
        .{ .offset = 0, .size = -7, .ok = false },
        .{ .offset = -1, .size = 1009, .ok = false },
        .{ .offset = max, .size = 1, .ok = false },
    };
    for (cases) |c| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var values: [16]i64 = @splat(1);
        values[3] = c.offset; // head 3
        values[8 + 3] = c.size;
        var file: std.ArrayList(u8) = .empty;
        defer file.deinit(testing.allocator);
        try file.appendSlice(testing.allocator, std.mem.asBytes(&std.mem.nativeToLittle(u64, hdr.len)));
        try file.appendSlice(testing.allocator, hdr);
        try file.appendSlice(testing.allocator, std.mem.sliceAsBytes(&values));
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file.items });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
        defer testing.allocator.free(dir);
        var idx = try loader.indexCheckpointDir(testing.allocator, dir);
        defer idx.deinit();

        var nh = try qwen4.ple_hash.NgramHash.init(248320, 3, 4, 1000, 512, 42, 0, 151645);
        errdefer std.debug.print("offset {d}, size {d}\n", .{ c.offset, c.size });
        const result = mw.maybeOverridePleHash(&idx, "model.layers.2", &nh, null);
        if (c.ok) try result else try testing.expectError(error.InvalidPleHashOverride, result);
    }

    // The last row of the last head must be inside the table.
    const nh = try qwen4.ple_hash.NgramHash.init(248320, 3, 4, 1000, 512, 42, 0, 151645);
    const last = nh.n_heads - 1;
    const rows: u64 = @intCast(nh.offsets[last] + nh.vocab[last]);
    try mw.requirePleHashInTable(&nh, rows, null);
    try testing.expectError(error.InvalidPleHashOverride, mw.requirePleHashInTable(&nh, rows - 1, null));
}

test "model_weights: pack-driven quant reader loads Q4/Q6/Q8 affine formats and fails closed on mismatch or unsupported bits" {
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
        \\    "language_model.model.embed_tokens": {"bits": 6, "group_size": 64, "mode": "affine"},
        \\    "language_model.model.layers.0.linear_attn.in_proj_qkv": {"bits": 8, "group_size": 64, "mode": "affine"},
        \\    "language_model.model.layers.0.mlp.shared_expert.down_proj": {"bits": 8, "group_size": 128, "mode": "affine"},
        \\    "language_model.model.layers.0.unsup_q3": {"bits": 3, "group_size": 64, "mode": "affine"},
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
        \\"language_model.model.embed_tokens.weight":{"dtype":"U32","shape":[64,384],"data_offsets":[180224,278528]},
        \\"language_model.model.embed_tokens.scales":{"dtype":"BF16","shape":[64,32],"data_offsets":[278528,282624]},
        \\"language_model.model.embed_tokens.biases":{"dtype":"BF16","shape":[64,32],"data_offsets":[282624,286720]},
        \\"language_model.model.layers.0.linear_attn.in_proj_qkv.weight":{"dtype":"U32","shape":[64,512],"data_offsets":[286720,417792]},
        \\"language_model.model.layers.0.linear_attn.in_proj_qkv.scales":{"dtype":"BF16","shape":[64,32],"data_offsets":[417792,421888]},
        \\"language_model.model.layers.0.linear_attn.in_proj_qkv.biases":{"dtype":"BF16","shape":[64,32],"data_offsets":[421888,425984]},
        \\"language_model.model.layers.0.mlp.shared_expert.down_proj.weight":{"dtype":"U32","shape":[64,128],"data_offsets":[425984,458752]},
        \\"language_model.model.layers.0.mlp.shared_expert.down_proj.scales":{"dtype":"BF16","shape":[64,4],"data_offsets":[458752,459264]},
        \\"language_model.model.layers.0.mlp.shared_expert.down_proj.biases":{"dtype":"BF16","shape":[64,4],"data_offsets":[459264,459776]},
        \\"language_model.model.layers.0.unsup_q3.weight":{"dtype":"U32","shape":[64,192],"data_offsets":[459776,508928]},
        \\"language_model.model.layers.0.unsup_q3.scales":{"dtype":"BF16","shape":[64,32],"data_offsets":[508928,513024]},
        \\"language_model.model.layers.0.unsup_q3.biases":{"dtype":"BF16","shape":[64,32],"data_offsets":[513024,517120]},
        \\"language_model.model.layers.0.bad_spec_proj.weight":{"dtype":"U32","shape":[64,256],"data_offsets":[517120,582656]},
        \\"language_model.model.layers.0.bad_spec_proj.scales":{"dtype":"BF16","shape":[64,32],"data_offsets":[582656,586752]},
        \\"language_model.model.layers.0.bad_spec_proj.biases":{"dtype":"BF16","shape":[64,32],"data_offsets":[586752,590848]},
        \\"language_model.model.layers.0.bad_bias.weight":{"dtype":"U32","shape":[64,256],"data_offsets":[590848,656384]},
        \\"language_model.model.layers.0.bad_bias.scales":{"dtype":"BF16","shape":[64,32],"data_offsets":[656384,660480]},
        \\"language_model.model.layers.0.bad_bias.biases":{"dtype":"BF16","shape":[64,16],"data_offsets":[660480,662528]}}
    ;

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    try writeSyntheticShard(tmp.dir, io, "model.safetensors", shard_hdr, 662528);

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir_path);

    const cfg = try qwen4.config.parseConfigJson(testing.allocator, cfg_json);
    var qm = (try qwen4.config.loadQuantConfigFromDir(testing.allocator, dir_path)).?;
    defer qm.deinit();

    var idx = try loader.indexCheckpointDir(testing.allocator, dir_path);
    defer idx.deinit();

    var sink = qwen4.model_weights.WeightSink.forPlan(null);
    var count: u32 = 0;
    var bytes: u64 = 0;

    // 1. Default Q4-G64 tensor validates and loads cleanly as `.q4_g64`.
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
    //    validate and load cleanly as `.affine` via `turbonax_nax_bf16`.
    const lm_lin = try qwen4.model_weights.loadLinearTensorWithQuant(&sink, &idx, "language_model.lm_head", .oq4e, &qm, cfg.affine, &count, &bytes);
    try testing.expect(lm_lin == .affine);
    try testing.expectEqual(@as(u8, 6), lm_lin.affine.bits);
    try testing.expectEqual(@as(u16, 64), lm_lin.affine.group_size);

    const emb_lin = try qwen4.model_weights.loadLinearTensorWithQuant(&sink, &idx, "language_model.model.embed_tokens", .oq4e, &qm, cfg.affine, &count, &bytes);
    try testing.expect(emb_lin == .affine);
    try testing.expectEqual(@as(u8, 6), emb_lin.affine.bits);
    try testing.expectEqual(@as(u16, 64), emb_lin.affine.group_size);

    const qkv_lin = try qwen4.model_weights.loadLinearTensorWithQuant(&sink, &idx, "language_model.model.layers.0.linear_attn.in_proj_qkv", .oq4e, &qm, cfg.affine, &count, &bytes);
    try testing.expect(qkv_lin == .affine);
    try testing.expectEqual(@as(u8, 8), qkv_lin.affine.bits);
    try testing.expectEqual(@as(u16, 64), qkv_lin.affine.group_size);

    const sh_lin = try qwen4.model_weights.loadLinearTensorWithQuant(&sink, &idx, "language_model.model.layers.0.mlp.shared_expert.down_proj", .oq4e, &qm, cfg.affine, &count, &bytes);
    try testing.expect(sh_lin == .affine);
    try testing.expectEqual(@as(u8, 8), sh_lin.affine.bits);
    try testing.expectEqual(@as(u16, 128), sh_lin.affine.group_size);

    // 2b. Unsupported bit-width (3-bit) still fails closed with UnsupportedAffineQuantFormat.
    try testing.expectError(
        error.UnsupportedAffineQuantFormat,
        qwen4.model_weights.loadLinearTensorWithQuant(&sink, &idx, "language_model.model.layers.0.unsup_q3", .oq4e, &qm, cfg.affine, &count, &bytes),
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

test "model_weights: refuses unaligned affine linear shapes at load with tensor name and shape" {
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
        \\    "language_model.model.layers.0.ok_sg_q8g64": {"bits": 8, "group_size": 64, "mode": "affine"},
        \\    "language_model.model.layers.0.bad_k_q8g64": {"bits": 8, "group_size": 64, "mode": "affine"},
        \\    "language_model.model.layers.0.bad_n_q8g128": {"bits": 8, "group_size": 128, "mode": "affine"},
        \\    "language_model.model.layers.0.bad_n_q6g64": {"bits": 6, "group_size": 64, "mode": "affine"},
        \\    "language_model.model.layers.0.bad_k_q6g64": {"bits": 6, "group_size": 64, "mode": "affine"}
        \\  }
        \\}
    ;
    // Logical shapes:
    // - ok_sg_q8g64:  [1, 2048]  Q8-G64  (w=[1,512] u32,  s/b=[1,32] bf16)  -> accepted (N=1 allowed on Q8-G64)
    // - bad_k_q8g64:  [64, 128]  Q8-G64  (w=[64,32] u32,  s/b=[64,2] bf16)  -> refused (K=128 % 256 != 0)
    // - bad_n_q8g128: [32, 512]  Q8-G128 (w=[32,128] u32, s/b=[32,4] bf16)  -> refused (N=32 % 64 != 0)
    // - bad_n_q6g64:  [32, 2048] Q6-G64  (w=[32,384] u32, s/b=[32,32] bf16) -> refused (N=32 % 64 != 0)
    // - bad_k_q6g64:  [64, 256]  Q6-G64  (w=[64,48] u32,  s/b=[64,4] bf16)  -> refused (K=256 % 512 != 0)
    const shard_hdr =
        \\{"language_model.model.layers.0.ok_sg_q8g64.weight":{"dtype":"U32","shape":[1,512],"data_offsets":[0,2048]},
        \\"language_model.model.layers.0.ok_sg_q8g64.scales":{"dtype":"BF16","shape":[1,32],"data_offsets":[2048,2112]},
        \\"language_model.model.layers.0.ok_sg_q8g64.biases":{"dtype":"BF16","shape":[1,32],"data_offsets":[2112,2176]},
        \\"language_model.model.layers.0.bad_k_q8g64.weight":{"dtype":"U32","shape":[64,32],"data_offsets":[2176,10368]},
        \\"language_model.model.layers.0.bad_k_q8g64.scales":{"dtype":"BF16","shape":[64,2],"data_offsets":[10368,10624]},
        \\"language_model.model.layers.0.bad_k_q8g64.biases":{"dtype":"BF16","shape":[64,2],"data_offsets":[10624,10880]},
        \\"language_model.model.layers.0.bad_n_q8g128.weight":{"dtype":"U32","shape":[32,128],"data_offsets":[10880,27264]},
        \\"language_model.model.layers.0.bad_n_q8g128.scales":{"dtype":"BF16","shape":[32,4],"data_offsets":[27264,27520]},
        \\"language_model.model.layers.0.bad_n_q8g128.biases":{"dtype":"BF16","shape":[32,4],"data_offsets":[27520,27776]},
        \\"language_model.model.layers.0.bad_n_q6g64.weight":{"dtype":"U32","shape":[32,384],"data_offsets":[27776,76928]},
        \\"language_model.model.layers.0.bad_n_q6g64.scales":{"dtype":"BF16","shape":[32,32],"data_offsets":[76928,78976]},
        \\"language_model.model.layers.0.bad_n_q6g64.biases":{"dtype":"BF16","shape":[32,32],"data_offsets":[78976,81024]},
        \\"language_model.model.layers.0.bad_k_q6g64.weight":{"dtype":"U32","shape":[64,48],"data_offsets":[81024,93312]},
        \\"language_model.model.layers.0.bad_k_q6g64.scales":{"dtype":"BF16","shape":[64,4],"data_offsets":[93312,93824]},
        \\"language_model.model.layers.0.bad_k_q6g64.biases":{"dtype":"BF16","shape":[64,4],"data_offsets":[93824,94336]}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    try writeSyntheticShard(tmp.dir, io, "model.safetensors", shard_hdr, 94336);
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir_path);

    const cfg = try qwen4.config.parseConfigJson(testing.allocator, cfg_json);
    var qm = (try qwen4.config.loadQuantConfigFromDir(testing.allocator, dir_path)).?;
    defer qm.deinit();
    var idx = try loader.indexCheckpointDir(testing.allocator, dir_path);
    defer idx.deinit();

    var refusal: qwen4.model_weights.Refusal = .{};
    var sink = qwen4.model_weights.WeightSink.forPlan(&refusal);
    var count: u32 = 0;
    var bytes: u64 = 0;

    // Q8-G64 with N=1, K=2048 (`shared_expert_gate`) loads cleanly.
    const ok_sg = try qwen4.model_weights.loadLinearTensorWithQuant(&sink, &idx, "language_model.model.layers.0.ok_sg_q8g64", .oq4e, &qm, cfg.affine, &count, &bytes);
    try testing.expect(ok_sg == .affine);

    const cases = [_]struct { name: []const u8, shape: []const u8 }{
        .{ .name = "language_model.model.layers.0.bad_k_q8g64", .shape = "[64,128]" },
        .{ .name = "language_model.model.layers.0.bad_n_q8g128", .shape = "[32,512]" },
        .{ .name = "language_model.model.layers.0.bad_n_q6g64", .shape = "[32,2048]" },
        .{ .name = "language_model.model.layers.0.bad_k_q6g64", .shape = "[64,256]" },
    };
    for (cases) |c| {
        refusal = .{};
        try testing.expectError(
            error.UnsupportedAffineQuantFormat,
            qwen4.model_weights.loadLinearTensorWithQuant(&sink, &idx, c.name, .oq4e, &qm, cfg.affine, &count, &bytes),
        );
        const msg = refusal.slice();
        try testing.expect(std.mem.indexOf(u8, msg, c.name) != null);
        try testing.expect(std.mem.indexOf(u8, msg, c.shape) != null);
    }
}
