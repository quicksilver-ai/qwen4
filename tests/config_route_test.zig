// SPDX-License-Identifier: Apache-2.0
//! Integration tests for Qwen4 config/route matrix + schema-2 recipe files on disk.

const std = @import("std");
const qwen4 = @import("qwen4");
const route = qwen4.route;
const config = qwen4.config;

const testing = std.testing;

const recipe_files = [_][]const u8{
    "recipes/metal/default.yaml",
    "recipes/metal/apple10.yaml",
    "recipes/metal/apple10-m5-ultra-512.yaml",
    "recipes/metal/apple10@hint8.yaml",
    "recipes/metal/apple10@oq4e.yaml",
    "recipes/metal/apple10-m5-ultra-512@hint8.yaml",
    "recipes/metal/apple10-m5-ultra-512@oq4e.yaml",
    "recipes/rdna4/default.yaml",
    "recipes/rdna4/gfx1151-strix-halo.yaml",
    "recipes/rdna4/gfx1201-r9700.yaml",
};

test "recipes: all 10 schema-2 Metal and RDNA recipes exist, declare schema: 2, omit math_order and min_*/max_*" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    for (recipe_files) |rel| {
        const bytes = try cwd.readFileAlloc(io, rel, testing.allocator, .limited(64 * 1024));
        defer testing.allocator.free(bytes);
        try testing.expect(std.mem.indexOf(u8, bytes, "schema: 2") != null);
        try testing.expect(std.mem.indexOf(u8, bytes, "target:") != null);
        try testing.expect(std.mem.indexOf(u8, bytes, "serve:") != null);
        // Rule #1049: math_order is a Device knob, never a recipe field.
        try testing.expect(std.mem.indexOf(u8, bytes, "math_order") == null);
        // Rule #826: devmatch forbids min_*/max_* range predicates.
        try testing.expect(std.mem.indexOf(u8, bytes, "min_memory_gb") == null);
        try testing.expect(std.mem.indexOf(u8, bytes, "max_memory_gb") == null);
    }
}

test "routes x packs: end-to-end auto selection and fail-closed cross-route pin refusal" {
    const hint8_cfg = try config.parseConfigJson(testing.allocator,
        \\{"model_type":"qwen4_moe","vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8"}}
    );
    const oq4e_cfg = try config.parseConfigJson(testing.allocator,
        \\{"model_type":"qwen4_moe","vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"quantization":{"bits":4,"group_size":64}}
    );

    const rdna_cfg = try config.parseConfigJson(testing.allocator,
        \\{"model_type":"qwen4_moe","vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"rdna_gguf":{"weights":"q4_0_q5k_iq4xs"}}
    );

    const opt_auto = try route.parseOptionsJson(testing.allocator, "");
    const opt_hint8 = try route.parseOptionsJson(testing.allocator, "{\"route\":\"hint8\"}");
    const opt_oq4e = try route.parseOptionsJson(testing.allocator, "{\"route\":\"oq4e\"}");
    const opt_rdna = try route.parseOptionsJson(testing.allocator, "{\"route\":\"rdna_gguf\"}");

    try testing.expectEqual(route.ActiveRoute.hint8, try route.resolveRoute(opt_auto.route, hint8_cfg.pack_format, .metal));
    try testing.expectEqual(route.ActiveRoute.hint8, try route.resolveRoute(opt_hint8.route, hint8_cfg.pack_format, .metal));
    try testing.expectError(error.RoutePackMismatch, route.resolveRoute(opt_oq4e.route, hint8_cfg.pack_format, .metal));
    try testing.expectError(error.RoutePackMismatch, route.resolveRoute(opt_rdna.route, hint8_cfg.pack_format, .metal));
    try testing.expectEqual(route.ActiveRoute.cuda, try route.resolveRoute(opt_auto.route, hint8_cfg.pack_format, .cuda));
    try testing.expectEqual(route.ActiveRoute.cuda, try route.resolveRoute(opt_hint8.route, hint8_cfg.pack_format, .cuda));
    try testing.expectEqual(route.ActiveRoute.rdna_hint, try route.resolveRoute(opt_auto.route, hint8_cfg.pack_format, .rdna));
    try testing.expectEqual(route.ActiveRoute.rdna_hint, try route.resolveRoute(opt_hint8.route, hint8_cfg.pack_format, .rdna));

    try testing.expectEqual(route.ActiveRoute.oq4e, try route.resolveRoute(opt_auto.route, oq4e_cfg.pack_format, .metal));
    try testing.expectEqual(route.ActiveRoute.oq4e, try route.resolveRoute(opt_oq4e.route, oq4e_cfg.pack_format, .metal));
    try testing.expectError(error.RoutePackMismatch, route.resolveRoute(opt_hint8.route, oq4e_cfg.pack_format, .metal));
    try testing.expectError(error.RoutePackMismatch, route.resolveRoute(opt_rdna.route, oq4e_cfg.pack_format, .metal));
    try testing.expectError(error.UnsupportedBackend, route.resolveRoute(opt_auto.route, oq4e_cfg.pack_format, .cuda));

    try testing.expectEqual(route.ActiveRoute.rdna_gguf, try route.resolveRoute(opt_auto.route, rdna_cfg.pack_format, .rdna));
    try testing.expectEqual(route.ActiveRoute.rdna_gguf, try route.resolveRoute(opt_rdna.route, rdna_cfg.pack_format, .rdna));
    try testing.expectError(error.RoutePackMismatch, route.resolveRoute(opt_hint8.route, rdna_cfg.pack_format, .rdna));
    try testing.expectError(error.RoutePackMismatch, route.resolveRoute(opt_oq4e.route, rdna_cfg.pack_format, .rdna));
    try testing.expectError(error.UnsupportedBackend, route.resolveRoute(opt_auto.route, rdna_cfg.pack_format, .metal));

    // Per-route settings owned by ActiveRoute match trunk GDN state precision.
    try testing.expectEqual(config.gdnStateF32ForTrunk(.hint8), route.ActiveRoute.hint8.settings().gdn_state_f32);
    try testing.expectEqual(config.gdnStateF32ForTrunk(.oq4e), route.ActiveRoute.oq4e.settings().gdn_state_f32);
    try testing.expectEqual(config.gdnStateF32ForTrunk(.rdna_gguf), route.ActiveRoute.rdna_gguf.settings().gdn_state_f32);
    try testing.expectEqual(config.gdnStateF32ForTrunk(.cuda), route.ActiveRoute.cuda.settings().gdn_state_f32);
}

test "config: parses realistic Qwen4-35B-A3B-oQ4e-mtp quantization block with per-tensor overrides & prefix resolution" {
    const oq4e_real_json =
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "text_config": {
        \\    "vocab_size": 248320,
        \\    "hidden_size": 2048,
        \\    "num_hidden_layers": 40,
        \\    "num_attention_heads": 16,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "num_experts": 256,
        \\    "num_experts_per_tok": 8,
        \\    "moe_intermediate_size": 512,
        \\    "shared_expert_intermediate_size": 512
        \\  },
        \\  "quantization": {
        \\    "group_size": 64,
        \\    "bits": 4,
        \\    "mode": "affine",
        \\    "language_model.lm_head": {"bits": 6, "group_size": 64, "mode": "affine"},
        \\    "language_model.model.embed_tokens": {"bits": 8, "group_size": 64, "mode": "affine"},
        \\    "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down": {"bits": 8, "group_size": 64, "mode": "affine"},
        \\    "language_model.model.layers.0.linear_attn.in_proj_qkv": {"bits": 8, "group_size": 64, "mode": "affine"},
        \\    "language_model.model.layers.3.self_attn.q_proj": {"bits": 8, "group_size": 64, "mode": "affine"},
        \\    "language_model.model.layers.0.mlp.shared_expert.down_proj": {"bits": 8, "group_size": 128, "mode": "affine"},
        \\    "language_model.model.layers.0.mlp.shared_expert.gate_proj": {"bits": 8, "group_size": 128, "mode": "affine"},
        \\    "language_model.model.layers.0.mlp.shared_expert.up_proj": {"bits": 8, "group_size": 128, "mode": "affine"},
        \\    "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0": {"bits": 4, "group_size": 32, "mode": "affine"},
        \\    "mtp.hyper_connection_mixer.input_mix_weight_up": {"bits": 8, "group_size": 64, "mode": "affine"},
        \\    "model.visual.patch_embed": false
        \\  }
        \\}
    ;

    // Config remains copy-safe value type with pack defaults.
    const cfg = try config.parseConfigJson(testing.allocator, oq4e_real_json);
    const cfg_copy = cfg;
    try testing.expectEqual(route.PackFormat.oq4e, cfg_copy.pack_format);
    try testing.expect(cfg_copy.affine.enabled);
    try testing.expectEqual(@as(u32, 4), cfg_copy.affine.bits);
    try testing.expectEqual(@as(u32, 64), cfg_copy.affine.group_size);

    var qm = try config.parseQuantConfig(testing.allocator, oq4e_real_json);
    defer qm.deinit();
    try testing.expect(qm.enabled);
    try testing.expectEqual(@as(usize, 10), qm.overrideCount());

    // Default Q4-G64 for routed switch_mlp experts (not listed in overrides).
    const moe_spec = qm.resolveTensorQuant("language_model.model.layers.0.mlp.switch_mlp.gate_proj");
    try testing.expectEqual(@as(u32, 4), moe_spec.bits);
    try testing.expectEqual(@as(u32, 64), moe_spec.group_size);
    try testing.expect(moe_spec.isQ4G64());

    // PLE shard Q4-G32.
    const ple_spec = qm.resolveTensorQuant("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0");
    try testing.expectEqual(@as(u32, 4), ple_spec.bits);
    try testing.expectEqual(@as(u32, 32), ple_spec.group_size);
    try testing.expect(!ple_spec.isQ4G64());

    // lm_head Q6-G64 (exact + prefix-stripped fallback).
    const lm_exact = qm.resolveTensorQuant("language_model.lm_head");
    try testing.expectEqual(@as(u32, 6), lm_exact.bits);
    try testing.expectEqual(@as(u32, 64), lm_exact.group_size);
    const lm_short = qm.resolveTensorQuant("lm_head");
    try testing.expectEqual(lm_exact, lm_short);

    // embed_tokens, HC, GDN, Full-Attn, MTP Q8-G64 (exact + prefix variants).
    const emb_exact = qm.resolveTensorQuant("language_model.model.embed_tokens");
    try testing.expectEqual(@as(u32, 8), emb_exact.bits);
    try testing.expectEqual(@as(u32, 64), emb_exact.group_size);
    try testing.expectEqual(emb_exact, qm.resolveTensorQuant("model.embed_tokens"));
    try testing.expectEqual(emb_exact, qm.resolveTensorQuant("model.language_model.embed_tokens"));
    try testing.expectEqual(emb_exact, qm.resolveTensorQuant("language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down"));
    try testing.expectEqual(emb_exact, qm.resolveTensorQuant("language_model.model.layers.0.linear_attn.in_proj_qkv"));
    try testing.expectEqual(emb_exact, qm.resolveTensorQuant("language_model.model.layers.3.self_attn.q_proj"));
    try testing.expectEqual(emb_exact, qm.resolveTensorQuant("mtp.hyper_connection_mixer.input_mix_weight_up"));
    try testing.expectEqual(emb_exact, qm.resolveTensorQuant("language_model.mtp.hyper_connection_mixer.input_mix_weight_up"));

    // shared_expert Q8-G128.
    const sh_dn = qm.resolveTensorQuant("language_model.model.layers.0.mlp.shared_expert.down_proj");
    try testing.expectEqual(@as(u32, 8), sh_dn.bits);
    try testing.expectEqual(@as(u32, 128), sh_dn.group_size);
    try testing.expectEqual(sh_dn, qm.resolveTensorQuant("model.layers.0.mlp.shared_expert.gate_proj"));
    try testing.expectEqual(sh_dn, qm.resolveTensorQuant("model.language_model.layers.0.mlp.shared_expert.up_proj"));

    // Also supports top-level `quantization_config` and rejects unsupported mode fail-closed.
    const qcfg_json =
        \\{"model_type":"qwen4_moe","vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"quantization_config":{"bits":4,"group_size":64,"mode":"affine",
        \\"lm_head":{"bits":6,"group_size":64}}}
    ;
    var qm2 = try config.parseQuantConfig(testing.allocator, qcfg_json);
    defer qm2.deinit();
    try testing.expectEqual(@as(u32, 6), qm2.resolveTensorQuant("language_model.lm_head").bits);
    try testing.expectEqual(@as(u32, 64), qm2.resolveTensorQuant("language_model.lm_head").group_size);

    const bad_mode_json =
        \\{"model_type":"qwen4_moe","quantization":{"bits":4,"group_size":64,"mode":"mxfp4"}}
    ;
    var refusal: config.ParseRefusal = .{};
    try testing.expectError(error.ConfigRefused, config.parseQuantConfigWithRefusal(testing.allocator, bad_mode_json, &refusal));
    try testing.expectEqualStrings("config.json: quantization.mode is \"mxfp4\", it must be \"affine\"", refusal.slice());
}

test "routes/weights: validateAffineQuant & inferLogicalK pass all 5 real oQ4e shapes and fail closed on negatives" {
    const weights = qwen4.routes.weights;

    // 1. Q6-G64 (lm_head): U32[248320, 384] / BF16[248320, 32], K = 2048
    const spec_q6_g64: weights.AffineQuantSpec = .{ .bits = 6, .group_size = 64, .mode = .affine };
    try testing.expectEqual(@as(u64, 2048), try weights.inferLogicalK(384, 32, spec_q6_g64));
    try weights.validateAffineQuant(248320, 2048, .{ 248320, 384 }, .u32, .{ 248320, 32 }, .bf16, .{ 248320, 32 }, .bf16, spec_q6_g64);

    // 2. Q8-G64 (embed_tokens / HC / GDN / Attn): U32[248320, 512] / BF16[248320, 32], K = 2048
    const spec_q8_g64: weights.AffineQuantSpec = .{ .bits = 8, .group_size = 64, .mode = .affine };
    try testing.expectEqual(@as(u64, 2048), try weights.inferLogicalK(512, 32, spec_q8_g64));
    try weights.validateAffineQuant(248320, 2048, .{ 248320, 512 }, .u32, .{ 248320, 32 }, .bf16, .{ 248320, 32 }, .bf16, spec_q8_g64);

    // 3. Q8-G128 (shared_expert.down_proj): U32[2048, 128] / BF16[2048, 4], K = 512
    const spec_q8_g128: weights.AffineQuantSpec = .{ .bits = 8, .group_size = 128, .mode = .affine };
    try testing.expectEqual(@as(u64, 512), try weights.inferLogicalK(128, 4, spec_q8_g128));
    try weights.validateAffineQuant(2048, 512, .{ 2048, 128 }, .u32, .{ 2048, 4 }, .bf16, .{ 2048, 4 }, .bf16, spec_q8_g128);

    // 4. Q4-G64 3D MoE (switch_mlp.gate_proj): U32[256, 512, 256] / BF16[256, 512, 32], K = 2048
    const spec_q4_g64: weights.AffineQuantSpec = .{ .bits = 4, .group_size = 64, .mode = .affine };
    try testing.expectEqual(@as(u64, 2048), try weights.inferLogicalK(256, 32, spec_q4_g64));
    try weights.validateAffineQuantMoe(256, 512, 2048, .{ 256, 512, 256 }, .u32, .{ 256, 512, 32 }, .bf16, .{ 256, 512, 32 }, .bf16, spec_q4_g64);

    // 5. Q4-G32 (PLE ngram shards): U32[1250028, 16] / BF16[1250028, 4], K = 128
    const spec_q4_g32: weights.AffineQuantSpec = .{ .bits = 4, .group_size = 32, .mode = .affine };
    try testing.expectEqual(@as(u64, 128), try weights.inferLogicalK(16, 4, spec_q4_g32));
    try weights.validateAffineQuant(1250028, 128, .{ 1250028, 16 }, .u32, .{ 1250028, 4 }, .bf16, .{ 1250028, 4 }, .bf16, spec_q4_g32);

    // Also supports F32 scales/biases and 2/3/5-bit affine specs.
    const spec_q3_g64: weights.AffineQuantSpec = .{ .bits = 3, .group_size = 64, .mode = .affine };
    try testing.expectEqual(@as(u64, 64), try weights.inferLogicalK(6, 1, spec_q3_g64));
    try weights.validateAffineQuant(128, 64, .{ 128, 6 }, .u32, .{ 128, 1 }, .f32, .{ 128, 1 }, .f32, spec_q3_g64);

    // Negative 1: wrong w_last for Q6-G64
    try testing.expectError(
        error.WeightShapeMismatch,
        weights.validateAffineQuant(248320, 2048, .{ 248320, 256 }, .u32, .{ 248320, 32 }, .bf16, .{ 248320, 32 }, .bf16, spec_q6_g64),
    );
    try testing.expectError(error.ScaleShapeMismatch, weights.inferLogicalK(256, 32, spec_q6_g64));
    // Non-divisible (w_last * 32) % 6 != 0
    try testing.expectError(error.ScaleShapeMismatch, weights.inferLogicalK(385, 32, spec_q6_g64));

    // Negative 2: wrong s_last for Q8-G128
    try testing.expectError(
        error.ScaleShapeMismatch,
        weights.validateAffineQuant(2048, 512, .{ 2048, 128 }, .u32, .{ 2048, 8 }, .bf16, .{ 2048, 8 }, .bf16, spec_q8_g128),
    );
    try testing.expectError(error.ScaleShapeMismatch, weights.inferLogicalK(128, 8, spec_q8_g128));

    // Negative 3: mismatched b_shape
    try testing.expectError(
        error.BiasShapeMismatch,
        weights.validateAffineQuant(2048, 512, .{ 2048, 128 }, .u32, .{ 2048, 4 }, .bf16, .{ 2048, 8 }, .bf16, spec_q8_g128),
    );

    // Negative 4: non-divisible K for group_size
    try testing.expectError(
        error.InvalidGroupSize,
        weights.validateAffineQuant(2048, 96, .{ 2048, 24 }, .u32, .{ 2048, 1 }, .bf16, .{ 2048, 1 }, .bf16, spec_q8_g128),
    );

    // Negative 5: config.json spec disagrees with SafeTensors shapes (Q6-G64 tensor checked as Q4-G64)
    try testing.expectError(error.ScaleShapeMismatch, weights.inferLogicalK(384, 32, spec_q4_g64));
    try testing.expectError(
        error.InvalidQuantBits,
        weights.inferLogicalK(384, 32, .{ .bits = 7, .group_size = 64, .mode = .affine }),
    );
    try testing.expectError(
        error.InvalidGroupSize,
        weights.inferLogicalK(384, 32, .{ .bits = 4, .group_size = 16, .mode = .affine }),
    );
}
