// SPDX-License-Identifier: Apache-2.0
//! Route manifest, KGDAG graph binding, and fail-closed validation tests for BOTH
//! `routes/hint8` (INT8 NAX + HINT4L) and `routes/oq4e` (BF16 affine non-INT8).

const std = @import("std");
const qwen4 = @import("qwen4");

const testing = std.testing;

fn makeHint8Config() qwen4.config.Config {
    return qwen4.served_model.withServedSizes(.{
        .model_type = "qwen4_moe",
        .pack_format = .hint8,
        .vocab_size = 248320,
        .num_hidden_layers = 40,
        .full_attention_interval = 4,
        .has_ple = true,
        .hint8 = .{ .enabled = true, .is_hint4l_experts = true, .block_size = 256, .hadamard = 256 },
    });
}

fn makeOq4eConfig() qwen4.config.Config {
    return qwen4.served_model.withServedSizes(.{
        .model_type = "qwen4_moe",
        .pack_format = .oq4e,
        .vocab_size = 248320,
        .num_hidden_layers = 40,
        .full_attention_interval = 4,
        .has_ple = true,
        .num_nextn_predict_layers = 1,
        .affine = .{ .enabled = true, .bits = 4, .group_size = 64 },
    });
}

test "routes/hint8: validates HINT8/HINT4L pack, binds 100% KGDAG graphs, and refuses oQ4e/bad block sizes" {
    const cfg = makeHint8Config();
    const sum = try qwen4.routes.hint8.validateAndSummarize(cfg);
    try testing.expectEqual(qwen4.route.ActiveRoute.hint8, sum.active_route);
    try testing.expectEqual(@as(u32, 40), sum.num_layers);
    try testing.expectEqual(@as(u32, 10), sum.full_attn_layers);
    try testing.expectEqual(@as(u32, 30), sum.gdn_layers);
    try testing.expect(sum.uses_int8_activations);
    try testing.expect(sum.uses_fwht256);
    try testing.expect(!sum.uses_sigtab_bf16_gates);

    // Layer 1 (0-based, from 1-based ple_layer_ids=[2]) carries PLE + GDN + MoE; Layer 3 is Full Attention + MoE.
    const l1_dec = qwen4.routes.hint8.layerPlan(cfg, 1, false);
    try testing.expect(l1_dec.has_ple);
    try testing.expectEqual(qwen4.routes.types.LayerKind.gdn_moe, l1_dec.kind);
    try testing.expectEqualStrings("qwen4_gdn_chunk_inplace", l1_dec.attn_or_gdn_graph);
    try testing.expectEqualStrings("nax_int8_moe_hint4l_g16_decode_bf16", l1_dec.mlp_or_moe_graph);

    const l2_dec = qwen4.routes.hint8.layerPlan(cfg, 2, false);
    try testing.expect(!l2_dec.has_ple);

    const l3_pre = qwen4.routes.hint8.layerPlan(cfg, 3, true);
    try testing.expect(!l3_pre.has_ple);
    try testing.expectEqual(qwen4.routes.types.LayerKind.full_attn_moe, l3_pre.kind);
    try testing.expectEqualStrings("nax_prefill_int8_dk256_wn2", l3_pre.attn_or_gdn_graph);
    try testing.expectEqualStrings("qwen4_int8_attn_gate_rot_quant", l3_pre.epilogue_graph);

    // Explicit ple_layer_idx override (0-based) is honored by both routes.
    var custom_ple = cfg;
    custom_ple.ple_layer_idx = 5;
    try testing.expect(!qwen4.routes.hint8.layerPlan(custom_ple, 1, false).has_ple);
    try testing.expect(qwen4.routes.hint8.layerPlan(custom_ple, 5, false).has_ple);

    // Fail-closed refusals
    try testing.expectError(error.RoutePackMismatch, qwen4.routes.hint8.validateAndSummarize(makeOq4eConfig()));
    var bad_bs = cfg;
    bad_bs.hint8.block_size = 128;
    try testing.expectError(error.ModelValueNotServed,qwen4.routes.hint8.validateAndSummarize(bad_bs));
    var bad_h = cfg;
    bad_h.hint8.hadamard = 128;
    try testing.expectError(error.ModelValueNotServed,qwen4.routes.hint8.validateAndSummarize(bad_h));
}

test "routes/oq4e: validates oQ4e BF16 affine pack, binds BF16/sigtab/row-inv KGDAG graphs, and refuses HINT8" {
    const cfg = makeOq4eConfig();
    const sum = try qwen4.routes.oq4e.validateAndSummarize(cfg);
    try testing.expectEqual(qwen4.route.ActiveRoute.oq4e, sum.active_route);
    try testing.expectEqual(@as(u32, 40), sum.num_layers);
    try testing.expect(!sum.uses_int8_activations);
    try testing.expect(!sum.uses_fwht256);
    try testing.expect(sum.uses_sigtab_bf16_gates);
    try testing.expect(sum.uses_q4_row_invariant);

    // Decode uses strict 0-ULP row-invariant Q4-G64 GEMV; prefill uses BM=64 NAX BF16 Q4-G64.
    const l1_dec = qwen4.routes.oq4e.layerPlan(cfg, 1, false);
    try testing.expect(l1_dec.has_ple);
    try testing.expectEqualStrings("nax_bf16_q4_g64_row_inv_bf16", l1_dec.qkv_graph);
    try testing.expectEqualStrings("nax_bf16_sigtab_swiglu_bf16", l1_dec.epilogue_graph);

    const l2_dec = qwen4.routes.oq4e.layerPlan(cfg, 2, false);
    try testing.expect(!l2_dec.has_ple);

    const l3_pre = qwen4.routes.oq4e.layerPlan(cfg, 3, true);
    try testing.expectEqualStrings("nax_bf16_gemm_q4_g64_bf16", l3_pre.qkv_graph);
    try testing.expectEqualStrings("nax_prefill_bf16_dk256_wn2", l3_pre.attn_or_gdn_graph);
    try testing.expectEqualStrings("nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16", l3_pre.epilogue_graph);

    // Real oQ4e packs mix Q4-G64, Q4-G32, Q6-G64, Q8-G64, and Q8-G128 overrides.
    for ([_]struct { b: u32, gs: u32 }{
        .{ .b = 4, .gs = 32 },
        .{ .b = 6, .gs = 64 },
        .{ .b = 8, .gs = 64 },
        .{ .b = 8, .gs = 128 },
    }) |ok_spec| {
        var ok_cfg = cfg;
        ok_cfg.affine.bits = ok_spec.b;
        ok_cfg.affine.group_size = ok_spec.gs;
        const ok_sum = try qwen4.routes.oq4e.validateAndSummarize(ok_cfg);
        try testing.expectEqual(qwen4.route.ActiveRoute.oq4e, ok_sum.active_route);
    }

    // Fail-closed refusals
    try testing.expectError(error.RoutePackMismatch, qwen4.routes.oq4e.validateAndSummarize(makeHint8Config()));
    var bad_bits = cfg;
    bad_bits.affine.bits = 3;
    try testing.expectError(error.ModelValueNotServed,qwen4.routes.oq4e.validateAndSummarize(bad_bits));
    var bad_gs = cfg;
    bad_gs.affine.group_size = 16;
    try testing.expectError(error.ModelValueNotServed,qwen4.routes.oq4e.validateAndSummarize(bad_gs));
}

test "routes/rdna: validates RDNA GGUF pack, binds Qwen4 RDNA HSACO kernels, and refuses Metal packs" {
    var cfg = makeOq4eConfig();
    cfg.pack_format = .rdna_gguf;
    cfg.affine.enabled = false;

    const sum = try qwen4.routes.rdna.validateAndSummarize(cfg);
    try testing.expectEqual(qwen4.route.ActiveRoute.rdna_gguf, sum.active_route);
    try testing.expectEqual(@as(u32, 40), sum.num_layers);
    try testing.expectEqual(@as(u32, 10), sum.full_attn_layers);
    try testing.expectEqual(@as(u32, 30), sum.gdn_layers);
    try testing.expect(sum.uses_int8_activations);
    try testing.expect(!sum.uses_fwht256);

    const l1_pre = qwen4.routes.rdna.layerPlan(cfg, 1, true);
    try testing.expect(l1_pre.has_ple);
    try testing.expectEqualStrings("pf_gemm_gdn_in_c512", l1_pre.qkv_graph);
    try testing.expectEqualStrings("pf_gdn_scan", l1_pre.attn_or_gdn_graph);
    try testing.expectEqualStrings("pf_gemm_moe_gu_iq4xs_c512", l1_pre.mlp_or_moe_graph);

    const l3_pre = qwen4.routes.rdna.layerPlan(cfg, 3, true);
    try testing.expectEqualStrings("pf_gemm_qsa_in_c512", l3_pre.qkv_graph);
    try testing.expectEqualStrings("k_qsa_attn_pf", l3_pre.attn_or_gdn_graph);
    try testing.expectEqualStrings("k_qsa_combine", l3_pre.epilogue_graph);

    const l9_pre = qwen4.routes.rdna.layerPlan(cfg, 9, true);
    try testing.expectEqualStrings("pf_gemm_moe_gu_q4k_c512", l9_pre.mlp_or_moe_graph);

    // R2: format-driven binding follows actual GGUF tensor types and fails closed on unsupported types.
    const q5k_moe = try qwen4.routes.rdna.layerPlanForFormats(cfg, 0, false, .{
        .in_proj = .q4_0,
        .out_proj = .q4_0,
        .moe_gu = .q5_k,
        .moe_dn = .q6_k,
    });
    try testing.expectEqualStrings("k_moe_gu_q5k_b8_sr_q8", q5k_moe.mlp_or_moe_graph);
    try testing.expectError(error.UnsupportedTensorFormat, qwen4.routes.rdna.layerPlanForFormats(cfg, 0, true, .{
        .in_proj = .q5_k,
        .out_proj = .q4_0,
        .moe_gu = .q4_k,
        .moe_dn = .q5_k,
    }));
    // B1: shared-expert gate/up and down formats are checked fail-closed on BOTH MoE and dense layers.
    try testing.expectError(error.UnsupportedTensorFormat, qwen4.routes.rdna.layerPlanForFormats(cfg, 0, true, .{
        .shexp_dn = .q6_k,
    }));
    try testing.expectError(error.UnsupportedTensorFormat, qwen4.routes.rdna.layerPlanForFormats(cfg, 0, true, .{
        .shexp_gu = .q6_k,
    }));
    const q8_trunk = try qwen4.routes.rdna.layerPlanForFormats(cfg, 0, true, .{
        .in_proj = .q8_0,
        .out_proj = .q8_0,
        .shexp_gu = .q8_0,
        .shexp_dn = .q8_0,
    });
    try testing.expectEqualStrings("pf_gemm_gdn_in_q8_c512", q8_trunk.qkv_graph);
    try testing.expectEqualStrings("pf_gemm_out_q8_c512", q8_trunk.o_proj_graph);
    var cfg_dense = cfg;
    cfg_dense.num_experts = 0;
    try testing.expectError(error.UnsupportedTensorFormat, qwen4.routes.rdna.layerPlanForFormats(cfg_dense, 0, true, .{
        .shexp_dn = .q6_k,
    }));
    try testing.expect(qwen4.routes.rdna.resolveRoleKernel(.lm_head, .q6_k) == null);
    try testing.expect(qwen4.routes.rdna.resolveRoleKernel(.gdn_ba, .bf16) == null);
    try testing.expectEqualStrings("k_gemv_q8_b8_fast", qwen4.routes.rdna.resolveRoleKernel(.gdn_ba, .q8_0).?.decode);

    try testing.expectError(error.RoutePackMismatch, qwen4.routes.rdna.validateAndSummarize(makeHint8Config()));
    try testing.expectError(error.RoutePackMismatch, qwen4.routes.rdna.validateAndSummarize(makeOq4eConfig()));

    // #69 P0-6: validateAndSummarize refuses non-MoE and unsupported fixed-kernel geometry fail-closed.
    try testing.expectError(error.InvalidLayerGeometry, qwen4.routes.rdna.validateAndSummarize(cfg_dense));
    var bad_hidden = cfg;
    bad_hidden.hidden_size = 4096;
    try testing.expectError(error.InvalidLayerGeometry, qwen4.routes.rdna.validateAndSummarize(bad_hidden));
    var bad_hd = cfg;
    bad_hd.head_dim = 128;
    try testing.expectError(error.InvalidLayerGeometry, qwen4.routes.rdna.validateAndSummarize(bad_hd));
    var bad_exp = cfg;
    bad_exp.num_experts = 64;
    try testing.expectError(error.InvalidLayerGeometry, qwen4.routes.rdna.validateAndSummarize(bad_exp));
    // #69 B3: ple_conv_kernel != 4 must fail closed when has_ple is true.
    var bad_ple_k = cfg;
    bad_ple_k.has_ple = true;
    bad_ple_k.ple_conv_kernel = 6;
    try testing.expectError(error.InvalidLayerGeometry, qwen4.routes.rdna.validateAndSummarize(bad_ple_k));
}

test "routes/cuda: validates SM120 .basalt NVFP4 route, kernel-group catalog, and fail-closed refusals" {
    const cfg = qwen4.config.Config{
        .model_type = "qwen4_moe",
        .pack_format = .cuda,
        .vocab_size = 248320,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .has_ple = true,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
    };
    const sum = try qwen4.routes.validateAndSummarizeRoute(.cuda, cfg);
    try testing.expectEqual(qwen4.route.ActiveRoute.cuda, sum.active_route);
    try testing.expectEqual(@as(u32, 40), sum.num_layers);
    try testing.expectEqual(@as(u32, 10), sum.full_attn_layers);
    try testing.expectEqual(@as(u32, 30), sum.gdn_layers);
    try testing.expectEqual(@as(usize, 6), sum.turbonax_groups.len);
    try testing.expectEqual(@as(usize, 16), sum.qwen4_model_graphs.len);

    const dec_gdn = qwen4.routes.layerPlanForRoute(.cuda, cfg, 1, false);
    try testing.expect(dec_gdn.has_ple);
    try testing.expectEqualStrings("cuda_gdn_mid_chain_decode", dec_gdn.attn_or_gdn_graph);
    try testing.expectEqualStrings("cuda_moe_nvfp4_shared_overlap_decode", dec_gdn.mlp_or_moe_graph);

    const pre_qsa = qwen4.routes.layerPlanForRoute(.cuda, cfg, 3, true);
    try testing.expectEqualStrings("cuda_qsa_chunked_prefill", pre_qsa.attn_or_gdn_graph);
    try testing.expectEqualStrings("cuda_moe_nvfp4_zero_drain_prefill", pre_qsa.mlp_or_moe_graph);

    // CUDA route accepts .cuda (.basalt NVFP4) and the 6 served HINT2-8 P4 packs
    // (including `is_hint4l_experts = true` as set by `config.parseConfigJson` for all packed HINT v2 formats),
    // and refuses legacy HINT4L, legacy b8 HINT8, non-P4 PLE, and .oq4e fail-closed (#517 B2).
    for (std.enums.values(qwen4.routes.cuda.CanonicalHintV2Pack)) |pack| {
        const spec = pack.spec();
        var p4_cfg = makeHint8Config();
        p4_cfg.hint8.is_hint4l_experts = true;
        p4_cfg.hint8.trunk_format = spec.trunk_format;
        p4_cfg.hint8.expert_format = spec.expert_gate_up_format;
        p4_cfg.ple_ngram_quant = .hint4v2_s16d16;
        const hint_sum = try qwen4.routes.cuda.validateAndSummarize(p4_cfg);
        try testing.expectEqual(qwen4.route.ActiveRoute.cuda, hint_sum.active_route);
        try testing.expectEqual(qwen4.route.PackFormat.hint8, hint_sum.pack_format);
        try testing.expect(hint_sum.uses_fwht256);
    }
    // Legacy HINT4L (`unspecified` or explicit `.hint4l_g16`) is refused on CUDA.
    try testing.expectError(error.RoutePackMismatch, qwen4.routes.cuda.validateAndSummarize(makeHint8Config()));
    var explicit_hint4l = makeHint8Config();
    explicit_hint4l.hint8.expert_format = .hint4l_g16;
    explicit_hint4l.ple_ngram_quant = .hint4v2_s16d16;
    try testing.expectError(error.RoutePackMismatch, qwen4.routes.cuda.validateAndSummarize(explicit_hint4l));
    // Legacy b8 HINT8 (non-v2 experts) is refused on CUDA.
    var legacy_hint8 = makeHint8Config();
    legacy_hint8.hint8.is_hint4l_experts = false;
    legacy_hint8.hint8.trunk_format = .hint8;
    legacy_hint8.hint8.expert_format = .hint8;
    legacy_hint8.ple_ngram_quant = .hint4v2_s16d16;
    try testing.expectError(error.RoutePackMismatch, qwen4.routes.cuda.validateAndSummarize(legacy_hint8));
    // Non-P4 PLE layout is refused on CUDA.
    var bad_ple_p4 = makeHint8Config();
    bad_ple_p4.hint8.is_hint4l_experts = false;
    bad_ple_p4.hint8.trunk_format = .hint8;
    bad_ple_p4.hint8.expert_format = .hint4v2_s16d16;
    bad_ple_p4.ple_ngram_quant = .hint4l_g16;
    try testing.expectError(error.RoutePackMismatch, qwen4.routes.cuda.validateAndSummarize(bad_ple_p4));
    try testing.expectError(error.RoutePackMismatch, qwen4.routes.cuda.validateAndSummarize(makeOq4eConfig()));
}
