// SPDX-License-Identifier: Apache-2.0
//! Tests for single-CommandBuffer execution planning, F32-safe scratch-arena sizing,
//! and fail-closed `CallTelemetry` hot-path verification across `hint8` and `oq4e`.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const fp = qwen4.routes.forward_plan;

const HINT8_CFG =
    \\{
    \\  "model_type": "qwen4_moe",
    \\  "hidden_size": 2048,
    \\  "num_hidden_layers": 40,
    \\  "num_attention_heads": 16,
    \\  "num_key_value_heads": 2,
    \\  "head_dim": 256,
    \\  "vocab_size": 248320,
    \\  "max_position_embeddings": 262144,
    \\  "full_attention_interval": 4,
    \\  "num_experts": 256,
    \\  "num_experts_per_tok": 8,
    \\  "moe_intermediate_size": 512,
    \\  "shared_expert_intermediate_size": 512,
    \\  "ple": { "ngram_size": 4, "heads_per_ngram": 8, "ngram_vocab_size_base": 65536, "divisible_by": 256, "seed": 42 },
    \\  "hint8_quant": { "block_size": 256, "hadamard": 256, "format": "hint8-rf" },
    \\  "hint4l_quant": { "format": "hint4l-g16-b256f", "emit_as_hint8": false }
    \\}
;

const OQ4E_CFG =
    \\{
    \\  "model_type": "qwen4_moe",
    \\  "hidden_size": 2048,
    \\  "num_hidden_layers": 40,
    \\  "num_attention_heads": 16,
    \\  "num_key_value_heads": 2,
    \\  "head_dim": 256,
    \\  "vocab_size": 248320,
    \\  "max_position_embeddings": 262144,
    \\  "full_attention_interval": 4,
    \\  "num_experts": 256,
    \\  "num_experts_per_tok": 8,
    \\  "moe_intermediate_size": 512,
    \\  "shared_expert_intermediate_size": 512,
    \\  "quantization": { "bits": 4, "group_size": 64 }
    \\}
;

test "forward_plan: single-CommandBuffer zero-drain invariant and exact telemetry floors (hint8 & oq4e)" {
    const h8_cfg = try qwen4.config.parseConfigJson(testing.allocator, HINT8_CFG);
    const oq_cfg = try qwen4.config.parseConfigJson(testing.allocator, OQ4E_CFG);

    // HINT8 decode vs prefill
    const h8_dec = try fp.planStep(h8_cfg, .hint8, .decode_batch, 1, true);
    const h8_ver = try fp.planStep(h8_cfg, .hint8, .tree_verify, 16, true);
    const h8_pre = try fp.planStep(h8_cfg, .hint8, .prefill, 18432, true);

    try testing.expectEqual(@as(u32, 1), h8_dec.command_buffers);
    try testing.expectEqual(@as(u32, 0), h8_dec.host_sync_drains);
    try testing.expect(h8_pre.scratch_bytes > h8_ver.scratch_bytes);
    try testing.expect(h8_ver.scratch_bytes > h8_dec.scratch_bytes);

    // Exact 40-layer Qwen4-35B-A3B counts (10 full-attn QSA, 30 GDN, 40 MoE, 1 PLE, 1 LM head)
    try testing.expectEqual(@as(u64, 10), h8_dec.expected_calls.qsa_attn);
    try testing.expectEqual(@as(u64, 10), h8_dec.expected_calls.kv_append);
    try testing.expectEqual(@as(u64, 30), h8_dec.expected_calls.gdn_step);
    try testing.expectEqual(@as(u64, 40), h8_dec.expected_calls.moe_router);
    try testing.expectEqual(@as(u64, 1), h8_dec.expected_calls.lm_head);

    // Fail-closed telemetry check catches missing hot-path calls
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    try testing.expectError(error.InsufficientHotPathCalls, h8_dec.expected_calls.verify(&tel));

    tel.recordN(.ple_gather, h8_dec.expected_calls.ple_gather);
    tel.recordN(.hc_mix, h8_dec.expected_calls.hc_mix);
    tel.recordN(.gdn_step, h8_dec.expected_calls.gdn_step);
    tel.recordN(.qsa_attn, h8_dec.expected_calls.qsa_attn);
    tel.recordN(.kv_append, h8_dec.expected_calls.kv_append);
    tel.recordN(.moe_router, h8_dec.expected_calls.moe_router);
    tel.recordN(.moe_stage1, h8_dec.expected_calls.moe_stage1);
    tel.recordN(.moe_stage2, h8_dec.expected_calls.moe_stage2);
    tel.recordN(.lm_head, h8_dec.expected_calls.lm_head);
    try h8_dec.expected_calls.verify(&tel);

    // oq4e route activates sigtab_gate + small-M quantized projection floor (q4_row_inv + affine_small_m) on decode/verify (M<=16)
    const oq_ver = try fp.planStep(oq_cfg, .oq4e, .tree_verify, 16, true);
    try testing.expectEqual(@as(u64, 40), oq_ver.expected_calls.sigtab_gate);
    try testing.expectEqual(@as(u64, 40), oq_ver.expected_calls.q4_row_inv);
    var oq_tel: qwen4.call_telemetry.CallTelemetry = .{};
    oq_tel.recordN(.ple_gather, oq_ver.expected_calls.ple_gather);
    oq_tel.recordN(.hc_mix, oq_ver.expected_calls.hc_mix);
    oq_tel.recordN(.gdn_step, oq_ver.expected_calls.gdn_step);
    oq_tel.recordN(.qsa_attn, oq_ver.expected_calls.qsa_attn);
    oq_tel.recordN(.kv_append, oq_ver.expected_calls.kv_append);
    oq_tel.recordN(.moe_router, oq_ver.expected_calls.moe_router);
    oq_tel.recordN(.moe_stage1, oq_ver.expected_calls.moe_stage1);
    oq_tel.recordN(.moe_stage2, oq_ver.expected_calls.moe_stage2);
    oq_tel.recordN(.lm_head, oq_ver.expected_calls.lm_head);
    oq_tel.recordN(.sigtab_gate, oq_ver.expected_calls.sigtab_gate);
    try testing.expectError(error.InsufficientHotPathCalls, oq_ver.expected_calls.verify(&oq_tel));
    oq_tel.recordN(.affine_small_m, 40);
    try oq_ver.expected_calls.verify(&oq_tel);
    try testing.expectEqual(@as(u64, 0), oq_tel.get(.q4_row_inv));
    try testing.expectEqual(@as(u64, 40), oq_tel.get(.affine_small_m));
    const oq_pre = try fp.planStep(oq_cfg, .oq4e, .prefill, 1024, false);
    try testing.expectEqual(@as(u64, 0), oq_pre.expected_calls.q4_row_inv);
    try testing.expectEqual(@as(u64, 0), oq_pre.expected_calls.lm_head);
}
