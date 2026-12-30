// SPDX-License-Identifier: Apache-2.0
//! `routes/hint8` — Fast 8-bit Hadamard-rotated INT8 NAX + HINT4L MoE execution route
//! for `quicksilver-ai/qwen4`.
//!
//! Zero MLX, zero raw `.metal`: binds 100% composable KGDAG graphs from `davidtai/turbonax`
//! (`nax_int8`, `attn`, `qwen4`, `nax_bf16` for LM/draft row-invariant heads) and
//! `groups/qwen4_model` (`PleGatherCore`, `Dflash2DynConvCore`, `Dflash2DynConvRmsNormCore`).

const std = @import("std");
const config = @import("../../config.zig");
const route = @import("../../route.zig");
const types = @import("../types.zig");

pub const TURBONAX_GROUPS = [_][]const u8{
    "turbonax_nax_int8",
    "turbonax_attn",
    "turbonax_qwen4",
    "turbonax_nax_bf16",
};

pub const QWEN4_MODEL_GRAPHS = [_][]const u8{
    "qwen4_ple_gather_host_bf16",
    "qwen4_ple_gather_host_hint4xl",
    "qwen4_ple_gather_dev_hint4xl",
    "qwen4_dflash2_dyn_conv_stage0",
    "qwen4_dflash2_dyn_conv_stage1",
    "qwen4_dflash2_dyn_conv_rmsnorm",
};

/// Validates that `cfg` is a legal HINT8 / HINT4L Qwen4 pack and produces its route summary.
/// Refuses non-HINT8 packs (`error.RoutePackMismatch`), invalid block sizes (!= 256), and
/// invalid Hadamard sizes (!= 256) fail-closed.
pub fn validateAndSummarize(cfg: config.Config) types.ValidationError!types.RouteManifestSummary {
    if (cfg.pack_format != .hint8 or !cfg.hint8.enabled) {
        return error.RoutePackMismatch;
    }
    if (cfg.hint8.block_size != 256) {
        return error.UnsupportedBlockSize;
    }
    if (cfg.hint8.hadamard != 256) {
        return error.UnsupportedHadamard;
    }
    if (cfg.hidden_size == 0 or (cfg.hidden_size % 256) != 0) {
        return error.InvalidLayerGeometry;
    }
    const counts = try types.checkLayerCounts(cfg);
    return .{
        .active_route = .hint8,
        .pack_format = cfg.pack_format,
        .num_layers = cfg.num_hidden_layers,
        .full_attn_layers = counts.full_attn_layers,
        .gdn_layers = counts.gdn_layers,
        .uses_int8_activations = true,
        .uses_fwht256 = true,
        .uses_sigtab_bf16_gates = false,
        .uses_q4_row_invariant = true, // DFlash2 / Q4 draft head row-invariance
        .turbonax_groups = &TURBONAX_GROUPS,
        .qwen4_model_graphs = &QWEN4_MODEL_GRAPHS,
    };
}

/// Returns the deterministic composable KGDAG graph bindings for layer `layer_idx`
/// on the `hint8` route (decode/verify vs prefill selects tile variants within the same core).
pub fn layerPlan(cfg: config.Config, layer_idx: u32, is_prefill: bool) types.LayerGraphBinding {
    const kind = types.layerKindFor(cfg, layer_idx);
    const has_ple = cfg.isPleLayer(layer_idx);
    const is_full = cfg.isFullAttnLayer(layer_idx);
    const is_moe = cfg.isMoe();

    return .{
        .layer_idx = layer_idx,
        .kind = kind,
        .has_ple = has_ple,
        .qkv_graph = if (is_prefill)
            "nax_int8_gemm_hint8_b256f_bf16"
        else
            "nax_int8_gemv_hint8_packed_m1_bf16",
        .attn_or_gdn_graph = if (is_full)
            (if (is_prefill) "nax_prefill_int8_dk256_wn2" else "attn_qsa_gather_sdpa_decode_partial")
        else
            "qwen4_gdn_chunk_inplace",
        .o_proj_graph = if (is_prefill)
            "nax_int8_gemm_hint8_b256f_bf16"
        else
            "nax_int8_gemv_hint8_packed_m1_bf16",
        .mlp_or_moe_graph = if (is_moe)
            switch (cfg.hint8.expert_format) {
                .hint2v2_s4d8 => if (is_prefill) "nax_int8_moe_hint2v2_g8m5_b256f_bf16" else "nax_int8_moe_unified_decode_s1_hint2v2_g8m5_bf16",
                .hint3v2_s16d16 => if (is_prefill) "nax_int8_moe_hint3v2_s16d16_b256f_bf16" else "nax_int8_moe_unified_decode_s1_hint3v2_s16d16_bf16",
                .hint4v2_s16d16 => if (is_prefill) "nax_int8_moe_hint4v2_s16d16_b256f_bf16" else "nax_int8_moe_unified_decode_s1_hint4v2_s16d16_bf16",
                .hint5v2_s16d16 => if (is_prefill) "nax_int8_moe_hint5v2_s16d16_b256f_bf16" else "nax_int8_moe_unified_decode_s1_hint5v2_s16d16_bf16",
                .hint6v2_s16d16 => if (is_prefill) "nax_int8_moe_hint6v2_s16d16_b256f_bf16" else "nax_int8_moe_unified_decode_s1_hint6v2_s16d16_bf16",
                .hint4l_g16 => if (is_prefill) "nax_int8_moe_hint4l_g16_b256f_bf16" else "nax_int8_moe_hint4l_g16_decode_bf16",
                .hint8, .unspecified => if (cfg.hint8.is_hint4l_experts)
                    (if (is_prefill) "nax_int8_moe_hint4l_g16_b256f_bf16" else "nax_int8_moe_hint4l_g16_decode_bf16")
                else
                    "nax_int8_moe_hint8_b256f_bf16",
            }
        else
            (if (is_prefill) "nax_int8_gemm_hint8_b256f_bf16" else "nax_int8_gemv_hint8_packed_m1_bf16"),
        .epilogue_graph = if (is_full)
            "qwen4_int8_attn_gate_rot_quant"
        else
            "qwen4_int8_h256_rot_quant",
    };
}
