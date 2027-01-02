// SPDX-License-Identifier: Apache-2.0
//! `qwen4_model` — Qwen4-only composable Metal 4.0 KGDAG kernel group.
//!
//! Consumes single-owner HINT4 LUTs from `davidtai/turbonax` and compiles all Qwen4-specific
//! model kernels via `quickgroup_fusion` (zero MLX, zero vendored TurboNAX code).

const std = @import("std");
const fusion = @import("quickgroup_fusion");

pub const graphs = @import("graphs.zig");
pub const contracts = @import("contracts.zig");
pub const dispatch = @import("dispatch.zig");
pub const kernel_hook = @import("kernel_hook.zig");
pub const fusion_generated = @import("qwen4_fusion_generated");

test "qwen4_model: all 61 composable graphs validate comptime and emit Metal 4.0 MSL" {
    try std.testing.expectEqual(@as(usize, 61), graphs.GRAPHS.len);
    inline for (graphs.GRAPHS) |entry| {
        const abi = comptime fusion.params.deriveRootAbiLayout(entry.graph.single, .metal);
        const is_single_buf = std.mem.eql(u8, entry.graph.single.map.id, "qwen4_rope_inv_freq_f32") or
            std.mem.eql(u8, entry.graph.single.map.id, "qwen4_gpu_write_touch_pages_u32");
        const min_bufs: usize = if (is_single_buf) 1 else 2;
        try std.testing.expect(abi.buffers.len >= min_bufs and abi.buffers.len <= 12);
    }
    inline for (.{
        fusion_generated.qwen4_ple_gather_host_bf16_metal_msl,
        fusion_generated.qwen4_ple_gather_host_hint4l_metal_msl,
        fusion_generated.qwen4_ple_gather_host_hint4xl_metal_msl,
        fusion_generated.qwen4_ple_gather_host_q4_g32_metal_msl,
        fusion_generated.qwen4_ple_gather_host_hint4v2_s16d16_metal_msl,
        fusion_generated.qwen4_ple_gather_dev_bf16_metal_msl,
        fusion_generated.qwen4_ple_gather_dev_hint4l_metal_msl,
        fusion_generated.qwen4_ple_gather_dev_hint4xl_metal_msl,
        fusion_generated.qwen4_ple_gather_dev_q4_g32_metal_msl,
        fusion_generated.qwen4_ple_gather_dev_hint4v2_s16d16_metal_msl,
        fusion_generated.qwen4_ple_gate_sig_bf16_metal_msl,
        fusion_generated.qwen4_ple_tree_conv_add_bf16_metal_msl,
        fusion_generated.qwen4_dflash2_dyn_conv_stage0_metal_msl,
        fusion_generated.qwen4_dflash2_dyn_conv_stage1_metal_msl,
        fusion_generated.qwen4_dflash2_dyn_conv_rmsnorm_metal_msl,
        fusion_generated.qwen4_dflash2_dyn_conv_rmsnorm_ragged_metal_msl,
        fusion_generated.qwen4_dflash2_target_tap_mean_metal_msl,
        fusion_generated.qwen4_dflash2_target_tap_sum_metal_msl,
        fusion_generated.qwen4_dflash2_target_tap_stream0_metal_msl,
        fusion_generated.qwen4_moe_route_sort_bf16_metal_msl,
        fusion_generated.qwen4_moe_route_sort_f32_metal_msl,
        fusion_generated.qwen4_moe_router_topk_mlx_bf16_metal_msl,
        fusion_generated.qwen4_gdn_conv_qk_norm_bf16_metal_msl,
        fusion_generated.qwen4_gdn_decay_beta_bf16_metal_msl,
        fusion_generated.qwen4_gdn_decay_beta_linear_bf16_metal_msl,
        fusion_generated.qwen4_gdn_decay_beta_f32_gate_bf16_metal_msl,
        fusion_generated.qwen4_gdn_stock_bf16_metal_msl,
        fusion_generated.qwen4_gdn_stock_f32_metal_msl,
        fusion_generated.qwen4_qkvi_split_bf16_metal_msl,
        fusion_generated.qwen4_hint4l_unpack_g16_u64_metal_msl,
        fusion_generated.qwen4_gpu_prefault_pages_u32_metal_msl,
        fusion_generated.qwen4_gpu_write_touch_pages_u32_metal_msl,
        fusion_generated.qwen4_quant_bf16_to_q4_g64_metal_msl,
        fusion_generated.qwen4_q4_g64_moe_decode_s1_swiglu_metal_msl,
        fusion_generated.qwen4_q4_g64_moe_decode_s2_sum_shared_metal_msl,
        fusion_generated.qwen4_argmax_finite_f32_stage1_metal_msl,
        fusion_generated.qwen4_argmax_finite_f32_stage2_metal_msl,
        fusion_generated.qwen4_topk_finite_f32_stage1_metal_msl,
        fusion_generated.qwen4_topk_finite_f32_stage1_k1_metal_msl,
        fusion_generated.qwen4_topk_finite_f32_stage2_metal_msl,
        fusion_generated.qwen4_topk_finite_f32_stage2_k1_metal_msl,
        fusion_generated.qwen4_argmax_finite_bf16_stage1_metal_msl,
        fusion_generated.qwen4_topk_finite_bf16_stage1_metal_msl,
        fusion_generated.qwen4_topk_finite_bf16_stage1_k1_metal_msl,
        fusion_generated.qwen4_hint8_moe_decode_s1_metal_msl,
        fusion_generated.qwen4_hint8_moe_decode_s2_wsum_shared_metal_msl,
        fusion_generated.qwen4_row_gather_bf16_metal_msl,
        fusion_generated.qwen4_row_gather_f32_metal_msl,
        fusion_generated.qwen4_kv_path_gather_append_bf16_metal_msl,
        fusion_generated.qwen4_qsa_pool_k_prep_bf16_metal_msl,
        fusion_generated.qwen4_rope_inv_freq_f32_metal_msl,
        fusion_generated.qwen4_dense_sdpa_tree_d256_bf16_metal_msl,
        fusion_generated.qwen4_q6_g64_to_q2_g64_metal_msl,
        fusion_generated.qwen4_q2_top32_rerank_q6_g64_metal_msl,
        fusion_generated.qwen4_mtp_oq4e_prep_qk_dyn_bf16_metal_msl,
        fusion_generated.qwen4_cast_bf16_to_f16_metal_msl,
        fusion_generated.qwen4_mtp_lazy_verdict_metal_msl,
        fusion_generated.qwen4_qsa_q_norm_rope_dev_bf16_metal_msl,
        fusion_generated.qwen4_kv_path_gather_append_dyn_bf16_metal_msl,
        fusion_generated.qwen4_spec_verify_greedy_metal_msl,
        fusion_generated.qwen4_vision_qkv_turn_bf16_metal_msl,
    }) |msl| {
        try std.testing.expect(msl.len > 1024);
        try std.testing.expect(std.mem.indexOf(u8, msl, "mlx/") == null);
    }
}

test {
    _ = contracts;
    _ = dispatch;
    _ = kernel_hook;
}
