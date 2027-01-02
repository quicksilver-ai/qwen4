// SPDX-License-Identifier: Apache-2.0
//! Direct-ROCr HSA Single-CommandBuffer (`cmd_bufs == 1`, `rt_jit == 0`)
//! End-to-End AMD RDNA (`gfx1151` Strix Halo & `gfx1201` R9700) HINT2–HINT8 Executor.
//!
//! Runs SafeTensors HINT2–HINT8 packs (`HINT8-E4-P4`, `HINT8-E5-P4`, `HINT8-E6-P4`,
//! `HINT6-E4-P4`, `HINT5-E3-P4`, `HINT4-E2-P4`, plain `HINT8`) with:
//!   - Single-owner `hint_policy.selectHintRegime` driving dispatch & scratch sizing
//!   - Universal INT8 WMMA (`v_wmma_i32_16x16x16_iu8`) on both `gfx1151` & `gfx1201` with `0 B` weight unpack scratch
//!   - Shared `ple_storage.PleDiskTable` (`L4G16M8-B128F-V2`, `0 B` GPU VRAM)
//!   - Host-resident `embed_tokens` (`BF16`, saves `0.947 GiB` GPU VRAM)
//!   - Dynamic VRAM budget enforcement (zero hardcoded pack-name allow/deny lists)
//!   - Full `prefillAllLogits` (`MSLGT001` KLD dump), `prefill`, `decodeStep`, `decodeStepTopK`, `resetSlot`, `rewindSlot`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const served_rdna_hsaco = @import("qwen4_served_rdna_hsaco");
const fusion = @import("quickgroup_fusion");
const kg_llm = @import("quickgroup_llm");
const rdna_attn = @import("quickgroup_rdna_attn");
const op_contract = qs.op_contract;

const config = @import("config.zig");
const route = @import("route.zig");
const memory_plan = @import("memory_plan.zig");
const rdna_contracts = @import("rdna_contracts.zig");
const rdna_hsaco_abi = @import("rdna_hsaco_abi.zig");
const rdna_plan = @import("routes/rdna/plan.zig");
const hint_policy = @import("routes/rdna/hint_policy.zig");
const rdna_exec = @import("rdna_executor.zig");
const rdna_hint_weights = @import("shared/rdna_hint_weights.zig");
const model_weights = @import("shared/model_weights.zig");
const pack_fs = @import("shared/pack_fs.zig");
const ple_hash = @import("shared/ple_hash.zig");
const ple_storage = @import("shared/ple_storage.zig");
const load_policy = @import("shared/load_policy.zig");
const spec_decode = @import("shared/spec_decode.zig");
const suppress_mod = @import("shared/suppress.zig");
const gpu_device = @import("shared/gpu_device.zig");
const gpu_token_ids = @import("shared/gpu_token_ids.zig");
const forward_dataflow = @import("routes/forward_dataflow.zig");

pub const PromptLogitsSink = forward_dataflow.PromptLogitsSink;
pub const RdnaArch = rdna_exec.RdnaArch;

const H: u32 = 2048;
const HC_C: u32 = 4;
const HC_DIM: u32 = H * HC_C; // 8192
const MOE_E: u32 = 256;
const MOE_TOPK: u32 = 8;
const MOE_INTER: u32 = 512;
const GDN_V_HEADS: u32 = 32;
const GDN_CONV_CH: u32 = 8192;
const GDN_QKVZ_ELEMS: u32 = 12288;
const QSA_KEEP_BLOCKS: u32 = 512;
const QSA_SPLIT_CHUNKS: u32 = 33;
const QSA_SCALE: f32 = 0.0625;
const SAMP_TOPK: usize = 512;
const PLE_CONV_MAX_B: u32 = 8;
const MTP_MAX_DRAFT_TOKENS: u32 = 3;
const LMH_DRAFT_ROWS: u32 = 65536;
const EINFO_BYTES: u64 = rdna_plan.EINFO_BYTES;

fn align256(v: u64) u64 {
    return (v + 255) & ~@as(u64, 255);
}

// Kernel ABI param structs matching quicksilver `qs_formats_hint_rot.qk.hpp`,
// `qs_rdna_hint_gemv.qk.hpp`, `qs_rdna_hint_wmma_i8.qk.hpp`,
// `qs_rdna_hint_moe_dec.qk.hpp`, and `qs_rdna_hint_moe_wmma_i8.qk.hpp`.
const QsHintRotParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    M: u32,
    K: u32,
    x_row_stride: u32,
    y_row_stride: u32,
};

const QsHintGdnNormGateParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    B: u32,
    v_heads: u32,
    out_row_stride_elems: u32,
    out_offset_elems: u32,
    z_row_stride_elems: u32,
    dst_row_stride_elems: u32,
    eps: f32,
    _pad: u32 = 0,
};

const QsHintHcCombNormParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    B: u32,
    dim: u32,
    inject_stride_elems: u32,
    shexp_gate_stride_elems: u32,
    has_shexp: u32,
    write_norm: u32,
    eps: f32,
    _pad: u32 = 0,
};

const QsRdnaHintGemvParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    M: u32,
    N: u32,
    K: u32,
    x_stride: u32,
    y_stride: u32,
    y_col_off: u32,
};

const QsRdnaHintWmmaParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    M: u32,
    N: u32,
    K: u32,
    y_stride: u32,
    y_col_off: u32,
    _pad: u32 = 0,
};

const QsRdnaHintHcUpMixParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    M: u32,
    dim: u32,
};

const QsRdnaHintMoeDecParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    M: u32,
    N: u32,
    K: u32,
    top_k: u32,
    x_stride: u32,
    y_stride: u32,
};

const QsRdnaHintMoeWmmaParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    N: u32,
    K: u32,
    max_tiles: u32,
    _pad: u32 = 0,
};

const QsRdnaHintMoeTilesParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    n_experts: u32,
    bm: u32,
    max_tiles: u32,
    _pad: u32 = 0,
};

const QsRdnaHintMoeGroupAnyParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    C: u32,
    K: u32,
    E: u32,
    _pad: u32 = 0,
};

const QsHintMtpEhAddParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    M: u32,
    dim: u32,
};

const QsHintEmbedIdxParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    vocab_limit: u32,
    dim: u32,
};

const QsArgmaxParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    B: u32,
    V: u32,
};

const QsRdnaHintLmhS4Params = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    N: u32,
    K: u32,
    src_n: u32,
    _pad: u32 = 0,
};

const QsHintGemmF32Params = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    B: u32,
    M: u32,
    K: u32,
    y_stride_elems: u32,
    x_stride_elems: u32,
    _pad: u32 = 0,
};

const QsRdnaHintLmhArgmaxParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    M: u32,
    N: u32,
    K: u32,
    n_parts: u32,
};

const InitHcParams = fusion.rdna_qwen4_aux_ref.InitHcParams;
const HcNormQ8Params = fusion.rdna_qwen4_aux_ref.HcNormQ8Params;
const RmsNormQ8Params = fusion.rdna_qwen4_aux_ref.RmsNormQ8Params;
const Conv4SiluParams = fusion.rdna_qwen4_aux_ref.Conv4SiluParams;
const PleGateParams = fusion.rdna_qwen4_aux_ref.PleGateParams;
const PleConvAddParams = fusion.rdna_decode_ops_ref.PleConvAddParams;
const QsaIprepParams = fusion.rdna_qwen4_aux_ref.QsaIprepParams;
const QsaPoolF16Params = fusion.rdna_qwen4_aux_ref.QsaPoolF16Params;
const MoeRouterParams = fusion.rdna_qwen4_aux_ref.MoeRouterParams;
const MoeGroupParams = fusion.rdna_routing_ref.MoeGroupParams;
const MoeDedupParams = fusion.rdna_routing_ref.MoeDedupParams;
const RowDotParams = fusion.rdna_qwen4_aux_ref.RowDotParams;
const CopyStridedParams = fusion.rdna_qwen4_aux_ref.CopyStridedParams;

const HintArg = enum { out };
const HintRoute = enum { rdna4 };

const HINT_SERVED_KERNELS = [_][:0]const u8{
    // Served FWHT-256 rot/quant/aux kernels (13)
    "qs_fmt_hint_fwht256_quant_i8_w4",
    "qs_fmt_hint_swiglu_fwht256_quant_i8_w4",
    "qs_fmt_hint_swiglu_fwht256_quant_i8_w1",
    "qs_fmt_hint_scale_silu_fwht256_quant_i8",
    "qs_fmt_hint_gdn_norm_gate_fwht256_q8",
    "qs_fmt_hint_hc_comb_norm_inj_f32",
    "qs_fmt_hint_hc_comb_norm_fwht256_inj_q8",
    "qs_fmt_hint_hc_comb_moe16_norm_fwht256_inj_q8",
    "qs_fmt_hint_hc_comb_moe16_norm_inj_f32",
    "qs_fmt_hint_mtp_eh_add_f32",
    "qs_fmt_hint_embed_bf16_idx_f32",
    "qs_fmt_hint_inject_f32",
    "qs_fmt_hint_gemm_bf16_tall",
    // Served W8A8 dense GEMV, HC up-mix, fused LM-head argmax, and S4 draft LM-head kernels (38)
    "qs_rdna_hint_gemv_q8_b4_m1",
    "qs_rdna_hint_gemv_q8_b5_m1",
    "qs_rdna_hint_gemv_q8_b6_m1",
    "qs_rdna_hint_gemv_q8_b8_m1",
    "qs_rdna_hint_gemv_q8_b4_f32",
    "qs_rdna_hint_gemv_q8_b5_f32",
    "qs_rdna_hint_gemv_q8_b6_f32",
    "qs_rdna_hint_gemv_q8_b8_f32",
    "qs_rdna_hint_gemv_q8_b4_k64",
    "qs_rdna_hint_gemv_q8_b5_k64",
    "qs_rdna_hint_gemv_q8_b6_k64",
    "qs_rdna_hint_gemv_q8_b8_k64",
    "qs_rdna_hint_hc_up_mix_q8_b4_m1",
    "qs_rdna_hint_hc_up_mix_q8_b5_m1",
    "qs_rdna_hint_hc_up_mix_q8_b6_m1",
    "qs_rdna_hint_hc_up_mix_q8_b8_m1",
    "qs_rdna_hint_hc_up_mix_q8_b4_m4",
    "qs_rdna_hint_hc_up_mix_q8_b5_m4",
    "qs_rdna_hint_hc_up_mix_q8_b6_m4",
    "qs_rdna_hint_hc_up_mix_q8_b8_m4",
    "qs_rdna_hint_hc_up_mix_q8_b4_f32",
    "qs_rdna_hint_hc_up_mix_q8_b5_f32",
    "qs_rdna_hint_hc_up_mix_q8_b6_f32",
    "qs_rdna_hint_hc_up_mix_q8_b8_f32",
    "qs_rdna_hint_pack_lmh_s4",
    "qs_rdna_hint_pack_lmh_s4_b4",
    "qs_rdna_hint_pack_lmh_s4_b5",
    "qs_rdna_hint_pack_lmh_s4_b6",
    "qs_rdna_hint_lmh_draft_s4_argmax_m1",
    "qs_rdna_hint_lmhead_argmax_b4",
    "qs_rdna_hint_lmhead_argmax_b5",
    "qs_rdna_hint_lmhead_argmax_b6",
    "qs_rdna_hint_lmhead_argmax_b8",
    "qs_rdna_hint_lmhead_argmax_reduce",
    // Served dense INT8 WMMA + fused HC up-mix kernels (16)
    "qs_rdna_hint_gemm_wmma_b4_i8",
    "qs_rdna_hint_gemm_wmma_b5_i8",
    "qs_rdna_hint_gemm_wmma_b6_i8",
    "qs_rdna_hint_gemm_wmma_b8_i8",
    "qs_rdna_hint_gemm_wmma_b4_i8_t128",
    "qs_rdna_hint_gemm_wmma_b5_i8_t128",
    "qs_rdna_hint_gemm_wmma_b6_i8_t128",
    "qs_rdna_hint_gemm_wmma_b8_i8_t128",
    "qs_rdna_hint_hc_up_mix_b4_i8",
    "qs_rdna_hint_hc_up_mix_b5_i8",
    "qs_rdna_hint_hc_up_mix_b6_i8",
    "qs_rdna_hint_hc_up_mix_b8_i8",
    "qs_rdna_hint_hc_up_mix_rn_b4_i8",
    "qs_rdna_hint_hc_up_mix_rn_b5_i8",
    "qs_rdna_hint_hc_up_mix_rn_b6_i8",
    "qs_rdna_hint_hc_up_mix_rn_b8_i8",
    // Served W8A8 MoE decode/verify kernels (24)
    "qs_rdna_hint_moe_gu_q8_b2_k64",
    "qs_rdna_hint_moe_gu_q8_b3_k64",
    "qs_rdna_hint_moe_gu_q8_b4_k64",
    "qs_rdna_hint_moe_gu_q8_b5_k64",
    "qs_rdna_hint_moe_gu_q8_b6_k64",
    "qs_rdna_hint_moe_gu_q8_b8_k64",
    "qs_rdna_hint_moe_gu_dedup_q8_b2_r4",
    "qs_rdna_hint_moe_gu_dedup_q8_b3_r4",
    "qs_rdna_hint_moe_gu_dedup_q8_b4_r4",
    "qs_rdna_hint_moe_gu_dedup_q8_b5_r4",
    "qs_rdna_hint_moe_gu_dedup_q8_b6_r4",
    "qs_rdna_hint_moe_gu_dedup_q8_b8_r4",
    "qs_rdna_hint_moe_dn_q8_b2_w1",
    "qs_rdna_hint_moe_dn_q8_b3_w1",
    "qs_rdna_hint_moe_dn_q8_b4_w1",
    "qs_rdna_hint_moe_dn_q8_b5_w1",
    "qs_rdna_hint_moe_dn_q8_b6_w1",
    "qs_rdna_hint_moe_dn_q8_b8_w1",
    "qs_rdna_hint_moe_dn_dedup_q8_b2_k32",
    "qs_rdna_hint_moe_dn_dedup_q8_b3_k32",
    "qs_rdna_hint_moe_dn_dedup_q8_b4_k32",
    "qs_rdna_hint_moe_dn_dedup_q8_b5_k32",
    "qs_rdna_hint_moe_dn_dedup_q8_b6_k32",
    "qs_rdna_hint_moe_dn_dedup_q8_b8_k32",
    // Served grouped MoE INT8 WMMA kernels (24)
    "qs_rdna_hint_moe_tiles",
    "qs_rdna_hint_moe_group_any",
    "qs_rdna_hint_moe_gu_wmma_b2_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b3_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b4_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b5_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b6_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b8_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b2_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b3_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b4_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b5_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b6_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b8_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b4_i8_t32_k256",
    "qs_rdna_hint_moe_gu_wmma_b2_i8_t64_n128_k128",
    "qs_rdna_hint_moe_gu_wmma_b3_i8_t64_n128_k128",
    "qs_rdna_hint_moe_gu_wmma_b4_i8_t64_n128_k128",
    "qs_rdna_hint_moe_gu_wmma_b5_i8_t64_n128_k128",
    "qs_rdna_hint_moe_gu_wmma_b6_i8_t64_n128_k128",
    "qs_rdna_hint_moe_gu_wmma_b8_i8_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b2_y16_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b3_y16_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b4_y16_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b5_y16_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b6_y16_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b8_y16_t64_n128_k128",
    "qs_rdna_hint_moe_gu_wmma_b4_i8_t128_n128_k64",
    "qs_rdna_hint_moe_gu_wmma_b8_i8_t128_n128_k64",
    "qs_rdna_hint_moe_dn_wmma_b6_y16_t128_n128_k64",
    // gfx1151 hand-written wave-tile `.s` dense/MoE/GDN kernels
    "qs_rdna_hint_gemm_wmma_b4_i8_w256",
    "qs_rdna_hint_gemm_wmma_b5_i8_w256",
    "qs_rdna_hint_gemm_wmma_b6_i8_w256",
    "qs_rdna_hint_gemm_wmma_b8_i8_w256",
    "qs_rdna_hint_moe_gu_wmma_b2_i8_w256",
    "qs_rdna_hint_moe_gu_wmma_b3_i8_w256",
    "qs_rdna_hint_moe_gu_wmma_b4_i8_w256",
    "qs_rdna_hint_moe_gu_wmma_b5_i8_w256",
    "qs_rdna_hint_moe_gu_wmma_b6_i8_w256",
    "qs_rdna_hint_moe_gu_wmma_b8_i8_w256",
    "qs_rdna_hint_moe_dn_wmma_b2_y16_w256",
    "qs_rdna_hint_moe_dn_wmma_b3_y16_w256",
    "qs_rdna_hint_moe_dn_wmma_b4_y16_w256",
    "qs_rdna_hint_moe_dn_wmma_b5_y16_w256",
    "qs_rdna_hint_moe_dn_wmma_b6_y16_w256",
    "qs_rdna_hint_moe_dn_wmma_b8_y16_w256",
    "qs_rdna_hint_gemm_wmma_b4_i8_n256",
    "qs_rdna_hint_gemm_wmma_b5_i8_n256",
    "qs_rdna_hint_gemm_wmma_b6_i8_n256",
    "qs_rdna_hint_gemm_wmma_b8_i8_n256",
    "qs_rdna_hint_hc_up_mix_rn_b4_i8_w256",
    "qs_rdna_hint_hc_up_mix_rn_b5_i8_w256",
    "qs_rdna_hint_hc_up_mix_rn_b6_i8_w256",
    "qs_rdna_hint_hc_up_mix_rn_b8_i8_w256",
    "pf_gemm_bf16_ba_c2048",
    "pf_gdn_scan_h_hf_f32",
    "pf_moe_topk",
    "pf_misc_rowdot",
    // Lifted Form A & Form B kernels
    "qs_fusion_init_hc_f32",
    "qs_fusion_hc_norm_q8_f32",
    "qs_fusion_rmsnorm_q8_f32",
    "qs_fusion_conv4_silu_f32",
    "pf_conv_c",
    "qs_fusion_ple_gate_f32",
    "qs_fusion_ple_conv_add_f32",
    "pf_misc_ple_conv",
    "qs_fusion_qsa_iprep_f32",
    "qs_fusion_qsa_pool_f16",
    "qs_fusion_moe_router_f32",
    "qs_fusion_pf_gemm_moe_group_u32",
    "pf_moe_group",
    "qs_fusion_rowdot_f32",
    "k_gemv_bf16_b4_fast",
    "k_gemv_bf16_b8_fast",
    "k_router_dedup_b8",
    "qs_fusion_copy_strided_f32",
    "pf_gemm_bf16_router_c512",
    "pf_gemm_bf16_router_c2048",
    "pf_gemm_moe_combine",
    "pf_gdn_scan_hf",
    "k_delta128_cb_hf",
    "k_delta128_b4_fast_hf",
    "k_qsa_qk_rope_kv16",
    "k_qsa_score",
    "k_qsa_topk",
    "k_qsa_attn_kv16",
    "k_qsa_combine",
    "k_qsa_attn_pf_i8_kv16",
    "k_qsa_attn_pf_kv16",
    "k_qsa_samp_topk",
    "qs_fus__llm_greedy_argmax_f32",
};

const HINT_DISPATCH_CONTRACT: op_contract.OpContract(HintArg, HintRoute, void, void) = .{
    .args = .init(.{
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = .exact(1),
            .dtypes = op_contract.DTypeSet.only(.uint8),
            .dtype_as = null,
            .layout = .init(.{ .rdna4 = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
            .align_bytes = 1,
        },
    }),
    .index = .init(.{ .rdna4 = .{ .width = .u32, .counts = .elements } }),
    .kernels = .init(.{ .rdna4 = &HINT_SERVED_KERNELS }),
    .dims = struct {
        fn ok(_: *const op_contract.Facts(HintArg), _: void) op_contract.Error!op_contract.Need(HintArg, void) {
            return .{ .dims = {}, .elems = .init(.{ .out = 1 }) };
        }
    }.ok,
};

fn validateHintContract(arena_cap: u64) op_contract.Error!op_contract.Validated(HintRoute, void) {
    var shape: [op_contract.MAX_DIMS]i32 = @splat(0);
    var strides: [op_contract.MAX_DIMS]i64 = @splat(0);
    shape[0] = @intCast(@min(arena_cap, @as(u64, std.math.maxInt(i32))));
    strides[0] = 1;
    var facts: op_contract.Facts(HintArg) = .initFill(null);
    facts.set(.out, .{
        .dtype = .uint8,
        .ndim = 1,
        .shape = shape,
        .strides = strides,
        .buffer_id = 1,
        .byte_offset = 0,
    });
    const val = try op_contract.validate(&HINT_DISPATCH_CONTRACT, .rdna4, &facts, {});
    return val;
}

pub const HintScratchLayout = struct {
    emb_off: u64, // [C, 2048] f32
    ple_emb_off: u64, // [C, 2048] f32
    res_hc_off: u64, // [C, 8192] f32
    xn_off: u64, // [C, 8192] f32
    hc_rstd_off: u64, // [C, 4] f32 (per-stream inv_rms for zero-xn prefill HC up-mix!)
    hc_mid_off: u64, // [C, 256] f32
    hc_gate_off: u64, // [C, 8192] f32
    inject_off: u64, // [C, 16] f32 (ping-pong buf 0 for fused 4-stream inject partials)
    inject_off_b: u64, // [C, 16] f32 (ping-pong buf 1)
    cur_f32_off: u64, // [C, 2048] f32
    rot_f32_off: u64, // [C, 8192] f32 (shared for K=256..8192)
    rot_q_off: u64, // [C, 8192] i8 (shared for WMMA A)
    rot_s_off: u64, // [C, 32] f32 (shared for WMMA A scales)
    qkvz_off: u64, // [C, 12288] f32 (GDN QKVZ; reused for QSA Qfull/K/V/iqk)
    qkv_conv_off: u64, // [C, 8192] f32 (GDN conv & out; reused for QSA attn_out)
    ba_off: u64, // [C, 64] f32
    gdn_qk_rows_off: u64, // 512 KiB (32 x 16 KiB scratch for gfx1151 pf_gdn_scan_h_hf_f32)
    gdn_normed_off: u64, // [C, 4096] f32
    // QSA
    qsa_q_off: u64, // [C, 4096] f32
    qsa_gate_off: u64, // [C, 4096] f32
    qsa_k_off: u64, // [C, 512] f32
    qsa_v_off: u64, // [C, 512] f32
    qsa_iqk_off: u64, // [C, 640] f32
    qsa_iq_off: u64, // [C, 512] f32
    qsa_scores_off: u64, // [C, score_stride] f32
    qsa_topk_off: u64, // [C, 512] u32
    qsa_part_o_off: u64, // [8, 16, 33, 256] f32
    qsa_part_ml_off: u64, // [8, 16, 33, 2] f32
    // PLE
    ple_key_off: u64, // [C, 8192] f32
    ple_val_off: u64, // [C, 2048] f32
    ple_gated_off: u64, // [C, 8192] f32
    ple_normed_off: u64, // [C, 8192] f32
    ple_query_n_off: u64, // [C, 8192] f32
    // MoE + Shared expert
    block_out_off: u64, // [C, 2048] f32
    moe_logits_off: u64, // [C, 256] f32
    moe_ids_off: u64, // [C, 8] u32
    moe_w_off: u64, // [C, 8] f32
    moe_einfo_off: u64, // 64 KiB (einfo + tile_counts + tiles_16 + tiles_32)
    moe_tile_cnt_off: u64, // 256 B (qs_rdna_hint_moe_tiles tile_count[0])
    moe_tiles_off: u64, // [(E + C*K/16), 4] u32 (qs_rdna_hint_moe_tiles worklist)
    moe_slot_tok_off: u64, // [C*8] u32
    moe_slot_w_off: u64, // [C*8] f32
    moe_tok_slot_off: u64, // [C*8] u32
    moe_gu_off: u64, // [C*8, 1024] f32
    moe_mid_rot_off: u64, // [C*8, 512] f32 (decode) or i8+s (prefill)
    moe_mid_s_off: u64, // [C*8, 2] f32
    moe_ypair_off: u64, // [C*8, 2048] f32
    shexp_gu_off: u64, // [C, 1024] f32
    shexp_out_off: u64, // [C, 2048] f32
    shexp_gate_off: u64, // [C, 4] f32 (16B stride matching hc_comb)
    // Output
    lmhead_off: u64, // [8, vocab] f32
    samp_out_off: u64, // [8, 512] {f32, u32} = 32 KiB
    argmax_out_off: u64, // 256 B ([8] i32)
    argmax_val_off: u64, // 256 B ([8] f32)
    dummy_q8_off: u64, // 256 B dummy for write_q8=0
    phase_overlay_base: u64,
    phase_overlay_end: u64,
    total_bytes: u64,
    score_stride: u32,

    pub fn compute(c_max: u32, context_window: u32, vocab_size: u32) HintScratchLayout {
        const c: u64 = @max(c_max, 8);
        const max_blocks: u32 = @max((context_window + 3) / 4, 1);
        const score_stride: u32 = (max_blocks + 31) & ~@as(u32, 31);

        var cur: u64 = 0;
        const alloc = struct {
            fn f(p: *u64, bytes: u64) u64 {
                const o = align256(p.*);
                p.* = o + bytes;
                return o;
            }
        }.f;

        var s: HintScratchLayout = undefined;
        s.score_stride = score_stride;

        // 1. Persistent across layer phases `[0, phase_overlay_base)`.
        s.emb_off = alloc(&cur, c * H * 4);
        s.ple_emb_off = alloc(&cur, c * H * 4);
        s.res_hc_off = alloc(&cur, c * HC_DIM * 4);
        s.xn_off = alloc(&cur, c * HC_DIM * 4);
        s.hc_rstd_off = alloc(&cur, c * HC_C * 4);
        s.hc_mid_off = alloc(&cur, c * 256 * 4);
        s.hc_gate_off = 0; // retired by fused hc_up_mix
        s.inject_off = alloc(&cur, c * 16 * 4);
        s.inject_off_b = alloc(&cur, c * 16 * 4);
        s.cur_f32_off = alloc(&cur, c * H * 4);
        s.rot_f32_off = alloc(&cur, 8 * HC_DIM * 4); // M <= 8 GEMV only (saves 128 MiB at C=4096!)
        s.rot_q_off = alloc(&cur, c * HC_DIM);
        s.rot_s_off = alloc(&cur, c * (HC_DIM / 256) * 4);
        s.block_out_off = alloc(&cur, c * H * 4);
        s.lmhead_off = alloc(&cur, 8 * @as(u64, vocab_size) * 4);
        s.samp_out_off = alloc(&cur, 8 * SAMP_TOPK * 8);
        s.argmax_out_off = alloc(&cur, 256);
        s.argmax_val_off = alloc(&cur, 256);
        s.dummy_q8_off = alloc(&cur, 256);
        s.gdn_normed_off = 0; // retired by fused gdn_norm_gate_fwht256

        // 2. Phase-overlaid scratch `[phase_overlay_base, phase_overlay_end)`:
        //    Sequence mixer (GDN/QSA/MTP prefill), PLE, and MoE+SharedExpert execute strictly
        //    serially across barriers and never share live scratch state.
        const phase_overlay_base = align256(cur);
        var overlay_end = phase_overlay_base;

        // 2a. Sequence mixer sub-arena (GDN + QSA + MTP prefill KV-fill).
        //     `qkvz_off` and `qkv_conv_off` stay disjoint from each other and from `qsa_*`.
        var seq_cur = phase_overlay_base;
        const c_gdn: u64 = ((c + 15) / 16) * 16;
        s.qkvz_off = alloc(&seq_cur, c_gdn * GDN_QKVZ_ELEMS * 4);
        s.qkv_conv_off = alloc(&seq_cur, c_gdn * GDN_CONV_CH * 4);
        const seq_tail_base = align256(seq_cur);
        var gdn_tail = seq_tail_base;
        s.ba_off = alloc(&gdn_tail, c * 64 * 4);
        s.gdn_qk_rows_off = alloc(&gdn_tail, 32 * 16384);
        var qsa_tail = seq_tail_base;
        s.qsa_q_off = alloc(&qsa_tail, c * 4096 * 4);
        s.qsa_gate_off = alloc(&qsa_tail, c * 4096 * 4);
        s.qsa_k_off = alloc(&qsa_tail, c * 512 * 4);
        s.qsa_v_off = alloc(&qsa_tail, c * 512 * 4);
        s.qsa_iqk_off = alloc(&qsa_tail, c * 640 * 4);
        s.qsa_iq_off = alloc(&qsa_tail, c * 512 * 4);
        s.qsa_scores_off = alloc(&qsa_tail, @min(c, 512) * @as(u64, score_stride) * 4);
        s.qsa_topk_off = alloc(&qsa_tail, c * 1024 * 4);
        s.qsa_part_o_off = alloc(&qsa_tail, 8 * 16 * QSA_SPLIT_CHUNKS * 256 * 4);
        s.qsa_part_ml_off = alloc(&qsa_tail, 8 * 4224 + 256);
        overlay_end = @max(overlay_end, @max(gdn_tail, qsa_tail));

        // 2b. PLE sub-arena: `ple_key_off` is dead after `hc_norm(ple_key -> ple_normed)`,
        //     strictly before `ple_gate` writes `ple_gated_off`, so they safely alias.
        var ple_cur = phase_overlay_base;
        s.ple_key_off = alloc(&ple_cur, c * HC_DIM * 4);
        s.ple_gated_off = s.ple_key_off;
        s.ple_val_off = alloc(&ple_cur, c * H * 4);
        s.ple_normed_off = alloc(&ple_cur, c * HC_DIM * 4);
        s.ple_query_n_off = alloc(&ple_cur, c * HC_DIM * 4);
        overlay_end = @max(overlay_end, ple_cur);

        // 2c. MoE + Shared Expert sub-arena: `moe_gu_off` is dead after `swiglu_fwht` finishes,
        //     strictly before `moe_dn` writes `moe_ypair_off`, so they safely share one union slot.
        var moe_cur = phase_overlay_base;
        s.moe_logits_off = alloc(&moe_cur, c * MOE_E * 4);
        s.moe_ids_off = alloc(&moe_cur, c * MOE_TOPK * 4);
        s.moe_w_off = alloc(&moe_cur, c * MOE_TOPK * 4);
        s.moe_einfo_off = alloc(&moe_cur, EINFO_BYTES);
        s.moe_tile_cnt_off = alloc(&moe_cur, 256);
        s.moe_tiles_off = alloc(&moe_cur, (MOE_E + (c * MOE_TOPK) / 16 + 1) * 16);
        s.moe_slot_tok_off = alloc(&moe_cur, c * MOE_TOPK * 4);
        s.moe_slot_w_off = alloc(&moe_cur, c * MOE_TOPK * 4);
        s.moe_tok_slot_off = alloc(&moe_cur, c * MOE_TOPK * 4);
        s.moe_mid_rot_off = alloc(&moe_cur, @max(c * MOE_TOPK * MOE_INTER, 8 * MOE_TOPK * MOE_INTER * 4));
        s.moe_mid_s_off = alloc(&moe_cur, c * MOE_TOPK * (MOE_INTER / 256) * 4);
        s.shexp_gu_off = alloc(&moe_cur, c * (2 * MOE_INTER) * 4);
        s.shexp_out_off = alloc(&moe_cur, c * H * 4);
        s.shexp_gate_off = alloc(&moe_cur, c * 4 * 4);
        const moe_union_bytes = @max(c * MOE_TOPK * (2 * MOE_INTER) * 4, c * MOE_TOPK * H * 4);
        s.moe_gu_off = alloc(&moe_cur, moe_union_bytes);
        s.moe_ypair_off = s.moe_gu_off;
        overlay_end = @max(overlay_end, moe_cur);

        s.phase_overlay_base = phase_overlay_base;
        s.phase_overlay_end = align256(overlay_end);
        s.total_bytes = s.phase_overlay_end;
        return s;
    }
};

pub const SlotState = struct {
    pos: u32 = 0,
    active: bool = false,
    verify_len: u32 = 0,
    verify_base_pos: u32 = 0,
    gdn_ring_idx: u32 = 0,
    ple_prev_tokens: [2]u32 = .{ 0, 0 },
    ple_verify_prev: [5][2]u32 = @splat(.{ 0, 0 }),
    kv_base_off: u64 = 0,
    qsa_ik_base_off: u64 = 0,
    qsa_idx_base_off: u64 = 0,
    gdn_state_base_off: u64 = 0,
    gdn_ckpt_base_off: u64 = 0,
    conv_state_base_off: u64 = 0,
    conv_ckpt_base_off: u64 = 0,
    ple_state_base_off: u64 = 0,
    ple_ckpt_base_off: u64 = 0,
    mtp_h_off: u64 = 0,
    mtp_h_tmp_off: u64 = 0,
    mtp_h_verify_off: u64 = 0,
    mtp_h_valid: bool = false,
    mtp_h_pos: u32 = 0,
    mtp_observe_enabled: bool = true,
};

fn hintFormABytes(comptime num_ptrs: u32, comptime ParamsT: type) u32 {
    return num_ptrs * 8 + @as(u32, @intCast(@sizeOf(ParamsT)));
}

const HINT_COMMON_HSACO_ABI = [_]rdna_hsaco_abi.KernelAbiExpectation{
    // FWHT-256 rot/quant/aux
    .{ .name = "qs_fmt_hint_fwht256_quant_i8_w4", .expected_visible_kernarg_bytes = hintFormABytes(3, QsHintRotParams) },
    .{ .name = "qs_fmt_hint_swiglu_fwht256_quant_i8_w4", .expected_visible_kernarg_bytes = hintFormABytes(3, QsHintRotParams) },
    .{ .name = "qs_fmt_hint_swiglu_fwht256_quant_i8_w1", .expected_visible_kernarg_bytes = hintFormABytes(3, QsHintRotParams) },
    .{ .name = "qs_fmt_hint_scale_silu_fwht256_quant_i8", .expected_visible_kernarg_bytes = hintFormABytes(3, QsHintRotParams) },
    .{ .name = "qs_fmt_hint_gdn_norm_gate_fwht256_q8", .expected_visible_kernarg_bytes = hintFormABytes(5, QsHintGdnNormGateParams) },
    .{ .name = "qs_fmt_hint_hc_comb_norm_inj_f32", .expected_visible_kernarg_bytes = hintFormABytes(7, QsHintHcCombNormParams) },
    .{ .name = "qs_fmt_hint_hc_comb_norm_fwht256_inj_q8", .expected_visible_kernarg_bytes = hintFormABytes(11, QsHintHcCombNormParams) },
    .{ .name = "qs_fmt_hint_hc_comb_moe16_norm_fwht256_inj_q8", .expected_visible_kernarg_bytes = hintFormABytes(12, QsHintHcCombNormParams) },
    .{ .name = "qs_fmt_hint_hc_comb_moe16_norm_inj_f32", .expected_visible_kernarg_bytes = hintFormABytes(8, QsHintHcCombNormParams) },
    .{ .name = "qs_fmt_hint_mtp_eh_add_f32", .expected_visible_kernarg_bytes = hintFormABytes(3, QsHintMtpEhAddParams) },
    .{ .name = "qs_fmt_hint_embed_bf16_idx_f32", .expected_visible_kernarg_bytes = hintFormABytes(3, QsHintEmbedIdxParams) },
    .{ .name = "qs_fmt_hint_inject_f32", .expected_visible_kernarg_bytes = hintFormABytes(3, QsHintGemmF32Params) },
    .{ .name = "qs_fmt_hint_gemm_bf16_tall", .expected_visible_kernarg_bytes = hintFormABytes(3, QsHintGemmF32Params) },
    // Dense W8A8 GEMV + HC up-mix + LM-head argmax + S4 draft LM-head
    .{ .name = "qs_rdna_hint_gemv_q8_b4_m1", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintGemvParams) },
    .{ .name = "qs_rdna_hint_gemv_q8_b5_m1", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintGemvParams) },
    .{ .name = "qs_rdna_hint_gemv_q8_b6_m1", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintGemvParams) },
    .{ .name = "qs_rdna_hint_gemv_q8_b8_m1", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintGemvParams) },
    .{ .name = "qs_rdna_hint_gemv_q8_b4_f32", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintGemvParams) },
    .{ .name = "qs_rdna_hint_gemv_q8_b5_f32", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintGemvParams) },
    .{ .name = "qs_rdna_hint_gemv_q8_b6_f32", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintGemvParams) },
    .{ .name = "qs_rdna_hint_gemv_q8_b8_f32", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintGemvParams) },
    .{ .name = "qs_rdna_hint_gemv_q8_b4_k64", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintGemvParams) },
    .{ .name = "qs_rdna_hint_gemv_q8_b5_k64", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintGemvParams) },
    .{ .name = "qs_rdna_hint_gemv_q8_b6_k64", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintGemvParams) },
    .{ .name = "qs_rdna_hint_gemv_q8_b8_k64", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintGemvParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_q8_b4_m1", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_q8_b5_m1", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_q8_b6_m1", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_q8_b8_m1", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_q8_b4_m4", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_q8_b5_m4", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_q8_b6_m4", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_q8_b8_m4", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_q8_b4_f32", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_q8_b5_f32", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_q8_b6_f32", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_q8_b8_f32", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_pack_lmh_s4", .expected_visible_kernarg_bytes = hintFormABytes(4, QsRdnaHintLmhS4Params) },
    .{ .name = "qs_rdna_hint_pack_lmh_s4_b4", .expected_visible_kernarg_bytes = hintFormABytes(5, QsRdnaHintLmhS4Params) },
    .{ .name = "qs_rdna_hint_pack_lmh_s4_b5", .expected_visible_kernarg_bytes = hintFormABytes(5, QsRdnaHintLmhS4Params) },
    .{ .name = "qs_rdna_hint_pack_lmh_s4_b6", .expected_visible_kernarg_bytes = hintFormABytes(5, QsRdnaHintLmhS4Params) },
    .{ .name = "qs_rdna_hint_lmh_draft_s4_argmax_m1", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintLmhArgmaxParams) },
    .{ .name = "qs_rdna_hint_lmhead_argmax_b4", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintLmhArgmaxParams) },
    .{ .name = "qs_rdna_hint_lmhead_argmax_b5", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintLmhArgmaxParams) },
    .{ .name = "qs_rdna_hint_lmhead_argmax_b6", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintLmhArgmaxParams) },
    .{ .name = "qs_rdna_hint_lmhead_argmax_b8", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintLmhArgmaxParams) },
    .{ .name = "qs_rdna_hint_lmhead_argmax_reduce", .expected_visible_kernarg_bytes = hintFormABytes(4, QsRdnaHintLmhArgmaxParams) },
    // Dense INT8 WMMA + HC up-mix WMMA
    .{ .name = "qs_rdna_hint_gemm_wmma_b4_i8", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintWmmaParams) },
    .{ .name = "qs_rdna_hint_gemm_wmma_b5_i8", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintWmmaParams) },
    .{ .name = "qs_rdna_hint_gemm_wmma_b6_i8", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintWmmaParams) },
    .{ .name = "qs_rdna_hint_gemm_wmma_b8_i8", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintWmmaParams) },
    .{ .name = "qs_rdna_hint_gemm_wmma_b4_i8_t128", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintWmmaParams) },
    .{ .name = "qs_rdna_hint_gemm_wmma_b5_i8_t128", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintWmmaParams) },
    .{ .name = "qs_rdna_hint_gemm_wmma_b6_i8_t128", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintWmmaParams) },
    .{ .name = "qs_rdna_hint_gemm_wmma_b8_i8_t128", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintWmmaParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_b4_i8", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_b5_i8", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_b6_i8", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_b8_i8", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_rn_b4_i8", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_rn_b5_i8", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_rn_b6_i8", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintHcUpMixParams) },
    .{ .name = "qs_rdna_hint_hc_up_mix_rn_b8_i8", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintHcUpMixParams) },
    // MoE decode W8A8
    .{ .name = "qs_rdna_hint_moe_gu_q8_b2_k64", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_gu_q8_b3_k64", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_gu_q8_b4_k64", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_gu_q8_b5_k64", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_gu_q8_b6_k64", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_gu_q8_b8_k64", .expected_visible_kernarg_bytes = hintFormABytes(7, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_gu_dedup_q8_b2_r4", .expected_visible_kernarg_bytes = hintFormABytes(10, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_gu_dedup_q8_b3_r4", .expected_visible_kernarg_bytes = hintFormABytes(10, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_gu_dedup_q8_b4_r4", .expected_visible_kernarg_bytes = hintFormABytes(10, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_gu_dedup_q8_b5_r4", .expected_visible_kernarg_bytes = hintFormABytes(10, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_gu_dedup_q8_b6_r4", .expected_visible_kernarg_bytes = hintFormABytes(10, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_gu_dedup_q8_b8_r4", .expected_visible_kernarg_bytes = hintFormABytes(10, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_dn_q8_b2_w1", .expected_visible_kernarg_bytes = hintFormABytes(8, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_dn_q8_b3_w1", .expected_visible_kernarg_bytes = hintFormABytes(8, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_dn_q8_b4_w1", .expected_visible_kernarg_bytes = hintFormABytes(8, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_dn_q8_b5_w1", .expected_visible_kernarg_bytes = hintFormABytes(8, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_dn_q8_b6_w1", .expected_visible_kernarg_bytes = hintFormABytes(8, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_dn_q8_b8_w1", .expected_visible_kernarg_bytes = hintFormABytes(8, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_dn_dedup_q8_b2_k32", .expected_visible_kernarg_bytes = hintFormABytes(11, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_dn_dedup_q8_b3_k32", .expected_visible_kernarg_bytes = hintFormABytes(11, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_dn_dedup_q8_b4_k32", .expected_visible_kernarg_bytes = hintFormABytes(11, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_dn_dedup_q8_b5_k32", .expected_visible_kernarg_bytes = hintFormABytes(11, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_dn_dedup_q8_b6_k32", .expected_visible_kernarg_bytes = hintFormABytes(11, QsRdnaHintMoeDecParams) },
    .{ .name = "qs_rdna_hint_moe_dn_dedup_q8_b8_k32", .expected_visible_kernarg_bytes = hintFormABytes(11, QsRdnaHintMoeDecParams) },
    // MoE grouped INT8 WMMA
    .{ .name = "qs_rdna_hint_moe_tiles", .expected_visible_kernarg_bytes = hintFormABytes(3, QsRdnaHintMoeTilesParams) },
    .{ .name = "qs_rdna_hint_moe_group_any", .expected_visible_kernarg_bytes = hintFormABytes(6, QsRdnaHintMoeGroupAnyParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b2_i8_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b3_i8_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b4_i8_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b5_i8_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b6_i8_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b8_i8_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b2_i8_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b3_i8_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b4_i8_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b5_i8_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b6_i8_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b8_i8_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b4_i8_t32_k256", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b2_i8_t64_n128_k128", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b3_i8_t64_n128_k128", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b4_i8_t64_n128_k128", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b5_i8_t64_n128_k128", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b6_i8_t64_n128_k128", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b8_i8_t64_n128_k128", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b2_y16_t64_n128_k128", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b3_y16_t64_n128_k128", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b4_y16_t64_n128_k128", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b5_y16_t64_n128_k128", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b6_y16_t64_n128_k128", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b8_y16_t64_n128_k128", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b4_i8_t128_n128_k64", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b8_i8_t128_n128_k64", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b6_y16_t128_n128_k64", .expected_visible_kernarg_bytes = hintFormABytes(9, QsRdnaHintMoeWmmaParams) },
    // HF GDN Form B
    .{ .name = "pf_gdn_scan_hf", .expected_visible_kernarg_bytes = 72 },
    .{ .name = "k_delta128_cb_hf", .expected_visible_kernarg_bytes = 128 },
    .{ .name = "k_delta128_b4_fast_hf", .expected_visible_kernarg_bytes = 96 },
};

const HINT_GFX1151_ONLY_HSACO_ABI = [_]rdna_hsaco_abi.KernelAbiExpectation{
    .{ .name = "pf_gdn_scan_h_hf_f32", .expected_visible_kernarg_bytes = 96 },
    .{ .name = "pf_gemm_bf16_ba_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "qs_rdna_hint_gemm_wmma_b4_i8_w256", .expected_visible_kernarg_bytes = 72 },
    .{ .name = "qs_rdna_hint_gemm_wmma_b5_i8_w256", .expected_visible_kernarg_bytes = 72 },
    .{ .name = "qs_rdna_hint_gemm_wmma_b6_i8_w256", .expected_visible_kernarg_bytes = 72 },
    .{ .name = "qs_rdna_hint_gemm_wmma_b8_i8_w256", .expected_visible_kernarg_bytes = 72 },
    .{ .name = "qs_rdna_hint_gemm_wmma_b4_i8_n256", .expected_visible_kernarg_bytes = 72 },
    .{ .name = "qs_rdna_hint_gemm_wmma_b5_i8_n256", .expected_visible_kernarg_bytes = 72 },
    .{ .name = "qs_rdna_hint_gemm_wmma_b6_i8_n256", .expected_visible_kernarg_bytes = 72 },
    .{ .name = "qs_rdna_hint_gemm_wmma_b8_i8_n256", .expected_visible_kernarg_bytes = 72 },
    .{ .name = "qs_rdna_hint_hc_up_mix_rn_b4_i8_w256", .expected_visible_kernarg_bytes = 80 },
    .{ .name = "qs_rdna_hint_hc_up_mix_rn_b5_i8_w256", .expected_visible_kernarg_bytes = 80 },
    .{ .name = "qs_rdna_hint_hc_up_mix_rn_b6_i8_w256", .expected_visible_kernarg_bytes = 80 },
    .{ .name = "qs_rdna_hint_hc_up_mix_rn_b8_i8_w256", .expected_visible_kernarg_bytes = 80 },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b2_i8_w256", .expected_visible_kernarg_bytes = 88 },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b3_i8_w256", .expected_visible_kernarg_bytes = 88 },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b4_i8_w256", .expected_visible_kernarg_bytes = 88 },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b5_i8_w256", .expected_visible_kernarg_bytes = 88 },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b6_i8_w256", .expected_visible_kernarg_bytes = 88 },
    .{ .name = "qs_rdna_hint_moe_gu_wmma_b8_i8_w256", .expected_visible_kernarg_bytes = 88 },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b2_y16_w256", .expected_visible_kernarg_bytes = 88 },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b3_y16_w256", .expected_visible_kernarg_bytes = 88 },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b4_y16_w256", .expected_visible_kernarg_bytes = 88 },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b5_y16_w256", .expected_visible_kernarg_bytes = 88 },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b6_y16_w256", .expected_visible_kernarg_bytes = 88 },
    .{ .name = "qs_rdna_hint_moe_dn_wmma_b8_y16_w256", .expected_visible_kernarg_bytes = 88 },
};

const HINT_GFX1151_HSACO_ABI = HINT_COMMON_HSACO_ABI ++ HINT_GFX1151_ONLY_HSACO_ABI;

pub fn requiredHintHsacoAbiForArch(arch: RdnaArch) []const rdna_hsaco_abi.KernelAbiExpectation {
    return switch (arch) {
        .gfx1151 => &HINT_GFX1151_HSACO_ABI,
        .gfx1201 => &HINT_COMMON_HSACO_ABI,
    };
}

/// Single owner of the HSACO kernarg ABI verification run by `RdnaHintExecutor.init` (#538):
/// verifies BOTH the shared RDNA kernels (`rdna_exec.requiredHsacoAbiForArch(arch)`) and
/// the HINT-specific kernels (`requiredHintHsacoAbiForArch(arch)`), in that order.
pub fn verifyHintHsacoKernargAbi(
    allocator: Allocator,
    loaded: *const rdna_exec.LoadedHsaco,
    arch: RdnaArch,
    refusal: ?*model_weights.Refusal,
) rdna_exec.RdnaExecutorError!void {
    try rdna_exec.verifyHsacoKernargAbi(allocator, loaded, rdna_exec.requiredHsacoAbiForArch(arch), refusal);
    try rdna_exec.verifyHsacoKernargAbi(allocator, loaded, requiredHintHsacoAbiForArch(arch), refusal);
}

pub const RdnaHintExecutorError = rdna_hint_weights.LoadError || rdna_exec.RdnaExecutorError || op_contract.Error || ple_storage.ResolveModeError || error{
    PleDiskReadFailed,
    PleRowOutOfBounds,
    PleRowWidthMismatch,
};

/// Single-owner fixed-capacity pipeline container so `RdnaHintExecutor.init` has one `errdefer`
/// covering every compiled pipeline and `deinit` frees every pipeline in one loop without leaks.
pub fn PipelineBagImpl(comptime PipeT: type) type {
    return struct {
        const Self = @This();
        pub const MAX_PIPELINES: usize = 128;

        items: [MAX_PIPELINES]PipeT = undefined,
        len: usize = 0,

        pub fn add(self: *Self, p: PipeT) PipeT {
            std.debug.assert(self.len < MAX_PIPELINES);
            self.items[self.len] = p;
            self.len += 1;
            return p;
        }

        pub fn deinit(self: *Self) void {
            for (self.items[0..self.len]) |*p| p.deinit();
            self.len = 0;
        }
    };
}

pub const PipelineBag = PipelineBagImpl(qs.Pipeline);

pub const RdnaHintExecutor = struct {
    allocator: Allocator,
    ctx: qs.Context,
    arch: RdnaArch,
    cfg: config.Config,
    weights: rdna_hint_weights.RdnaHintWeights,
    state_arena: qs.Arena,
    scratch_arena: qs.Arena,
    embed64k_arena: ?qs.Arena = null,
    embed64k_rows: u32 = 0,
    lmh_draft_s4_arena: ?qs.Arena = null,
    lmh_draft_s4_s_off: u64 = 0,
    lmh_draft_s4_rows: u32 = 0,
    slot_layout: rdna_plan.RdnaSlotLayout,
    scratch: HintScratchLayout,
    state_zero_row_off: u64,
    context_window: u32,
    prefill_chunk: u32,
    slots: []SlotState,
    ple_ngram: ?ple_hash.NgramHash,
    ple_mode: ple_storage.PleMode = .cached,
    suppress_mask: ?[]const bool,
    last_draft_suppressed_rows: u32 = 0,
    last_verify_suppressed_rows: u32 = 0,
    memory: memory_plan.MemoryPlan,

    // Single owner of every compiled pipeline handle (freed in one `deinit` / one `errdefer`).
    owned_pipelines: PipelineBag = .{},

    // Compiled pipelines (strictly launched kernels for `(arch, trunk_bits, expert_bits)`)
    p_fwht_q8: qs.Pipeline,
    p_swiglu_fwht_q8: qs.Pipeline,
    p_swiglu_fwht_q8_w1: qs.Pipeline,
    p_scalesilu_fwht_q8: qs.Pipeline,
    p_gdn_norm_fwht_q8: qs.Pipeline,
    p_hc_comb_inj_f32: qs.Pipeline,
    p_hc_comb_fwht_inj_q8: qs.Pipeline,
    p_hc_comb_moe16_fwht_inj_q8: qs.Pipeline,
    p_hc_comb_moe16_inj_f32: qs.Pipeline,
    p_hc_up_mix_wmma: qs.Pipeline,
    p_hc_up_mix_rn_wmma: qs.Pipeline,
    p_hc_up_mix_q8_m1: qs.Pipeline,
    p_hc_up_mix_q8_m4: qs.Pipeline,
    p_hc_up_mix_q8: qs.Pipeline,
    p_dense_gemv_q8: qs.Pipeline,
    p_dense_gemv_q8_m1: qs.Pipeline,
    p_dense_gemv_q8_k64: qs.Pipeline,
    p_dense_wmma_64: ?qs.Pipeline,
    p_dense_wmma_128: ?qs.Pipeline,
    p_lmhead_argmax: qs.Pipeline,
    p_lmhead_argmax_reduce: qs.Pipeline,
    p_moe_dec_gu_q8_k64: qs.Pipeline,
    p_moe_dec_gu_dedup_q8_r4: qs.Pipeline,
    p_moe_dec_dn_q8_w1: qs.Pipeline,
    p_moe_dec_dn_dedup_q8_k32: qs.Pipeline,
    p_lmh_draft_s4_argmax_m1: qs.Pipeline,
    p_moe_tiles: qs.Pipeline,
    p_moe_wmma_gu_16: ?qs.Pipeline,
    p_moe_wmma_dn_16: ?qs.Pipeline,
    p_moe_wmma_gu_32: ?qs.Pipeline,
    p_moe_wmma_gu_64_n128: ?qs.Pipeline,
    p_moe_wmma_dn_64_n128_y16: ?qs.Pipeline,
    p_moe_wmma_gu_128_n128: ?qs.Pipeline,
    p_moe_wmma_dn_128_n128_y16: ?qs.Pipeline,
    p_dense_wmma_128_w256: ?qs.Pipeline,
    p_mtp_dense_wmma_128_w256: ?qs.Pipeline,
    p_dense_wmma_n256: ?qs.Pipeline,
    p_mtp_dense_wmma_n256: ?qs.Pipeline,
    p_hc_up_mix_rn_w256: ?qs.Pipeline,
    p_mtp_hc_up_mix_rn_w256: ?qs.Pipeline,
    p_pf_gemm_bf16_ba: ?qs.Pipeline,
    p_moe_wmma_gu_128_w256: ?qs.Pipeline,
    p_moe_wmma_dn_128_y16_w256: ?qs.Pipeline,
    p_gdn_scan_h_hf_f32: ?qs.Pipeline,
    p_pf_moe_group_c2048: ?qs.Pipeline,
    p_pf_moe_topk: ?qs.Pipeline,
    p_pf_misc_rowdot: ?qs.Pipeline,
    p_moe_group_any: qs.Pipeline,
    p_mtp_eh_add: qs.Pipeline,
    p_embed_bf16_idx: qs.Pipeline,
    p_inject_f32: qs.Pipeline,
    p_gemm_bf16_tall: qs.Pipeline,
    p_gemv_bf16_fast: qs.Pipeline,
    p_gemv_bf16_b8_fast: qs.Pipeline,
    p_router_dedup_b8: qs.Pipeline,
    // MTP-specific HINT8 pipelines (mtp.* weights are always pure HINT8 even on HINT4/5/6 packs!)
    p_mtp_dense_gemv_q8: qs.Pipeline,
    p_mtp_dense_gemv_q8_m1: qs.Pipeline,
    p_mtp_dense_gemv_q8_k64: qs.Pipeline,
    p_mtp_dense_wmma_64: ?qs.Pipeline,
    p_mtp_dense_wmma_128: ?qs.Pipeline,
    p_mtp_hc_up_mix_wmma: qs.Pipeline,
    p_mtp_hc_up_mix_rn_wmma: qs.Pipeline,
    p_mtp_hc_up_mix_q8_m1: qs.Pipeline,
    p_mtp_hc_up_mix_q8_m4: qs.Pipeline,
    p_mtp_hc_up_mix_q8: qs.Pipeline,
    p_mtp_moe_dec_gu_q8_k64: qs.Pipeline,
    p_mtp_moe_dec_dn_q8_w1: qs.Pipeline,
    // Lifted pipelines
    p_init_hc: qs.Pipeline,
    p_hc_norm: qs.Pipeline,
    p_rmsnorm: qs.Pipeline,
    p_conv4_silu: qs.Pipeline,
    p_pf_conv_c: qs.Pipeline,
    p_ple_gate: qs.Pipeline,
    p_ple_conv_add: qs.Pipeline,
    p_pf_ple_conv: qs.Pipeline,
    p_qsa_qk_rope: qs.Pipeline,
    p_qsa_iprep: qs.Pipeline,
    p_qsa_pool: qs.Pipeline,
    p_qsa_score: qs.Pipeline,
    p_qsa_topk: qs.Pipeline,
    p_qsa_attn_dec: qs.Pipeline,
    p_qsa_combine: qs.Pipeline,
    p_qsa_attn_pf: qs.Pipeline,
    p_gdn_scan: qs.Pipeline,
    p_gdn_cb_hf: qs.Pipeline,
    p_gdn_b4_hf: qs.Pipeline,
    p_moe_router: qs.Pipeline,
    p_moe_group: qs.Pipeline,
    p_moe_combine: qs.Pipeline,
    p_pf_router: qs.Pipeline,
    p_rowdot: qs.Pipeline,
    p_copy_strided: qs.Pipeline,
    p_samp_topk: qs.Pipeline,
    p_argmax: qs.Pipeline,

    // Host staging buffers + lookahead overlap state
    emb_stage_buf: []f32,
    ple_bf16_buf: []u16,
    ple_f32_buf: []f32,
    staged_next_slot: ?u32 = null,
    staged_next_pos: u32 = 0,
    staged_next_len: usize = 0,
    logits_buf: []f32,
    samp_host_buf: []u32,
    round_ladder: ?spec_decode.quickdraft.RoundLadder = null,
    startup_tag_buf: [64]u8 = @splat(0),
    startup_tag_len: usize = 0,
    last_receipt: rdna_exec.StepReceipt = .{},
    prompt_logits_sink: ?PromptLogitsSink = null,

    /// Single-owner GPU & MemoryPlan byte calculation shared identically by `planLoadBytes` and `init` (N5).
    pub const HintExecBytePlan = struct {
        resolved_chunk: u32,
        slot_layout: rdna_plan.RdnaSlotLayout,
        state_zero_off: u64,
        state_total: u64,
        scratch: HintScratchLayout,
        base_gpu_need: u64,
        embed64k_rows: u32,
        embed64k_bytes: u64,
        lmh_draft_s4_rows: u32,
        lmh_draft_s4_q_bytes: u64,
        lmh_draft_s4_bytes: u64,
        resolved_ple_mode: ple_storage.PleMode,
        policy_choice: load_policy.Choice,
        ple_mem_bytes: u64,
        host_ram_bytes: u64 = 0,
        memory: memory_plan.MemoryPlan,
    };

    extern "c" fn sysconf(name: c_int) c_long;

    fn probeHostRamBytes() u64 {
        if (@import("builtin").os.tag != .linux) return 0;
        const _SC_PAGESIZE: c_int = 30;
        const _SC_PHYS_PAGES: c_int = 85;
        const page_size = sysconf(_SC_PAGESIZE);
        const phys_pages = sysconf(_SC_PHYS_PAGES);
        if (page_size <= 0 or phys_pages <= 0) return 0;
        return @as(u64, @intCast(page_size)) * @as(u64, @intCast(phys_pages));
    }

    pub fn computeExecBytePlan(
        chip: rdna_plan.TargetChip,
        cfg: config.Config,
        w_plan: rdna_hint_weights.HintPlanSummary,
        ple_mode_opt: ple_storage.PleModeOption,
        context_window: u32,
        prefill_chunk_opt: ?u32,
        max_concurrent: u32,
        memory_budget: u64,
        dev_vram: u64,
        refusal: ?*model_weights.Refusal,
    ) RdnaHintExecutorError!HintExecBytePlan {
        return computeExecBytePlanWithHostRam(
            chip,
            cfg,
            w_plan,
            ple_mode_opt,
            context_window,
            prefill_chunk_opt,
            max_concurrent,
            memory_budget,
            dev_vram,
            if (chip == .gfx1151) 0 else probeHostRamBytes(),
            refusal,
        );
    }

    pub fn computeExecBytePlanWithHostRam(
        chip: rdna_plan.TargetChip,
        cfg: config.Config,
        w_plan: rdna_hint_weights.HintPlanSummary,
        ple_mode_opt: ple_storage.PleModeOption,
        context_window: u32,
        prefill_chunk_opt: ?u32,
        max_concurrent: u32,
        memory_budget: u64,
        dev_vram: u64,
        host_ram_bytes: u64,
        refusal: ?*model_weights.Refusal,
    ) RdnaHintExecutorError!HintExecBytePlan {
        const can_resident = w_plan.has_ple and w_plan.ple_resident_eligible and w_plan.ple_raw_bytes > 0;
        if (w_plan.has_ple and !w_plan.ple_resident_eligible and ple_mode_opt == .resident) {
            model_weights.Refusal.setOpt(
                refusal,
                "qwen4[rdna_hint]: ple_mode=resident is unsupported for q4_g32 PLE tables; use ple_mode=cached or auto",
                .{},
            );
            return error.UnsupportedPleModeForRoute;
        }
        const eff_ple_opt: ple_storage.PleModeOption = if (w_plan.has_ple and !can_resident) .cached else ple_mode_opt;

        const limit = load_policy.MemoryLimit.of(memory_budget, dev_vram);
        const eff_budget = limit.bytes;
        const max_chunk = hint_policy.maxHintPrefillChunk(chip);
        const slot_layout = rdna_plan.computeRdnaSlotLayoutForChipEx(chip, cfg, context_window, false);
        const state_zero_off = align256(slot_layout.total_bytes * @as(u64, max_concurrent));
        const state_total = align256(state_zero_off + 4096);
        const unified = (chip == .gfx1151);

        var cand_chunks: [hint_policy.HINT_PREFILL_CHUNKS_GFX1151.len]u32 = undefined;
        var n_cand: usize = 0;
        if (prefill_chunk_opt) |req| {
            if (req > 0) {
                cand_chunks[0] = @min(@max(req, 1), @min(max_chunk, context_window));
                n_cand = 1;
            }
        }
        if (n_cand == 0) {
            for (hint_policy.hintPrefillChunksForChip(chip)) |c| {
                if (c <= context_window) {
                    cand_chunks[n_cand] = c;
                    n_cand += 1;
                }
            }
            if (n_cand == 0) {
                cand_chunks[0] = @min(max_chunk, @max(context_window, 1));
                n_cand = 1;
            }
        }

        const optExtras = struct {
            fn compute(
                wp: rdna_hint_weights.HintPlanSummary,
                c_cfg: config.Config,
                sl: rdna_plan.RdnaSlotLayout,
                base_gpu: u64,
                budget: u64,
            ) struct { e64_rows: u32, e64_bytes: u64, s4_rows: u32, s4_q: u64, s4_bytes: u64 } {
                var e64_rows: u32 = 0;
                var e64_bytes: u64 = 0;
                if (wp.has_mtp and sl.mtp_attn_layers > 0) {
                    const rows: u32 = @min(c_cfg.vocab_size, LMH_DRAFT_ROWS);
                    const b: u64 = align256(@as(u64, rows) * @as(u64, H) * 2);
                    if (budget == 0 or base_gpu + b <= budget) {
                        e64_rows = rows;
                        e64_bytes = b;
                    }
                }
                var s4_rows: u32 = 0;
                var s4_q: u64 = 0;
                var s4_bytes: u64 = 0;
                if (wp.has_mtp and sl.mtp_attn_layers > 0 and c_cfg.hidden_size == H and
                    (wp.trunk_bits == 4 or wp.trunk_bits == 5 or wp.trunk_bits == 6 or wp.trunk_bits == 8))
                {
                    const rows: u32 = @min(c_cfg.vocab_size, LMH_DRAFT_ROWS);
                    const q_b: u64 = align256(@as(u64, rows) * @as(u64, H / 2));
                    const s_b: u64 = align256(@as(u64, H / 256) * @as(u64, rows) * 4);
                    const tot: u64 = q_b + s_b;
                    if (budget == 0 or base_gpu + e64_bytes + tot <= budget) {
                        s4_rows = rows;
                        s4_q = q_b;
                        s4_bytes = tot;
                    }
                }
                return .{ .e64_rows = e64_rows, .e64_bytes = e64_bytes, .s4_rows = s4_rows, .s4_q = s4_q, .s4_bytes = s4_bytes };
            }
        }.compute;

        var costs: [hint_policy.HINT_PREFILL_CHUNKS_GFX1151.len]load_policy.ChunkCost = undefined;
        for (cand_chunks[0..n_cand], 0..) |c, idx| {
            const sc = HintScratchLayout.compute(c, context_window, cfg.vocab_size);
            const base_gpu = w_plan.gpu_weight_bytes + state_total + sc.total_bytes;
            const ex = optExtras(w_plan, cfg, slot_layout, base_gpu, eff_budget);
            const gpu_total = base_gpu + ex.e64_bytes + ex.s4_bytes;
            const ple_res: u64 = if (can_resident) w_plan.ple_raw_bytes else w_plan.ple_cache_bytes;
            const ple_disk: u64 = if (w_plan.has_ple) w_plan.ple_cache_bytes else 0;
            costs[idx] = .{
                .chunk = c,
                .in_memory = if (unified)
                    .{ .gpu = gpu_total + ple_res }
                else
                    .{ .gpu = gpu_total, .host = ple_res },
                .on_disk = if (unified)
                    .{ .gpu = gpu_total + ple_disk }
                else
                    .{ .gpu = gpu_total, .host = ple_disk },
            };
        }

        const host_limit: ?load_policy.MemoryLimit = if (!unified and host_ram_bytes > 0)
            .{ .bytes = host_ram_bytes, .source = .host }
        else
            null;
        const policy_choice = load_policy.choose(.{
            .ple_mode = eff_ple_opt,
            .table_bytes = if (w_plan.has_ple) w_plan.ple_raw_bytes else 0,
            .chunks = costs[0..n_cand],
            .gpu_limit = limit,
            .host_limit = host_limit,
        });

        const resolved_chunk = policy_choice.chunk;
        const resolved_ple_mode: ple_storage.PleMode = if (can_resident) policy_choice.mode else .cached;
        const scratch = HintScratchLayout.compute(resolved_chunk, context_window, cfg.vocab_size);
        const base_gpu_need = w_plan.gpu_weight_bytes + state_total + scratch.total_bytes;
        const ex = optExtras(w_plan, cfg, slot_layout, base_gpu_need, eff_budget);

        var mem = try memory_plan.MemoryPlan.init(4096, unified);
        try mem.add(.weights, w_plan.gpu_weight_bytes + ex.e64_bytes + ex.s4_bytes);
        try mem.add(.slot_state, state_total);
        try mem.add(.scratch, scratch.total_bytes);
        var ple_mem_bytes: u64 = 0;
        if (w_plan.has_ple) {
            if (resolved_ple_mode == .resident and can_resident) {
                ple_mem_bytes = w_plan.ple_raw_bytes;
                // On unified APUs (gfx1151), resident host PLE shares the GPU budget (`.ple_table`);
                // on discrete GPUs (gfx1201), `PleResidentTable` lives strictly in host RAM (`.ple_cache`,
                // `.host_budget`), never consuming GPU VRAM `load_bytes`.
                try mem.add(if (unified) .ple_table else .ple_cache, ple_mem_bytes);
            } else {
                ple_mem_bytes = w_plan.ple_cache_bytes;
                try mem.add(.ple_cache, ple_mem_bytes);
            }
        }

        return .{
            .resolved_chunk = resolved_chunk,
            .slot_layout = slot_layout,
            .state_zero_off = state_zero_off,
            .state_total = state_total,
            .scratch = scratch,
            .base_gpu_need = base_gpu_need,
            .embed64k_rows = ex.e64_rows,
            .embed64k_bytes = ex.e64_bytes,
            .lmh_draft_s4_rows = ex.s4_rows,
            .lmh_draft_s4_q_bytes = ex.s4_q,
            .lmh_draft_s4_bytes = ex.s4_bytes,
            .resolved_ple_mode = resolved_ple_mode,
            .policy_choice = policy_choice,
            .ple_mem_bytes = ple_mem_bytes,
            .host_ram_bytes = host_ram_bytes,
            .memory = mem,
        };
    }

    fn formatSmallerPackHint(
        buf: []u8,
        current_weight_bytes: u64,
        non_weight_bytes: u64,
        ple_raw_bytes: u64,
        needed_bytes: u64,
        budget_bytes: u64,
    ) []const u8 {
        if (load_policy.suggestSmallerPack(
            &load_policy.RDNA_RECOMMENDED_PACKS,
            current_weight_bytes,
            non_weight_bytes,
            false,
            ple_raw_bytes,
            false,
            budget_bytes,
        )) |smaller| {
            return std.fmt.bufPrint(buf, "; try smaller pack {s} (qpk install -g --weight {s})", .{ smaller.name, smaller.name }) catch "";
        }
        if (needed_bytes >= (@as(u64, 10) << 30)) {
            return "; even the smallest pack (Qwen4-35B-A3B-HINT4-E2-P4) needs more memory";
        }
        return "";
    }

    pub fn checkBudgetFromPlan(
        plan: HintExecBytePlan,
        w_plan: rdna_hint_weights.HintPlanSummary,
        chip: rdna_plan.TargetChip,
        memory_budget: u64,
        dev_vram: u64,
        refusal: ?*model_weights.Refusal,
    ) RdnaHintExecutorError!void {
        const eff_budget = effectiveBudget(dev_vram, memory_budget);
        if (eff_budget > 0 and plan.base_gpu_need > eff_budget) {
            var hint_buf: [160]u8 = undefined;
            const hint = formatSmallerPackHint(
                &hint_buf,
                w_plan.gpu_weight_bytes,
                plan.base_gpu_need -| w_plan.gpu_weight_bytes,
                w_plan.ple_raw_bytes,
                plan.base_gpu_need,
                eff_budget,
            );
            model_weights.Refusal.setOpt(
                refusal,
                "HINT{d}-E{d} on {s} requires {d:.2} GiB GPU VRAM (weights={d:.2}, state={d:.2}, scratch={d:.2}) exceeding budget {d:.2} GiB{s}",
                .{
                    w_plan.trunk_bits,
                    w_plan.expert_bits,
                    @tagName(chip),
                    @as(f64, @floatFromInt(plan.base_gpu_need)) / (1024.0 * 1024.0 * 1024.0),
                    @as(f64, @floatFromInt(w_plan.gpu_weight_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    @as(f64, @floatFromInt(plan.state_total)) / (1024.0 * 1024.0 * 1024.0),
                    @as(f64, @floatFromInt(plan.scratch.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    @as(f64, @floatFromInt(eff_budget)) / (1024.0 * 1024.0 * 1024.0),
                    hint,
                },
            );
            return error.MemoryBudgetExceeded;
        }
        if (memory_budget > 0 and !plan.memory.fits(memory_budget)) {
            const needed_bytes = plan.memory.loadBytes();
            var hint_buf: [160]u8 = undefined;
            const hint = formatSmallerPackHint(
                &hint_buf,
                w_plan.gpu_weight_bytes,
                needed_bytes -| w_plan.gpu_weight_bytes,
                w_plan.ple_raw_bytes,
                needed_bytes,
                memory_budget,
            );
            model_weights.Refusal.setOpt(
                refusal,
                "memory budget exceeded for chunk={d}: needed={d} ({f}) > budget={d}{s}",
                .{ plan.resolved_chunk, needed_bytes, plan.memory, memory_budget, hint },
            );
            return error.MemoryBudgetExceeded;
        }
        if (chip != .gfx1151 and plan.resolved_ple_mode == .resident and w_plan.has_ple and w_plan.ple_raw_bytes > 0 and plan.host_ram_bytes > 0) {
            const needed_host = w_plan.ple_raw_bytes + load_policy.HOST_RESERVE_BYTES;
            if (needed_host > plan.host_ram_bytes) {
                model_weights.Refusal.setOpt(
                    refusal,
                    "qwen4[rdna_hint]: ple_mode=resident on discrete {s} requires {d:.2} GiB host RAM ({d:.2} GiB PLE table + {d:.2} GiB reserve) exceeding available host RAM {d:.2} GiB; use ple_mode=cached or ple_mode=auto",
                    .{
                        @tagName(chip),
                        @as(f64, @floatFromInt(needed_host)) / (1024.0 * 1024.0 * 1024.0),
                        @as(f64, @floatFromInt(w_plan.ple_raw_bytes)) / (1024.0 * 1024.0 * 1024.0),
                        @as(f64, @floatFromInt(load_policy.HOST_RESERVE_BYTES)) / (1024.0 * 1024.0 * 1024.0),
                        @as(f64, @floatFromInt(plan.host_ram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    },
                );
                return error.MemoryBudgetExceeded;
            }
        }
    }

    /// Single-owner effective VRAM budget shared by `planLoadBytes` (`cLoadBytes`) and `init` (`open`):
    /// uses the explicit `requested_budget` when non-zero, otherwise falls back to `dev_vram` (0 = unlimited).
    pub fn effectiveBudget(dev_vram: u64, requested_budget: u64) u64 {
        return load_policy.MemoryLimit.of(requested_budget, dev_vram).bytes;
    }

    /// Single-owner load-bytes & chunk planner used by `vtable.cLoadBytes` and `vtable.openInternal`:
    /// delegates directly to `load_policy.choose` via `computeExecBytePlan` so `load_bytes` and `open`
    /// agree byte-for-byte on `prefill_chunk`, `ple_mode`, and total memory.
    pub fn planLoadChoice(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk_opt: ?u32,
        max_concurrent: u32,
        memory_budget: u64,
        refusal: ?*model_weights.Refusal,
    ) RdnaHintExecutorError!struct { load_bytes: u64, chunk: u32, ple_mode: ple_storage.PleMode } {
        if (!rdna_plan.isSupportedGeometry(cfg)) {
            var why: [160]u8 = undefined;
            model_weights.Refusal.setOpt(refusal, "{s}", .{rdna_plan.unsupportedValue(cfg, &why)});
            return error.InvalidLayerGeometry;
        }
        const dev_info = rdna_exec.RdnaExecutor.probeHostDevice(allocator);
        const ple_cache_mb = ple_cache_mb_opt orelse ple_storage.DEFAULT_PLE_CACHE_MB;
        const w_plan = try rdna_hint_weights.planWeights(allocator, model_dir, cfg, ple_cache_mb, refusal);
        const plan = try computeExecBytePlan(dev_info.chip, cfg, w_plan, ple_mode_opt, context_window, prefill_chunk_opt, max_concurrent, memory_budget, dev_info.device_limit, refusal);
        try checkBudgetFromPlan(plan, w_plan, dev_info.chip, memory_budget, dev_info.device_limit, refusal);
        return .{
            .load_bytes = plan.memory.loadBytes(),
            .chunk = plan.resolved_chunk,
            .ple_mode = plan.resolved_ple_mode,
        };
    }

    pub fn planLoadBytes(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk_opt: ?u32,
        max_concurrent: u32,
        memory_budget: u64,
        refusal: ?*model_weights.Refusal,
    ) RdnaHintExecutorError!u64 {
        return (try planLoadChoice(allocator, model_dir, cfg, ple_mode_opt, ple_cache_mb_opt, context_window, prefill_chunk_opt, max_concurrent, memory_budget, refusal)).load_bytes;
    }

    pub fn init(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        ple_ngram_in: ?ple_hash.NgramHash,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
        context_window: u32,
        prefill_chunk_opt: ?u32,
        max_concurrent: u32,
        memory_budget: u64,
        suppress_mask: ?[]const bool,
        refusal: ?*model_weights.Refusal,
    ) RdnaHintExecutorError!RdnaHintExecutor {
        if (!rdna_plan.isSupportedGeometry(cfg)) {
            var why: [160]u8 = undefined;
            model_weights.Refusal.setOpt(refusal, "{s}", .{rdna_plan.unsupportedValue(cfg, &why)});
            return error.InvalidLayerGeometry;
        }

        var ctx = try gpu_device.openRdnaContextDetailed(allocator, refusal);
        errdefer ctx.deinit();

        var arch_buf: [64]u8 = @splat(0);
        const arch = RdnaArch.fromArchName(ctx.dev.archName(&arch_buf)) orelse return error.UnsupportedTargetChip;
        const chip = arch.toTargetChip();
        const ple_cache_mb = ple_cache_mb_opt orelse ple_storage.DEFAULT_PLE_CACHE_MB;

        // Resolve HSACO via the single shared RDNA loader (sibling > embedded > model_pack via ModelPack)
        // and verify kernarg ABI sizes for all shared + HINT kernels BEFORE allocating weights (#538).
        var pack = pack_fs.ModelPack.open(allocator, model_dir) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                model_weights.Refusal.setOpt(refusal, "cannot open model folder '{s}': {s}", .{ model_dir, @errorName(err) });
                return error.WeightsUnreadable;
            },
        };
        defer pack.deinit();
        var loaded_hsaco = try rdna_exec.loadHsacoBundle(allocator, model_dir, &pack, arch, refusal);
        defer loaded_hsaco.deinit();
        try verifyHintHsacoKernargAbi(allocator, &loaded_hsaco, arch, refusal);
        rdna_exec.logLoadedHsaco(arch, &loaded_hsaco);
        const hsaco: []const u8 = loaded_hsaco.bytes;

        // 1. Single-owner byte plan + unified `ple_storage` mode resolution + budget check BEFORE allocation.
        const w_plan = try rdna_hint_weights.planWeights(allocator, model_dir, cfg, ple_cache_mb, refusal);
        const dev_vram = gpu_device.memoryLimitBytes(ctx.dev);
        const eff_budget = effectiveBudget(dev_vram, memory_budget);

        const exec_plan = try computeExecBytePlan(chip, cfg, w_plan, ple_mode_opt, context_window, prefill_chunk_opt, max_concurrent, memory_budget, dev_vram, refusal);
        try checkBudgetFromPlan(exec_plan, w_plan, chip, memory_budget, dev_vram, refusal);
        if (w_plan.has_ple) std.log.info("qwen4[ple]: {f}", .{exec_plan.policy_choice});

        const resolved_chunk = exec_plan.resolved_chunk;
        const slot_layout = exec_plan.slot_layout;
        const state_zero_off = exec_plan.state_zero_off;
        const state_total = exec_plan.state_total;
        const scratch = exec_plan.scratch;

        // 2. Load weights + shared PLE storage (resident or cached per unified `ple_storage` policy).
        var ple_nh = ple_ngram_in;
        var weights = try rdna_hint_weights.loadWeights(
            allocator,
            &ctx,
            model_dir,
            cfg,
            ple_cache_mb,
            exec_plan.resolved_ple_mode == .resident,
            eff_budget,
            if (ple_nh != null) &ple_nh.? else null,
            refusal,
        );
        errdefer weights.deinit();

        var state_arena = try memory_plan.createArena(&ctx, .slot_state, state_total, refusal);
        errdefer state_arena.deinit();
        var scratch_arena = try memory_plan.createArena(&ctx, .scratch, scratch.total_bytes, refusal);
        errdefer scratch_arena.deinit();

        // Optional 256 MiB GPU 64K BF16 embed cache for 1-CB chained 3-step MTP drafting!
        var embed64k_arena: ?qs.Arena = null;
        var embed64k_rows: u32 = 0;
        errdefer if (embed64k_arena) |*a| a.deinit();
        if (exec_plan.embed64k_bytes > 0 and weights.mtp != null) {
            if (ctx.createArena(@intCast(exec_plan.embed64k_bytes))) |a_ok| {
                var a = a_ok;
                if (a.buf.copyFromHost(
                    ctx.queue,
                    0,
                    weights.embed_bf16_bytes[0 .. @as(usize, exec_plan.embed64k_rows) * H * 2],
                )) |_| {
                    embed64k_arena = a;
                    embed64k_rows = exec_plan.embed64k_rows;
                    // Release one-time upload pages from process page tables; GPU now holds 0..64K.
                    weights.embed_bf16_map.releaseResident();
                } else |err| {
                    std.log.warn("rdna_hint: embed64k copy failed ({s}); falling back to host gather", .{@errorName(err)});
                    a.deinit();
                }
            } else |err| {
                std.log.warn("rdna_hint: embed64k alloc ({d} B) skipped ({s}); falling back to host gather", .{ exec_plan.embed64k_bytes, @errorName(err) });
            }
        }

        // Zero permanent 4 KiB tail zero-row in state_arena.
        var zero_row: [4096]u8 = @splat(0);
        try state_arena.buf.copyFromHost(ctx.queue, state_zero_off, &zero_row);

        // 3. Compile resolved HSACO pipelines for target chip into one single-owner `PipelineBag`.
        var pipe_bag: PipelineBag = .{};
        errdefer pipe_bag.deinit();

        const c = struct {
            fn f(bag: *PipelineBag, dev: qs.Device, bin: []const u8, name: [:0]const u8) qs.Error!qs.Pipeline {
                return bag.add(try dev.compileKernel(.hsaco, bin, name, .fast));
            }
        }.f;

        const tb = weights.trunk_bits;
        const eb = weights.expert_bits;
        const p_dense_gemv_q8 = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.denseGemvQ8KernelName(tb));
        const p_dense_gemv_q8_m1 = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.denseGemvQ8M1KernelName(tb));
        const p_dense_gemv_q8_k64 = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.denseGemvQ8K64KernelName(tb));
        const p_hc_up_mix_wmma = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.hcUpMixWmmaKernelName(tb));
        const p_hc_up_mix_rn_wmma = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.hcUpMixRnWmmaKernelName(tb));
        const p_hc_up_mix_q8_m1 = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.hcUpMixQ8M1KernelName(tb));
        const p_hc_up_mix_q8_m4 = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.hcUpMixQ8M4KernelName(tb));
        const p_hc_up_mix_q8 = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.hcUpMixQ8KernelName(tb));
        const p_dense_wmma_64: ?qs.Pipeline = if (hint_policy.denseUsesVariant(chip, tb, .tile_64x64))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.denseWmma64KernelName(tb))
        else
            null;
        const p_dense_wmma_128: ?qs.Pipeline = if (hint_policy.denseUsesVariant(chip, tb, .tile_128x128))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.denseWmma128KernelName(tb))
        else
            null;
        const p_lmhead_argmax = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.lmheadArgmaxKernelName(tb));
        const p_lmhead_argmax_reduce = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_lmhead_argmax_reduce");
        const p_moe_dec_gu_q8_k64 = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeDecGuQ8K64KernelName(eb));
        const p_moe_dec_gu_dedup_q8_r4 = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeDecGuDedupQ8R4KernelName(eb));
        const p_moe_dec_dn_q8_w1 = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeDecDnQ8W1KernelName(eb));
        const p_moe_dec_dn_dedup_q8_k32 = try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeDecDnDedupQ8K32KernelName(eb));
        const p_lmh_draft_s4_argmax_m1 = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_lmh_draft_s4_argmax_m1");
        const p_moe_tiles = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_moe_tiles");
        const p_moe_wmma_gu_16: ?qs.Pipeline = if (hint_policy.moeUsesVariant(chip, .gate_up, eb, .tile_16_k256))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeWmmaGu16KernelName(eb))
        else
            null;
        const p_moe_wmma_dn_16: ?qs.Pipeline = if (hint_policy.moeUsesVariant(chip, .down, eb, .tile_16_k256))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeWmmaDn16KernelName(eb))
        else
            null;
        const p_moe_wmma_gu_32: ?qs.Pipeline = if (hint_policy.moeUsesVariant(chip, .gate_up, eb, .tile_32_k256))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeWmmaGu32KernelName(eb))
        else
            null;
        const p_moe_wmma_gu_64_n128: ?qs.Pipeline = if (hint_policy.moeUsesVariant(chip, .gate_up, eb, .tile_64_n128_k128))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeWmmaGu64N128KernelName(eb))
        else
            null;
        const p_moe_wmma_dn_64_n128_y16: ?qs.Pipeline = if (hint_policy.moeUsesVariant(chip, .down, eb, .tile_64_n128_k128))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeWmmaDn64N128Y16KernelName(eb))
        else
            null;
        const p_moe_wmma_gu_128_n128: ?qs.Pipeline = if (hint_policy.moeUsesVariant(chip, .gate_up, eb, .tile_128_n128_k64))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeWmmaGu128N128KernelName(eb))
        else
            null;
        const p_moe_wmma_dn_128_n128_y16: ?qs.Pipeline = if (hint_policy.moeUsesVariant(chip, .down, eb, .tile_128_n128_k64))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeWmmaDn128N128Y16KernelName(eb))
        else
            null;
        const p_dense_wmma_128_w256: ?qs.Pipeline = if (hint_policy.denseUsesVariant(chip, tb, .tile_128x128_w256))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.denseWmma128W256KernelName(tb))
        else
            null;
        const p_mtp_dense_wmma_128_w256: ?qs.Pipeline = if (hint_policy.denseUsesVariant(chip, 8, .tile_128x128_w256))
            try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_gemm_wmma_b8_i8_w256")
        else
            null;
        const p_dense_wmma_n256: ?qs.Pipeline = if (hint_policy.denseUsesVariant(chip, tb, .tile_32x256_n256))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.denseWmmaN256KernelName(tb))
        else
            null;
        const p_mtp_dense_wmma_n256: ?qs.Pipeline = if (hint_policy.denseUsesVariant(chip, 8, .tile_32x256_n256))
            try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_gemm_wmma_b8_i8_n256")
        else
            null;
        const p_hc_up_mix_rn_w256: ?qs.Pipeline = if (arch == .gfx1151)
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.hcUpMixRnW256KernelName(tb))
        else
            null;
        const p_mtp_hc_up_mix_rn_w256: ?qs.Pipeline = if (arch == .gfx1151)
            try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_hc_up_mix_rn_b8_i8_w256")
        else
            null;
        const p_pf_gemm_bf16_ba: ?qs.Pipeline = if (arch == .gfx1151)
            try c(&pipe_bag, ctx.dev, hsaco, "pf_gemm_bf16_ba_c2048")
        else
            null;
        const p_moe_wmma_gu_128_w256: ?qs.Pipeline = if (hint_policy.moeUsesVariant(chip, .gate_up, eb, .tile_128_n128_w256))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeWmmaGu128W256KernelName(eb))
        else
            null;
        const p_moe_wmma_dn_128_y16_w256: ?qs.Pipeline = if (hint_policy.moeUsesVariant(chip, .down, eb, .tile_128_n128_w256))
            try c(&pipe_bag, ctx.dev, hsaco, try hint_policy.moeWmmaDn128Y16W256KernelName(eb))
        else
            null;
        const p_gdn_scan_h_hf_f32: ?qs.Pipeline = if (arch == .gfx1151)
            try c(&pipe_bag, ctx.dev, hsaco, "pf_gdn_scan_h_hf_f32")
        else
            null;
        const p_pf_moe_group_c2048: ?qs.Pipeline = if (arch == .gfx1151)
            try c(&pipe_bag, ctx.dev, hsaco, "pf_moe_group")
        else
            null;
        const p_pf_moe_topk: ?qs.Pipeline = if (arch == .gfx1151)
            try c(&pipe_bag, ctx.dev, hsaco, "pf_moe_topk")
        else
            null;
        const p_pf_misc_rowdot: ?qs.Pipeline = if (arch == .gfx1151)
            try c(&pipe_bag, ctx.dev, hsaco, "pf_misc_rowdot")
        else
            null;
        const p_qsa_attn_pf = try c(&pipe_bag, ctx.dev, hsaco, if (arch == .gfx1151) "k_qsa_attn_pf_i8_kv16" else "k_qsa_attn_pf_kv16");
        const p_gemv_bf16_fast = try c(&pipe_bag, ctx.dev, hsaco, if (arch == .gfx1151) "k_gemv_bf16_b4_fast" else "k_gemv_bf16_b8_fast");
        const p_gemv_bf16_b8_fast = try c(&pipe_bag, ctx.dev, hsaco, "k_gemv_bf16_b8_fast");
        const p_router_dedup_b8 = try c(&pipe_bag, ctx.dev, hsaco, "k_router_dedup_b8");

        // 4. Initialize slots & host staging buffers.
        const slots = try allocator.alloc(SlotState, max_concurrent);
        errdefer allocator.free(slots);
        for (slots, 0..) |*sl, i| {
            const base: u64 = @as(u64, @intCast(i)) * slot_layout.total_bytes;
            var o = base;
            sl.* = .{};
            sl.kv_base_off = o;
            o += slot_layout.kv_bytes;
            sl.qsa_ik_base_off = o;
            o += slot_layout.qsa_ik_bytes;
            sl.qsa_idx_base_off = o;
            o += slot_layout.qsa_idx_bytes;
            sl.gdn_state_base_off = o;
            o += slot_layout.gdn_state_bytes;
            sl.gdn_ckpt_base_off = o;
            o += slot_layout.gdn_ckpt_bytes;
            sl.conv_state_base_off = o;
            o += slot_layout.conv_bytes;
            sl.conv_ckpt_base_off = o;
            o += slot_layout.conv_ckpt_bytes;
            sl.ple_state_base_off = o;
            o += slot_layout.ple_bytes;
            sl.ple_ckpt_base_off = o;
            o += slot_layout.ple_ckpt_bytes;
            o += slot_layout.dflash2_bytes;
            sl.mtp_h_off = o;
            sl.mtp_h_tmp_off = o + @as(u64, HC_DIM) * 4;
            sl.mtp_h_verify_off = o + 2 * @as(u64, HC_DIM) * 4;
        }

        const emb_stage_buf = try allocator.alloc(f32, @as(usize, @max(resolved_chunk, 8)) * H);
        errdefer allocator.free(emb_stage_buf);
        const ple_bf16_buf = try allocator.alloc(u16, @as(usize, @max(resolved_chunk, 8)) * H);
        errdefer allocator.free(ple_bf16_buf);
        const ple_f32_buf = try allocator.alloc(f32, @as(usize, @max(resolved_chunk, 8)) * H);
        errdefer allocator.free(ple_f32_buf);
        const logits_buf = try allocator.alloc(f32, 8 * @as(usize, cfg.vocab_size));
        errdefer allocator.free(logits_buf);
        const samp_host_buf = try allocator.alloc(u32, 8 * SAMP_TOPK * 2);
        errdefer allocator.free(samp_host_buf);

        var lmh_draft_s4_arena: ?qs.Arena = null;
        var lmh_draft_s4_s_off: u64 = 0;
        var lmh_draft_s4_rows: u32 = 0;
        errdefer if (lmh_draft_s4_arena) |*a| a.deinit();
        if (exec_plan.lmh_draft_s4_bytes > 0 and weights.mtp != null and weights.lm_head.k == H) {
            const s4_rows = exec_plan.lmh_draft_s4_rows;
            const s4_q_bytes = exec_plan.lmh_draft_s4_q_bytes;
            const s4_total = exec_plan.lmh_draft_s4_bytes;
            if (ctx.createArena(@intCast(s4_total))) |a_ok| {
                var a = a_ok;
                errdefer a.deinit();
                var p_pack_lmh_s4 = try ctx.dev.compileKernel(.hsaco, hsaco, try hint_policy.packLmhS4KernelName(tb), .fast);
                defer p_pack_lmh_s4.deinit();
                const val_pack = try validateHintContract(@max(weights.arena.buf.len, s4_total));
                const pack_ticket = val_pack.ticket();
                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(pack_ticket, p_pack_lmh_s4);
                    const pp: QsRdnaHintLmhS4Params = .{ .N = s4_rows, .K = H, .src_n = weights.lm_head.n };
                    if (tb == 8) {
                        try enc.setBuffer(weights.arena.buf.raw, weights.lm_head.w_off, 0);
                        try enc.setBuffer(weights.arena.buf.raw, weights.lm_head.s_off, 1);
                        try enc.setBuffer(a.buf.raw, 0, 2);
                        try enc.setBuffer(a.buf.raw, s4_q_bytes, 3);
                        try enc.setValue(QsRdnaHintLmhS4Params, &pp, 4);
                    } else {
                        try enc.setBuffer(weights.arena.buf.raw, weights.lm_head.w_off, 0);
                        try enc.setBuffer(weights.arena.buf.raw, weights.lm_head.m_off, 1);
                        try enc.setBuffer(weights.arena.buf.raw, weights.lm_head.s_off, 2);
                        try enc.setBuffer(a.buf.raw, 0, 3);
                        try enc.setBuffer(a.buf.raw, s4_q_bytes, 4);
                        try enc.setValue(QsRdnaHintLmhS4Params, &pp, 5);
                    }
                    try enc.launchThreadgroups(pack_ticket, .{ s4_rows, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                }
                _ = try cb.commitAndWait();
                lmh_draft_s4_arena = a;
                lmh_draft_s4_s_off = s4_q_bytes;
                lmh_draft_s4_rows = s4_rows;
            } else |err| {
                std.log.warn("rdna_hint: lmh_draft_s4 alloc ({d} B) skipped ({s}); using trunk lm_head", .{ s4_total, @errorName(err) });
            }
        }

        // Actual memory plan matches `exec_plan.memory` byte-for-byte whenever optional MTP caches succeed.
        var mem = exec_plan.memory;
        if ((embed64k_arena == null and exec_plan.embed64k_bytes > 0) or
            (lmh_draft_s4_arena == null and exec_plan.lmh_draft_s4_bytes > 0))
        {
            mem = try memory_plan.MemoryPlan.init(4096, arch == .gfx1151);
            try mem.add(.weights, weights.gpu_bytes +
                (if (embed64k_arena) |a| a.buf.len else 0) +
                (if (lmh_draft_s4_arena) |a| a.buf.len else 0));
            try mem.add(.slot_state, state_total);
            try mem.add(.scratch, scratch.total_bytes);
            if (w_plan.has_ple) {
                if (exec_plan.resolved_ple_mode == .resident and arch == .gfx1151) {
                    try mem.add(.ple_table, exec_plan.ple_mem_bytes);
                } else {
                    try mem.add(.ple_cache, exec_plan.ple_mem_bytes);
                }
            }
        }

        const p_mtp_dense_wmma_64: ?qs.Pipeline = if (hint_policy.denseUsesVariant(chip, 8, .tile_64x64))
            try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_gemm_wmma_b8_i8")
        else
            null;
        const p_mtp_dense_wmma_128: ?qs.Pipeline = if (hint_policy.denseUsesVariant(chip, 8, .tile_128x128))
            try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_gemm_wmma_b8_i8_t128")
        else
            null;

        var exec: RdnaHintExecutor = .{
            .allocator = allocator,
            .ctx = ctx,
            .arch = arch,
            .cfg = cfg,
            .weights = weights,
            .state_arena = state_arena,
            .scratch_arena = scratch_arena,
            .embed64k_arena = embed64k_arena,
            .embed64k_rows = embed64k_rows,
            .lmh_draft_s4_arena = lmh_draft_s4_arena,
            .lmh_draft_s4_s_off = lmh_draft_s4_s_off,
            .lmh_draft_s4_rows = lmh_draft_s4_rows,
            .slot_layout = slot_layout,
            .scratch = scratch,
            .state_zero_row_off = state_zero_off,
            .context_window = context_window,
            .prefill_chunk = resolved_chunk,
            .slots = slots,
            .ple_ngram = ple_nh,
            .ple_mode = exec_plan.resolved_ple_mode,
            .suppress_mask = suppress_mask,
            .memory = mem,
            .p_fwht_q8 = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_fwht256_quant_i8_w4"),
            .p_swiglu_fwht_q8 = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_swiglu_fwht256_quant_i8_w4"),
            .p_swiglu_fwht_q8_w1 = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_swiglu_fwht256_quant_i8_w1"),
            .p_scalesilu_fwht_q8 = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_scale_silu_fwht256_quant_i8"),
            .p_gdn_norm_fwht_q8 = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_gdn_norm_gate_fwht256_q8"),
            .p_hc_comb_inj_f32 = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_hc_comb_norm_inj_f32"),
            .p_hc_comb_fwht_inj_q8 = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_hc_comb_norm_fwht256_inj_q8"),
            .p_hc_comb_moe16_fwht_inj_q8 = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_hc_comb_moe16_norm_fwht256_inj_q8"),
            .p_hc_comb_moe16_inj_f32 = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_hc_comb_moe16_norm_inj_f32"),
            .p_hc_up_mix_wmma = p_hc_up_mix_wmma,
            .p_hc_up_mix_rn_wmma = p_hc_up_mix_rn_wmma,
            .p_hc_up_mix_q8_m1 = p_hc_up_mix_q8_m1,
            .p_hc_up_mix_q8_m4 = p_hc_up_mix_q8_m4,
            .p_hc_up_mix_q8 = p_hc_up_mix_q8,
            .p_dense_gemv_q8 = p_dense_gemv_q8,
            .p_dense_gemv_q8_m1 = p_dense_gemv_q8_m1,
            .p_dense_gemv_q8_k64 = p_dense_gemv_q8_k64,
            .p_dense_wmma_64 = p_dense_wmma_64,
            .p_dense_wmma_128 = p_dense_wmma_128,
            .p_lmhead_argmax = p_lmhead_argmax,
            .p_lmhead_argmax_reduce = p_lmhead_argmax_reduce,
            .p_moe_dec_gu_q8_k64 = p_moe_dec_gu_q8_k64,
            .p_moe_dec_gu_dedup_q8_r4 = p_moe_dec_gu_dedup_q8_r4,
            .p_moe_dec_dn_q8_w1 = p_moe_dec_dn_q8_w1,
            .p_moe_dec_dn_dedup_q8_k32 = p_moe_dec_dn_dedup_q8_k32,
            .p_lmh_draft_s4_argmax_m1 = p_lmh_draft_s4_argmax_m1,
            .p_moe_tiles = p_moe_tiles,
            .p_moe_wmma_gu_16 = p_moe_wmma_gu_16,
            .p_moe_wmma_dn_16 = p_moe_wmma_dn_16,
            .p_moe_wmma_gu_32 = p_moe_wmma_gu_32,
            .p_moe_wmma_gu_64_n128 = p_moe_wmma_gu_64_n128,
            .p_moe_wmma_dn_64_n128_y16 = p_moe_wmma_dn_64_n128_y16,
            .p_moe_wmma_gu_128_n128 = p_moe_wmma_gu_128_n128,
            .p_moe_wmma_dn_128_n128_y16 = p_moe_wmma_dn_128_n128_y16,
            .p_dense_wmma_128_w256 = p_dense_wmma_128_w256,
            .p_mtp_dense_wmma_128_w256 = p_mtp_dense_wmma_128_w256,
            .p_dense_wmma_n256 = p_dense_wmma_n256,
            .p_mtp_dense_wmma_n256 = p_mtp_dense_wmma_n256,
            .p_hc_up_mix_rn_w256 = p_hc_up_mix_rn_w256,
            .p_mtp_hc_up_mix_rn_w256 = p_mtp_hc_up_mix_rn_w256,
            .p_pf_gemm_bf16_ba = p_pf_gemm_bf16_ba,
            .p_moe_wmma_gu_128_w256 = p_moe_wmma_gu_128_w256,
            .p_moe_wmma_dn_128_y16_w256 = p_moe_wmma_dn_128_y16_w256,
            .p_gdn_scan_h_hf_f32 = p_gdn_scan_h_hf_f32,
            .p_pf_moe_group_c2048 = p_pf_moe_group_c2048,
            .p_pf_moe_topk = p_pf_moe_topk,
            .p_pf_misc_rowdot = p_pf_misc_rowdot,
            .p_moe_group_any = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_moe_group_any"),
            .p_mtp_eh_add = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_mtp_eh_add_f32"),
            .p_embed_bf16_idx = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_embed_bf16_idx_f32"),
            .p_inject_f32 = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_inject_f32"),
            .p_gemm_bf16_tall = try c(&pipe_bag, ctx.dev, hsaco, "qs_fmt_hint_gemm_bf16_tall"),
            .p_gemv_bf16_fast = p_gemv_bf16_fast,
            .p_gemv_bf16_b8_fast = p_gemv_bf16_b8_fast,
            .p_router_dedup_b8 = p_router_dedup_b8,
            .p_mtp_dense_gemv_q8 = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_gemv_q8_b8_f32"),
            .p_mtp_dense_gemv_q8_m1 = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_gemv_q8_b8_m1"),
            .p_mtp_dense_gemv_q8_k64 = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_gemv_q8_b8_k64"),
            .p_mtp_dense_wmma_64 = p_mtp_dense_wmma_64,
            .p_mtp_dense_wmma_128 = p_mtp_dense_wmma_128,
            .p_mtp_hc_up_mix_wmma = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_hc_up_mix_b8_i8"),
            .p_mtp_hc_up_mix_rn_wmma = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_hc_up_mix_rn_b8_i8"),
            .p_mtp_hc_up_mix_q8_m1 = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_hc_up_mix_q8_b8_m1"),
            .p_mtp_hc_up_mix_q8_m4 = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_hc_up_mix_q8_b8_m4"),
            .p_mtp_hc_up_mix_q8 = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_hc_up_mix_q8_b8_f32"),
            .p_mtp_moe_dec_gu_q8_k64 = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_moe_gu_q8_b8_k64"),
            .p_mtp_moe_dec_dn_q8_w1 = try c(&pipe_bag, ctx.dev, hsaco, "qs_rdna_hint_moe_dn_q8_b8_w1"),
            .p_init_hc = try c(&pipe_bag, ctx.dev, hsaco, "qs_fusion_init_hc_f32"),
            .p_hc_norm = try c(&pipe_bag, ctx.dev, hsaco, "qs_fusion_hc_norm_q8_f32"),
            .p_rmsnorm = try c(&pipe_bag, ctx.dev, hsaco, "qs_fusion_rmsnorm_q8_f32"),
            .p_conv4_silu = try c(&pipe_bag, ctx.dev, hsaco, "qs_fusion_conv4_silu_f32"),
            .p_pf_conv_c = try c(&pipe_bag, ctx.dev, hsaco, "pf_conv_c"),
            .p_ple_gate = try c(&pipe_bag, ctx.dev, hsaco, "qs_fusion_ple_gate_f32"),
            .p_ple_conv_add = try c(&pipe_bag, ctx.dev, hsaco, "qs_fusion_ple_conv_add_f32"),
            .p_pf_ple_conv = try c(&pipe_bag, ctx.dev, hsaco, "pf_misc_ple_conv"),
            .p_qsa_qk_rope = try c(&pipe_bag, ctx.dev, hsaco, "k_qsa_qk_rope_kv16"),
            .p_qsa_iprep = try c(&pipe_bag, ctx.dev, hsaco, "qs_fusion_qsa_iprep_f32"),
            .p_qsa_pool = try c(&pipe_bag, ctx.dev, hsaco, "qs_fusion_qsa_pool_f16"),
            .p_qsa_score = try c(&pipe_bag, ctx.dev, hsaco, "k_qsa_score"),
            .p_qsa_topk = try c(&pipe_bag, ctx.dev, hsaco, "k_qsa_topk"),
            .p_qsa_attn_dec = try c(&pipe_bag, ctx.dev, hsaco, "k_qsa_attn_kv16"),
            .p_qsa_combine = try c(&pipe_bag, ctx.dev, hsaco, "k_qsa_combine"),
            .p_qsa_attn_pf = p_qsa_attn_pf,
            .p_gdn_scan = try c(&pipe_bag, ctx.dev, hsaco, "pf_gdn_scan_hf"),
            .p_gdn_cb_hf = try c(&pipe_bag, ctx.dev, hsaco, "k_delta128_cb_hf"),
            .p_gdn_b4_hf = try c(&pipe_bag, ctx.dev, hsaco, "k_delta128_b4_fast_hf"),
            .p_moe_router = try c(&pipe_bag, ctx.dev, hsaco, "qs_fusion_moe_router_f32"),
            .p_moe_group = try c(&pipe_bag, ctx.dev, hsaco, "qs_fusion_pf_gemm_moe_group_u32"),
            .p_moe_combine = try c(&pipe_bag, ctx.dev, hsaco, "pf_gemm_moe_combine"),
            .p_pf_router = try c(&pipe_bag, ctx.dev, hsaco, if (arch == .gfx1151) "pf_gemm_bf16_router_c2048" else "pf_gemm_bf16_router_c512"),
            .p_rowdot = try c(&pipe_bag, ctx.dev, hsaco, "qs_fusion_rowdot_f32"),
            .p_copy_strided = try c(&pipe_bag, ctx.dev, hsaco, "qs_fusion_copy_strided_f32"),
            .p_samp_topk = try c(&pipe_bag, ctx.dev, hsaco, "k_qsa_samp_topk"),
            .p_argmax = try c(&pipe_bag, ctx.dev, hsaco, "qs_fus__llm_greedy_argmax_f32"),
            .emb_stage_buf = emb_stage_buf,
            .ple_bf16_buf = ple_bf16_buf,
            .ple_f32_buf = ple_f32_buf,
            .logits_buf = logits_buf,
            .samp_host_buf = samp_host_buf,
        };
        const tag = std.fmt.bufPrint(&exec.startup_tag_buf, "rdna-hint{d}-e{d}-{s}", .{ tb, eb, arch.chipTag() }) catch "rdna-hint";
        exec.startup_tag_len = tag.len;

        // Zero slot 0 state cleanly on open (before transferring `pipe_bag` so `errdefer pipe_bag.deinit()` covers any failure here).
        for (0..max_concurrent) |si| try exec.resetSlot(@intCast(si));
        exec.owned_pipelines = pipe_bag;
        return exec;
    }

    pub fn deinit(self: *RdnaHintExecutor) void {
        self.owned_pipelines.deinit();
        self.allocator.free(self.samp_host_buf);
        self.allocator.free(self.logits_buf);
        self.allocator.free(self.ple_f32_buf);
        self.allocator.free(self.ple_bf16_buf);
        self.allocator.free(self.emb_stage_buf);
        self.allocator.free(self.slots);
        if (self.lmh_draft_s4_arena) |*a| a.deinit();
        if (self.embed64k_arena) |*a| a.deinit();
        self.scratch_arena.deinit();
        self.state_arena.deinit();
        self.weights.deinit();
        self.ctx.deinit();
    }

    pub fn startupTag(self: *const RdnaHintExecutor) []const u8 {
        return self.startup_tag_buf[0..self.startup_tag_len];
    }

    pub fn maxDraftTokens(self: *const RdnaHintExecutor) u32 {
        return if (self.weights.mtp != null and self.slot_layout.mtp_attn_layers > 0) MTP_MAX_DRAFT_TOKENS else 0;
    }

    pub fn activeDrafterKind(self: *const RdnaHintExecutor) ?spec_decode.DrafterKind {
        return if (self.maxDraftTokens() > 0) .mtp else null;
    }

    pub fn maxDraftAt(self: *const RdnaHintExecutor, kv_pos: u32) u32 {
        const cap = self.maxDraftTokens();
        if (cap == 0 or kv_pos >= self.context_window) return 0;
        const rem = self.context_window - kv_pos;
        return @min(cap, rem -| 1);
    }

    pub fn setSlotMtpObserveEnabled(self: *RdnaHintExecutor, slot: u32, enabled: bool) void {
        if (slot < self.slots.len) self.slots[slot].mtp_observe_enabled = enabled;
    }

    pub fn getMtpRoundLadder(self: *const RdnaHintExecutor) ?spec_decode.quickdraft.RoundLadder {
        return self.round_ladder;
    }

    fn gdnRingSlotOff(self: *const RdnaHintExecutor, sl: SlotState, gdn_idx: u32, ring_idx: u32) u64 {
        const one_gdn = self.slot_layout.one_gdn_state_bytes;
        if (ring_idx == 0) return sl.gdn_state_base_off + @as(u64, gdn_idx) * one_gdn;
        const ck_slots: u64 = self.slot_layout.gdn_ring_slots - 1;
        return sl.gdn_ckpt_base_off + (@as(u64, gdn_idx) * ck_slots + @as(u64, ring_idx - 1)) * one_gdn;
    }

    pub fn logitsRow(self: *const RdnaHintExecutor, row: usize) ?[]const f32 {
        const vocab: usize = self.cfg.vocab_size;
        if (row >= 8) return null;
        return self.logits_buf[row * vocab ..][0..vocab];
    }

    pub fn resetSlot(self: *RdnaHintExecutor, slot: u32) RdnaHintExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        self.staged_next_slot = null;
        const sl = &self.slots[slot];
        sl.pos = 0;
        sl.active = false;
        sl.verify_len = 0;
        sl.verify_base_pos = 0;
        sl.gdn_ring_idx = 0;
        sl.mtp_h_valid = false;
        sl.mtp_h_pos = 0;
        sl.ple_prev_tokens = .{ self.cfg.ngram_eos, self.cfg.ngram_eos };

        // GPU zero GDN + conv + PLE live state using permanent 4 KiB zero row via copy_strided.
        const val = try validateHintContract(self.state_arena.buf.len);
        const ticket = val.ticket();
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        const regions = [_]struct { off: u64, bytes: u64 }{
            .{ .off = sl.gdn_state_base_off, .bytes = self.slot_layout.gdn_state_bytes },
            .{ .off = sl.conv_state_base_off, .bytes = self.slot_layout.conv_bytes },
            .{ .off = sl.ple_state_base_off, .bytes = self.slot_layout.ple_bytes },
        };
        for (regions) |reg| {
            if (reg.bytes == 0) continue;
            const n_rows: u32 = @intCast(reg.bytes / 4096);
            if (n_rows == 0) continue;
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_copy_strided);
            try enc.setBuffer(self.state_arena.buf.raw, reg.off, 0);
            try enc.setBuffer(self.state_arena.buf.raw, self.state_zero_row_off, 1);
            const p: CopyStridedParams = .{ .B = n_rows, .cols = 1024, .src_stride = 0, .dst_stride = 1024 };
            try enc.setValue(CopyStridedParams, &p, 2);
            try enc.launchThreadgroups(ticket, .{ n_rows * 4, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
        }
        _ = try cb.commitAndWait();
    }

    pub fn rewindSlot(self: *RdnaHintExecutor, slot: u32, new_len: u32) RdnaHintExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        self.staged_next_slot = null;
        const sl = &self.slots[slot];
        if (new_len == sl.pos) return;
        if (new_len == 0) return self.resetSlot(slot);
        return error.RewindOutOfVerifyWindow;
    }

    /// Pure-CPU embedding + PLE gather into host staging buffers (zero GPU calls, safe to run
    /// concurrently behind an async GPU command buffer during lookahead prefill!).
    fn decodeEmbeddingsToStage(self: *RdnaHintExecutor, prev_tokens: [2]u32, tokens: []const u32) RdnaHintExecutorError!void {
        const m = tokens.len;
        self.staged_next_slot = null;
        for (tokens, 0..) |tok, i| {
            self.weights.gatherEmbedRowF32(tok, self.emb_stage_buf[i * H ..][0..H]);
        }
        if (self.cfg.has_ple) {
            if (self.weights.ple_resident) |*pr| {
                const nh = &(self.ple_ngram orelse return error.MissingPleTable);
                var prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32 = @splat(self.cfg.ngram_eos);
                prev_ctx[0] = prev_tokens[0];
                prev_ctx[1] = prev_tokens[1];
                try pr.gatherLinearF32(nh, prev_ctx, tokens, self.ple_f32_buf[0 .. m * H]);
            } else if (self.weights.ple_disk) |pd| {
                const nh = &(self.ple_ngram orelse return error.MissingPleTable);
                var prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32 = @splat(self.cfg.ngram_eos);
                prev_ctx[0] = prev_tokens[0];
                prev_ctx[1] = prev_tokens[1];
                try pd.gatherLinear(nh, prev_ctx, tokens, 128, self.ple_bf16_buf[0 .. m * H]);
                for (self.ple_bf16_buf[0 .. m * H], self.ple_f32_buf[0 .. m * H]) |b16, *dst| {
                    dst.* = @bitCast(@as(u32, b16) << 16);
                }
            }
        }
    }

    fn copyStagedEmbeddingsToScratch(self: *RdnaHintExecutor, m: usize) RdnaHintExecutorError!void {
        const total = m * H;
        const has_ple = self.cfg.has_ple and (self.weights.ple_resident != null or self.weights.ple_disk != null);
        if (self.scratch_arena.buf.ptr) |base_ptr| {
            const emb_dst: [*]f32 = @ptrCast(@alignCast(base_ptr + @as(usize, @intCast(self.scratch.emb_off))));
            @memcpy(emb_dst[0..total], self.emb_stage_buf[0..total]);
            if (has_ple) {
                const ple_dst: [*]f32 = @ptrCast(@alignCast(base_ptr + @as(usize, @intCast(self.scratch.ple_emb_off))));
                @memcpy(ple_dst[0..total], self.ple_f32_buf[0..total]);
            }
            return;
        }
        try self.scratch_arena.buf.copyFromHost(
            self.ctx.queue,
            self.scratch.emb_off,
            std.mem.sliceAsBytes(self.emb_stage_buf[0..total]),
        );
        if (has_ple) {
            try self.scratch_arena.buf.copyFromHost(
                self.ctx.queue,
                self.scratch.ple_emb_off,
                std.mem.sliceAsBytes(self.ple_f32_buf[0..total]),
            );
        }
    }

    fn uploadEmbeddings(self: *RdnaHintExecutor, slot: u32, tokens: []const u32) RdnaHintExecutorError!void {
        try self.decodeEmbeddingsToStage(self.slots[slot].ple_prev_tokens, tokens);
        try self.copyStagedEmbeddingsToScratch(tokens.len);
    }

    fn encodeHintDenseFromRot(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        m: u32,
        w: rdna_hint_weights.HintTensorRef,
        rot_q_off: u64,
        rot_s_off: u64,
        y_off: u64,
        y_stride: u32,
        y_col_off: u32,
        max_n_rows: ?u32,
        use_wmma: bool,
        concurrent: bool,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        const is_mtp_b8 = (w.bits == 8 and self.weights.trunk_bits != 8);
        const eff_n: u32 = if (max_n_rows) |cap| @min(w.n, cap) else w.n;
        var enc = if (concurrent) try cb.beginComputeConcurrent() else try cb.beginCompute();
        if (use_wmma) {
            const spec = try hint_policy.selectDenseWmmaForShape(self.arch.toTargetChip(), w.bits, m, eff_n);
            const pipe = switch (spec.variant) {
                .tile_64x64 => (if (is_mtp_b8) self.p_mtp_dense_wmma_64 else self.p_dense_wmma_64) orelse return error.UnsupportedOperation,
                .tile_128x128 => (if (is_mtp_b8) self.p_mtp_dense_wmma_128 else self.p_dense_wmma_128) orelse return error.UnsupportedOperation,
                .tile_128x128_w256 => (if (is_mtp_b8) self.p_mtp_dense_wmma_128_w256 else self.p_dense_wmma_128_w256) orelse return error.UnsupportedOperation,
                .tile_32x256_n256 => (if (is_mtp_b8) self.p_mtp_dense_wmma_n256 else self.p_dense_wmma_n256) orelse return error.UnsupportedOperation,
            };
            try enc.bindPipeline(ticket, pipe);
            try enc.setBuffer(self.scratch_arena.buf.raw, rot_q_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, rot_s_off, 1);
            try enc.setBuffer(self.weights.arena.buf.raw, w.w_off, 2);
            try enc.setBuffer(self.weights.arena.buf.raw, w.m_off, 3);
            try enc.setBuffer(self.weights.arena.buf.raw, w.s_off, 4);
            try enc.setBuffer(self.scratch_arena.buf.raw, y_off, 5);
            const p: QsRdnaHintWmmaParams = .{ .M = m, .N = w.n, .K = w.k, .y_stride = y_stride, .y_col_off = y_col_off };
            try enc.setValue(QsRdnaHintWmmaParams, &p, 6);
            const gx: u32 = ((eff_n + spec.bn - 1) / spec.bn) * ((m + spec.bm - 1) / spec.bm);
            try enc.launchThreadgroups(ticket, .{ gx, 1, 1 }, .{ spec.tg_x, 1, 1 });
        } else if (eff_n <= 8192 and w.k >= 2048) {
            try enc.bindPipeline(ticket, if (is_mtp_b8) self.p_mtp_dense_gemv_q8_k64 else self.p_dense_gemv_q8_k64);
            try enc.setBuffer(self.scratch_arena.buf.raw, rot_q_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, rot_s_off, 1);
            try enc.setBuffer(self.weights.arena.buf.raw, w.w_off, 2);
            try enc.setBuffer(self.weights.arena.buf.raw, w.m_off, 3);
            try enc.setBuffer(self.weights.arena.buf.raw, w.s_off, 4);
            try enc.setBuffer(self.scratch_arena.buf.raw, y_off, 5);
            const p: QsRdnaHintGemvParams = .{ .M = m, .N = w.n, .K = w.k, .x_stride = w.k, .y_stride = y_stride, .y_col_off = y_col_off };
            try enc.setValue(QsRdnaHintGemvParams, &p, 6);
            try enc.launchThreadgroups(ticket, .{ eff_n, 1, 1 }, .{ 64, 1, 1 });
        } else if (m == 1) {
            try enc.bindPipeline(ticket, if (is_mtp_b8) self.p_mtp_dense_gemv_q8_m1 else self.p_dense_gemv_q8_m1);
            try enc.setBuffer(self.scratch_arena.buf.raw, rot_q_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, rot_s_off, 1);
            try enc.setBuffer(self.weights.arena.buf.raw, w.w_off, 2);
            try enc.setBuffer(self.weights.arena.buf.raw, w.m_off, 3);
            try enc.setBuffer(self.weights.arena.buf.raw, w.s_off, 4);
            try enc.setBuffer(self.scratch_arena.buf.raw, y_off, 5);
            const p: QsRdnaHintGemvParams = .{ .M = 1, .N = w.n, .K = w.k, .x_stride = w.k, .y_stride = y_stride, .y_col_off = y_col_off };
            try enc.setValue(QsRdnaHintGemvParams, &p, 6);
            try enc.launchThreadgroups(ticket, .{ (eff_n + 1) / 2, 1, 1 }, .{ 32, 1, 1 });
        } else {
            try enc.bindPipeline(ticket, if (is_mtp_b8) self.p_mtp_dense_gemv_q8 else self.p_dense_gemv_q8);
            try enc.setBuffer(self.scratch_arena.buf.raw, rot_q_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, rot_s_off, 1);
            try enc.setBuffer(self.weights.arena.buf.raw, w.w_off, 2);
            try enc.setBuffer(self.weights.arena.buf.raw, w.m_off, 3);
            try enc.setBuffer(self.weights.arena.buf.raw, w.s_off, 4);
            try enc.setBuffer(self.scratch_arena.buf.raw, y_off, 5);
            const p: QsRdnaHintGemvParams = .{ .M = m, .N = w.n, .K = w.k, .x_stride = w.k, .y_stride = y_stride, .y_col_off = y_col_off };
            try enc.setValue(QsRdnaHintGemvParams, &p, 6);
            try enc.launchThreadgroups(ticket, .{ (eff_n + 7) / 8, 1, 1 }, .{ 128, 1, 1 });
        }
        enc.end();
        dispatches.* += 1;
    }

    fn encodeHintDenseExt(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        m: u32,
        w: rdna_hint_weights.HintTensorRef,
        y_off: u64,
        y_stride: u32,
        y_col_off: u32,
        max_n_rows: ?u32,
        use_wmma: bool,
        concurrent: bool,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        return self.encodeHintDenseFromRot(
            cb,
            ticket,
            m,
            w,
            self.scratch.rot_q_off,
            self.scratch.rot_s_off,
            y_off,
            y_stride,
            y_col_off,
            max_n_rows,
            use_wmma,
            concurrent,
            dispatches,
        );
    }

    fn encodeHintDense(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        m: u32,
        w: rdna_hint_weights.HintTensorRef,
        y_off: u64,
        y_stride: u32,
        y_col_off: u32,
        use_wmma: bool,
        concurrent: bool,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        return self.encodeHintDenseExt(cb, ticket, m, w, y_off, y_stride, y_col_off, null, use_wmma, concurrent, dispatches);
    }

    fn encodeFwhtTo(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        m: u32,
        k: u32,
        x_off: u64,
        x_stride: u32,
        dst_q_off: u64,
        dst_s_off: u64,
        concurrent: bool,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        var enc = if (concurrent) try cb.beginComputeConcurrent() else try cb.beginCompute();
        const p: QsHintRotParams = .{ .M = m, .K = k, .x_row_stride = x_stride, .y_row_stride = k };
        try enc.bindPipeline(ticket, self.p_fwht_q8);
        try enc.setBuffer(self.scratch_arena.buf.raw, x_off, 0);
        try enc.setBuffer(self.scratch_arena.buf.raw, dst_q_off, 1);
        try enc.setBuffer(self.scratch_arena.buf.raw, dst_s_off, 2);
        try enc.setValue(QsHintRotParams, &p, 3);
        const n_blks: u32 = m * (k / 256);
        try enc.launchThreadgroups(ticket, .{ (n_blks + 3) / 4, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        dispatches.* += 1;
    }

    fn encodeFwht(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        m: u32,
        k: u32,
        x_off: u64,
        x_stride: u32,
        quant_i8: bool,
        concurrent: bool,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        _ = quant_i8;
        return self.encodeFwhtTo(cb, ticket, m, k, x_off, x_stride, self.scratch.rot_q_off, self.scratch.rot_s_off, concurrent, dispatches);
    }

    fn encodeSwigluFwht(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        m_rows: u32,
        k: u32,
        x_off: u64,
        x_stride: u32,
        dst_q_off: u64,
        dst_s_off: u64,
        concurrent: bool,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        var enc = if (concurrent) try cb.beginComputeConcurrent() else try cb.beginCompute();
        const p: QsHintRotParams = .{ .M = m_rows, .K = k, .x_row_stride = x_stride, .y_row_stride = k };
        const n_blks: u32 = m_rows * (k / 256);
        if (n_blks <= 128) {
            try enc.bindPipeline(ticket, self.p_swiglu_fwht_q8_w1);
            try enc.setBuffer(self.scratch_arena.buf.raw, x_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, dst_q_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, dst_s_off, 2);
            try enc.setValue(QsHintRotParams, &p, 3);
            try enc.launchThreadgroups(ticket, .{ n_blks, 1, 1 }, .{ 32, 1, 1 });
        } else {
            try enc.bindPipeline(ticket, self.p_swiglu_fwht_q8);
            try enc.setBuffer(self.scratch_arena.buf.raw, x_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, dst_q_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, dst_s_off, 2);
            try enc.setValue(QsHintRotParams, &p, 3);
            try enc.launchThreadgroups(ticket, .{ (n_blks + 3) / 4, 1, 1 }, .{ 128, 1, 1 });
        }
        enc.end();
        dispatches.* += 1;
    }

    fn encodeGemvBf16Fast(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        b: u32,
        m_out: u32,
        k_in: u32,
        y_off: u64,
        w_bf16_off: u64,
        x_off: u64,
        y_stride_elems: u32,
        x_stride_elems: u32,
        concurrent: bool,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        const use_b4 = (b <= 4 and self.arch == .gfx1151);
        const y_stride_b: u32 = if (self.arch == .gfx1151 and b == 1) 0 else y_stride_elems * 4;
        const x_stride_b: u32 = if (self.arch == .gfx1151 and b == 1) 0 else x_stride_elems * 4;
        var enc = if (concurrent) try cb.beginComputeConcurrent() else try cb.beginCompute();
        try enc.bindPipeline(ticket, if (use_b4) self.p_gemv_bf16_fast else self.p_gemv_bf16_b8_fast);
        try enc.setBuffer(self.scratch_arena.buf.raw, y_off, 0);
        try enc.setBuffer(self.weights.arena.buf.raw, w_bf16_off, 1);
        try enc.setBuffer(self.scratch_arena.buf.raw, x_off, 2);
        try enc.setValue(u32, &m_out, 3);
        try enc.setValue(u32, &k_in, 4);
        try enc.setValue(u32, &y_stride_b, 5);
        try enc.setValue(u32, &x_stride_b, 6);
        try enc.launchThreadgroups(ticket, .{ m_out, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        dispatches.* += 1;
    }

    fn encodeHcPreMixFrom(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        m: u32,
        hc: rdna_hint_weights.RdnaHintHcWeights,
        res_hc_src_off: u64,
        inj_dst_off: u64,
        do_norm: bool,
        xn_rot_ready: bool,
        rstd_ready: bool,
        with_inject: bool,
        use_wmma: bool,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        const s = self.scratch;
        const is_mtp_b8 = (hc.hc_up.bits == 8 and self.weights.trunk_bits != 8);
        if (do_norm) {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_hc_norm);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, res_hc_src_off, 1);
            try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_norm_off, 2);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.dummy_q8_off, 3);
            const p: HcNormQ8Params = .{ .B = m, .dim = H, .write_q8 = 0, .eps = self.cfg.rms_norm_eps };
            try enc.setValue(HcNormQ8Params, &p, 4);
            try enc.launchThreadgroups(ticket, .{ m * HC_C, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        if (with_inject) {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_inject_f32);
            try enc.setBuffer(self.scratch_arena.buf.raw, inj_dst_off, 0);
            try enc.setBuffer(self.weights.arena.buf.raw, hc.inject_bf16_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 2);
            const p: QsHintGemmF32Params = .{ .B = m, .M = HC_C, .K = HC_DIM, .y_stride_elems = HC_C, .x_stride_elems = HC_DIM };
            try enc.setValue(QsHintGemmF32Params, &p, 3);
            try enc.launchThreadgroups(ticket, .{ m, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        // xn [m, 8192] -> FWHT (skipped when fused hc_comb_norm_fwht already wrote rot!) -> hc_dn [256, 8192]
        if (!xn_rot_ready) {
            try self.encodeFwht(cb, ticket, m, HC_DIM, s.xn_off, HC_DIM, use_wmma, with_inject, dispatches);
        }
        try self.encodeHintDense(cb, ticket, m, hc.hc_dn, s.hc_mid_off, 256, 0, use_wmma, with_inject and xn_rot_ready, dispatches);

        // hc_mid [m, 256] -> silu(0.25*x) + FWHT + i8 quant -> fused hc_up_mix [8192, 256] -> cur_f32 [m, 2048]
        // (ZERO hc_gate [m, 8192] DRAM write or read!)
        {
            var enc = try cb.beginCompute();
            const p: QsHintRotParams = .{ .M = m, .K = 256, .x_row_stride = 256, .y_row_stride = 256 };
            try enc.bindPipeline(ticket, self.p_scalesilu_fwht_q8);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.hc_mid_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 2);
            try enc.setValue(QsHintRotParams, &p, 3);
            try enc.launchThreadgroups(ticket, .{ m, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        {
            var enc = try cb.beginCompute();
            const p: QsRdnaHintHcUpMixParams = .{ .M = m, .dim = H };
            if (use_wmma and rstd_ready) {
                const use_w256 = (self.arch == .gfx1151);
                const hc_pipe = if (use_w256)
                    ((if (is_mtp_b8) self.p_mtp_hc_up_mix_rn_w256 else self.p_hc_up_mix_rn_w256) orelse return error.UnsupportedOperation)
                else
                    (if (is_mtp_b8) self.p_mtp_hc_up_mix_rn_wmma else self.p_hc_up_mix_rn_wmma);
                try enc.bindPipeline(ticket, hc_pipe);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 1);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.w_off, 2);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.m_off, 3);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.s_off, 4);
                try enc.setBuffer(self.scratch_arena.buf.raw, res_hc_src_off, 5);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 6);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.hc_rstd_off, 7);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_norm_off, 8);
                try enc.setValue(QsRdnaHintHcUpMixParams, &p, 9);
                const gx: u32 = ((m + 63) / 64) * (if (use_w256) (H / 128) else (H / 64));
                const tg: u32 = if (use_w256) 256 else 128;
                try enc.launchThreadgroups(ticket, .{ gx, 1, 1 }, .{ tg, 1, 1 });
            } else if (use_wmma) {
                try enc.bindPipeline(ticket, if (is_mtp_b8) self.p_mtp_hc_up_mix_wmma else self.p_hc_up_mix_wmma);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 1);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.w_off, 2);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.m_off, 3);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.s_off, 4);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 5);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 6);
                try enc.setValue(QsRdnaHintHcUpMixParams, &p, 7);
                const gx: u32 = ((m + 63) / 64) * (H / 64);
                try enc.launchThreadgroups(ticket, .{ gx, 1, 1 }, .{ 128, 1, 1 });
            } else if (m == 1) {
                try enc.bindPipeline(ticket, if (is_mtp_b8) self.p_mtp_hc_up_mix_q8_m1 else self.p_hc_up_mix_q8_m1);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 1);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.w_off, 2);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.m_off, 3);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.s_off, 4);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 5);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 6);
                try enc.setValue(QsRdnaHintHcUpMixParams, &p, 7);
                try enc.launchThreadgroups(ticket, .{ H / 2, 1, 1 }, .{ 32, 1, 1 });
            } else if (m <= 4) {
                try enc.bindPipeline(ticket, if (is_mtp_b8) self.p_mtp_hc_up_mix_q8_m4 else self.p_hc_up_mix_q8_m4);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 1);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.w_off, 2);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.m_off, 3);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.s_off, 4);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 5);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 6);
                try enc.setValue(QsRdnaHintHcUpMixParams, &p, 7);
                try enc.launchThreadgroups(ticket, .{ H / 2, 1, 1 }, .{ 32, 1, 1 });
            } else {
                try enc.bindPipeline(ticket, if (is_mtp_b8) self.p_mtp_hc_up_mix_q8 else self.p_hc_up_mix_q8);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 1);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.w_off, 2);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.m_off, 3);
                try enc.setBuffer(self.weights.arena.buf.raw, hc.hc_up.s_off, 4);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 5);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 6);
                try enc.setValue(QsRdnaHintHcUpMixParams, &p, 7);
                try enc.launchThreadgroups(ticket, .{ H / 8, 1, 1 }, .{ 128, 1, 1 });
            }
            enc.end();
            dispatches.* += 1;
        }
        // Rotate cur_f32 [m, 2048] -> rot_q/rot_s (4-wave packed!)
        try self.encodeFwht(cb, ticket, m, H, s.cur_f32_off, H, true, false, dispatches);
    }

    fn encodeHcPreMix(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        m: u32,
        hc: rdna_hint_weights.RdnaHintHcWeights,
        inj_dst_off: u64,
        do_norm: bool,
        xn_rot_ready: bool,
        rstd_ready: bool,
        with_inject: bool,
        use_wmma: bool,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        return self.encodeHcPreMixFrom(cb, ticket, m, hc, self.scratch.res_hc_off, inj_dst_off, do_norm, xn_rot_ready, rstd_ready, with_inject, use_wmma, dispatches);
    }

    /// Populates built-in HINT8 MTP layer (`state_idx = full_attn_layers = 10`) KV + QSA IK/IP
    /// caches for `m_p` positions `pos0 .. pos0 + m_p - 1` (KV-fill only: skips `q_proj`, attn,
    /// `o_proj`, MoE, `final_hc`, `lm_head`). Preserves trunk `s.res_hc_off`, `s.lmhead_off`, `s.samp_out_off`.
    fn encodeMtpPrefillPiece(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        slot: u32,
        m_p: u32,
        pos0: u32,
        emb_src_off: u64,
        h_in_state: bool,
        h_src_off: u64,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        const mtp = self.weights.mtp orelse return;
        if (m_p == 0 or self.slot_layout.mtp_attn_layers == 0) return;
        const s = self.scratch;
        const sl = self.slots[slot];
        const chip = self.arch.toTargetChip();
        const use_wmma_m = hint_policy.selectHintRegime(chip, .dense, 8, m_p) == .wmma_inline_i8;
        const use_wmma_4m = hint_policy.selectHintRegime(chip, .dense, 8, m_p * 4) == .wmma_inline_i8;

        // 1. RMSNorm emb ([m_p, 2048]) & h_in ([m_p, 8192]) concurrently.
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_rmsnorm);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, emb_src_off, 1);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.pre_fc_norm_emb_f32_off, 2);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.dummy_q8_off, 3);
            const p: RmsNormQ8Params = .{ .B = m_p, .dim = H, .write_q8 = 0, .eps = self.cfg.rms_norm_eps };
            try enc.setValue(RmsNormQ8Params, &p, 4);
            try enc.launchThreadgroups(ticket, .{ m_p, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        {
            var enc = try cb.beginComputeConcurrent();
            try enc.bindPipeline(ticket, self.p_hc_norm);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 0);
            try enc.setBuffer(if (h_in_state) self.state_arena.buf.raw else self.scratch_arena.buf.raw, h_src_off, 1);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.pre_fc_norm_hid_f32_off, 2);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.dummy_q8_off, 3);
            const p: HcNormQ8Params = .{ .B = m_p, .dim = H, .write_q8 = 0, .eps = self.cfg.rms_norm_eps };
            try enc.setValue(HcNormQ8Params, &p, 4);
            try enc.launchThreadgroups(ticket, .{ m_p * HC_C, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }

        // 2. fc_emb(fwht(en)) -> s.block_out_off [m_p, 2048]; fc_hid(fwht(hn)) -> s.qkv_conv_off [m_p*4, 2048]
        try self.encodeFwht(cb, ticket, m_p, H, s.cur_f32_off, H, use_wmma_m, false, dispatches);
        try self.encodeHintDense(cb, ticket, m_p, mtp.fc_emb, s.block_out_off, H, 0, use_wmma_m, false, dispatches);

        try self.encodeFwht(cb, ticket, m_p * HC_C, H, s.xn_off, H, use_wmma_4m, false, dispatches);
        try self.encodeHintDense(cb, ticket, m_p * HC_C, mtp.fc_hid, s.qkv_conv_off, H, 0, use_wmma_4m, false, dispatches);

        // 3. res_hc_mtp = hp + ep -> s.qkvz_off [m_p, 8192] (preserves trunk s.res_hc_off, disjoint from s.qkv_conv_off and s.qsa_*)
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_mtp_eh_add);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.block_out_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off, 2);
            const p: QsHintMtpEhAddParams = .{ .M = m_p, .dim = H };
            try enc.setValue(QsHintMtpEhAddParams, &p, 3);
            const total4 = m_p * HC_C * (H / 4);
            try enc.launchThreadgroups(ticket, .{ (total4 + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }

        // 4. mtp.layer.attn_hc pre-mix -> s.cur_f32_off + rot
        try self.encodeHcPreMixFrom(cb, ticket, m_p, mtp.layer.attn_hc, s.qkvz_off, s.inject_off, true, false, false, false, use_wmma_m, dispatches);

        // 5. K, V, Indexer QK only (skip Q!) -> KV16 + QSA IK/IP at state_idx = full_attn_layers (10)
        try self.encodeHintDense(cb, ticket, m_p, mtp.layer.k_proj, s.qsa_k_off, 512, 0, use_wmma_m, false, dispatches);
        try self.encodeHintDense(cb, ticket, m_p, mtp.layer.v_proj, s.qsa_v_off, 512, 0, use_wmma_m, true, dispatches);
        try self.encodeHintDense(cb, ticket, m_p, mtp.layer.index_qk, s.qsa_iqk_off, 640, 0, use_wmma_m, true, dispatches);

        const mtp_qsa_idx: u64 = self.slot_layout.full_attn_layers;
        const one_kv_plane = self.slot_layout.one_kv_plane_bytes;
        const kv_off = sl.kv_base_off + mtp_qsa_idx * (one_kv_plane * 2);
        const ik_off = sl.qsa_ik_base_off + mtp_qsa_idx * self.slot_layout.one_qsa_ik_bytes;
        const ip_off = sl.qsa_idx_base_off + mtp_qsa_idx * self.slot_layout.one_qsa_idx_bytes;
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_qsa_qk_rope);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_q_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_gate_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off, 2);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_k_off, 3);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_v_off, 4);
            try enc.setBuffer(self.state_arena.buf.raw, kv_off, 5);
            try enc.setBuffer(self.state_arena.buf.raw, kv_off + one_kv_plane, 6);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.q_norm_f32_off, 7);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.k_norm_f32_off, 8);
            try enc.setValue(@TypeOf(pos0), &pos0, 9);
            try enc.setValue(@TypeOf(m_p), &m_p, 10);
            try enc.launchThreadgroups(ticket, .{ m_p * 18, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        {
            var enc = try cb.beginComputeConcurrent();
            try enc.bindPipeline(ticket, self.p_qsa_iprep);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_iqk_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_iq_off, 1);
            try enc.setBuffer(self.state_arena.buf.raw, ik_off, 2);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.idx_q_norm_f32_off, 3);
            const p: QsaIprepParams = .{ .B = m_p, .pos0 = pos0, .rope_theta = self.cfg.rope_theta, .eps = self.cfg.rms_norm_eps };
            try enc.setValue(QsaIprepParams, &p, 4);
            try enc.launchThreadgroups(ticket, .{ m_p * 5, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        const first_blk = pos0 / 4;
        const last_full_blk = (pos0 + m_p) / 4;
        if (last_full_blk > first_blk) {
            const n_pool = last_full_blk - first_blk;
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_qsa_pool);
            try enc.setBuffer(self.state_arena.buf.raw, ip_off, 0);
            try enc.setBuffer(self.state_arena.buf.raw, ik_off, 1);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.idx_k_norm_f32_off, 2);
            const p: QsaPoolF16Params = .{ .first_block = first_blk, .n_blocks = n_pool, .rope_theta = self.cfg.rope_theta, .eps = self.cfg.rms_norm_eps };
            try enc.setValue(QsaPoolF16Params, &p, 3);
            try enc.launchThreadgroups(ticket, .{ n_pool, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
    }

    /// Single-token (`B=1`) built-in HINT8 MTP step at `pos`:
    ///   - `do_lm_head == false`: KV-fill only (skips `q_proj`, attn, `o_proj`, MoE, `final_hc`, `lm_head`)
    ///   - `do_lm_head == true`: full 1-layer MTP QSA+MoE -> saves `h_next` into `sl.mtp_h_tmp_off` ->
    ///     `mtp.final_hc` + 64K draft `lm_head` (`trunk_bits`) + `qs_fus__llm_greedy_argmax_f32` -> `argmax_out_off`.
    fn encodeMtpStep(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        slot: u32,
        pos: u32,
        h_in_off: u64,
        emb_off: u64,
        do_lm_head: bool,
        argmax_out_off: u64,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        const mtp = self.weights.mtp orelse return error.InvalidRoute;
        if (slot >= self.slots.len) return error.InvalidSlot;
        if (pos >= self.context_window) return error.InvalidTokenCount;

        const s = self.scratch;
        const sl = self.slots[slot];
        const one_tok: u32 = 1;

        // 1. RMSNorm emb ([1, 2048]) & h_in ([1, 8192]) concurrently.
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_rmsnorm);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, emb_off, 1);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.pre_fc_norm_emb_f32_off, 2);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.dummy_q8_off, 3);
            const p: RmsNormQ8Params = .{ .B = 1, .dim = H, .write_q8 = 0, .eps = self.cfg.rms_norm_eps };
            try enc.setValue(RmsNormQ8Params, &p, 4);
            try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        {
            var enc = try cb.beginComputeConcurrent();
            try enc.bindPipeline(ticket, self.p_hc_norm);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 0);
            try enc.setBuffer(self.state_arena.buf.raw, h_in_off, 1);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.pre_fc_norm_hid_f32_off, 2);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.dummy_q8_off, 3);
            const p: HcNormQ8Params = .{ .B = 1, .dim = H, .write_q8 = 0, .eps = self.cfg.rms_norm_eps };
            try enc.setValue(HcNormQ8Params, &p, 4);
            try enc.launchThreadgroups(ticket, .{ HC_C, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }

        // 2. fc_emb(fwht(en)) -> ep [1, 2048]; fc_hid(fwht(hn)) -> hp [4, 2048]
        try self.encodeFwht(cb, ticket, 1, H, s.cur_f32_off, H, false, false, dispatches);
        try self.encodeHintDense(cb, ticket, 1, mtp.fc_emb, s.block_out_off, H, 0, false, false, dispatches);

        try self.encodeFwht(cb, ticket, HC_C, H, s.xn_off, H, false, false, dispatches);
        try self.encodeHintDense(cb, ticket, HC_C, mtp.fc_hid, s.qkv_conv_off, H, 0, false, false, dispatches);

        // 3. res_hc = hp + ep -> s.res_hc_off [1, 8192]
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_mtp_eh_add);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.block_out_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 2);
            const p: QsHintMtpEhAddParams = .{ .M = 1, .dim = H };
            try enc.setValue(QsHintMtpEhAddParams, &p, 3);
            try enc.launchThreadgroups(ticket, .{ (HC_DIM / 4 + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }

        // 4. mtp.layer.attn_hc pre-mix
        try self.encodeHcPreMix(cb, ticket, 1, mtp.layer.attn_hc, s.inject_off, true, false, false, do_lm_head, false, dispatches);

        // 5. Q/K/V/Indexer QK (concurrent!)
        if (do_lm_head) {
            try self.encodeHintDense(cb, ticket, 1, mtp.layer.q_proj, s.qkvz_off, 8192, 0, false, false, dispatches);
            try self.encodeHintDense(cb, ticket, 1, mtp.layer.k_proj, s.qsa_k_off, 512, 0, false, true, dispatches);
        } else {
            try self.encodeHintDense(cb, ticket, 1, mtp.layer.k_proj, s.qsa_k_off, 512, 0, false, false, dispatches);
        }
        try self.encodeHintDense(cb, ticket, 1, mtp.layer.v_proj, s.qsa_v_off, 512, 0, false, true, dispatches);
        try self.encodeHintDense(cb, ticket, 1, mtp.layer.index_qk, s.qsa_iqk_off, 640, 0, false, true, dispatches);

        const mtp_qsa_idx: u64 = self.slot_layout.full_attn_layers;
        const one_kv_plane = self.slot_layout.one_kv_plane_bytes;
        const kv_off = sl.kv_base_off + mtp_qsa_idx * (one_kv_plane * 2);
        const ik_off = sl.qsa_ik_base_off + mtp_qsa_idx * self.slot_layout.one_qsa_ik_bytes;
        const ip_off = sl.qsa_idx_base_off + mtp_qsa_idx * self.slot_layout.one_qsa_idx_bytes;

        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_qsa_qk_rope);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_q_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_gate_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off, 2);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_k_off, 3);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_v_off, 4);
            try enc.setBuffer(self.state_arena.buf.raw, kv_off, 5);
            try enc.setBuffer(self.state_arena.buf.raw, kv_off + one_kv_plane, 6);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.q_norm_f32_off, 7);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.k_norm_f32_off, 8);
            try enc.setValue(@TypeOf(pos), &pos, 9);
            try enc.setValue(@TypeOf(one_tok), &one_tok, 10);
            try enc.launchThreadgroups(ticket, .{ 18, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        {
            var enc = try cb.beginComputeConcurrent();
            try enc.bindPipeline(ticket, self.p_qsa_iprep);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_iqk_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_iq_off, 1);
            try enc.setBuffer(self.state_arena.buf.raw, ik_off, 2);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.idx_q_norm_f32_off, 3);
            const p: QsaIprepParams = .{ .B = 1, .pos0 = pos, .rope_theta = self.cfg.rope_theta, .eps = self.cfg.rms_norm_eps };
            try enc.setValue(QsaIprepParams, &p, 4);
            try enc.launchThreadgroups(ticket, .{ 5, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        const first_blk = pos / 4;
        const last_full_blk = (pos + 1) / 4;
        if (last_full_blk > first_blk) {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_qsa_pool);
            try enc.setBuffer(self.state_arena.buf.raw, ip_off, 0);
            try enc.setBuffer(self.state_arena.buf.raw, ik_off, 1);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.idx_k_norm_f32_off, 2);
            const p: QsaPoolF16Params = .{ .first_block = first_blk, .n_blocks = last_full_blk - first_blk, .rope_theta = self.cfg.rope_theta, .eps = self.cfg.rms_norm_eps };
            try enc.setValue(QsaPoolF16Params, &p, 3);
            try enc.launchThreadgroups(ticket, .{ last_full_blk - first_blk, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }

        if (!do_lm_head) return;

        // 6. Sparse QSA Score/TopK + Attn + Combine + O-proj
        const nv_grp: u32 = (pos + 1) / 4;
        if (nv_grp > QSA_KEEP_BLOCKS) {
            const score_grid_x = rdna_attn.qsaScoreGridX(self.arch.usesWave1Prefill(), 1, nv_grp) catch return error.InvalidShape;
            {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, self.p_qsa_score);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_iq_off, 0);
                try enc.setBuffer(self.state_arena.buf.raw, ip_off, 1);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_scores_off, 2);
                try enc.setValue(@TypeOf(pos), &pos, 3);
                try enc.setValue(@TypeOf(one_tok), &one_tok, 4);
                try enc.setValue(@TypeOf(s.score_stride), &s.score_stride, 5);
                try enc.setValue(@TypeOf(nv_grp), &nv_grp, 6);
                try enc.launchThreadgroups(ticket, .{ score_grid_x, 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                dispatches.* += 1;
            }
            {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, self.p_qsa_topk);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_scores_off, 0);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_topk_off, 1);
                try enc.setValue(@TypeOf(pos), &pos, 2);
                try enc.setValue(@TypeOf(one_tok), &one_tok, 3);
                try enc.setValue(@TypeOf(s.score_stride), &s.score_stride, 4);
                try enc.setValue(@TypeOf(nv_grp), &nv_grp, 5);
                try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1024, 1, 1 });
                enc.end();
                dispatches.* += 1;
            }
        }
        const scale: f32 = QSA_SCALE;
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_qsa_attn_dec);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_q_off, 0);
            try enc.setBuffer(self.state_arena.buf.raw, kv_off, 1);
            try enc.setBuffer(self.state_arena.buf.raw, kv_off + one_kv_plane, 2);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_topk_off, 3);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_part_o_off, 4);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_part_ml_off, 5);
            try enc.setValue(@TypeOf(pos), &pos, 6);
            try enc.setValue(@TypeOf(one_tok), &one_tok, 7);
            try enc.setValue(@TypeOf(scale), &scale, 8);
            try enc.launchThreadgroups(ticket, .{ 2 * QSA_SPLIT_CHUNKS, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_qsa_combine);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_gate_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_part_o_off, 2);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_part_ml_off, 3);
            try enc.setValue(@TypeOf(pos), &pos, 4);
            try enc.setValue(@TypeOf(one_tok), &one_tok, 5);
            try enc.launchThreadgroups(ticket, .{ 16, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        try self.encodeFwht(cb, ticket, 1, 4096, s.qkv_conv_off, 4096, false, false, dispatches);
        try self.encodeHintDense(cb, ticket, 1, mtp.layer.o_proj, s.block_out_off, H, 0, false, false, dispatches);

        // 7. Fused HC Combine + MLP HC Norm + Next Inject Partials + FWHT (i8) -> MLP HC Pre-Mix
        {
            var enc = try cb.beginCompute();
            const p: QsHintHcCombNormParams = .{
                .B = 1,
                .dim = H,
                .inject_stride_elems = HC_C,
                .shexp_gate_stride_elems = 4,
                .has_shexp = 0,
                .write_norm = 1,
                .eps = self.cfg.rms_norm_eps,
            };
            try enc.bindPipeline(ticket, self.p_hc_comb_fwht_inj_q8);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.block_out_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.inject_off, 2);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_out_off, 3);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_gate_off, 4);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.mlp_hc.hc_norm_off, 5);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 6);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 7);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 8);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.mlp_hc.inject_bf16_off, 9);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.inject_off_b, 10);
            try enc.setValue(QsHintHcCombNormParams, &p, 11);
            try enc.launchThreadgroups(ticket, .{ HC_C, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        try self.encodeHcPreMix(cb, ticket, 1, mtp.layer.mlp_hc, s.inject_off_b, false, true, false, false, false, dispatches);

        // 8. Router + Shared Expert + Routed MoE (HINT8 W8A8 v_dot4_i32_iu8!)
        try self.encodeGemvBf16Fast(cb, ticket, 1, MOE_E, H, s.moe_logits_off, mtp.layer.router_bf16_off, s.cur_f32_off, MOE_E, H, false, dispatches);
        try self.encodeHintDense(cb, ticket, 1, mtp.layer.shexp_gate_proj, s.shexp_gu_off, 1024, 0, false, true, dispatches);
        try self.encodeHintDense(cb, ticket, 1, mtp.layer.shexp_up_proj, s.shexp_gu_off, 1024, 512, false, true, dispatches);
        {
            var enc = try cb.beginComputeConcurrent();
            try enc.bindPipeline(ticket, self.p_rowdot);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_gate_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 1);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.shexp_gate_f32_off, 2);
            const p: RowDotParams = .{ .B = 1, .K = H, .out_stride_elems = 4 };
            try enc.setValue(RowDotParams, &p, 3);
            try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_moe_router);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ids_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_w_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_logits_off, 2);
            const p: MoeRouterParams = .{ .B = 1 };
            try enc.setValue(MoeRouterParams, &p, 3);
            try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_mtp_moe_dec_gu_q8_k64);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ids_off, 2);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.exp_gu.w_off, 3);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.exp_gu.m_off, 4);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.exp_gu.s_off, 5);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_gu_off, 6);
            const p: QsRdnaHintMoeDecParams = .{ .M = 1, .N = 1024, .K = H, .top_k = MOE_TOPK, .x_stride = H, .y_stride = 1024 };
            try enc.setValue(QsRdnaHintMoeDecParams, &p, 7);
            try enc.launchThreadgroups(ticket, .{ MOE_TOPK * 1024, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        try self.encodeSwigluFwht(cb, ticket, MOE_TOPK, MOE_INTER, s.moe_gu_off, 1024, s.moe_mid_rot_off, s.moe_mid_s_off, false, dispatches);
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_mtp_moe_dec_dn_q8_w1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_mid_rot_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_mid_s_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ids_off, 2);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_w_off, 3);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.exp_dn.w_off, 4);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.exp_dn.m_off, 5);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.layer.exp_dn.s_off, 6);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.block_out_off, 7);
            const p: QsRdnaHintMoeDecParams = .{ .M = 1, .N = H, .K = MOE_INTER, .top_k = MOE_TOPK, .x_stride = MOE_INTER, .y_stride = H };
            try enc.setValue(QsRdnaHintMoeDecParams, &p, 8);
            try enc.launchThreadgroups(ticket, .{ H / 2, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        try self.encodeSwigluFwht(cb, ticket, 1, MOE_INTER, s.shexp_gu_off, 1024, s.rot_q_off, s.rot_s_off, true, dispatches);
        try self.encodeHintDense(cb, ticket, 1, mtp.layer.shexp_down_proj, s.shexp_out_off, H, 0, false, false, dispatches);

        // 9. Combine MoE + Shexp -> res_hc + final_hc_norm -> xn; save h_next -> sl.mtp_h_tmp_off
        {
            var enc = try cb.beginCompute();
            const p: QsHintHcCombNormParams = .{
                .B = 1,
                .dim = H,
                .inject_stride_elems = 16,
                .shexp_gate_stride_elems = 4,
                .has_shexp = 1,
                .write_norm = 1,
                .eps = self.cfg.rms_norm_eps,
            };
            try enc.bindPipeline(ticket, self.p_hc_comb_inj_f32);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.block_out_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.inject_off_b, 2);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_out_off, 3);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_gate_off, 4);
            try enc.setBuffer(self.weights.arena.buf.raw, mtp.final_hc_norm_off, 5);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 6);
            try enc.setValue(QsHintHcCombNormParams, &p, 7);
            try enc.launchThreadgroups(ticket, .{ HC_C, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_copy_strided);
            try enc.setBuffer(self.state_arena.buf.raw, sl.mtp_h_tmp_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 1);
            const p: CopyStridedParams = .{ .B = 1, .cols = HC_DIM, .src_stride = HC_DIM, .dst_stride = HC_DIM };
            try enc.setValue(CopyStridedParams, &p, 2);
            try enc.launchThreadgroups(ticket, .{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }

        // 10. MTP Final HC + Fused 64K Draft-Only S4 LM Head + GPU Argmax!
        const mtp_final_hc: rdna_hint_weights.RdnaHintHcWeights = .{
            .hc_norm_off = mtp.final_hc_norm_off,
            .hc_dn = mtp.final_hc_dn,
            .hc_up = mtp.final_hc_up,
            .inject_bf16_off = 0,
        };
        try self.encodeHcPreMix(cb, ticket, 1, mtp_final_hc, s.inject_off, false, false, false, false, false, dispatches);
        const draft_rows: u32 = @min(self.cfg.vocab_size, LMH_DRAFT_ROWS);
        if (self.lmh_draft_s4_arena) |s4a| {
            const n_parts: u32 = (self.lmh_draft_s4_rows + 31) / 32;
            const part_idx_off = s.lmhead_off + align256(@as(u64, n_parts) * 4);
            const p_am: QsRdnaHintLmhArgmaxParams = .{ .M = 1, .N = self.lmh_draft_s4_rows, .K = H, .n_parts = n_parts };
            {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, self.p_lmh_draft_s4_argmax_m1);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 1);
                try enc.setBuffer(s4a.buf.raw, 0, 2);
                try enc.setBuffer(s4a.buf.raw, self.lmh_draft_s4_s_off, 3);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.lmhead_off, 4);
                try enc.setBuffer(self.scratch_arena.buf.raw, part_idx_off, 5);
                try enc.setValue(QsRdnaHintLmhArgmaxParams, &p_am, 6);
                try enc.launchThreadgroups(ticket, .{ n_parts, 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                dispatches.* += 1;
            }
            {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, self.p_lmhead_argmax_reduce);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.lmhead_off, 0);
                try enc.setBuffer(self.scratch_arena.buf.raw, part_idx_off, 1);
                try enc.setBuffer(self.scratch_arena.buf.raw, argmax_out_off, 2);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.argmax_val_off, 3);
                try enc.setValue(QsRdnaHintLmhArgmaxParams, &p_am, 4);
                try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                dispatches.* += 1;
            }
        } else {
            try self.encodeHintDenseExt(cb, ticket, 1, self.weights.lm_head, s.lmhead_off, draft_rows, 0, draft_rows, false, false, dispatches);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_argmax);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.lmhead_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, argmax_out_off, 1);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.argmax_val_off, 2);
            const p: QsArgmaxParams = .{ .B = 1, .V = draft_rows };
            try enc.setValue(QsArgmaxParams, &p, 3);
            try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
    }


    fn encodeForwardChunk(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        slot: u32,
        m: u32,
        pos0: u32,
        lm_rows: u32, // 0 = no lm_head, 1 = last token only, m = all tokens (<= 8)
        run_samp_topk: bool,
        is_verify: bool,
        run_argmax: bool,
        defer_mtp_prefill: bool,
        dispatches_out: *u32,
    ) RdnaHintExecutorError!void {
        const s = self.scratch;
        const sl = &self.slots[slot];
        const chip = self.arch.toTargetChip();
        const use_dense_wmma = hint_policy.selectHintRegime(chip, .dense, self.weights.trunk_bits, m) == .wmma_inline_i8;
        const use_moe_wmma = hint_policy.selectHintRegime(chip, .moe, self.weights.expert_bits, m) == .wmma_inline_i8;

        var dispatches: u32 = 0;

        // 0a. MTP boundary carry (`pos0 > 0`, pair `(sl.mtp_h_off [pos0-1], emb[0] [pos0])`)
        //     BEFORE `init_hc` overwrites `res_hc_off`.
        if (!is_verify and self.weights.mtp != null and self.slot_layout.mtp_attn_layers > 0 and
            sl.mtp_observe_enabled and pos0 > 0 and sl.mtp_h_valid and sl.mtp_h_pos == pos0 - 1)
        {
            try self.encodeMtpPrefillPiece(cb, ticket, slot, 1, pos0 - 1, s.emb_off, true, sl.mtp_h_off, &dispatches);
        }

        // 0b. Broadcast emb [m, 2048] -> res_hc [m, 4, 2048]
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_init_hc);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 0);
            try enc.setBuffer(self.scratch_arena.buf.raw, s.emb_off, 1);
            const p: InitHcParams = .{ .B = m, .dim = H };
            try enc.setValue(InitHcParams, &p, 2);
            try enc.launchThreadgroups(ticket, .{ (m * H + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches += 1;
        }

        const one_kv_plane = self.slot_layout.one_kv_plane_bytes;
        const one_kv_layer = one_kv_plane * 2;
        const one_qsa_ik = self.slot_layout.one_qsa_ik_bytes;
        const one_qsa_ip = self.slot_layout.one_qsa_idx_bytes;
        const one_conv_state = self.slot_layout.one_conv_state_bytes;
        const one_ple_state = self.slot_layout.one_ple_state_bytes;

        var gdn_idx: u32 = 0;
        var qsa_idx: u32 = 0;
        var ple_idx: u32 = 0;
        var hc_norm_ready = false;
        var xn_rot_ready = false;
        var hc_rstd_ready = false;
        var inj_ping: u1 = 0;
        var inj_stride: u32 = 4;
        var inj_ready = false;

        for (self.weights.layers, 0..) |layer, li| {
            // Optional PLE injection BEFORE layer attn_hc
            if (layer.has_ple and self.cfg.has_ple) {
                try self.encodeFwht(cb, ticket, m, H, s.ple_emb_off, H, use_dense_wmma, false, &dispatches);
                try self.encodeHintDense(cb, ticket, m, layer.ple_key, s.ple_key_off, HC_DIM, 0, use_dense_wmma, false, &dispatches);
                try self.encodeHintDense(cb, ticket, m, layer.ple_val, s.ple_val_off, H, 0, use_dense_wmma, true, &dispatches);

                // Norm key & query
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_hc_norm);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_normed_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_key_off, 1);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.ple_norm_key_f32_off, 2);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.dummy_q8_off, 3);
                    const p: HcNormQ8Params = .{ .B = m, .dim = H, .write_q8 = 0, .eps = self.cfg.rms_norm_eps };
                    try enc.setValue(HcNormQ8Params, &p, 4);
                    try enc.launchThreadgroups(ticket, .{ m * HC_C, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                {
                    var enc = try cb.beginComputeConcurrent();
                    try enc.bindPipeline(ticket, self.p_hc_norm);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_query_n_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 1);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.ple_norm_query_f32_off, 2);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.dummy_q8_off, 3);
                    const p: HcNormQ8Params = .{ .B = m, .dim = H, .write_q8 = 0, .eps = self.cfg.rms_norm_eps };
                    try enc.setValue(HcNormQ8Params, &p, 4);
                    try enc.launchThreadgroups(ticket, .{ m * HC_C, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                // PLE Gate
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_ple_gate);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_gated_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_normed_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_query_n_off, 2);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_val_off, 3);
                    const p: PleGateParams = .{ .B = m, .dim = H };
                    try enc.setValue(PleGateParams, &p, 4);
                    try enc.launchThreadgroups(ticket, .{ m * HC_C, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                // PLE Norm Conv
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_hc_norm);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_normed_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_gated_off, 1);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.ple_norm_conv_f32_off, 2);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.dummy_q8_off, 3);
                    const p: HcNormQ8Params = .{ .B = m, .dim = H, .write_q8 = 0, .eps = self.cfg.rms_norm_eps };
                    try enc.setValue(HcNormQ8Params, &p, 4);
                    try enc.launchThreadgroups(ticket, .{ m * HC_C, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                // PLE Conv1d + SiLU + Residual Add into res_hc
                // Prefill (m > 8): lifted 2-dispatch `pf_misc_ple_conv` (~20x faster than 256x serial loop!)
                const ple_st_off = sl.ple_state_base_off + @as(u64, ple_idx) * one_ple_state;
                if (m > 8) {
                    const mode0: u32 = 0;
                    const mode1: u32 = 1;
                    // `pf_misc_ple_conv` accepts <= 2048 rows per launch; slice larger prefill chunks cleanly.
                    var ple_off: u32 = 0;
                    while (ple_off < m) : (ple_off += 2048) {
                        const pc: u32 = @min(m - ple_off, 2048);
                        const row_byte_off: u64 = @as(u64, ple_off) * HC_DIM * 4;
                        {
                            var enc = try cb.beginCompute();
                            try enc.bindPipeline(ticket, self.p_pf_ple_conv);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off + row_byte_off, 0);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_gated_off + row_byte_off, 1);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_normed_off + row_byte_off, 2);
                            try enc.setBuffer(self.state_arena.buf.raw, ple_st_off, 3);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.ple_conv1d_f16_off, 4);
                            try enc.setValue(@TypeOf(pc), &pc, 5);
                            try enc.setValue(@TypeOf(mode0), &mode0, 6);
                            try enc.launchThreadgroups(ticket, .{ pc * 8, 1, 1 }, .{ 256, 1, 1 });
                            enc.end();
                            dispatches += 1;
                        }
                        {
                            var enc = try cb.beginCompute();
                            try enc.bindPipeline(ticket, self.p_pf_ple_conv);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off + row_byte_off, 0);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_gated_off + row_byte_off, 1);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_normed_off + row_byte_off, 2);
                            try enc.setBuffer(self.state_arena.buf.raw, ple_st_off, 3);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.ple_conv1d_f16_off, 4);
                            try enc.setValue(@TypeOf(pc), &pc, 5);
                            try enc.setValue(@TypeOf(mode1), &mode1, 6);
                            try enc.launchThreadgroups(ticket, .{ 8, 1, 1 }, .{ 256, 1, 1 });
                            enc.end();
                            dispatches += 1;
                        }
                    }
                } else {
                    const ple_ck1_off = sl.ple_ckpt_base_off + @as(u64, ple_idx) * 9 * one_ple_state + one_ple_state;
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_ple_conv_add);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_gated_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ple_normed_off, 2);
                    try enc.setBuffer(self.state_arena.buf.raw, ple_st_off, 3);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.ple_conv1d_f16_off, 4);
                    try enc.setBuffer(self.state_arena.buf.raw, if (is_verify) ple_ck1_off else ple_st_off, 5);
                    const p: PleConvAddParams = .{ .B = m, .channels = HC_DIM, .write_checkpoints = if (is_verify) 1 else 0, ._pad = 0 };
                    try enc.setValue(PleConvAddParams, &p, 6);
                    try enc.launchThreadgroups(ticket, .{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                hc_norm_ready = false; // res_hc modified in-place
                xn_rot_ready = false;
                hc_rstd_ready = false;
                inj_ready = false;
                inj_stride = 4;
                ple_idx += 1;
            }

            // A. Attention / GDN Hyper-Connection Pre-Mix
            const attn_inj_off = if (inj_ping == 0) s.inject_off else s.inject_off_b;
            try self.encodeHcPreMix(cb, ticket, m, layer.attn_hc, attn_inj_off, !hc_norm_ready, xn_rot_ready, hc_rstd_ready, !inj_ready, use_dense_wmma, &dispatches);
            if (!inj_ready) inj_stride = 4;

            // B. Sequence Mixer (QSA or GDN)
            if (layer.is_full_attn) {
                const kv_off = sl.kv_base_off + @as(u64, qsa_idx) * one_kv_layer;
                const ik_off = sl.qsa_ik_base_off + @as(u64, qsa_idx) * one_qsa_ik;
                const ip_off = sl.qsa_idx_base_off + @as(u64, qsa_idx) * one_qsa_ip;

                // Q, K, V, Indexer QK all read current rotated `cur` and write disjoint buffers -> overlap!
                try self.encodeHintDense(cb, ticket, m, layer.q_proj, s.qkvz_off, 8192, 0, use_dense_wmma, false, &dispatches);
                try self.encodeHintDense(cb, ticket, m, layer.k_proj, s.qsa_k_off, 512, 0, use_dense_wmma, true, &dispatches);
                try self.encodeHintDense(cb, ticket, m, layer.v_proj, s.qsa_v_off, 512, 0, use_dense_wmma, true, &dispatches);
                try self.encodeHintDense(cb, ticket, m, layer.index_qk, s.qsa_iqk_off, 640, 0, use_dense_wmma, true, &dispatches);

                // QK-norm + RoPE + F16 KV write
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_qsa_qk_rope);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_q_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_gate_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off, 2);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_k_off, 3);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_v_off, 4);
                    try enc.setBuffer(self.state_arena.buf.raw, kv_off, 5);
                    try enc.setBuffer(self.state_arena.buf.raw, kv_off + one_kv_plane, 6);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.q_norm_f32_off, 7);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.k_norm_f32_off, 8);
                    try enc.setValue(@TypeOf(pos0), &pos0, 9);
                    try enc.setValue(@TypeOf(m), &m, 10);
                    try enc.launchThreadgroups(ticket, .{ m * 18, 1, 1 }, .{ 32, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }

                // QSA Indexer iprep + pool + score + topk (iprep overlaps with qsa_qk_rope!)
                // ABI (`qs_fusion_rdna_qwen4_aux.qk.hpp`): 0=iqk_in, 1=iq_out, 2=ik_cache, 3=q_norm, 4=p
                {
                    var enc = try cb.beginComputeConcurrent();
                    try enc.bindPipeline(ticket, self.p_qsa_iprep);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_iqk_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_iq_off, 1);
                    try enc.setBuffer(self.state_arena.buf.raw, ik_off, 2);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.idx_q_norm_f32_off, 3);
                    const p: QsaIprepParams = .{ .B = m, .pos0 = pos0, .rope_theta = self.cfg.rope_theta, .eps = self.cfg.rms_norm_eps };
                    try enc.setValue(QsaIprepParams, &p, 4);
                    try enc.launchThreadgroups(ticket, .{ m * 5, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                const end_pos = pos0 + m;
                const first_blk = pos0 / 4;
                const last_full_blk = end_pos / 4;
                if (last_full_blk > first_blk) {
                    const n_pool = last_full_blk - first_blk;
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_qsa_pool);
                    try enc.setBuffer(self.state_arena.buf.raw, ip_off, 0);
                    try enc.setBuffer(self.state_arena.buf.raw, ik_off, 1);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.idx_k_norm_f32_off, 2);
                    const p: QsaPoolF16Params = .{ .first_block = first_blk, .n_blocks = n_pool, .rope_theta = self.cfg.rope_theta, .eps = self.cfg.rms_norm_eps };
                    try enc.setValue(QsaPoolF16Params, &p, 3);
                    try enc.launchThreadgroups(ticket, .{ n_pool, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                // QSA sparse indexer score + topk in <= 512-row groups (matches `k_qsa_score` 64-subgroup
                // batched prologue max `QSA_SCORE_BATCHED_MAX_ROWS = 512` on `gfx1151` for chunk=2048).
                var g0: u32 = 0;
                while (g0 < m) : (g0 += 512) {
                    const nr: u32 = @min(@as(u32, 512), m - g0);
                    const gp: u32 = pos0 + g0;
                    const nv_grp: u32 = (gp + nr) / 4;
                    if (nv_grp <= QSA_KEEP_BLOCKS) continue;
                    const score_grid_x = rdna_attn.qsaScoreGridX(self.arch.usesWave1Prefill(), nr, nv_grp) catch return error.InvalidShape;
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_qsa_score);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_iq_off + @as(u64, g0) * 512 * 4, 0);
                        try enc.setBuffer(self.state_arena.buf.raw, ip_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_scores_off, 2);
                        try enc.setValue(@TypeOf(gp), &gp, 3);
                        try enc.setValue(@TypeOf(nr), &nr, 4);
                        try enc.setValue(@TypeOf(s.score_stride), &s.score_stride, 5);
                        try enc.setValue(@TypeOf(nv_grp), &nv_grp, 6);
                        try enc.launchThreadgroups(ticket, .{ score_grid_x, 1, 1 }, .{ 128, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_qsa_topk);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_scores_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_topk_off + @as(u64, g0) * 1024 * 4, 1);
                        try enc.setValue(@TypeOf(gp), &gp, 2);
                        try enc.setValue(@TypeOf(nr), &nr, 3);
                        try enc.setValue(@TypeOf(s.score_stride), &s.score_stride, 4);
                        try enc.setValue(@TypeOf(nv_grp), &nv_grp, 5);
                        try enc.launchThreadgroups(ticket, .{ nr, 1, 1 }, .{ 1024, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                }

                // QSA Attention (decode/verify vs prefill)
                const scale: f32 = QSA_SCALE;
                if (m <= 8) {
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_qsa_attn_dec);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_q_off, 0);
                        try enc.setBuffer(self.state_arena.buf.raw, kv_off, 1);
                        try enc.setBuffer(self.state_arena.buf.raw, kv_off + one_kv_plane, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_topk_off, 3);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_part_o_off, 4);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_part_ml_off, 5);
                        try enc.setValue(@TypeOf(pos0), &pos0, 6);
                        try enc.setValue(@TypeOf(m), &m, 7);
                        try enc.setValue(@TypeOf(scale), &scale, 8);
                        try enc.launchThreadgroups(ticket, .{ m * 2 * QSA_SPLIT_CHUNKS, 1, 1 }, .{ 256, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_qsa_combine);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_gate_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_part_o_off, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_part_ml_off, 3);
                        try enc.setValue(@TypeOf(pos0), &pos0, 4);
                        try enc.setValue(@TypeOf(m), &m, 5);
                        try enc.launchThreadgroups(ticket, .{ m * 16, 1, 1 }, .{ 32, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                } else if (self.arch == .gfx1151) {
                    // Sub-slice into <= 2048-row serial waves so sparse KV blocks stay resident in 32 MiB MALL (0-ULP bit-exact!).
                    const zero_u32: u32 = 0;
                    var q0: u32 = 0;
                    while (q0 < m) : (q0 += 2048) {
                        const sub_m: u32 = @min(@as(u32, 2048), m - q0);
                        const sub_pos0: u32 = pos0 + q0;
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_qsa_attn_pf);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off + @as(u64, q0) * 4096 * 4, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_q_off + @as(u64, q0) * 4096 * 4, 1);
                        try enc.setBuffer(self.state_arena.buf.raw, kv_off, 2);
                        try enc.setBuffer(self.state_arena.buf.raw, kv_off + one_kv_plane, 3);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_gate_off + @as(u64, q0) * 4096 * 4, 4);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_topk_off + @as(u64, q0) * 1024 * 4, 5);
                        try enc.setValue(@TypeOf(sub_pos0), &sub_pos0, 6);
                        try enc.setValue(@TypeOf(sub_m), &sub_m, 7);
                        try enc.setValue(@TypeOf(scale), &scale, 8);
                        try enc.setValue(@TypeOf(zero_u32), &zero_u32, 9);
                        try enc.launchThreadgroups(ticket, .{ ((sub_m + 1) / 2) * 2, 1, 1 }, .{ 128, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                } else {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_qsa_attn_pf);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_q_off, 1);
                    try enc.setBuffer(self.state_arena.buf.raw, kv_off, 2);
                    try enc.setBuffer(self.state_arena.buf.raw, kv_off + one_kv_plane, 3);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_gate_off, 4);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.qsa_topk_off, 5);
                    try enc.setValue(@TypeOf(pos0), &pos0, 6);
                    try enc.setValue(@TypeOf(m), &m, 7);
                    try enc.setValue(@TypeOf(scale), &scale, 8);
                    try enc.launchThreadgroups(ticket, .{ m * 2, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }

                // O-proj: attn_out [m, 4096] -> FWHT -> o_proj [2048, 4096] -> block_out [m, 2048]
                try self.encodeFwht(cb, ticket, m, 4096, s.qkv_conv_off, 4096, use_dense_wmma, false, &dispatches);
                try self.encodeHintDense(cb, ticket, m, layer.o_proj, s.block_out_off, H, 0, use_dense_wmma, false, &dispatches);
                qsa_idx += 1;
            } else {
                const gdn_st_off = self.gdnRingSlotOff(sl.*, gdn_idx, sl.gdn_ring_idx);
                const conv_st_off = sl.conv_state_base_off + @as(u64, gdn_idx) * one_conv_state;

                // GDN in_proj_qkv + in_proj_z + in_proj_ba write disjoint outputs -> overlap!
                // On gfx1151 prefill (`m > 8 and !is_verify`), `pf_gdn_scan_h_hf_f32` fuses conv4+SiLU+scan+RMSNorm*sigmoid(z)
                // directly from raw `qkvz_off` using only 32 WGs (16% of Halo CUs). When `m > 2048`, pipeline 2048-row
                // slices so `pf_gdn_scan_h_hf_f32(slice k)` overlaps concurrently with `in_proj_{qkv,z,ba}(slice k+1)`
                // and `pf_gdn_scan_h_hf_f32(last)` overlaps with `encodeFwht(0..last_off)` (0-ULP bit-exact!).
                const use_fused_gdn_h = (self.arch == .gfx1151 and m > 8 and !is_verify);
                var gdn_out_done = false;
                if (use_fused_gdn_h and m > 2048) {
                    const p_gdn_h = self.p_gdn_scan_h_hf_f32 orelse return error.UnsupportedOperation;
                    const p_ba = self.p_pf_gemm_bf16_ba orelse return error.UnsupportedOperation;
                    const pipe_step: u32 = 2048;
                    const n_slices: u32 = (m + pipe_step - 1) / pipe_step;
                    const n_blk_h: u64 = H / 256;
                    const n_blk_4k: u64 = 4096 / 256;
                    const mode1: u32 = 1;

                    // Helper closure pattern via inline loop:
                    // 1. Slice 0 in_proj_{qkv,z,ba}
                    {
                        const sub0: u32 = @min(pipe_step, m);
                        try self.encodeHintDenseFromRot(cb, ticket, sub0, layer.in_proj_qkv, s.rot_q_off, s.rot_s_off, s.qkvz_off, GDN_QKVZ_ELEMS, 0, null, true, false, &dispatches);
                        try self.encodeHintDenseFromRot(cb, ticket, sub0, layer.in_proj_z, s.rot_q_off, s.rot_s_off, s.qkvz_off, GDN_QKVZ_ELEMS, 8192, null, true, true, &dispatches);
                        var enc = try cb.beginComputeConcurrent();
                        try enc.bindPipeline(ticket, p_ba);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 0);
                        try enc.setValue(@TypeOf(sub0), &sub0, 1);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.in_proj_ba_bf16_off, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.ba_off, 3);
                        try enc.launchThreadgroups(ticket, .{ (sub0 + 31) / 32, 1, 1 }, .{ 128, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }

                    // 2. Slices k = 0 .. n_slices - 2: overlap scan(k) with in_proj(k+1)!
                    var k_sl: u32 = 0;
                    while (k_sl + 1 < n_slices) : (k_sl += 1) {
                        if (k_sl > 0) {
                            // Update conv_st from completed slice k_sl - 1 before scan(k_sl) reads it.
                            const prev_off: u64 = @as(u64, k_sl - 1) * pipe_step;
                            const prev_m: u32 = pipe_step;
                            var enc = try cb.beginCompute();
                            try enc.bindPipeline(ticket, self.p_pf_conv_c);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 0);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off + prev_off * GDN_QKVZ_ELEMS * 4, 1);
                            try enc.setBuffer(self.state_arena.buf.raw, conv_st_off, 2);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.conv1d_f32_off, 3);
                            try enc.setValue(@TypeOf(prev_m), &prev_m, 4);
                            try enc.setValue(@TypeOf(mode1), &mode1, 5);
                            try enc.launchThreadgroups(ticket, .{ 8, 1, 1 }, .{ 256, 1, 1 });
                            enc.end();
                            dispatches += 1;
                        }
                        const cur_off: u64 = @as(u64, k_sl) * pipe_step;
                        const cur_m: u32 = pipe_step;
                        const cur_qkvz = s.qkvz_off + cur_off * GDN_QKVZ_ELEMS * 4;
                        {
                            var enc = try cb.beginCompute();
                            try enc.bindPipeline(ticket, p_gdn_h);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off + cur_off * 4096 * 4, 0);
                            try enc.setBuffer(self.scratch_arena.buf.raw, cur_qkvz, 1);
                            try enc.setBuffer(self.scratch_arena.buf.raw, cur_qkvz + GDN_CONV_CH * 4, 2);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.ba_off + cur_off * 64 * 4, 3);
                            try enc.setBuffer(self.state_arena.buf.raw, gdn_st_off, 4);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.dt_bias_f32_off, 5);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.a_log_f32_off, 6);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.ssm_norm_f32_off, 7);
                            try enc.setValue(@TypeOf(cur_m), &cur_m, 8);
                            try enc.setBuffer(self.state_arena.buf.raw, conv_st_off, 9);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.conv1d_f32_off, 10);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.gdn_qk_rows_off, 11);
                            try enc.launchThreadgroups(ticket, .{ 32, 1, 1 }, .{ 128, 1, 1 });
                            enc.end();
                            dispatches += 1;
                        }
                        const nxt_off: u64 = @as(u64, k_sl + 1) * pipe_step;
                        const nxt_m: u32 = @min(pipe_step, m - @as(u32, @intCast(nxt_off)));
                        const nxt_rq = s.rot_q_off + nxt_off * H;
                        const nxt_rs = s.rot_s_off + nxt_off * n_blk_h * 4;
                        const nxt_qkvz = s.qkvz_off + nxt_off * GDN_QKVZ_ELEMS * 4;
                        try self.encodeHintDenseFromRot(cb, ticket, nxt_m, layer.in_proj_qkv, nxt_rq, nxt_rs, nxt_qkvz, GDN_QKVZ_ELEMS, 0, null, true, true, &dispatches);
                        try self.encodeHintDenseFromRot(cb, ticket, nxt_m, layer.in_proj_z, nxt_rq, nxt_rs, nxt_qkvz, GDN_QKVZ_ELEMS, 8192, null, true, true, &dispatches);
                        {
                            var enc = try cb.beginComputeConcurrent();
                            try enc.bindPipeline(ticket, p_ba);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off + nxt_off * H * 4, 0);
                            try enc.setValue(@TypeOf(nxt_m), &nxt_m, 1);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.in_proj_ba_bf16_off, 2);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.ba_off + nxt_off * 64 * 4, 3);
                            try enc.launchThreadgroups(ticket, .{ (nxt_m + 31) / 32, 1, 1 }, .{ 128, 1, 1 });
                            enc.end();
                            dispatches += 1;
                        }
                    }

                    // 3. Epilogue: conv_st carry from slice (last-1), then overlap scan(last) with FWHT(0..last_off)!
                    const last_idx: u32 = n_slices - 1;
                    const last_off: u32 = last_idx * pipe_step;
                    const last_m: u32 = m - last_off;
                    {
                        const prev_off: u64 = @as(u64, last_idx - 1) * pipe_step;
                        const prev_m: u32 = pipe_step;
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_pf_conv_c);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off + prev_off * GDN_QKVZ_ELEMS * 4, 1);
                        try enc.setBuffer(self.state_arena.buf.raw, conv_st_off, 2);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.conv1d_f32_off, 3);
                        try enc.setValue(@TypeOf(prev_m), &prev_m, 4);
                        try enc.setValue(@TypeOf(mode1), &mode1, 5);
                        try enc.launchThreadgroups(ticket, .{ 8, 1, 1 }, .{ 256, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    {
                        const last_qkvz = s.qkvz_off + @as(u64, last_off) * GDN_QKVZ_ELEMS * 4;
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, p_gdn_h);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off + @as(u64, last_off) * 4096 * 4, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, last_qkvz, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, last_qkvz + GDN_CONV_CH * 4, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.ba_off + @as(u64, last_off) * 64 * 4, 3);
                        try enc.setBuffer(self.state_arena.buf.raw, gdn_st_off, 4);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.dt_bias_f32_off, 5);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.a_log_f32_off, 6);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.ssm_norm_f32_off, 7);
                        try enc.setValue(@TypeOf(last_m), &last_m, 8);
                        try enc.setBuffer(self.state_arena.buf.raw, conv_st_off, 9);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.conv1d_f32_off, 10);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.gdn_qk_rows_off, 11);
                        try enc.launchThreadgroups(ticket, .{ 32, 1, 1 }, .{ 128, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    // All in_proj slices have finished -> rot_{q,s} is now free; FWHT(0..last_off) overlaps scan(last)!
                    try self.encodeFwhtTo(cb, ticket, last_off, 4096, s.qkv_conv_off, 4096, s.rot_q_off, s.rot_s_off, true, &dispatches);

                    // 4. Final conv_st carry + FWHT(last) + gdn_out(0..last_off) concurrently, then gdn_out(last)!
                    {
                        const last_qkvz = s.qkvz_off + @as(u64, last_off) * GDN_QKVZ_ELEMS * 4;
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_pf_conv_c);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, last_qkvz, 1);
                        try enc.setBuffer(self.state_arena.buf.raw, conv_st_off, 2);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.conv1d_f32_off, 3);
                        try enc.setValue(@TypeOf(last_m), &last_m, 4);
                        try enc.setValue(@TypeOf(mode1), &mode1, 5);
                        try enc.launchThreadgroups(ticket, .{ 8, 1, 1 }, .{ 256, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    const last_rq = s.rot_q_off + @as(u64, last_off) * 4096;
                    const last_rs = s.rot_s_off + @as(u64, last_off) * n_blk_4k * 4;
                    try self.encodeFwhtTo(cb, ticket, last_m, 4096, s.qkv_conv_off + @as(u64, last_off) * 4096 * 4, 4096, last_rq, last_rs, true, &dispatches);
                    try self.encodeHintDenseFromRot(cb, ticket, last_off, layer.gdn_out, s.rot_q_off, s.rot_s_off, s.block_out_off, H, 0, null, true, true, &dispatches);
                    try self.encodeHintDenseFromRot(cb, ticket, last_m, layer.gdn_out, last_rq, last_rs, s.block_out_off + @as(u64, last_off) * H * 4, H, 0, null, true, false, &dispatches);
                    gdn_out_done = true;
                } else {
                try self.encodeHintDense(cb, ticket, m, layer.in_proj_qkv, s.qkvz_off, GDN_QKVZ_ELEMS, 0, use_dense_wmma, false, &dispatches);
                if (m <= 8 or use_fused_gdn_h) {
                    try self.encodeHintDense(cb, ticket, m, layer.in_proj_z, s.qkvz_off, GDN_QKVZ_ELEMS, 8192, use_dense_wmma, true, &dispatches);
                }

                // GDN in_proj_ba ([64, 2048] native BF16!) on unrotated cur_f32 [m, 2048] (overlaps with qkv & z!)
                // Prefill (m > 8): gfx1151 BF16 WMMA `pf_gemm_bf16_ba_c2048` (gfx1201: `qs_fmt_hint_gemm_bf16_tall`);
                // Decode/Verify (m <= 8): lifted `k_gemv_bf16_b{4,8}_fast`!
                if (m > 8 and self.arch == .gfx1151) {
                    const p_ba = self.p_pf_gemm_bf16_ba orelse return error.UnsupportedOperation;
                    var enc = try cb.beginComputeConcurrent();
                    try enc.bindPipeline(ticket, p_ba);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 0);
                    try enc.setValue(@TypeOf(m), &m, 1);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.in_proj_ba_bf16_off, 2);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ba_off, 3);
                    try enc.launchThreadgroups(ticket, .{ (m + 31) / 32, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                    dispatches += 1;
                } else if (m > 8) {
                    var enc = try cb.beginComputeConcurrent();
                    const p: QsHintGemmF32Params = .{ .B = m, .M = 64, .K = H, .y_stride_elems = 64, .x_stride_elems = H };
                    try enc.bindPipeline(ticket, self.p_gemm_bf16_tall);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.ba_off, 0);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.in_proj_ba_bf16_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 2);
                    try enc.setValue(QsHintGemmF32Params, &p, 3);
                    try enc.launchThreadgroups(ticket, .{ ((m + 31) / 32) * (64 / 32), 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                } else {
                    try self.encodeGemvBf16Fast(cb, ticket, m, 64, H, s.ba_off, layer.in_proj_ba_bf16_off, s.cur_f32_off, 64, H, true, &dispatches);
                }

                if (use_fused_gdn_h) {
                    // Fused gfx1151 prefill GDN: conv4 + SiLU + VGPR-resident recurrence + RMSNorm * sigmoid(z) -> s.qkv_conv_off [m, 4096] f32!
                    const p_gdn_h = self.p_gdn_scan_h_hf_f32 orelse return error.UnsupportedOperation;
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, p_gdn_h);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off + GDN_CONV_CH * 4, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.ba_off, 3);
                        try enc.setBuffer(self.state_arena.buf.raw, gdn_st_off, 4);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.dt_bias_f32_off, 5);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.a_log_f32_off, 6);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.ssm_norm_f32_off, 7);
                        try enc.setValue(@TypeOf(m), &m, 8);
                        try enc.setBuffer(self.state_arena.buf.raw, conv_st_off, 9);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.conv1d_f32_off, 10);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.gdn_qk_rows_off, 11);
                        try enc.launchThreadgroups(ticket, .{ 32, 1, 1 }, .{ 128, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    // Update conv_state carry (mode 1: reads last 3 rows of qkvz_off -> conv_st_off)
                    // concurrently with FWHT-256 + i8 quant (reads qkv_conv_off [m, 4096] -> rot_{q,s})!
                    {
                        const mode1: u32 = 1;
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_pf_conv_c);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off, 1);
                        try enc.setBuffer(self.state_arena.buf.raw, conv_st_off, 2);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.conv1d_f32_off, 3);
                        try enc.setValue(@TypeOf(m), &m, 4);
                        try enc.setValue(@TypeOf(mode1), &mode1, 5);
                        try enc.launchThreadgroups(ticket, .{ 8, 1, 1 }, .{ 256, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    try self.encodeFwht(cb, ticket, m, 4096, s.qkv_conv_off, 4096, true, true, &dispatches);
                } else {
                    // Causal conv1d (k=4, hist=3) + SiLU: lifted `pf_conv_c` for prefill (m > 8, ~10x faster!)
                    if (m > 8) {
                        const mode0: u32 = 0;
                        const mode1: u32 = 1;
                        {
                            var enc = try cb.beginCompute();
                            try enc.bindPipeline(ticket, self.p_pf_conv_c);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 0);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off, 1);
                            try enc.setBuffer(self.state_arena.buf.raw, conv_st_off, 2);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.conv1d_f32_off, 3);
                            try enc.setValue(@TypeOf(m), &m, 4);
                            try enc.setValue(@TypeOf(mode0), &mode0, 5);
                            try enc.launchThreadgroups(ticket, .{ m * 8, 1, 1 }, .{ 256, 1, 1 });
                            enc.end();
                            dispatches += 1;
                        }
                        {
                            var enc = try cb.beginCompute();
                            try enc.bindPipeline(ticket, self.p_pf_conv_c);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 0);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off, 1);
                            try enc.setBuffer(self.state_arena.buf.raw, conv_st_off, 2);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.conv1d_f32_off, 3);
                            try enc.setValue(@TypeOf(m), &m, 4);
                            try enc.setValue(@TypeOf(mode1), &mode1, 5);
                            try enc.launchThreadgroups(ticket, .{ 8, 1, 1 }, .{ 256, 1, 1 });
                            enc.end();
                            dispatches += 1;
                        }
                    } else {
                        const conv_ck1_off = sl.conv_ckpt_base_off + @as(u64, gdn_idx) * 9 * one_conv_state + one_conv_state;
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_conv4_silu);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off, 1);
                        try enc.setBuffer(self.state_arena.buf.raw, conv_st_off, 2);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.conv1d_f32_off, 3);
                        try enc.setBuffer(self.state_arena.buf.raw, if (is_verify) conv_ck1_off else conv_st_off, 4);
                        const p: Conv4SiluParams = .{
                            .B = m,
                            .channels = GDN_CONV_CH,
                            .write_checkpoints = if (is_verify) 1 else 0,
                            .in_row_stride = GDN_QKVZ_ELEMS,
                            .out_row_stride = GDN_CONV_CH,
                        };
                        try enc.setValue(Conv4SiluParams, &p, 5);
                        try enc.launchThreadgroups(ticket, .{ GDN_CONV_CH / 256, 1, 1 }, .{ 256, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }

                    // GDN Recurrence (HF head-order `hk = hv >> 1`):
                    //   - `is_verify` (`m <= 4`): `k_delta128_b4_fast_hf` (read-only live state -> 4 ring ckpts!)
                    //   - `m == 1` (`!is_verify`): `k_delta128_cb_hf` (256 WGs, 4x faster than `pf_gdn_scan_hf`!)
                    //   - `m > 1` (`!is_verify`): `pf_gdn_scan_hf` (chunked prefill scan)
                    if (is_verify) {
                        const ring_len: u32 = self.slot_layout.gdn_ring_slots;
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_gdn_b4_hf);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off + GDN_CONV_CH * 4, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.ba_off, 3);
                        try enc.setBuffer(self.state_arena.buf.raw, gdn_st_off, 4);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.dt_bias_f32_off, 5);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.a_log_f32_off, 6);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.ssm_norm_f32_off, 7);
                        for (0..4) |ti| {
                            const ck_slot: u32 = (sl.gdn_ring_idx + 1 + @as(u32, @intCast(ti))) % ring_len;
                            try enc.setBuffer(self.state_arena.buf.raw, self.gdnRingSlotOff(sl.*, gdn_idx, ck_slot), @intCast(8 + ti));
                        }
                        try enc.launchThreadgroups(ticket, .{ 256, 1, 1 }, .{ 32, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    } else if (m == 1) {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_gdn_cb_hf);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off + GDN_CONV_CH * 4, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.ba_off, 3);
                        try enc.setBuffer(self.state_arena.buf.raw, gdn_st_off, 4);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.dt_bias_f32_off, 5);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.a_log_f32_off, 6);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.ssm_norm_f32_off, 7);
                        for (0..4) |si| {
                            try enc.setBuffer(self.state_arena.buf.raw, gdn_st_off, @intCast(8 + si));
                        }
                        try enc.launchThreadgroups(ticket, .{ 256, 1, 1 }, .{ 32, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    } else {
                        {
                            var enc = try cb.beginCompute();
                            try enc.bindPipeline(ticket, self.p_gdn_scan);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 1);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off + GDN_CONV_CH * 4, 2);
                            try enc.setBuffer(self.scratch_arena.buf.raw, s.ba_off, 3);
                            try enc.setBuffer(self.state_arena.buf.raw, gdn_st_off, 4);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.dt_bias_f32_off, 5);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.a_log_f32_off, 6);
                            try enc.setBuffer(self.weights.arena.buf.raw, layer.ssm_norm_f32_off, 7);
                            try enc.setValue(@TypeOf(m), &m, 8);
                            try enc.launchThreadgroups(ticket, .{ 64, 1, 1 }, .{ 64, 1, 1 });
                            enc.end();
                            dispatches += 1;
                        }
                        // Overlap `in_proj_z` (`rot_{q,s} -> qkvz_off[8192..12288]`) concurrently with `pf_gdn_scan_hf`!
                        // Both fit in CU LDS simultaneously (`20.7 KiB + 17.4 KiB = 38.1 KiB < 64 KiB`) and touch disjoint buffers.
                        if (m > 8) {
                            try self.encodeHintDense(cb, ticket, m, layer.in_proj_z, s.qkvz_off, GDN_QKVZ_ELEMS, 8192, use_dense_wmma, true, &dispatches);
                        }
                    }

                    // FUSED GDN Output RMSNorm(D=128) * sigmoid(z) + FWHT-256 + i8 quant -> rot_{q,s}!
                    // (ZERO gdn_normed [m, 4096] DRAM round-trip, saves 30 dispatches!)
                    {
                        var enc = try cb.beginCompute();
                        const p: QsHintGdnNormGateParams = .{
                            .B = m,
                            .v_heads = GDN_V_HEADS,
                            .out_row_stride_elems = GDN_CONV_CH,
                            .out_offset_elems = 4096,
                            .z_row_stride_elems = GDN_QKVZ_ELEMS,
                            .dst_row_stride_elems = 4096,
                            .eps = self.cfg.rms_norm_eps,
                        };
                        try enc.bindPipeline(ticket, self.p_gdn_norm_fwht_q8);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkv_conv_off, 0);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.ssm_norm_f32_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.qkvz_off + GDN_CONV_CH * 4, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 3);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 4);
                        try enc.setValue(QsHintGdnNormGateParams, &p, 5);
                        const n_blks = m * (GDN_V_HEADS / 2);
                        try enc.launchThreadgroups(ticket, .{ (n_blks + 3) / 4, 1, 1 }, .{ 128, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                }

                // GDN out_proj: rot -> out_proj [2048, 4096] -> block_out [m, 2048]
                }
                if (!gdn_out_done) {
                    try self.encodeHintDense(cb, ticket, m, layer.gdn_out, s.block_out_off, H, 0, use_dense_wmma, false, &dispatches);
                }
                gdn_idx += 1;
            }

            // C. FUSED HC Combine (Attn/GDN) + Next MLP HC Grouped RMSNorm + Next Inject Partials + FWHT-256 (i8)!
            //    In prefill (`use_dense_wmma`), writes 16 B/tok `rstd` instead of 32 KB/tok `xn` (`-230 ms`!).
            {
                const cur_inj = if (inj_ping == 0) s.inject_off else s.inject_off_b;
                const next_inj = if (inj_ping == 0) s.inject_off_b else s.inject_off;
                const use_rstd_c = use_dense_wmma;
                var enc = try cb.beginCompute();
                const p: QsHintHcCombNormParams = .{
                    .B = m,
                    .dim = H,
                    .inject_stride_elems = inj_stride,
                    .shexp_gate_stride_elems = 4,
                    .has_shexp = 0,
                    .write_norm = if (use_rstd_c) 2 else 1,
                    .eps = self.cfg.rms_norm_eps,
                };
                try enc.bindPipeline(ticket, self.p_hc_comb_fwht_inj_q8);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 0);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.block_out_off, 1);
                try enc.setBuffer(self.scratch_arena.buf.raw, cur_inj, 2);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_out_off, 3);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_gate_off, 4);
                try enc.setBuffer(self.weights.arena.buf.raw, layer.mlp_hc.hc_norm_off, 5);
                try enc.setBuffer(self.scratch_arena.buf.raw, if (use_rstd_c) s.hc_rstd_off else s.xn_off, 6);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 7);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 8);
                try enc.setBuffer(self.weights.arena.buf.raw, layer.mlp_hc.inject_bf16_off, 9);
                try enc.setBuffer(self.scratch_arena.buf.raw, next_inj, 10);
                try enc.setValue(QsHintHcCombNormParams, &p, 11);
                try enc.launchThreadgroups(ticket, .{ m * HC_C, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                dispatches += 1;
                inj_ping ^= 1;
                inj_stride = 16;
                inj_ready = true;
            }

            // D. MLP Hyper-Connection Pre-Mix (xn/rstd, rot_q/rot_s, AND inject partials already ready!)
            const mlp_inj_off = if (inj_ping == 0) s.inject_off else s.inject_off_b;
            try self.encodeHcPreMix(cb, ticket, m, layer.mlp_hc, mlp_inj_off, false, true, use_dense_wmma, false, use_dense_wmma, &dispatches);

            // E1. MoE Router (lifted `k_gemv_bf16_b{4,8}_fast` for M <= 8; striped for prefill) + Shared Expert!
            if (m <= 8) {
                try self.encodeGemvBf16Fast(cb, ticket, m, MOE_E, H, s.moe_logits_off, layer.router_bf16_off, s.cur_f32_off, MOE_E, H, false, &dispatches);
            } else {
                const router_stripe: u32 = if (self.arch == .gfx1151) 2048 else 512;
                const router_grid: u32 = if (self.arch == .gfx1151) 256 else 64;
                var r0: u32 = 0;
                while (r0 < m) : (r0 += router_stripe) {
                    const sub_r: u32 = @min(router_stripe, m - r0);
                    var enc = if (r0 == 0) try cb.beginCompute() else try cb.beginComputeConcurrent();
                    try enc.bindPipeline(ticket, self.p_pf_router);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off + @as(u64, r0) * H * 4, 0);
                    try enc.setValue(@TypeOf(sub_r), &sub_r, 1);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.router_bf16_off, 2);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_logits_off + @as(u64, r0) * MOE_E * 4, 3);
                    try enc.launchThreadgroups(ticket, .{ router_grid, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
            }
            // E2. Shared Expert projections + gate dot overlap concurrently with router!
            try self.encodeHintDense(cb, ticket, m, layer.shexp_gate_proj, s.shexp_gu_off, 1024, 0, use_dense_wmma, true, &dispatches);
            try self.encodeHintDense(cb, ticket, m, layer.shexp_up_proj, s.shexp_gu_off, 1024, 512, use_dense_wmma, true, &dispatches);
            {
                var enc = try cb.beginComputeConcurrent();
                if (m > 8 and self.arch == .gfx1151) {
                    const p_rd = self.p_pf_misc_rowdot orelse return error.UnsupportedOperation;
                    try enc.bindPipeline(ticket, p_rd);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_gate_off, 0);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.shexp_gate_f32_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 2);
                    try enc.launchThreadgroups(ticket, .{ m, 1, 1 }, .{ 32, 1, 1 });
                } else {
                    try enc.bindPipeline(ticket, self.p_rowdot);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_gate_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.cur_f32_off, 1);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.shexp_gate_f32_off, 2);
                    const p: RowDotParams = .{ .B = m, .K = H, .out_stride_elems = 4 };
                    try enc.setValue(RowDotParams, &p, 3);
                    try enc.launchThreadgroups(ticket, .{ m, 1, 1 }, .{ 256, 1, 1 });
                }
                enc.end();
                dispatches += 1;
            }

            // E3. Routed MoE (M <= 4: fused 1-dispatch `k_router_dedup_b8` + 4-row/WG zero-LDS `moe_gu_dedup_r4`
            //                 + w1 SwiGLU+FWHT + zero-LDS `moe_dn_dedup_k32`; M = 5..8: k64 gu + w1 dn;
            //                 M > 8: grouped INT8 WMMA with fused FP16 `moe_ypair` combine in E4!)
            var fuse_moe16 = false;
            if (!use_moe_wmma) {
                if (m <= 4) {
                    const uid_off = s.moe_einfo_off;
                    const umask_off = s.moe_einfo_off + 256;
                    const uslots_off = s.moe_einfo_off + 512;
                    // Single-dispatch fused Top-8 Softmax + Dedup + Bitonic Sort (replaces router + dedup!)
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_router_dedup_b8);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ids_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_w_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_logits_off, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, uid_off, 3);
                        try enc.setBuffer(self.scratch_arena.buf.raw, umask_off, 4);
                        try enc.setBuffer(self.scratch_arena.buf.raw, uslots_off, 5);
                        try enc.setValue(u32, &m, 6);
                        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    // Zero-LDS 4-row/WG deduplicated Gate+Up (`(m * top_k) * 256` WGs, `tg_x=128`, 0-ULP M=1 == M=2..4!)
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_moe_dec_gu_dedup_q8_r4);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, uid_off, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, umask_off, 3);
                        try enc.setBuffer(self.scratch_arena.buf.raw, uslots_off, 4);
                        try enc.setBuffer(self.state_arena.buf.raw, self.state_zero_row_off, 5);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_gu.w_off, 6);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_gu.m_off, 7);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_gu.s_off, 8);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_gu_off, 9);
                        const p: QsRdnaHintMoeDecParams = .{ .M = m, .N = 1024, .K = H, .top_k = MOE_TOPK, .x_stride = H, .y_stride = 1024 };
                        try enc.setValue(QsRdnaHintMoeDecParams, &p, 10);
                        try enc.launchThreadgroups(ticket, .{ m * MOE_TOPK * (1024 / 4), 1, 1 }, .{ 128, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    // Adaptive 1-wave/WG SwiGLU + FWHT-256 + i8 quant -> moe_mid_rot (i8) + moe_mid_s (f32)
                    // Overlap Shared Expert SwiGLU+FWHT (`s.shexp_gu_off -> s.rot_q/s`) concurrently!
                    try self.encodeSwigluFwht(cb, ticket, m * MOE_TOPK, MOE_INTER, s.moe_gu_off, 1024, s.moe_mid_rot_off, s.moe_mid_s_off, false, &dispatches);
                    try self.encodeSwigluFwht(cb, ticket, m, MOE_INTER, s.shexp_gu_off, 1024, s.rot_q_off, s.rot_s_off, true, &dispatches);
                    // Zero-LDS deduplicated Down + weighted combine (`2048` WGs) + concurrent Shared Expert Down!
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_moe_dec_dn_dedup_q8_k32);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_mid_rot_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_mid_s_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, uid_off, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, umask_off, 3);
                        try enc.setBuffer(self.scratch_arena.buf.raw, uslots_off, 4);
                        try enc.setBuffer(self.state_arena.buf.raw, self.state_zero_row_off, 5);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_w_off, 6);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_dn.w_off, 7);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_dn.m_off, 8);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_dn.s_off, 9);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.block_out_off, 10);
                        const p: QsRdnaHintMoeDecParams = .{ .M = m, .N = H, .K = MOE_INTER, .top_k = MOE_TOPK, .x_stride = MOE_INTER, .y_stride = H };
                        try enc.setValue(QsRdnaHintMoeDecParams, &p, 11);
                        try enc.launchThreadgroups(ticket, .{ H, 1, 1 }, .{ 32, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    try self.encodeHintDense(cb, ticket, m, layer.shexp_down_proj, s.shexp_out_off, H, 0, use_dense_wmma, true, &dispatches);
                } else {
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_moe_router);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ids_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_w_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_logits_off, 2);
                        const p: MoeRouterParams = .{ .B = m };
                        try enc.setValue(MoeRouterParams, &p, 3);
                        try enc.launchThreadgroups(ticket, .{ m, 1, 1 }, .{ 256, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_moe_dec_gu_q8_k64);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ids_off, 2);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_gu.w_off, 3);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_gu.m_off, 4);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_gu.s_off, 5);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_gu_off, 6);
                        const p: QsRdnaHintMoeDecParams = .{ .M = m, .N = 1024, .K = H, .top_k = MOE_TOPK, .x_stride = H, .y_stride = 1024 };
                        try enc.setValue(QsRdnaHintMoeDecParams, &p, 7);
                        try enc.launchThreadgroups(ticket, .{ m * MOE_TOPK * 1024, 1, 1 }, .{ 64, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    try self.encodeSwigluFwht(cb, ticket, m * MOE_TOPK, MOE_INTER, s.moe_gu_off, 1024, s.moe_mid_rot_off, s.moe_mid_s_off, false, &dispatches);
                    try self.encodeSwigluFwht(cb, ticket, m, MOE_INTER, s.shexp_gu_off, 1024, s.rot_q_off, s.rot_s_off, true, &dispatches);
                    // Down + weighted combine -> block_out [m, 2048] + concurrent Shared Expert Down!
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, self.p_moe_dec_dn_q8_w1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_mid_rot_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_mid_s_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ids_off, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_w_off, 3);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_dn.w_off, 4);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_dn.m_off, 5);
                        try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_dn.s_off, 6);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.block_out_off, 7);
                        const p: QsRdnaHintMoeDecParams = .{ .M = m, .N = H, .K = MOE_INTER, .top_k = MOE_TOPK, .x_stride = MOE_INTER, .y_stride = H };
                        try enc.setValue(QsRdnaHintMoeDecParams, &p, 8);
                        try enc.launchThreadgroups(ticket, .{ m * (H / 2), 1, 1 }, .{ 32, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    try self.encodeHintDense(cb, ticket, m, layer.shexp_down_proj, s.shexp_out_off, H, 0, use_dense_wmma, true, &dispatches);
                }
            } else {
                // Top-8 Softmax for prefill (barrier waits on router + shexp_gate/up/rowdot)
                {
                    var enc = try cb.beginCompute();
                    if (self.arch == .gfx1151) {
                        const p_tk = self.p_pf_moe_topk orelse return error.UnsupportedOperation;
                        try enc.bindPipeline(ticket, p_tk);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ids_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_w_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_logits_off, 2);
                        try enc.setValue(@TypeOf(m), &m, 3);
                        try enc.launchThreadgroups(ticket, .{ (m + 7) / 8, 1, 1 }, .{ 256, 1, 1 });
                    } else {
                        try enc.bindPipeline(ticket, self.p_moe_router);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ids_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_w_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_logits_off, 2);
                        const p: MoeRouterParams = .{ .B = m };
                        try enc.setValue(MoeRouterParams, &p, 3);
                        try enc.launchThreadgroups(ticket, .{ m, 1, 1 }, .{ 256, 1, 1 });
                    }
                    enc.end();
                    dispatches += 1;
                }
                // Group tokens by expert into einfo ({off, cnt}[256]), slot_tok, slot_w, tok_slot
                if (m <= 512) {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_moe_group);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ids_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_w_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_einfo_off, 2);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_slot_tok_off, 3);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_slot_w_off, 4);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tok_slot_off, 5);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_einfo_off + 0x800, 6);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_einfo_off + 0x1000, 7);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_einfo_off + 0x3000, 8);
                    const p: MoeGroupParams = .{ .C = m, .K = MOE_TOPK, .E = MOE_E, ._pad = 0 };
                    try enc.setValue(MoeGroupParams, &p, 9);
                    try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                } else if (self.p_pf_moe_group_c2048) |p_grp| {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_grp);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ids_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_w_off, 1);
                    try enc.setValue(@TypeOf(m), &m, 2);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_einfo_off, 3);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_slot_tok_off, 4);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_slot_w_off, 5);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tok_slot_off, 6);
                    try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1024, 1, 1 });
                    enc.end();
                    dispatches += 1;
                } else {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_moe_group_any);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ids_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_w_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_einfo_off, 2);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_slot_tok_off, 3);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_slot_w_off, 4);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tok_slot_off, 5);
                    const p: QsRdnaHintMoeGroupAnyParams = .{ .C = m, .K = MOE_TOPK, .E = MOE_E };
                    try enc.setValue(QsRdnaHintMoeGroupAnyParams, &p, 6);
                    try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }

                // Select measured chip x op x width MoE WMMA tiles (R1); rebuild the 1.7us worklist
                // before `down` only when `gate_up` and `down` pick different BM values.
                const moe_gu_spec = try hint_policy.selectMoeWmma(chip, .gate_up, self.weights.expert_bits, m * MOE_TOPK, MOE_E);
                const moe_dn_spec = try hint_policy.selectMoeWmma(chip, .down, self.weights.expert_bits, m * MOE_TOPK, MOE_E);
                const max_tiles_gu: u32 = MOE_E + (m * MOE_TOPK) / moe_gu_spec.bm;
                const max_tiles_dn: u32 = MOE_E + (m * MOE_TOPK) / moe_dn_spec.bm;
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_moe_tiles);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_einfo_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tile_cnt_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tiles_off, 2);
                    const p: QsRdnaHintMoeTilesParams = .{ .n_experts = MOE_E, .bm = moe_gu_spec.bm, .max_tiles = max_tiles_gu };
                    try enc.setValue(QsRdnaHintMoeTilesParams, &p, 3);
                    try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                const p_gu = switch (moe_gu_spec.variant) {
                    .tile_16_k256 => self.p_moe_wmma_gu_16 orelse return error.UnsupportedOperation,
                    .tile_32_k256 => self.p_moe_wmma_gu_32 orelse return error.UnsupportedOperation,
                    .tile_64_n128_k128 => self.p_moe_wmma_gu_64_n128 orelse return error.UnsupportedOperation,
                    .tile_128_n128_k64 => self.p_moe_wmma_gu_128_n128 orelse return error.UnsupportedOperation,
                    .tile_128_n128_w256 => self.p_moe_wmma_gu_128_w256 orelse return error.UnsupportedOperation,
                };
                const use_y16 = (moe_dn_spec.variant == .tile_64_n128_k128 or moe_dn_spec.variant == .tile_128_n128_k64 or moe_dn_spec.variant == .tile_128_n128_w256);
                const p_dn = switch (moe_dn_spec.variant) {
                    .tile_16_k256 => self.p_moe_wmma_dn_16 orelse return error.UnsupportedOperation,
                    .tile_32_k256 => return error.UnsupportedOperation,
                    .tile_64_n128_k128 => self.p_moe_wmma_dn_64_n128_y16 orelse return error.UnsupportedOperation,
                    .tile_128_n128_k64 => self.p_moe_wmma_dn_128_n128_y16 orelse return error.UnsupportedOperation,
                    .tile_128_n128_w256 => self.p_moe_wmma_dn_128_y16_w256 orelse return error.UnsupportedOperation,
                };

                // Grouped WMMA Gate+Up -> moe_gu [m*8, 1024]
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_gu);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 1);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_gu.w_off, 2);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_gu.m_off, 3);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_gu.s_off, 4);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tile_cnt_off, 5);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tiles_off, 6);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_slot_tok_off, 7);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_gu_off, 8);
                    const p: QsRdnaHintMoeWmmaParams = .{ .N = 1024, .K = H, .max_tiles = max_tiles_gu };
                    try enc.setValue(QsRdnaHintMoeWmmaParams, &p, 9);
                    try enc.launchThreadgroups(ticket, .{ max_tiles_gu * (1024 / moe_gu_spec.bn), 1, 1 }, .{ moe_gu_spec.tg_x, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                // SwiGLU + FWHT-256 + B256F quant (4-wave packed!) -> moe_mid_rot (i8) + moe_mid_s (f32)
                // Overlap Shared Expert SwiGLU+FWHT (`s.shexp_gu_off -> s.rot_q/s`) concurrently!
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_swiglu_fwht_q8);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_gu_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_mid_rot_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_mid_s_off, 2);
                    const p: QsHintRotParams = .{ .M = m * MOE_TOPK, .K = MOE_INTER, .x_row_stride = 1024, .y_row_stride = MOE_INTER };
                    try enc.setValue(QsHintRotParams, &p, 3);
                    const n_blks = m * MOE_TOPK * (MOE_INTER / 256);
                    try enc.launchThreadgroups(ticket, .{ (n_blks + 3) / 4, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                try self.encodeSwigluFwht(cb, ticket, m, MOE_INTER, s.shexp_gu_off, 1024, s.rot_q_off, s.rot_s_off, true, &dispatches);
                // Rebuild worklist if `down` uses a different BM tile than `gate_up`.
                if (moe_dn_spec.bm != moe_gu_spec.bm) {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_moe_tiles);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_einfo_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tile_cnt_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tiles_off, 2);
                    const p: QsRdnaHintMoeTilesParams = .{ .n_experts = MOE_E, .bm = moe_dn_spec.bm, .max_tiles = max_tiles_dn };
                    try enc.setValue(QsRdnaHintMoeTilesParams, &p, 3);
                    try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                // Grouped WMMA Down -> moe_ypair [m*8, 2048] (weighted by slot_w) + concurrent Shared Expert Down!
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_dn);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_mid_rot_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_mid_s_off, 1);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_dn.w_off, 2);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_dn.m_off, 3);
                    try enc.setBuffer(self.weights.arena.buf.raw, layer.exp_dn.s_off, 4);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tile_cnt_off, 5);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tiles_off, 6);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_slot_w_off, 7);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ypair_off, 8);
                    const p: QsRdnaHintMoeWmmaParams = .{ .N = H, .K = MOE_INTER, .max_tiles = max_tiles_dn };
                    try enc.setValue(QsRdnaHintMoeWmmaParams, &p, 9);
                    try enc.launchThreadgroups(ticket, .{ max_tiles_dn * (H / moe_dn_spec.bn), 1, 1 }, .{ moe_dn_spec.tg_x, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                try self.encodeHintDense(cb, ticket, m, layer.shexp_down_proj, s.shexp_out_off, H, 0, use_dense_wmma, true, &dispatches);
                // When `use_y16`, fuse FP16 `moe_ypair` combine directly into Step E4 (eliminates `moe_combine_f16` + `block_out`!)
                if (use_y16) {
                    fuse_moe16 = true;
                } else {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_moe_combine);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.block_out_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ypair_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tok_slot_off, 2);
                    try enc.launchThreadgroups(ticket, .{ m, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
            }

            // E4. FUSED HC Combine (MoE FP16 or block_out + Shared Expert) + Next Layer HC Norm (+ Next Inject + FWHT i8!)
            const is_last_layer = (li + 1 == self.weights.layers.len);
            const next_has_ple = !is_last_layer and self.weights.layers[li + 1].has_ple and self.cfg.has_ple;
            const fuse_next_fwht = !is_last_layer and !next_has_ple;
            const use_rstd_e4 = fuse_next_fwht and use_dense_wmma;
            const next_norm_off = if (is_last_layer)
                self.weights.final_hc_norm_off
            else
                self.weights.layers[li + 1].attn_hc.hc_norm_off;
            {
                const cur_inj = if (inj_ping == 0) s.inject_off else s.inject_off_b;
                const next_inj = if (inj_ping == 0) s.inject_off_b else s.inject_off;
                var enc = try cb.beginCompute();
                const p: QsHintHcCombNormParams = .{
                    .B = m,
                    .dim = H,
                    .inject_stride_elems = inj_stride,
                    .shexp_gate_stride_elems = 4,
                    .has_shexp = 1,
                    .write_norm = if (use_rstd_e4) 2 else if (next_has_ple) 0 else 1,
                    .eps = self.cfg.rms_norm_eps,
                };
                if (fuse_next_fwht) {
                    if (fuse_moe16) {
                        try enc.bindPipeline(ticket, self.p_hc_comb_moe16_fwht_inj_q8);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ypair_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, cur_inj, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_out_off, 3);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_gate_off, 4);
                        try enc.setBuffer(self.weights.arena.buf.raw, next_norm_off, 5);
                        try enc.setBuffer(self.scratch_arena.buf.raw, if (use_rstd_e4) s.hc_rstd_off else s.xn_off, 6);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 7);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 8);
                        try enc.setBuffer(self.weights.arena.buf.raw, self.weights.layers[li + 1].attn_hc.inject_bf16_off, 9);
                        try enc.setBuffer(self.scratch_arena.buf.raw, next_inj, 10);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tok_slot_off, 11);
                        try enc.setValue(QsHintHcCombNormParams, &p, 12);
                    } else {
                        try enc.bindPipeline(ticket, self.p_hc_comb_fwht_inj_q8);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.block_out_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, cur_inj, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_out_off, 3);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_gate_off, 4);
                        try enc.setBuffer(self.weights.arena.buf.raw, next_norm_off, 5);
                        try enc.setBuffer(self.scratch_arena.buf.raw, if (use_rstd_e4) s.hc_rstd_off else s.xn_off, 6);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 7);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 8);
                        try enc.setBuffer(self.weights.arena.buf.raw, self.weights.layers[li + 1].attn_hc.inject_bf16_off, 9);
                        try enc.setBuffer(self.scratch_arena.buf.raw, next_inj, 10);
                        try enc.setValue(QsHintHcCombNormParams, &p, 11);
                    }
                } else {
                    if (fuse_moe16) {
                        try enc.bindPipeline(ticket, self.p_hc_comb_moe16_inj_f32);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_ypair_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, cur_inj, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_out_off, 3);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_gate_off, 4);
                        try enc.setBuffer(self.weights.arena.buf.raw, next_norm_off, 5);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 6);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.moe_tok_slot_off, 7);
                        try enc.setValue(QsHintHcCombNormParams, &p, 8);
                    } else {
                        try enc.bindPipeline(ticket, self.p_hc_comb_inj_f32);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 0);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.block_out_off, 1);
                        try enc.setBuffer(self.scratch_arena.buf.raw, cur_inj, 2);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_out_off, 3);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.shexp_gate_off, 4);
                        try enc.setBuffer(self.weights.arena.buf.raw, next_norm_off, 5);
                        try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 6);
                        try enc.setValue(QsHintHcCombNormParams, &p, 7);
                    }
                }
                try enc.launchThreadgroups(ticket, .{ m * HC_C, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                dispatches += 1;
                if (fuse_next_fwht) {
                    inj_ping ^= 1;
                    inj_stride = 16;
                    inj_ready = true;
                } else {
                    inj_ready = false;
                    inj_stride = 4;
                }
            }
            hc_norm_ready = !next_has_ple;
            xn_rot_ready = fuse_next_fwht;
            hc_rstd_ready = use_rstd_e4;
        }

        // F0. Save trunk final `res_hc` for built-in MTP (before any MTP piece overwrites scratch).
        if (self.weights.mtp != null and self.slot_layout.mtp_attn_layers > 0) {
            if (is_verify) {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, self.p_copy_strided);
                try enc.setBuffer(self.state_arena.buf.raw, sl.mtp_h_verify_off, 0);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off, 1);
                const p: CopyStridedParams = .{ .B = m, .cols = HC_DIM, .src_stride = HC_DIM, .dst_stride = HC_DIM };
                try enc.setValue(CopyStridedParams, &p, 2);
                try enc.launchThreadgroups(ticket, .{ m * (HC_DIM / 256), 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                dispatches += 1;
            } else {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, self.p_copy_strided);
                try enc.setBuffer(self.state_arena.buf.raw, sl.mtp_h_off, 0);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.res_hc_off + @as(u64, m - 1) * HC_DIM * 4, 1);
                const p: CopyStridedParams = .{ .B = 1, .cols = HC_DIM, .src_stride = HC_DIM, .dst_stride = HC_DIM };
                try enc.setValue(CopyStridedParams, &p, 2);
                try enc.launchThreadgroups(ticket, .{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                dispatches += 1;
            }
        }

        // F. Final Hyper-Connection Mixer + LM Head (if lm_rows > 0)
        if (lm_rows > 0) {
            const start_row: u32 = m - lm_rows;
            // Shift tail rows [start_row .. m) to row 0 of xn_off if needed
            if (start_row > 0) {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, self.p_copy_strided);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 0);
                try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off + @as(u64, start_row) * HC_DIM * 4, 1);
                const p: CopyStridedParams = .{ .B = lm_rows, .cols = HC_DIM, .src_stride = HC_DIM, .dst_stride = HC_DIM };
                try enc.setValue(CopyStridedParams, &p, 2);
                try enc.launchThreadgroups(ticket, .{ lm_rows * (HC_DIM / 256), 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                dispatches += 1;
            }

            const final_hc: rdna_hint_weights.RdnaHintHcWeights = .{
                .hc_norm_off = self.weights.final_hc_norm_off,
                .hc_dn = self.weights.final_hc_dn,
                .hc_up = self.weights.final_hc_up,
                .inject_bf16_off = 0,
            };
            // Always use GEMV for lm_rows <= 8 (0-ULP row-invariant!)
            try self.encodeHcPreMix(cb, ticket, lm_rows, final_hc, s.inject_off, false, false, false, false, false, &dispatches);

            if (run_argmax and lm_rows <= 4) {
                // 2-stage fused Target LM-Head + Partial Argmax (eliminates 4 MB F32 logits write/read + p_argmax!)
                const n_parts: u32 = (self.cfg.vocab_size + 31) / 32;
                const part_idx_off = s.lmhead_off + align256(@as(u64, lm_rows) * @as(u64, n_parts) * 4);
                const p_am: QsRdnaHintLmhArgmaxParams = .{ .M = lm_rows, .N = self.cfg.vocab_size, .K = H, .n_parts = n_parts };
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_lmhead_argmax);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_q_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.rot_s_off, 1);
                    try enc.setBuffer(self.weights.arena.buf.raw, self.weights.lm_head.w_off, 2);
                    try enc.setBuffer(self.weights.arena.buf.raw, self.weights.lm_head.m_off, 3);
                    try enc.setBuffer(self.weights.arena.buf.raw, self.weights.lm_head.s_off, 4);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.lmhead_off, 5);
                    try enc.setBuffer(self.scratch_arena.buf.raw, part_idx_off, 6);
                    try enc.setValue(QsRdnaHintLmhArgmaxParams, &p_am, 7);
                    try enc.launchThreadgroups(ticket, .{ n_parts, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_lmhead_argmax_reduce);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.lmhead_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, part_idx_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.argmax_out_off, 2);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.argmax_val_off, 3);
                    try enc.setValue(QsRdnaHintLmhArgmaxParams, &p_am, 4);
                    try enc.launchThreadgroups(ticket, .{ lm_rows, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
            } else {
                try self.encodeHintDense(cb, ticket, lm_rows, self.weights.lm_head, s.lmhead_off, self.cfg.vocab_size, 0, false, false, &dispatches);

                if (run_argmax) {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_argmax);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.lmhead_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.argmax_out_off, 1);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.argmax_val_off, 2);
                    const p: QsArgmaxParams = .{ .B = lm_rows, .V = self.cfg.vocab_size };
                    try enc.setValue(QsArgmaxParams, &p, 3);
                    try enc.launchThreadgroups(ticket, .{ lm_rows, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                } else if (run_samp_topk) {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_samp_topk);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.lmhead_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.samp_out_off, 1);
                    const vocab = self.cfg.vocab_size;
                    const zero_u32: u32 = 0;
                    try enc.setValue(@TypeOf(vocab), &vocab, 2);
                    try enc.setValue(@TypeOf(lm_rows), &lm_rows, 3);
                    try enc.setValue(@TypeOf(zero_u32), &zero_u32, 4);
                    try enc.setValue(@TypeOf(zero_u32), &zero_u32, 5);
                    try enc.launchThreadgroups(ticket, .{ lm_rows, 1, 1 }, .{ 1024, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
            }
        }

        // G. Populate MTP layer KV/QSA caches for `(res_hc[0..m-2], emb[1..m-1])` during prefill!
        if (!defer_mtp_prefill and !is_verify and m >= 2 and self.weights.mtp != null and self.slot_layout.mtp_attn_layers > 0 and sl.mtp_observe_enabled) {
            try self.encodeMtpPrefillPiece(cb, ticket, slot, m - 1, pos0, s.emb_off + @as(u64, H) * 4, false, s.res_hc_off, &dispatches);
        }
        dispatches_out.* = dispatches;
    }

    fn finishForwardChunkAfterWait(
        self: *RdnaHintExecutor,
        slot: u32,
        m: u32,
        pos0: u32,
        lm_rows: u32,
        run_samp_topk: bool,
        is_verify: bool,
        run_argmax: bool,
        logits_dst_row: usize,
        dispatches: u32,
    ) RdnaHintExecutorError!void {
        const s = self.scratch;
        const sl = &self.slots[slot];
        if (!is_verify and self.weights.mtp != null and self.slot_layout.mtp_attn_layers > 0) {
            sl.mtp_h_valid = true;
            sl.mtp_h_pos = pos0 + m - 1;
        }

        if (lm_rows > 0 and !run_argmax) {
            if (run_samp_topk) {
                try self.scratch_arena.buf.copyToHost(
                    self.ctx.queue,
                    std.mem.sliceAsBytes(self.samp_host_buf[0 .. @as(usize, lm_rows) * SAMP_TOPK * 2]),
                    s.samp_out_off,
                );
            } else {
                const vocab: usize = self.cfg.vocab_size;
                try self.scratch_arena.buf.copyToHost(
                    self.ctx.queue,
                    std.mem.sliceAsBytes(self.logits_buf[logits_dst_row * vocab ..][0 .. @as(usize, lm_rows) * vocab]),
                    s.lmhead_off,
                );
            }
        }

        self.last_receipt = .{
            .cmd_bufs = 1,
            .host_sync_drains = 0,
            .rt_jit = 0,
            .dispatches = dispatches,
            .tokens_processed = m,
        };
    }

    fn runForwardChunk(
        self: *RdnaHintExecutor,
        slot: u32,
        m: u32,
        pos0: u32,
        lm_rows: u32,
        run_samp_topk: bool,
        is_verify: bool,
        run_argmax: bool,
        logits_dst_row: usize,
        defer_mtp_prefill: bool,
    ) RdnaHintExecutorError!void {
        const val = try validateHintContract(@max(self.scratch_arena.buf.len, self.state_arena.buf.len));
        const ticket = val.ticket();
        var cb = try self.ctx.beginCommandBuffer(true);
        defer cb.release();
        var dispatches: u32 = 0;
        try self.encodeForwardChunk(&cb, ticket, slot, m, pos0, lm_rows, run_samp_topk, is_verify, run_argmax, defer_mtp_prefill, &dispatches);
        _ = try cb.commitAndWait();
        try self.finishForwardChunkAfterWait(slot, m, pos0, lm_rows, run_samp_topk, is_verify, run_argmax, logits_dst_row, dispatches);
    }

    fn nextPlePrev(prev: [2]u32, tokens: []const u32) [2]u32 {
        if (tokens.len >= 2) return .{ tokens[tokens.len - 2], tokens[tokens.len - 1] };
        if (tokens.len == 1) return .{ prev[1], tokens[0] };
        return prev;
    }

    fn advancePlePrev(self: *RdnaHintExecutor, slot: u32, tokens: []const u32) void {
        self.slots[slot].ple_prev_tokens = nextPlePrev(self.slots[slot].ple_prev_tokens, tokens);
    }

    /// Lookahead prefill matching `RdnaExecutor.prefillWithLookahead`: overlaps CPU `embed_tokens` +
    /// PLE gather + BF16->F32 for `next_chunk_tokens` behind GPU execution of `tokens` via `commitAsync()` + `wait()`.
    pub fn prefillWithLookahead(
        self: *RdnaHintExecutor,
        slot: u32,
        tokens: []const u32,
        next_chunk_tokens: []const u32,
        pos_offset: u32,
        is_last_chunk: bool,
    ) RdnaHintExecutorError![]const f32 {
        if (tokens.len == 0) return error.InvalidTokenCount;
        if (slot >= self.slots.len) return error.InvalidSlot;
        const max_chunk: usize = @max(@as(usize, self.prefill_chunk), 1);
        if (tokens.len > max_chunk) {
            self.staged_next_slot = null;
            return self.prefill(slot, tokens, pos_offset, is_last_chunk);
        }
        if (@as(u64, pos_offset) + tokens.len > self.context_window) return error.InvalidTokenCount;

        if (self.staged_next_slot != null and self.staged_next_slot.? == slot and
            self.staged_next_pos == pos_offset and self.staged_next_len == tokens.len)
        {
            self.staged_next_slot = null;
            try self.copyStagedEmbeddingsToScratch(tokens.len);
        } else {
            self.staged_next_slot = null;
            try self.uploadEmbeddings(slot, tokens);
        }

        const val = try validateHintContract(@max(self.scratch_arena.buf.len, self.state_arena.buf.len));
        const ticket = val.ticket();
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;
        const lm_rows: u32 = if (is_last_chunk) 1 else 0;
        try self.encodeForwardChunk(&cb, ticket, slot, @intCast(tokens.len), pos_offset, lm_rows, false, false, false, false, &dispatches);
        try cb.commitAsync();
        errdefer _ = cb.wait() catch {};

        if (!is_last_chunk and next_chunk_tokens.len > 0 and next_chunk_tokens.len <= max_chunk) {
            const next_prev = nextPlePrev(self.slots[slot].ple_prev_tokens, tokens);
            try self.decodeEmbeddingsToStage(next_prev, next_chunk_tokens);
            self.staged_next_slot = slot;
            self.staged_next_pos = pos_offset + @as(u32, @intCast(tokens.len));
            self.staged_next_len = next_chunk_tokens.len;
        }

        _ = try cb.wait();
        try self.finishForwardChunkAfterWait(slot, @intCast(tokens.len), pos_offset, lm_rows, false, false, false, 0, dispatches);
        self.advancePlePrev(slot, tokens);
        self.slots[slot].pos = pos_offset + @as(u32, @intCast(tokens.len));
        self.slots[slot].active = true;
        return self.logitsRow(0) orelse return error.InvalidTokenCount;
    }

    pub fn prefill(
        self: *RdnaHintExecutor,
        slot: u32,
        tokens: []const u32,
        pos_offset: u32,
        is_last_chunk: bool,
    ) RdnaHintExecutorError![]const f32 {
        if (tokens.len == 0) return error.InvalidTokenCount;
        if (slot >= self.slots.len) return error.InvalidSlot;
        const max_chunk: usize = @max(@as(usize, self.prefill_chunk), 1);
        if (tokens.len <= max_chunk) {
            if (@as(u64, pos_offset) + tokens.len > self.context_window) return error.InvalidTokenCount;
            try self.uploadEmbeddings(slot, tokens);
            try self.runForwardChunk(slot, @intCast(tokens.len), pos_offset, if (is_last_chunk) 1 else 0, false, false, false, 0, false);
            self.advancePlePrev(slot, tokens);
            self.slots[slot].pos = pos_offset + @as(u32, @intCast(tokens.len));
            self.slots[slot].active = true;
            return self.logitsRow(0) orelse return error.InvalidTokenCount;
        }

        var done: usize = 0;
        var cur_prev = self.slots[slot].ple_prev_tokens;
        const first_n = @min(max_chunk, tokens.len);
        try self.uploadEmbeddings(slot, tokens[0..first_n]);
        while (done < tokens.len) {
            const sub_n = @min(max_chunk, tokens.len - done);
            const sub_toks = tokens[done .. done + sub_n];
            const sub_pos = pos_offset + @as(u32, @intCast(done));
            if (@as(u64, sub_pos) + sub_n > self.context_window) return error.InvalidTokenCount;
            const sub_is_last = is_last_chunk and (done + sub_n == tokens.len);
            const lm_rows: u32 = if (sub_is_last) 1 else 0;

            const val = try validateHintContract(@max(self.scratch_arena.buf.len, self.state_arena.buf.len));
            const ticket = val.ticket();
            var cb = try self.ctx.beginCommandBuffer(false);
            defer cb.release();
            var dispatches: u32 = 0;
            try self.encodeForwardChunk(&cb, ticket, slot, @intCast(sub_n), sub_pos, lm_rows, false, false, false, false, &dispatches);
            try cb.commitAsync();
            errdefer _ = cb.wait() catch {};

            cur_prev = nextPlePrev(cur_prev, sub_toks);
            const next_done = done + sub_n;
            const next_n = if (next_done < tokens.len) @min(max_chunk, tokens.len - next_done) else 0;
            if (next_n > 0) {
                try self.decodeEmbeddingsToStage(cur_prev, tokens[next_done .. next_done + next_n]);
            }

            _ = try cb.wait();
            try self.finishForwardChunkAfterWait(slot, @intCast(sub_n), sub_pos, lm_rows, false, false, false, 0, dispatches);
            self.advancePlePrev(slot, sub_toks);
            self.slots[slot].pos = sub_pos + @as(u32, @intCast(sub_n));
            self.slots[slot].active = true;
            if (next_n > 0) {
                try self.copyStagedEmbeddingsToScratch(next_n);
            }
            done = next_done;
        }
        return self.logitsRow(0) orelse return error.InvalidTokenCount;
    }

    /// Evaluates every prompt position's full logits for KLD (`MSLGT001`), running the trunk at
    /// the real served `self.prefill_chunk` (exercising WMMA!) and projecting the LM head in
    /// groups of `<= 8` rows (matching `s.lmhead_off` capacity) (N2).
    pub fn prefillAllLogits(
        self: *RdnaHintExecutor,
        slot: u32,
        tokens: []const u32,
        pos_offset: u32,
        sink: PromptLogitsSink,
    ) RdnaHintExecutorError![]const f32 {
        if (tokens.len == 0) return error.InvalidTokenCount;
        if (slot >= self.slots.len) return error.InvalidSlot;
        const max_chunk: usize = @max(@as(usize, self.prefill_chunk), 1);
        const s = self.scratch;
        const vocab: usize = self.cfg.vocab_size;
        const final_hc: rdna_hint_weights.RdnaHintHcWeights = .{
            .hc_norm_off = self.weights.final_hc_norm_off,
            .hc_dn = self.weights.final_hc_dn,
            .hc_up = self.weights.final_hc_up,
            .inject_bf16_off = 0,
        };

        // On discrete RDNA GPUs (e.g. R9700 over KFD PM4), CPU reads from device-local VRAM BAR
        // run at ~9 MiB/s; stage each 8-row logits stripe into host-pinned GTT via `p_copy_strided`
        // (PCIe DMA write + cached host read), leaving unified APUs zero-copy.
        var host_logits: ?qs.Buffer = if (!self.ctx.dev.info.has_unified_memory)
            try qs.Buffer.allocDomainWithHoldContext(
                self.ctx.dev,
                @as(usize, 8) * vocab * @sizeOf(f32),
                .host_pinned,
                self.ctx.hold_ctx,
            )
        else
            null;
        defer if (host_logits) |*hb| hb.deinit();

        var last_stripe_len: usize = 1;
        var done: usize = 0;
        while (done < tokens.len) {
            const sub_n = @min(max_chunk, tokens.len - done);
            const sub_toks = tokens[done .. done + sub_n];
            const sub_pos = pos_offset + @as(u32, @intCast(done));
            if (@as(u64, sub_pos) + sub_n > self.context_window) return error.InvalidTokenCount;

            // 1. Run all trunk layers at the real served chunk size `sub_n` (`defer_mtp_prefill=true`
            //    keeps `s.xn_off[0..sub_n]` intact with final_hc_norm outputs!).
            try self.uploadEmbeddings(slot, sub_toks);
            try self.runForwardChunk(slot, @intCast(sub_n), sub_pos, 0, false, false, false, 0, true);

            // 2. Project final HC mixer + LM head in 8-row stripes directly from `s.xn_off`.
            const val = try validateHintContract(@max(self.scratch_arena.buf.len, self.state_arena.buf.len));
            const ticket = val.ticket();
            var row0: usize = 0;
            while (row0 < sub_n) : (row0 += 8) {
                const stripe: u32 = @intCast(@min(@as(usize, 8), sub_n - row0));
                last_stripe_len = stripe;
                var cb = try self.ctx.beginCommandBuffer(false);
                defer cb.release();
                var dispatches: u32 = 0;
                if (row0 > 0) {
                    // Non-overlapping copy (`row0 >= 8 >= stripe`) into `s.xn_off[0..stripe]`.
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_copy_strided);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.xn_off + @as(u64, row0) * HC_DIM * 4, 1);
                    const p: CopyStridedParams = .{ .B = stripe, .cols = HC_DIM, .src_stride = HC_DIM, .dst_stride = HC_DIM };
                    try enc.setValue(CopyStridedParams, &p, 2);
                    try enc.launchThreadgroups(ticket, .{ stripe * (HC_DIM / 256), 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                try self.encodeHcPreMix(&cb, ticket, stripe, final_hc, s.inject_off, false, false, false, false, false, &dispatches);
                try self.encodeHintDense(&cb, ticket, stripe, self.weights.lm_head, s.lmhead_off, self.cfg.vocab_size, 0, false, false, &dispatches);
                if (host_logits) |hb| {
                    const blocks_per_row: u32 = (self.cfg.vocab_size + 255) / 256;
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, self.p_copy_strided);
                    try enc.setBuffer(hb.raw, 0, 0);
                    try enc.setBuffer(self.scratch_arena.buf.raw, s.lmhead_off, 1);
                    const p: CopyStridedParams = .{
                        .B = stripe,
                        .cols = self.cfg.vocab_size,
                        .src_stride = self.cfg.vocab_size,
                        .dst_stride = self.cfg.vocab_size,
                    };
                    try enc.setValue(CopyStridedParams, &p, 2);
                    try enc.launchThreadgroups(ticket, .{ stripe * blocks_per_row, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    dispatches += 1;
                }
                _ = try cb.commitAndWait();

                if (host_logits) |hb| {
                    try hb.copyToHost(
                        self.ctx.queue,
                        std.mem.sliceAsBytes(self.logits_buf[0 .. @as(usize, stripe) * vocab]),
                        0,
                    );
                } else {
                    try self.scratch_arena.buf.copyToHost(
                        self.ctx.queue,
                        std.mem.sliceAsBytes(self.logits_buf[0 .. @as(usize, stripe) * vocab]),
                        s.lmhead_off,
                    );
                }
                sink.on_rows(sink.ctx, done + row0, stripe, self.logits_buf[0 .. @as(usize, stripe) * vocab]) catch return error.PromptLogitsSinkFailed;
            }

            // 3. Complete deferred MTP KV prefill from untouched `s.res_hc_off` + `s.emb_off`.
            if (sub_n >= 2 and self.weights.mtp != null and self.slot_layout.mtp_attn_layers > 0 and self.slots[slot].mtp_observe_enabled) {
                var cb_mtp = try self.ctx.beginCommandBuffer(false);
                defer cb_mtp.release();
                var dispatches: u32 = 0;
                try self.encodeMtpPrefillPiece(&cb_mtp, ticket, slot, @intCast(sub_n - 1), sub_pos, s.emb_off + @as(u64, H) * 4, false, s.res_hc_off, &dispatches);
                _ = try cb_mtp.commitAndWait();
            }

            self.advancePlePrev(slot, sub_toks);
            self.slots[slot].pos = sub_pos + @as(u32, @intCast(sub_n));
            self.slots[slot].active = true;
            done += sub_n;
        }
        return self.logitsRow(last_stripe_len - 1) orelse return error.InvalidTokenCount;
    }

    pub fn decodeStep(
        self: *RdnaHintExecutor,
        slot_ids: []const u32,
        tokens: []const u32,
    ) RdnaHintExecutorError!void {
        if (slot_ids.len == 0 or slot_ids.len != tokens.len) return error.InvalidTokenCount;
        if (slot_ids.len > 8) return error.BatchTooLarge;

        for (slot_ids, tokens, 0..) |sid, tok, si| {
            if (sid >= self.slots.len) return error.InvalidSlot;
            const pos = self.slots[sid].pos;
            if (pos >= self.context_window) return error.InvalidTokenCount;
            const one = [_]u32{tok};
            try self.uploadEmbeddings(sid, &one);
            try self.runForwardChunk(sid, 1, pos, 1, false, false, false, si, false);
            self.advancePlePrev(sid, &one);
            self.slots[sid].pos = pos + 1;
            self.slots[sid].active = true;
        }
    }

    pub fn decodeStepTopK(
        self: *RdnaHintExecutor,
        slot: u32,
        token: u32,
        k_req: u32,
        out_vals: []f32,
        out_ids: []i32,
    ) RdnaHintExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        const pos = self.slots[slot].pos;
        if (pos >= self.context_window) return error.InvalidTokenCount;
        const k_usize: usize = @intCast(k_req);
        if (k_usize == 0 or k_usize > SAMP_TOPK or out_vals.len < k_usize or out_ids.len < k_usize) return error.InvalidShape;

        const vocab = self.cfg.vocab_size;
        const use_gpu_samp = vocab > 0 and vocab <= rdna_contracts.SAMP_TOPK_MAX_VOCAB;

        const one = [_]u32{token};
        try self.uploadEmbeddings(slot, &one);
        try self.runForwardChunk(slot, 1, pos, 1, use_gpu_samp, false, false, 0, false);
        self.advancePlePrev(slot, &one);
        self.slots[slot].pos = pos + 1;
        self.slots[slot].active = true;

        const samp_slice: ?[]const u32 = if (use_gpu_samp) self.samp_host_buf[0 .. SAMP_TOPK * 2] else null;
        const FullCtx = struct {
            exec: *RdnaHintExecutor,
            already_copied: bool,
        };
        const loadFull = struct {
            fn run(ctx_in: FullCtx) rdna_exec.RdnaExecutorError![]const f32 {
                const vocab_usize: usize = @intCast(ctx_in.exec.cfg.vocab_size);
                const row = ctx_in.exec.logits_buf[0..vocab_usize];
                if (!ctx_in.already_copied) {
                    try ctx_in.exec.scratch_arena.buf.copyToHost(
                        ctx_in.exec.ctx.queue,
                        std.mem.sliceAsBytes(row),
                        ctx_in.exec.scratch.lmhead_off,
                    );
                }
                return row;
            }
        }.run;
        _ = try rdna_exec.selectTopKFromSampOrFullLogits(
            samp_slice,
            vocab,
            k_usize,
            self.suppress_mask,
            out_vals[0..k_usize],
            out_ids[0..k_usize],
            FullCtx{ .exec = self, .already_copied = !use_gpu_samp },
            loadFull,
        );
    }

    // -------------------------------------------------------------------------
    // Built-in HINT8 MTP=3 Speculative Decoding (`draft`, `verify`, `commit`)
    // -------------------------------------------------------------------------

    fn encodeRestoreCheckpointsOnGpu(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        sl: *const SlotState,
        k: u32,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        const one_conv = self.slot_layout.one_conv_state_bytes;
        const one_ple = self.slot_layout.one_ple_state_bytes;
        const conv_cols: u32 = @intCast(one_conv / 4);
        const ple_cols: u32 = @intCast(one_ple / 4);

        for (0..self.slot_layout.gdn_layers) |gi| {
            const dst = sl.conv_state_base_off + @as(u64, gi) * one_conv;
            const src = sl.conv_ckpt_base_off + (@as(u64, gi) * 9 + @as(u64, k)) * one_conv;
            var enc = if (gi == 0) try cb.beginCompute() else try cb.beginComputeConcurrent();
            try enc.bindPipeline(ticket, self.p_copy_strided);
            try enc.setBuffer(self.state_arena.buf.raw, dst, 0);
            try enc.setBuffer(self.state_arena.buf.raw, src, 1);
            const p: CopyStridedParams = .{ .B = 1, .cols = conv_cols, .src_stride = conv_cols, .dst_stride = conv_cols };
            try enc.setValue(CopyStridedParams, &p, 2);
            try enc.launchThreadgroups(ticket, .{ conv_cols / 256, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
        for (0..self.slot_layout.ple_layers) |pi| {
            const dst = sl.ple_state_base_off + @as(u64, pi) * one_ple;
            const src = sl.ple_ckpt_base_off + (@as(u64, pi) * 9 + @as(u64, k)) * one_ple;
            var enc = try cb.beginComputeConcurrent();
            try enc.bindPipeline(ticket, self.p_copy_strided);
            try enc.setBuffer(self.state_arena.buf.raw, dst, 0);
            try enc.setBuffer(self.state_arena.buf.raw, src, 1);
            const p: CopyStridedParams = .{ .B = 1, .cols = ple_cols, .src_stride = ple_cols, .dst_stride = ple_cols };
            try enc.setValue(CopyStridedParams, &p, 2);
            try enc.launchThreadgroups(ticket, .{ ple_cols / 256, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches.* += 1;
        }
    }

    fn encodeEmbedGatherIdx(
        self: *RdnaHintExecutor,
        cb: *qs.CommandBuffer,
        ticket: anytype,
        embed_arena: qs.Arena,
        dst_emb_off: u64,
        tok_id_off: u64,
        dispatches: *u32,
    ) RdnaHintExecutorError!void {
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, self.p_embed_bf16_idx);
        try enc.setBuffer(self.scratch_arena.buf.raw, dst_emb_off, 0);
        try enc.setBuffer(embed_arena.buf.raw, 0, 1);
        try enc.setBuffer(self.scratch_arena.buf.raw, tok_id_off, 2);
        const p: QsHintEmbedIdxParams = .{ .vocab_limit = self.embed64k_rows, .dim = H };
        try enc.setValue(QsHintEmbedIdxParams, &p, 3);
        try enc.launchThreadgroups(ticket, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        dispatches.* += 1;
    }

    /// Returns true if any raw GPU argmax ID in `raw_ids` is suppressed by `self.suppress_mask` (#243).
    fn hasAnySuppressedId(self: *const RdnaHintExecutor, raw_ids: []const i32) bool {
        const mask = self.suppress_mask orelse return false;
        const vocab = self.cfg.vocab_size;
        for (raw_ids) |rid| {
            if (rid < 0) continue;
            const tok: u32 = @intCast(rid);
            if (suppress_mod.isSuppressedOutputToken(tok, vocab, mask)) return true;
        }
        return false;
    }

    /// Resolves `raw_ids` returned by the fused LM-head argmax (`qs_rdna_hint_lmhead_argmax_b*`)
    /// through `self.suppress_mask` (#243). Zero extra GPU work on the unsuppressed path; if any
    /// row hits a suppressed token, lazily materializes full `[m, vocab]` F32 logits from the
    /// already-resident `s.rot_q_off`/`s.rot_s_off` buffers and runs masked argmax on CPU.
    fn resolveVerifyGpuArgmaxWithSuppress(
        self: *RdnaHintExecutor,
        raw_ids: []const i32,
        out_tokens: []u32,
    ) RdnaHintExecutorError!u32 {
        const Reader = struct {
            exec: *RdnaHintExecutor,
            m: u32,
            materialized: bool = false,
            fn readRow(ctx: *@This(), row_idx: usize) rdna_exec.RdnaExecutorError![]const f32 {
                const vocab = ctx.exec.cfg.vocab_size;
                if (!ctx.materialized) {
                    const val = validateHintContract(@max(ctx.exec.scratch_arena.buf.len, ctx.exec.state_arena.buf.len)) catch return error.CommandBufferExecutionFailed;
                    const ticket = val.ticket();
                    var cb = try ctx.exec.ctx.beginCommandBuffer(true);
                    defer cb.release();
                    var dispatches: u32 = 0;
                    ctx.exec.encodeHintDenseExt(
                        &cb,
                        ticket,
                        ctx.m,
                        ctx.exec.weights.lm_head,
                        ctx.exec.scratch.lmhead_off,
                        vocab,
                        0,
                        vocab,
                        false,
                        false,
                        &dispatches,
                    ) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.CommandBufferExecutionFailed;
                    _ = try cb.commitAndWait();
                    ctx.materialized = true;
                }
                const vocab_usize: usize = @intCast(vocab);
                const row_off: usize = @intCast(ctx.exec.scratch.lmhead_off +
                    @as(u64, row_idx) * @as(u64, vocab_usize) * @sizeOf(f32));
                const dst = ctx.exec.logits_buf[0..vocab_usize];
                try ctx.exec.scratch_arena.buf.copyToHost(
                    ctx.exec.ctx.queue,
                    std.mem.sliceAsBytes(dst),
                    row_off,
                );
                return dst;
            }
        };
        var reader: Reader = .{ .exec = self, .m = @intCast(raw_ids.len) };
        return try rdna_exec.resolveGreedyTokensFromGpuArgmax(
            raw_ids,
            self.cfg.vocab_size,
            self.suppress_mask,
            out_tokens,
            &reader,
            Reader.readRow,
        );
    }

    /// Resolves a single MTP draft GPU argmax ID through `self.suppress_mask` (#243).
    /// Zero extra GPU work when unsuppressed; if suppressed, lazily materializes the 1-row
    /// `[1, draft_rows]` logits from `s.rot_q_off`/`s.rot_s_off` and runs masked argmax.
    fn resolveMtpDraftArgmaxWithSuppress(
        self: *RdnaHintExecutor,
        raw_id: *const [1]i32,
        out_tok: *[1]u32,
    ) RdnaHintExecutorError!u32 {
        const draft_rows: u32 = @min(self.cfg.vocab_size, LMH_DRAFT_ROWS);
        const Reader = struct {
            exec: *RdnaHintExecutor,
            draft_rows: u32,
            materialized: bool = false,
            fn readRow(ctx: *@This(), _: usize) rdna_exec.RdnaExecutorError![]const f32 {
                if (!ctx.materialized) {
                    const val = validateHintContract(@max(ctx.exec.scratch_arena.buf.len, ctx.exec.state_arena.buf.len)) catch return error.CommandBufferExecutionFailed;
                    const ticket = val.ticket();
                    var cb = try ctx.exec.ctx.beginCommandBuffer(true);
                    defer cb.release();
                    var dispatches: u32 = 0;
                    ctx.exec.encodeHintDenseExt(
                        &cb,
                        ticket,
                        1,
                        ctx.exec.weights.lm_head,
                        ctx.exec.scratch.lmhead_off,
                        ctx.draft_rows,
                        0,
                        ctx.draft_rows,
                        false,
                        false,
                        &dispatches,
                    ) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.CommandBufferExecutionFailed;
                    _ = try cb.commitAndWait();
                    ctx.materialized = true;
                }
                const n: usize = @intCast(ctx.draft_rows);
                const dst = ctx.exec.logits_buf[0..n];
                try ctx.exec.scratch_arena.buf.copyToHost(
                    ctx.exec.ctx.queue,
                    std.mem.sliceAsBytes(dst),
                    @intCast(ctx.exec.scratch.lmhead_off),
                );
                return dst;
            }
        };
        var reader: Reader = .{ .exec = self, .draft_rows = draft_rows };
        return try rdna_exec.resolveGreedyTokensFromGpuArgmax(
            raw_id[0..1],
            draft_rows,
            self.suppress_mask,
            out_tok[0..1],
            &reader,
            Reader.readRow,
        );
    }

    /// Replays `cap` sequential MTP draft steps starting from `h_start_off` at `base_pos`,
    /// enforcing `self.suppress_mask` at every step (used both for non-`embed64k` fallback and
    /// as the slow-path fallback when the 1-CB chained fast path hits a suppressed draft token).
    fn draftMtpSequentialWithSuppress(
        self: *RdnaHintExecutor,
        ticket: anytype,
        slot: u32,
        base_pos: u32,
        h_start_off: u64,
        root_token: u32,
        cap: u32,
        out_draft_tokens: []u32,
    ) RdnaHintExecutorError!u32 {
        const sl = &self.slots[slot];
        var cur_tok = root_token;
        var produced: u32 = 0;
        var sup_rows: u32 = 0;
        for (0..cap) |di| {
            const mtp_pos: u32 = base_pos + @as(u32, @intCast(di));
            if (mtp_pos >= self.context_window) break;

            self.weights.gatherEmbedRowF32(cur_tok, self.emb_stage_buf[0..H]);
            try self.scratch_arena.buf.copyFromHost(
                self.ctx.queue,
                self.scratch.emb_off,
                std.mem.sliceAsBytes(self.emb_stage_buf[0..H]),
            );

            var cb = try self.ctx.beginCommandBuffer(true);
            defer cb.release();
            var dispatches: u32 = 0;
            const h_in_off: u64 = if (di == 0) h_start_off else sl.mtp_h_tmp_off;
            try self.encodeMtpStep(&cb, ticket, slot, mtp_pos, h_in_off, self.scratch.emb_off, true, self.scratch.argmax_out_off, &dispatches);
            _ = try cb.commitAndWait();

            var id_i32: [1]i32 = undefined;
            try self.scratch_arena.buf.copyToHost(self.ctx.queue, std.mem.sliceAsBytes(&id_i32), self.scratch.argmax_out_off);
            var next_tok: [1]u32 = undefined;
            sup_rows += try self.resolveMtpDraftArgmaxWithSuppress(&id_i32, &next_tok);
            out_draft_tokens[di] = next_tok[0];
            cur_tok = next_tok[0];
            produced += 1;
        }
        self.last_draft_suppressed_rows = sup_rows;
        return produced;
    }

    pub fn draftStep(
        self: *RdnaHintExecutor,
        slot: u32,
        last_token: u32,
        max_draft: u32,
        out_draft_tokens: []u32,
    ) RdnaHintExecutorError!u32 {
        if (slot >= self.slots.len) return error.InvalidSlot;
        self.staged_next_slot = null;
        const sl = &self.slots[slot];
        const cap = @min(@min(max_draft, self.maxDraftTokens()), @as(u32, @intCast(out_draft_tokens.len)));
        if (cap == 0 or !sl.mtp_h_valid or sl.pos == 0) return 0;

        const val = try validateHintContract(@max(self.scratch_arena.buf.len, self.state_arena.buf.len));
        const ticket = val.ticket();

        // 1-CB chained MTP drafting when 64K GPU BF16 embed cache is resident!
        if (self.embed64k_arena) |e64| {
            var produced: u32 = 0;
            while (produced < cap and (sl.pos - 1) + produced < self.context_window) : (produced += 1) {}
            if (produced == 0) return 0;

            self.weights.gatherEmbedRowF32(last_token, self.emb_stage_buf[0..H]);
            try self.scratch_arena.buf.copyFromHost(
                self.ctx.queue,
                self.scratch.emb_off,
                std.mem.sliceAsBytes(self.emb_stage_buf[0..H]),
            );

            var cb = try self.ctx.beginCommandBuffer(true);
            defer cb.release();
            var dispatches: u32 = 0;
            for (0..produced) |di| {
                const mtp_pos: u32 = (sl.pos - 1) + @as(u32, @intCast(di));
                if (di > 0) {
                    try self.encodeEmbedGatherIdx(&cb, ticket, e64, self.scratch.emb_off, self.scratch.argmax_out_off + @as(u64, di - 1) * 4, &dispatches);
                }
                const h_in_off: u64 = if (di == 0) sl.mtp_h_off else sl.mtp_h_tmp_off;
                try self.encodeMtpStep(&cb, ticket, slot, mtp_pos, h_in_off, self.scratch.emb_off, true, self.scratch.argmax_out_off + @as(u64, di) * 4, &dispatches);
            }
            _ = try cb.commitAndWait();

            var ids: [MTP_MAX_DRAFT_TOKENS]i32 = undefined;
            try self.scratch_arena.buf.copyToHost(self.ctx.queue, std.mem.sliceAsBytes(ids[0..produced]), self.scratch.argmax_out_off);
            if (!self.hasAnySuppressedId(ids[0..produced])) {
                try gpu_token_ids.read(ids[0..produced], self.cfg.vocab_size, out_draft_tokens[0..produced]);
                self.last_draft_suppressed_rows = 0;
                return produced;
            }
            // Rare slow path (#243): a chained draft hit a suppressed token; replay step-by-step
            // from the unmodified `sl.mtp_h_off` with masked full-logit argmax.
            return try self.draftMtpSequentialWithSuppress(ticket, slot, sl.pos - 1, sl.mtp_h_off, last_token, produced, out_draft_tokens);
        }

        return try self.draftMtpSequentialWithSuppress(ticket, slot, sl.pos - 1, sl.mtp_h_off, last_token, cap, out_draft_tokens);
    }

    fn runVerifyChain(
        self: *RdnaHintExecutor,
        slot: u32,
        root_token: u32,
        draft_tokens: []const u32,
        out_verify_argmax: ?[]u32,
    ) RdnaHintExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot];
        const m_usize: usize = 1 + draft_tokens.len;
        if (m_usize > 4) return error.BatchTooLarge;
        const m: u32 = @intCast(m_usize);
        if (@as(u64, sl.pos) + m > self.context_window) return error.InvalidTokenCount;

        var toks: [4]u32 = undefined;
        toks[0] = root_token;
        for (draft_tokens, 0..) |dt, i| toks[1 + i] = dt;

        // Track PLE prev-token history for every verify prefix length `0..m`.
        sl.ple_verify_prev[0] = sl.ple_prev_tokens;
        for (0..m_usize) |i| {
            sl.ple_verify_prev[i + 1] = .{ sl.ple_verify_prev[i][1], toks[i] };
        }
        sl.verify_base_pos = sl.pos;
        sl.verify_len = m;

        try self.uploadEmbeddings(slot, toks[0..m_usize]);
        const want_argmax = out_verify_argmax != null;
        try self.runForwardChunk(slot, m, sl.pos, m, false, true, want_argmax, 0, false);

        if (out_verify_argmax) |dst| {
            var ids: [4]i32 = undefined;
            try self.scratch_arena.buf.copyToHost(
                self.ctx.queue,
                std.mem.sliceAsBytes(ids[0..m_usize]),
                self.scratch.argmax_out_off,
            );
            self.last_verify_suppressed_rows = try self.resolveVerifyGpuArgmaxWithSuppress(
                ids[0..m_usize],
                dst[0..m_usize],
            );
        }
    }

    pub fn verifyLinearChain(
        self: *RdnaHintExecutor,
        slot: u32,
        root_token: u32,
        draft_tokens: []const u32,
    ) RdnaHintExecutorError!void {
        try self.runVerifyChain(slot, root_token, draft_tokens, null);
    }

    pub fn verifyLinearChainGreedy(
        self: *RdnaHintExecutor,
        slot: u32,
        root_token: u32,
        draft_tokens: []const u32,
        out_verify_argmax: []u32,
    ) RdnaHintExecutorError!void {
        try self.runVerifyChain(slot, root_token, draft_tokens, out_verify_argmax[0 .. 1 + draft_tokens.len]);
    }

    pub fn runGreedySpeculativeRound(
        self: *RdnaHintExecutor,
        slot: u32,
        root_token: u32,
        max_draft: u32,
        out_draft_tokens: []u32,
        out_verify_argmax: []u32,
    ) RdnaHintExecutorError!u32 {
        const n_draft = try self.draftStep(slot, root_token, max_draft, out_draft_tokens);
        if (n_draft == 0) return 0;
        try self.runVerifyChain(slot, root_token, out_draft_tokens[0..n_draft], out_verify_argmax[0 .. 1 + n_draft]);
        return n_draft;
    }

    pub fn commitSpeculativeRound(
        self: *RdnaHintExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
    ) RdnaHintExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        self.staged_next_slot = null;
        const sl = &self.slots[slot];
        const k: u32 = accepted + 1;
        if (sl.verify_len == 0 or k > sl.verify_len) return error.RewindOutOfVerifyWindow;

        const new_pos: u32 = sl.verify_base_pos + k;
        const need_mtp_kv_fill = self.weights.mtp != null and self.slot_layout.mtp_attn_layers > 0 and
            sl.verify_len > 1 and k == sl.verify_len and accepted > 0 and verified_tokens.len >= k and new_pos >= 2;
        const one_h_bytes: u64 = @as(u64, HC_DIM) * 4;

        if (need_mtp_kv_fill) {
            self.weights.gatherEmbedRowF32(verified_tokens[accepted], self.emb_stage_buf[0..H]);
            try self.scratch_arena.buf.copyFromHost(
                self.ctx.queue,
                self.scratch.emb_off,
                std.mem.sliceAsBytes(self.emb_stage_buf[0..H]),
            );
        }

        const val = try validateHintContract(@max(self.scratch_arena.buf.len, self.state_arena.buf.len));
        const ticket = val.ticket();
        var cb = try self.ctx.beginCommandBuffer(true);
        defer cb.release();
        var dispatches: u32 = 0;

        try self.encodeRestoreCheckpointsOnGpu(&cb, ticket, sl, k, &dispatches);

        if (self.weights.mtp != null and self.slot_layout.mtp_attn_layers > 0) {
            if (need_mtp_kv_fill) {
                const h_prev_off = sl.mtp_h_verify_off + @as(u64, accepted - 1) * one_h_bytes;
                try self.encodeMtpStep(&cb, ticket, slot, new_pos - 2, h_prev_off, self.scratch.emb_off, false, self.scratch.argmax_out_off, &dispatches);
            }
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, self.p_copy_strided);
            try enc.setBuffer(self.state_arena.buf.raw, sl.mtp_h_off, 0);
            try enc.setBuffer(self.state_arena.buf.raw, sl.mtp_h_verify_off + @as(u64, accepted) * one_h_bytes, 1);
            const p: CopyStridedParams = .{ .B = 1, .cols = HC_DIM, .src_stride = HC_DIM, .dst_stride = HC_DIM };
            try enc.setValue(CopyStridedParams, &p, 2);
            try enc.launchThreadgroups(ticket, .{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            dispatches += 1;
        }

        _ = try cb.commitAndWait();

        sl.gdn_ring_idx = @intCast((@as(u64, sl.gdn_ring_idx) + k) % self.slot_layout.gdn_ring_slots);
        sl.pos = new_pos;
        sl.active = true;
        sl.ple_prev_tokens = sl.ple_verify_prev[k];
        sl.verify_len = 0;
        if (self.weights.mtp != null and self.slot_layout.mtp_attn_layers > 0 and sl.pos > 0) {
            sl.mtp_h_valid = true;
            sl.mtp_h_pos = sl.pos - 1;
        }
        self.last_receipt = .{
            .cmd_bufs = 1,
            .host_sync_drains = 0,
            .rt_jit = 0,
            .dispatches = dispatches,
            .tokens_processed = k,
        };
    }

    pub fn commitAndDraftNextMtp(
        self: *RdnaHintExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        next_root_token: u32,
        next_max_draft: u32,
        out_next_draft: []u32,
    ) RdnaHintExecutorError!u32 {
        if (slot >= self.slots.len) return error.InvalidSlot;
        self.staged_next_slot = null;
        const cap = @min(@min(next_max_draft, self.maxDraftTokens()), @as(u32, @intCast(out_next_draft.len)));
        if (cap == 0) {
            try self.commitSpeculativeRound(slot, accepted, verified_tokens);
            return 0;
        }
        const sl = &self.slots[slot];
        const k: u32 = accepted + 1;
        if (sl.verify_len == 0 or k > sl.verify_len) return error.RewindOutOfVerifyWindow;
        const new_pos: u32 = sl.verify_base_pos + k;
        if (new_pos == 0 or new_pos - 1 >= self.context_window) {
            try self.commitSpeculativeRound(slot, accepted, verified_tokens);
            return 0;
        }

        const need_mtp_kv_fill = sl.verify_len > 1 and k == sl.verify_len and accepted > 0 and verified_tokens.len >= k and new_pos >= 2;
        const one_h_bytes: u64 = @as(u64, HC_DIM) * 4;
        const root_emb_off: u64 = self.scratch.emb_off;
        const fill_emb_off: u64 = self.scratch.emb_off + @as(u64, H) * 4;

        self.weights.gatherEmbedRowF32(next_root_token, self.emb_stage_buf[0..H]);
        if (need_mtp_kv_fill) {
            self.weights.gatherEmbedRowF32(verified_tokens[accepted], self.emb_stage_buf[H .. 2 * H]);
            try self.scratch_arena.buf.copyFromHost(
                self.ctx.queue,
                root_emb_off,
                std.mem.sliceAsBytes(self.emb_stage_buf[0 .. 2 * H]),
            );
        } else {
            try self.scratch_arena.buf.copyFromHost(
                self.ctx.queue,
                root_emb_off,
                std.mem.sliceAsBytes(self.emb_stage_buf[0..H]),
            );
        }

        const val = try validateHintContract(@max(self.scratch_arena.buf.len, self.state_arena.buf.len));
        const ticket = val.ticket();
        const h_acc_off = sl.mtp_h_verify_off + @as(u64, accepted) * one_h_bytes;

        // 1-CB chained commit + optional KV-fill + ALL 3 MTP drafts when 64K embed cache is resident!
        if (self.embed64k_arena) |e64| {
            var produced: u32 = 0;
            while (produced < cap and (new_pos - 1) + produced < self.context_window) : (produced += 1) {}
            {
                var cb = try self.ctx.beginCommandBuffer(true);
                defer cb.release();
                var dispatches: u32 = 0;

                try self.encodeRestoreCheckpointsOnGpu(&cb, ticket, sl, k, &dispatches);
                if (need_mtp_kv_fill) {
                    const h_prev_off = sl.mtp_h_verify_off + @as(u64, accepted - 1) * one_h_bytes;
                    try self.encodeMtpStep(&cb, ticket, slot, new_pos - 2, h_prev_off, fill_emb_off, false, self.scratch.argmax_out_off, &dispatches);
                }
                for (0..produced) |di| {
                    const mtp_pos: u32 = (new_pos - 1) + @as(u32, @intCast(di));
                    if (di > 0) {
                        try self.encodeEmbedGatherIdx(&cb, ticket, e64, root_emb_off, self.scratch.argmax_out_off + @as(u64, di - 1) * 4, &dispatches);
                    }
                    const h_in_off: u64 = if (di == 0) h_acc_off else sl.mtp_h_tmp_off;
                    try self.encodeMtpStep(&cb, ticket, slot, mtp_pos, h_in_off, root_emb_off, true, self.scratch.argmax_out_off + @as(u64, di) * 4, &dispatches);
                }
                _ = try cb.commitAndWait();
            }

            sl.gdn_ring_idx = @intCast((@as(u64, sl.gdn_ring_idx) + k) % self.slot_layout.gdn_ring_slots);
            sl.pos = new_pos;
            sl.active = true;
            sl.ple_prev_tokens = sl.ple_verify_prev[k];
            sl.verify_len = 0;
            sl.mtp_h_valid = true;
            sl.mtp_h_pos = new_pos - 1;

            if (produced > 0) {
                var ids: [MTP_MAX_DRAFT_TOKENS]i32 = undefined;
                try self.scratch_arena.buf.copyToHost(self.ctx.queue, std.mem.sliceAsBytes(ids[0..produced]), self.scratch.argmax_out_off);
                if (!self.hasAnySuppressedId(ids[0..produced])) {
                    try gpu_token_ids.read(ids[0..produced], self.cfg.vocab_size, out_next_draft[0..produced]);
                    self.last_draft_suppressed_rows = 0;
                    return produced;
                }
                // Rare slow path (#243): chained draft hit a suppressed token; replay step-by-step
                // from the unmodified `h_acc_off` with masked full-logit argmax.
                return try self.draftMtpSequentialWithSuppress(ticket, slot, new_pos - 1, h_acc_off, next_root_token, produced, out_next_draft);
            }
            self.last_draft_suppressed_rows = 0;
            return produced;
        }

        {
            var cb = try self.ctx.beginCommandBuffer(true);
            defer cb.release();
            var dispatches: u32 = 0;

            try self.encodeRestoreCheckpointsOnGpu(&cb, ticket, sl, k, &dispatches);

            if (need_mtp_kv_fill) {
                const h_prev_off = sl.mtp_h_verify_off + @as(u64, accepted - 1) * one_h_bytes;
                try self.encodeMtpStep(&cb, ticket, slot, new_pos - 2, h_prev_off, fill_emb_off, false, self.scratch.argmax_out_off, &dispatches);
            }
            // Fuse draft step 0 into the commit CB (`h_next -> sl.mtp_h_tmp_off`).
            try self.encodeMtpStep(&cb, ticket, slot, new_pos - 1, h_acc_off, root_emb_off, true, self.scratch.argmax_out_off, &dispatches);
            _ = try cb.commitAndWait();
        }

        sl.gdn_ring_idx = @intCast((@as(u64, sl.gdn_ring_idx) + k) % self.slot_layout.gdn_ring_slots);
        sl.pos = new_pos;
        sl.active = true;
        sl.ple_prev_tokens = sl.ple_verify_prev[k];
        sl.verify_len = 0;
        sl.mtp_h_valid = true;
        sl.mtp_h_pos = new_pos - 1;

        var id_i32: [1]i32 = undefined;
        try self.scratch_arena.buf.copyToHost(self.ctx.queue, std.mem.sliceAsBytes(&id_i32), self.scratch.argmax_out_off);
        var tok0: [1]u32 = undefined;
        var sup_rows: u32 = try self.resolveMtpDraftArgmaxWithSuppress(&id_i32, &tok0);
        out_next_draft[0] = tok0[0];
        var produced: u32 = 1;
        var cur_tok = tok0[0];

        // Draft steps 1..cap-1 using `sl.mtp_h_tmp_off`.
        for (1..cap) |di| {
            const mtp_pos: u32 = (new_pos - 1) + @as(u32, @intCast(di));
            if (mtp_pos >= self.context_window) break;

            self.weights.gatherEmbedRowF32(cur_tok, self.emb_stage_buf[0..H]);
            try self.scratch_arena.buf.copyFromHost(
                self.ctx.queue,
                root_emb_off,
                std.mem.sliceAsBytes(self.emb_stage_buf[0..H]),
            );

            var cb = try self.ctx.beginCommandBuffer(true);
            defer cb.release();
            var dispatches: u32 = 0;
            try self.encodeMtpStep(&cb, ticket, slot, mtp_pos, sl.mtp_h_tmp_off, root_emb_off, true, self.scratch.argmax_out_off, &dispatches);
            _ = try cb.commitAndWait();

            try self.scratch_arena.buf.copyToHost(self.ctx.queue, std.mem.sliceAsBytes(&id_i32), self.scratch.argmax_out_off);
            var next_t: [1]u32 = undefined;
            sup_rows += try self.resolveMtpDraftArgmaxWithSuppress(&id_i32, &next_t);
            out_next_draft[di] = next_t[0];
            cur_tok = next_t[0];
            produced += 1;
        }
        self.last_draft_suppressed_rows = sup_rows;
        return produced;
    }

    pub fn ensureMtpRoundLadder(self: *RdnaHintExecutor, slot: u32) ?spec_decode.quickdraft.RoundLadder {
        if (self.round_ladder) |lad| return lad;
        if (self.activeDrafterKind() != .mtp) return null;
        if (std.c.getenv("MLX_SERVE_QWEN4_ROUND_LADDER")) |raw| {
            const s = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
            if (s.len > 0) {
                if (spec_decode.quickdraft.RoundLadder.parseFixed(s)) |parsed| {
                    self.round_ladder = parsed;
                    return parsed;
                } else |_| {}
            }
        }
        const max_d = @min(self.maxDraftTokens(), spec_decode.MAX_DRAFT_TOKENS);
        if (max_d == 0 or slot >= self.slots.len or self.slots[slot].pos != 0) return null;

        const seed_toks = [_]u32{ 1, 2, 3, 4 };
        var plain_ms_min: f32 = std.math.inf(f32);
        var plain_ok: u32 = 0;
        self.resetSlot(slot) catch return null;
        _ = self.prefill(slot, &seed_toks, 0, true) catch {
            self.resetSlot(slot) catch {};
            return null;
        };
        var tmp_v = [_]f32{0};
        var tmp_i = [_]i32{0};
        for (0..5) |rep| {
            const t0 = std.Io.Clock.awake.now(std.Options.debug_io).nanoseconds;
            self.decodeStepTopK(slot, @intCast(5 + rep), 1, &tmp_v, &tmp_i) catch {
                self.resetSlot(slot) catch {};
                return null;
            };
            const t1 = std.Io.Clock.awake.now(std.Options.debug_io).nanoseconds;
            const ms: f32 = @as(f32, @floatFromInt(t1 - t0)) / 1_000_000.0;
            if (rep > 0 and std.math.isFinite(ms) and ms > 0) {
                plain_ms_min = @min(plain_ms_min, ms);
                plain_ok += 1;
            }
        }
        if (plain_ok == 0) {
            self.resetSlot(slot) catch {};
            return null;
        }
        const plain_ms = plain_ms_min;

        var drafts_ms: [spec_decode.quickdraft.rounds.MAX_ROWS]f32 = @splat(std.math.inf(f32));
        var copies_ms: [spec_decode.quickdraft.rounds.MAX_ROWS]f32 = @splat(std.math.inf(f32));
        copies_ms[0] = plain_ms;
        var d_buf: [spec_decode.MAX_DRAFT_TOKENS]u32 = @splat(0);
        var a_buf: [spec_decode.MAX_VERIFY_TOKENS]u32 = @splat(0);
        for (1..max_d + 1) |k| {
            self.resetSlot(slot) catch return null;
            _ = self.prefill(slot, &seed_toks, 0, true) catch {
                self.resetSlot(slot) catch {};
                return null;
            };
            var ms_min: f32 = std.math.inf(f32);
            var ms_ok: u32 = 0;
            var cur_tok: u32 = 10;
            var prev_n_draft: u32 = 0;
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(std.Options.debug_io).nanoseconds;
                if (prev_n_draft == k) {
                    self.verifyLinearChainGreedy(slot, cur_tok, d_buf[0..k], a_buf[0 .. k + 1]) catch {
                        self.resetSlot(slot) catch {};
                        return null;
                    };
                } else {
                    const n_d = self.runGreedySpeculativeRound(slot, cur_tok, @intCast(k), d_buf[0..k], a_buf[0 .. k + 1]) catch {
                        self.resetSlot(slot) catch {};
                        return null;
                    };
                    if (n_d == 0) {
                        self.resetSlot(slot) catch {};
                        return null;
                    }
                }
                const ctoks = [_]u32{cur_tok};
                const next_tok_c = a_buf[0];
                prev_n_draft = self.commitAndDraftNextMtp(slot, 0, &ctoks, next_tok_c, @intCast(k), d_buf[0..k]) catch {
                    self.resetSlot(slot) catch {};
                    return null;
                };
                const t1 = std.Io.Clock.awake.now(std.Options.debug_io).nanoseconds;
                const ms: f32 = @as(f32, @floatFromInt(t1 - t0)) / 1_000_000.0;
                if (rep > 0 and std.math.isFinite(ms) and ms > 0) {
                    ms_min = @min(ms_min, ms);
                    ms_ok += 1;
                }
                cur_tok = next_tok_c;
            }
            if (ms_ok == 0) {
                self.resetSlot(slot) catch {};
                return null;
            }
            drafts_ms[k] = ms_min;
        }
        drafts_ms[0] = drafts_ms[1];
        self.resetSlot(slot) catch {};

        const lad: spec_decode.quickdraft.RoundLadder = .{
            .plain = plain_ms,
            .copies = copies_ms,
            .drafts = drafts_ms,
            .block = max_d,
        };
        self.round_ladder = lad;
        return lad;
    }
};

test "rdna_hint_executor: single-owner byte plan includes MTP caches and refuses over-budget packs (N4/N5)" {
    const t = std.testing;

    var cfg: config.Config = .{};
    cfg.vocab_size = 248320;
    cfg.hidden_size = 2048;
    cfg.num_hidden_layers = 40;
    cfg.full_attention_interval = 4;
    cfg.has_ple = true;
    cfg.ple_layer_idx = 1;
    cfg.num_nextn_predict_layers = 1;
    cfg.hint8.enabled = true;
    cfg.hint8.trunk_bits = 8;
    cfg.hint8.expert_bits = 6;

    const w_plan_mtp: rdna_hint_weights.HintPlanSummary = .{
        .gpu_weight_bytes = 28 * 1024 * 1024 * 1024,
        .host_embed_bytes = 947 * 1024 * 1024,
        .ple_cache_bytes = 256 * 1024 * 1024,
        .has_ple = true,
        .has_mtp = true,
        .trunk_bits = 8,
        .expert_bits = 6,
        .prefix = "model.language_model",
    };

    // 1. With unlimited budget (0) on Halo, MTP caches (256 MiB embed64k + 66 MiB lmh_draft_s4) are included!
    const plan_unlim = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1151, cfg, w_plan_mtp, .auto, 32768, null, 1, 0, 0, 0, null);
    const want_e64: u64 = align256(@as(u64, LMH_DRAFT_ROWS) * @as(u64, H) * 2); // 256 MiB
    const want_s4: u64 = align256(@as(u64, LMH_DRAFT_ROWS) * @as(u64, H / 2)) +
        align256(@as(u64, H / 256) * @as(u64, LMH_DRAFT_ROWS) * 4); // 66 MiB
    try t.expectEqual(want_e64, plan_unlim.embed64k_bytes);
    try t.expectEqual(want_s4, plan_unlim.lmh_draft_s4_bytes);
    const w_plan_nomtp = rdna_hint_weights.HintPlanSummary{
        .gpu_weight_bytes = w_plan_mtp.gpu_weight_bytes,
        .host_embed_bytes = w_plan_mtp.host_embed_bytes,
        .ple_cache_bytes = w_plan_mtp.ple_cache_bytes,
        .has_ple = true,
        .has_mtp = false,
        .trunk_bits = 8,
        .expert_bits = 6,
        .prefix = "model.language_model",
    };
    const plan_nomtp = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1151, cfg, w_plan_nomtp, .auto, 32768, null, 1, 0, 0, 0, null);
    try t.expectEqual(@as(u64, 0), plan_nomtp.embed64k_bytes);
    try t.expectEqual(@as(u64, 0), plan_nomtp.lmh_draft_s4_bytes);
    try t.expectEqual(plan_nomtp.memory.loadBytes() + want_e64 + want_s4, plan_unlim.memory.loadBytes());

    // 2. Dynamic VRAM budget refusal from planned bytes (e.g. HINT8-E6 on 32 GiB R9700).
    const plan_r9700 = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1201, cfg, w_plan_mtp, .auto, 32768, 1024, 1, 0, plan_unlim.base_gpu_need, 64 * 1024 * 1024 * 1024, null);
    // Budget 1 byte below base_gpu_need MUST refuse with MemoryBudgetExceeded!
    var refusal: model_weights.Refusal = .{};
    try t.expectError(
        error.MemoryBudgetExceeded,
        RdnaHintExecutor.checkBudgetFromPlan(plan_r9700, w_plan_mtp, .gfx1201, 0, plan_r9700.base_gpu_need - 1, &refusal),
    );
    try t.expect(std.mem.indexOf(u8, refusal.slice(), "exceeding budget") != null);
    // Exact base_gpu_need budget passes base check and omits optional MTP caches cleanly!
    const plan_tight = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1201, cfg, w_plan_mtp, .auto, 32768, 1024, 1, 0, plan_r9700.base_gpu_need, 64 * 1024 * 1024 * 1024, null);
    try RdnaHintExecutor.checkBudgetFromPlan(plan_tight, w_plan_mtp, .gfx1201, 0, plan_r9700.base_gpu_need, null);
    try t.expectEqual(@as(u64, 0), plan_tight.embed64k_bytes);
    try t.expectEqual(@as(u64, 0), plan_tight.lmh_draft_s4_bytes);

    // 3. R2: explicit `--memory-budget-mb` strictly between `base_gpu_need` and `base_gpu_need + 322 MiB`
    //    on a device with huge VRAM (e.g. 96 GiB Halo or 64 GiB discrete): `effectiveBudget` honours
    //    the requested budget so `planLoadBytes` (`cLoadBytes`) and `init` drop the optional MTP caches
    //    and agree that `loadBytes() <= budget` instead of refusing a pack `init` can open.
    const huge_dev_vram: u64 = 96 * 1024 * 1024 * 1024;
    try t.expectEqual(huge_dev_vram, RdnaHintExecutor.effectiveBudget(huge_dev_vram, 0));
    const mid_budget_drop_both: u64 = plan_r9700.base_gpu_need + 32 * 1024 * 1024; // < base + 66 MiB
    try t.expectEqual(mid_budget_drop_both, RdnaHintExecutor.effectiveBudget(huge_dev_vram, mid_budget_drop_both));
    const plan_mid_both = try RdnaHintExecutor.computeExecBytePlanWithHostRam(
        .gfx1201,
        cfg,
        w_plan_mtp,
        .auto,
        32768,
        1024,
        1,
        mid_budget_drop_both,
        huge_dev_vram,
        64 * 1024 * 1024 * 1024,
        null,
    );
    try t.expectEqual(@as(u64, 0), plan_mid_both.embed64k_bytes);
    try t.expectEqual(@as(u64, 0), plan_mid_both.lmh_draft_s4_bytes);
    try t.expect(plan_mid_both.memory.loadBytes() <= mid_budget_drop_both);
    try RdnaHintExecutor.checkBudgetFromPlan(plan_mid_both, w_plan_mtp, .gfx1201, mid_budget_drop_both, huge_dev_vram, null);

    // Budget between base + 256 MiB and base + 322 MiB keeps embed64k (256 MiB) and drops s4 (66 MiB),
    // still staying <= budget (whereas ignoring memory_budget would add 322 MiB and exceed budget!).
    const mid_budget_drop_s4: u64 = plan_r9700.base_gpu_need + want_e64 + 16 * 1024 * 1024;
    const plan_mid_s4 = try RdnaHintExecutor.computeExecBytePlanWithHostRam(
        .gfx1201,
        cfg,
        w_plan_mtp,
        .auto,
        32768,
        1024,
        1,
        mid_budget_drop_s4,
        huge_dev_vram,
        64 * 1024 * 1024 * 1024,
        null,
    );
    try t.expectEqual(want_e64, plan_mid_s4.embed64k_bytes);
    try t.expectEqual(@as(u64, 0), plan_mid_s4.lmh_draft_s4_bytes);
    try t.expect(plan_mid_s4.memory.loadBytes() <= mid_budget_drop_s4);

    // 4. R9700 (gfx1201, 28,546 MiB VRAM ceiling) with HINT8-E6-P4 refuses with HINT8-E5-P4 hint
    //    (shared by both `planLoadChoice`/`load_bytes` and `init`/`open`); HINT8-E5-P4 fits at chunk=2048.
    {
        const r9700_budget: u64 = @as(u64, 28_546) << 20;
        const host_ram_128g: u64 = @as(u64, 128) << 30;
        var w_e6 = w_plan_mtp;
        w_e6.gpu_weight_bytes = 29_939_280_896;
        w_e6.ple_raw_bytes = 12_160_274_432;
        w_e6.trunk_bits = 8;
        w_e6.expert_bits = 6;
        const plan_e6 = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1201, cfg, w_e6, .auto, 32768, null, 1, r9700_budget, r9700_budget, host_ram_128g, null);
        var ref_e6: model_weights.Refusal = .{};
        try t.expectError(error.MemoryBudgetExceeded, RdnaHintExecutor.checkBudgetFromPlan(plan_e6, w_e6, .gfx1201, r9700_budget, r9700_budget, &ref_e6));
        try t.expect(std.mem.indexOf(u8, ref_e6.slice(), "Qwen4-35B-A3B-HINT8-E5-P4") != null);

        var w_e5 = w_e6;
        w_e5.gpu_weight_bytes = 25_912_749_056;
        w_e5.expert_bits = 5;
        const plan_e5 = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1201, cfg, w_e5, .auto, 32768, null, 1, r9700_budget, r9700_budget, host_ram_128g, null);
        try t.expectEqual(@as(u32, 2048), plan_e5.resolved_chunk);
        try RdnaHintExecutor.checkBudgetFromPlan(plan_e5, w_e5, .gfx1201, r9700_budget, r9700_budget, null);

        // E4 refused just below its own base_gpu_need (where HINT6-E4-P4 fits by real GPU weight bytes, ~409 MiB smaller)
        // names HINT6-E4-P4; E4 refused where E2 fits by real GPU weight bytes (not safetensors file size) names HINT4-E2-P4.
        var w_e4 = w_e6;
        w_e4.gpu_weight_bytes = 21_886_217_216;
        w_e4.expert_bits = 4;
        const plan_e4_2048 = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1201, cfg, w_e4, .auto, 32768, 2048, 1, 0, r9700_budget, host_ram_128g, null);
        const budget_h6_fits = plan_e4_2048.base_gpu_need - (128 << 20);
        var ref_e4_h6: model_weights.Refusal = .{};
        try t.expectError(error.MemoryBudgetExceeded, RdnaHintExecutor.checkBudgetFromPlan(plan_e4_2048, w_e4, .gfx1201, budget_h6_fits, budget_h6_fits, &ref_e4_h6));
        try t.expect(std.mem.indexOf(u8, ref_e4_h6.slice(), "try smaller pack Qwen4-35B-A3B-HINT6-E4-P4") != null);

        const plan_e4_512 = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1201, cfg, w_e4, .auto, 32768, 512, 1, 0, r9700_budget, host_ram_128g, null);
        const non_weight_512 = plan_e4_512.base_gpu_need - w_e4.gpu_weight_bytes;
        const budget_e2_gpu_fits: u64 = 13_335_702_528 + non_weight_512 + (256 << 20);
        var ref_e4_e2: model_weights.Refusal = .{};
        try t.expectError(error.MemoryBudgetExceeded, RdnaHintExecutor.checkBudgetFromPlan(plan_e4_512, w_e4, .gfx1201, budget_e2_gpu_fits, budget_e2_gpu_fits, &ref_e4_e2));
        try t.expect(std.mem.indexOf(u8, ref_e4_e2.slice(), "try smaller pack Qwen4-35B-A3B-HINT4-E2-P4") != null);
    }
    try RdnaHintExecutor.checkBudgetFromPlan(plan_mid_s4, w_plan_mtp, .gfx1201, mid_budget_drop_s4, huge_dev_vram, null);
    // And without passing memory_budget (using huge_dev_vram), loadBytes() WOULD have exceeded mid_budget_drop_s4!
    const plan_no_budget = try RdnaHintExecutor.computeExecBytePlanWithHostRam(
        .gfx1201,
        cfg,
        w_plan_mtp,
        .auto,
        32768,
        1024,
        1,
        0,
        huge_dev_vram,
        64 * 1024 * 1024 * 1024,
        null,
    );
    try t.expect(plan_no_budget.memory.loadBytes() > mid_budget_drop_s4);

    // 4. Unified `load_policy.choose` auto/resident/cached + prefill_chunk policy (shared 1:1 with Metal):
    const w_plan_ple: rdna_hint_weights.HintPlanSummary = .{
        .gpu_weight_bytes = 21 * 1024 * 1024 * 1024,
        .host_embed_bytes = 947 * 1024 * 1024,
        .ple_cache_bytes = 256 * 1024 * 1024,
        .ple_raw_bytes = 12_160_274_432,
        .ple_resident_eligible = true,
        .has_ple = true,
        .has_mtp = true,
        .trunk_bits = 8,
        .expert_bits = 4,
        .prefix = "model.language_model",
    };
    const dev_32g: u64 = 32 * 1024 * 1024 * 1024;
    const host_64g: u64 = 64 * 1024 * 1024 * 1024;
    const host_12g: u64 = 12 * 1024 * 1024 * 1024;
    // Discrete 32 GiB R9700 + 64 GiB host RAM (`auto`, `prefill_chunk=0`): GPU VRAM picks chunk=2048,
    // host RAM (64 GiB - 4 GiB reserve >= 11.3 GiB) keeps PLE `.resident` in host RAM!
    const p_r9700_64g = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1201, cfg, w_plan_ple, .auto, 32768, 0, 1, 0, dev_32g, host_64g, null);
    try t.expectEqual(@as(u32, 2048), p_r9700_64g.resolved_chunk);
    try t.expectEqual(ple_storage.PleMode.resident, p_r9700_64g.resolved_ple_mode);
    // Resident host PLE on discrete R9700 must NOT inflate GPU VRAM `load_bytes` past the 28.5 GiB ceiling!
    try t.expect(p_r9700_64g.memory.loadBytes() < 26 * 1024 * 1024 * 1024);
    try t.expectEqual(w_plan_ple.ple_raw_bytes, p_r9700_64g.memory.plan.hostBytes());
    // Discrete 32 GiB R9700 + 12 GiB host RAM (`auto`, `prefill_chunk=0`): 11.3 GiB PLE exceeds 12 GiB - 4 GiB reserve -> switches to `.cached`!
    const p_r9700_12g = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1201, cfg, w_plan_ple, .auto, 32768, 0, 1, 0, dev_32g, host_12g, null);
    try t.expectEqual(@as(u32, 2048), p_r9700_12g.resolved_chunk);
    try t.expectEqual(ple_storage.PleMode.cached, p_r9700_12g.resolved_ple_mode);
    try t.expectEqual(w_plan_ple.ple_cache_bytes, p_r9700_12g.memory.bytes(.ple_cache));
    try t.expectEqual(@as(u64, 0), p_r9700_12g.memory.bytes(.ple_table));
    // Unified 96 GiB Halo (`auto`, `prefill_chunk=0`): 24 + 11.3 = 35.3 GiB <= 96 GiB -> picks chunk=8192 + `.resident`!
    const p_halo_auto = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1151, cfg, w_plan_ple, .auto, 32768, 0, 1, 0, huge_dev_vram, 0, null);
    try t.expectEqual(@as(u32, 8192), p_halo_auto.resolved_chunk);
    try t.expectEqual(ple_storage.PleMode.resident, p_halo_auto.resolved_ple_mode);
    try t.expectEqual(w_plan_ple.ple_raw_bytes, p_halo_auto.memory.bytes(.ple_table));
    try t.expectEqual(@as(u64, 0), p_halo_auto.memory.bytes(.ple_cache));
    // Explicit `.cached` on Halo forces `.cached` (256 MiB), even on 96 GiB!
    const p_halo_cached = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1151, cfg, w_plan_ple, .cached, 32768, 8192, 1, 0, huge_dev_vram, 0, null);
    try t.expectEqual(ple_storage.PleMode.cached, p_halo_cached.resolved_ple_mode);
    try t.expectEqual(w_plan_ple.ple_cache_bytes, p_halo_cached.memory.bytes(.ple_cache));
    // Tight `--memory-budget-mb` on Halo (28 GiB) with `.auto` switches to `.cached` automatically!
    const p_halo_budget = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1151, cfg, w_plan_ple, .auto, 32768, 8192, 1, 28 * 1024 * 1024 * 1024, huge_dev_vram, 0, null);
    try t.expectEqual(ple_storage.PleMode.cached, p_halo_budget.resolved_ple_mode);
    // Explicit `.resident` on Halo with a 28 GiB budget refuses `MemoryBudgetExceeded` (matches Metal).
    const p_halo_res_over = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1151, cfg, w_plan_ple, .resident, 32768, 8192, 1, 28 * 1024 * 1024 * 1024, huge_dev_vram, 0, null);
    try t.expectError(
        error.MemoryBudgetExceeded,
        RdnaHintExecutor.checkBudgetFromPlan(p_halo_res_over, w_plan_ple, .gfx1151, 28 * 1024 * 1024 * 1024, huge_dev_vram, null),
    );
    // Issue #539: explicit `.resident` on discrete R9700 when PLE table + 4 GiB host reserve exceeds host RAM
    // (e.g. 11.33 + 4.00 = 15.33 GiB > 12 GiB) MUST fail closed in `checkBudgetFromPlan` naming `ple_mode=cached`/`auto`.
    const p_r9700_res_12g = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1201, cfg, w_plan_ple, .resident, 32768, 0, 1, 0, dev_32g, host_12g, null);
    var host_ple_refusal: model_weights.Refusal = .{};
    try t.expectError(
        error.MemoryBudgetExceeded,
        RdnaHintExecutor.checkBudgetFromPlan(p_r9700_res_12g, w_plan_ple, .gfx1201, 0, dev_32g, &host_ple_refusal),
    );
    try t.expect(std.mem.indexOf(u8, host_ple_refusal.slice(), "ple_mode=cached") != null);
    try t.expect(std.mem.indexOf(u8, host_ple_refusal.slice(), "ple_mode=auto") != null);
    // Discrete R9700 + 16 GiB host RAM (15.33 GiB <= 16 GiB) fits explicit `.resident`, and 12 GiB `.auto` fits via `.cached`.
    const host_16g: u64 = 16 * 1024 * 1024 * 1024;
    const p_r9700_res_16g = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1201, cfg, w_plan_ple, .resident, 32768, 0, 1, 0, dev_32g, host_16g, null);
    try RdnaHintExecutor.checkBudgetFromPlan(p_r9700_res_16g, w_plan_ple, .gfx1201, 0, dev_32g, null);
    try RdnaHintExecutor.checkBudgetFromPlan(p_r9700_12g, w_plan_ple, .gfx1201, 0, dev_32g, null);
    // Explicit `.resident` on non-resident-eligible (`q4_g32`) PLE table MUST fail closed with named refusal!
    var w_plan_q4_ple = w_plan_ple;
    w_plan_q4_ple.ple_resident_eligible = false;
    var ple_refusal: model_weights.Refusal = .{};
    try t.expectError(
        error.UnsupportedPleModeForRoute,
        RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1151, cfg, w_plan_q4_ple, .resident, 32768, 8192, 1, 0, huge_dev_vram, 0, &ple_refusal),
    );
    try t.expect(std.mem.indexOf(u8, ple_refusal.slice(), "q4_g32") != null);

    // 5. N1: load strictly between raw bank size (32 GiB) and working-set limit (28 GiB)
    //    must give the exact same answer in `load_bytes` (computeExecBytePlan) and `open` (checkBudgetFromPlan)
    //    because both use `gpu_device.memoryLimitBytes`.
    const working_set_28g: u64 = 28 * 1024 * 1024 * 1024;
    var w_plan_29g = w_plan_mtp;
    w_plan_29g.gpu_weight_bytes = 28 * 1024 * 1024 * 1024 + 512 * 1024 * 1024; // 28.5 GiB: > 28 GiB working set, < 32 GiB raw bank
    const plan_ws = try RdnaHintExecutor.computeExecBytePlanWithHostRam(.gfx1201, cfg, w_plan_29g, .auto, 32768, 512, 1, 0, working_set_28g, host_64g, null);
    try t.expect(plan_ws.base_gpu_need > working_set_28g and plan_ws.base_gpu_need < dev_32g);
    try t.expectError(
        error.MemoryBudgetExceeded,
        RdnaHintExecutor.checkBudgetFromPlan(plan_ws, w_plan_29g, .gfx1201, 0, working_set_28g, null),
    );
}

test "PipelineBagImpl: single owner frees all compiled pipelines when init fails partway (N3)" {
    const t = std.testing;
    const FakePipe = struct {
        live: *usize,
        freed: bool = false,
        fn create(live: *usize) @This() {
            live.* += 1;
            return .{ .live = live };
        }
        pub fn deinit(self: *@This()) void {
            std.debug.assert(!self.freed);
            self.freed = true;
            self.live.* -= 1;
        }
    };
    const Bag = PipelineBagImpl(FakePipe);

    var live: usize = 0;
    const partialInit = struct {
        fn run(live_ptr: *usize, fail_at: usize) error{CompileFailed}!Bag {
            var bag: Bag = .{};
            errdefer bag.deinit();
            for (0..8) |i| {
                if (i == fail_at) return error.CompileFailed;
                _ = bag.add(FakePipe.create(live_ptr));
            }
            return bag;
        }
    }.run;

    // Mid-init failure at pipeline 5 must unwind all 5 previously compiled pipelines back to live == 0.
    try t.expectError(error.CompileFailed, partialInit(&live, 5));
    try t.expectEqual(@as(usize, 0), live);

    // Full success path retains all 8 until owner `deinit`, then returns cleanly to live == 0.
    var owned = try partialInit(&live, 99);
    try t.expectEqual(@as(usize, 8), live);
    owned.deinit();
    try t.expectEqual(@as(usize, 0), live);
}

test "rdna_hint_executor: embedded gfx1151 and gfx1201 HSACOs pass verifyHintHsacoKernargAbi for shared and HINT kernels" {
    const t = std.testing;
    const shared_abi = rdna_exec.requiredHsacoAbiForArch(.gfx1201);
    const gfx1151_abi = requiredHintHsacoAbiForArch(.gfx1151);
    const gfx1201_abi = requiredHintHsacoAbiForArch(.gfx1201);
    for (gfx1151_abi) |entry| {
        try t.expect(entry.name.len > 0);
        try t.expect(entry.expected_visible_kernarg_bytes > 0);
    }

    if (!served_rdna_hsaco.enabled) {
        try t.expectEqual(@as(usize, 0), served_rdna_hsaco.gfx1151_hsaco.len);
        try t.expectEqual(@as(usize, 0), served_rdna_hsaco.gfx1201_hsaco.len);
    } else {
        inline for (.{
            .{ RdnaArch.gfx1151, served_rdna_hsaco.gfx1151_hsaco },
            .{ RdnaArch.gfx1201, served_rdna_hsaco.gfx1201_hsaco },
        }) |pair| {
            const loaded: rdna_exec.LoadedHsaco = .{
                .allocator = t.allocator,
                .bytes = pair[1],
                .source = .embedded,
            };
            var refusal: model_weights.Refusal = .{};
            verifyHintHsacoKernargAbi(t.allocator, &loaded, pair[0], &refusal) catch |err| {
                std.debug.print("{s} HINT kernarg check failed: {s}\n", .{ pair[0].chipTag(), refusal.slice() });
                return err;
            };
        }
    }

    // Build a full synthetic HSACO covering both shared + HINT ABI tables for gfx1201 and prove
    // that `verifyHintHsacoKernargAbi` (the exact helper called by `RdnaHintExecutor.init`)
    // accepts a valid bundle and refuses drift in EITHER the shared list or the HINT list (#538).
    var entries: std.ArrayList(rdna_hsaco_abi.SyntheticFormBKernel) = .empty;
    defer entries.deinit(t.allocator);
    for (shared_abi) |e| try entries.append(t.allocator, .{ .name = e.name, .kernarg_bytes = e.expected_visible_kernarg_bytes });
    for (gfx1201_abi) |e| try entries.append(t.allocator, .{ .name = e.name, .kernarg_bytes = e.expected_visible_kernarg_bytes });

    // 1. Complete bundle passes both lists.
    {
        const good_elf = try rdna_hsaco_abi.buildSyntheticHsaco(t.allocator, &.{}, entries.items);
        defer t.allocator.free(good_elf);
        const loaded: rdna_exec.LoadedHsaco = .{ .allocator = t.allocator, .bytes = good_elf, .source = .sibling };
        try verifyHintHsacoKernargAbi(t.allocator, &loaded, .gfx1201, null);
    }

    // 2. Wrong size on a shared kernel loaded by HINT (`k_qsa_attn_kv16`) MUST be refused.
    {
        var shared_idx: ?usize = null;
        for (entries.items[0..shared_abi.len], 0..) |e, i| {
            if (std.mem.eql(u8, e.name, "k_qsa_attn_kv16")) {
                shared_idx = i;
                break;
            }
        }
        const idx = shared_idx.?;
        const orig = entries.items[idx].kernarg_bytes;
        entries.items[idx].kernarg_bytes = orig + 8;
        defer entries.items[idx].kernarg_bytes = orig;

        const bad_shared_elf = try rdna_hsaco_abi.buildSyntheticHsaco(t.allocator, &.{}, entries.items);
        defer t.allocator.free(bad_shared_elf);
        const loaded: rdna_exec.LoadedHsaco = .{ .allocator = t.allocator, .bytes = bad_shared_elf, .source = .sibling };
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.KernargSizeMismatch,
            verifyHintHsacoKernargAbi(t.allocator, &loaded, .gfx1201, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "k_qsa_attn_kv16") != null);
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "kernarg ABI mismatch") != null);
    }

    // 3. Wrong size on a HINT-specific kernel (all shared kernels valid) MUST be refused.
    const first_hint = gfx1201_abi[0];
    {
        const idx = shared_abi.len;
        const orig = entries.items[idx].kernarg_bytes;
        entries.items[idx].kernarg_bytes = orig + 8;
        defer entries.items[idx].kernarg_bytes = orig;

        const bad_hint_elf = try rdna_hsaco_abi.buildSyntheticHsaco(t.allocator, &.{}, entries.items);
        defer t.allocator.free(bad_hint_elf);
        const loaded: rdna_exec.LoadedHsaco = .{ .allocator = t.allocator, .bytes = bad_hint_elf, .source = .sibling };
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.KernargSizeMismatch,
            verifyHintHsacoKernargAbi(t.allocator, &loaded, .gfx1201, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), first_hint.name) != null);
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "kernarg ABI mismatch") != null);
    }

    // 4. Missing HINT-specific kernel (all shared kernels present) MUST be refused.
    {
        const no_hint_elf = try rdna_hsaco_abi.buildSyntheticHsaco(t.allocator, &.{}, entries.items[0..shared_abi.len]);
        defer t.allocator.free(no_hint_elf);
        const loaded: rdna_exec.LoadedHsaco = .{ .allocator = t.allocator, .bytes = no_hint_elf, .source = .sibling };
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.KernelSymbolMissing,
            verifyHintHsacoKernargAbi(t.allocator, &loaded, .gfx1201, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), first_hint.name) != null);
    }

    // 5. Unrelated-only HSACO fails on the first shared kernel.
    {
        const missing_elf = try rdna_hsaco_abi.buildSyntheticHsaco(t.allocator, &.{
            .{ .name = "unrelated_old_kernel", .visible_bytes = 32 },
        }, &.{});
        defer t.allocator.free(missing_elf);
        const loaded: rdna_exec.LoadedHsaco = .{ .allocator = t.allocator, .bytes = missing_elf, .source = .sibling };
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.KernelSymbolMissing,
            verifyHintHsacoKernargAbi(t.allocator, &loaded, .gfx1201, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), shared_abi[0].name) != null);
    }
}

test "HintScratchLayout: phase-overlay shrinks Halo 8K < 2 GiB and R9700 2K < 550 MiB with zero live overlap" {
    const t = std.testing;
    const Range = struct { off: u64, len: u64 };
    const checkDisjoint = struct {
        fn run(ranges: []const Range, lo: u64, hi: u64) !void {
            for (ranges, 0..) |a, i| {
                try t.expect(a.off >= lo);
                try t.expect(a.off + a.len <= hi);
                for (ranges[i + 1 ..]) |b| {
                    const disjoint = (a.off + a.len <= b.off) or (b.off + b.len <= a.off);
                    try t.expect(disjoint);
                }
            }
        }
    }.run;

    const s8k = HintScratchLayout.compute(8192, 32768, 248320);
    const s2k = HintScratchLayout.compute(2048, 32768, 248320);
    try t.expect(s8k.total_bytes < 2 * 1024 * 1024 * 1024);
    try t.expect(s2k.total_bytes < 550 * 1024 * 1024);

    inline for (.{ .{ 8192, s8k }, .{ 2048, s2k } }) |pair| {
        const c: u64 = pair[0];
        const s: HintScratchLayout = pair[1];
        const c_gdn: u64 = ((c + 15) / 16) * 16;

        // Persistent buffers strictly inside [0, phase_overlay_base) and pairwise disjoint.
        try checkDisjoint(&.{
            .{ .off = s.emb_off, .len = c * H * 4 },
            .{ .off = s.ple_emb_off, .len = c * H * 4 },
            .{ .off = s.res_hc_off, .len = c * HC_DIM * 4 },
            .{ .off = s.xn_off, .len = c * HC_DIM * 4 },
            .{ .off = s.hc_rstd_off, .len = c * HC_C * 4 },
            .{ .off = s.hc_mid_off, .len = c * 256 * 4 },
            .{ .off = s.inject_off, .len = c * 16 * 4 },
            .{ .off = s.inject_off_b, .len = c * 16 * 4 },
            .{ .off = s.cur_f32_off, .len = c * H * 4 },
            .{ .off = s.rot_f32_off, .len = 8 * HC_DIM * 4 },
            .{ .off = s.rot_q_off, .len = c * HC_DIM },
            .{ .off = s.rot_s_off, .len = c * (HC_DIM / 256) * 4 },
            .{ .off = s.block_out_off, .len = c * H * 4 },
            .{ .off = s.lmhead_off, .len = 8 * @as(u64, 248320) * 4 },
            .{ .off = s.samp_out_off, .len = 8 * SAMP_TOPK * 8 },
            .{ .off = s.argmax_out_off, .len = 256 },
            .{ .off = s.argmax_val_off, .len = 256 },
            .{ .off = s.dummy_q8_off, .len = 256 },
        }, 0, s.phase_overlay_base);

        // GDN live set inside [phase_overlay_base, phase_overlay_end).
        try checkDisjoint(&.{
            .{ .off = s.qkvz_off, .len = c_gdn * GDN_QKVZ_ELEMS * 4 },
            .{ .off = s.qkv_conv_off, .len = c_gdn * GDN_CONV_CH * 4 },
            .{ .off = s.ba_off, .len = c * 64 * 4 },
            .{ .off = s.gdn_qk_rows_off, .len = 32 * 16384 },
        }, s.phase_overlay_base, s.phase_overlay_end);

        // QSA + MTP prefill live set inside [phase_overlay_base, phase_overlay_end).
        try checkDisjoint(&.{
            .{ .off = s.qkvz_off, .len = c * HC_DIM * 4 },
            .{ .off = s.qkv_conv_off, .len = c_gdn * GDN_CONV_CH * 4 },
            .{ .off = s.qsa_q_off, .len = c * 4096 * 4 },
            .{ .off = s.qsa_gate_off, .len = c * 4096 * 4 },
            .{ .off = s.qsa_k_off, .len = c * 512 * 4 },
            .{ .off = s.qsa_v_off, .len = c * 512 * 4 },
            .{ .off = s.qsa_iqk_off, .len = c * 640 * 4 },
            .{ .off = s.qsa_iq_off, .len = c * 512 * 4 },
            .{ .off = s.qsa_scores_off, .len = @min(c, 512) * @as(u64, s.score_stride) * 4 },
            .{ .off = s.qsa_topk_off, .len = c * 1024 * 4 },
            .{ .off = s.qsa_part_o_off, .len = 8 * 16 * QSA_SPLIT_CHUNKS * 256 * 4 },
            .{ .off = s.qsa_part_ml_off, .len = 8 * 4224 + 256 },
        }, s.phase_overlay_base, s.phase_overlay_end);

        // PLE live set (`ple_key` and `ple_gated` have disjoint lifetimes and share the same slot).
        try t.expectEqual(s.ple_key_off, s.ple_gated_off);
        try checkDisjoint(&.{
            .{ .off = s.ple_key_off, .len = c * HC_DIM * 4 },
            .{ .off = s.ple_val_off, .len = c * H * 4 },
            .{ .off = s.ple_normed_off, .len = c * HC_DIM * 4 },
            .{ .off = s.ple_query_n_off, .len = c * HC_DIM * 4 },
        }, s.phase_overlay_base, s.phase_overlay_end);

        // MoE + Shared Expert live set (`moe_gu` and `moe_ypair` have disjoint lifetimes and share one slot).
        try t.expectEqual(s.moe_gu_off, s.moe_ypair_off);
        try checkDisjoint(&.{
            .{ .off = s.moe_logits_off, .len = c * MOE_E * 4 },
            .{ .off = s.moe_ids_off, .len = c * MOE_TOPK * 4 },
            .{ .off = s.moe_w_off, .len = c * MOE_TOPK * 4 },
            .{ .off = s.moe_einfo_off, .len = EINFO_BYTES },
            .{ .off = s.moe_tile_cnt_off, .len = 256 },
            .{ .off = s.moe_tiles_off, .len = (MOE_E + (c * MOE_TOPK) / 16 + 1) * 16 },
            .{ .off = s.moe_slot_tok_off, .len = c * MOE_TOPK * 4 },
            .{ .off = s.moe_slot_w_off, .len = c * MOE_TOPK * 4 },
            .{ .off = s.moe_tok_slot_off, .len = c * MOE_TOPK * 4 },
            .{ .off = s.moe_mid_rot_off, .len = @max(c * MOE_TOPK * MOE_INTER, 8 * MOE_TOPK * MOE_INTER * 4) },
            .{ .off = s.moe_mid_s_off, .len = c * MOE_TOPK * (MOE_INTER / 256) * 4 },
            .{ .off = s.shexp_gu_off, .len = c * (2 * MOE_INTER) * 4 },
            .{ .off = s.shexp_out_off, .len = c * H * 4 },
            .{ .off = s.shexp_gate_off, .len = c * 4 * 4 },
            .{ .off = s.moe_ypair_off, .len = @max(c * MOE_TOPK * (2 * MOE_INTER) * 4, c * MOE_TOPK * H * 4) },
        }, s.phase_overlay_base, s.phase_overlay_end);
    }
}

test "rdna_executor: shared HSACO lookup (sibling > embedded > ModelPack; refuses broken link; missing sets refusal) (#538)" {
    const t = std.testing;
    const alloc = t.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var lib_tmp = t.tmpDir(.{});
    defer lib_tmp.cleanup();
    var model_tmp = t.tmpDir(.{});
    defer model_tmp.cleanup();

    const lib_dir = try lib_tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(lib_dir);
    const model_dir = try model_tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);

    const fake_lib_path = try std.fs.path.join(alloc, &.{ lib_dir, "libqwen4.so" });
    defer alloc.free(fake_lib_path);

    var pack = try pack_fs.ModelPack.open(alloc, model_dir);
    defer pack.deinit();

    // 1. Missing sibling + no embedded + no model_dir file -> HsacoBundleMissing with actionable refusal.
    {
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.HsacoBundleMissing,
            rdna_exec.loadHsacoBundleFromLibPath(alloc, fake_lib_path, model_dir, &pack, .gfx1151, null, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "-Dprecompile-rdna=true") != null);
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "beside libqwen4.so") != null);
    }

    // 2. Sibling file beside libqwen4.so MUST win over embedded bundle.
    try lib_tmp.dir.writeFile(io, .{ .sub_path = "qwen4_rdna_gfx1151.hsaco", .data = "SIBLING_HSACO_BYTES" });
    {
        var loaded = try rdna_exec.loadHsacoBundleFromLibPath(alloc, fake_lib_path, model_dir, &pack, .gfx1151, "EMBEDDED_BYTES", null);
        defer loaded.deinit();
        try t.expectEqual(rdna_exec.HsacoSource.sibling, loaded.source);
        try t.expectEqualStrings("SIBLING_HSACO_BYTES", loaded.bytes);
    }

    // 3. Without sibling or embedded, ModelPack fallback loads qwen4_rdna_<chip>.hsaco (and null pack skips model_dir).
    try lib_tmp.dir.deleteFile(io, "qwen4_rdna_gfx1151.hsaco");
    try model_tmp.dir.writeFile(io, .{ .sub_path = "qwen4_rdna_gfx1151.hsaco", .data = "PACK_HSACO_BYTES" });
    {
        var loaded = try rdna_exec.loadHsacoBundleFromLibPath(alloc, fake_lib_path, model_dir, &pack, .gfx1151, null, null);
        defer loaded.deinit();
        try t.expectEqual(rdna_exec.HsacoSource.model_pack, loaded.source);
        try t.expectEqualStrings("PACK_HSACO_BYTES", loaded.bytes);

        try t.expectError(
            error.HsacoBundleMissing,
            rdna_exec.loadHsacoBundleFromLibPath(alloc, fake_lib_path, model_dir, null, .gfx1151, null, null),
        );
    }

    // 4. B2: broken symlink inside model_dir is refused via ModelPack (never treated as missing).
    try model_tmp.dir.deleteFile(io, "qwen4_rdna_gfx1151.hsaco");
    try model_tmp.dir.symLink(io, "missing-target.hsaco", "qwen4_rdna_gfx1151.hsaco", .{});
    {
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.HsacoBundleReadFailed,
            rdna_exec.loadHsacoBundleFromLibPath(alloc, fake_lib_path, model_dir, &pack, .gfx1151, null, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "cannot read HSACO bundle") != null);
    }
}
