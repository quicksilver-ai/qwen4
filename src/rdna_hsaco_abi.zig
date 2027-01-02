// SPDX-License-Identifier: Apache-2.0
//! Load-time AMDGPU COv6 HSACO kernarg ABI verifier (`quicksilver-ai/qwen4#186`).
//!
//! Parses an HSACO ELF64 in memory before `RdnaExecutor.init` compiles any pipeline and
//! extracts each kernel's exact visible kernarg byte size:
//!   - **Form A (C++14 HIP kernels compiled by clang):** read from the ELF `SHT_NOTE`
//!     `AMDGPU` / `NT_AMDGPU_METADATA` (type 32) MessagePack `amdhsa.kernels` table.
//!     When `.args` is present, visible kernarg size is `max(arg.offset + arg.size)` across
//!     all args whose `.value_kind` does not start with `"hidden_"` (excluding clang's
//!     256-byte implicit `hidden_*` ABI block). When `.args` is absent, `.kernarg_segment_size`
//!     is used.
//!   - **Form B (hand-written `.s` kernels assembled by `llvm-mc`):** read from the 64-byte
//!     `amdhsa_kernel_descriptor_t` located by the `.dynsym` `<name>.kd` symbol (`.kernarg_size`
//!     at byte offset 8).
//!
//! Fails closed on BOTH too-short AND too-long mismatches (`actual != expected`), catching
//! host/HSACO parameter drift (such as `#186`'s `qsa_iprep` 56B->48B and `qsa_pool_f16`
//! 32B->40B ABI changes) at load time instead of crashing with an HSA aperture violation.

const std = @import("std");
const elf = std.elf;
const fusion = @import("quickgroup_fusion");
const kg_llm = @import("quickgroup_llm");

pub const NT_AMDGPU_METADATA: u32 = 32;
pub const KD_SIZE_BYTES: usize = 64;
pub const KD_KERNARG_SIZE_OFF: usize = 8;

pub const VerifyError = error{
    InvalidHsacoFormat,
    KernelSymbolMissing,
    KernargSizeMismatch,
    OutOfMemory,
};

pub const KernelAbiExpectation = struct {
    name: [:0]const u8,
    expected_visible_kernarg_bytes: u32,
};

pub const MismatchDetail = struct {
    name: []const u8 = "",
    expected_bytes: u32 = 0,
    actual_bytes: u32 = 0,
};

fn formABytes(comptime num_ptrs: u32, comptime ParamsT: type) u32 {
    return num_ptrs * 8 + @as(u32, @intCast(@sizeOf(ParamsT)));
}

/// Complete single-owner visible kernarg byte size table for all 78 required Qwen4 + DFlash-2
/// HSACO kernels. Form A sizes are derived directly from `quickgroup_fusion` / `quickgroup_llm`
/// ABI param structs; Form B sizes match `.amdhsa_kernarg_size` in `quicksilver`'s `.s` kernels.
pub const REQUIRED_HSACO_KERNEL_ABI = [_]KernelAbiExpectation{
    // Form B: prefill dense / BF16 / shared-expert / HC GEMMs (`rdna_matmul`)
    .{ .name = "pf_gemm_gdn_in_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_gdn_in_q8_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_gdn_ba_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_qsa_in_c512", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "pf_gemm_qsa_in_q8_c512", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "pf_gemm_out_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_out_q8_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_hc_dn_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_hc_up_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_shexp_gu_c512", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "pf_gemm_shexp_gu_q8_c512", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "pf_gemm_shexp_dn_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_shexp_dn_q8_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_bf16_router_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_bf16_ple_c512", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "pf_gemm_bf16_indexer_c512", .expected_visible_kernarg_bytes = 48 },
    // Form B: prefill & decode MoE (`rdna_moe`)
    .{ .name = "pf_gemm_moe_gu_iq4xs_c512", .expected_visible_kernarg_bytes = 56 },
    .{ .name = "pf_gemm_moe_gu_q4k_c512", .expected_visible_kernarg_bytes = 56 },
    .{ .name = "pf_gemm_moe_gu_q5k_c512", .expected_visible_kernarg_bytes = 56 },
    .{ .name = "pf_gemm_moe_dn_q5k_c512", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "pf_gemm_moe_dn_q6k_c512", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "pf_gemm_moe_combine", .expected_visible_kernarg_bytes = 24 },
    .{ .name = "k_moe_gu_iq4xs_b8_sr_q8", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "k_moe_gu_q4k_b8_sr_q8", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "k_moe_gu_q5k_b8_sr_q8", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "k_moe_dn_q5k_b8_pipe", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "k_moe_dn_q6k_b8_pipe", .expected_visible_kernarg_bytes = 64 },
    // Form B: decode dense / HC / shexp / LM-head (`rdna_matmul`)
    .{ .name = "k_gemv_q4_0_b8_fast", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_gemv_q4_0_b8_k512", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_gemv_q8", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "k_gemv_q8_b8_exact", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_gemv_q8_b8_fast", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_gemv_q8_b8_k8192", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_hc_up_mix_b8", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_shexp_gu_q4_0_b8", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_lmhead_q4_0_b8_r128", .expected_visible_kernarg_bytes = 48 },
    // Form B: recurrent GDN (`rdna_recurrent`)
    .{ .name = "pf_gdn_scan", .expected_visible_kernarg_bytes = 72 },
    .{ .name = "k_delta128_b8_fast", .expected_visible_kernarg_bytes = 128 },
    .{ .name = "k_delta128_b8_sparse", .expected_visible_kernarg_bytes = 128 },
    .{ .name = "k_delta128_cb", .expected_visible_kernarg_bytes = 128 },
    // Form B: QSA sparse attention & sampling (`rdna_attn`, `rdna_sampling`)
    .{ .name = "k_qsa_score", .expected_visible_kernarg_bytes = 40 },
    .{ .name = "k_qsa_topk", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "k_qsa_attn", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "k_qsa_combine", .expected_visible_kernarg_bytes = 40 },
    .{ .name = "k_qsa_attn_pf", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "k_qsa_samp_topk", .expected_visible_kernarg_bytes = 32 },
    // Form B: DFlash-2 speculative drafter (`rdna_drafter`)
    .{ .name = "k_df_causal_gqa", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "k_df_dyn_conv", .expected_visible_kernarg_bytes = 56 },
    .{ .name = "k_df_gemv_q4_0_b8", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_df_gemv_q8_b8", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_df_lmhead_q4_0_b7_topk16_r128", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_df_topk16_s2_r128", .expected_visible_kernarg_bytes = 48 },
    // Form A: portable C++14 Qwen4 routing, decode & auxiliary ops (`fusion`, `formats`, `llm`)
    .{ .name = "qs_fmt_quant_q8_1_f32", .expected_visible_kernarg_bytes = formABytes(2, u32) },
    .{ .name = "qs_llm_argmax_partials_f32", .expected_visible_kernarg_bytes = formABytes(4, kg_llm.ArgmaxPartialsParams) },
    .{ .name = "qs_fusion_pf_gemm_moe_group_u32", .expected_visible_kernarg_bytes = formABytes(9, fusion.rdna_routing_ref.MoeGroupParams) },
    .{ .name = "qs_fusion_moe_dedup_u32", .expected_visible_kernarg_bytes = formABytes(5, fusion.rdna_routing_ref.MoeDedupParams) },
    .{ .name = "qs_fusion_head_pick_toph_f32", .expected_visible_kernarg_bytes = formABytes(4, fusion.rdna_routing_ref.HeadPickTopHParams) },
    .{ .name = "qs_fusion_gdn_norm_gate_q8_f32", .expected_visible_kernarg_bytes = formABytes(4, fusion.rdna_decode_ops_ref.GdnNormGateQ8Params) },
    .{ .name = "qs_fusion_ple_conv_add_f32", .expected_visible_kernarg_bytes = formABytes(6, fusion.rdna_decode_ops_ref.PleConvAddParams) },
    .{ .name = "qs_fusion_hc_comb_norm_q8_f32", .expected_visible_kernarg_bytes = formABytes(8, fusion.rdna_decode_ops_ref.HcCombNormQ8Params) },
    .{ .name = "qs_fusion_init_hc_f32", .expected_visible_kernarg_bytes = formABytes(2, fusion.rdna_qwen4_aux_ref.InitHcParams) },
    .{ .name = "qs_fusion_hc_norm_q8_f32", .expected_visible_kernarg_bytes = formABytes(4, fusion.rdna_qwen4_aux_ref.HcNormQ8Params) },
    .{ .name = "qs_fusion_hc_pre_mix_q8_f32", .expected_visible_kernarg_bytes = formABytes(4, fusion.rdna_qwen4_aux_ref.HcPreMixQ8Params) },
    .{ .name = "qs_fusion_scale_silu_q8_f32", .expected_visible_kernarg_bytes = formABytes(2, fusion.rdna_qwen4_aux_ref.ScaleSiluQ8Params) },
    .{ .name = "qs_fusion_conv4_silu_f32", .expected_visible_kernarg_bytes = formABytes(5, fusion.rdna_qwen4_aux_ref.Conv4SiluParams) },
    .{ .name = "qs_fusion_ple_gate_f32", .expected_visible_kernarg_bytes = formABytes(4, fusion.rdna_qwen4_aux_ref.PleGateParams) },
    .{ .name = "qs_fusion_qsa_qk_rope_f32", .expected_visible_kernarg_bytes = formABytes(9, fusion.rdna_qwen4_aux_ref.QsaQkRopeParams) },
    .{ .name = "qs_fusion_qsa_iprep_f32", .expected_visible_kernarg_bytes = formABytes(4, fusion.rdna_qwen4_aux_ref.QsaIprepParams) },
    .{ .name = "qs_fusion_qsa_pool_f16", .expected_visible_kernarg_bytes = formABytes(3, fusion.rdna_qwen4_aux_ref.QsaPoolF16Params) },
    .{ .name = "qs_fusion_moe_router_f32", .expected_visible_kernarg_bytes = formABytes(3, fusion.rdna_qwen4_aux_ref.MoeRouterParams) },
    .{ .name = "qs_fusion_swiglu_q8_f32", .expected_visible_kernarg_bytes = formABytes(4, fusion.rdna_qwen4_aux_ref.SwigluQ8Params) },
    .{ .name = "qs_fusion_rowdot_f32", .expected_visible_kernarg_bytes = formABytes(3, fusion.rdna_qwen4_aux_ref.RowDotParams) },
    .{ .name = "qs_fusion_gemv_bf16_f32", .expected_visible_kernarg_bytes = formABytes(3, fusion.rdna_qwen4_aux_ref.GemvBf16Params) },
    .{ .name = "qs_fusion_gemv_f32_f32", .expected_visible_kernarg_bytes = formABytes(3, fusion.rdna_qwen4_aux_ref.GemvBf16Params) },
    .{ .name = "qs_fusion_rmsnorm_q8_f32", .expected_visible_kernarg_bytes = formABytes(4, fusion.rdna_qwen4_aux_ref.RmsNormQ8Params) },
    .{ .name = "qs_fusion_df_qk_norm_rope_f32", .expected_visible_kernarg_bytes = formABytes(7, fusion.rdna_qwen4_aux_ref.DfQkNormRopeParams) },
    .{ .name = "qs_fusion_copy_strided_f32", .expected_visible_kernarg_bytes = formABytes(2, fusion.rdna_qwen4_aux_ref.CopyStridedParams) },
    .{ .name = "qs_fus__llm_greedy_argmax_f32", .expected_visible_kernarg_bytes = formABytes(3, kg_llm.ArgmaxParams) },
};

/// Wave 1A + 1B + 1.5 + 2 `ROCm/plasm` `63fd4bb` `gfx1151` HSACO kernarg byte sizes.
pub const WAVE1_GFX1151_HSACO_KERNEL_ABI = [_]KernelAbiExpectation{
    // Wave 1A: FP16-WMMA dense / HC / BF16 prefill (`rdna_matmul`, 16 kernels)
    .{ .name = "pf_gemm_h16o_gdn_in_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_h16o_gdn_in_q8_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_h16_qsa_in_c2048", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "pf_gemm_h16_qsa_in_q8_c2048", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "pf_gemm_h16_out_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_h16_out_q8_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_h16_shexp_gu_c2048", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "pf_gemm_h16_shexp_gu_q8_c2048", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "pf_gemm_h16a_shexp_dn_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_h16a_shexp_dn_q8_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_ba_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_hc_dn_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_hc_upmix_c2048", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "pf_gemm_bf16_router_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_bf16_ple_c2048", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "pf_gemm_bf16_indexer_c2048", .expected_visible_kernarg_bytes = 48 },
    // Wave 1A: FP16-WMMA MoE prefill (`rdna_moe`, 5 kernels)
    .{ .name = "pf_gemm_moe_hgu_iq4xs_c2048", .expected_visible_kernarg_bytes = 56 },
    .{ .name = "pf_gemm_moe_hgu_q4k_c2048", .expected_visible_kernarg_bytes = 56 },
    .{ .name = "pf_gemm_moe_hgu_q5k_c2048", .expected_visible_kernarg_bytes = 56 },
    .{ .name = "pf_gemm_moe_hdn_q5k_y16_c2048", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "pf_gemm_moe_hdn_q6k_y16_c2048", .expected_visible_kernarg_bytes = 48 },
    // Wave 1B: auxiliary prefill & KV16 QSA (`rdna_recurrent` + `rdna_attn`, 11 kernels)
    .{ .name = "pf_gdn_scan_h", .expected_visible_kernarg_bytes = 96 },
    .{ .name = "pf_conv_c", .expected_visible_kernarg_bytes = 40 },
    .{ .name = "pf_hc_cn", .expected_visible_kernarg_bytes = 96 },
    .{ .name = "pf_hc_silu", .expected_visible_kernarg_bytes = 24 },
    .{ .name = "pf_misc_ple_gate", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_misc_ple_conv", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "pf_misc_rowdot", .expected_visible_kernarg_bytes = 24 },
    .{ .name = "pf_misc_rowcopy", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_qsa_fattn_kv16", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "k_qsa_qk_rope_kv16", .expected_visible_kernarg_bytes = 80 },
    .{ .name = "k_qsa_attn_kv16", .expected_visible_kernarg_bytes = 64 },
    // Wave 1.5: prefill MoE routing (`rdna_moe`, 2 kernels)
    .{ .name = "pf_moe_group", .expected_visible_kernarg_bytes = 56 },
    .{ .name = "pf_moe_topk", .expected_visible_kernarg_bytes = 32 },
    // Wave 2A: A B B A-proven decode winners (`rdna_matmul` + `rdna_recurrent` + `rdna_moe`, 6 kernels)
    .{ .name = "k_gemv_bf16", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_gemv_q8_b4_k256", .expected_visible_kernarg_bytes = 72 },
    .{ .name = "k_dec_q8hc_k8192", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_gemv_q4_0_b4_fast", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_dec_hc_comb_norm", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "k_dec_router_dedup", .expected_visible_kernarg_bytes = 56 },
    // Wave 2C: built-in blk.40 MTP=3 Q5_K prefill + decode (`rdna_matmul` + `rdna_recurrent`, 6 kernels)
    .{ .name = "pf_misc_mtp_pack", .expected_visible_kernarg_bytes = 24 },
    .{ .name = "pf_gemm_mtp_eh_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_mtp_hc_dn_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_mtp_hc_up_c2048", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_mtp_kv_c2048", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_gemv_q5k", .expected_visible_kernarg_bytes = 32 },
    // Wave 2D: B<=4 verify winner (`rdna_recurrent`, 1 kernel)
    .{ .name = "k_delta128_b4_fast", .expected_visible_kernarg_bytes = 96 },
    // Wave 2F: 2-bit 64K MTP draft LM-head screen (`rdna_matmul`, 2 kernels)
    .{ .name = "k_lmh_screen_b1", .expected_visible_kernarg_bytes = 56 },
    .{ .name = "k_lmh_pick", .expected_visible_kernarg_bytes = 64 },
    // Wave 2G: native gfx1151 router_dedup_b8, dec_hc_norm & GPU Q5_K embed (3 kernels)
    .{ .name = "k_router_dedup_b8", .expected_visible_kernarg_bytes = 56 },
    .{ .name = "k_dec_hc_norm", .expected_visible_kernarg_bytes = 40 },
    .{ .name = "qs_fusion_embed_q5k_idx_f32", .expected_visible_kernarg_bytes = 32 },
    // Wave 2H: native gfx1151 draft LM-head pick (1 kernel)
    .{ .name = "k_head_pick_toph", .expected_visible_kernarg_bytes = 48 },
    // Wave 2L: native gfx1151 B=2..8 BF16 GEMV b8_fast (1 kernel)
    .{ .name = "k_gemv_bf16_b8_fast", .expected_visible_kernarg_bytes = 48 },
    // Wave 2M: native gfx1151 direct FP16-WMMA QSA prefill attention on F16 KV (1 kernel)
    .{ .name = "k_qsa_attn_pf_i8_kv16", .expected_visible_kernarg_bytes = 64 },
    // Wave 2N: native gfx1151 4-stream Q5_K GEMV (MTP eh_proj) (1 kernel)
    .{ .name = "k_gemv_q5k_b4", .expected_visible_kernarg_bytes = 48 },
    // Wave 2P: native gfx1151 B<=4 BF16 GEMV b4_fast (1 kernel)
    .{ .name = "k_gemv_bf16_b4_fast", .expected_visible_kernarg_bytes = 48 },
    // Wave 2S: ROCm/plasm 63fd4bb gfx1151 B<=4 LM-head + Q8 B4 (2 kernels)
    .{ .name = "k_lmhead_q4_0_b4_r128", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_gemv_q8_b4_fast", .expected_visible_kernarg_bytes = 48 },
};

pub const REQUIRED_HSACO_KERNEL_ABI_GFX1151 = REQUIRED_HSACO_KERNEL_ABI ++ WAVE1_GFX1151_HSACO_KERNEL_ABI;

fn readU16Le(buf: []const u8, off: usize) VerifyError!u16 {
    if (off + 2 > buf.len) return error.InvalidHsacoFormat;
    return std.mem.readInt(u16, buf[off..][0..2], .little);
}

fn readU32Le(buf: []const u8, off: usize) VerifyError!u32 {
    if (off + 4 > buf.len) return error.InvalidHsacoFormat;
    return std.mem.readInt(u32, buf[off..][0..4], .little);
}

fn readStructLe(comptime T: type, buf: []const u8, off: usize) VerifyError!T {
    const sz = @sizeOf(T);
    if (off > buf.len or sz > buf.len - off) return error.InvalidHsacoFormat;
    var out: T = undefined;
    @memcpy(std.mem.asBytes(&out), buf[off .. off + sz]);
    return out;
}

fn readCString(strtab: []const u8, off: usize) VerifyError![]const u8 {
    if (off >= strtab.len) return error.InvalidHsacoFormat;
    const nul = std.mem.indexOfScalarPos(u8, strtab, off, 0) orelse return error.InvalidHsacoFormat;
    return strtab[off..nul];
}

fn alignUp4(v: usize) VerifyError!usize {
    const rounded = std.math.add(usize, v, 3) catch return error.InvalidHsacoFormat;
    return rounded & ~@as(usize, 3);
}

fn checkedSlice(buf: []const u8, off: u64, len: u64) VerifyError![]const u8 {
    if (off > buf.len or len > buf.len - off) return error.InvalidHsacoFormat;
    const s: usize = @intCast(off);
    const n: usize = @intCast(len);
    return buf[s .. s + n];
}

// ── Minimal strict MessagePack reader for `NT_AMDGPU_METADATA` ───────────────

const MsgPackReader = struct {
    data: []const u8,
    pos: usize = 0,

    fn readByte(self: *MsgPackReader) VerifyError!u8 {
        if (self.pos >= self.data.len) return error.InvalidHsacoFormat;
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    fn readBytes(self: *MsgPackReader, n: usize) VerifyError![]const u8 {
        if (n > self.data.len - self.pos) return error.InvalidHsacoFormat;
        const s = self.data[self.pos .. self.pos + n];
        self.pos += n;
        return s;
    }

    fn readU16Be(self: *MsgPackReader) VerifyError!u16 {
        const s = try self.readBytes(2);
        return std.mem.readInt(u16, s[0..2], .big);
    }

    fn readU32Be(self: *MsgPackReader) VerifyError!u32 {
        const s = try self.readBytes(4);
        return std.mem.readInt(u32, s[0..4], .big);
    }

    fn readU64Be(self: *MsgPackReader) VerifyError!u64 {
        const s = try self.readBytes(8);
        return std.mem.readInt(u64, s[0..8], .big);
    }

    fn readMapLen(self: *MsgPackReader) VerifyError!usize {
        const tag = try self.readByte();
        if ((tag & 0xf0) == 0x80) return tag & 0x0f;
        if (tag == 0xde) return try self.readU16Be();
        if (tag == 0xdf) return @intCast(try self.readU32Be());
        return error.InvalidHsacoFormat;
    }

    fn readArrayLen(self: *MsgPackReader) VerifyError!usize {
        const tag = try self.readByte();
        if ((tag & 0xf0) == 0x90) return tag & 0x0f;
        if (tag == 0xdc) return try self.readU16Be();
        if (tag == 0xdd) return @intCast(try self.readU32Be());
        return error.InvalidHsacoFormat;
    }

    fn readString(self: *MsgPackReader) VerifyError![]const u8 {
        const tag = try self.readByte();
        const len: usize = if ((tag & 0xe0) == 0xa0)
            tag & 0x1f
        else if (tag == 0xd9)
            try self.readByte()
        else if (tag == 0xda)
            try self.readU16Be()
        else if (tag == 0xdb)
            @intCast(try self.readU32Be())
        else
            return error.InvalidHsacoFormat;
        return try self.readBytes(len);
    }

    fn readU32(self: *MsgPackReader) VerifyError!u32 {
        const tag = try self.readByte();
        const v: u64 = if (tag <= 0x7f)
            tag
        else if (tag == 0xcc)
            try self.readByte()
        else if (tag == 0xcd)
            try self.readU16Be()
        else if (tag == 0xce)
            try self.readU32Be()
        else if (tag == 0xcf)
            try self.readU64Be()
        else
            return error.InvalidHsacoFormat;
        if (v > std.math.maxInt(u32)) return error.InvalidHsacoFormat;
        return @intCast(v);
    }

    fn skipValue(self: *MsgPackReader, depth: u32) VerifyError!void {
        if (depth > 32) return error.InvalidHsacoFormat;
        const tag = try self.readByte();
        if (tag <= 0x7f or tag >= 0xe0) return; // positive/negative fixint
        if ((tag & 0xf0) == 0x80) { // fixmap
            const n: usize = tag & 0x0f;
            for (0..n) |_| {
                try self.skipValue(depth + 1);
                try self.skipValue(depth + 1);
            }
            return;
        }
        if ((tag & 0xf0) == 0x90) { // fixarray
            const n: usize = tag & 0x0f;
            for (0..n) |_| try self.skipValue(depth + 1);
            return;
        }
        if ((tag & 0xe0) == 0xa0) { // fixstr
            _ = try self.readBytes(tag & 0x1f);
            return;
        }
        switch (tag) {
            0xc0, 0xc2, 0xc3 => {}, // nil, false, true
            0xc4, 0xd9 => { // bin8, str8
                const n = try self.readByte();
                _ = try self.readBytes(n);
            },
            0xc5, 0xda => { // bin16, str16
                const n = try self.readU16Be();
                _ = try self.readBytes(n);
            },
            0xc6, 0xdb => { // bin32, str32
                const n = try self.readU32Be();
                _ = try self.readBytes(@intCast(n));
            },
            0xc7 => { // ext8
                const n = try self.readByte();
                _ = try self.readBytes(@as(usize, n) + 1);
            },
            0xc8 => { // ext16
                const n = try self.readU16Be();
                _ = try self.readBytes(@as(usize, n) + 1);
            },
            0xc9 => { // ext32
                const n = try self.readU32Be();
                _ = try self.readBytes(@as(usize, @intCast(n)) + 1);
            },
            0xca => _ = try self.readBytes(4), // f32
            0xcb => _ = try self.readBytes(8), // f64
            0xcc, 0xd0 => _ = try self.readBytes(1), // u8, i8
            0xcd, 0xd1 => _ = try self.readBytes(2), // u16, i16
            0xce, 0xd2 => _ = try self.readBytes(4), // u32, i32
            0xcf, 0xd3 => _ = try self.readBytes(8), // u64, i64
            0xd4 => _ = try self.readBytes(2), // fixext1
            0xd5 => _ = try self.readBytes(3), // fixext2
            0xd6 => _ = try self.readBytes(5), // fixext4
            0xd7 => _ = try self.readBytes(9), // fixext8
            0xd8 => _ = try self.readBytes(17), // fixext16
            0xdc => { // array16
                const n = try self.readU16Be();
                for (0..n) |_| try self.skipValue(depth + 1);
            },
            0xdd => { // array32
                const n = try self.readU32Be();
                for (0..@as(usize, @intCast(n))) |_| try self.skipValue(depth + 1);
            },
            0xde => { // map16
                const n = try self.readU16Be();
                for (0..n) |_| {
                    try self.skipValue(depth + 1);
                    try self.skipValue(depth + 1);
                }
            },
            0xdf => { // map32
                const n = try self.readU32Be();
                for (0..@as(usize, @intCast(n))) |_| {
                    try self.skipValue(depth + 1);
                    try self.skipValue(depth + 1);
                }
            },
            else => return error.InvalidHsacoFormat,
        }
    }
};

fn parseAmdgpuMetadataNote(
    allocator: std.mem.Allocator,
    desc: []const u8,
    sizes: *std.StringHashMapUnmanaged(u32),
) VerifyError!void {
    var r: MsgPackReader = .{ .data = desc };
    const root_len = try r.readMapLen();
    for (0..root_len) |_| {
        const key = try r.readString();
        if (!std.mem.eql(u8, key, "amdhsa.kernels")) {
            try r.skipValue(0);
            continue;
        }
        const k_count = try r.readArrayLen();
        for (0..k_count) |_| {
            const k_map_len = try r.readMapLen();
            var k_name: ?[]const u8 = null;
            var seg_size: ?u32 = null;
            var has_args: bool = false;
            var vis_max: u32 = 0;

            for (0..k_map_len) |_| {
                const k_field = try r.readString();
                if (std.mem.eql(u8, k_field, ".name")) {
                    k_name = try r.readString();
                } else if (std.mem.eql(u8, k_field, ".kernarg_segment_size")) {
                    seg_size = try r.readU32();
                } else if (std.mem.eql(u8, k_field, ".args")) {
                    has_args = true;
                    const arg_count = try r.readArrayLen();
                    for (0..arg_count) |_| {
                        const a_map_len = try r.readMapLen();
                        var a_off: ?u32 = null;
                        var a_size: ?u32 = null;
                        var a_kind: ?[]const u8 = null;
                        for (0..a_map_len) |_| {
                            const a_field = try r.readString();
                            if (std.mem.eql(u8, a_field, ".offset")) {
                                a_off = try r.readU32();
                            } else if (std.mem.eql(u8, a_field, ".size")) {
                                a_size = try r.readU32();
                            } else if (std.mem.eql(u8, a_field, ".value_kind")) {
                                a_kind = try r.readString();
                            } else {
                                try r.skipValue(0);
                            }
                        }
                        const is_hidden = if (a_kind) |vk| std.mem.startsWith(u8, vk, "hidden_") else false;
                        if (!is_hidden) {
                            const off = a_off orelse return error.InvalidHsacoFormat;
                            const sz = a_size orelse return error.InvalidHsacoFormat;
                            const end = std.math.add(u32, off, sz) catch return error.InvalidHsacoFormat;
                            if (end > vis_max) vis_max = end;
                        }
                    }
                } else {
                    try r.skipValue(0);
                }
            }

            if (k_name) |nm| {
                const vis = if (has_args) vis_max else (seg_size orelse return error.InvalidHsacoFormat);
                try sizes.put(allocator, nm, vis);
            }
        }
    }
}

/// Extracts every kernel's visible kernarg byte size from an AMDGPU COv6 HSACO ELF64 buffer.
/// Returned map keys are slices aliasing `hsaco`.
pub fn extractVisibleKernargSizes(
    allocator: std.mem.Allocator,
    hsaco: []const u8,
) VerifyError!std.StringHashMapUnmanaged(u32) {
    if (hsaco.len < @sizeOf(elf.Elf64_Ehdr)) return error.InvalidHsacoFormat;
    const ehdr = try readStructLe(elf.Elf64_Ehdr, hsaco, 0);
    if (!std.mem.eql(u8, ehdr.e_ident[0..4], elf.MAGIC)) return error.InvalidHsacoFormat;
    if (ehdr.e_ident[elf.EI_CLASS] != elf.ELFCLASS64) return error.InvalidHsacoFormat;
    if (ehdr.e_ident[elf.EI_DATA] != elf.ELFDATA2LSB) return error.InvalidHsacoFormat;
    if (ehdr.e_shnum == 0 or ehdr.e_shentsize != @sizeOf(elf.Elf64_Shdr)) return error.InvalidHsacoFormat;

    const sh_table_bytes = std.math.mul(u64, ehdr.e_shnum, @sizeOf(elf.Elf64_Shdr)) catch return error.InvalidHsacoFormat;
    _ = try checkedSlice(hsaco, ehdr.e_shoff, sh_table_bytes);

    var shdrs = try allocator.alloc(elf.Elf64_Shdr, ehdr.e_shnum);
    defer allocator.free(shdrs);
    for (0..ehdr.e_shnum) |i| {
        const off: usize = @intCast(ehdr.e_shoff + @as(u64, i) * @sizeOf(elf.Elf64_Shdr));
        shdrs[i] = try readStructLe(elf.Elf64_Shdr, hsaco, off);
    }

    var sizes: std.StringHashMapUnmanaged(u32) = .empty;
    errdefer sizes.deinit(allocator);

    // Pass 1: Read `.kd` descriptors from `.dynsym` (covers all Form B `.s` kernels).
    for (shdrs) |sh| {
        if (sh.sh_type != elf.SHT_DYNSYM) continue;
        if (sh.sh_entsize != @sizeOf(elf.Elf64_Sym)) return error.InvalidHsacoFormat;
        if (sh.sh_link >= shdrs.len) return error.InvalidHsacoFormat;
        const str_sh = shdrs[sh.sh_link];
        const dynstr = try checkedSlice(hsaco, str_sh.sh_offset, str_sh.sh_size);
        const sym_bytes = try checkedSlice(hsaco, sh.sh_offset, sh.sh_size);
        const sym_count = sym_bytes.len / @sizeOf(elf.Elf64_Sym);
        for (0..sym_count) |si| {
            const sym = try readStructLe(elf.Elf64_Sym, sym_bytes, si * @sizeOf(elf.Elf64_Sym));
            if (sym.st_shndx == elf.SHN_UNDEF or sym.st_shndx >= shdrs.len) continue;
            if (sym.st_size < KD_SIZE_BYTES) continue;
            const sym_name = try readCString(dynstr, sym.st_name);
            if (!std.mem.endsWith(u8, sym_name, ".kd")) continue;
            const kname = sym_name[0 .. sym_name.len - 3];
            if (kname.len == 0) continue;
            const target_sh = shdrs[sym.st_shndx];
            if (sym.st_value < target_sh.sh_addr) return error.InvalidHsacoFormat;
            const rel = sym.st_value - target_sh.sh_addr;
            const kd_off = std.math.add(u64, target_sh.sh_offset, rel) catch return error.InvalidHsacoFormat;
            const kd_slice = try checkedSlice(hsaco, kd_off, KD_SIZE_BYTES);
            const kd_kernarg_size = try readU32Le(kd_slice, KD_KERNARG_SIZE_OFF);
            try sizes.put(allocator, kname, kd_kernarg_size);
        }
    }

    // Pass 2: Read `NT_AMDGPU_METADATA` notes (overrides `.kd` for Form A kernels so clang's
    // implicit 256-byte `hidden_*` args are excluded and exact visible bytes are checked).
    for (shdrs) |sh| {
        if (sh.sh_type != elf.SHT_NOTE) continue;
        const note_sec = try checkedSlice(hsaco, sh.sh_offset, sh.sh_size);
        var cur: usize = 0;
        while (cur + 12 <= note_sec.len) {
            const namesz = try readU32Le(note_sec, cur);
            const descsz = try readU32Le(note_sec, cur + 4);
            const note_type = try readU32Le(note_sec, cur + 8);
            cur += 12;
            const name_aligned = try alignUp4(namesz);
            const desc_aligned = try alignUp4(descsz);
            if (name_aligned > note_sec.len - cur) return error.InvalidHsacoFormat;
            const name_raw = note_sec[cur .. cur + namesz];
            cur += name_aligned;
            if (desc_aligned > note_sec.len - cur) return error.InvalidHsacoFormat;
            const desc_raw = note_sec[cur .. cur + descsz];
            cur += desc_aligned;

            const trimmed_name = std.mem.trimEnd(u8, name_raw, "\x00");
            if (note_type == NT_AMDGPU_METADATA and std.mem.eql(u8, trimmed_name, "AMDGPU")) {
                try parseAmdgpuMetadataNote(allocator, desc_raw, &sizes);
            }
        }
    }

    return sizes;
}

/// Verifies that every kernel in `expectations` is present in `hsaco` and its exact visible
/// kernarg byte size equals `expected_visible_kernarg_bytes` (rejecting both too-short and
/// too-long mismatches).
pub fn verifyKernargSizes(
    allocator: std.mem.Allocator,
    hsaco: []const u8,
    expectations: []const KernelAbiExpectation,
    mismatch_out: ?*MismatchDetail,
) VerifyError!void {
    var sizes = try extractVisibleKernargSizes(allocator, hsaco);
    defer sizes.deinit(allocator);

    for (expectations) |exp| {
        const actual = sizes.get(exp.name) orelse {
            if (mismatch_out) |m| m.* = .{
                .name = exp.name,
                .expected_bytes = exp.expected_visible_kernarg_bytes,
                .actual_bytes = 0,
            };
            return error.KernelSymbolMissing;
        };
        if (actual != exp.expected_visible_kernarg_bytes) {
            if (mismatch_out) |m| m.* = .{
                .name = exp.name,
                .expected_bytes = exp.expected_visible_kernarg_bytes,
                .actual_bytes = actual,
            };
            return error.KernargSizeMismatch;
        }
    }
}

// ── Host Unit Tests (Synthetic ELF64 + MessagePack NT_AMDGPU_METADATA) ───────

pub const SyntheticFormAKernel = struct {
    name: []const u8,
    visible_bytes: u32,
    hidden_bytes: u32 = 256,
    omit_args: bool = false,
};

pub const SyntheticFormBKernel = struct {
    name: []const u8,
    kernarg_bytes: u32,
};

fn mpAppendStr(out: *std.ArrayList(u8), a: std.mem.Allocator, s: []const u8) !void {
    if (s.len <= 31) {
        try out.append(a, @as(u8, 0xa0) | @as(u8, @intCast(s.len)));
    } else if (s.len <= 255) {
        try out.append(a, 0xd9);
        try out.append(a, @intCast(s.len));
    } else {
        try out.append(a, 0xda);
        var be: [2]u8 = undefined;
        std.mem.writeInt(u16, &be, @intCast(s.len), .big);
        try out.appendSlice(a, &be);
    }
    try out.appendSlice(a, s);
}

fn mpAppendU32(out: *std.ArrayList(u8), a: std.mem.Allocator, v: u32) !void {
    if (v <= 0x7f) {
        try out.append(a, @intCast(v));
    } else if (v <= 0xff) {
        try out.append(a, 0xcc);
        try out.append(a, @intCast(v));
    } else if (v <= 0xffff) {
        try out.append(a, 0xcd);
        var be: [2]u8 = undefined;
        std.mem.writeInt(u16, &be, @intCast(v), .big);
        try out.appendSlice(a, &be);
    } else {
        try out.append(a, 0xce);
        var be: [4]u8 = undefined;
        std.mem.writeInt(u32, &be, v, .big);
        try out.appendSlice(a, &be);
    }
}

pub fn buildSyntheticHsaco(
    a: std.mem.Allocator,
    form_a: []const SyntheticFormAKernel,
    form_b: []const SyntheticFormBKernel,
) ![]u8 {
    // 1. Build MessagePack payload for `amdhsa.kernels`.
    var mp: std.ArrayList(u8) = .empty;
    defer mp.deinit(a);
    try mp.append(a, 0x81); // fixmap(1)
    try mpAppendStr(&mp, a, "amdhsa.kernels");
    try mp.append(a, @as(u8, 0x90) | @as(u8, @intCast(form_a.len))); // fixarray
    for (form_a) |k| {
        if (k.omit_args) {
            try mp.append(a, 0x82); // fixmap(2): .name, .kernarg_segment_size
            try mpAppendStr(&mp, a, ".name");
            try mpAppendStr(&mp, a, k.name);
            try mpAppendStr(&mp, a, ".kernarg_segment_size");
            try mpAppendU32(&mp, a, k.visible_bytes);
        } else {
            try mp.append(a, 0x83); // fixmap(3): .name, .kernarg_segment_size, .args
            try mpAppendStr(&mp, a, ".name");
            try mpAppendStr(&mp, a, k.name);
            try mpAppendStr(&mp, a, ".kernarg_segment_size");
            try mpAppendU32(&mp, a, k.visible_bytes + k.hidden_bytes);
            try mpAppendStr(&mp, a, ".args");
            const arg_count: u8 = if (k.hidden_bytes > 0) 2 else 1;
            try mp.append(a, @as(u8, 0x90) | arg_count);
            // Visible arg covering [0 .. visible_bytes)
            try mp.append(a, 0x83);
            try mpAppendStr(&mp, a, ".offset");
            try mpAppendU32(&mp, a, 0);
            try mpAppendStr(&mp, a, ".size");
            try mpAppendU32(&mp, a, k.visible_bytes);
            try mpAppendStr(&mp, a, ".value_kind");
            try mpAppendStr(&mp, a, "by_value");
            if (k.hidden_bytes > 0) {
                try mp.append(a, 0x83);
                try mpAppendStr(&mp, a, ".offset");
                try mpAppendU32(&mp, a, k.visible_bytes);
                try mpAppendStr(&mp, a, ".size");
                try mpAppendU32(&mp, a, k.hidden_bytes);
                try mpAppendStr(&mp, a, ".value_kind");
                try mpAppendStr(&mp, a, "hidden_block_count_x");
            }
        }
    }

    // 2. Build `.note` section containing `AMDGPU\0` + NT_AMDGPU_METADATA.
    var note: std.ArrayList(u8) = .empty;
    defer note.deinit(a);
    const note_name = "AMDGPU\x00";
    var nhdr: [12]u8 = undefined;
    std.mem.writeInt(u32, nhdr[0..4], @intCast(note_name.len), .little);
    std.mem.writeInt(u32, nhdr[4..8], @intCast(mp.items.len), .little);
    std.mem.writeInt(u32, nhdr[8..12], NT_AMDGPU_METADATA, .little);
    try note.appendSlice(a, &nhdr);
    try note.appendSlice(a, note_name);
    while (note.items.len % 4 != 0) try note.append(a, 0);
    try note.appendSlice(a, mp.items);
    while (note.items.len % 4 != 0) try note.append(a, 0);

    // 3. Build `.dynstr`, `.rodata` (`.kd` descriptors), and `.dynsym`.
    var dynstr: std.ArrayList(u8) = .empty;
    defer dynstr.deinit(a);
    try dynstr.append(a, 0);

    var rodata: std.ArrayList(u8) = .empty;
    defer rodata.deinit(a);

    var dynsym: std.ArrayList(u8) = .empty;
    defer dynsym.deinit(a);
    const null_sym: elf.Elf64_Sym = std.mem.zeroes(elf.Elf64_Sym);
    try dynsym.appendSlice(a, std.mem.asBytes(&null_sym));

    const rodata_vaddr: u64 = 0x10000;
    const appendKd = struct {
        fn f(
            alloc: std.mem.Allocator,
            ds: *std.ArrayList(u8),
            rd: *std.ArrayList(u8),
            sy: *std.ArrayList(u8),
            name: []const u8,
            kd_kernarg_bytes: u32,
        ) !void {
            const name_off: u32 = @intCast(ds.items.len);
            try ds.appendSlice(alloc, name);
            try ds.appendSlice(alloc, ".kd\x00");
            const kd_rel: u64 = rd.items.len;
            var kd: [KD_SIZE_BYTES]u8 = @splat(0);
            std.mem.writeInt(u32, kd[KD_KERNARG_SIZE_OFF .. KD_KERNARG_SIZE_OFF + 4], kd_kernarg_bytes, .little);
            try rd.appendSlice(alloc, &kd);
            var sym: elf.Elf64_Sym = std.mem.zeroes(elf.Elf64_Sym);
            sym.st_name = name_off;
            sym.st_shndx = 4; // section 4 = .rodata
            sym.st_value = rodata_vaddr + kd_rel;
            sym.st_size = KD_SIZE_BYTES;
            try sy.appendSlice(alloc, std.mem.asBytes(&sym));
        }
    }.f;

    for (form_a) |k| {
        try appendKd(a, &dynstr, &rodata, &dynsym, k.name, k.visible_bytes + k.hidden_bytes);
    }
    for (form_b) |k| {
        try appendKd(a, &dynstr, &rodata, &dynsym, k.name, k.kernarg_bytes);
    }

    // 4. Assemble ELF64 file: [Ehdr][.note][.dynstr][.dynsym][.rodata][Shdr x 5].
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var ehdr: elf.Elf64_Ehdr = std.mem.zeroes(elf.Elf64_Ehdr);
    @memcpy(ehdr.e_ident[0..4], elf.MAGIC);
    ehdr.e_ident[elf.EI_CLASS] = elf.ELFCLASS64;
    ehdr.e_ident[elf.EI_DATA] = elf.ELFDATA2LSB;
    ehdr.e_ident[elf.EI_VERSION] = 1;
    ehdr.e_shentsize = @sizeOf(elf.Elf64_Shdr);
    ehdr.e_shnum = 5;
    try out.appendSlice(a, std.mem.asBytes(&ehdr));

    const pad8 = struct {
        fn p(buf: *std.ArrayList(u8), alloc: std.mem.Allocator) !void {
            while (buf.items.len % 8 != 0) try buf.append(alloc, 0);
        }
    }.p;

    try pad8(&out, a);
    const note_off: u64 = out.items.len;
    try out.appendSlice(a, note.items);

    try pad8(&out, a);
    const dynstr_off: u64 = out.items.len;
    try out.appendSlice(a, dynstr.items);

    try pad8(&out, a);
    const dynsym_off: u64 = out.items.len;
    try out.appendSlice(a, dynsym.items);

    try pad8(&out, a);
    const rodata_off: u64 = out.items.len;
    try out.appendSlice(a, rodata.items);

    try pad8(&out, a);
    const shoff: u64 = out.items.len;
    ehdr.e_shoff = shoff;
    @memcpy(out.items[0..@sizeOf(elf.Elf64_Ehdr)], std.mem.asBytes(&ehdr));

    var shdrs: [5]elf.Elf64_Shdr = @splat(std.mem.zeroes(elf.Elf64_Shdr));
    // [1] .note
    shdrs[1].sh_type = elf.SHT_NOTE;
    shdrs[1].sh_offset = note_off;
    shdrs[1].sh_size = note.items.len;
    // [2] .dynstr
    shdrs[2].sh_type = elf.SHT_STRTAB;
    shdrs[2].sh_offset = dynstr_off;
    shdrs[2].sh_size = dynstr.items.len;
    // [3] .dynsym (links to [2] .dynstr)
    shdrs[3].sh_type = elf.SHT_DYNSYM;
    shdrs[3].sh_link = 2;
    shdrs[3].sh_offset = dynsym_off;
    shdrs[3].sh_size = dynsym.items.len;
    shdrs[3].sh_entsize = @sizeOf(elf.Elf64_Sym);
    // [4] .rodata
    shdrs[4].sh_type = elf.SHT_PROGBITS;
    shdrs[4].sh_addr = rodata_vaddr;
    shdrs[4].sh_offset = rodata_off;
    shdrs[4].sh_size = rodata.items.len;

    for (shdrs) |sh| try out.appendSlice(a, std.mem.asBytes(&sh));
    return try out.toOwnedSlice(a);
}

test "rdna_hsaco_abi: exact Form A (with hidden args) and Form B (.kd) sizes pass" {
    const a = std.testing.allocator;
    const hsaco = try buildSyntheticHsaco(
        a,
        &.{
            .{ .name = "qs_fusion_qsa_iprep_f32", .visible_bytes = 48, .hidden_bytes = 256 },
            .{ .name = "qs_fusion_qsa_pool_f16", .visible_bytes = 40, .hidden_bytes = 256 },
            .{ .name = "qs_fus__llm_greedy_argmax_f32", .visible_bytes = 32, .hidden_bytes = 256 },
            .{ .name = "qs_fmt_quant_q8_1_f32", .visible_bytes = 20, .hidden_bytes = 0 },
        },
        &.{
            .{ .name = "k_gemv_q8", .kernarg_bytes = 32 },
            .{ .name = "k_qsa_attn", .kernarg_bytes = 64 },
        },
    );
    defer a.free(hsaco);

    const expected = [_]KernelAbiExpectation{
        .{ .name = "qs_fusion_qsa_iprep_f32", .expected_visible_kernarg_bytes = 48 },
        .{ .name = "qs_fusion_qsa_pool_f16", .expected_visible_kernarg_bytes = 40 },
        .{ .name = "qs_fus__llm_greedy_argmax_f32", .expected_visible_kernarg_bytes = 32 },
        .{ .name = "qs_fmt_quant_q8_1_f32", .expected_visible_kernarg_bytes = 20 },
        .{ .name = "k_gemv_q8", .expected_visible_kernarg_bytes = 32 },
        .{ .name = "k_qsa_attn", .expected_visible_kernarg_bytes = 64 },
    };
    try verifyKernargSizes(a, hsaco, &expected, null);
}

test "rdna_hsaco_abi: refuses BOTH too-short AND too-long arg lists (Form A and Form B)" {
    const a = std.testing.allocator;

    // 1. Form A too-short: HSACO declares old 3-arg `qs_fusion_qsa_pool_f16` (32 B), host expects 40 B.
    {
        const hsaco = try buildSyntheticHsaco(a, &.{
            .{ .name = "qs_fusion_qsa_pool_f16", .visible_bytes = 32, .hidden_bytes = 256 },
        }, &.{});
        defer a.free(hsaco);
        var detail: MismatchDetail = .{};
        try std.testing.expectError(
            error.KernargSizeMismatch,
            verifyKernargSizes(a, hsaco, &.{
                .{ .name = "qs_fusion_qsa_pool_f16", .expected_visible_kernarg_bytes = 40 },
            }, &detail),
        );
        try std.testing.expectEqualStrings("qs_fusion_qsa_pool_f16", detail.name);
        try std.testing.expectEqual(@as(u32, 40), detail.expected_bytes);
        try std.testing.expectEqual(@as(u32, 32), detail.actual_bytes);
    }

    // 2. Form A too-long: HSACO declares old 6-arg `qs_fusion_qsa_iprep_f32` (56 B), host expects 48 B.
    {
        const hsaco = try buildSyntheticHsaco(a, &.{
            .{ .name = "qs_fusion_qsa_iprep_f32", .visible_bytes = 56, .hidden_bytes = 256 },
        }, &.{});
        defer a.free(hsaco);
        var detail: MismatchDetail = .{};
        try std.testing.expectError(
            error.KernargSizeMismatch,
            verifyKernargSizes(a, hsaco, &.{
                .{ .name = "qs_fusion_qsa_iprep_f32", .expected_visible_kernarg_bytes = 48 },
            }, &detail),
        );
        try std.testing.expectEqualStrings("qs_fusion_qsa_iprep_f32", detail.name);
        try std.testing.expectEqual(@as(u32, 48), detail.expected_bytes);
        try std.testing.expectEqual(@as(u32, 56), detail.actual_bytes);
    }

    // 3. Form B too-short: `.kd` declares 24 B, host expects 32 B.
    {
        const hsaco = try buildSyntheticHsaco(a, &.{}, &.{
            .{ .name = "k_gemv_q8", .kernarg_bytes = 24 },
        });
        defer a.free(hsaco);
        var detail: MismatchDetail = .{};
        try std.testing.expectError(
            error.KernargSizeMismatch,
            verifyKernargSizes(a, hsaco, &.{
                .{ .name = "k_gemv_q8", .expected_visible_kernarg_bytes = 32 },
            }, &detail),
        );
        try std.testing.expectEqual(@as(u32, 32), detail.expected_bytes);
        try std.testing.expectEqual(@as(u32, 24), detail.actual_bytes);
    }

    // 4. Form B too-long: `.kd` declares 40 B, host expects 32 B.
    {
        const hsaco = try buildSyntheticHsaco(a, &.{}, &.{
            .{ .name = "k_gemv_q8", .kernarg_bytes = 40 },
        });
        defer a.free(hsaco);
        var detail: MismatchDetail = .{};
        try std.testing.expectError(
            error.KernargSizeMismatch,
            verifyKernargSizes(a, hsaco, &.{
                .{ .name = "k_gemv_q8", .expected_visible_kernarg_bytes = 32 },
            }, &detail),
        );
        try std.testing.expectEqual(@as(u32, 32), detail.expected_bytes);
        try std.testing.expectEqual(@as(u32, 40), detail.actual_bytes);
    }
}

test "rdna_hsaco_abi: refuses missing kernel symbol, malformed ELF, and supports no-.args fallback" {
    const a = std.testing.allocator;

    // 1. Missing required kernel fails closed with KernelSymbolMissing.
    {
        const hsaco = try buildSyntheticHsaco(a, &.{
            .{ .name = "qs_fmt_quant_q8_1_f32", .visible_bytes = 20, .hidden_bytes = 0, .omit_args = true },
        }, &.{});
        defer a.free(hsaco);
        // Existing no-.args kernel passes with exact size, fails on mismatch.
        try verifyKernargSizes(a, hsaco, &.{
            .{ .name = "qs_fmt_quant_q8_1_f32", .expected_visible_kernarg_bytes = 20 },
        }, null);
        try std.testing.expectError(
            error.KernargSizeMismatch,
            verifyKernargSizes(a, hsaco, &.{
                .{ .name = "qs_fmt_quant_q8_1_f32", .expected_visible_kernarg_bytes = 24 },
            }, null),
        );
        var detail: MismatchDetail = .{};
        try std.testing.expectError(
            error.KernelSymbolMissing,
            verifyKernargSizes(a, hsaco, &.{
                .{ .name = "qs_fus__llm_greedy_argmax_f32", .expected_visible_kernarg_bytes = 32 },
            }, &detail),
        );
        try std.testing.expectEqualStrings("qs_fus__llm_greedy_argmax_f32", detail.name);
    }

    // 2. Non-ELF / truncated payload fails closed with InvalidHsacoFormat.
    try std.testing.expectError(
        error.InvalidHsacoFormat,
        verifyKernargSizes(a, "not an elf", &.{
            .{ .name = "k_gemv_q8", .expected_visible_kernarg_bytes = 32 },
        }, null),
    );
}

/// R9700 (`gfx1201`) modern `ROCm/plasm` `63fd4bb` HSACO kernarg byte sizes (served kernels only).
pub const WAVE_GFX1201_HSACO_KERNEL_ABI = [_]KernelAbiExpectation{
    .{ .name = "k_qsa_qk_rope_kv16", .expected_visible_kernarg_bytes = 80 },
    .{ .name = "k_qsa_attn_kv16", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "k_qsa_attn_pf_kv16", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "pf_conv_c", .expected_visible_kernarg_bytes = 40 },
    .{ .name = "pf_misc_ple_gate", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_misc_ple_conv", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "pf_misc_rowdot", .expected_visible_kernarg_bytes = 24 },
    .{ .name = "pf_misc_rowcopy", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_misc_mtp_pack", .expected_visible_kernarg_bytes = 24 },
    .{ .name = "pf_gemm_moe_group_c512", .expected_visible_kernarg_bytes = 56 },
    .{ .name = "pf_gemm_mtp_eh_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_mtp_hc_dn_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_mtp_hc_up_c512", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "pf_gemm_mtp_qsa_in_c512", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "k_gemv_q5k", .expected_visible_kernarg_bytes = 32 },
    .{ .name = "k_gemv_q4_0_b4_fast", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_gemv_q8_b4_fast", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_gemv_q8_b4_k8192", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_gemv_bf16_b8_fast", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_delta128_b4_fast", .expected_visible_kernarg_bytes = 96 },
    .{ .name = "k_hc_comb_norm", .expected_visible_kernarg_bytes = 64 },
    .{ .name = "k_hc_norm", .expected_visible_kernarg_bytes = 40 },
    .{ .name = "k_router_dedup_b8", .expected_visible_kernarg_bytes = 56 },
    .{ .name = "k_lmhead_q4_0_b4_r128", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "k_lmhead_q4_0_b1_r128", .expected_visible_kernarg_bytes = 48 },
    .{ .name = "qs_fusion_embed_q5k_idx_f32", .expected_visible_kernarg_bytes = 32 },
};

pub const REQUIRED_HSACO_KERNEL_ABI_GFX1201 = REQUIRED_HSACO_KERNEL_ABI ++ WAVE_GFX1201_HSACO_KERNEL_ABI;
